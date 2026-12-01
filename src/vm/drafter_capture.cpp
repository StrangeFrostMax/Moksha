#include "src/vm/drafter_capture.h"
#include "src/kernels/dispatch.h"
#include "src/pal/pal.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace moksha {

namespace {

// RFC 8439 ChaCha20 stream cipher (20 rounds, zero external dependencies!)
MOKSHA_FORCE_INLINE uint32_t rotl32(uint32_t v, int c) noexcept {
    return (v << c) | (v >> (32 - c));
}

MOKSHA_FORCE_INLINE void chacha_qr(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) noexcept {
    a += b; d ^= a; d = rotl32(d, 16);
    c += d; b ^= c; b = rotl32(b, 12);
    a += b; d ^= a; d = rotl32(d, 8);
    c += d; b ^= c; b = rotl32(b, 7);
}

void chacha20_xor_inplace(const uint32_t key[8], uint64_t nonce, uint32_t counter,
                          uint8_t* buf, size_t len) noexcept {
    uint32_t state[16];
    uint32_t work[16];
    uint8_t  block[64];

    while (len > 0) {
        state[0]  = 0x61707865u;
        state[1]  = 0x3320646Eu;
        state[2]  = 0x79622D32u;
        state[3]  = 0x6B206574u;
        for (int i = 0; i < 8; ++i) state[4 + i] = key[i];
        state[12] = counter++;
        state[13] = 0u;
        state[14] = static_cast<uint32_t>(nonce & 0xFFFFFFFFULL);
        state[15] = static_cast<uint32_t>(nonce >> 32);

        std::memcpy(work, state, sizeof(state));
        for (int r = 0; r < 10; ++r) {
            chacha_qr(work[0], work[4], work[8],  work[12]);
            chacha_qr(work[1], work[5], work[9],  work[13]);
            chacha_qr(work[2], work[6], work[10], work[14]);
            chacha_qr(work[3], work[7], work[11], work[15]);
            chacha_qr(work[0], work[5], work[10], work[15]);
            chacha_qr(work[1], work[6], work[11], work[12]);
            chacha_qr(work[2], work[7], work[8],  work[13]);
            chacha_qr(work[3], work[4], work[9],  work[14]);
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t w = work[i] + state[i];
            std::memcpy(block + i * 4, &w, 4);
        }

        const size_t chunk = (len < 64) ? len : 64;
        for (size_t i = 0; i < chunk; ++i) buf[i] ^= block[i];
        buf += chunk;
        len -= chunk;
    }
}

void generate_ephemeral_dek(uint32_t out_key[8]) noexcept {
    int fd = ::open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        ssize_t got = ::read(fd, out_key, 32);
        ::close(fd);
        if (got == 32) return;
    }
    SplitMix64 fallback(pal::monotonic_ns() ^ reinterpret_cast<uintptr_t>(out_key));
    for (int i = 0; i < 4; ++i) {
        const uint64_t r = fallback.next_u64();
        out_key[2 * i + 0] = static_cast<uint32_t>(r & 0xFFFFFFFFULL);
        out_key[2 * i + 1] = static_cast<uint32_t>(r >> 32);
    }
}

} // namespace

bool DrafterCapture::init(const char* log_dir, uint32_t d_model, uint64_t model_hash,
                          uint64_t quant_hash, bool session_no_log) noexcept {
    shutdown();
    no_log_ = session_no_log;
    if (!log_dir || !log_dir[0] || session_no_log || d_model == 0 || d_model > kMaxDim ||
        (d_model % 32 != 0)) {
        return true; // Cleanly disabled
    }

    std::snprintf(log_dir_, sizeof(log_dir_), "%.240s", log_dir);
    (void)::mkdir(log_dir_, 0700);

    d_model_    = d_model;
    model_hash_ = model_hash;
    quant_hash_ = quant_hash;

    const size_t alloc_sz = sizeof(StagedSegment) * (1 + kRingCap);
    void* mem = pal::vm_alloc(alloc_sz);
    if (!mem) return false;
    staging_ = static_cast<StagedSegment*>(mem);
    ring_    = staging_ + 1;
    std::memset(staging_, 0, sizeof(StagedSegment));

    head_.store(0, std::memory_order_relaxed);
    tail_.store(0, std::memory_order_relaxed);
    stop_.store(false, std::memory_order_relaxed);
    segs_logged_.store(0, std::memory_order_relaxed);
    segs_dropped_.store(0, std::memory_order_relaxed);

    if (pthread_create(&writer_tid_, nullptr, &DrafterCapture::writer_thread_entry, this) != 0) {
        pal::vm_free(mem, alloc_sz);
        staging_ = nullptr;
        ring_    = nullptr;
        return false;
    }
    writer_running_ = true;
    enabled_        = true;
    return true;
}

void DrafterCapture::shutdown() noexcept {
    if (enabled_) {
        flush_sequence();
    }
    if (writer_running_) {
        stop_.store(true, std::memory_order_release);
        pal::futex_wake_all(reinterpret_cast<volatile uint32_t*>(&tail_));
        pthread_join(writer_tid_, nullptr);
        writer_running_ = false;
    }
    if (staging_) {
        pal::vm_free(staging_, sizeof(StagedSegment) * (1 + kRingCap));
        staging_ = nullptr;
        ring_    = nullptr;
    }
    enabled_ = false;
}

void DrafterCapture::enqueue_staged() noexcept {
    if (!staging_ || staging_->len == 0) return;
    const uint32_t t = tail_.load(std::memory_order_relaxed);
    const uint32_t h = head_.load(std::memory_order_acquire);

    // Non-blocking SPSC check: NEVER stall decode if background disk writer falls behind!
    if ((t - h) >= kRingCap) {
        segs_dropped_.fetch_add(1, std::memory_order_relaxed);
        staging_->len = 0;
        return;
    }

    last_seg_id_          = staging_->seg_id;
    ring_[t % kRingCap]   = *staging_;
    tail_.store(t + 1, std::memory_order_release);
    pal::futex_wake_one(reinterpret_cast<volatile uint32_t*>(&tail_));

    staging_->len              = 0;
    staging_->reject_mask      = 0;
    staging_->sibling_hit_mask = 0;
}

void DrafterCapture::flush_sequence() noexcept {
    if (!enabled_ || no_log_) return;
    enqueue_staged();
    last_seg_id_ = 0;
}

void DrafterCapture::record_verified_step(uint64_t seq_id, uint32_t seq_pos, int32_t cond_token,
                                          int32_t next_verified_token, const float* h_pre_lm,
                                          const float* raw_logits, uint32_t n_vocab,
                                          bool was_first_reject, int32_t drafted_token_if_reject,
                                          bool sibling_hit) noexcept {
    if (!enabled_ || no_log_ || !staging_) return;

    // If sequence changed or position is non-contiguous, flush previous chunk first
    if (staging_->len > 0 &&
        (staging_->seq_id != seq_id || seq_pos != staging_->start_pos + staging_->len)) {
        enqueue_staged();
        last_seg_id_ = 0;
    }

    if (staging_->len == 0) {
        staging_->seg_id           = next_seg_id_++;
        staging_->prev_seg_id      = last_seg_id_;
        staging_->seq_id           = seq_id;
        staging_->start_pos        = seq_pos;
        staging_->tokens[0]        = cond_token;
        staging_->reject_mask      = 0;
        staging_->sibling_hit_mask = 0;
        staging_->quant_hash       = quant_hash_;
        staging_->model_hash       = model_hash_;
    }

    const uint32_t idx = staging_->len;
    staging_->tokens[idx + 1]     = next_verified_token;
    staging_->drafted_tokens[idx] = was_first_reject ? drafted_token_if_reject : -1;
    if (was_first_reject) staging_->reject_mask |= (1ULL << idx);
    if (sibling_hit) staging_->sibling_hit_mask |= (1ULL << idx);

    // Quantize h_pre_lm to Q8_0 (halves storage to ~4.25 KB/step at d=4096)
    const size_t q8_blocks = d_model_ / 32;
    get_optimal_kernels().quantize_q8_0(h_pre_lm, staging_->h_q8 + static_cast<size_t>(idx) * q8_blocks,
                                        d_model_, nullptr);

    // Extract raw pre-sampler top-32 logits + exact fp32 log_z = logsumexp(raw_logits)
    const uint32_t k = (n_vocab < kTopK) ? n_vocab : kTopK;
    int32_t top_i[kTopK];
    float   top_v[kTopK];
    for (uint32_t j = 0; j < k; ++j) {
        top_i[j] = -1;
        top_v[j] = -1e30f;
    }

    float max_l = raw_logits[0];
    for (uint32_t v = 0; v < n_vocab; ++v) {
        const float lv = raw_logits[v];
        if (lv > max_l) max_l = lv;
        if (lv > top_v[k - 1]) {
            int32_t pos = static_cast<int32_t>(k) - 1;
            while (pos > 0 && lv > top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_v[pos] = lv;
            top_i[pos] = static_cast<int32_t>(v);
        }
    }

    double sum_exp = 0.0;
    for (uint32_t v = 0; v < n_vocab; ++v) {
        sum_exp += std::exp(static_cast<double>(raw_logits[v] - max_l));
    }
    staging_->log_z[idx] = max_l + static_cast<float>(std::log(sum_exp));

    for (uint32_t j = 0; j < kTopK; ++j) {
        staging_->topk_ids[idx * kTopK + j]    = (j < k) ? top_i[j] : -1;
        staging_->topk_logits[idx * kTopK + j] = (j < k) ? fp32_to_fp16(top_v[j]) : static_cast<uint16_t>(0);
    }

    staging_->len++;
    if (staging_->len >= kWindowW) {
        enqueue_staged();
    }
}

void* DrafterCapture::writer_thread_entry(void* raw) noexcept {
    static_cast<DrafterCapture*>(raw)->writer_loop();
    return nullptr;
}

void DrafterCapture::writer_loop() noexcept {
    uint32_t dek[8];
    generate_ephemeral_dek(dek);

    char dek_path[300], shard_path[300];
    std::snprintf(dek_path, sizeof(dek_path), "%s/shard_%06u.dek", log_dir_, cur_shard_idx_);
    std::snprintf(shard_path, sizeof(shard_path), "%s/shard_%06u.enc", log_dir_, cur_shard_idx_);

    int kfd = ::open(dek_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (kfd >= 0) {
        (void)::write(kfd, dek, sizeof(dek));
        ::close(kfd);
    }
    int sfd = ::open(shard_path, O_WRONLY | O_CREAT | O_APPEND, 0600);

    StagedSegment* enc_buf = static_cast<StagedSegment*>(pal::vm_alloc(sizeof(StagedSegment)));
    for (;;) {
        uint32_t h = head_.load(std::memory_order_relaxed);
        uint32_t t = tail_.load(std::memory_order_acquire);
        if (h == t) {
            if (stop_.load(std::memory_order_acquire)) break;
            pal::futex_wait(reinterpret_cast<volatile uint32_t*>(&tail_), t);
            continue;
        }

        if (enc_buf && sfd >= 0) {
            *enc_buf = ring_[h % kRingCap];
            const uint64_t nonce = enc_buf->seg_id;
            chacha20_xor_inplace(dek, nonce, 0, reinterpret_cast<uint8_t*>(enc_buf), sizeof(StagedSegment));
            (void)::write(sfd, enc_buf, sizeof(StagedSegment));
            segs_logged_.fetch_add(1, std::memory_order_relaxed);
        }
        head_.store(h + 1, std::memory_order_release);
    }

    if (enc_buf) pal::vm_free(enc_buf, sizeof(StagedSegment));
    if (sfd >= 0) ::close(sfd);
    // Zeroize key material in RAM before thread exit
    volatile uint32_t* vdek = dek;
    for (int i = 0; i < 8; ++i) vdek[i] = 0;
}

bool DrafterCapture::crypto_shred_shard(const char* log_dir, uint32_t shard_idx) noexcept {
    if (!log_dir) return false;
    char dek_path[300], shard_path[300];
    std::snprintf(dek_path, sizeof(dek_path), "%s/shard_%06u.dek", log_dir, shard_idx);
    std::snprintf(shard_path, sizeof(shard_path), "%s/shard_%06u.enc", log_dir, shard_idx);

    int kfd = ::open(dek_path, O_WRONLY);
    if (kfd >= 0) {
        uint8_t zeros[32] = {};
        (void)::write(kfd, zeros, sizeof(zeros));
        ::fsync(kfd);
        ::close(kfd);
    }
    const bool ok_dek   = (::unlink(dek_path) == 0);
    const bool ok_shard = (::unlink(shard_path) == 0);
    return ok_dek || ok_shard;
}

} // namespace moksha
