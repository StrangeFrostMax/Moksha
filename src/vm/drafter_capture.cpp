#include "src/vm/drafter_capture.h"
#include "src/kernels/dispatch.h"
#include "src/pal/pal.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <direct.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#endif
#endif

namespace moksha {

namespace {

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
#if !defined(_WIN32)
    int fd = ::open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        ssize_t got = ::read(fd, out_key, 32);
        ::close(fd);
        if (got == 32) return;
    }
#endif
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
        return true;
    }

    std::snprintf(log_dir_, sizeof(log_dir_), "%.240s", log_dir);
#if defined(_WIN32)
    (void)_mkdir(log_dir_);
#else
    (void)::mkdir(log_dir_, 0700);
#endif

    d_model_       = d_model;
    model_hash_    = model_hash;
    quant_hash_    = quant_hash;
    cur_shard_idx_ = 0;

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

#if defined(_WIN32)
    HANDLE th = CreateThread(nullptr, 0, &DrafterCapture::writer_thread_entry_win, this, 0, nullptr);
    if (!th) {
        pal::vm_free(mem, alloc_sz);
        staging_ = nullptr;
        ring_    = nullptr;
        return false;
    }
    writer_tid_ = reinterpret_cast<void*>(th);
#else
    if (pthread_create(&writer_tid_, nullptr, &DrafterCapture::writer_thread_entry, this) != 0) {
        pal::vm_free(mem, alloc_sz);
        staging_ = nullptr;
        ring_    = nullptr;
        return false;
    }
#endif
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
#if defined(_WIN32)
        if (writer_tid_) {
            WaitForSingleObject(reinterpret_cast<HANDLE>(writer_tid_), INFINITE);
            CloseHandle(reinterpret_cast<HANDLE>(writer_tid_));
            writer_tid_ = nullptr;
        }
#else
        pthread_join(writer_tid_, nullptr);
#endif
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

    if ((t - h) >= kRingCap) {
        segs_dropped_.fetch_add(1, std::memory_order_relaxed);
        staging_->len = 0;
        return;
    }

    last_seg_id_        = staging_->seg_id;
    ring_[t % kRingCap] = *staging_;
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

    const uint32_t idx            = staging_->len;
    staging_->tokens[idx + 1]     = next_verified_token;
    staging_->drafted_tokens[idx] = was_first_reject ? drafted_token_if_reject : -1;
    if (was_first_reject) staging_->reject_mask |= (1ULL << idx);
    if (sibling_hit) staging_->sibling_hit_mask |= (1ULL << idx);

    const size_t q8_blocks = d_model_ / 32;
    get_optimal_kernels().quantize_q8_0(h_pre_lm, staging_->h_q8 + static_cast<size_t>(idx) * q8_blocks,
                                        d_model_, nullptr);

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

#if defined(_WIN32)
unsigned long __stdcall DrafterCapture::writer_thread_entry_win(void* raw) noexcept {
    static_cast<DrafterCapture*>(raw)->writer_loop();
    return 0;
}
#else
void* DrafterCapture::writer_thread_entry(void* raw) noexcept {
    static_cast<DrafterCapture*>(raw)->writer_loop();
    return nullptr;
}
#endif

void DrafterCapture::writer_loop() noexcept {
    alignas(64) uint32_t dek[8]{};
#if defined(__linux__) || defined(__ANDROID__)
    (void)::mlock(dek, sizeof(dek)); // Prevent OS swap leakage of ephemeral DEK (§9.5)!
#endif

    std::FILE* sfp       = nullptr;
    std::FILE* ifp       = nullptr;
    uint64_t   shard_off = 0;

    auto open_shard = [&](uint32_t sidx) {
        if (sfp) { std::fclose(sfp); sfp = nullptr; }
        if (ifp) { std::fclose(ifp); ifp = nullptr; }
        shard_off = 0;
        generate_ephemeral_dek(dek);

        char dek_path[300], shard_path[300], idx_path[300];
        std::snprintf(dek_path,   sizeof(dek_path),   "%s/shard_%06u.dek", log_dir_, sidx);
        std::snprintf(shard_path, sizeof(shard_path), "%s/shard_%06u.enc", log_dir_, sidx);
        std::snprintf(idx_path,   sizeof(idx_path),   "%s/shard_%06u.idx", log_dir_, sidx);

#if !defined(_WIN32)
        int kfd = ::open(dek_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (kfd >= 0) {
            const ssize_t kw = ::write(kfd, dek, sizeof(dek));
            (void)kw;
            ::close(kfd);
        }
        int sfd = ::open(shard_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (sfd >= 0) sfp = ::fdopen(sfd, "wb");
        int ifd = ::open(idx_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (ifd >= 0) ifp = ::fdopen(ifd, "wb");
#else
        if (std::FILE* kfp = std::fopen(dek_path, "wb")) {
            (void)std::fwrite(dek, 1, sizeof(dek), kfp);
            std::fclose(kfp);
        }
        sfp = std::fopen(shard_path, "wb");
        ifp = std::fopen(idx_path,   "wb");
#endif
    };

    open_shard(cur_shard_idx_);
    StagedSegment* enc_buf = static_cast<StagedSegment*>(pal::vm_alloc(sizeof(StagedSegment)));

    for (;;) {
        uint32_t h = head_.load(std::memory_order_relaxed);
        uint32_t t = tail_.load(std::memory_order_acquire);
        if (h == t) {
            if (stop_.load(std::memory_order_acquire)) break;
            pal::futex_wait(reinterpret_cast<volatile uint32_t*>(&tail_), t);
            continue;
        }

        if (enc_buf && sfp) {
            // Rotate shard automatically at 256 MiB boundary (§3.3)
            if (shard_off + sizeof(StagedSegment) > kMaxShardBytes) {
                open_shard(++cur_shard_idx_);
            }
            *enc_buf = ring_[h % kRingCap];
            ShardIndexRecord irec{
                enc_buf->seg_id,
                enc_buf->seq_id,
                enc_buf->start_pos,
                enc_buf->len,
                shard_off
            };
            const uint64_t nonce = enc_buf->seg_id;
            chacha20_xor_inplace(dek, nonce, 0, reinterpret_cast<uint8_t*>(enc_buf), sizeof(StagedSegment));
            if (std::fwrite(enc_buf, 1, sizeof(StagedSegment), sfp) == sizeof(StagedSegment)) {
                std::fflush(sfp);
                if (ifp) {
                    (void)std::fwrite(&irec, 1, sizeof(irec), ifp);
                    std::fflush(ifp);
                }
                shard_off += sizeof(StagedSegment);
                segs_logged_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        head_.store(h + 1, std::memory_order_release);
    }

    if (enc_buf) pal::vm_free(enc_buf, sizeof(StagedSegment));
    if (sfp) std::fclose(sfp);
    if (ifp) std::fclose(ifp);

    volatile uint32_t* vdek = dek;
    for (int i = 0; i < 8; ++i) vdek[i] = 0;
#if defined(__linux__) || defined(__ANDROID__)
    (void)::munlock(dek, sizeof(dek));
#endif
}

bool DrafterCapture::read_and_decrypt_segment(const char* log_dir, uint32_t shard_idx,
                                              uint32_t seg_ordinal,
                                              DecryptedSegmentMeta* out_meta) noexcept {
    if (!log_dir || !out_meta) return false;
    char dek_path[300], shard_path[300], idx_path[300];
    std::snprintf(dek_path,   sizeof(dek_path),   "%s/shard_%06u.dek", log_dir, shard_idx);
    std::snprintf(shard_path, sizeof(shard_path), "%s/shard_%06u.enc", log_dir, shard_idx);
    std::snprintf(idx_path,   sizeof(idx_path),   "%s/shard_%06u.idx", log_dir, shard_idx);

    uint32_t dek[8]{};
    std::FILE* kfp = std::fopen(dek_path, "rb");
    if (!kfp) return false;
    const size_t kgot = std::fread(dek, 1, sizeof(dek), kfp);
    std::fclose(kfp);
    if (kgot != sizeof(dek)) return false;

    ShardIndexRecord irec{};
    std::FILE* ifp = std::fopen(idx_path, "rb");
    if (!ifp) return false;
    if (std::fseek(ifp, static_cast<long>(seg_ordinal * sizeof(irec)), SEEK_SET) != 0) {
        std::fclose(ifp);
        return false;
    }
    const size_t igot = std::fread(&irec, 1, sizeof(irec), ifp);
    std::fclose(ifp);
    if (igot != sizeof(irec)) return false;

    StagedSegment* buf = static_cast<StagedSegment*>(pal::vm_alloc(sizeof(StagedSegment)));
    if (!buf) return false;

    std::FILE* sfp = std::fopen(shard_path, "rb");
    if (!sfp) {
        pal::vm_free(buf, sizeof(StagedSegment));
        return false;
    }
    if (std::fseek(sfp, static_cast<long>(irec.byte_offset), SEEK_SET) != 0) {
        std::fclose(sfp);
        pal::vm_free(buf, sizeof(StagedSegment));
        return false;
    }
    const size_t sgot = std::fread(buf, 1, sizeof(StagedSegment), sfp);
    std::fclose(sfp);
    if (sgot != sizeof(StagedSegment)) {
        pal::vm_free(buf, sizeof(StagedSegment));
        return false;
    }

    chacha20_xor_inplace(dek, irec.seg_id, 0, reinterpret_cast<uint8_t*>(buf), sizeof(StagedSegment));
    const bool valid = (buf->seg_id == irec.seg_id && buf->seq_id == irec.seq_id &&
                        buf->len == irec.len && buf->len > 0 && buf->len <= kWindowW);
    if (valid) {
        out_meta->seg_id      = buf->seg_id;
        out_meta->seq_id      = buf->seq_id;
        out_meta->start_pos   = buf->start_pos;
        out_meta->len         = buf->len;
        out_meta->reject_mask = buf->reject_mask;
        out_meta->model_hash  = buf->model_hash;
        out_meta->quant_hash  = buf->quant_hash;
        std::memcpy(out_meta->tokens, buf->tokens, sizeof(out_meta->tokens));
        std::memcpy(out_meta->log_z,  buf->log_z,  sizeof(out_meta->log_z));
    }

    volatile uint32_t* vdek = dek;
    for (int i = 0; i < 8; ++i) vdek[i] = 0;
    pal::vm_free(buf, sizeof(StagedSegment));
    return valid;
}

bool DrafterCapture::crypto_shred_shard(const char* log_dir, uint32_t shard_idx) noexcept {
    if (!log_dir) return false;
    char dek_path[300], shard_path[300], idx_path[300];
    std::snprintf(dek_path,   sizeof(dek_path),   "%s/shard_%06u.dek", log_dir, shard_idx);
    std::snprintf(shard_path, sizeof(shard_path), "%s/shard_%06u.enc", log_dir, shard_idx);
    std::snprintf(idx_path,   sizeof(idx_path),   "%s/shard_%06u.idx", log_dir, shard_idx);

    if (std::FILE* kfp = std::fopen(dek_path, "r+b")) {
        uint8_t zeros[32] = {};
        (void)std::fwrite(zeros, 1, sizeof(zeros), kfp);
        std::fflush(kfp);
        std::fclose(kfp);
    }
    const bool ok_dek   = (std::remove(dek_path) == 0);
    const bool ok_shard = (std::remove(shard_path) == 0);
    (void)std::remove(idx_path);
    return ok_dek || ok_shard;
}

} // namespace moksha
