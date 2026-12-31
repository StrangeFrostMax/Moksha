#include "src/vm/drafter_capture.h"
#include "src/kernels/dispatch.h"
#include "src/pal/pal.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <direct.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <sys/random.h>
#endif
#endif

namespace moksha {

namespace {

MOKSHA_FORCE_INLINE uint32_t rotl32(uint32_t v, int c) noexcept {
    return (v << c) | (v >> (32 - c));
}

MOKSHA_FORCE_INLINE uint32_t load_le32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

MOKSHA_FORCE_INLINE void store_le32(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, 4);
}

MOKSHA_FORCE_INLINE void store_le64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, 8);
}

MOKSHA_FORCE_INLINE void chacha_qr(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) noexcept {
    a += b; d ^= a; d = rotl32(d, 16);
    c += d; b ^= c; b = rotl32(b, 12);
    a += b; d ^= a; d = rotl32(d, 8);
    c += d; b ^= c; b = rotl32(b, 7);
}

void chacha20_block(const uint32_t key[8], uint32_t counter, uint32_t nonce0,
                    uint32_t nonce1, uint32_t nonce2, uint8_t out_block[64]) noexcept {
    uint32_t state[16];
    uint32_t work[16];
    state[0]  = 0x61707865u;
    state[1]  = 0x3320646Eu;
    state[2]  = 0x79622D32u;
    state[3]  = 0x6B206574u;
    for (int i = 0; i < 8; ++i) state[4 + i] = key[i];
    state[12] = counter;
    state[13] = nonce0;
    state[14] = nonce1;
    state[15] = nonce2;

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
        store_le32(out_block + i * 4, work[i] + state[i]);
    }
}

void chacha20_xor_inplace(const uint32_t key[8], uint32_t nonce0, uint64_t nonce64,
                          uint32_t counter, uint8_t* buf, size_t len) noexcept {
    uint8_t block[64];
    const uint32_t n1 = static_cast<uint32_t>(nonce64 & 0xFFFFFFFFULL);
    const uint32_t n2 = static_cast<uint32_t>(nonce64 >> 32);
    while (len > 0) {
        chacha20_block(key, counter++, nonce0, n1, n2, block);
        const size_t chunk = (len < 64) ? len : 64;
        for (size_t i = 0; i < chunk; ++i) buf[i] ^= block[i];
        buf += chunk;
        len -= chunk;
    }
    volatile uint8_t* vb = block;
    for (size_t i = 0; i < sizeof(block); ++i) vb[i] = 0;
}

// ============================================================================
// Exact Constant-Time RFC 8439 Poly1305 Authenticator (26-bit limb radix)
// ============================================================================
struct Poly1305Ctx {
    uint32_t r[5]{};
    uint32_t s[4]{};
    uint32_t h[5]{};

    void init(const uint8_t key32[32]) noexcept {
        r[0] = (load_le32(key32 +  0)     ) & 0x3FFFFFFu;
        r[1] = (load_le32(key32 +  3) >> 2) & 0x3FFFF03u;
        r[2] = (load_le32(key32 +  6) >> 4) & 0x3FFC0FFu;
        r[3] = (load_le32(key32 +  9) >> 6) & 0x3F03FFFu;
        r[4] = (load_le32(key32 + 12) >> 8) & 0x00FFFFFu;

        s[0] = load_le32(key32 + 16);
        s[1] = load_le32(key32 + 20);
        s[2] = load_le32(key32 + 24);
        s[3] = load_le32(key32 + 28);
        for (int i = 0; i < 5; ++i) h[i] = 0;
    }

    void blocks(const uint8_t* m, size_t bytes, uint32_t hibit) noexcept {
        const uint32_t r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3], r4 = r[4];
        const uint32_t s1 = r1 * 5u, s2 = r2 * 5u, s3 = r3 * 5u, s4 = r4 * 5u;
        uint32_t h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3], h4 = h[4];

        while (bytes >= 16) {
            h0 += (load_le32(m +  0)     ) & 0x3FFFFFFu;
            h1 += (load_le32(m +  3) >> 2) & 0x3FFFFFFu;
            h2 += (load_le32(m +  6) >> 4) & 0x3FFFFFFu;
            h3 += (load_le32(m +  9) >> 6) & 0x3FFFFFFu;
            h4 += (load_le32(m + 12) >> 8) | (hibit << 24);

            const uint64_t d0 = uint64_t(h0) * r0 + uint64_t(h1) * s4 + uint64_t(h2) * s3 + uint64_t(h3) * s2 + uint64_t(h4) * s1;
            uint64_t       d1 = uint64_t(h0) * r1 + uint64_t(h1) * r0 + uint64_t(h2) * s4 + uint64_t(h3) * s3 + uint64_t(h4) * s2;
            uint64_t       d2 = uint64_t(h0) * r2 + uint64_t(h1) * r1 + uint64_t(h2) * r0 + uint64_t(h3) * s4 + uint64_t(h4) * s3;
            uint64_t       d3 = uint64_t(h0) * r3 + uint64_t(h1) * r2 + uint64_t(h2) * r1 + uint64_t(h3) * r0 + uint64_t(h4) * s4;
            uint64_t       d4 = uint64_t(h0) * r4 + uint64_t(h1) * r3 + uint64_t(h2) * r2 + uint64_t(h3) * r1 + uint64_t(h4) * r0;

            uint32_t c = static_cast<uint32_t>(d0 >> 26); h0 = static_cast<uint32_t>(d0) & 0x3FFFFFFu;
            d1 += c; c = static_cast<uint32_t>(d1 >> 26); h1 = static_cast<uint32_t>(d1) & 0x3FFFFFFu;
            d2 += c; c = static_cast<uint32_t>(d2 >> 26); h2 = static_cast<uint32_t>(d2) & 0x3FFFFFFu;
            d3 += c; c = static_cast<uint32_t>(d3 >> 26); h3 = static_cast<uint32_t>(d3) & 0x3FFFFFFu;
            d4 += c; c = static_cast<uint32_t>(d4 >> 26); h4 = static_cast<uint32_t>(d4) & 0x3FFFFFFu;
            h0 += c * 5u; c = h0 >> 26; h0 &= 0x3FFFFFFu;
            h1 += c;

            m     += 16;
            bytes -= 16;
        }

        h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3; h[4] = h4;
    }

    void update_padded(const uint8_t* data, size_t len) noexcept {
        const size_t full = len & ~size_t(15);
        if (full > 0) blocks(data, full, 1u);
        const size_t rem = len - full;
        if (rem > 0) {
            uint8_t pad[16]{};
            std::memcpy(pad, data + full, rem);
            blocks(pad, 16, 1u); // RFC 8439 §2.8 padded to 16-byte boundary with zeros
        }
    }

    void finish(uint8_t tag[16]) noexcept {
        uint32_t h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3], h4 = h[4];
        uint32_t c  = h1 >> 26; h1 &= 0x3FFFFFFu;
        h2 += c; c  = h2 >> 26; h2 &= 0x3FFFFFFu;
        h3 += c; c  = h3 >> 26; h3 &= 0x3FFFFFFu;
        h4 += c; c  = h4 >> 26; h4 &= 0x3FFFFFFu;
        h0 += c * 5u; c = h0 >> 26; h0 &= 0x3FFFFFFu;
        h1 += c;

        uint32_t g0 = h0 + 5u; c = g0 >> 26; g0 &= 0x3FFFFFFu;
        uint32_t g1 = h1 + c;  c = g1 >> 26; g1 &= 0x3FFFFFFu;
        uint32_t g2 = h2 + c;  c = g2 >> 26; g2 &= 0x3FFFFFFu;
        uint32_t g3 = h3 + c;  c = g3 >> 26; g3 &= 0x3FFFFFFu;
        uint32_t g4 = h4 + c - (1u << 26);

        const uint32_t mask = (g4 >> 31) - 1u;
        g0 &= mask; g1 &= mask; g2 &= mask; g3 &= mask;
        const uint32_t nmask = ~mask;
        h0 = (h0 & nmask) | g0;
        h1 = (h1 & nmask) | g1;
        h2 = (h2 & nmask) | g2;
        h3 = (h3 & nmask) | g3;
        h4 = (h4 & nmask) | (g4 & mask);

        const uint32_t w0 = (h0      ) | (h1 << 26);
        const uint32_t w1 = (h1 >>  6) | (h2 << 20);
        const uint32_t w2 = (h2 >> 12) | (h3 << 14);
        const uint32_t w3 = (h3 >> 18) | (h4 <<  8);

        uint64_t f = uint64_t(w0) + s[0]; store_le32(tag +  0, static_cast<uint32_t>(f));
        f = uint64_t(w1) + s[1] + (f >> 32); store_le32(tag +  4, static_cast<uint32_t>(f));
        f = uint64_t(w2) + s[2] + (f >> 32); store_le32(tag +  8, static_cast<uint32_t>(f));
        f = uint64_t(w3) + s[3] + (f >> 32); store_le32(tag + 12, static_cast<uint32_t>(f));
    }
};

void compute_aead_tag(const uint32_t dek[8], uint32_t shard_idx, uint64_t seg_id,
                      const uint8_t* aad, size_t aad_len,
                      const uint8_t* ct, size_t ct_len, uint8_t out_tag[16]) noexcept {
    uint8_t otk[64];
    chacha20_block(dek, 0u, shard_idx, static_cast<uint32_t>(seg_id & 0xFFFFFFFFULL),
                   static_cast<uint32_t>(seg_id >> 32), otk);

    Poly1305Ctx poly;
    poly.init(otk);
    poly.update_padded(aad, aad_len);
    poly.update_padded(ct, ct_len);
    uint8_t lens[16];
    store_le64(lens + 0, static_cast<uint64_t>(aad_len));
    store_le64(lens + 8, static_cast<uint64_t>(ct_len));
    poly.blocks(lens, 16, 1u);
    poly.finish(out_tag);

    volatile uint8_t* vo = otk;
    for (size_t i = 0; i < sizeof(otk); ++i) vo[i] = 0;
}

bool generate_ephemeral_dek(uint32_t out_key[8]) noexcept {
#if defined(_WIN32)
    // Dynamically resolve RtlGenRandom (SystemFunction036 in advapi32.dll) — CSPRNG with zero extra link deps!
    HMODULE adv = LoadLibraryA("advapi32.dll");
    if (adv) {
        using RtlGenRandomFn = BOOLEAN(WINAPI*)(PVOID, ULONG);
        // Via void* for the same reason as vk_loader.cpp: a direct FARPROC ->
        // function-pointer cast is rejected by MinGW and warned about by GCC.
        auto fn = reinterpret_cast<RtlGenRandomFn>(
            reinterpret_cast<void*>(GetProcAddress(adv, "SystemFunction036")));
        const BOOLEAN ok = fn ? fn(out_key, 32) : FALSE;
        FreeLibrary(adv);
        if (ok) return true;
    }
    return false;
#else
#if defined(__linux__) || defined(__ANDROID__)
    ssize_t gr = ::getrandom(out_key, 32, 0);
    if (gr == 32) return true;
#endif
    int fd = ::open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        ssize_t got = ::read(fd, out_key, 32);
        ::close(fd);
        if (got == 32) return true;
    }
    return false;
#endif
}

// Derive volatile boot/operator Master KEK so .dek on disk is NEVER raw plaintext DEK!
// On Linux, /proc/sys/kernel/random/boot_id lives purely in kernel RAM and vanishes on power-off;
// MOKSHA_DRAFTER_KEK allows an explicit operator KMS/HSM KEK override.
void derive_wrapping_kek(const char* log_dir, uint32_t shard_idx, uint32_t out_kek[8]) noexcept {
    uint64_t h0 = 0x6A09E667F3BCC908ULL;
    uint64_t h1 = 0xBB67AE8584CAA73BULL;
    uint64_t h2 = 0x3C6EF372FE94F82BULL;
    uint64_t h3 = 0xA54FF53A5F1D36F1ULL;

    auto absorb = [&](const void* data, size_t len) noexcept {
        h0 = fnv1a_64(data, len, h0);
        h1 = fnv1a_64(data, len, h1 ^ 0x9E3779B97F4A7C15ULL);
        h2 = fnv1a_64(data, len, h2 ^ 0xBF58476D1CE4E5B9ULL);
        h3 = fnv1a_64(data, len, h3 ^ 0x94D049BB133111EBULL);
    };

    if (const char* env_kek = std::getenv("MOKSHA_DRAFTER_KEK")) {
        absorb(env_kek, std::strlen(env_kek));
    }
#if defined(__linux__) || defined(__ANDROID__)
    int bfd = ::open("/proc/sys/kernel/random/boot_id", O_RDONLY);
    if (bfd >= 0) {
        char bid[64]{};
        const ssize_t n = ::read(bfd, bid, sizeof(bid));
        ::close(bfd);
        if (n > 0) absorb(bid, static_cast<size_t>(n));
    }
    const uid_t uid = ::geteuid();
    absorb(&uid, sizeof(uid));
#elif defined(_WIN32)
    DWORD vol_serial = 0;
    (void)GetVolumeInformationA(nullptr, nullptr, 0, &vol_serial, nullptr, nullptr, nullptr, 0);
    absorb(&vol_serial, sizeof(vol_serial));
#endif
    absorb(log_dir, std::strlen(log_dir));
    absorb(&shard_idx, sizeof(shard_idx));

    uint32_t seed_key[8] = {
        static_cast<uint32_t>(h0), static_cast<uint32_t>(h0 >> 32),
        static_cast<uint32_t>(h1), static_cast<uint32_t>(h1 >> 32),
        static_cast<uint32_t>(h2), static_cast<uint32_t>(h2 >> 32),
        static_cast<uint32_t>(h3), static_cast<uint32_t>(h3 >> 32)
    };
    uint8_t derived[64];
    chacha20_block(seed_key, 1u, shard_idx, 0x4D4F4B53u, 0x4B454B31u, derived);
    std::memcpy(out_kek, derived, 32);
    volatile uint8_t* vd = derived;
    for (size_t i = 0; i < sizeof(derived); ++i) vd[i] = 0;
}

void wrap_or_unwrap_dek(const char* log_dir, uint32_t shard_idx, const uint32_t in_dek[8],
                        uint32_t out_dek[8]) noexcept {
    uint32_t kek[8]{};
    derive_wrapping_kek(log_dir, shard_idx, kek);
    std::memcpy(out_dek, in_dek, 32);
    chacha20_xor_inplace(kek, shard_idx, 0xDEADBEEFCAFEBABEULL, 1u,
                         reinterpret_cast<uint8_t*>(out_dek), 32);
    volatile uint32_t* vk = kek;
    for (int i = 0; i < 8; ++i) vk[i] = 0;
}

#pragma pack(push, 1)
struct ShardFramePrefix {
    uint32_t payload_bytes;
    uint32_t shard_idx;
    uint64_t seg_id;
    uint64_t seq_id;
    uint32_t start_pos;
    uint32_t len;
};
#pragma pack(pop)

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

    d_model_                = d_model;
    model_hash_             = model_hash;
    quant_hash_             = quant_hash;
    cur_shard_idx_          = 0;
    last_step_provisional_  = false;

    const size_t h_bytes = static_cast<size_t>(kWindowW) * (d_model_ / 32) * sizeof(block_q8_0);
    slot_stride_         = align_up(sizeof(SegmentHeader) + h_bytes, 64);
    pool_bytes_          = align_up(slot_stride_ * (1 + kRingCap), kSectorSize);

    void* mem = pal::vm_alloc(pool_bytes_);
    if (!mem) return false;
    pool_mem_  = static_cast<uint8_t*>(mem);
    staging_   = reinterpret_cast<SegmentHeader*>(pool_mem_);
    ring_base_ = pool_mem_ + slot_stride_;
    std::memset(staging_, 0, slot_stride_);

    head_.store(0, std::memory_order_relaxed);
    tail_.store(0, std::memory_order_relaxed);
    stop_.store(false, std::memory_order_relaxed);
    segs_logged_.store(0, std::memory_order_relaxed);
    segs_dropped_.store(0, std::memory_order_relaxed);

#if defined(_WIN32)
    HANDLE th = CreateThread(nullptr, 0, &DrafterCapture::writer_thread_entry_win, this, 0, nullptr);
    if (!th) {
        pal::vm_free(pool_mem_, pool_bytes_);
        pool_mem_  = nullptr;
        staging_   = nullptr;
        ring_base_ = nullptr;
        return false;
    }
    writer_tid_ = reinterpret_cast<void*>(th);
#else
    if (pthread_create(&writer_tid_, nullptr, &DrafterCapture::writer_thread_entry, this) != 0) {
        pal::vm_free(pool_mem_, pool_bytes_);
        pool_mem_  = nullptr;
        staging_   = nullptr;
        ring_base_ = nullptr;
        return false;
    }
#endif
    writer_running_ = true;
    enabled_        = true;
    return true;
}

void DrafterCapture::wait_until_drained() noexcept {
    if (!writer_running_) return;
    for (;;) {
        const uint32_t h = head_.load(std::memory_order_acquire);
        const uint32_t t = tail_.load(std::memory_order_relaxed);
        if (h == t) break;
        pal::futex_wake_one(reinterpret_cast<volatile uint32_t*>(&tail_));
        pal::futex_wait(reinterpret_cast<volatile uint32_t*>(&head_), h);
    }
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
    if (pool_mem_) {
        pal::vm_free(pool_mem_, pool_bytes_);
        pool_mem_  = nullptr;
        staging_   = nullptr;
        ring_base_ = nullptr;
    }
    enabled_               = false;
    last_step_provisional_ = false;
}

void DrafterCapture::enqueue_staged() noexcept {
    if (!staging_ || staging_->len == 0) return;
    const uint32_t t = tail_.load(std::memory_order_relaxed);
    const uint32_t h = head_.load(std::memory_order_acquire);

    if ((t - h) >= kRingCap) {
        segs_dropped_.fetch_add(1, std::memory_order_relaxed);
        staging_->len          = 0;
        last_step_provisional_ = false;
        return;
    }

    last_seg_id_ = staging_->seg_id;
    const size_t active_bytes = sizeof(SegmentHeader) +
                                static_cast<size_t>(staging_->len) * (d_model_ / 32) * sizeof(block_q8_0);
    std::memcpy(slot_header(ring_base_, t % kRingCap), staging_, active_bytes);
    tail_.store(t + 1, std::memory_order_release);
    pal::futex_wake_one(reinterpret_cast<volatile uint32_t*>(&tail_));

    staging_->len              = 0;
    staging_->reject_mask      = 0;
    staging_->sibling_hit_mask = 0;
    last_step_provisional_     = false;
}

void DrafterCapture::flush_sequence() noexcept {
    if (!enabled_ || no_log_) return;
    enqueue_staged();
    last_seg_id_           = 0;
    last_step_provisional_ = false;
    wait_until_drained();
}

void DrafterCapture::record_verified_step(uint64_t seq_id, uint32_t seq_pos, int32_t cond_token,
                                          int32_t next_verified_token, const float* h_pre_lm,
                                          const float* raw_logits, uint32_t n_vocab,
                                          bool was_first_reject, int32_t drafted_token_if_reject,
                                          bool sibling_hit, bool provisional_next_token) noexcept {
    if (!enabled_ || no_log_ || !staging_) return;

    if (staging_->len > 0) {
        if (staging_->seq_id != seq_id || seq_pos != staging_->start_pos + staging_->len) {
            enqueue_staged();
            last_seg_id_ = 0;
        } else if (last_step_provisional_) {
            // Reconcile provisional greedy prediction from single-step moksha_decode_step with the
            // caller's actual sampled conditioning token fed on step seq_pos!
            staging_->tokens[staging_->len] = cond_token;
        } else if (staging_->tokens[staging_->len] != cond_token) {
            enqueue_staged();
            last_seg_id_ = 0;
        }
    }

    if (staging_->len == 0) {
        staging_->seg_id           = next_seg_id_++;
        staging_->prev_seg_id      = last_seg_id_;
        staging_->seq_id           = seq_id;
        staging_->start_pos        = seq_pos;
        staging_->d_model          = d_model_;
        staging_->reserved         = 0;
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
    last_step_provisional_ = provisional_next_token;

    const size_t q8_blocks = d_model_ / 32;
    get_optimal_kernels().quantize_q8_0(h_pre_lm, slot_h_q8(staging_) + static_cast<size_t>(idx) * q8_blocks,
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
    if (staging_->len >= kWindowW && !provisional_next_token) {
        enqueue_staged();
    } else if (staging_->len >= kWindowW && provisional_next_token) {
        // Flush on next step once tokens[kWindowW] has been reconciled (or on flush_sequence)!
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
    alignas(64) uint32_t wrapped_dek[8]{};
#if defined(__linux__) || defined(__ANDROID__)
    (void)::mlock(dek, sizeof(dek));
#elif defined(_WIN32)
    (void)VirtualLock(dek, sizeof(dek));
#endif

    std::FILE* sfp       = nullptr;
    std::FILE* ifp       = nullptr;
    uint64_t   shard_off = 0;

    auto open_shard = [&](uint32_t sidx) {
        if (sfp) { std::fclose(sfp); sfp = nullptr; }
        if (ifp) { std::fclose(ifp); ifp = nullptr; }
        shard_off = 0;
        if (!generate_ephemeral_dek(dek)) return;
        wrap_or_unwrap_dek(log_dir_, sidx, dek, wrapped_dek);

        char dek_path[300], shard_path[300], idx_path[300];
        std::snprintf(dek_path,   sizeof(dek_path),   "%s/shard_%06u.dek", log_dir_, sidx);
        std::snprintf(shard_path, sizeof(shard_path), "%s/shard_%06u.enc", log_dir_, sidx);
        std::snprintf(idx_path,   sizeof(idx_path),   "%s/shard_%06u.idx", log_dir_, sidx);

#if !defined(_WIN32)
        int kfd = ::open(dek_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (kfd >= 0) {
            const ssize_t kw = ::write(kfd, wrapped_dek, sizeof(wrapped_dek));
            (void)kw;
            ::close(kfd);
        }
        int sfd = ::open(shard_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (sfd >= 0) sfp = ::fdopen(sfd, "wb");
        int ifd = ::open(idx_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (ifd >= 0) ifp = ::fdopen(ifd, "wb");
#else
        if (std::FILE* kfp = std::fopen(dek_path, "wb")) {
            (void)std::fwrite(wrapped_dek, 1, sizeof(wrapped_dek), kfp);
            std::fclose(kfp);
            (void)_chmod(dek_path, _S_IREAD | _S_IWRITE);
        }
        sfp = std::fopen(shard_path, "wb");
        if (sfp) (void)_chmod(shard_path, _S_IREAD | _S_IWRITE);
        ifp = std::fopen(idx_path, "wb");
        if (ifp) (void)_chmod(idx_path, _S_IREAD | _S_IWRITE);
#endif
        volatile uint32_t* vw = wrapped_dek;
        for (int i = 0; i < 8; ++i) vw[i] = 0;
    };

    open_shard(cur_shard_idx_);
    const size_t enc_cap = align_up(slot_stride_ + sizeof(ShardFramePrefix) + 16, kSectorSize);
    uint8_t* enc_buf     = static_cast<uint8_t*>(pal::vm_alloc(enc_cap));

    for (;;) {
        uint32_t h = head_.load(std::memory_order_relaxed);
        uint32_t t = tail_.load(std::memory_order_acquire);
        if (h == t) {
            if (stop_.load(std::memory_order_acquire)) break;
            pal::futex_wait(reinterpret_cast<volatile uint32_t*>(&tail_), t);
            continue;
        }

        if (enc_buf && sfp) {
            const SegmentHeader* src = slot_header(ring_base_, h % kRingCap);
            const size_t pt_bytes    = sizeof(SegmentHeader) +
                                       static_cast<size_t>(src->len) * (src->d_model / 32) * sizeof(block_q8_0);
            const size_t frame_bytes = sizeof(ShardFramePrefix) + pt_bytes + 16;

            if (shard_off + frame_bytes > kMaxShardBytes) {
                open_shard(++cur_shard_idx_);
            }
            if (sfp) {
                ShardFramePrefix pfx{
                    static_cast<uint32_t>(pt_bytes),
                    cur_shard_idx_,
                    src->seg_id,
                    src->seq_id,
                    src->start_pos,
                    src->len
                };
                std::memcpy(enc_buf, &pfx, sizeof(pfx));
                uint8_t* ct_ptr = enc_buf + sizeof(pfx);
                std::memcpy(ct_ptr, src, pt_bytes);

                // RFC 8439 AEAD: Counter 1..N encrypts payload; Counter 0 derives one-time Poly1305 key!
                chacha20_xor_inplace(dek, cur_shard_idx_, src->seg_id, 1u, ct_ptr, pt_bytes);
                uint8_t* tag_ptr = ct_ptr + pt_bytes;
                compute_aead_tag(dek, cur_shard_idx_, src->seg_id,
                                 reinterpret_cast<const uint8_t*>(&pfx), sizeof(pfx),
                                 ct_ptr, pt_bytes, tag_ptr);

                if (std::fwrite(enc_buf, 1, frame_bytes, sfp) == frame_bytes) {
                    std::fflush(sfp);
                    ShardIndexRecord irec{
                        src->seg_id,
                        src->seq_id,
                        src->start_pos,
                        src->len,
                        shard_off,
                        static_cast<uint32_t>(frame_bytes)
                    };
                    if (ifp) {
                        (void)std::fwrite(&irec, 1, sizeof(irec), ifp);
                        std::fflush(ifp);
                    }
                    shard_off += frame_bytes;
                    segs_logged_.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        head_.store(h + 1, std::memory_order_release);
        pal::futex_wake_all(reinterpret_cast<volatile uint32_t*>(&head_));
    }

    if (enc_buf) pal::vm_free(enc_buf, enc_cap);
    if (sfp) std::fclose(sfp);
    if (ifp) std::fclose(ifp);

    volatile uint32_t* vdek = dek;
    for (int i = 0; i < 8; ++i) vdek[i] = 0;
#if defined(__linux__) || defined(__ANDROID__)
    (void)::munlock(dek, sizeof(dek));
#elif defined(_WIN32)
    (void)VirtualUnlock(dek, sizeof(dek));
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

    uint32_t wrapped_dek[8]{};
    uint32_t dek[8]{};
    std::FILE* kfp = std::fopen(dek_path, "rb");
    if (!kfp) return false;
    const size_t kgot = std::fread(wrapped_dek, 1, sizeof(wrapped_dek), kfp);
    std::fclose(kfp);
    if (kgot != sizeof(wrapped_dek)) return false;
    wrap_or_unwrap_dek(log_dir, shard_idx, wrapped_dek, dek);

    ShardIndexRecord irec{};
    std::FILE* ifp = std::fopen(idx_path, "rb");
    if (!ifp) return false;
    if (std::fseek(ifp, static_cast<long>(seg_ordinal * sizeof(irec)), SEEK_SET) != 0) {
        std::fclose(ifp);
        return false;
    }
    const size_t igot = std::fread(&irec, 1, sizeof(irec), ifp);
    std::fclose(ifp);
    if (igot != sizeof(irec) || irec.record_bytes <= sizeof(ShardFramePrefix) + sizeof(SegmentHeader) + 16 ||
        irec.record_bytes > (64ULL << 20)) {
        return false;
    }

    const size_t alloc_sz = align_up(irec.record_bytes, kSectorSize);
    uint8_t* frame = static_cast<uint8_t*>(pal::vm_alloc(alloc_sz));
    if (!frame) return false;

    std::FILE* sfp = std::fopen(shard_path, "rb");
    if (!sfp) {
        pal::vm_free(frame, alloc_sz);
        return false;
    }
    if (std::fseek(sfp, static_cast<long>(irec.byte_offset), SEEK_SET) != 0) {
        std::fclose(sfp);
        pal::vm_free(frame, alloc_sz);
        return false;
    }
    const size_t sgot = std::fread(frame, 1, irec.record_bytes, sfp);
    std::fclose(sfp);
    if (sgot != irec.record_bytes) {
        pal::vm_free(frame, alloc_sz);
        return false;
    }

    ShardFramePrefix pfx{};
    std::memcpy(&pfx, frame, sizeof(pfx));
    const size_t ct_bytes = irec.record_bytes - sizeof(ShardFramePrefix) - 16;
    bool valid = (pfx.payload_bytes == ct_bytes && pfx.shard_idx == shard_idx &&
                  pfx.seg_id == irec.seg_id && pfx.seq_id == irec.seq_id && pfx.len == irec.len &&
                  pfx.len > 0 && pfx.len <= kWindowW);

    if (valid) {
        uint8_t* ct_ptr        = frame + sizeof(ShardFramePrefix);
        const uint8_t* tag_ptr = ct_ptr + ct_bytes;
        uint8_t calc_tag[16];
        compute_aead_tag(dek, shard_idx, pfx.seg_id, frame, sizeof(ShardFramePrefix),
                         ct_ptr, ct_bytes, calc_tag);

        uint8_t diff = 0;
        for (int i = 0; i < 16; ++i) diff |= static_cast<uint8_t>(calc_tag[i] ^ tag_ptr[i]);
        valid = (diff == 0);

        if (valid) {
            chacha20_xor_inplace(dek, shard_idx, pfx.seg_id, 1u, ct_ptr, ct_bytes);
            const auto* hdr = reinterpret_cast<const SegmentHeader*>(ct_ptr);
            valid = (hdr->seg_id == irec.seg_id && hdr->seq_id == irec.seq_id &&
                     hdr->len == irec.len && hdr->d_model > 0 && (hdr->d_model % 32) == 0 &&
                     sizeof(SegmentHeader) + static_cast<size_t>(hdr->len) * (hdr->d_model / 32) * sizeof(block_q8_0) == ct_bytes);
            if (valid) {
                out_meta->seg_id      = hdr->seg_id;
                out_meta->seq_id      = hdr->seq_id;
                out_meta->start_pos   = hdr->start_pos;
                out_meta->len         = hdr->len;
                out_meta->reject_mask = hdr->reject_mask;
                out_meta->model_hash  = hdr->model_hash;
                out_meta->quant_hash  = hdr->quant_hash;
                std::memcpy(out_meta->tokens, hdr->tokens, sizeof(out_meta->tokens));
                std::memcpy(out_meta->log_z,  hdr->log_z,  sizeof(out_meta->log_z));
            }
        }
    }

    volatile uint32_t* vdek = dek;
    volatile uint32_t* vw   = wrapped_dek;
    for (int i = 0; i < 8; ++i) { vdek[i] = 0; vw[i] = 0; }
    pal::vm_free(frame, alloc_sz);
    return valid;
}

bool DrafterCapture::crypto_shred_shard(const char* log_dir, uint32_t shard_idx) noexcept {
    if (!log_dir) return false;
    char dek_path[300], shard_path[300], idx_path[300];
    std::snprintf(dek_path,   sizeof(dek_path),   "%s/shard_%06u.dek", log_dir, shard_idx);
    std::snprintf(shard_path, sizeof(shard_path), "%s/shard_%06u.enc", log_dir, shard_idx);
    std::snprintf(idx_path,   sizeof(idx_path),   "%s/shard_%06u.idx", log_dir, shard_idx);

#if !defined(_WIN32)
    int kfd = ::open(dek_path, O_WRONLY);
    if (kfd >= 0) {
        uint8_t zeros[32] = {};
        const ssize_t kw = ::write(kfd, zeros, sizeof(zeros));
        (void)kw;
        (void)::fsync(kfd);
        ::close(kfd);
    }
#else
    if (std::FILE* kfp = std::fopen(dek_path, "r+b")) {
        uint8_t zeros[32] = {};
        (void)std::fwrite(zeros, 1, sizeof(zeros), kfp);
        std::fflush(kfp);
        (void)_commit(_fileno(kfp));
        std::fclose(kfp);
    }
#endif
    const bool ok_dek   = (std::remove(dek_path) == 0);
    const bool ok_shard = (std::remove(shard_path) == 0);
    (void)std::remove(idx_path);
    return ok_dek || ok_shard;
}

} // namespace moksha
