#ifndef MOKSHA_VM_DRAFTER_CAPTURE_H
#define MOKSHA_VM_DRAFTER_CAPTURE_H

#include "src/core/types.h"
#include <atomic>
#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace moksha {

// ============================================================================
// Discard-Driven Offline Drafter Refresh Logger (v3.1 — docs/DRAFTER_REFRESH_SPEC.md)
//   - Non-overlapping W=64 verified sequence chunks (zero 20x write amplification!)
//   - Explicit +1 causal token alignment: tokens[len + 1]
//   - Raw pre-sampler top-32 logits (fp16) + exact log_z (fp32 logsumexp)
//   - Lock-free SPSC ring buffer (never blocks decode; drops & counts if full)
//   - RFC 8439 ChaCha20-Poly1305 AEAD (256-bit DEK + 16-byte Poly1305 MAC tag)
//   - KEK-wrapped ephemeral per-shard DEK + 256 MiB shard rotation + .idx + 0600 + crypto-shredding!
// ============================================================================
class DrafterCapture {
public:
    static constexpr uint32_t kWindowW       = 64;
    static constexpr uint32_t kTopK          = 32;
    static constexpr uint32_t kRingCap       = 16;
    static constexpr uint32_t kMaxDim        = 65536;
    static constexpr uint64_t kMaxShardBytes = (256ULL << 20);

    #pragma pack(push, 1)
    struct ShardIndexRecord {
        uint64_t seg_id;
        uint64_t seq_id;
        uint32_t start_pos;
        uint32_t len;
        uint64_t byte_offset;
        uint32_t record_bytes;
    };
    #pragma pack(pop)

    struct DecryptedSegmentMeta {
        uint64_t seg_id;
        uint64_t seq_id;
        uint32_t start_pos;
        uint32_t len;
        int32_t  tokens[kWindowW + 1];
        float    log_z[kWindowW];
        uint64_t reject_mask;
        uint64_t model_hash;
        uint64_t quant_hash;
    };

    DrafterCapture() noexcept = default;
    ~DrafterCapture() noexcept { shutdown(); }

    DrafterCapture(const DrafterCapture&) = delete;
    DrafterCapture& operator=(const DrafterCapture&) = delete;

    bool init(const char* log_dir, uint32_t d_model, uint64_t model_hash,
              uint64_t quant_hash, bool session_no_log) noexcept;
    void shutdown() noexcept;

    void record_verified_step(uint64_t seq_id, uint32_t seq_pos, int32_t cond_token,
                              int32_t next_verified_token, const float* h_pre_lm,
                              const float* raw_logits, uint32_t n_vocab,
                              bool was_first_reject, int32_t drafted_token_if_reject,
                              bool sibling_hit, bool provisional_next_token = false) noexcept;

    void flush_sequence() noexcept;

    // Offline trainer / verification reader: verifies Poly1305 MAC & decrypts seg_ordinal in shard_idx!
    // Returns false if tampered, truncated, or after crypto_shred_shard() destroys the wrapped DEK!
    static bool read_and_decrypt_segment(const char* log_dir, uint32_t shard_idx,
                                         uint32_t seg_ordinal, DecryptedSegmentMeta* out_meta) noexcept;

    // Hard TTL Crypto-Shredding (§9.5): zeroizes, fsyncs & unlinks .dek, .enc, and .idx!
    static bool crypto_shred_shard(const char* log_dir, uint32_t shard_idx) noexcept;

    uint64_t segments_logged() const noexcept {
        return segs_logged_.load(std::memory_order_relaxed);
    }
    uint64_t segments_dropped() const noexcept {
        return segs_dropped_.load(std::memory_order_relaxed);
    }

private:
    #pragma pack(push, 1)
    struct SegmentHeader {
        uint64_t seg_id;
        uint64_t prev_seg_id;
        uint64_t seq_id;
        uint32_t start_pos;
        uint32_t len;
        uint32_t d_model;
        uint32_t reserved;
        int32_t  tokens[kWindowW + 1];
        int32_t  topk_ids[kWindowW * kTopK];
        uint16_t topk_logits[kWindowW * kTopK];
        float    log_z[kWindowW];
        uint64_t reject_mask;
        uint64_t sibling_hit_mask;
        int32_t  drafted_tokens[kWindowW];
        uint64_t quant_hash;
        uint64_t model_hash;
    };
    #pragma pack(pop)

#if defined(_WIN32)
    static unsigned long __stdcall writer_thread_entry_win(void* raw) noexcept;
    void*                 writer_tid_     = nullptr;
#else
    static void*          writer_thread_entry(void* raw) noexcept;
    pthread_t             writer_tid_{};
#endif
    void                  writer_loop() noexcept;
    void                  enqueue_staged() noexcept;
    void                  wait_until_drained() noexcept;

    SegmentHeader* slot_header(uint8_t* base, size_t idx) const noexcept {
        return reinterpret_cast<SegmentHeader*>(base + idx * slot_stride_);
    }
    block_q8_0* slot_h_q8(SegmentHeader* hdr) const noexcept {
        return reinterpret_cast<block_q8_0*>(reinterpret_cast<uint8_t*>(hdr) + sizeof(SegmentHeader));
    }

    bool                  enabled_                = false;
    bool                  no_log_                 = false;
    bool                  writer_running_         = false;
    bool                  last_step_provisional_  = false;
    char                  log_dir_[256]{};
    uint32_t              d_model_                = 0;
    uint32_t              cur_shard_idx_          = 0;
    size_t                slot_stride_            = 0;
    size_t                pool_bytes_             = 0;
    uint64_t              model_hash_             = 0;
    uint64_t              quant_hash_             = 0;

    uint64_t              next_seg_id_            = 1;
    uint64_t              last_seg_id_            = 0;
    uint8_t*              pool_mem_               = nullptr;
    SegmentHeader*        staging_                = nullptr;
    uint8_t*              ring_base_              = nullptr;

    MOKSHA_ALIGN64 std::atomic<uint32_t> head_{0};
    MOKSHA_ALIGN64 std::atomic<uint32_t> tail_{0};
    MOKSHA_ALIGN64 std::atomic<bool>     stop_{false};
    MOKSHA_ALIGN64 std::atomic<uint64_t> segs_logged_{0};
    MOKSHA_ALIGN64 std::atomic<uint64_t> segs_dropped_{0};
};

} // namespace moksha

#endif // MOKSHA_VM_DRAFTER_CAPTURE_H
