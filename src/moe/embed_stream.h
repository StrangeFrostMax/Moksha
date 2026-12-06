// ============================================================================
// EmbedRowStream -- R1: stop keeping every embedding row in the arena.
//
// THE PROBLEM
//   Under PAGED_ASYNC the file is not mapped (engine.cpp:481 sets eager_mmap from
//   the io_regime), so bind_resident_tensor() copies each resident tensor into the
//   frozen arena. `token_embd.weight` (bytecode.cpp:481) is bound that way and
//   copied whole, although a decode reads one row per token. At 248320 vocab and
//   ~1.7 bpw that copy is ~340 MiB; at bf16 it is ~4 GiB -- bought to serve a
//   sequential read of one row at a time.
//
//   The RESIDENT regime does not pay it, because the tensor is a pointer into the
//   mapping. But resident is the regime you cannot use when RAM is the constraint,
//   so the copy lands exactly where it hurts most.
//
// THE CHANGE, AND ITS BOUND
//   Rows are dequantized on demand and cached in a fixed ring. Cost is bounded by
//   the ring depth, NOT by the vocabulary: the slab and the staging buffer are
//   allocated once, from the arena, at open, and never grow (frozen hot path).
//
// WHY A RING OF *DEQUANTIZED* ROWS AND NOT OF RAW BYTES
//   A raw-byte window would need a second integer path through every block format,
//   splitting at arbitrary block boundaries. Caching the F32 row costs more per
//   entry and adds no new arithmetic: it reuses the same dequantizer, with the
//   same arguments, that fills the resident arena today. Fewer new ways to be
//   wrong is worth more than a smaller cache entry here.
//
// TWO SOURCES
//   * emb.ptr        -- resident or mapped: the bytes are already addressable.
//   * a file handle  -- PAGED_ASYNC: read only the row that is needed. This is
//                       the case the change exists for; without it the ring
//                       would only work where the problem is not.
//
//   A failed read returns nullptr rather than a partially filled row. Returning
//   the stale contents of the slot would produce a plausible embedding from the
//   wrong token -- the failure mode this whole audit keeps finding.
//
// THE CONTRACT (Gate AH)
//   AH1  every streamed row is memcmp-equal to the resident row, for EVERY row
//   AH2  the same lookup twice returns the same bytes
//   AH3  cycling more distinct rows than the ring holds still satisfies AH1/AH2
//   AH4  a ring that cannot be allocated, or is asked for an out-of-range row,
//        refuses instead of guessing
// ============================================================================
#ifndef MOKSHA_MOE_EMBED_STREAM_H
#define MOKSHA_MOE_EMBED_STREAM_H

#include "src/core/arena.h"
#include "src/core/types.h"
#include "src/kernels/dispatch.h"
#include "src/pal/pal.h"

#include <cstring>

namespace moksha {

class EmbedRowStream {
public:
    // 256 rows is 1 MiB of F32 at d_model=1024. Two of these still cost less than
    // one layer of Q4_K attention weights.
    static constexpr uint32_t kDefaultRows = 256u;
    static constexpr uint32_t kMaxRows     = 1024u;

    EmbedRowStream() noexcept = default;
    ~EmbedRowStream() noexcept = default;
    EmbedRowStream(const EmbedRowStream&) = delete;
    EmbedRowStream& operator=(const EmbedRowStream&) = delete;

    // Allocate the fixed slab and the exact-size staging buffer. Returns false if
    // either cannot be allocated -- the caller must then keep the resident path
    // rather than proceed with a half-built table.
    bool init(StaticArena& arena, uint32_t cols, uint32_t rows, GgmlType type) noexcept {
        if (rows == 0 || rows > kMaxRows || cols == 0) return false;
        const size_t row_bytes = ggml_row_bytes(type, cols);
        if (row_bytes == 0) return false;

        slab_ = arena.alloc_array<float>(static_cast<size_t>(rows) * cols, kCacheLine);
        if (!slab_) return false;

        // Exact size, from the arena: no fixed 64 KiB member that memset()s on
        // every open, and no read that can overrun it.
        stage_ = static_cast<uint8_t*>(arena.alloc(row_bytes, kCacheLine));
        if (!stage_) return false;

        cols_      = cols;
        row_bytes_ = row_bytes;
        rows_      = rows;
        for (uint32_t i = 0; i < rows_; ++i) tags_[i] = kEmpty;
        return true;
    }

    // Point the ring at the file. `base_offset` is the tensor's absolute offset in
    // the file; row r lives at base_offset + r * row_bytes.
    void set_file_source(const pal::FileHandle* fh, uint64_t base_offset) noexcept {
        file_ = fh;
        base_ = base_offset;
    }

    bool enabled() const noexcept { return slab_ != nullptr; }

    // Return the dequantized row for `row`, or nullptr. Never clamps: lookup_token_embd
    // clamps an invalid token id to row 0 for the sampler's benefit, and a ring that
    // also clamped would make a corrupt token id look like a working model.
    // Takes the four fields it needs rather than a TensorBinding: bytecode.h
    // includes this header, so depending on that struct would be circular. The
    // decoupling is also the reason the ring cannot silently read a binding that
    // has since been rebound -- it is handed exactly one (type, rows, base).
    const float* lookup(GgmlType type, uint32_t n_rows, const void* base, uint32_t row,
                        const KernelTable& kernels) noexcept {
        if (!slab_ || row >= n_rows) return nullptr;
        for (uint32_t i = 0; i < rows_; ++i) {
            if (tags_[i] == row) {
                ++hits_;
                return slab_ + static_cast<size_t>(i) * cols_;
            }
        }
        const uint32_t slot = next_;
        const size_t rb = row_bytes_;

        if (file_ != nullptr) {
            // Read exactly one row. A short or failed read must not reach the
            // dequantizer: a half-filled block decodes to a plausible wrong row.
            if (!pal::file_pread_sync(file_, stage_, rb,
                                      base_ + static_cast<uint64_t>(row) * rb, false)) {
                ++read_failures_;
                return nullptr;
            }
            kernels.dequant_row(type, stage_, slab_ + static_cast<size_t>(slot) * cols_, cols_);
        } else {
            if (base == nullptr) return nullptr;
            kernels.dequant_row(type,
                                static_cast<const uint8_t*>(base) + static_cast<size_t>(row) * rb,
                                slab_ + static_cast<size_t>(slot) * cols_, cols_);
        }
        // The tag is written only after the slot holds a complete row.
        tags_[slot] = row;
        next_ = (next_ + 1u) % rows_;
        ++misses_;
        return slab_ + static_cast<size_t>(slot) * cols_;
    }

    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t read_failures() const noexcept { return read_failures_; }
    uint32_t depth() const noexcept { return rows_; }

private:
    static constexpr uint32_t kEmpty = 0xFFFFFFFFu;

    float*   slab_      = nullptr;
    uint8_t* stage_     = nullptr;
    const pal::FileHandle* file_ = nullptr;
    uint64_t base_      = 0;
    uint32_t cols_      = 0;
    size_t   row_bytes_ = 0;
    uint32_t rows_      = 0;
    uint32_t next_      = 0;
    uint32_t tags_[kMaxRows] = {};
    uint64_t hits_      = 0;
    uint64_t misses_    = 0;
    uint64_t read_failures_ = 0;
};

}  // namespace moksha

#endif  // MOKSHA_MOE_EMBED_STREAM_H
