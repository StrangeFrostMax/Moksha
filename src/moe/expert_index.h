#ifndef MOKSHA_MOE_EXPERT_INDEX_H
#define MOKSHA_MOE_EXPERT_INDEX_H

#include "src/core/arena.h"
#include "src/gguf/arch_registry.h"
#include "src/gguf/bitplane_pack.h"
#include "src/gguf/gguf_reader.h"

namespace moksha {

struct ExpertSlice {
    uint64_t file_offset; // Exact byte offset in GGUF
    uint64_t aligned_off; // 4096B-aligned sector envelope offset for O_DIRECT / IOCP
    uint32_t byte_len;    // Exact raw tensor byte length of this slice
    uint32_t aligned_len; // 4096B-aligned sector envelope length (clamped to file EOF)
    uint16_t lead_pad;    // file_offset - aligned_off (0..4095)
    uint32_t rows;        // ne[1]: outer dimension of this expert matrix
    uint32_t cols;        // ne[0]: innermost contiguous dimension
    GgmlType type;
};

struct ExpertEntry {
    ExpertSlice slices[3]; // [0]=gate (optional if RELU2), [1]=up, [2]=down
    uint64_t    bp_offset; // 4096B-aligned offset inside .moksha.bp sidecar (if attached)
    uint32_t    bp_plane0_bytes;
    uint32_t    bp_slot_bytes;
    bool        bp_two_plane;
    bool        pinned_layer0;
};

class ExpertIndex {
public:
    ExpertIndex() noexcept = default;
    ~ExpertIndex() noexcept { close_sidecar(); }

    bool init(const GgufReader& gguf, const ModelHParams& hp, StaticArena& arena) noexcept;

    // Wire optional .moksha.bp sidecar (validates magic + model_hash + quant_hash!)
    bool attach_sidecar(const char* sidecar_path, bool try_direct_io,
                        uint64_t expected_model_hash, uint64_t expected_quant_hash) noexcept;
    void close_sidecar() noexcept;

    uint32_t n_layers() const noexcept { return n_layers_; }
    uint32_t n_experts() const noexcept { return n_experts_; }
    bool     has_gate() const noexcept { return has_gate_; }
    bool     has_sidecar() const noexcept { return sidecar_active_; }
    bool     sidecar_is_two_plane() const noexcept { return sidecar_two_plane_; }
    size_t   sidecar_slot_bytes() const noexcept { return sidecar_slot_bytes_; }
    size_t   sidecar_plane0_bytes() const noexcept { return sidecar_plane0_bytes_; }
    const pal::FileHandle& sidecar_file() const noexcept { return sidecar_fh_; }

    // Canonical 64B-aligned sub-region offsets inside a 4096B-aligned P-slot (INV-3)
    size_t   region_offset(int idx) const noexcept { return region_off_[idx]; }
    size_t   region_bytes(int idx) const noexcept { return region_len_[idx]; }
    size_t   slot_bytes() const noexcept { return slot_bytes_; }
    uint64_t total_expert_bytes() const noexcept { return total_expert_bytes_; }

    const ExpertEntry& entry(uint32_t layer, uint32_t expert_id) const noexcept {
        return entries_[static_cast<size_t>(layer) * n_experts_ + expert_id];
    }

private:
    uint32_t        n_layers_             = 0;
    uint32_t        n_experts_            = 0;
    bool            has_gate_             = true;
    bool            sidecar_active_       = false;
    bool            sidecar_two_plane_    = false;
    size_t          sidecar_slot_bytes_   = 0;
    size_t          sidecar_plane0_bytes_ = 0;
    pal::FileHandle sidecar_fh_{-1, -1, nullptr, 0, false};

    size_t          region_off_[3]{};
    size_t          region_len_[3]{};
    size_t          slot_bytes_           = 0;
    uint64_t        total_expert_bytes_   = 0;
    ExpertEntry*    entries_              = nullptr;
};

} // namespace moksha

#endif // MOKSHA_MOE_EXPERT_INDEX_H
