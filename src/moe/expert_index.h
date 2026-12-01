#ifndef MOKSHA_MOE_EXPERT_INDEX_H
#define MOKSHA_MOE_EXPERT_INDEX_H

#include "src/core/arena.h"
#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"

namespace moksha {

struct ExpertSlice {
    uint64_t file_offset; // Exact byte offset in GGUF (or .moksha.bp)
    uint32_t byte_len;    // Exact raw tensor byte length of this slice
    GgmlType type;
};

struct ExpertEntry {
    ExpertSlice slices[3]; // [0]=gate (optional if RELU2), [1]=up, [2]=down
    bool        pinned_layer0;
};

class ExpertIndex {
public:
    ExpertIndex() noexcept = default;

    bool init(const GgufReader& gguf, const ModelHParams& hp, StaticArena& arena) noexcept;

    uint32_t n_layers() const noexcept { return n_layers_; }
    uint32_t n_experts() const noexcept { return n_experts_; }
    bool     has_gate() const noexcept { return has_gate_; }
    bool     slices_contiguous_in_file() const noexcept { return contiguous_in_file_; }

    // Canonical 64B-aligned sub-region offsets inside a 4096B-aligned P-slot (INV-3)
    size_t   region_offset(int idx) const noexcept { return region_off_[idx]; }
    size_t   region_bytes(int idx) const noexcept { return region_len_[idx]; }
    size_t   slot_bytes() const noexcept { return slot_bytes_; }
    uint64_t total_expert_bytes() const noexcept { return total_expert_bytes_; }

    const ExpertEntry& entry(uint32_t layer, uint32_t expert_id) const noexcept {
        return entries_[static_cast<size_t>(layer) * n_experts_ + expert_id];
    }

private:
    uint32_t     n_layers_           = 0;
    uint32_t     n_experts_          = 0;
    bool         has_gate_           = true;
    bool         contiguous_in_file_ = false;
    size_t       region_off_[3]{};
    size_t       region_len_[3]{};
    size_t       slot_bytes_         = 0;
    uint64_t     total_expert_bytes_ = 0;
    ExpertEntry* entries_            = nullptr;
};

} // namespace moksha

#endif // MOKSHA_MOE_EXPERT_INDEX_H
