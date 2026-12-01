#ifndef MOKSHA_GGUF_BITPLANE_PACK_H
#define MOKSHA_GGUF_BITPLANE_PACK_H

#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"

namespace moksha {

// ============================================================================
// .moksha.bp Prefix-Bitplane Sidecar Format (PagedMoE / DuoRate / NestQuant)
// Coalesces scattered (gate, up, down) expert slices into a single 4096B-aligned
// contiguous record per (layer, expert), optionally split into:
//   Plane 0 (Scales + Top 2 MSB bits) -> ~53% bytes for emergency cold-miss turbo
//   Plane 1 (Refinement 2 LSB bits)   -> ~47% bytes for exact 4-bit upgrade
// ============================================================================
#pragma pack(push, 1)
struct BitplaneFileHeader {
    char     magic[8];        // "MOKSHABP"
    uint32_t version;         // 1
    uint32_t flags;           // bit 0: 1 = two-plane split, 0 = lossless contiguous coalesce
    uint64_t model_hash;
    uint64_t quant_hash;
    uint32_t n_layers;
    uint32_t n_experts;
    uint64_t slot_bytes;      // 4096B-aligned full expert byte footprint
    uint64_t plane0_bytes;    // 4096B-aligned Plane 0 byte footprint
    uint64_t data_offset;     // 4096B-aligned start of expert records
};

struct BitplaneEntryDesc {
    uint64_t abs_offset;      // 4096B-aligned file offset of expert record
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t reserved;
};
#pragma pack(pop)

// Transcode a GGUF MoE model into a 4096B-aligned contiguous/bitplane .moksha.bp file
bool build_bitplane_sidecar(const char* gguf_path, const char* out_bp_path, bool split_two_planes) noexcept;

// Reconstruct Q4_0 blocks from Plane0 (+ optional Plane1; if plane1 == nullptr, reconstructs 2-bit MSB!)
void reconstruct_q4_0_from_bitplanes(const uint8_t* plane0, const uint8_t* plane1,
                                     block_q4_0* out_blocks, size_t n_blocks) noexcept;

// Upgrade an existing Plane0-only Q4_0 block array in place using Plane1 (2-bit LSB refinement)
// Achieves 100% bit-identical Q4_0 reconstruction without re-reading Plane0!
void upgrade_q4_0_with_plane1(const uint8_t* plane1, block_q4_0* inout_blocks, size_t n_blocks) noexcept;

} // namespace moksha

#endif // MOKSHA_GGUF_BITPLANE_PACK_H
