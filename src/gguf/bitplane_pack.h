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
static constexpr uint32_t kBpFlagTwoPlane = 1u; // bit 0: 2-plane MSB+LSB split active on >= 1 entry
static constexpr uint32_t kBpFlagDenseFfn = 2u; // bit 1: Dense FFN sidecar (1 coalesced FFN record/layer)

#pragma pack(push, 1)
struct BitplaneFileHeader {
    char     magic[8];        // "MOKSHABP"
    uint32_t version;         // 2 (per-entry mixed-quant & Q4_0 + Q4_K 2-plane support; MoE + Dense)
    uint32_t flags;           // kBpFlagTwoPlane | kBpFlagDenseFfn
    uint64_t model_hash;
    uint64_t quant_hash;
    uint32_t n_layers;        // hp.n_layers + hp.nextn_predict_layers (MoE) or hp.n_layers (Dense)
    uint32_t n_experts;       // hp.n_experts (MoE) or 1 (Dense FFN)
    uint64_t slot_bytes;      // Max 4096B-aligned full entry byte footprint across all entries
    uint64_t plane0_bytes;    // Max 4096B-aligned Plane 0 byte footprint across all entries
    uint64_t data_offset;     // 4096B-aligned start of records
};

struct BitplaneEntryDesc {
    uint64_t abs_offset;      // 4096B-aligned file offset of expert record
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t plane0_bytes;    // 4096B-aligned Plane 0 footprint for this expert
    uint32_t slot_bytes;      // 4096B-aligned full footprint (plane0 + plane1) for this expert
    uint32_t entry_flags;     // bit 0: 1 = two-plane split active for this expert
};
#pragma pack(pop)

// Transcode a GGUF MoE or Dense model into a 4096B-aligned contiguous/bitplane .moksha.bp file
bool build_bitplane_sidecar(const char* gguf_path, const char* out_bp_path, bool split_two_planes,
                            bool* out_any_two_plane = nullptr) noexcept;

// Split Q4_0 / Q4_K blocks into Plane0 (scales + 2-bit MSBs) and Plane1 (2-bit LSBs)
void split_q4_0_to_bitplanes(const block_q4_0* src, size_t n_blocks, uint8_t* p0, uint8_t* p1) noexcept;
void split_q4_K_to_bitplanes(const block_q4_K* src, size_t n_blocks, uint8_t* p0, uint8_t* p1) noexcept;

// Reconstruct Q4_0 blocks from Plane0 (+ optional Plane1; if plane1 == nullptr, reconstructs 2-bit MSB!)
void reconstruct_q4_0_from_bitplanes(const uint8_t* plane0, const uint8_t* plane1,
                                     block_q4_0* out_blocks, size_t n_blocks) noexcept;

// Upgrade an existing Plane0-only Q4_0 block array in place using Plane1 (2-bit LSB refinement)
// Achieves 100% bit-identical Q4_0 reconstruction without re-reading Plane0!
void upgrade_q4_0_with_plane1(const uint8_t* plane1, block_q4_0* inout_blocks, size_t n_blocks) noexcept;

// Reconstruct Q4_K super-blocks from Plane0 (+ optional Plane1; if plane1 == nullptr, reconstructs 2-bit MSB!)
void reconstruct_q4_K_from_bitplanes(const uint8_t* plane0, const uint8_t* plane1,
                                     block_q4_K* out_blocks, size_t n_blocks) noexcept;

// Upgrade an existing Plane0-only Q4_K block array in place using Plane1 (2-bit LSB refinement)
void upgrade_q4_K_with_plane1(const uint8_t* plane1, block_q4_K* inout_blocks, size_t n_blocks) noexcept;

} // namespace moksha

#endif // MOKSHA_GGUF_BITPLANE_PACK_H
