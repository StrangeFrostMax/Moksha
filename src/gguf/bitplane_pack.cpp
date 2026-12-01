#include "src/gguf/bitplane_pack.h"
#include <cstdio>

namespace moksha {

namespace {

void split_q4_0_to_bitplanes(const block_q4_0* src, size_t n_blocks, uint8_t* p0, uint8_t* p1) noexcept {
    // Plane 0 layout per block (10 bytes): [uint16_t d (2B)] + [packed 2-bit MSBs of 32 weights (8B)]
    // Plane 1 layout per block (8 bytes):  [packed 2-bit LSBs of 32 weights (8B)]
    // Total = 18 bytes == sizeof(block_q4_0) -> 100% lossless when p0 + p1 are recombined!
    for (size_t b = 0; b < n_blocks; ++b) {
        std::memcpy(p0 + b * 10, &src[b].d, 2);
        uint8_t* msb_out = p0 + b * 10 + 2;
        uint8_t* lsb_out = p1 + b * 8;
        for (size_t j = 0; j < 8; ++j) {
            const uint8_t b0 = src[b].qs[2 * j + 0];
            const uint8_t b1 = src[b].qs[2 * j + 1];
            const uint8_t w0 = b0 & 0x0F;
            const uint8_t w1 = (b0 >> 4) & 0x0F;
            const uint8_t w2 = b1 & 0x0F;
            const uint8_t w3 = (b1 >> 4) & 0x0F;

            msb_out[j] = static_cast<uint8_t>(((w0 >> 2) & 0x3) | (((w1 >> 2) & 0x3) << 2) |
                                              (((w2 >> 2) & 0x3) << 4) | (((w3 >> 2) & 0x3) << 6));
            lsb_out[j] = static_cast<uint8_t>((w0 & 0x3) | ((w1 & 0x3) << 2) |
                                              ((w2 & 0x3) << 4) | ((w3 & 0x3) << 6));
        }
    }
}

} // namespace

void reconstruct_q4_0_from_bitplanes(const uint8_t* plane0, const uint8_t* plane1,
                                     block_q4_0* out_blocks, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        std::memcpy(&out_blocks[b].d, plane0 + b * 10, 2);
        const uint8_t* msb_in = plane0 + b * 10 + 2;
        const uint8_t* lsb_in = plane1 ? (plane1 + b * 8) : nullptr;
        for (size_t j = 0; j < 8; ++j) {
            const uint8_t m = msb_in[j];
            // When plane1 is absent (emergency cold-miss 2-bit turbo), center each 2-bit bucket (+1)
            const uint8_t l = lsb_in ? lsb_in[j] : 0x55u;
            const uint8_t w0 = static_cast<uint8_t>(((m & 0x3) << 2) | (l & 0x3));
            const uint8_t w1 = static_cast<uint8_t>((((m >> 2) & 0x3) << 2) | ((l >> 2) & 0x3));
            const uint8_t w2 = static_cast<uint8_t>((((m >> 4) & 0x3) << 2) | ((l >> 4) & 0x3));
            const uint8_t w3 = static_cast<uint8_t>((((m >> 6) & 0x3) << 2) | ((l >> 6) & 0x3));
            out_blocks[b].qs[2 * j + 0] = static_cast<uint8_t>(w0 | (w1 << 4));
            out_blocks[b].qs[2 * j + 1] = static_cast<uint8_t>(w2 | (w3 << 4));
        }
    }
}

void upgrade_q4_0_with_plane1(const uint8_t* plane1, block_q4_0* inout_blocks, size_t n_blocks) noexcept {
    if (!plane1 || !inout_blocks) return;
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* lsb_in = plane1 + b * 8;
        for (size_t j = 0; j < 8; ++j) {
            const uint8_t b0 = inout_blocks[b].qs[2 * j + 0];
            const uint8_t b1 = inout_blocks[b].qs[2 * j + 1];
            const uint8_t l  = lsb_in[j];

            const uint8_t w0 = static_cast<uint8_t>((b0 & 0x0Cu) | (l & 0x03u));
            const uint8_t w1 = static_cast<uint8_t>(((b0 >> 4) & 0x0Cu) | ((l >> 2) & 0x03u));
            const uint8_t w2 = static_cast<uint8_t>((b1 & 0x0Cu) | ((l >> 4) & 0x03u));
            const uint8_t w3 = static_cast<uint8_t>(((b1 >> 4) & 0x0Cu) | ((l >> 6) & 0x03u));

            inout_blocks[b].qs[2 * j + 0] = static_cast<uint8_t>(w0 | (w1 << 4));
            inout_blocks[b].qs[2 * j + 1] = static_cast<uint8_t>(w2 | (w3 << 4));
        }
    }
}

bool build_bitplane_sidecar(const char* gguf_path, const char* out_bp_path, bool split_two_planes) noexcept {
    GgufReader gguf;
    if (!gguf.open(gguf_path, true, false)) return false;

    ModelHParams hp{};
    if (!parse_model_hparams(gguf, &hp) || !hp.is_moe()) return false;

    // Inspect first MoE layer to determine per-expert slice sizes
    const bool     has_gate  = (hp.act_kind != ActKind::RELU2);
    const uint32_t first_moe = hp.n_dense_lead_layers;
    char name_g[96], name_u[96], name_d[96];
    std::snprintf(name_g, sizeof(name_g), "blk.%u.ffn_gate_exps.weight", first_moe);
    std::snprintf(name_u, sizeof(name_u), "blk.%u.ffn_up_exps.weight", first_moe);
    std::snprintf(name_d, sizeof(name_d), "blk.%u.ffn_down_exps.weight", first_moe);

    const GgufTensorInfo* tg = has_gate ? gguf.find_tensor(name_g) : nullptr;
    const GgufTensorInfo* tu = gguf.find_tensor(name_u);
    const GgufTensorInfo* td = gguf.find_tensor(name_d);
    bool packed_3d = (tu && td && (!has_gate || tg));
    if (!packed_3d) {
        std::snprintf(name_g, sizeof(name_g), "blk.%u.ffn_gate.0.weight", first_moe);
        std::snprintf(name_u, sizeof(name_u), "blk.%u.ffn_up.0.weight", first_moe);
        std::snprintf(name_d, sizeof(name_d), "blk.%u.ffn_down.0.weight", first_moe);
        tg = has_gate ? gguf.find_tensor(name_g) : nullptr;
        tu = gguf.find_tensor(name_u);
        td = gguf.find_tensor(name_d);
        if (!tu || !td || (has_gate && !tg)) return false;
    }

    const size_t g_bytes = !has_gate ? 0
                           : (packed_3d ? static_cast<size_t>(tg->byte_size / hp.n_experts)
                                        : static_cast<size_t>(tg->byte_size));
    const size_t u_bytes = packed_3d ? static_cast<size_t>(tu->byte_size / hp.n_experts)
                                     : static_cast<size_t>(tu->byte_size);
    const size_t d_bytes = packed_3d ? static_cast<size_t>(td->byte_size / hp.n_experts)
                                     : static_cast<size_t>(td->byte_size);

    const bool can_bitplane = split_two_planes && (!has_gate || tg->type == GgmlType::Q4_0) &&
                              (tu->type == GgmlType::Q4_0) && (td->type == GgmlType::Q4_0);
    const size_t raw_sum = g_bytes + u_bytes + d_bytes;
    const size_t p0_bytes = can_bitplane ? align_up((raw_sum / 18) * 10, kSectorSize)
                                         : align_up(raw_sum, kSectorSize);
    const size_t p1_bytes = can_bitplane ? align_up((raw_sum / 18) * 8, kSectorSize) : 0;
    const size_t slot_bytes = p0_bytes + p1_bytes;

    const size_t n_entries = static_cast<size_t>(hp.n_layers) * hp.n_experts;
    const size_t data_off  = align_up(sizeof(BitplaneFileHeader) + n_entries * sizeof(BitplaneEntryDesc),
                                      kSectorSize);

    FILE* fp = std::fopen(out_bp_path, "wb");
    if (!fp) return false;

    BitplaneFileHeader hdr{};
    std::memcpy(hdr.magic, "MOKSHABP", 8);
    hdr.version      = 1;
    hdr.flags        = can_bitplane ? 1u : 0u;
    hdr.model_hash   = gguf.model_hash();
    hdr.quant_hash   = gguf.quant_hash();
    hdr.n_layers     = hp.n_layers;
    hdr.n_experts    = hp.n_experts;
    hdr.slot_bytes   = slot_bytes;
    hdr.plane0_bytes = p0_bytes;
    hdr.data_offset  = data_off;

    const auto write_exact = [](const void* buf, size_t elem_sz, size_t cnt, FILE* f) noexcept -> bool {
        return cnt == 0 || std::fwrite(buf, elem_sz, cnt, f) == cnt;
    };

    if (!write_exact(&hdr, sizeof(hdr), 1, fp)) {
        std::fclose(fp);
        std::remove(out_bp_path);
        return false;
    }

    const size_t scratch_bytes = slot_bytes + align_up(raw_sum, kSectorSize) +
                                 align_up(n_entries * sizeof(BitplaneEntryDesc), kSectorSize);
    void* scratch = pal::vm_alloc(scratch_bytes);
    if (!scratch) {
        std::fclose(fp);
        std::remove(out_bp_path);
        return false;
    }
    auto* raw_buf   = static_cast<uint8_t*>(scratch);
    auto* slot_buf  = raw_buf + align_up(raw_sum, kSectorSize);
    auto* descs     = reinterpret_cast<BitplaneEntryDesc*>(slot_buf + slot_bytes);
    std::memset(descs, 0, n_entries * sizeof(BitplaneEntryDesc));

    uint64_t cur_off = data_off;
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        if (!hp.layer_is_moe(l)) continue;
        for (uint32_t e = 0; e < hp.n_experts; ++e) {
            BitplaneEntryDesc& d = descs[static_cast<size_t>(l) * hp.n_experts + e];
            d.abs_offset = cur_off;
            d.gate_bytes = static_cast<uint32_t>(g_bytes);
            d.up_bytes   = static_cast<uint32_t>(u_bytes);
            d.down_bytes = static_cast<uint32_t>(d_bytes);
            cur_off += slot_bytes;
        }
    }
    bool io_ok = write_exact(descs, sizeof(BitplaneEntryDesc), n_entries, fp);

    // Pad header up to 4096B data_offset
    const size_t cur_pos = sizeof(hdr) + n_entries * sizeof(BitplaneEntryDesc);
    if (io_ok && data_off > cur_pos) {
        std::memset(slot_buf, 0, data_off - cur_pos);
        io_ok = write_exact(slot_buf, 1, data_off - cur_pos, fp);
    }

    for (uint32_t l = 0; l < hp.n_layers && io_ok; ++l) {
        if (!hp.layer_is_moe(l)) continue;
        for (uint32_t e = 0; e < hp.n_experts && io_ok; ++e) {
            uint64_t off_g = 0, off_u = 0, off_d = 0;
            if (packed_3d) {
                if (has_gate) {
                    std::snprintf(name_g, sizeof(name_g), "blk.%u.ffn_gate_exps.weight", l);
                    const auto* tg = gguf.find_tensor(name_g);
                    if (!tg) { io_ok = false; break; }
                    off_g = tg->abs_offset + static_cast<uint64_t>(e) * g_bytes;
                }
                std::snprintf(name_u, sizeof(name_u), "blk.%u.ffn_up_exps.weight", l);
                std::snprintf(name_d, sizeof(name_d), "blk.%u.ffn_down_exps.weight", l);
                const auto* tu = gguf.find_tensor(name_u);
                const auto* td = gguf.find_tensor(name_d);
                if (!tu || !td) { io_ok = false; break; }
                off_u = tu->abs_offset + static_cast<uint64_t>(e) * u_bytes;
                off_d = td->abs_offset + static_cast<uint64_t>(e) * d_bytes;
            } else {
                if (has_gate) {
                    std::snprintf(name_g, sizeof(name_g), "blk.%u.ffn_gate.%u.weight", l, e);
                    const auto* tg = gguf.find_tensor(name_g);
                    if (!tg) { io_ok = false; break; }
                    off_g = tg->abs_offset;
                }
                std::snprintf(name_u, sizeof(name_u), "blk.%u.ffn_up.%u.weight", l, e);
                std::snprintf(name_d, sizeof(name_d), "blk.%u.ffn_down.%u.weight", l, e);
                const auto* tu = gguf.find_tensor(name_u);
                const auto* td = gguf.find_tensor(name_d);
                if (!tu || !td) { io_ok = false; break; }
                off_u = tu->abs_offset;
                off_d = td->abs_offset;
            }

            if (g_bytes > 0 && !pal::file_pread_sync(&gguf.file(), raw_buf, g_bytes, off_g, false)) {
                io_ok = false;
                break;
            }
            if (!pal::file_pread_sync(&gguf.file(), raw_buf + g_bytes, u_bytes, off_u, false) ||
                !pal::file_pread_sync(&gguf.file(), raw_buf + g_bytes + u_bytes, d_bytes, off_d, false)) {
                io_ok = false;
                break;
            }

            std::memset(slot_buf, 0, slot_bytes);
            if (can_bitplane) {
                split_q4_0_to_bitplanes(reinterpret_cast<const block_q4_0*>(raw_buf), raw_sum / 18,
                                        slot_buf, slot_buf + p0_bytes);
            } else {
                std::memcpy(slot_buf, raw_buf, raw_sum);
            }
            io_ok = write_exact(slot_buf, 1, slot_bytes, fp);
        }
    }

    pal::vm_free(scratch, scratch_bytes);
    if (io_ok && std::fflush(fp) != 0) io_ok = false;
    if (std::fclose(fp) != 0) io_ok = false;
    if (!io_ok) {
        std::remove(out_bp_path);
        return false;
    }
    return true;
}

} // namespace moksha
