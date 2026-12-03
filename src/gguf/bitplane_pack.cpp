#include "src/gguf/bitplane_pack.h"
#include "src/core/route_digest.h"
#include <cstdio>
#include <cstring>

namespace moksha {

void split_q4_0_to_bitplanes(const block_q4_0* src, size_t n_blocks, uint8_t* p0, uint8_t* p1) noexcept {
    // Plane 0 layout per block (10 bytes): [uint16_t d (2B)] + [packed 2-bit MSBs of 32 weights (8B)]
    // Plane 1 layout per block (8 bytes):  [packed 2-bit LSBs of 32 weights (8B)]
    for (size_t b = 0; b < n_blocks; ++b) {
        std::memcpy(p0 + b * 10, &src[b].d, 2);
        uint8_t* msb_out = p0 + b * 10 + 2;
        uint8_t* lsb_out = p1 + b * 8;
        for (size_t j = 0; j < 8; ++j) {
            const uint8_t b0 = src[b].qs[2 * j + 0];
            const uint8_t b1 = src[b].qs[2 * j + 1];
            const uint8_t w0 = b0 & 0x0Fu;
            const uint8_t w1 = (b0 >> 4) & 0x0Fu;
            const uint8_t w2 = b1 & 0x0Fu;
            const uint8_t w3 = (b1 >> 4) & 0x0Fu;

            msb_out[j] = static_cast<uint8_t>(((w0 >> 2) & 0x3u) | (((w1 >> 2) & 0x3u) << 2) |
                                              (((w2 >> 2) & 0x3u) << 4) | (((w3 >> 2) & 0x3u) << 6));
            lsb_out[j] = static_cast<uint8_t>((w0 & 0x3u) | ((w1 & 0x3u) << 2) |
                                              ((w2 & 0x3u) << 4) | ((w3 & 0x3u) << 6));
        }
    }
}

void split_q4_K_to_bitplanes(const block_q4_K* src, size_t n_blocks, uint8_t* p0, uint8_t* p1) noexcept {
    // Plane 0 layout per super-block (80 bytes): [d(2B) + dmin(2B) + scales(12B)] + [2-bit MSBs of 256 weights (64B)]
    // Plane 1 layout per super-block (64 bytes): [2-bit LSBs of 256 weights (64B)]
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p0_b = p0 + b * 80;
        uint8_t* p1_b = p1 + b * 64;
        std::memcpy(p0_b, &src[b].d, 2);
        std::memcpy(p0_b + 2, &src[b].dmin, 2);
        std::memcpy(p0_b + 4, src[b].scales, 12);
        uint8_t* msb_out = p0_b + 16;
        for (size_t j = 0; j < 64; ++j) {
            const uint8_t b0 = src[b].qs[2 * j + 0];
            const uint8_t b1 = src[b].qs[2 * j + 1];
            const uint8_t w0 = b0 & 0x0Fu;
            const uint8_t w1 = (b0 >> 4) & 0x0Fu;
            const uint8_t w2 = b1 & 0x0Fu;
            const uint8_t w3 = (b1 >> 4) & 0x0Fu;

            msb_out[j] = static_cast<uint8_t>(((w0 >> 2) & 0x3u) | (((w1 >> 2) & 0x3u) << 2) |
                                              (((w2 >> 2) & 0x3u) << 4) | (((w3 >> 2) & 0x3u) << 6));
            p1_b[j]    = static_cast<uint8_t>((w0 & 0x3u) | ((w1 & 0x3u) << 2) |
                                              ((w2 & 0x3u) << 4) | ((w3 & 0x3u) << 6));
        }
    }
}

namespace {

void slice_plane_sizes(GgmlType t, size_t raw_bytes, bool want_split, size_t* out_p0, size_t* out_p1) noexcept {
    if (want_split && t == GgmlType::Q4_0 && (raw_bytes % sizeof(block_q4_0)) == 0) {
        const size_t nb = raw_bytes / sizeof(block_q4_0);
        *out_p0         = nb * 10;
        *out_p1         = nb * 8;
        return;
    }
    if (want_split && t == GgmlType::Q4_K && (raw_bytes % sizeof(block_q4_K)) == 0) {
        const size_t nb = raw_bytes / sizeof(block_q4_K);
        *out_p0         = nb * 80;
        *out_p1         = nb * 64;
        return;
    }
    *out_p0 = raw_bytes;
    *out_p1 = 0;
}

bool find_layer_moe_tensors(const GgufReader& gguf, const ModelHParams& hp, uint32_t l, bool has_gate,
                            bool* out_packed_3d, const GgufTensorInfo** out_tg,
                            const GgufTensorInfo** out_tu, const GgufTensorInfo** out_td) noexcept {
    if (l < hp.n_layers && !hp.layer_is_moe(l)) return false;
    char name_r[96], name_g[96], name_u[96], name_d[96];
    std::snprintf(name_r, sizeof(name_r), "blk.%u.ffn_gate_inp.weight", l);
    if (l >= hp.n_layers && !gguf.find_tensor(name_r)) return false;

    std::snprintf(name_g, sizeof(name_g), "blk.%u.ffn_gate_exps.weight", l);
    std::snprintf(name_u, sizeof(name_u), "blk.%u.ffn_up_exps.weight", l);
    std::snprintf(name_d, sizeof(name_d), "blk.%u.ffn_down_exps.weight", l);
    const GgufTensorInfo* tg = has_gate ? gguf.find_tensor(name_g) : nullptr;
    const GgufTensorInfo* tu = gguf.find_tensor(name_u);
    const GgufTensorInfo* td = gguf.find_tensor(name_d);
    if (tu && td && (!has_gate || tg)) {
        *out_packed_3d = true;
        *out_tg        = tg;
        *out_tu        = tu;
        *out_td        = td;
        return true;
    }

    std::snprintf(name_g, sizeof(name_g), "blk.%u.ffn_gate.0.weight", l);
    std::snprintf(name_u, sizeof(name_u), "blk.%u.ffn_up.0.weight", l);
    std::snprintf(name_d, sizeof(name_d), "blk.%u.ffn_down.0.weight", l);
    tg = has_gate ? gguf.find_tensor(name_g) : nullptr;
    tu = gguf.find_tensor(name_u);
    td = gguf.find_tensor(name_d);
    if (tu && td && (!has_gate || tg)) {
        *out_packed_3d = false;
        *out_tg        = tg;
        *out_tu        = tu;
        *out_td        = td;
        return true;
    }
    return false;
}

} // namespace

void reconstruct_q4_0_from_bitplanes(const uint8_t* plane0, const uint8_t* plane1,
                                     block_q4_0* out_blocks, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        std::memcpy(&out_blocks[b].d, plane0 + b * 10, 2);
        const uint8_t* msb_in = plane0 + b * 10 + 2;
        const uint8_t* lsb_in = plane1 ? (plane1 + b * 8) : nullptr;
        for (size_t j = 0; j < 8; ++j) {
            const uint8_t m  = msb_in[j];
            // Unbiased +1.5 midpoint reconstruction ({1,2,2,1}/{2,1,1,2} -> exact mean +1.5, 0 DC bias!)
            const uint8_t l  = lsb_in ? lsb_in[j] : (((b + j) & 1u) ? 0x69u : 0x96u);
            const uint8_t w0 = static_cast<uint8_t>(((m & 0x3u) << 2) | (l & 0x3u));
            const uint8_t w1 = static_cast<uint8_t>((((m >> 2) & 0x3u) << 2) | ((l >> 2) & 0x3u));
            const uint8_t w2 = static_cast<uint8_t>((((m >> 4) & 0x3u) << 2) | ((l >> 4) & 0x3u));
            const uint8_t w3 = static_cast<uint8_t>((((m >> 6) & 0x3u) << 2) | ((l >> 6) & 0x3u));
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

void reconstruct_q4_K_from_bitplanes(const uint8_t* plane0, const uint8_t* plane1,
                                     block_q4_K* out_blocks, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* p0_b = plane0 + b * 80;
        std::memcpy(&out_blocks[b].d, p0_b, 2);
        std::memcpy(&out_blocks[b].dmin, p0_b + 2, 2);
        std::memcpy(out_blocks[b].scales, p0_b + 4, 12);
        const uint8_t* msb_in = p0_b + 16;
        const uint8_t* lsb_in = plane1 ? (plane1 + b * 64) : nullptr;
        for (size_t j = 0; j < 64; ++j) {
            const uint8_t m  = msb_in[j];
            // Unbiased +1.5 midpoint reconstruction ({1,2,2,1}/{2,1,1,2} -> exact mean +1.5, 0 DC bias!)
            const uint8_t l  = lsb_in ? lsb_in[j] : (((b + j) & 1u) ? 0x69u : 0x96u);
            const uint8_t w0 = static_cast<uint8_t>(((m & 0x3u) << 2) | (l & 0x3u));
            const uint8_t w1 = static_cast<uint8_t>((((m >> 2) & 0x3u) << 2) | ((l >> 2) & 0x3u));
            const uint8_t w2 = static_cast<uint8_t>((((m >> 4) & 0x3u) << 2) | ((l >> 4) & 0x3u));
            const uint8_t w3 = static_cast<uint8_t>((((m >> 6) & 0x3u) << 2) | ((l >> 6) & 0x3u));
            out_blocks[b].qs[2 * j + 0] = static_cast<uint8_t>(w0 | (w1 << 4));
            out_blocks[b].qs[2 * j + 1] = static_cast<uint8_t>(w2 | (w3 << 4));
        }
    }
}

void upgrade_q4_K_with_plane1(const uint8_t* plane1, block_q4_K* inout_blocks, size_t n_blocks) noexcept {
    if (!plane1 || !inout_blocks) return;
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* lsb_in = plane1 + b * 64;
        for (size_t j = 0; j < 64; ++j) {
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

bool build_bitplane_sidecar(const char* gguf_path, const char* out_bp_path, bool split_two_planes,
                            bool* out_any_two_plane) noexcept {
    if (out_any_two_plane) *out_any_two_plane = false;
    GgufReader gguf;
    if (!gguf.open(gguf_path, true, false)) return false;

    ModelHParams hp{};
    if (!parse_model_hparams(gguf, &hp) || hp.n_layers == 0) return false;

    const bool     is_dense    = !hp.is_moe();
    const bool     has_gate    = (hp.act_kind != ActKind::RELU2);
    const uint32_t tot_layers  = is_dense ? hp.n_layers : (hp.n_layers + hp.nextn_predict_layers);
    const uint32_t eff_experts = is_dense ? 1u : hp.n_experts;
    if (eff_experts == 0) return false;
    const size_t   n_entries   = static_cast<size_t>(tot_layers) * eff_experts;
    const size_t   data_off    = align_up(sizeof(BitplaneFileHeader) + n_entries * sizeof(BitplaneEntryDesc),
                                          kSectorSize);

    const size_t descs_alloc_bytes = align_up(n_entries * sizeof(BitplaneEntryDesc), kSectorSize);
    auto* descs = static_cast<BitplaneEntryDesc*>(pal::vm_alloc(descs_alloc_bytes));
    if (!descs) return false;
    std::memset(descs, 0, n_entries * sizeof(BitplaneEntryDesc));

    size_t   max_raw_sum    = 0;
    size_t   max_slot_bytes = 0;
    size_t   max_p0_bytes   = 0;
    bool     any_two_plane  = false;
    bool     any_found      = false;
    uint64_t cur_off        = data_off;
    char     tname[96];

    for (uint32_t l = 0; l < tot_layers; ++l) {
        if (is_dense) {
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up.weight", l);
            const GgufTensorInfo* tu = gguf.find_tensor(tname);
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_down.weight", l);
            const GgufTensorInfo* td = gguf.find_tensor(tname);
            if (!tu || !td || tu->byte_size == 0 || td->byte_size == 0) continue;
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate.weight", l);
            const GgufTensorInfo* tg = gguf.find_tensor(tname);
            any_found = true;

            const size_t g_bytes = tg ? static_cast<size_t>(tg->byte_size) : 0u;
            const size_t u_bytes = static_cast<size_t>(tu->byte_size);
            const size_t d_bytes = static_cast<size_t>(td->byte_size);
            const size_t raw_sum = g_bytes + u_bytes + d_bytes;
            if (raw_sum > max_raw_sum) max_raw_sum = raw_sum;

            size_t p0_g = 0, p1_g = 0, p0_u = 0, p1_u = 0, p0_d = 0, p1_d = 0;
            if (tg && g_bytes > 0) slice_plane_sizes(tg->type, g_bytes, split_two_planes, &p0_g, &p1_g);
            slice_plane_sizes(tu->type, u_bytes, split_two_planes, &p0_u, &p1_u);
            slice_plane_sizes(td->type, d_bytes, split_two_planes, &p0_d, &p1_d);

            const size_t p0_raw      = p0_g + p0_u + p0_d;
            const size_t p1_raw      = p1_g + p1_u + p1_d;
            const bool   entry_split = (p1_raw > 0);
            const size_t p0_bytes    = align_up(p0_raw, kSectorSize);
            const size_t p1_bytes    = entry_split ? align_up(p1_raw, kSectorSize) : 0u;
            const size_t slot_bytes  = p0_bytes + p1_bytes;

            if (slot_bytes > max_slot_bytes) max_slot_bytes = slot_bytes;
            if (p0_bytes > max_p0_bytes) max_p0_bytes = p0_bytes;
            any_two_plane |= entry_split;

            BitplaneEntryDesc& d = descs[l];
            d.abs_offset         = cur_off;
            d.gate_bytes         = static_cast<uint32_t>(g_bytes);
            d.up_bytes           = static_cast<uint32_t>(u_bytes);
            d.down_bytes         = static_cast<uint32_t>(d_bytes);
            d.plane0_bytes       = static_cast<uint32_t>(p0_bytes);
            d.slot_bytes         = static_cast<uint32_t>(slot_bytes);
            d.entry_flags        = entry_split ? 1u : 0u;
            cur_off += slot_bytes;
            continue;
        }

        bool packed_3d             = false;
        const GgufTensorInfo* tg_0 = nullptr;
        const GgufTensorInfo* tu_0 = nullptr;
        const GgufTensorInfo* td_0 = nullptr;
        if (!find_layer_moe_tensors(gguf, hp, l, has_gate, &packed_3d, &tg_0, &tu_0, &td_0)) {
            if (l < hp.n_layers && hp.layer_is_moe(l)) {
                pal::vm_free(descs, descs_alloc_bytes);
                return false;
            }
            continue;
        }
        any_found = true;

        for (uint32_t e = 0; e < hp.n_experts; ++e) {
            const GgufTensorInfo* tg = tg_0;
            const GgufTensorInfo* tu = tu_0;
            const GgufTensorInfo* td = td_0;
            if (!packed_3d) {
                if (has_gate) {
                    std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate.%u.weight", l, e);
                    tg = gguf.find_tensor(tname);
                }
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up.%u.weight", l, e);
                tu = gguf.find_tensor(tname);
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_down.%u.weight", l, e);
                td = gguf.find_tensor(tname);
                if (!tu || !td || (has_gate && !tg)) {
                    pal::vm_free(descs, descs_alloc_bytes);
                    return false;
                }
            }

            const size_t g_bytes = !has_gate ? 0
                                   : (packed_3d ? static_cast<size_t>(tg->byte_size / hp.n_experts)
                                                : static_cast<size_t>(tg->byte_size));
            const size_t u_bytes = packed_3d ? static_cast<size_t>(tu->byte_size / hp.n_experts)
                                             : static_cast<size_t>(tu->byte_size);
            const size_t d_bytes = packed_3d ? static_cast<size_t>(td->byte_size / hp.n_experts)
                                             : static_cast<size_t>(td->byte_size);
            const size_t raw_sum = g_bytes + u_bytes + d_bytes;
            if (raw_sum > max_raw_sum) max_raw_sum = raw_sum;

            size_t p0_g = 0, p1_g = 0, p0_u = 0, p1_u = 0, p0_d = 0, p1_d = 0;
            if (has_gate) slice_plane_sizes(tg->type, g_bytes, split_two_planes, &p0_g, &p1_g);
            slice_plane_sizes(tu->type, u_bytes, split_two_planes, &p0_u, &p1_u);
            slice_plane_sizes(td->type, d_bytes, split_two_planes, &p0_d, &p1_d);

            const size_t p0_raw      = p0_g + p0_u + p0_d;
            const size_t p1_raw      = p1_g + p1_u + p1_d;
            const bool   entry_split = (p1_raw > 0);
            const size_t p0_bytes    = align_up(p0_raw, kSectorSize);
            const size_t p1_bytes    = entry_split ? align_up(p1_raw, kSectorSize) : 0;
            const size_t slot_bytes  = p0_bytes + p1_bytes;

            if (slot_bytes > max_slot_bytes) max_slot_bytes = slot_bytes;
            if (p0_bytes > max_p0_bytes) max_p0_bytes = p0_bytes;
            any_two_plane |= entry_split;

            BitplaneEntryDesc& d = descs[static_cast<size_t>(l) * hp.n_experts + e];
            d.abs_offset         = cur_off;
            d.gate_bytes         = static_cast<uint32_t>(g_bytes);
            d.up_bytes           = static_cast<uint32_t>(u_bytes);
            d.down_bytes         = static_cast<uint32_t>(d_bytes);
            d.plane0_bytes       = static_cast<uint32_t>(p0_bytes);
            d.slot_bytes         = static_cast<uint32_t>(slot_bytes);
            d.entry_flags        = entry_split ? 1u : 0u;
            cur_off += slot_bytes;
        }
    }

    if (!any_found || max_slot_bytes == 0) {
        pal::vm_free(descs, descs_alloc_bytes);
        return false;
    }

    FILE* fp = std::fopen(out_bp_path, "wb");
    if (!fp) {
        pal::vm_free(descs, descs_alloc_bytes);
        return false;
    }

    BitplaneFileHeader hdr{};
    std::memcpy(hdr.magic, "MOKSHABP", 8);
    hdr.version      = kBpVersion;
    hdr.flags        = (any_two_plane ? kBpFlagTwoPlane : 0u) | (is_dense ? kBpFlagDenseFfn : 0u);
    hdr.model_hash   = gguf.model_hash();
    hdr.quant_hash   = gguf.quant_hash();
    hdr.n_layers     = tot_layers;
    hdr.n_experts    = eff_experts;
    hdr.slot_bytes   = max_slot_bytes;
    hdr.plane0_bytes = max_p0_bytes;
    hdr.data_offset  = data_off;

    const auto write_exact = [](const void* buf, size_t elem_sz, size_t cnt, FILE* f) noexcept -> bool {
        return cnt == 0 || std::fwrite(buf, elem_sz, cnt, f) == cnt;
    };

    // The payload digest has to be computed while the payload is written, so it
    // cannot go into the header until the very end. Header + descriptors reserve
    // their exact space up front and get patched afterwards; everything written
    // past data_off is fed through the hasher by write_payload().
    RouteDigest payload_hash;
    uint64_t    payload_written = 0;
    const auto  write_payload   = [&](const void* buf, size_t len) noexcept -> bool {
        if (len == 0) return true;
        payload_hash.update(buf, len);
        payload_written += len;
        return write_exact(buf, 1, len, fp);
    };

    if (!write_exact(&hdr, sizeof(hdr), 1, fp)) {
        std::fclose(fp);
        std::remove(out_bp_path);
        pal::vm_free(descs, descs_alloc_bytes);
        return false;
    }

    const size_t raw_cap       = align_up(max_raw_sum, kSectorSize);
    const size_t scratch_bytes = max_slot_bytes + raw_cap;
    void* scratch = pal::vm_alloc(scratch_bytes);
    if (!scratch) {
        std::fclose(fp);
        std::remove(out_bp_path);
        pal::vm_free(descs, descs_alloc_bytes);
        return false;
    }
    auto* raw_buf  = static_cast<uint8_t*>(scratch);
    auto* slot_buf = raw_buf + raw_cap;

    bool io_ok = write_exact(descs, sizeof(BitplaneEntryDesc), n_entries, fp);

    const size_t cur_pos = sizeof(hdr) + n_entries * sizeof(BitplaneEntryDesc);
    if (io_ok && data_off > cur_pos) {
        // This padding ends AT data_offset, so it sits before the payload region
        // and must not be hashed: the digest covers file[data_offset .. EOF).
        std::memset(slot_buf, 0, data_off - cur_pos);
        io_ok = write_exact(slot_buf, 1, data_off - cur_pos, fp);
    }

    auto pack_slice = [](GgmlType t, const uint8_t* src, size_t raw_b, bool split,
                         uint8_t** io_p0, uint8_t** io_p1) noexcept {
        if (raw_b == 0) return;
        if (split && t == GgmlType::Q4_0 && (raw_b % sizeof(block_q4_0)) == 0) {
            const size_t nb = raw_b / sizeof(block_q4_0);
            split_q4_0_to_bitplanes(reinterpret_cast<const block_q4_0*>(src), nb, *io_p0, *io_p1);
            *io_p0 += nb * 10;
            *io_p1 += nb * 8;
        } else if (split && t == GgmlType::Q4_K && (raw_b % sizeof(block_q4_K)) == 0) {
            const size_t nb = raw_b / sizeof(block_q4_K);
            split_q4_K_to_bitplanes(reinterpret_cast<const block_q4_K*>(src), nb, *io_p0, *io_p1);
            *io_p0 += nb * 80;
            *io_p1 += nb * 64;
        } else {
            std::memcpy(*io_p0, src, raw_b);
            *io_p0 += raw_b;
        }
    };

    for (uint32_t l = 0; l < tot_layers && io_ok; ++l) {
        if (is_dense) {
            const BitplaneEntryDesc& d = descs[l];
            if (d.slot_bytes == 0) continue;
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate.weight", l);
            const GgufTensorInfo* tg = (d.gate_bytes > 0) ? gguf.find_tensor(tname) : nullptr;
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up.weight", l);
            const GgufTensorInfo* tu = gguf.find_tensor(tname);
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_down.weight", l);
            const GgufTensorInfo* td = gguf.find_tensor(tname);
            if (!tu || !td || (d.gate_bytes > 0 && !tg)) {
                io_ok = false;
                break;
            }
            if (d.gate_bytes > 0 && !pal::file_pread_sync(&gguf.file(), raw_buf, d.gate_bytes, tg->abs_offset, false)) {
                io_ok = false;
                break;
            }
            if (!pal::file_pread_sync(&gguf.file(), raw_buf + d.gate_bytes, d.up_bytes, tu->abs_offset, false) ||
                !pal::file_pread_sync(&gguf.file(), raw_buf + d.gate_bytes + d.up_bytes, d.down_bytes, td->abs_offset, false)) {
                io_ok = false;
                break;
            }
            std::memset(slot_buf, 0, d.slot_bytes);
            const bool entry_split = (d.entry_flags & 1u) != 0;
            uint8_t* p0_cur        = slot_buf;
            uint8_t* p1_cur        = slot_buf + d.plane0_bytes;
            if (d.gate_bytes > 0 && tg) {
                pack_slice(tg->type, raw_buf, d.gate_bytes, entry_split, &p0_cur, &p1_cur);
            }
            pack_slice(tu->type, raw_buf + d.gate_bytes, d.up_bytes, entry_split, &p0_cur, &p1_cur);
            pack_slice(td->type, raw_buf + d.gate_bytes + d.up_bytes, d.down_bytes, entry_split, &p0_cur, &p1_cur);
            io_ok = write_payload(slot_buf, d.slot_bytes);
            continue;
        }

        bool packed_3d             = false;
        const GgufTensorInfo* tg_0 = nullptr;
        const GgufTensorInfo* tu_0 = nullptr;
        const GgufTensorInfo* td_0 = nullptr;
        if (!find_layer_moe_tensors(gguf, hp, l, has_gate, &packed_3d, &tg_0, &tu_0, &td_0)) {
            continue;
        }

        for (uint32_t e = 0; e < hp.n_experts && io_ok; ++e) {
            const BitplaneEntryDesc& d = descs[static_cast<size_t>(l) * hp.n_experts + e];
            const GgufTensorInfo* tg   = tg_0;
            const GgufTensorInfo* tu   = tu_0;
            const GgufTensorInfo* td   = td_0;
            uint64_t off_g = 0, off_u = 0, off_d = 0;

            if (packed_3d) {
                if (has_gate) off_g = tg->abs_offset + static_cast<uint64_t>(e) * d.gate_bytes;
                off_u = tu->abs_offset + static_cast<uint64_t>(e) * d.up_bytes;
                off_d = td->abs_offset + static_cast<uint64_t>(e) * d.down_bytes;
            } else {
                if (has_gate) {
                    std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate.%u.weight", l, e);
                    tg = gguf.find_tensor(tname);
                }
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up.%u.weight", l, e);
                tu = gguf.find_tensor(tname);
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_down.%u.weight", l, e);
                td = gguf.find_tensor(tname);
                if (!tu || !td || (has_gate && !tg)) {
                    io_ok = false;
                    break;
                }
                if (has_gate) off_g = tg->abs_offset;
                off_u = tu->abs_offset;
                off_d = td->abs_offset;
            }

            if (d.gate_bytes > 0 && !pal::file_pread_sync(&gguf.file(), raw_buf, d.gate_bytes, off_g, false)) {
                io_ok = false;
                break;
            }
            if (!pal::file_pread_sync(&gguf.file(), raw_buf + d.gate_bytes, d.up_bytes, off_u, false) ||
                !pal::file_pread_sync(&gguf.file(), raw_buf + d.gate_bytes + d.up_bytes, d.down_bytes, off_d, false)) {
                io_ok = false;
                break;
            }

            std::memset(slot_buf, 0, d.slot_bytes);
            const bool entry_split = (d.entry_flags & 1u) != 0;
            uint8_t* p0_cur        = slot_buf;
            uint8_t* p1_cur        = slot_buf + d.plane0_bytes;
            if (has_gate) {
                pack_slice(tg->type, raw_buf, d.gate_bytes, entry_split, &p0_cur, &p1_cur);
            }
            pack_slice(tu->type, raw_buf + d.gate_bytes, d.up_bytes, entry_split, &p0_cur, &p1_cur);
            pack_slice(td->type, raw_buf + d.gate_bytes + d.up_bytes, d.down_bytes, entry_split, &p0_cur, &p1_cur);

            io_ok = write_payload(slot_buf, d.slot_bytes);
        }
    }

    pal::vm_free(scratch, scratch_bytes);
    pal::vm_free(descs, descs_alloc_bytes);
    if (io_ok && std::fflush(fp) != 0) io_ok = false;

    // Patch the payload commitment into the header now that it is known.
    if (io_ok) {
        hdr.payload_bytes = payload_written;
        payload_hash.final(hdr.payload_sha256);
        if (std::fseek(fp, 0, SEEK_SET) != 0 ||
            !write_exact(&hdr, sizeof(hdr), 1, fp)) {
            io_ok = false;
        }
    }

    if (std::fclose(fp) != 0) io_ok = false;
    if (!io_ok) {
        std::remove(out_bp_path);
        return false;
    }
    if (out_any_two_plane) *out_any_two_plane = any_two_plane;
    return true;
}

// ---------------------------------------------------------------------------
// Payload verification (F5)
//
// v2 verified the header only: magic, version, the two model hashes and the layer
// /expert counts. Every one of those lives in the first 64 bytes, so a file whose
// data region was corrupted, half-written, or overwritten with garbage passed
// every check and decoded silently into wrong numbers with exit code 0. Header
// tampering and truncation were caught; payload corruption was not.
//
// The digest is a commitment over file[data_offset .. data_offset+payload_bytes).
// data_offset is itself header-protected, and truncation can only shrink the
// payload, so the triple (data_offset, payload_bytes, sha256) cannot be moved
// without detection.
//
// Honest scope, same as RouteDigest: this detects corruption and accident. It is
// not a MAC -- anyone who can rewrite the file can recompute the digest. Defending
// against a deliberate forger needs a key, which this format does not carry.
// ---------------------------------------------------------------------------
bool verify_sidecar_payload_sha256(pal::FileHandle& fh, const BitplaneFileHeader& hdr,
                                   uint8_t out_actual[32]) noexcept {
    if (out_actual) std::memset(out_actual, 0, RouteDigest::kDigestBytes);

    // Structural sanity first, so a corrupt data_offset/payload_bytes cannot turn
    // verification into an out-of-bounds read.
    if (hdr.data_offset == 0 || hdr.data_offset >= fh.file_size) return false;
    if (hdr.payload_bytes != fh.file_size - hdr.data_offset) return false;
    if (hdr.payload_bytes == 0) return false;

    constexpr size_t kChunk = 1u << 20;
    uint8_t* buf = static_cast<uint8_t*>(pal::vm_alloc(align_up(kChunk, kSectorSize)));
    if (!buf) return false;

    RouteDigest hash;
    uint64_t    off = hdr.data_offset;
    uint64_t    left = hdr.payload_bytes;
    bool        ok  = true;

    while (left > 0) {
        const size_t want = static_cast<size_t>(left < kChunk ? left : kChunk);
        if (!pal::file_pread_sync(&fh, buf, want, off, false)) { ok = false; break; }
        hash.update(buf, want);
        off  += want;
        left -= want;
    }

    pal::vm_free(buf, align_up(kChunk, kSectorSize));
    if (!ok) return false;

    uint8_t digest[RouteDigest::kDigestBytes];
    hash.final(digest);
    if (out_actual) std::memcpy(out_actual, digest, RouteDigest::kDigestBytes);

    // Constant-time-ish compare. Timing is not a real threat here (there is no
    // secret), but an early-exit compare on a hash is a bad habit to leave in.
    uint8_t diff = 0;
    for (size_t i = 0; i < RouteDigest::kDigestBytes; ++i) {
        diff |= static_cast<uint8_t>(digest[i] ^ hdr.payload_sha256[i]);
    }
    return diff == 0;
}

} // namespace moksha
