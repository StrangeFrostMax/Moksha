#include "src/kernels/dispatch.h"
#include "src/kernels/ggml_iq_tables.h"
#include <cmath>
#include <vector>

namespace moksha {

// Declarations from quant_act.cpp
void quantize_row_q8_K_ref(const float* MOKSHA_RESTRICT x, block_q8_K* MOKSHA_RESTRICT out_q8,
                           size_t k, uint64_t* out_exact_zero_mask, float* out_l2_norm) noexcept;
void quantize_row_q8_0_ref(const float* MOKSHA_RESTRICT x, block_q8_0* MOKSHA_RESTRICT out_q8,
                           size_t k, uint64_t* out_exact_zero_mask) noexcept;

namespace {

MOKSHA_FORCE_INLINE void unpack_k4_scale_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m) noexcept {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

MOKSHA_FORCE_INLINE void unpack_q3_scales(const uint8_t scales[12], int8_t out_sc[16]) noexcept {
    for (int j = 0; j < 8; ++j) {
        const uint8_t lo0 = scales[j] & 0x0F;
        const uint8_t lo1 = scales[j] >> 4;
        const uint8_t hi0 = (scales[8 + (j % 4)] >> (2 * (j / 4))) & 3;
        const uint8_t hi1 = (scales[8 + (j % 4)] >> (2 * (j / 4 + 2))) & 3;
        out_sc[j]     = static_cast<int8_t>((lo0 | (hi0 << 4)) - 32);
        out_sc[j + 8] = static_cast<int8_t>((lo1 | (hi1 << 4)) - 32);
    }
}

void scalar_dequant_row(GgmlType w_type, const void* MOKSHA_RESTRICT src_row,
                        float* MOKSHA_RESTRICT dst, size_t k) noexcept {
    switch (w_type) {
        case GgmlType::F32:
            std::memcpy(dst, src_row, k * sizeof(float));
            return;
        case GgmlType::F16: {
            const auto* s = static_cast<const uint16_t*>(src_row);
            for (size_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32(s[i]);
            return;
        }
        case GgmlType::BF16: {
            const auto* s = static_cast<const uint16_t*>(src_row);
            for (size_t i = 0; i < k; ++i) dst[i] = bf16_to_fp32(s[i]);
            return;
        }
        case GgmlType::Q8_0: {
            const auto* b = static_cast<const block_q8_0*>(src_row);
            for (size_t bi = 0; bi < k / 32; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                for (size_t j = 0; j < 32; ++j) dst[bi * 32 + j] = d * b[bi].qs[j];
            }
            return;
        }
        case GgmlType::Q4_0: {
            const auto* b = static_cast<const block_q4_0*>(src_row);
            for (size_t bi = 0; bi < k / 32; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                for (size_t j = 0; j < 16; ++j) {
                    dst[bi * 32 + j]      = d * (static_cast<int>(b[bi].qs[j] & 0x0F) - 8);
                    dst[bi * 32 + j + 16] = d * (static_cast<int>(b[bi].qs[j] >> 4) - 8);
                }
            }
            return;
        }
        case GgmlType::Q4_1: {
            const auto* b = static_cast<const block_q4_1*>(src_row);
            for (size_t bi = 0; bi < k / 32; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                const float m = fp16_to_fp32(b[bi].m);
                for (size_t j = 0; j < 16; ++j) {
                    dst[bi * 32 + j]      = d * static_cast<int>(b[bi].qs[j] & 0x0F) + m;
                    dst[bi * 32 + j + 16] = d * static_cast<int>(b[bi].qs[j] >> 4) + m;
                }
            }
            return;
        }
        case GgmlType::Q5_0: {
            const auto* b = static_cast<const block_q5_0*>(src_row);
            for (size_t bi = 0; bi < k / 32; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                uint32_t qh = 0;
                std::memcpy(&qh, b[bi].qh, sizeof(uint32_t));
                for (size_t j = 0; j < 16; ++j) {
                    const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                    const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                    dst[bi * 32 + j]      = d * (static_cast<int>((b[bi].qs[j] & 0x0F) | xh0) - 16);
                    dst[bi * 32 + j + 16] = d * (static_cast<int>((b[bi].qs[j] >> 4) | xh1) - 16);
                }
            }
            return;
        }
        case GgmlType::Q5_1: {
            const auto* b = static_cast<const block_q5_1*>(src_row);
            for (size_t bi = 0; bi < k / 32; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                const float m = fp16_to_fp32(b[bi].m);
                uint32_t qh = 0;
                std::memcpy(&qh, b[bi].qh, sizeof(uint32_t));
                for (size_t j = 0; j < 16; ++j) {
                    const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                    const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                    dst[bi * 32 + j]      = d * static_cast<int>((b[bi].qs[j] & 0x0F) | xh0) + m;
                    dst[bi * 32 + j + 16] = d * static_cast<int>((b[bi].qs[j] >> 4) | xh1) + m;
                }
            }
            return;
        }
        case GgmlType::IQ3_S: {
            const auto* b = static_cast<const block_iq3_s*>(src_row);
            for (size_t i = 0; i < k / 256; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                float* y = dst + i * 256;
                const uint8_t * qs = b[i].qs;
                const uint8_t * qh = b[i].qh;
                const uint8_t * signs = b[i].signs;
                for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                    const float db1 = d * (1.0f + 2.0f * (float)(b[i].scales[ib32/2] & 0xf));
                    const float db2 = d * (1.0f + 2.0f * (float)(b[i].scales[ib32/2] >> 4));
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)));
                        const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)));
                        for (int j = 0; j < 4; ++j) {
                            y[ib32*32 + l*8 + j + 0] = db1 * (float)grid1[j] * ((signs[l] & kmask_iq2xs[j+0]) ? -1.f : 1.f);
                            y[ib32*32 + l*8 + j + 4] = db1 * (float)grid2[j] * ((signs[l] & kmask_iq2xs[j+4]) ? -1.f : 1.f);
                        }
                    }
                    qs += 8; signs += 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[1] << (8-2*l)) & 256)));
                        const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[1] << (7-2*l)) & 256)));
                        for (int j = 0; j < 4; ++j) {
                            y[(ib32+1)*32 + l*8 + j + 0] = db2 * (float)grid1[j] * ((signs[l] & kmask_iq2xs[j+0]) ? -1.f : 1.f);
                            y[(ib32+1)*32 + l*8 + j + 4] = db2 * (float)grid2[j] * ((signs[l] & kmask_iq2xs[j+4]) ? -1.f : 1.f);
                        }
                    }
                    qs += 8; signs += 4;
                }
            }
            return;
        }
        case GgmlType::IQ2_S: {
            const auto* b = static_cast<const block_iq2_s*>(src_row);
            for (size_t i = 0; i < k / 256; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                float* y = dst + i * 256;
                const uint8_t * qs = b[i].qs;
                const uint8_t * qh = b[i].qh;
                const uint8_t * signs = qs + 256/8;
                for (int ib32 = 0; ib32 < 256/32; ++ib32) {
                    const float db0 = d * (0.5f + (float)(b[i].scales[ib32] & 0xf)) * 0.25f;
                    const float db1 = d * (0.5f + (float)(b[i].scales[ib32] >> 4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l/2 == 0) ? db0 : db1;
                        const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | ((qh[ib32] << (8-2*l)) & 0x300)));
                        for (int j = 0; j < 8; ++j) y[ib32*32 + l*8 + j] = dl * (float)grid[j] * ((signs[l] & kmask_iq2xs[j]) ? -1.f : 1.f);
                    }
                    qs += 4; signs += 4;
                }
            }
            return;
        }
        case GgmlType::IQ1_M: {
            const auto* b = static_cast<const block_iq1_m*>(src_row);
            for (size_t i = 0; i < k / 256; ++i) {
                const uint16_t * sc = (const uint16_t *)b[i].scales;
                const uint16_t su16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
                const float d = fp16_to_fp32(su16);
                float* y = dst + i * 256;
                const uint8_t * qs = b[i].qs;
                const uint8_t * qh = b[i].qh;
                for (int ib = 0; ib < 8; ++ib) {
                    const float dl1 = d * (float)(2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1);
                    const float dl2 = d * (float)(2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1);
                    uint16_t idx0 = (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700));
                    uint16_t idx1 = (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700));
                    uint16_t idx2 = (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700));
                    uint16_t idx3 = (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700));
                    const float delta0 = (qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const float delta1 = (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const float delta2 = (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const float delta3 = (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const int8_t * g0 = (const int8_t *)(iq1s_grid + idx0);
                    const int8_t * g1 = (const int8_t *)(iq1s_grid + idx1);
                    const int8_t * g2 = (const int8_t *)(iq1s_grid + idx2);
                    const int8_t * g3 = (const int8_t *)(iq1s_grid + idx3);
                    for (int j = 0; j < 8; ++j) y[ib*32 + 0 + j] = dl1 * ((float)g0[j] + delta0);
                    for (int j = 0; j < 8; ++j) y[ib*32 + 8 + j] = dl1 * ((float)g1[j] + delta1);
                    for (int j = 0; j < 8; ++j) y[ib*32 + 16 + j] = dl2 * ((float)g2[j] + delta2);
                    for (int j = 0; j < 8; ++j) y[ib*32 + 24 + j] = dl2 * ((float)g3[j] + delta3);
                    qs += 4; qh += 2;
                }
            }
            return;
        }
        case GgmlType::IQ1_S: {
            const auto* b = static_cast<const block_iq1_s*>(src_row);
            for (size_t i = 0; i < k / 256; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                float* y = dst + i * 256;
                const uint8_t  * qs = b[i].qs;
                const uint16_t * qh = b[i].qh;
                for (int ib = 0; ib < 256/32; ++ib) {
                    const float dl = d * (float)(2*((qh[ib] >> 12) & 7) + 1);
                    const float delta = (qh[ib] & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
                    for (int l = 0; l < 4; ++l) {
                        const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh[ib] >> (3*l)) & 7) << 8)));
                        for (int j = 0; j < 8; ++j) y[ib*32 + l*8 + j] = dl * ((float)grid[j] + delta);
                    }
                    qs += 4;
                }
            }
            return;
        }
        case GgmlType::IQ3_XXS: {
            const auto* b = static_cast<const block_iq3_xxs*>(src_row);
            uint32_t aux32;
            for (size_t i = 0; i < k / 256; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                float* y = dst + i * 256;
                const uint8_t * qs = b[i].qs;
                const uint8_t * scales_and_signs = qs + 256/4;
                for (int ib32 = 0; ib32 < 256/32; ++ib32) {
                    std::memcpy(&aux32, scales_and_signs + 4*ib32, sizeof(uint32_t));
                    const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t  signs = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
                        const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + qs[2*l+0]);
                        const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + qs[2*l+1]);
                        for (int j = 0; j < 4; ++j) {
                            y[ib32*32 + l*8 + j + 0] = db * (float)grid1[j] * ((signs & kmask_iq2xs[j+0]) ? -1.f : 1.f);
                            y[ib32*32 + l*8 + j + 4] = db * (float)grid2[j] * ((signs & kmask_iq2xs[j+4]) ? -1.f : 1.f);
                        }
                    }
                    qs += 8;
                }
            }
            return;
        }
        case GgmlType::IQ2_XS: {
            const auto* b = static_cast<const block_iq2_xs*>(src_row);
            for (size_t i = 0; i < k / 256; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                float* y = dst + i * 256;
                for (int ib32 = 0; ib32 < 256/32; ++ib32) {
                    const float db0 = d * (0.5f + (float)(b[i].scales[ib32] & 0xf)) * 0.25f;
                    const float db1 = d * (0.5f + (float)(b[i].scales[ib32] >>  4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint16_t q = b[i].qs[4*ib32 + l];
                        const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q & 511));
                        const uint8_t  signs = ksigns_iq2xs[q >> 9];
                        const float db = (l/2 == 0) ? db0 : db1;
                        for (int j = 0; j < 8; ++j) y[ib32*32 + l*8 + j] = db * (float)grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
                    }
                }
            }
            return;
        }
        case GgmlType::IQ2_XXS: {
            const auto* b = static_cast<const block_iq2_xxs*>(src_row);
            uint32_t aux32[2];
            const uint8_t * aux8 = (const uint8_t *)aux32;
            for (size_t i = 0; i < k / 256; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                float* y = dst + i * 256;
                for (int ib32 = 0; ib32 < 256/32; ++ib32) {
                    std::memcpy(aux32, b[i].qs + 4*ib32, 2*sizeof(uint32_t));
                    const float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                        const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> (7*l)) & 127];
                        for (int j = 0; j < 8; ++j) {
                            y[ib32*32 + l*8 + j] = db * (float)grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::IQ4_NL: {
            const auto* b = static_cast<const block_iq4_nl*>(src_row);
            for (size_t bi = 0; bi < k / 32; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                for (size_t j = 0; j < 16; ++j) {
                    dst[bi * 32 + j]      = d * kValuesIQ4NL[b[bi].qs[j] & 0x0F];
                    dst[bi * 32 + j + 16] = d * kValuesIQ4NL[b[bi].qs[j] >> 4];
                }
            }
            return;
        }
        case GgmlType::IQ4_XS: {
            const auto* b = static_cast<const block_iq4_xs*>(src_row);
            for (size_t bi = 0; bi < k / 256; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((b[bi].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   (((b[bi].scales_h >> (2 * ib)) & 3) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* q = b[bi].qs + ib * 16;
                    float* y = dst + bi * 256 + ib * 32;
                    for (int j = 0; j < 16; ++j) {
                        y[j]      = dl * kValuesIQ4NL[q[j] & 0x0F];
                        y[j + 16] = dl * kValuesIQ4NL[q[j] >> 4];
                    }
                }
            }
            return;
        }
        case GgmlType::TQ1_0: {
            const auto* b = static_cast<const block_tq1_0*>(src_row);
            static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
            for (size_t bi = 0; bi < k / 256; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                float* y = dst + bi * 256;
                for (int n = 0; n < 5; ++n) {
                    for (int m = 0; m < 32; ++m) {
                        const uint8_t q  = static_cast<uint8_t>(b[bi].qs[m] * kPow3[n]);
                        const int8_t  xi = static_cast<int8_t>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                        y[n * 32 + m]    = d * static_cast<float>(xi);
                    }
                }
                for (int n = 0; n < 5; ++n) {
                    for (int m = 0; m < 16; ++m) {
                        const uint8_t q  = static_cast<uint8_t>(b[bi].qs[32 + m] * kPow3[n]);
                        const int8_t  xi = static_cast<int8_t>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                        y[160 + n * 16 + m] = d * static_cast<float>(xi);
                    }
                }
                for (int n = 0; n < 4; ++n) {
                    for (int m = 0; m < 4; ++m) {
                        const uint8_t q  = static_cast<uint8_t>(b[bi].qh[m] * kPow3[n]);
                        const int8_t  xi = static_cast<int8_t>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                        y[240 + n * 4 + m] = d * static_cast<float>(xi);
                    }
                }
            }
            return;
        }
        case GgmlType::TQ2_0: {
            const auto* b = static_cast<const block_tq2_0*>(src_row);
            for (size_t bi = 0; bi < k / 256; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                float* y = dst + bi * 256;
                for (int chunk = 0; chunk < 2; ++chunk) {
                    const uint8_t* q = b[bi].qs + chunk * 32;
                    for (int shift = 0; shift < 4; ++shift) {
                        for (int l = 0; l < 32; ++l) {
                            const int8_t xi = static_cast<int8_t>((q[l] >> (2 * shift)) & 3) - 1;
                            y[chunk * 128 + shift * 32 + l] = d * static_cast<float>(xi);
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::Q4_K: {
            const auto* b = static_cast<const block_q4_K*>(src_row);
            for (size_t bi = 0; bi < k / 256; ++bi) {
                const float d    = fp16_to_fp32(b[bi].d);
                const float dmin = fp16_to_fp32(b[bi].dmin);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, m0, sc1, m1;
                    unpack_k4_scale_min(2 * chunk + 0, b[bi].scales, &sc0, &m0);
                    unpack_k4_scale_min(2 * chunk + 1, b[bi].scales, &sc1, &m1);
                    const float d0 = d * sc0, min0 = dmin * m0;
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const uint8_t* q = b[bi].qs + chunk * 32;
                    float* y = dst + bi * 256 + chunk * 64;
                    for (int l = 0; l < 32; ++l) {
                        y[l]      = d0 * (q[l] & 0x0F) - min0;
                        y[l + 32] = d1 * (q[l] >> 4) - min1;
                    }
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            const auto* b = static_cast<const block_q5_K*>(src_row);
            for (size_t bi = 0; bi < k / 256; ++bi) {
                const float d    = fp16_to_fp32(b[bi].d);
                const float dmin = fp16_to_fp32(b[bi].dmin);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc0, m0, sc1, m1;
                    unpack_k4_scale_min(2 * chunk + 0, b[bi].scales, &sc0, &m0);
                    unpack_k4_scale_min(2 * chunk + 1, b[bi].scales, &sc1, &m1);
                    const float d0 = d * sc0, min0 = dmin * m0;
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const uint8_t* q  = b[bi].qs + chunk * 32;
                    const uint8_t u0  = static_cast<uint8_t>(1u << (2 * chunk));
                    const uint8_t u1  = static_cast<uint8_t>(1u << (2 * chunk + 1));
                    float* y = dst + bi * 256 + chunk * 64;
                    for (int l = 0; l < 32; ++l) {
                        y[l]      = d0 * ((q[l] & 0x0F) + ((b[bi].qh[l] & u0) ? 16 : 0)) - min0;
                        y[l + 32] = d1 * ((q[l] >> 4) + ((b[bi].qh[l] & u1) ? 16 : 0)) - min1;
                    }
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            const auto* b = static_cast<const block_q6_K*>(src_row);
            for (size_t bi = 0; bi < k / 256; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql = b[bi].ql + half * 64;
                    const uint8_t* qh = b[bi].qh + half * 32;
                    const int8_t*  sc = b[bi].scales + half * 8;
                    float* y = dst + bi * 256 + half * 128;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l + 0]  = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                }
            }
            return;
        }
        case GgmlType::Q2_K: {
            const auto* b = static_cast<const block_q2_K*>(src_row);
            for (size_t bi = 0; bi < k / 256; ++bi) {
                const float d    = fp16_to_fp32(b[bi].d);
                const float dmin = fp16_to_fp32(b[bi].dmin);
                for (int chunk = 0; chunk < 2; ++chunk) {
                    const uint8_t* q = b[bi].qs + chunk * 32;
                    for (int shift = 0; shift < 4; ++shift) {
                        for (int g = 0; g < 2; ++g) {
                            const int sb = chunk * 8 + shift * 2 + g;
                            const float dl = d * (b[bi].scales[sb] & 0x0F);
                            const float ml = dmin * (b[bi].scales[sb] >> 4);
                            float* y = dst + bi * 256 + sb * 16;
                            for (int l = 0; l < 16; ++l) {
                                y[l] = dl * ((q[g * 16 + l] >> (2 * shift)) & 3) - ml;
                            }
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::Q3_K: {
            const auto* b = static_cast<const block_q3_K*>(src_row);
            for (size_t bi = 0; bi < k / 256; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                int8_t sc[16];
                unpack_q3_scales(b[bi].scales, sc);
                for (int chunk = 0; chunk < 2; ++chunk) {
                    const uint8_t* q = b[bi].qs + chunk * 32;
                    for (int shift = 0; shift < 4; ++shift) {
                        const uint8_t hm_bit = static_cast<uint8_t>(1u << (chunk * 4 + shift));
                        for (int g = 0; g < 2; ++g) {
                            const int sb = chunk * 8 + shift * 2 + g;
                            const float dl = d * sc[sb];
                            float* y = dst + bi * 256 + sb * 16;
                            for (int l = 0; l < 16; ++l) {
                                const int qv = ((q[g * 16 + l] >> (2 * shift)) & 3) -
                                               ((b[bi].hmask[g * 16 + l] & hm_bit) ? 0 : 4);
                                y[l] = dl * qv;
                            }
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::Q1_0: {
            const auto* b = static_cast<const block_q1_0*>(src_row);
            for (size_t bi = 0; bi < k / 128; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                for (int j = 0; j < 128; ++j) {
                    dst[bi * 128 + j] = ((b[bi].qs[j >> 3] >> (j & 7)) & 1u) ? d : -d;
                }
            }
            return;
        }
        case GgmlType::PQ1_0: {
            const auto* b = static_cast<const block_pq1_0*>(src_row);
            for (size_t bi = 0; bi < k / 64; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                for (int j = 0; j < 64; ++j) {
                    dst[bi * 64 + j] = ((b[bi].qs[j >> 3] >> (j & 7)) & 1u) ? d : -d;
                }
            }
            return;
        }
        case GgmlType::Q2_0: {
            const auto* b = static_cast<const block_q2_0*>(src_row);
            for (size_t bi = 0; bi < k / 64; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                for (int j = 0; j < 64; ++j) {
                    const int q = (b[bi].qs[j >> 2] >> ((j & 3) * 2)) & 3;
                    dst[bi * 64 + j] = static_cast<float>(q - 1) * d;
                }
            }
            return;
        }
        case GgmlType::PQ2_0: {
            const auto* b = static_cast<const block_pq2_0*>(src_row);
            for (size_t bi = 0; bi < k / 128; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                for (int j = 0; j < 128; ++j) {
                    const int q = (b[bi].qs[j >> 2] >> ((j & 3) * 2)) & 3;
                    dst[bi * 128 + j] = static_cast<float>(q - 1) * d;
                }
            }
            return;
        }
        case GgmlType::PTQ1_0: {
            const auto* b = static_cast<const block_ptq1_0*>(src_row);
            static constexpr uint8_t kPow3[5]  = {1, 3, 9, 27, 81};
            static constexpr size_t  kStages[2] = {16, 8};
            for (size_t bi = 0; bi < k / 128; ++bi) {
                const float d = fp16_to_fp32(b[bi].d);
                float* y = dst + bi * 128;
                size_t j_off = 0;
                for (size_t s = 0; s < 2; ++s) {
                    const size_t c = kStages[s];
                    for (size_t n = 0; n < 5; ++n) {
                        for (size_t m = 0; m < c; ++m) {
                            const uint8_t q  = static_cast<uint8_t>(b[bi].qs[j_off + m] * kPow3[n]);
                            const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                            *y++             = static_cast<float>(xi - 1) * d;
                        }
                    }
                    j_off += c;
                }
                for (size_t n = 0; n < 4; ++n) {
                    for (size_t h = 0; h < 2; ++h) {
                        const uint8_t q  = static_cast<uint8_t>(b[bi].qh[h] * kPow3[n]);
                        const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                        *y++             = static_cast<float>(xi - 1) * d;
                    }
                }
            }
            return;
        }
        default:
            MOKSHA_ASSERT(false, "Unsupported GgmlType in scalar_dequant_row");
    }
}

void scalar_gemv_rows(GgmlType w_type, const void* MOKSHA_RESTRICT w_rows,
                      const float* MOKSHA_RESTRICT x_f32,
                      const block_q8_K* MOKSHA_RESTRICT x_q8k,
                      const block_q8_0* MOKSHA_RESTRICT x_q80,
                      float* MOKSHA_RESTRICT y_out,
                      size_t n_rows, size_t k,
                      uint64_t exact_zero_mask, bool /*is_cold_stream*/) noexcept {
    const size_t row_bytes = ggml_row_bytes(w_type, k);
    const auto* w_base     = static_cast<const uint8_t*>(w_rows);

    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* wr = w_base + r * row_bytes;
        double sum = 0.0;

        switch (w_type) {
            case GgmlType::F32: {
                const auto* wf = reinterpret_cast<const float*>(wr);
                const size_t n_sb = k / 256;
                if (n_sb > 0 && k % 256 == 0) {
                    for (size_t sb = 0; sb < n_sb; ++sb) {
                        if (sb < 64 && ((exact_zero_mask >> sb) & 1ULL)) continue;
                        for (size_t i = 0; i < 256; ++i) {
                            sum += static_cast<double>(wf[sb * 256 + i]) * x_f32[sb * 256 + i];
                        }
                    }
                } else {
                    for (size_t i = 0; i < k; ++i) sum += static_cast<double>(wf[i]) * x_f32[i];
                }
                break;
            }
            case GgmlType::F16: {
                const auto* wh = reinterpret_cast<const uint16_t*>(wr);
                for (size_t i = 0; i < k; ++i) {
                    if ((i / 256) < 64 && ((exact_zero_mask >> (i / 256)) & 1ULL)) {
                        i += 255;
                        continue;
                    }
                    sum += static_cast<double>(fp16_to_fp32(wh[i])) * x_f32[i];
                }
                break;
            }
            case GgmlType::BF16: {
                const auto* wb = reinterpret_cast<const uint16_t*>(wr);
                for (size_t i = 0; i < k; ++i) {
                    if ((i / 256) < 64 && ((exact_zero_mask >> (i / 256)) & 1ULL)) {
                        i += 255;
                        continue;
                    }
                    sum += static_cast<double>(bf16_to_fp32(wb[i])) * x_f32[i];
                }
                break;
            }
            case GgmlType::Q8_0: {
                const auto* wb = reinterpret_cast<const block_q8_0*>(wr);
                const size_t nb = k / 32;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    const float dx = fp16_to_fp32(x_q80[b].d);
                    int32_t isum = 0;
                    for (size_t j = 0; j < 32; ++j) isum += wb[b].qs[j] * x_q80[b].qs[j];
                    sum += static_cast<double>(dw * dx) * isum;
                }
                break;
            }
            case GgmlType::Q4_0: {
                const auto* wb = reinterpret_cast<const block_q4_0*>(wr);
                const size_t nb = k / 32;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    const float dx = fp16_to_fp32(x_q80[b].d);
                    int32_t isum = 0;
                    for (size_t j = 0; j < 16; ++j) {
                        isum += (static_cast<int>(wb[b].qs[j] & 0x0F) - 8) * x_q80[b].qs[j];
                        isum += (static_cast<int>(wb[b].qs[j] >> 4) - 8) * x_q80[b].qs[j + 16];
                    }
                    sum += static_cast<double>(dw * dx) * isum;
                }
                break;
            }
            case GgmlType::Q4_1: {
                const auto* wb = reinterpret_cast<const block_q4_1*>(wr);
                const size_t nb = k / 32;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    const float mw = fp16_to_fp32(wb[b].m);
                    const float dx = fp16_to_fp32(x_q80[b].d);
                    int32_t u_dot = 0, x_sum = 0;
                    for (size_t j = 0; j < 16; ++j) {
                        u_dot += static_cast<int>(wb[b].qs[j] & 0x0F) * x_q80[b].qs[j];
                        u_dot += static_cast<int>(wb[b].qs[j] >> 4) * x_q80[b].qs[j + 16];
                        x_sum += x_q80[b].qs[j] + x_q80[b].qs[j + 16];
                    }
                    sum += static_cast<double>(dw * dx) * u_dot + static_cast<double>(mw * dx) * x_sum;
                }
                break;
            }
            case GgmlType::Q5_0: {
                const auto* wb = reinterpret_cast<const block_q5_0*>(wr);
                const size_t nb = k / 32;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    const float dx = fp16_to_fp32(x_q80[b].d);
                    uint32_t qh = 0;
                    std::memcpy(&qh, wb[b].qh, sizeof(uint32_t));
                    int32_t isum = 0;
                    for (size_t j = 0; j < 16; ++j) {
                        const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                        const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                        isum += (static_cast<int>((wb[b].qs[j] & 0x0F) | xh0) - 16) * x_q80[b].qs[j];
                        isum += (static_cast<int>((wb[b].qs[j] >> 4) | xh1) - 16) * x_q80[b].qs[j + 16];
                    }
                    sum += static_cast<double>(dw * dx) * isum;
                }
                break;
            }
            case GgmlType::Q5_1: {
                const auto* wb = reinterpret_cast<const block_q5_1*>(wr);
                const size_t nb = k / 32;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    const float mw = fp16_to_fp32(wb[b].m);
                    const float dx = fp16_to_fp32(x_q80[b].d);
                    uint32_t qh = 0;
                    std::memcpy(&qh, wb[b].qh, sizeof(uint32_t));
                    int32_t u_dot = 0, x_sum = 0;
                    for (size_t j = 0; j < 16; ++j) {
                        const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                        const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                        u_dot += static_cast<int>((wb[b].qs[j] & 0x0F) | xh0) * x_q80[b].qs[j];
                        u_dot += static_cast<int>((wb[b].qs[j] >> 4) | xh1) * x_q80[b].qs[j + 16];
                        x_sum += x_q80[b].qs[j] + x_q80[b].qs[j + 16];
                    }
                    sum += static_cast<double>(dw * dx) * u_dot + static_cast<double>(mw * dx) * x_sum;
                }
                break;
            }
            case GgmlType::IQ4_NL: {
                const auto* wb = reinterpret_cast<const block_iq4_nl*>(wr);
                const size_t nb = k / 32;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 8) < 64 && ((exact_zero_mask >> (b / 8)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    const float dx = fp16_to_fp32(x_q80[b].d);
                    int32_t isum = 0;
                    for (size_t j = 0; j < 16; ++j) {
                        isum += kValuesIQ4NL[wb[b].qs[j] & 0x0F] * x_q80[b].qs[j];
                        isum += kValuesIQ4NL[wb[b].qs[j] >> 4] * x_q80[b].qs[j + 16];
                    }
                    sum += static_cast<double>(dw * dx) * isum;
                }
                break;
            }
            case GgmlType::IQ4_XS: {
                const auto* wb = reinterpret_cast<const block_iq4_xs*>(wr);
                const size_t nb = k / 256;
                for (size_t b = 0; b < nb; ++b) {
                    if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                    const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                    int32_t isum = 0;
                    for (int ib = 0; ib < 8; ++ib) {
                        const int ls = ((wb[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                       (((wb[b].scales_h >> (2 * ib)) & 3) << 4);
                        const int sc = ls - 32;
                        const uint8_t* q  = wb[b].qs + ib * 16;
                        const int8_t*  xq = x_q8k[b].qs + ib * 32;
                        int32_t dot = 0;
                        for (int j = 0; j < 16; ++j) {
                            dot += kValuesIQ4NL[q[j] & 0x0F] * xq[j] +
                                   kValuesIQ4NL[q[j] >> 4] * xq[j + 16];
                        }
                        isum += sc * dot;
                    }
                    sum += static_cast<double>(d) * isum;
                }
                break;
            }
            case GgmlType::TQ1_0: {
                const auto* wb = reinterpret_cast<const block_tq1_0*>(wr);
                static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
                const size_t nb = k / 256;
                for (size_t b = 0; b < nb; ++b) {
                    if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                    const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                    const int8_t* xq = x_q8k[b].qs;
                    int32_t isum = 0;
                    for (int n = 0; n < 5; ++n) {
                        for (int m = 0; m < 32; ++m) {
                            const uint8_t q  = static_cast<uint8_t>(wb[b].qs[m] * kPow3[n]);
                            const int32_t xi = static_cast<int32_t>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                            isum += xi * xq[n * 32 + m];
                        }
                    }
                    for (int n = 0; n < 5; ++n) {
                        for (int m = 0; m < 16; ++m) {
                            const uint8_t q  = static_cast<uint8_t>(wb[b].qs[32 + m] * kPow3[n]);
                            const int32_t xi = static_cast<int32_t>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                            isum += xi * xq[160 + n * 16 + m];
                        }
                    }
                    for (int n = 0; n < 4; ++n) {
                        for (int m = 0; m < 4; ++m) {
                            const uint8_t q  = static_cast<uint8_t>(wb[b].qh[m] * kPow3[n]);
                            const int32_t xi = static_cast<int32_t>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                            isum += xi * xq[240 + n * 4 + m];
                        }
                    }
                    sum += static_cast<double>(d) * isum;
                }
                break;
            }
            case GgmlType::TQ2_0: {
                const auto* wb = reinterpret_cast<const block_tq2_0*>(wr);
                const size_t nb = k / 256;
                for (size_t b = 0; b < nb; ++b) {
                    if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                    const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                    int32_t isum = 0;
                    for (int chunk = 0; chunk < 2; ++chunk) {
                        const uint8_t* q = wb[b].qs + chunk * 32;
                        for (int shift = 0; shift < 4; ++shift) {
                            const int8_t* xq = x_q8k[b].qs + chunk * 128 + shift * 32;
                            for (int l = 0; l < 32; ++l) {
                                const int32_t xi = static_cast<int32_t>((q[l] >> (2 * shift)) & 3) - 1;
                                isum += xi * xq[l];
                            }
                        }
                    }
                    sum += static_cast<double>(d) * isum;
                }
                break;
            }
            case GgmlType::Q4_K: {
                const auto* wb = reinterpret_cast<const block_q4_K*>(wr);
                const size_t nb = k / 256;
                for (size_t b = 0; b < nb; ++b) {
                    if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                    const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                    const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                    int32_t sum_sc = 0, sum_min = 0;
                    for (int chunk = 0; chunk < 4; ++chunk) {
                        uint8_t sc0, m0, sc1, m1;
                        unpack_k4_scale_min(2 * chunk + 0, wb[b].scales, &sc0, &m0);
                        unpack_k4_scale_min(2 * chunk + 1, wb[b].scales, &sc1, &m1);
                        const uint8_t* q  = wb[b].qs + chunk * 32;
                        const int8_t*  xq = x_q8k[b].qs + chunk * 64;
                        int32_t dot0 = 0, dot1 = 0;
                        for (int l = 0; l < 32; ++l) {
                            dot0 += (q[l] & 0x0F) * xq[l];
                            dot1 += (q[l] >> 4) * xq[l + 32];
                        }
                        sum_sc  += sc0 * dot0 + sc1 * dot1;
                        sum_min += m0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                                   m1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                    }
                    sum += static_cast<double>(d) * sum_sc - static_cast<double>(dmin) * sum_min;
                }
                break;
            }
            case GgmlType::Q5_K: {
                const auto* wb = reinterpret_cast<const block_q5_K*>(wr);
                const size_t nb = k / 256;
                for (size_t b = 0; b < nb; ++b) {
                    if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                    const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                    const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                    int32_t sum_sc = 0, sum_min = 0;
                    for (int chunk = 0; chunk < 4; ++chunk) {
                        uint8_t sc0, m0, sc1, m1;
                        unpack_k4_scale_min(2 * chunk + 0, wb[b].scales, &sc0, &m0);
                        unpack_k4_scale_min(2 * chunk + 1, wb[b].scales, &sc1, &m1);
                        const uint8_t* q  = wb[b].qs + chunk * 32;
                        const int8_t*  xq = x_q8k[b].qs + chunk * 64;
                        const uint8_t u0  = static_cast<uint8_t>(1u << (2 * chunk));
                        const uint8_t u1  = static_cast<uint8_t>(1u << (2 * chunk + 1));
                        int32_t dot0 = 0, dot1 = 0;
                        for (int l = 0; l < 32; ++l) {
                            dot0 += ((q[l] & 0x0F) + ((wb[b].qh[l] & u0) ? 16 : 0)) * xq[l];
                            dot1 += ((q[l] >> 4) + ((wb[b].qh[l] & u1) ? 16 : 0)) * xq[l + 32];
                        }
                        sum_sc  += sc0 * dot0 + sc1 * dot1;
                        sum_min += m0 * (x_q8k[b].bsums[4 * chunk + 0] + x_q8k[b].bsums[4 * chunk + 1]) +
                                   m1 * (x_q8k[b].bsums[4 * chunk + 2] + x_q8k[b].bsums[4 * chunk + 3]);
                    }
                    sum += static_cast<double>(d) * sum_sc - static_cast<double>(dmin) * sum_min;
                }
                break;
            }
            case GgmlType::Q6_K: {
                const auto* wb = reinterpret_cast<const block_q6_K*>(wr);
                const size_t nb = k / 256;
                for (size_t b = 0; b < nb; ++b) {
                    if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                    const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                    int32_t isum = 0;
                    for (int half = 0; half < 2; ++half) {
                        const uint8_t* ql = wb[b].ql + half * 64;
                        const uint8_t* qh = wb[b].qh + half * 32;
                        const int8_t*  sc = wb[b].scales + half * 8;
                        const int8_t*  xq = x_q8k[b].qs + half * 128;
                        for (int l = 0; l < 32; ++l) {
                            const int is = l / 16;
                            const int q1 = static_cast<int>((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                            const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                            const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                            isum += sc[is + 0] * q1 * xq[l + 0] +
                                    sc[is + 2] * q2 * xq[l + 32] +
                                    sc[is + 4] * q3 * xq[l + 64] +
                                    sc[is + 6] * q4 * xq[l + 96];
                        }
                    }
                    sum += static_cast<double>(d) * isum;
                }
                break;
            }
            case GgmlType::Q2_K: {
                const auto* wb = reinterpret_cast<const block_q2_K*>(wr);
                const size_t nb = k / 256;
                for (size_t b = 0; b < nb; ++b) {
                    if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                    const float d    = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                    const float dmin = fp16_to_fp32(wb[b].dmin) * x_q8k[b].d;
                    int32_t sum_sc = 0, sum_min = 0;
                    for (int chunk = 0; chunk < 2; ++chunk) {
                        const uint8_t* q = wb[b].qs + chunk * 32;
                        for (int shift = 0; shift < 4; ++shift) {
                            for (int g = 0; g < 2; ++g) {
                                const int sb = chunk * 8 + shift * 2 + g;
                                const int sc = wb[b].scales[sb] & 0x0F;
                                const int mn = wb[b].scales[sb] >> 4;
                                const int8_t* xq = x_q8k[b].qs + sb * 16;
                                int32_t dot = 0;
                                for (int l = 0; l < 16; ++l) {
                                    dot += ((q[g * 16 + l] >> (2 * shift)) & 3) * xq[l];
                                }
                                sum_sc  += sc * dot;
                                sum_min += mn * x_q8k[b].bsums[sb];
                            }
                        }
                    }
                    sum += static_cast<double>(d) * sum_sc - static_cast<double>(dmin) * sum_min;
                }
                break;
            }
            case GgmlType::Q3_K: {
                const auto* wb = reinterpret_cast<const block_q3_K*>(wr);
                const size_t nb = k / 256;
                for (size_t b = 0; b < nb; ++b) {
                    if (b < 64 && ((exact_zero_mask >> b) & 1ULL)) continue;
                    const float d = fp16_to_fp32(wb[b].d) * x_q8k[b].d;
                    int8_t sc[16];
                    unpack_q3_scales(wb[b].scales, sc);
                    int32_t isum = 0;
                    for (int chunk = 0; chunk < 2; ++chunk) {
                        const uint8_t* q = wb[b].qs + chunk * 32;
                        for (int shift = 0; shift < 4; ++shift) {
                            const uint8_t hm_bit = static_cast<uint8_t>(1u << (chunk * 4 + shift));
                            for (int g = 0; g < 2; ++g) {
                                const int sb = chunk * 8 + shift * 2 + g;
                                const int8_t* xq = x_q8k[b].qs + sb * 16;
                                int32_t dot = 0;
                                for (int l = 0; l < 16; ++l) {
                                    const int qv = ((q[g * 16 + l] >> (2 * shift)) & 3) -
                                                   ((wb[b].hmask[g * 16 + l] & hm_bit) ? 0 : 4);
                                    dot += qv * xq[l];
                                }
                                isum += sc[sb] * dot;
                            }
                        }
                    }
                    sum += static_cast<double>(d) * isum;
                }
                break;
            }
            case GgmlType::Q1_0: {
                const auto* wb = reinterpret_cast<const block_q1_0*>(wr);
                const size_t nb = k / 128;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 2) < 64 && ((exact_zero_mask >> (b / 2)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    for (size_t sub = 0; sub < 4; ++sub) {
                        const block_q8_0& xb = x_q80[b * 4 + sub];
                        const float d = dw * fp16_to_fp32(xb.d);
                        int32_t dot = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int idx = static_cast<int>(sub * 32) + j;
                            const int w   = ((wb[b].qs[idx >> 3] >> (idx & 7)) & 1u) ? 1 : -1;
                            dot += w * xb.qs[j];
                        }
                        sum += static_cast<double>(d) * dot;
                    }
                }
                break;
            }
            case GgmlType::PQ1_0: {
                const auto* wb = reinterpret_cast<const block_pq1_0*>(wr);
                const size_t nb = k / 64;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 4) < 64 && ((exact_zero_mask >> (b / 4)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    for (size_t sub = 0; sub < 2; ++sub) {
                        const block_q8_0& xb = x_q80[b * 2 + sub];
                        const float d = dw * fp16_to_fp32(xb.d);
                        int32_t dot = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int idx = static_cast<int>(sub * 32) + j;
                            const int w   = ((wb[b].qs[idx >> 3] >> (idx & 7)) & 1u) ? 1 : -1;
                            dot += w * xb.qs[j];
                        }
                        sum += static_cast<double>(d) * dot;
                    }
                }
                break;
            }
            case GgmlType::Q2_0: {
                const auto* wb = reinterpret_cast<const block_q2_0*>(wr);
                const size_t nb = k / 64;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 4) < 64 && ((exact_zero_mask >> (b / 4)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    for (size_t sub = 0; sub < 2; ++sub) {
                        const block_q8_0& xb = x_q80[b * 2 + sub];
                        const float d = dw * fp16_to_fp32(xb.d);
                        int32_t dot = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int idx = static_cast<int>(sub * 32) + j;
                            const int q   = (wb[b].qs[idx >> 2] >> ((idx & 3) * 2)) & 3;
                            dot += (q - 1) * xb.qs[j];
                        }
                        sum += static_cast<double>(d) * dot;
                    }
                }
                break;
            }
            case GgmlType::PQ2_0: {
                const auto* wb = reinterpret_cast<const block_pq2_0*>(wr);
                const size_t nb = k / 128;
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 2) < 64 && ((exact_zero_mask >> (b / 2)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    for (size_t sub = 0; sub < 4; ++sub) {
                        const block_q8_0& xb = x_q80[b * 4 + sub];
                        const float d = dw * fp16_to_fp32(xb.d);
                        int32_t dot = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int idx = static_cast<int>(sub * 32) + j;
                            const int q   = (wb[b].qs[idx >> 2] >> ((idx & 3) * 2)) & 3;
                            dot += (q - 1) * xb.qs[j];
                        }
                        sum += static_cast<double>(d) * dot;
                    }
                }
                break;
            }
            case GgmlType::PTQ1_0: {
                const auto* wb = reinterpret_cast<const block_ptq1_0*>(wr);
                static constexpr uint8_t kPow3[5]   = {1, 3, 9, 27, 81};
                static constexpr size_t  kStages[2] = {16, 8};
                const size_t nb = k / 128;
                int8_t trits[128];
                for (size_t b = 0; b < nb; ++b) {
                    if ((b / 2) < 64 && ((exact_zero_mask >> (b / 2)) & 1ULL)) continue;
                    const float dw = fp16_to_fp32(wb[b].d);
                    size_t out_i = 0, j_off = 0;
                    for (size_t s = 0; s < 2; ++s) {
                        const size_t c = kStages[s];
                        for (size_t n = 0; n < 5; ++n) {
                            for (size_t m = 0; m < c; ++m) {
                                const uint8_t q  = static_cast<uint8_t>(wb[b].qs[j_off + m] * kPow3[n]);
                                const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                                trits[out_i++]   = static_cast<int8_t>(xi - 1);
                            }
                        }
                        j_off += c;
                    }
                    for (size_t n = 0; n < 4; ++n) {
                        for (size_t h = 0; h < 2; ++h) {
                            const uint8_t q  = static_cast<uint8_t>(wb[b].qh[h] * kPow3[n]);
                            const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                            trits[out_i++]   = static_cast<int8_t>(xi - 1);
                        }
                    }
                    for (size_t sub = 0; sub < 4; ++sub) {
                        const block_q8_0& xb = x_q80[b * 4 + sub];
                        const float d = dw * fp16_to_fp32(xb.d);
                        int32_t dot = 0;
                        for (int j = 0; j < 32; ++j) {
                            dot += trits[sub * 32 + j] * xb.qs[j];
                        }
                        sum += static_cast<double>(d) * dot;
                    }
                }
                break;
            }
            case GgmlType::IQ2_XXS: {
                const auto* b = reinterpret_cast<const block_iq2_xxs*>(static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k));
                const size_t nb = k / QK_K;
                double sumf = 0.0;
                if (x_q8k) {
                    for (size_t i = 0; i < nb; ++i) {
                        const block_q8_K* yb = &x_q8k[i];
                        const float d = fp16_to_fp32(b[i].d) * yb->d;
                        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(b[i].qs);
                        const int8_t* q8 = yb->qs;
                        int32_t bsum = 0;
                        for (int ib32 = 0; ib32 < (int)(QK_K/32); ++ib32) {
                            uint32_t aux32[2];
                            std::memcpy(aux32, q2, 2*sizeof(uint32_t));
                            q2 += 4;
                            const uint32_t ls = 2u*(aux32[1] >> 28) + 1u;
                            int32_t sumi = 0;
                            const uint8_t* aux8p = reinterpret_cast<const uint8_t*>(aux32);
                            for (int l = 0; l < 4; ++l) {
                                const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8p[l]);
                                const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7*l)) & 127];
                                for (int j = 0; j < 8; ++j) {
                                    sumi += (int)grid[j] * (int)q8[j] * ((signs & kmask_iq2xs[j]) ? -1 : 1);
                                }
                                q8 += 8;
                            }
                            bsum += sumi * (int32_t)ls;
                        }
                        sumf += (double)d * (double)bsum;
                    }
                    y_out[r] = (float)(0.125 * sumf);
                    continue;
                }
                // f32 fallback
                std::vector<float> ytmp(256);
                for (size_t i = 0; i < nb; ++i) {
                    const float d = fp16_to_fp32(b[i].d);
                    for (int ib32 = 0; ib32 < 256/32; ++ib32) {
                        uint32_t aux32[2];
                        std::memcpy(aux32, b[i].qs + 4*ib32, 2*sizeof(uint32_t));
                        const uint8_t* aux8p = reinterpret_cast<const uint8_t*>(aux32);
                        const float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
                        for (int l = 0; l < 4; ++l) {
                            const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8p[l]);
                            const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> (7*l)) & 127];
                            for (int j = 0; j < 8; ++j) ytmp[ib32*32 + l*8 + j] = db * (float)grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
                        }
                    }
                    const size_t off = i * 256;
                    if (x_f32) {
                        for (size_t j = 0; j < 256; ++j) sumf += (double)ytmp[j] * (double)x_f32[off+j];
                    }
                }
                y_out[r] = (float)sumf;
                continue;
            }
            case GgmlType::IQ2_XS: {
                const auto* b = reinterpret_cast<const block_iq2_xs*>(static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k));
                const size_t nb = k / QK_K;
                double sumf = 0.0;
                if (x_q8k) {
                    for (size_t i = 0; i < nb; ++i) {
                        const block_q8_K* yb = &x_q8k[i];
                        const float d = fp16_to_fp32(b[i].d) * yb->d;
                        const uint16_t* q2 = b[i].qs;
                        const uint8_t* sc = b[i].scales;
                        const int8_t* q8 = yb->qs;
                        int32_t bsum = 0;
                        for (int ib32 = 0; ib32 < (int)(QK_K/32); ++ib32) {
                            const int ls1 = 2*((int)sc[ib32] & 0xf) + 1;
                            const int ls2 = 2*((int)sc[ib32] >>  4) + 1;
                            int32_t sumi = 0;
                            for (int l = 0; l < 2; ++l) {
                                const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2xs_grid + (q2[l] & 511));
                                const uint8_t signs = ksigns_iq2xs[q2[l] >> 9];
                                for (int j = 0; j < 8; ++j) sumi += (int)grid[j] * (int)q8[j] * ((signs & kmask_iq2xs[j]) ? -1 : 1);
                                q8 += 8;
                            }
                            bsum += sumi * ls1;
                            sumi = 0;
                            for (int l = 2; l < 4; ++l) {
                                const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2xs_grid + (q2[l] & 511));
                                const uint8_t signs = ksigns_iq2xs[q2[l] >> 9];
                                for (int j = 0; j < 8; ++j) sumi += (int)grid[j] * (int)q8[j] * ((signs & kmask_iq2xs[j]) ? -1 : 1);
                                q8 += 8;
                            }
                            bsum += sumi * ls2;
                            q2 += 4;
                        }
                        sumf += (double)d * (double)bsum;
                    }
                    y_out[r] = (float)(0.125 * sumf);
                    continue;
                }
                std::vector<float> tmp(k, 0.0f);
                const uint8_t* rowp = static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k);
                scalar_dequant_row(w_type, rowp, tmp.data(), k);
                double acc = 0.0;
                if (x_f32) for (size_t i = 0; i < k; ++i) acc += (double)tmp[i] * (double)x_f32[i];
                y_out[r] = (float)acc;
                continue;
            }
            case GgmlType::IQ2_S: {
                const auto* b = reinterpret_cast<const block_iq2_s*>(static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k));
                const size_t nb = k / QK_K;
                double sumf = 0.0;
                if (x_q8k) {
                    for (size_t i = 0; i < nb; ++i) {
                        const block_q8_K* yb = &x_q8k[i];
                        const float d = fp16_to_fp32(b[i].d) * yb->d;
                        const uint8_t* qs = b[i].qs;
                        const uint8_t* qh = b[i].qh;
                        const uint8_t* signs_p = qs + QK_K/8;
                        const int8_t* q8 = yb->qs;
                        int32_t bsum = 0;
                        for (int ib32 = 0; ib32 < (int)(QK_K/32); ++ib32) {
                            const int ls1 = 1 + 2*((int)b[i].scales[ib32] & 0xf);
                            const int ls2 = 1 + 2*((int)b[i].scales[ib32] >>  4);
                            int32_t sumi1 = 0, sumi2 = 0;
                            for (int l = 0; l < 2; ++l) {
                                const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2*l)) & 0x300)));
                                for (int j = 0; j < 8; ++j) {
                                    sumi1 += (int)q8[j] * (int)grid[j] * ((signs_p[l] & kmask_iq2xs[j]) ? -1 : 1);
                                }
                                q8 += 8;
                            }
                            for (int l = 2; l < 4; ++l) {
                                const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2*l)) & 0x300)));
                                for (int j = 0; j < 8; ++j) {
                                    sumi2 += (int)q8[j] * (int)grid[j] * ((signs_p[l] & kmask_iq2xs[j]) ? -1 : 1);
                                }
                                q8 += 8;
                            }
                            bsum += ls1 * sumi1 + ls2 * sumi2;
                            qs += 4;
                            signs_p += 4;
                        }
                        sumf += (double)d * (double)bsum;
                    }
                    y_out[r] = (float)(0.125 * sumf);
                    continue;
                }
                std::vector<float> tmp(k, 0.0f);
                const uint8_t* rowp = static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k);
                scalar_dequant_row(w_type, rowp, tmp.data(), k);
                double acc = 0.0;
                if (x_f32) for (size_t i = 0; i < k; ++i) acc += (double)tmp[i] * (double)x_f32[i];
                y_out[r] = (float)acc;
                continue;
            }
            case GgmlType::IQ3_XXS: {
                const auto* b = reinterpret_cast<const block_iq3_xxs*>(static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k));
                const size_t nb = k / QK_K;
                double sumf = 0.0;
                if (x_q8k) {
                    for (size_t i = 0; i < nb; ++i) {
                        const block_q8_K* yb = &x_q8k[i];
                        const float d = fp16_to_fp32(b[i].d) * yb->d;
                        const uint8_t* q3 = b[i].qs;
                        const uint8_t* gas = b[i].qs + QK_K/4;
                        const int8_t* q8 = yb->qs;
                        int32_t bsum = 0;
                        for (int ib32 = 0; ib32 < (int)(QK_K/32); ++ib32) {
                            uint32_t aux32 = 0;
                            std::memcpy(&aux32, gas, sizeof(uint32_t)); gas += sizeof(uint32_t);
                            const uint32_t ls = 2u*(aux32 >> 28) + 1u;
                            int32_t sumi = 0;
                            for (int l = 0; l < 4; ++l) {
                                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + q3[2*l + 0]);
                                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + q3[2*l + 1]);
                                const uint8_t  signs = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
                                for (int j = 0; j < 4; ++j) {
                                    sumi += (int)grid1[j] * (int)q8[j + 0] * ((signs & kmask_iq2xs[j + 0]) ? -1 : 1);
                                    sumi += (int)grid2[j] * (int)q8[j + 4] * ((signs & kmask_iq2xs[j + 4]) ? -1 : 1);
                                }
                                q8 += 8;
                            }
                            q3 += 8;
                            bsum += sumi * (int32_t)ls;
                        }
                        sumf += (double)d * (double)bsum;
                    }
                    y_out[r] = (float)(0.125 * sumf);
                    continue;
                }
                std::vector<float> tmp(k, 0.0f);
                const uint8_t* rowp = static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k);
                scalar_dequant_row(w_type, rowp, tmp.data(), k);
                double acc = 0.0;
                if (x_f32) for (size_t i = 0; i < k; ++i) acc += (double)tmp[i] * (double)x_f32[i];
                y_out[r] = (float)acc;
                continue;
            }
            case GgmlType::IQ3_S: {
                const auto* b = reinterpret_cast<const block_iq3_s*>(static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k));
                const size_t nb = k / QK_K;
                double sumf = 0.0;
                if (x_q8k) {
                    for (size_t i = 0; i < nb; ++i) {
                        const block_q8_K* yb = &x_q8k[i];
                        const float d = fp16_to_fp32(b[i].d) * yb->d;
                        const uint8_t* qs = b[i].qs;
                        const uint8_t* qh = b[i].qh;
                        const uint8_t* signs = b[i].signs;
                        const int8_t* q8 = yb->qs;
                        int32_t bsum = 0;
                        for (int ib32 = 0; ib32 < (int)(QK_K/32); ib32 += 2) {
                            const uint32_t ls1 = 2u*((uint32_t)b[i].scales[ib32/2] & 0xf) + 1u;
                            const uint32_t ls2 = 2u*((uint32_t)b[i].scales[ib32/2] >>  4) + 1u;
                            int32_t sumi = 0;
                            for (int l = 0; l < 4; ++l) {
                                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2*l+0] | ((qh[ib32+0] << (8-2*l)) & 256)));
                                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2*l+1] | ((qh[ib32+0] << (7-2*l)) & 256)));
                                for (int j = 0; j < 4; ++j) {
                                    sumi += (int)grid1[j] * (int)q8[j+0] * ((signs[l] & kmask_iq2xs[j+0]) ? -1 : 1);
                                    sumi += (int)grid2[j] * (int)q8[j+4] * ((signs[l] & kmask_iq2xs[j+4]) ? -1 : 1);
                                }
                                q8 += 8;
                            }
                            qs += 8; signs += 4;
                            bsum += (int32_t)(sumi * (int32_t)ls1);
                            sumi = 0;
                            for (int l = 0; l < 4; ++l) {
                                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2*l+0] | ((qh[ib32+1] << (8-2*l)) & 256)));
                                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2*l+1] | ((qh[ib32+1] << (7-2*l)) & 256)));
                                for (int j = 0; j < 4; ++j) {
                                    sumi += (int)grid1[j] * (int)q8[j+0] * ((signs[l] & kmask_iq2xs[j+0]) ? -1 : 1);
                                    sumi += (int)grid2[j] * (int)q8[j+4] * ((signs[l] & kmask_iq2xs[j+4]) ? -1 : 1);
                                }
                                q8 += 8;
                            }
                            qs += 8; signs += 4;
                            bsum += (int32_t)(sumi * (int32_t)ls2);
                        }
                        sumf += (double)d * (double)bsum;
                    }
                    y_out[r] = (float)sumf;
                    continue;
                }
                std::vector<float> tmp(k, 0.0f);
                const uint8_t* rowp = static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k);
                scalar_dequant_row(w_type, rowp, tmp.data(), k);
                double acc = 0.0;
                if (x_f32) for (size_t i = 0; i < k; ++i) acc += (double)tmp[i] * (double)x_f32[i];
                y_out[r] = (float)acc;
                continue;
            }
            case GgmlType::IQ1_S: {
                const auto* b = reinterpret_cast<const block_iq1_s*>(static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k));
                const size_t nb = k / QK_K;
                double sumf = 0.0;
                if (x_q8k) {
                    for (size_t i = 0; i < nb; ++i) {
                        const block_q8_K* yb = &x_q8k[i];
                        const int8_t* q8 = yb->qs;
                        const uint8_t* qs = b[i].qs;
                        const uint16_t* qh = b[i].qh;
                        int sumi = 0, sumi1 = 0;
                        for (int ib = 0; ib < (int)(QK_K/32); ++ib) {
                            const int ls = 2*(((int)qh[ib] >> 12) & 7) + 1;
                            const int delta = (qh[ib] & 0x8000) ? -1 : 1;
                            int lsum = 0;
                            for (int l = 0; l < 4; ++l) {
                                const int8_t* grid = reinterpret_cast<const int8_t*>(iq1s_grid) + (qs[l] | ((((qh[ib] >> (3*l)) & 7) << 8)));
                                for (int j = 0; j < 8; ++j) lsum += (int)q8[j] * (int)grid[j];
                                q8 += 8;
                            }
                            sumi  += ls * lsum;
                            sumi1 += ls * delta * ((int)yb->bsums[2*ib+0] + (int)yb->bsums[2*ib+1]);
                            qs += 4;
                        }
                        sumf += (double)fp16_to_fp32(b[i].d) * (double)yb->d * ((double)sumi + (double)IQ1S_DELTA * (double)sumi1);
                    }
                    y_out[r] = (float)sumf;
                    continue;
                }
                std::vector<float> tmp(k, 0.0f);
                const uint8_t* rowp = static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k);
                scalar_dequant_row(w_type, rowp, tmp.data(), k);
                double acc = 0.0;
                if (x_f32) for (size_t i = 0; i < k; ++i) acc += (double)tmp[i] * (double)x_f32[i];
                y_out[r] = (float)acc;
                continue;
            }
            case GgmlType::IQ1_M: {
                const auto* b = reinterpret_cast<const block_iq1_m*>(static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k));
                const size_t nb = k / QK_K;
                double sumf = 0.0;
                if (x_q8k) {
                    for (size_t i = 0; i < nb; ++i) {
                        const block_q8_K* yb = &x_q8k[i];
                        const int8_t* q8 = yb->qs;
                        const uint8_t* qs = b[i].qs;
                        const uint8_t* qh = b[i].qh;
                        const uint16_t* sc = reinterpret_cast<const uint16_t*>(b[i].scales);
                        iq1m_scale_t scale;
                        scale.u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
                        int sumi1 = 0, sumi2 = 0;
                        for (int ib = 0; ib < (int)(QK_K/32); ++ib) {
                            const int delta0 = (qh[0] & 0x08) ? -1 : 1;
                            const int delta1 = (qh[0] & 0x80) ? -1 : 1;
                            const int delta2 = (qh[1] & 0x08) ? -1 : 1;
                            const int delta3 = (qh[1] & 0x80) ? -1 : 1;
                            int sum1_0 = 0, sum1_1 = 0, sum2_0 = 0, sum2_1 = 0;
                            for (int l = 0; l < 4; ++l) {
                                const int8_t* grid = reinterpret_cast<const int8_t*>(iq1s_grid) + (qs[l] | ((((uint16_t)qh[l/2] << (8 - 4*(l%2))) & 0x700)));
                                int lsum1 = 0, lsum2 = 0;
                                for (int j = 0; j < 8; ++j) { lsum1 += (int)q8[j] * (int)grid[j]; lsum2 += (int)q8[j]; }
                                q8 += 8;
                                if (l/2 == 0) { sum1_0 += lsum1; sum2_0 += lsum2 * ((l%2==0)?delta0:delta1); }
                                else          { sum1_1 += lsum1; sum2_1 += lsum2 * ((l%2==0)?delta2:delta3); }
                            }
                            const int ls1 = 2*(((int)sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1;
                            const int ls2 = 2*(((int)sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1;
                            sumi1 += sum1_0 * ls1 + sum1_1 * ls2;
                            sumi2 += sum2_0 * ls1 + sum2_1 * ls2;
                            qs += 4;
                            qh += 2;
                        }
                        sumf += (double)fp16_to_fp32(scale.f16) * (double)yb->d * ((double)sumi1 + (double)IQ1M_DELTA * (double)sumi2);
                    }
                    y_out[r] = (float)sumf;
                    continue;
                }
                std::vector<float> tmp(k, 0.0f);
                const uint8_t* rowp = static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k);
                scalar_dequant_row(w_type, rowp, tmp.data(), k);
                double acc = 0.0;
                if (x_f32) for (size_t i = 0; i < k; ++i) acc += (double)tmp[i] * (double)x_f32[i];
                y_out[r] = (float)acc;
                continue;
            }
            default: {
                std::vector<float> tmp(k, 0.0f);
                const uint8_t* rowp = static_cast<const uint8_t*>(w_rows) + r * ggml_row_bytes(w_type, k);
                scalar_dequant_row(w_type, rowp, tmp.data(), k);
                double acc = 0.0;
                if (x_f32) {
                    for (size_t i = 0; i < k; ++i) acc += (double)tmp[i] * (double)x_f32[i];
                }
                sum = acc;
                break;
            }
        }

        y_out[r] = static_cast<float>(sum);
    }
}

void scalar_rmsnorm(float* MOKSHA_RESTRICT dst, const float* MOKSHA_RESTRICT x,
                    const float* MOKSHA_RESTRICT weight, size_t d, float eps) noexcept {
    double ss = 0.0;
    for (size_t i = 0; i < d; ++i) {
        ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(d)) + eps);
    if (weight) {
        for (size_t i = 0; i < d; ++i) dst[i] = x[i] * inv_rms * weight[i];
    } else {
        for (size_t i = 0; i < d; ++i) dst[i] = x[i] * inv_rms;
    }
}

// Zero-centered RMSNorm: identical to scalar_rmsnorm except the stored weight is a
// residual, so the gain is (1 + w). Kept as a SEPARATE entry point rather than a bool
// argument on the existing one: the hot path must not pay a branch per element, and a
// separate symbol means the AVX2/NEON twins can be selected at table-build time, so a
// model that does not need it runs byte-identical code to before.
void scalar_rmsnorm_zc(float* MOKSHA_RESTRICT dst, const float* MOKSHA_RESTRICT x,
                       const float* MOKSHA_RESTRICT weight, size_t d, float eps) noexcept {
    double ss = 0.0;
    for (size_t i = 0; i < d; ++i) {
        ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(d)) + eps);
    if (weight) {
        for (size_t i = 0; i < d; ++i) dst[i] = x[i] * inv_rms * (1.0f + weight[i]);
    } else {
        // No weight at all is not the same as a zero weight: a missing vector must stay a
        // plain unit gain, not become gain 1.0 everywhere via (1 + nothing).
        for (size_t i = 0; i < d; ++i) dst[i] = x[i] * inv_rms;
    }
}

void scalar_rope_inplace(float* MOKSHA_RESTRICT qk, uint32_t n_heads, uint32_t head_dim,
                         uint32_t rope_dim, uint32_t pos, float freq_base, bool neox_style) noexcept {
    const uint32_t rdim = (rope_dim == 0 || rope_dim > head_dim) ? head_dim : (rope_dim & ~1u);
    if (rdim == 0) return;
    const uint32_t half = rdim / 2;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* v = qk + static_cast<size_t>(h) * head_dim;
        for (uint32_t i = 0; i < half; ++i) {
            const float freq  = std::pow(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rdim));
            const float angle = static_cast<float>(pos) * freq;
            const float c     = std::cos(angle);
            const float s     = std::sin(angle);
            if (neox_style) {
                const float v0 = v[i];
                const float v1 = v[i + half];
                v[i]           = v0 * c - v1 * s;
                v[i + half]    = v0 * s + v1 * c;
            } else {
                const float v0 = v[2 * i + 0];
                const float v1 = v[2 * i + 1];
                v[2 * i + 0]   = v0 * c - v1 * s;
                v[2 * i + 1]   = v0 * s + v1 * c;
            }
        }
    }
}

void scalar_act_fused(ActKind kind, const float* MOKSHA_RESTRICT gate,
                      const float* MOKSHA_RESTRICT up, float* MOKSHA_RESTRICT out,
                      size_t n, float swiglu_limit) noexcept {
    if (kind == ActKind::RELU2) {
        for (size_t i = 0; i < n; ++i) {
            const float u = up ? up[i] : gate[i];
            const float r = (u > 0.0f) ? u : 0.0f;
            out[i] = r * r;
        }
        return;
    }
    if (kind == ActKind::GELU) {
        for (size_t i = 0; i < n; ++i) {
            const float g = gate[i];
            const float gelu = 0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
            out[i] = up ? (gelu * up[i]) : gelu;
        }
        return;
    }
    if (kind == ActKind::SWIGLU_OAI) {
        const float lim = (swiglu_limit > 0.0f) ? swiglu_limit : 7.0f;
        for (size_t i = 0; i < n; ++i) {
            const float g = (gate[i] > lim) ? lim : gate[i];
            const float u = (up[i] > lim) ? lim : ((up[i] < -lim) ? -lim : up[i]);
            const float silu = g / (1.0f + std::exp(-1.702f * g));
            out[i] = silu * (u + 1.0f);
        }
        return;
    }
    // Default: SwiGLU = SiLU(gate) * up
    for (size_t i = 0; i < n; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void scalar_fused_gate_up(const KernelTable& kt, GgmlType gate_t, const void* w_gate,
                          GgmlType up_t, const void* w_up,
                          const float* x_f32, const block_q8_K* x_q8k, const block_q8_0* x_q80,
                          ActKind act, float* hidden_out, size_t ffn_dim, size_t n_embd,
                          uint64_t x_zero_mask, bool is_cold_stream) noexcept {
    const size_t gate_rb = w_gate ? ggml_row_bytes(gate_t, n_embd) : 0;
    const size_t up_rb   = ggml_row_bytes(up_t, n_embd);
    const auto* g_ptr    = static_cast<const uint8_t*>(w_gate);
    const auto* u_ptr    = static_cast<const uint8_t*>(w_up);

    constexpr size_t kTile = 16;
    alignas(64) float g_tile[kTile];
    alignas(64) float u_tile[kTile];

    for (size_t r = 0; r < ffn_dim; r += kTile) {
        const size_t chunk = (r + kTile <= ffn_dim) ? kTile : (ffn_dim - r);
        kt.gemv_rows(up_t, u_ptr + r * up_rb, x_f32, x_q8k, x_q80,
                     u_tile, chunk, n_embd, x_zero_mask, is_cold_stream);
        if (g_ptr && act != ActKind::RELU2) {
            kt.gemv_rows(gate_t, g_ptr + r * gate_rb, x_f32, x_q8k, x_q80,
                         g_tile, chunk, n_embd, x_zero_mask, is_cold_stream);
            kt.act_fused(act, g_tile, u_tile, hidden_out + r, chunk, kt.swiglu_limit);
        } else if (act == ActKind::GELU) {
            kt.act_fused(ActKind::GELU, u_tile, nullptr, hidden_out + r, chunk, kt.swiglu_limit);
        } else {
            kt.act_fused(ActKind::RELU2, u_tile, u_tile, hidden_out + r, chunk, kt.swiglu_limit);
        }
    }
}

} // namespace

const KernelTable& get_scalar_kernels() noexcept {
    static const KernelTable kScalar = {
        "scalar_ref_fp64acc",
        &quantize_row_q8_K_ref,
        &quantize_row_q8_0_ref,
        &scalar_gemv_rows,
        &scalar_dequant_row,
        &scalar_rmsnorm,
        &scalar_rmsnorm_zc,
        &scalar_rope_inplace,
        &scalar_act_fused,
        &scalar_fused_gate_up,
        7.0f
    };
    return kScalar;
}

void rope_inplace_scaled(const KernelTable& kt, float* qk, uint32_t n_heads, uint32_t head_dim,
                         uint32_t rope_dim, uint32_t pos, float freq_base, float freq_scale,
                         bool neox_style) noexcept {
    if (freq_scale == 1.0f) {
        kt.rope_inplace(qk, n_heads, head_dim, rope_dim, pos, freq_base, neox_style);
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (kt.rope_inplace == &avx2_rope_inplace) {
        avx2_rope_inplace_scaled(qk, n_heads, head_dim, rope_dim, pos, freq_base, freq_scale, neox_style);
        return;
    }
#endif
    const uint32_t rdim = (rope_dim == 0 || rope_dim > head_dim) ? head_dim : (rope_dim & ~1u);
    if (rdim == 0) return;
    const uint32_t half = rdim / 2;
    const float eff_pos = static_cast<float>(pos) * freq_scale;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* v = qk + static_cast<size_t>(h) * head_dim;
        for (uint32_t i = 0; i < half; ++i) {
            const float freq  = std::pow(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rdim));
            const float angle = eff_pos * freq;
            const float c     = std::cos(angle);
            const float s     = std::sin(angle);
            if (neox_style) {
                const float v0 = v[i];
                const float v1 = v[i + half];
                v[i]           = v0 * c - v1 * s;
                v[i + half]    = v0 * s + v1 * c;
            } else {
                const float v0 = v[2 * i + 0];
                const float v1 = v[2 * i + 1];
                v[2 * i + 0]   = v0 * c - v1 * s;
                v[2 * i + 1]   = v0 * s + v1 * c;
            }
        }
    }
}

void gemm_batch_rows(const KernelTable& kt, GgmlType w_type, const void* w_rows,
                     const float* x_f32_batch, size_t x_f32_stride,
                     const block_q8_K* x_q8k_batch, const block_q8_0* x_q80_batch,
                     float* y_batch, size_t y_stride, size_t batch_m,
                     size_t n_rows, size_t k, const uint64_t* zero_masks) noexcept {
    if (batch_m == 0 || n_rows == 0) return;
    if (batch_m == 1) {
        kt.gemv_rows(w_type, w_rows, x_f32_batch, x_q8k_batch, x_q80_batch,
                     y_batch, n_rows, k, zero_masks ? zero_masks[0] : 0ULL, false);
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (kt.rmsnorm == &avx2_rmsnorm) {
        avx2_gemm_batch_rows(kt, w_type, w_rows, x_f32_batch, x_f32_stride,
                             x_q8k_batch, x_q80_batch, y_batch, y_stride,
                             batch_m, n_rows, k, zero_masks);
        return;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (kt.rmsnorm == &neon_rmsnorm) {
        arm_gemm_batch_rows(kt, w_type, w_rows, x_f32_batch, x_f32_stride,
                            x_q8k_batch, x_q80_batch, y_batch, y_stride,
                            batch_m, n_rows, k, zero_masks);
        return;
    }
#endif
    const size_t q8k_stride = (k % QK_K == 0) ? (k / QK_K) : 0;
    const size_t q80_stride = (k % QK8_0 == 0) ? (k / QK8_0) : 0;
    for (size_t b = 0; b < batch_m; ++b) {
        kt.gemv_rows(w_type, w_rows,
                     x_f32_batch ? (x_f32_batch + b * x_f32_stride) : nullptr,
                     x_q8k_batch ? (x_q8k_batch + b * q8k_stride) : nullptr,
                     x_q80_batch ? (x_q80_batch + b * q80_stride) : nullptr,
                     y_batch + b * y_stride, n_rows, k,
                     zero_masks ? zero_masks[b] : 0ULL, false);
    }
}

} // namespace moksha
