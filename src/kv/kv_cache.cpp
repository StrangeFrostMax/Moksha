#include "src/kv/kv_cache.h"
#include <cmath>

namespace moksha {

bool KvCache::init(const ModelHParams& hp, uint32_t max_seq_len, moksha_kv_mode_t mode,
                   StaticArena& arena, uint32_t sparse_top_m) noexcept {
    hp_           = hp;
    max_seq_len_  = max_seq_len ? max_seq_len : 4096;
    sparse_top_m_ = sparse_top_m;
    const uint32_t kd = hp.head_dim;
    const uint32_t vd = hp.eff_v_head_dim();
    if (kd == 0 || kd > kMaxHeadDim || vd == 0 || vd > kMaxHeadDim) return false;

    k_mode_ = (kd % 32 == 0) ? mode : MOKSHA_KV_FP16;
    v_mode_ = (vd % 32 == 0) ? mode : MOKSHA_KV_FP16;

    // Only shrink ring_cap_ below max_seq_len_ if ALL attention layers are pure SWA
    bool all_swa = (hp.swa_window > 0 && hp.swa_window < max_seq_len_);
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        if (hp.layers[l].attn_kind != LayerAttnKind::GATED_DELTANET &&
            hp.layers[l].sliding_window == 0) {
            all_swa = false;
            break;
        }
    }
    ring_cap_    = all_swa ? hp.swa_window : max_seq_len_;
    k_vec_bytes_ = kv_vec_bytes(k_mode_, kd);
    v_vec_bytes_ = kv_vec_bytes(v_mode_, vd);
    n_kv_layers_ = hp.n_layers + hp.nextn_predict_layers;

    const size_t k_pool_bytes = static_cast<size_t>(n_kv_layers_) * ring_cap_ * hp.n_kv_heads * k_vec_bytes_;
    const size_t v_pool_bytes = static_cast<size_t>(n_kv_layers_) * ring_cap_ * hp.n_kv_heads * v_vec_bytes_;
    k_pool_ = static_cast<uint8_t*>(arena.alloc(k_pool_bytes, kCacheLine));
    v_pool_ = static_cast<uint8_t*>(arena.alloc(v_pool_bytes, kCacheLine));
    if (!k_pool_ || !v_pool_) return false;
    kv_bytes_total_ = k_pool_bytes + v_pool_bytes;

    if (!fetch_idx_.init(n_kv_layers_, hp.n_kv_heads, ring_cap_, arena)) {
        return false;
    }
    kv_bytes_total_ += fetch_idx_.footprint_bytes();

    bool any_gdn = (hp.gdn_layer_stride > 0);
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        if (hp.layer_is_gdn(l)) any_gdn = true;
    }

    if (any_gdn) {
        if (hp.ssm_dt_rank > 0) {
            const uint32_t g_nk   = hp.gdn_n_k_heads();
            const uint32_t g_nv   = hp.gdn_n_v_heads();
            const uint32_t g_dk   = hp.gdn_k_head_dim();
            const uint32_t g_dv   = hp.gdn_v_head_dim();
            conv_max_ch_          = 2 * g_nk * g_dk + g_nv * g_dv;
            const uint32_t hist_k = (hp.gdn_conv_kernel > 1) ? (hp.gdn_conv_kernel - 1) : 3u;

            gdn_mat_floats_  = static_cast<size_t>(hp.n_layers) * g_nv * g_dk * g_dv;
            gdn_conv_floats_ = static_cast<size_t>(hp.n_layers) * conv_max_ch_ * hist_k;
            gdn_tot_floats_  = gdn_mat_floats_ + gdn_conv_floats_;
        } else {
            const uint32_t q_dim  = hp.n_heads * kd;
            const uint32_t k_dim  = hp.n_kv_heads * kd;
            const uint32_t v_dim  = hp.n_kv_heads * vd;
            conv_max_ch_          = q_dim + k_dim + v_dim;
            const uint32_t hist_k = (hp.gdn_conv_kernel > 1) ? (hp.gdn_conv_kernel - 1) : 3u;

            gdn_mat_floats_  = static_cast<size_t>(hp.n_layers) * hp.n_kv_heads * kd * vd;
            gdn_conv_floats_ = static_cast<size_t>(hp.n_layers) * conv_max_ch_ * hist_k;
            gdn_tot_floats_  = gdn_mat_floats_ + gdn_conv_floats_;
        }

        gdn_state_     = arena.alloc_array<float>(gdn_tot_floats_);
        gdn_snapshots_ = arena.alloc_array<float>(kMaxSpecSnapshots * gdn_tot_floats_);
        if (!gdn_state_ || !gdn_snapshots_) return false;
        kv_bytes_total_ += (1 + kMaxSpecSnapshots) * gdn_tot_floats_ * sizeof(float);
    }

    reset();
    return true;
}

void KvCache::reset() noexcept {
    cur_pos_ = 0;
    fetch_idx_.reset();
    if (gdn_state_ && gdn_tot_floats_ > 0) {
        std::memset(gdn_state_, 0, gdn_tot_floats_ * sizeof(float));
    }
}

bool KvCache::checkpoint_state(uint32_t slot_id) noexcept {
    if (slot_id >= kMaxSpecSnapshots) return false;
    snap_pos_[slot_id] = cur_pos_;
    if (gdn_state_ && gdn_tot_floats_ > 0) {
        std::memcpy(gdn_snapshots_ + static_cast<size_t>(slot_id) * gdn_tot_floats_,
                    gdn_state_, gdn_tot_floats_ * sizeof(float));
    }
    return true;
}

bool KvCache::rollback_to(uint32_t target_pos, int32_t restore_gdn_slot) noexcept {
    if (target_pos > max_seq_len_) return false;
    cur_pos_ = target_pos;
    if (restore_gdn_slot >= 0 && static_cast<uint32_t>(restore_gdn_slot) < kMaxSpecSnapshots &&
        gdn_state_ && gdn_tot_floats_ > 0) {
        std::memcpy(gdn_state_,
                    gdn_snapshots_ + static_cast<size_t>(restore_gdn_slot) * gdn_tot_floats_,
                    gdn_tot_floats_ * sizeof(float));
    }
    return true;
}

void KvCache::store_kv(uint32_t layer, uint32_t seq_pos, const float* k_heads,
                       const float* v_heads) noexcept {
    const uint32_t ring_pos = seq_pos % ring_cap_;
    const uint32_t kd       = hp_.head_dim;
    const uint32_t vd       = hp_.eff_v_head_dim();
    MOKSHA_ALIGN64 float r_buf[kMaxHeadDim];

    for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
        const float* k_src  = k_heads + static_cast<size_t>(kh) * kd;
        const float* v_src  = v_heads + static_cast<size_t>(kh) * vd;
        const uint64_t seed = make_kv_head_seed(layer, kh);

        if (k_mode_ == MOKSHA_KV_FP16) {
            encode_rotated_kv(MOKSHA_KV_FP16, k_src, kd, key_slot_ptr(layer, ring_pos, kh), false);
            if (sparse_top_m_ > 0 && (kd % 16 == 0)) {
                turbo_rotate(k_src, r_buf, kd, seed);
                fetch_idx_.record_key_sketch(layer, kh, ring_pos, r_buf, kd);
            } else {
                fetch_idx_.record_key_sketch(layer, kh, ring_pos, k_src, kd);
            }
        } else {
            turbo_rotate(k_src, r_buf, kd, seed);
            fetch_idx_.record_key_sketch(layer, kh, ring_pos, r_buf, kd);
            encode_rotated_kv(k_mode_, r_buf, kd, key_slot_ptr(layer, ring_pos, kh),
                              k_mode_ == MOKSHA_KV_TURBO3);
        }

        if (v_mode_ == MOKSHA_KV_FP16) {
            encode_rotated_kv(MOKSHA_KV_FP16, v_src, vd, val_slot_ptr(layer, ring_pos, kh), false);
        } else {
            turbo_rotate(v_src, r_buf, vd, seed ^ 0x56414C5545534545ULL);
            encode_rotated_kv(v_mode_, r_buf, vd, val_slot_ptr(layer, ring_pos, kh), false);
        }
    }
}

void KvCache::attention_decode(uint32_t layer, uint32_t seq_pos, const KernelTable& kernels,
                               ThreadPool& pool, const float* q_heads, float* attn_out) noexcept {
    struct HeadTask {
        const KvCache*     self;
        const KernelTable* kernels;
        uint32_t           layer;
        uint32_t           seq_pos;
        const float*       q_heads;
        float*             attn_out;
    };

    HeadTask task{this, &kernels, layer, seq_pos, q_heads, attn_out};

    auto head_fn = [](uint32_t h, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<HeadTask*>(raw);
        const KvCache* self   = c->self;
        const uint32_t kd     = self->hp_.head_dim;
        const uint32_t vd     = self->hp_.eff_v_head_dim();
        const uint32_t gqa    = self->hp_.n_heads / self->hp_.n_kv_heads;
        const uint32_t kh     = h / gqa;
        const float    inv_sq = 1.0f / std::sqrt(static_cast<float>(kd));

        MOKSHA_ALIGN64 float q_rot[kMaxHeadDim];
        MOKSHA_ALIGN64 block_q8_0 q_q8[kMaxHeadDim / 32];
        MOKSHA_ALIGN64 float acc_rot[kMaxHeadDim] = {};

        const float* q_src  = c->q_heads + static_cast<size_t>(h) * kd;
        const uint64_t seed = make_kv_head_seed(c->layer, kh);

        if (self->k_mode_ == MOKSHA_KV_FP16) {
            std::memcpy(q_rot, q_src, kd * sizeof(float));
        } else {
            turbo_rotate(q_src, q_rot, kd, seed);
            if (kd % 32 == 0) {
                c->kernels->quantize_q8_0(q_rot, q_q8, kd, nullptr);
            }
        }

        const uint32_t win = (c->layer < self->hp_.n_layers)
                                 ? self->hp_.layers[c->layer].sliding_window
                                 : self->hp_.swa_window;
        const uint32_t start_t = (win > 0 && c->seq_pos >= win) ? (c->seq_pos + 1 - win) : 0u;
        const uint32_t span    = c->seq_pos - start_t + 1;

        float m_prev = -1e30f;
        float l_prev = 0.0f;

        if (self->sparse_top_m_ > 0 && span > self->sparse_top_m_) {
            MOKSHA_ALIGN64 float q_sketch_vec[kMaxHeadDim];
            const float* q_for_sketch = q_rot;
            if (self->k_mode_ == MOKSHA_KV_FP16 && (kd % 16 == 0)) {
                turbo_rotate(q_src, q_sketch_vec, kd, seed);
                q_for_sketch = q_sketch_vec;
            }
            uint32_t sparse_pos[KvFetchIndex::kMaxRecallM];
            const uint32_t n_sel = self->fetch_idx_.select_sparse_positions(
                c->layer, kh, start_t, c->seq_pos, q_for_sketch, kd,
                self->sparse_top_m_, sparse_pos);

            for (uint32_t idx = 0; idx < n_sel; ++idx) {
                const uint32_t t     = sparse_pos[idx];
                const uint32_t rpos  = t % self->ring_cap_;
                const void*    k_ptr = self->key_slot_ptr(c->layer, rpos, kh);
                const void*    v_ptr = self->val_slot_ptr(c->layer, rpos, kh);
                const float    score = dot_rotated_q_key(self->k_mode_, q_rot, q_q8, k_ptr, kd) * inv_sq;

                const float m_new = (score > m_prev) ? score : m_prev;
                const float alpha = std::exp(m_prev - m_new);
                const float p_t   = std::exp(score - m_new);

                if (idx > 0) {
                    for (uint32_t i = 0; i < vd; ++i) acc_rot[i] *= alpha;
                }
                madd_rotated_value(self->v_mode_, p_t, v_ptr, vd, acc_rot);

                l_prev = l_prev * alpha + p_t;
                m_prev = m_new;
            }
        } else {
            for (uint32_t t = start_t; t <= c->seq_pos; ++t) {
                const uint32_t rpos  = t % self->ring_cap_;
                const void*    k_ptr = self->key_slot_ptr(c->layer, rpos, kh);
                const void*    v_ptr = self->val_slot_ptr(c->layer, rpos, kh);
                const float    score = dot_rotated_q_key(self->k_mode_, q_rot, q_q8, k_ptr, kd) * inv_sq;

                const float m_new = (score > m_prev) ? score : m_prev;
                const float alpha = std::exp(m_prev - m_new);
                const float p_t   = std::exp(score - m_new);

                if (t > start_t) {
                    for (uint32_t i = 0; i < vd; ++i) acc_rot[i] *= alpha;
                }
                madd_rotated_value(self->v_mode_, p_t, v_ptr, vd, acc_rot);

                l_prev = l_prev * alpha + p_t;
                m_prev = m_new;
            }
        }

        const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        for (uint32_t i = 0; i < vd; ++i) acc_rot[i] *= inv_l;

        float* out_h = c->attn_out + static_cast<size_t>(h) * vd;
        if (self->v_mode_ == MOKSHA_KV_FP16) {
            std::memcpy(out_h, acc_rot, vd * sizeof(float));
        } else {
            turbo_unrotate(acc_rot, out_h, vd, seed ^ 0x56414C5545534545ULL);
        }
    };

    pool.parallel_for_tiles(hp_.n_heads, head_fn, &task);
}

void KvCache::gdn_conv1d_silu_inplace(uint32_t layer, float* x_inout, uint32_t conv_channels,
                                      const float* conv_weight, const float* conv_bias) noexcept {
    if (!gdn_state_ || gdn_conv_floats_ == 0 || conv_channels == 0 || conv_channels > conv_max_ch_) {
        return;
    }
    const uint32_t K      = (hp_.gdn_conv_kernel > 1) ? hp_.gdn_conv_kernel : 4u;
    const uint32_t hist_k = K - 1;
    float* conv_base      = gdn_state_ + gdn_mat_floats_ +
                            static_cast<size_t>(layer) * conv_max_ch_ * hist_k;

    for (uint32_t ch = 0; ch < conv_channels; ++ch) {
        float* h = conv_base + static_cast<size_t>(ch) * hist_k;
        const float cur = x_inout[ch];
        float acc = conv_bias ? conv_bias[ch] : 0.0f;

        if (conv_weight) {
            const float* w = conv_weight + static_cast<size_t>(ch) * K;
            for (uint32_t j = 0; j < hist_k; ++j) acc += h[j] * w[j];
            acc += cur * w[hist_k];
        } else {
            acc += cur;
        }

        // Shift causal history window [t-(K-1) .. t-1]
        for (uint32_t j = 0; j + 1 < hist_k; ++j) h[j] = h[j + 1];
        h[hist_k - 1] = cur;

        if (conv_weight) {
            // Causal depthwise conv1d + SiLU (Qwen 3.8 Flash / Qwen3-Next GDN)
            x_inout[ch] = acc / (1.0f + std::exp(-acc));
        }
    }
}

void KvCache::gdn_step_and_query(uint32_t layer, const float* q_heads, const float* k_heads,
                                 const float* v_heads, const float* alpha_per_head,
                                 const float* beta_per_head, float default_decay,
                                 const float* z_gate, const float* ssm_norm_f32,
                                 bool l2_norm_q, float* attn_out) noexcept {
    MOKSHA_ASSERT(gdn_state_ != nullptr, "gdn_step_and_query called without GDN state allocated");

    // Native per-V-head Qwen 3.5 / Qwen 3.5 MoE / Qwen3-Next SSM Gated DeltaNet path (ssm_dt_rank > 0)
    if (hp_.ssm_dt_rank > 0) {
        const uint32_t nk     = hp_.gdn_n_k_heads();
        const uint32_t nv     = hp_.gdn_n_v_heads();
        const uint32_t dk     = hp_.gdn_k_head_dim();
        const uint32_t dv     = hp_.gdn_v_head_dim();
        const uint32_t rep    = (nk > 0 && nv >= nk) ? (nv / nk) : 1u;
        const float    inv_sq = l2_norm_q ? (1.0f / std::sqrt(static_cast<float>(dk))) : 1.0f;

        float k_hat[kMaxHeadDim];
        float v_pred[kMaxHeadDim];
        float q_hat[kMaxHeadDim];

        for (uint32_t vh = 0; vh < nv; ++vh) {
            const uint32_t kh = hp_.gdn_tiled_kv_heads ? (vh % nk) : (vh / rep);
            float* S          = gdn_state_ + (static_cast<size_t>(layer) * nv + vh) * dk * dv;
            const float* qh   = q_heads + static_cast<size_t>(kh) * dk;
            const float* kh_p = k_heads + static_cast<size_t>(kh) * dk;
            const float* vh_p = v_heads + static_cast<size_t>(vh) * dv;
            float* oh         = attn_out + static_cast<size_t>(vh) * dv;

            const float alpha = alpha_per_head ? alpha_per_head[vh] : default_decay;
            const float beta  = beta_per_head  ? beta_per_head[vh]  : 1.0f;

            float kn2 = 0.0f;
            for (uint32_t i = 0; i < dk; ++i) kn2 += kh_p[i] * kh_p[i];
            const float inv_kn = 1.0f / std::sqrt(kn2 + hp_.rms_eps);
            for (uint32_t i = 0; i < dk; ++i) k_hat[i] = kh_p[i] * inv_kn;

            if (l2_norm_q) {
                float qn2 = 0.0f;
                for (uint32_t i = 0; i < dk; ++i) qn2 += qh[i] * qh[i];
                const float sc = inv_sq / std::sqrt(qn2 + hp_.rms_eps);
                for (uint32_t i = 0; i < dk; ++i) q_hat[i] = qh[i] * sc;
            } else {
                std::memcpy(q_hat, qh, dk * sizeof(float));
            }

            std::memset(v_pred, 0, dv * sizeof(float));
            for (uint32_t r = 0; r < dk; ++r) {
                const float kr = k_hat[r];
                float* sr      = S + static_cast<size_t>(r) * dv;
                for (uint32_t c = 0; c < dv; ++c) {
                    sr[c] *= alpha;
                    v_pred[c] += sr[c] * kr;
                }
            }

            std::memset(oh, 0, dv * sizeof(float));
            for (uint32_t r = 0; r < dk; ++r) {
                const float b_kr = beta * k_hat[r];
                const float qr   = q_hat[r];
                float* sr        = S + static_cast<size_t>(r) * dv;
                for (uint32_t c = 0; c < dv; ++c) {
                    sr[c] += b_kr * (vh_p[c] - v_pred[c]);
                    oh[c] += sr[c] * qr;
                }
            }

            if (ssm_norm_f32) {
                float ss = 0.0f;
                for (uint32_t c = 0; c < dv; ++c) ss += oh[c] * oh[c];
                const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dv) + hp_.rms_eps);
                for (uint32_t c = 0; c < dv; ++c) oh[c] = oh[c] * inv_rms * ssm_norm_f32[c];
            }
            if (z_gate) {
                const float* zh = z_gate + static_cast<size_t>(vh) * dv;
                for (uint32_t c = 0; c < dv; ++c) {
                    const float z = zh[c];
                    oh[c] *= z / (1.0f + std::exp(-z));
                }
            }
        }
        return;
    }

    const uint32_t kd  = hp_.head_dim;
    const uint32_t vd  = hp_.eff_v_head_dim();
    const uint32_t gqa = hp_.n_heads / hp_.n_kv_heads;
    const float inv_sq = l2_norm_q ? (1.0f / std::sqrt(static_cast<float>(kd))) : 1.0f;

    float k_hat[kMaxHeadDim];
    float v_pred[kMaxHeadDim];
    float q_hat[kMaxHeadDim];

    for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
        float* S       = gdn_state_ + (static_cast<size_t>(layer) * hp_.n_kv_heads + kh) * kd * vd;
        const float* k = k_heads + static_cast<size_t>(kh) * kd;
        const float* v = v_heads + static_cast<size_t>(kh) * vd;

        const float alpha = alpha_per_head ? alpha_per_head[kh] : default_decay;
        const float beta  = beta_per_head  ? beta_per_head[kh]  : 1.0f;

        // L2-normalize key head for stable delta rule contraction
        float kn2 = 0.0f;
        for (uint32_t i = 0; i < kd; ++i) kn2 += k[i] * k[i];
        const float inv_kn = 1.0f / std::sqrt(kn2 + 1e-6f);
        for (uint32_t i = 0; i < kd; ++i) k_hat[i] = k[i] * inv_kn;

        // S_decayed = alpha * S_{t-1}; v_pred = S_decayed^T * k_hat
        std::memset(v_pred, 0, vd * sizeof(float));
        for (uint32_t r = 0; r < kd; ++r) {
            const float kr = k_hat[r];
            float* sr      = S + static_cast<size_t>(r) * vd;
            for (uint32_t c = 0; c < vd; ++c) {
                sr[c] *= alpha;
                v_pred[c] += sr[c] * kr;
            }
        }

        // Delta rule write: S_t = S_decayed + beta * k_hat * (v - v_pred)^T
        for (uint32_t r = 0; r < kd; ++r) {
            const float b_kr = beta * k_hat[r];
            float* sr        = S + static_cast<size_t>(r) * vd;
            for (uint32_t c = 0; c < vd; ++c) {
                sr[c] += b_kr * (v[c] - v_pred[c]);
            }
        }

        // Query all GQA query heads sharing recurrent state S_t
        for (uint32_t g = 0; g < gqa; ++g) {
            const uint32_t h  = kh * gqa + g;
            const float*   qh = q_heads + static_cast<size_t>(h) * kd;
            float*         oh = attn_out + static_cast<size_t>(h) * vd;

            if (l2_norm_q) {
                float qn2 = 0.0f;
                for (uint32_t i = 0; i < kd; ++i) qn2 += qh[i] * qh[i];
                const float sc = inv_sq / std::sqrt(qn2 + 1e-6f);
                for (uint32_t i = 0; i < kd; ++i) q_hat[i] = qh[i] * sc;
            } else {
                std::memcpy(q_hat, qh, kd * sizeof(float));
            }

            std::memset(oh, 0, vd * sizeof(float));
            for (uint32_t r = 0; r < kd; ++r) {
                const float qr = q_hat[r];
                const float* sr = S + static_cast<size_t>(r) * vd;
                for (uint32_t c = 0; c < vd; ++c) {
                    oh[c] += sr[c] * qr;
                }
            }

            // Optional Qwen 3.8 Flash / Qwen3-Next Gated RMSNorm output: RMSNorm(oh) * SiLU(z_gate)
            if (ssm_norm_f32) {
                float ss = 0.0f;
                for (uint32_t c = 0; c < vd; ++c) ss += oh[c] * oh[c];
                const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(vd) + hp_.rms_eps);
                for (uint32_t c = 0; c < vd; ++c) oh[c] = oh[c] * inv_rms * ssm_norm_f32[c];
            }
            if (z_gate) {
                const float* zh = z_gate + static_cast<size_t>(h) * vd;
                for (uint32_t c = 0; c < vd; ++c) {
                    const float z = zh[c];
                    oh[c] *= z / (1.0f + std::exp(-z));
                }
            }
        }
    }
}

} // namespace moksha
