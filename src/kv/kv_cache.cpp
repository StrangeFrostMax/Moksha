#include "src/kv/kv_cache.h"
#include <cmath>
#include <cstring>

namespace moksha {

namespace {

uint32_t compute_layer_kv_cap(const ModelHParams& hp, uint32_t l, uint32_t max_seq_len) noexcept {
    if (l < hp.n_layers) {
        if (hp.layer_is_gdn(l)) return 0u;
        const uint32_t win = hp.layers[l].sliding_window;
        if (win > 0 && win < max_seq_len) return win;
        return max_seq_len;
    }
    // NextN MTP layers force full causal attention
    return max_seq_len;
}

} // namespace

size_t KvCache::estimate_arena_bytes(const ModelHParams& hp, uint32_t max_seq_len,
                                     moksha_kv_mode_t mode) noexcept {
    const uint32_t eff_seq   = max_seq_len ? max_seq_len : 4096u;
    const uint32_t kd        = hp.head_dim;
    const uint32_t vd        = hp.eff_v_head_dim();
    const moksha_kv_mode_t km = (kd % 32 == 0) ? mode : MOKSHA_KV_FP16;
    const moksha_kv_mode_t vm = (vd % 32 == 0) ? mode : MOKSHA_KV_FP16;
    const size_t   kb        = kv_vec_bytes(km, kd);
    const size_t   vb        = kv_val_vec_bytes(vm, vd);
    const uint32_t n_tot     = hp.n_layers + hp.nextn_predict_layers;

    size_t   pos_slots = 0;
    uint32_t n_attn    = 0;
    uint32_t n_gdn     = 0;
    for (uint32_t l = 0; l < n_tot; ++l) {
        const uint32_t cap = compute_layer_kv_cap(hp, l, eff_seq);
        pos_slots += cap;
        if (cap > 0) n_attn++;
        if (l < hp.n_layers && hp.layer_is_gdn(l)) n_gdn++;
    }

    size_t bytes = pos_slots * hp.n_kv_heads * (kb + vb + sizeof(uint64_t));
    if ((km != MOKSHA_KV_FP16 || vm != MOKSHA_KV_FP16) && n_attn > 0) {
        bytes += static_cast<size_t>(n_attn) * kExactSlotsPerLayer * hp.n_kv_heads *
                 (static_cast<size_t>(kd) + vd) * sizeof(uint16_t);
    }
    if (n_gdn > 0) {
        size_t gdn_fl = 0;
        const uint32_t hist_k = (hp.gdn_conv_kernel > 1) ? (hp.gdn_conv_kernel - 1) : 3u;
        if (hp.ssm_dt_rank > 0) {
            const uint32_t g_nk = hp.gdn_n_k_heads();
            const uint32_t g_nv = hp.gdn_n_v_heads();
            const uint32_t g_dk = hp.gdn_k_head_dim();
            const uint32_t g_dv = hp.gdn_v_head_dim();
            const uint32_t c_ch = 2 * g_nk * g_dk + g_nv * g_dv;
            gdn_fl = static_cast<size_t>(n_gdn) * (static_cast<size_t>(g_nv) * g_dk * g_dv +
                                                   static_cast<size_t>(c_ch) * hist_k);
        } else {
            const uint32_t c_ch = hp.n_heads * kd + hp.n_kv_heads * (kd + vd);
            gdn_fl = static_cast<size_t>(n_gdn) * (static_cast<size_t>(hp.n_kv_heads) * kd * vd +
                                                   static_cast<size_t>(c_ch) * hist_k);
        }
        bytes += (1u + kMaxSpecSnapshots) * gdn_fl * sizeof(float);
    }
    bytes += static_cast<size_t>(n_tot) * 64 + 4096;
    return bytes;
}

bool KvCache::init(const ModelHParams& hp, uint32_t max_seq_len, moksha_kv_mode_t mode,
                   StaticArena& arena, uint32_t sparse_top_m) noexcept {
    hp_           = hp;
    max_seq_len_  = max_seq_len ? max_seq_len : 4096u;
    sparse_top_m_ = sparse_top_m;
    const uint32_t kd = hp.head_dim;
    const uint32_t vd = hp.eff_v_head_dim();
    if (kd == 0 || kd > kMaxHeadDim || vd == 0 || vd > kMaxHeadDim) return false;

    requested_mode_ = mode;
    k_mode_ = (kd % 32 == 0) ? mode : MOKSHA_KV_FP16;
    v_mode_ = (vd % 32 == 0) ? mode : MOKSHA_KV_FP16;
    use_exact_islands_ = (k_mode_ != MOKSHA_KV_FP16 || v_mode_ != MOKSHA_KV_FP16);

    k_vec_bytes_  = kv_vec_bytes(k_mode_, kd);
    v_vec_bytes_  = kv_val_vec_bytes(v_mode_, vd);
    n_kv_layers_  = hp.n_layers + hp.nextn_predict_layers;
    n_attn_layers_= 0;
    n_gdn_layers_ = 0;

    layer_caps_        = arena.alloc_array<uint32_t>(n_kv_layers_);
    layer_pos_offsets_ = arena.alloc_array<size_t>(n_kv_layers_);
    attn_layer_slot_   = arena.alloc_array<int32_t>(n_kv_layers_);
    gdn_layer_slot_    = arena.alloc_array<int32_t>(n_kv_layers_);
    if (!layer_caps_ || !layer_pos_offsets_ || !attn_layer_slot_ || !gdn_layer_slot_) return false;

    size_t pos_cur = 0;
    for (uint32_t l = 0; l < n_kv_layers_; ++l) {
        const uint32_t cap     = compute_layer_kv_cap(hp, l, max_seq_len_);
        layer_caps_[l]         = cap;
        layer_pos_offsets_[l]  = pos_cur;
        pos_cur               += cap;
        attn_layer_slot_[l]    = (cap > 0) ? static_cast<int32_t>(n_attn_layers_++) : -1;
        gdn_layer_slot_[l]     = (l < hp.n_layers && hp.layer_is_gdn(l))
                                     ? static_cast<int32_t>(n_gdn_layers_++)
                                     : -1;
    }
    total_pos_slots_ = pos_cur;
    kv_bytes_total_  = 0;

    if (total_pos_slots_ > 0) {
        const size_t k_pool_bytes = total_pos_slots_ * hp.n_kv_heads * k_vec_bytes_;
        const size_t v_pool_bytes = total_pos_slots_ * hp.n_kv_heads * v_vec_bytes_;
        k_pool_ = static_cast<uint8_t*>(arena.alloc(k_pool_bytes, kCacheLine));
        v_pool_ = static_cast<uint8_t*>(arena.alloc(v_pool_bytes, kCacheLine));
        if (!k_pool_ || !v_pool_) return false;
        kv_bytes_total_ += k_pool_bytes + v_pool_bytes;
    }

    if (use_exact_islands_ && n_attn_layers_ > 0) {
        const size_t ek_elems = static_cast<size_t>(n_attn_layers_) * kExactSlotsPerLayer * hp.n_kv_heads * kd;
        const size_t ev_elems = static_cast<size_t>(n_attn_layers_) * kExactSlotsPerLayer * hp.n_kv_heads * vd;
        exact_k_fp16_ = arena.alloc_array<uint16_t>(ek_elems);
        exact_v_fp16_ = arena.alloc_array<uint16_t>(ev_elems);
        if (!exact_k_fp16_ || !exact_v_fp16_) return false;
        kv_bytes_total_ += (ek_elems + ev_elems) * sizeof(uint16_t);
    }

    if (!fetch_idx_.init_per_layer(n_kv_layers_, hp.n_kv_heads, layer_caps_, arena)) {
        return false;
    }
    kv_bytes_total_ += fetch_idx_.footprint_bytes();

    if (n_gdn_layers_ > 0) {
        const uint32_t hist_k = (hp.gdn_conv_kernel > 1) ? (hp.gdn_conv_kernel - 1) : 3u;
        if (hp.ssm_dt_rank > 0) {
            const uint32_t g_nk = hp.gdn_n_k_heads();
            const uint32_t g_nv = hp.gdn_n_v_heads();
            const uint32_t g_dk = hp.gdn_k_head_dim();
            const uint32_t g_dv = hp.gdn_v_head_dim();
            conv_max_ch_        = 2 * g_nk * g_dk + g_nv * g_dv;

            gdn_mat_floats_  = static_cast<size_t>(n_gdn_layers_) * g_nv * g_dk * g_dv;
            gdn_conv_floats_ = static_cast<size_t>(n_gdn_layers_) * conv_max_ch_ * hist_k;
            gdn_tot_floats_  = gdn_mat_floats_ + gdn_conv_floats_;
        } else {
            const uint32_t q_dim = hp.n_heads * kd;
            const uint32_t k_dim = hp.n_kv_heads * kd;
            const uint32_t v_dim = hp.n_kv_heads * vd;
            conv_max_ch_         = q_dim + k_dim + v_dim;

            gdn_mat_floats_  = static_cast<size_t>(n_gdn_layers_) * hp.n_kv_heads * kd * vd;
            gdn_conv_floats_ = static_cast<size_t>(n_gdn_layers_) * conv_max_ch_ * hist_k;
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
    if (layer >= n_kv_layers_) return;
    const uint32_t cap = layer_caps_[layer];
    if (cap == 0) return;

    const uint32_t ring_pos = seq_pos % cap;
    const uint32_t kd       = hp_.head_dim;
    const uint32_t vd       = hp_.eff_v_head_dim();
    const int32_t  aslot    = attn_layer_slot_[layer];
    MOKSHA_ALIGN64 float r_buf[kMaxHeadDim];

    for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
        const float* k_src  = k_heads + static_cast<size_t>(kh) * kd;
        const float* v_src  = v_heads + static_cast<size_t>(kh) * vd;
        const uint64_t seed = make_kv_head_seed(layer, kh);

        // Populate exact FP16 Protected Attention Sinks [0..3] & 32-slot rollback-safe Local Ring!
        if (use_exact_islands_ && aslot >= 0) {
            const uint32_t ai = static_cast<uint32_t>(aslot);
            if (seq_pos < kExactSinkSlots) {
                encode_rotated_kv(MOKSHA_KV_FP16, k_src, kd, exact_k_ptr(ai, seq_pos, kh), false);
                encode_rotated_kv(MOKSHA_KV_FP16, v_src, vd, exact_v_ptr(ai, seq_pos, kh), false);
            }
            const uint32_t lslot = kExactSinkSlots + (seq_pos & (kExactLocalRing - 1u));
            encode_rotated_kv(MOKSHA_KV_FP16, k_src, kd, exact_k_ptr(ai, lslot, kh), false);
            encode_rotated_kv(MOKSHA_KV_FP16, v_src, vd, exact_v_ptr(ai, lslot, kh), false);
        }

        if (k_mode_ == MOKSHA_KV_FP16) {
            encode_rotated_kv(MOKSHA_KV_FP16, k_src, kd, key_slot_ptr(layer, ring_pos, kh), false);
            if (sparse_top_m_ > 0 && (kd % 16 == 0)) {
                turbo_rotate(k_src, r_buf, kd, seed);
                fetch_idx_.record_key_sketch(layer, kh, seq_pos, r_buf, kd);
            } else {
                fetch_idx_.record_key_sketch(layer, kh, seq_pos, k_src, kd);
            }
        } else {
            turbo_rotate(k_src, r_buf, kd, seed);
            fetch_idx_.record_key_sketch(layer, kh, seq_pos, r_buf, kd);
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
    if (layer >= n_kv_layers_ || layer_caps_[layer] == 0) {
        std::memset(attn_out, 0, static_cast<size_t>(hp_.n_heads) * hp_.eff_v_head_dim() * sizeof(float));
        return;
    }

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
        const uint32_t cap    = self->layer_caps_[c->layer];
        const int32_t  aslot  = self->attn_layer_slot_[c->layer];
        const uint32_t kd     = self->hp_.head_dim;
        const uint32_t vd     = self->hp_.eff_v_head_dim();
        const uint32_t gqa    = self->hp_.n_heads / self->hp_.n_kv_heads;
        const uint32_t kh     = h / gqa;
        const float    inv_sq = 1.0f / std::sqrt(static_cast<float>(kd));

        MOKSHA_ALIGN64 float q_rot[kMaxHeadDim];
        MOKSHA_ALIGN64 block_q8_0 q_q8[kMaxHeadDim / 32];
        MOKSHA_ALIGN64 float acc_rot[kMaxHeadDim]   = {};
        MOKSHA_ALIGN64 float acc_exact[kMaxHeadDim] = {};
        bool any_rot   = false;
        bool any_exact = false;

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
        uint32_t start_t = (win > 0 && c->seq_pos >= win) ? (c->seq_pos + 1 - win) : 0u;
        if (c->seq_pos >= cap && start_t < c->seq_pos + 1 - cap) {
            start_t = c->seq_pos + 1 - cap;
        }
        const uint32_t span = c->seq_pos - start_t + 1;

        float m_prev = -1e30f;
        float l_prev = 0.0f;

        auto attend_pos = [&](uint32_t t, bool not_first) noexcept {
            const bool is_exact = self->use_exact_islands_ && (aslot >= 0) &&
                                  ((t < kExactSinkSlots) || ((c->seq_pos - t) < kExactLocalWindow));
            float score = 0.0f;
            const void* v_ptr = nullptr;
            if (is_exact) {
                const uint32_t ai    = static_cast<uint32_t>(aslot);
                const uint32_t eslot = (t < kExactSinkSlots)
                                           ? t
                                           : (kExactSinkSlots + (t & (kExactLocalRing - 1u)));
                const void* k_ptr = self->exact_k_ptr(ai, eslot, kh);
                v_ptr             = self->exact_v_ptr(ai, eslot, kh);
                score             = dot_rotated_q_key(MOKSHA_KV_FP16, q_src, nullptr, k_ptr, kd) * inv_sq;
            } else {
                const uint32_t rpos  = t % cap;
                const void*    k_ptr = self->key_slot_ptr(c->layer, rpos, kh);
                v_ptr                = self->val_slot_ptr(c->layer, rpos, kh);
                score                = dot_rotated_q_key(self->k_mode_, q_rot, q_q8, k_ptr, kd) * inv_sq;
            }

            const float m_new = (score > m_prev) ? score : m_prev;
            const float alpha = std::exp(m_prev - m_new);
            const float p_t   = std::exp(score - m_new);

            if (not_first) {
                if (any_rot) {
                    for (uint32_t i = 0; i < vd; ++i) acc_rot[i] *= alpha;
                }
                if (any_exact) {
                    for (uint32_t i = 0; i < vd; ++i) acc_exact[i] *= alpha;
                }
            }
            if (is_exact) {
                madd_rotated_value(MOKSHA_KV_FP16, p_t, v_ptr, vd, acc_exact);
                any_exact = true;
            } else {
                madd_rotated_value(self->v_mode_, p_t, v_ptr, vd, acc_rot);
                any_rot = true;
            }

            l_prev = l_prev * alpha + p_t;
            m_prev = m_new;
        };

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
                attend_pos(sparse_pos[idx], idx > 0);
            }
        } else {
            for (uint32_t t = start_t; t <= c->seq_pos; ++t) {
                attend_pos(t, t > start_t);
            }
        }

        const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        float* out_h      = c->attn_out + static_cast<size_t>(h) * vd;

        if (any_rot) {
            for (uint32_t i = 0; i < vd; ++i) acc_rot[i] *= inv_l;
            if (self->v_mode_ == MOKSHA_KV_FP16) {
                std::memcpy(out_h, acc_rot, vd * sizeof(float));
            } else {
                turbo_unrotate(acc_rot, out_h, vd, seed ^ 0x56414C5545534545ULL);
            }
            if (any_exact) {
                for (uint32_t i = 0; i < vd; ++i) out_h[i] += acc_exact[i] * inv_l;
            }
        } else if (any_exact) {
            for (uint32_t i = 0; i < vd; ++i) out_h[i] = acc_exact[i] * inv_l;
        } else {
            std::memset(out_h, 0, vd * sizeof(float));
        }
    };

    pool.parallel_for_tiles(hp_.n_heads, head_fn, &task);
}

void KvCache::gdn_conv1d_silu_inplace(uint32_t layer, float* x_inout, uint32_t conv_channels,
                                      const float* conv_weight, const float* conv_bias) noexcept {
    if (!gdn_state_ || gdn_conv_floats_ == 0 || conv_channels == 0 || conv_channels > conv_max_ch_ ||
        layer >= n_kv_layers_) {
        return;
    }
    const int32_t gslot = gdn_layer_slot_[layer];
    if (gslot < 0) return;

    const uint32_t K      = (hp_.gdn_conv_kernel > 1) ? hp_.gdn_conv_kernel : 4u;
    const uint32_t hist_k = K - 1;
    float* conv_base      = gdn_state_ + gdn_mat_floats_ +
                            static_cast<size_t>(gslot) * conv_max_ch_ * hist_k;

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

        for (uint32_t j = 0; j + 1 < hist_k; ++j) h[j] = h[j + 1];
        h[hist_k - 1] = cur;

        if (conv_weight) {
            x_inout[ch] = acc / (1.0f + std::exp(-acc));
        }
    }
}

void KvCache::gdn_step_and_query(uint32_t layer, const float* q_heads, const float* k_heads,
                                 const float* v_heads, const float* alpha_per_head,
                                 const float* beta_per_head, float default_decay,
                                 const float* z_gate, const float* ssm_norm_f32,
                                 bool l2_norm_q, float* attn_out) noexcept {
    MOKSHA_ASSERT(gdn_state_ != nullptr && layer < n_kv_layers_ && gdn_layer_slot_[layer] >= 0,
                  "gdn_step_and_query called on non-GDN layer or without GDN state allocated");
    const size_t gslot = static_cast<size_t>(gdn_layer_slot_[layer]);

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
            float* S          = gdn_state_ + (gslot * nv + vh) * dk * dv;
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
        float* S       = gdn_state_ + (gslot * hp_.n_kv_heads + kh) * kd * vd;
        const float* k = k_heads + static_cast<size_t>(kh) * kd;
        const float* v = v_heads + static_cast<size_t>(kh) * vd;

        const float alpha = alpha_per_head ? alpha_per_head[kh] : default_decay;
        const float beta  = beta_per_head  ? beta_per_head[kh]  : 1.0f;

        float kn2 = 0.0f;
        for (uint32_t i = 0; i < kd; ++i) kn2 += k[i] * k[i];
        const float inv_kn = 1.0f / std::sqrt(kn2 + 1e-6f);
        for (uint32_t i = 0; i < kd; ++i) k_hat[i] = k[i] * inv_kn;

        std::memset(v_pred, 0, vd * sizeof(float));
        for (uint32_t r = 0; r < kd; ++r) {
            const float kr = k_hat[r];
            float* sr      = S + static_cast<size_t>(r) * vd;
            for (uint32_t c = 0; c < vd; ++c) {
                sr[c] *= alpha;
                v_pred[c] += sr[c] * kr;
            }
        }

        for (uint32_t r = 0; r < kd; ++r) {
            const float b_kr = beta * k_hat[r];
            float* sr        = S + static_cast<size_t>(r) * vd;
            for (uint32_t c = 0; c < vd; ++c) {
                sr[c] += b_kr * (v[c] - v_pred[c]);
            }
        }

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
                const float qr  = q_hat[r];
                const float* sr = S + static_cast<size_t>(r) * vd;
                for (uint32_t c = 0; c < vd; ++c) {
                    oh[c] += sr[c] * qr;
                }
            }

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
