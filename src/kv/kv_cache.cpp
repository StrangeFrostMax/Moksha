#include "src/kv/kv_cache.h"
#include <cmath>

namespace moksha {

namespace {

struct AttnDecodeCtx {
    const KvCache*     cache;
    const ModelHParams* hp;
    const KernelTable* kernels;
    uint32_t           layer;
    uint32_t           seq_pos;
    const float*       q_heads;
    float*             attn_out;
};

} // namespace

bool KvCache::init(const ModelHParams& hp, uint32_t max_seq_len, moksha_kv_mode_t mode,
                   StaticArena& arena) noexcept {
    hp_          = hp;
    max_seq_len_ = max_seq_len ? max_seq_len : 4096;
    mode_        = (hp.head_dim % 32 == 0) ? mode : MOKSHA_KV_FP16;
    ring_cap_    = (hp.swa_window > 0 && hp.swa_window < max_seq_len_) ? hp.swa_window : max_seq_len_;
    vec_bytes_   = kv_vec_bytes(mode_, hp.head_dim);

    const size_t per_pool = static_cast<size_t>(hp.n_layers) * ring_cap_ * hp.n_kv_heads * vec_bytes_;
    k_pool_ = static_cast<uint8_t*>(arena.alloc(per_pool, kCacheLine));
    v_pool_ = static_cast<uint8_t*>(arena.alloc(per_pool, kCacheLine));
    if (!k_pool_ || !v_pool_) return false;
    kv_bytes_total_ = per_pool * 2;

    if (!fetch_idx_.init(hp.n_layers, hp.n_kv_heads, max_seq_len_, arena)) {
        return false;
    }

    if (hp.gdn_layer_stride > 0) {
        gdn_floats_ = static_cast<size_t>(hp.n_layers) * hp.n_kv_heads * hp.head_dim * hp.head_dim;
        gdn_state_     = arena.alloc_array<float>(gdn_floats_);
        gdn_snapshots_ = arena.alloc_array<float>(kMaxSpecSnapshots * gdn_floats_);
        if (!gdn_state_ || !gdn_snapshots_) return false;
        kv_bytes_total_ += (1 + kMaxSpecSnapshots) * gdn_floats_ * sizeof(float);
    }

    reset();
    return true;
}

void KvCache::reset() noexcept {
    cur_pos_ = 0;
    fetch_idx_.reset();
    if (gdn_state_ && gdn_floats_ > 0) {
        std::memset(gdn_state_, 0, gdn_floats_ * sizeof(float));
    }
}

bool KvCache::checkpoint_state(uint32_t slot_id) noexcept {
    if (slot_id >= kMaxSpecSnapshots) return false;
    snap_pos_[slot_id] = cur_pos_;
    if (gdn_state_ && gdn_floats_ > 0) {
        std::memcpy(gdn_snapshots_ + static_cast<size_t>(slot_id) * gdn_floats_,
                    gdn_state_, gdn_floats_ * sizeof(float));
    }
    return true;
}

bool KvCache::rollback_to(uint32_t target_pos, int32_t restore_gdn_slot) noexcept {
    if (target_pos > max_seq_len_) return false;
    cur_pos_ = target_pos;
    if (restore_gdn_slot >= 0 && static_cast<uint32_t>(restore_gdn_slot) < kMaxSpecSnapshots &&
        gdn_state_ && gdn_floats_ > 0) {
        std::memcpy(gdn_state_,
                    gdn_snapshots_ + static_cast<size_t>(restore_gdn_slot) * gdn_floats_,
                    gdn_floats_ * sizeof(float));
    }
    return true;
}

void KvCache::store_kv(uint32_t layer, uint32_t seq_pos, const float* k_heads,
                       const float* v_heads) noexcept {
    const uint32_t ring_pos = seq_pos % ring_cap_;
    const uint32_t hd       = hp_.head_dim;
    MOKSHA_ALIGN64 float r_buf[256];

    for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
        const float* k_src = k_heads + static_cast<size_t>(kh) * hd;
        const float* v_src = v_heads + static_cast<size_t>(kh) * hd;

        if (mode_ == MOKSHA_KV_FP16) {
            encode_rotated_kv(MOKSHA_KV_FP16, k_src, hd, key_slot_ptr(layer, ring_pos, kh), false);
            encode_rotated_kv(MOKSHA_KV_FP16, v_src, hd, val_slot_ptr(layer, ring_pos, kh), false);
            fetch_idx_.record_key_sketch(layer, kh, seq_pos, k_src);
        } else {
            const uint64_t seed = make_kv_head_seed(layer, kh);
            turbo_rotate(k_src, r_buf, hd, seed);
            fetch_idx_.record_key_sketch(layer, kh, seq_pos, r_buf);
            encode_rotated_kv(mode_, r_buf, hd, key_slot_ptr(layer, ring_pos, kh),
                              mode_ == MOKSHA_KV_TURBO3);

            turbo_rotate(v_src, r_buf, hd, seed);
            encode_rotated_kv(mode_, r_buf, hd, val_slot_ptr(layer, ring_pos, kh), false);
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
        const uint32_t hd     = self->hp_.head_dim;
        const uint32_t gqa    = self->hp_.n_heads / self->hp_.n_kv_heads;
        const uint32_t kh     = h / gqa;
        const float    inv_sq = 1.0f / std::sqrt(static_cast<float>(hd));

        MOKSHA_ALIGN64 float q_rot[256];
        MOKSHA_ALIGN64 block_q8_0 q_q8[8];
        MOKSHA_ALIGN64 float acc_rot[256] = {};

        const float* q_src = c->q_heads + static_cast<size_t>(h) * hd;
        const uint64_t seed = make_kv_head_seed(c->layer, kh);

        if (self->mode_ == MOKSHA_KV_FP16) {
            std::memcpy(q_rot, q_src, hd * sizeof(float));
        } else {
            // Rotate query ONCE per head: <q, k> == <R q, R k>!
            turbo_rotate(q_src, q_rot, hd, seed);
            if (hd % 32 == 0) {
                c->kernels->quantize_q8_0(q_rot, q_q8, hd, nullptr);
            }
        }

        const uint32_t start_t = (self->hp_.swa_window > 0 && c->seq_pos >= self->hp_.swa_window)
                                     ? (c->seq_pos + 1 - self->hp_.swa_window)
                                     : 0u;

        // Online Flash-Decode Softmax (Milakov & Gimelshein single-pass recurrence!)
        float m_prev = -1e30f;
        float l_prev = 0.0f;

        for (uint32_t t = start_t; t <= c->seq_pos; ++t) {
            const uint32_t rpos   = t % self->ring_cap_;
            const void*    k_ptr  = self->key_slot_ptr(c->layer, rpos, kh);
            const void*    v_ptr  = self->val_slot_ptr(c->layer, rpos, kh);
            const float    score  = dot_rotated_q_key(self->mode_, q_rot, q_q8, k_ptr, hd) * inv_sq;

            const float m_new = (score > m_prev) ? score : m_prev;
            const float alpha = std::exp(m_prev - m_new);
            const float p_t   = std::exp(score - m_new);

            if (t > start_t) {
                for (uint32_t i = 0; i < hd; ++i) acc_rot[i] *= alpha;
            }
            madd_rotated_value(self->mode_, p_t, v_ptr, hd, acc_rot);

            l_prev = l_prev * alpha + p_t;
            m_prev = m_new;
        }

        const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        for (uint32_t i = 0; i < hd; ++i) acc_rot[i] *= inv_l;

        float* out_h = c->attn_out + static_cast<size_t>(h) * hd;
        if (self->mode_ == MOKSHA_KV_FP16) {
            std::memcpy(out_h, acc_rot, hd * sizeof(float));
        } else {
            // Unrotate value output ONCE per head via exact inverse R^-1 = S (H / sqrt(c))!
            turbo_unrotate(acc_rot, out_h, hd, seed);
        }
    };

    pool.parallel_for_tiles(hp_.n_heads, head_fn, &task);
}

void KvCache::gdn_step_and_query(uint32_t layer, const float* q_heads, const float* k_heads,
                                 const float* v_heads, float decay_beta, float* attn_out) noexcept {
    MOKSHA_ASSERT(gdn_state_ != nullptr, "gdn_step_and_query called without GDN state allocated");
    const uint32_t hd  = hp_.head_dim;
    const uint32_t gqa = hp_.n_heads / hp_.n_kv_heads;

    for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
        float* S = gdn_state_ + (static_cast<size_t>(layer) * hp_.n_kv_heads + kh) * hd * hd;
        const float* k = k_heads + static_cast<size_t>(kh) * hd;
        const float* v = v_heads + static_cast<size_t>(kh) * hd;

        // Normalize k to unit L2 for stable delta rule update
        float kn2 = 0.0f;
        for (uint32_t i = 0; i < hd; ++i) kn2 += k[i] * k[i];
        const float inv_kn = (kn2 > 1e-12f) ? (1.0f / std::sqrt(kn2)) : 0.0f;

        float k_hat[256];
        for (uint32_t i = 0; i < hd; ++i) k_hat[i] = k[i] * inv_kn;

        // Retrieve S^T * k_hat, then apply Gated Delta rule: S <- decay * S + k_hat (v - S^T k_hat)^T
        float v_pred[256] = {};
        for (uint32_t r = 0; r < hd; ++r) {
            const float kr = k_hat[r];
            for (uint32_t c = 0; c < hd; ++c) {
                S[r * hd + c] *= decay_beta;
                v_pred[c] += S[r * hd + c] * kr;
            }
        }
        for (uint32_t r = 0; r < hd; ++r) {
            const float kr = k_hat[r];
            for (uint32_t c = 0; c < hd; ++c) {
                S[r * hd + c] += kr * (v[c] - v_pred[c]);
            }
        }

        // Query all GQA query heads sharing kv_head kh: out = S^T * q
        for (uint32_t g = 0; g < gqa; ++g) {
            const uint32_t h  = kh * gqa + g;
            const float*   qh = q_heads + static_cast<size_t>(h) * hd;
            float*         oh = attn_out + static_cast<size_t>(h) * hd;
            std::memset(oh, 0, hd * sizeof(float));
            for (uint32_t r = 0; r < hd; ++r) {
                const float qr = qh[r];
                for (uint32_t c = 0; c < hd; ++c) {
                    oh[c] += S[r * hd + c] * qr;
                }
            }
        }
    }
}

} // namespace moksha
