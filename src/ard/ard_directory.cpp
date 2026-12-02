#include "src/ard/ard_directory.h"
#include <cmath>
#include <cstring>

namespace moksha {

namespace {

inline void sort_panel_order_asc(uint32_t* order, const float* vals, uint32_t M) noexcept {
    static constexpr uint32_t kGaps[5] = {57, 23, 10, 4, 1};
    for (uint32_t g = 0; g < 5; ++g) {
        const uint32_t gap = kGaps[g];
        for (uint32_t i = gap; i < M; ++i) {
            const uint32_t cur = order[i];
            uint32_t j = i;
            while (j >= gap && vals[order[j - gap]] > vals[cur]) {
                order[j] = order[j - gap];
                j -= gap;
            }
            order[j] = cur;
        }
    }
}

inline float eval_act_scalar_mag(ActKind act, float g, float swiglu_limit) noexcept {
    switch (act) {
        case ActKind::SWIGLU: {
            return std::fabs(g / (1.0f + std::exp(-g)));
        }
        case ActKind::SWIGLU_OAI: {
            const float lim = (swiglu_limit > 0.0f) ? swiglu_limit : 7.0f;
            if (g > lim) g = lim;
            return std::fabs(g / (1.0f + std::exp(-1.702f * g)));
        }
        case ActKind::RELU2: {
            return (g > 0.0f) ? (g * g) : 0.0f;
        }
        case ActKind::GELU: {
            const float c = 0.7978845608f * (g + 0.044715f * g * g * g);
            return std::fabs(0.5f * g * (1.0f + std::tanh(c)));
        }
        default:
            return std::fabs(g);
    }
}

} // namespace

bool ArdController::init(uint32_t n_layers, moksha_ard_mode_t mode, float eps_budget,
                         StaticArena& arena) noexcept {
    n_layers_   = n_layers;
    mode_       = mode;
    eps_budget_ = (eps_budget > 0.0f) ? eps_budget : 0.015f;
    if (mode_ == MOKSHA_ARD_STATEFUL_UCB && n_layers > 0) {
        states_      = arena.alloc_array<ArdLayerState>(n_layers);
        snap_states_ = arena.alloc_array<ArdLayerState>(n_layers);
        if (!states_ || !snap_states_) return false;
        reset();
    }
    return true;
}

void ArdController::save_snapshot() noexcept {
    if (states_ && snap_states_ && n_layers_ > 0) {
        std::memcpy(snap_states_, states_, n_layers_ * sizeof(ArdLayerState));
    }
}

void ArdController::restore_snapshot() noexcept {
    if (states_ && snap_states_ && n_layers_ > 0) {
        std::memcpy(states_, snap_states_, n_layers_ * sizeof(ArdLayerState));
    }
}

void ArdController::reset() noexcept {
    if (!states_) return;
    const uint16_t one_h  = fp32_to_fp16(1.0f);
    const uint16_t init_u = fp32_to_fp16(0.05f);
    for (uint32_t l = 0; l < n_layers_; ++l) {
        ArdLayerState& st = states_[l];
        st.tau_sq     = eps_budget_ * eps_budget_;
        st.has_prev_x = false;
        std::memset(st.prev_x_proj, 0, sizeof(st.prev_x_proj));
        for (uint32_t p = 0; p < kMaxArdPanels; ++p) {
            st.entries[p].gain_kappa_fp16 = one_h;
            st.entries[p].ucb_rad_fp16    = init_u;
            st.entries[p].last_rho_fp16   = init_u;
            st.entries[p].staleness       = 0;
            st.entries[p].state_flags     = 2u; // UNCERTAIN, streak = 0
        }
    }
}

ArdPanelMask ArdController::apply_stateless_gate(const ArdLayerWeightsMeta& meta, ActKind act,
                                                 float swiglu_limit, const float* gate_buf,
                                                 float h_mid_l2_norm, uint64_t* io_panels_total,
                                                 uint64_t* io_panels_omitted) const noexcept {
    const uint32_t M = meta.n_panels;
    if (M == 0 || M > kMaxArdPanels || !gate_buf) {
        return ArdPanelMask::all_active(M);
    }
    if (io_panels_total) (*io_panels_total) += M;

    float    g_bound[kMaxArdPanels];
    uint32_t order[kMaxArdPanels];
    for (uint32_t p = 0; p < M; ++p) {
        const float* gp = gate_buf + static_cast<size_t>(p) * 256;
        float sq = 0.0f;
        for (uint32_t j = 0; j < 256; ++j) {
            const float ag = eval_act_scalar_mag(act, gp[j], swiglu_limit);
            sq += ag * ag;
        }
        const float w_frob = meta.down_frob_norm ? meta.down_frob_norm[p] : 1.0f;
        g_bound[p] = w_frob * std::sqrt(sq);
        order[p]   = p;
    }

    sort_panel_order_asc(order, g_bound, M);

    const float eps_l  = eps_budget_ * (h_mid_l2_norm + 1e-6f);
    float       cum_b  = 0.0f;
    ArdPanelMask active = ArdPanelMask::all_active(M);

    // Cumulative layer distortion budget: sum_{p in D} g_bound[p] <= eps_l (retain >= 1 active panel)
    for (uint32_t k = 0; k + 1 < M; ++k) {
        const uint32_t p = order[k];
        if (cum_b + g_bound[p] <= eps_l) {
            cum_b += g_bound[p];
            active.clear(p);
            if (io_panels_omitted) (*io_panels_omitted)++;
        } else {
            break;
        }
    }
    return active;
}

ArdPanelMask ArdController::apply_frobenius_certificate(const ArdLayerWeightsMeta& meta, float* mid_buf,
                                                        float h_mid_l2_norm, uint64_t* io_panels_total,
                                                        uint64_t* io_panels_omitted) const noexcept {
    const uint32_t M = meta.n_panels;
    if (M == 0 || M > kMaxArdPanels || !meta.down_frob_norm) {
        return ArdPanelMask::all_active(M);
    }
    if (io_panels_total) (*io_panels_total) += M;

    float    b_bound[kMaxArdPanels];
    uint32_t order[kMaxArdPanels];
    for (uint32_t p = 0; p < M; ++p) {
        const float* a = mid_buf + static_cast<size_t>(p) * 256;
        float sq = 0.0f;
        for (uint32_t j = 0; j < 256; ++j) sq += a[j] * a[j];
        b_bound[p] = meta.down_frob_norm[p] * std::sqrt(sq);
        order[p]   = p;
    }

    sort_panel_order_asc(order, b_bound, M);

    const float  eps_l  = eps_budget_ * (h_mid_l2_norm + 1e-6f);
    float        cum_b  = 0.0f;
    ArdPanelMask active = ArdPanelMask::all_active(M);

    for (uint32_t k = 0; k + 1 < M; ++k) {
        const uint32_t p = order[k];
        if (cum_b + b_bound[p] <= eps_l) {
            cum_b += b_bound[p];
            active.clear(p);
            std::memset(mid_buf + static_cast<size_t>(p) * 256, 0, 256 * sizeof(float));
            if (io_panels_omitted) (*io_panels_omitted)++;
        } else {
            break;
        }
    }
    return active;
}

ArdPanelMask ArdController::screen_panels_pre_ffn(uint32_t layer, uint32_t seq_pos, uint32_t gen_step,
                                                  const KernelTable& kernels, const ArdLayerWeightsMeta& meta,
                                                  const float* x_norm, const block_q8_0* x_q80,
                                                  float h_mid_l2_norm, uint32_t* out_audited_panel,
                                                  float* out_audit_prob, float* out_raw_rho,
                                                  ThreadPool* pool) noexcept {
    const uint32_t     M      = meta.n_panels;
    const ArdPanelMask all_on = ArdPanelMask::all_active(M);
    if (out_audited_panel) *out_audited_panel = 0xFFFFFFFFu;
    if (out_audit_prob) *out_audit_prob = 1.0f;
    if (mode_ != MOKSHA_ARD_STATEFUL_UCB || !states_ || layer >= n_layers_ ||
        M == 0 || M > kMaxArdPanels || !meta.up_sketch_q8) {
        return all_on;
    }

    ArdLayerState& st = states_[layer];
    const uint32_t proj_n = (meta.d_model < 16u) ? meta.d_model : 16u;
    const bool     had_prev = st.has_prev_x;
    float diff_sq = 0.0f, cur_sq = 0.0f;
    for (uint32_t i = 0; i < proj_n; ++i) {
        const float v = x_norm[i];
        cur_sq += v * v;
        if (had_prev) {
            const float d = v - st.prev_x_proj[i];
            diff_sq += d * d;
        }
        st.prev_x_proj[i] = v;
    }
    const float delta_x = had_prev ? (std::sqrt(diff_sq) / (std::sqrt(cur_sq) + 1e-6f)) : 1.0f;
    st.has_prev_x = true;

    float    ucb[kMaxArdPanels];
    uint32_t order[kMaxArdPanels];
    const float    inv_h      = 1.0f / (h_mid_l2_norm + 1e-6f);
    const uint32_t q8_per_row = meta.d_model / 32;

    struct SketchCtx {
        const KernelTable*         kernels;
        const ArdLayerWeightsMeta* meta;
        const ArdLayerState*       st;
        const float*               x_norm;
        const block_q8_0*          x_q80;
        float*                     out_raw_rho;
        float*                     ucb;
        uint32_t*                  order;
        float                      inv_h;
        float                      delta_x;
        uint32_t                   q8_per_row;
    };

    SketchCtx sctx{&kernels, &meta, &st, x_norm, x_q80, out_raw_rho, ucb, order, inv_h, delta_x, q8_per_row};

    auto eval_panel = [](uint32_t p, uint32_t /*tid*/, void* raw_ctx) noexcept {
        auto* c = static_cast<SketchCtx*>(raw_ctx);
        float band_out[4];
        c->kernels->gemv_rows(GgmlType::Q8_0,
                              c->meta->up_sketch_q8 + static_cast<size_t>(p) * 4 * c->q8_per_row,
                              c->x_norm, nullptr, c->x_q80, band_out, 4, c->meta->d_model, 0ULL, false);
        const float up_e = std::sqrt(band_out[0] * band_out[0] + band_out[1] * band_out[1] +
                                     band_out[2] * band_out[2] + band_out[3] * band_out[3]);
        float gate_e = 1.0f;
        if (c->meta->gate_sketch_q8) {
            c->kernels->gemv_rows(GgmlType::Q8_0,
                                  c->meta->gate_sketch_q8 + static_cast<size_t>(p) * 4 * c->q8_per_row,
                                  c->x_norm, nullptr, c->x_q80, band_out, 4, c->meta->d_model, 0ULL, false);
            const float gz = std::sqrt(band_out[0] * band_out[0] + band_out[1] * band_out[1] +
                                       band_out[2] * band_out[2] + band_out[3] * band_out[3]);
            gate_e = gz / (1.0f + std::exp(-gz));
        }
        const float raw = c->meta->down_spec_est[p] * gate_e * up_e * c->inv_h + 1e-6f;
        if (c->out_raw_rho) c->out_raw_rho[p] = raw;

        const ArdRegionEntry& e = c->st->entries[p];
        const float kappa       = fp16_to_fp32(e.gain_kappa_fp16);
        const float rad         = fp16_to_fp32(e.ucb_rad_fp16);
        const float last        = fp16_to_fp32(e.last_rho_fp16);
        const uint8_t state_lo  = static_cast<uint8_t>(e.state_flags & 0x03u);
        const float stale_cap   = (state_lo == 3u /*HIBERNATING*/ && c->delta_x < 0.5f) ? 8.0f : 32.0f;
        const float stale       = (static_cast<float>(e.staleness) < stale_cap)
                                      ? static_cast<float>(e.staleness)
                                      : stale_cap;
        c->ucb[p]               = kappa * raw + 1.5f * rad + 0.25f * c->delta_x * stale * last;
        c->order[p]             = p;
    };

    if (pool && M >= 16) {
        pool->parallel_for_tiles(M, eval_panel, &sctx);
    } else {
        for (uint32_t p = 0; p < M; ++p) eval_panel(p, 0, &sctx);
    }

    // Safe execution zones (§21.8): sink prefix [0..64) and first 8 generated tokens run 100% dense!
    if (seq_pos < 64 || gen_step < 8) {
        return all_on;
    }

    sort_panel_order_asc(order, ucb, M);

    ArdPanelMask active = all_on;
    uint32_t dormant_list[kMaxArdPanels];
    uint32_t n_dormant      = 0;
    float    cum_sq         = 0.0f;
    const uint32_t max_skip = (M * 3) / 4; // Keep >= 25% panels active

    for (uint32_t k = 0; k < M && n_dormant < max_skip; ++k) {
        const uint32_t p = order[k];
        const float u2   = ucb[p] * ucb[p];
        if (cum_sq + u2 <= st.tau_sq) {
            cum_sq += u2;
            active.clear(p);
            dormant_list[n_dormant++] = p;
        } else {
            break;
        }
    }

    // Deterministic SplitMix64 1-of-M dormant-region stochastic audit (§21.6)
    if (n_dormant > 0) {
        float sum_ucb = 0.0f;
        for (uint32_t i = 0; i < n_dormant; ++i) sum_ucb += ucb[dormant_list[i]];

        SplitMix64 rng(0x4152445F415544ULL ^ (static_cast<uint64_t>(seq_pos) << 16) ^ layer);
        float draw          = rng.next_f32_01();
        uint32_t chosen_idx = n_dormant - 1;
        float chosen_q      = 1.0f / static_cast<float>(n_dormant);

        for (uint32_t i = 0; i < n_dormant; ++i) {
            const uint32_t p  = dormant_list[i];
            const float    qi = (sum_ucb > 0.0f)
                                    ? (0.75f * (ucb[p] / sum_ucb) + 0.25f / static_cast<float>(n_dormant))
                                    : (1.0f / static_cast<float>(n_dormant));
            if (draw <= qi || i + 1 == n_dormant) {
                chosen_idx = i;
                chosen_q   = qi;
                break;
            }
            draw -= qi;
        }

        const uint32_t audit_p = dormant_list[chosen_idx];
        active.set(audit_p); // Wake audited panel so we observe its true contribution!
        if (out_audited_panel) *out_audited_panel = audit_p;
        if (out_audit_prob) *out_audit_prob = chosen_q;
    }

    return active;
}

void ArdController::update_post_ffn(uint32_t layer, const ArdLayerWeightsMeta& meta,
                                    const ArdPanelMask& active_mask, uint32_t audited_panel,
                                    float audit_prob, const float* raw_rho, const float* mid_buf,
                                    float h_mid_l2_norm) noexcept {
    if (mode_ != MOKSHA_ARD_STATEFUL_UCB || !states_ || layer >= n_layers_) return;
    ArdLayerState& st = states_[layer];
    const uint32_t M  = (meta.n_panels > kMaxArdPanels) ? kMaxArdPanels : meta.n_panels;
    const float inv_h = 1.0f / (h_mid_l2_norm + 1e-6f);

    for (uint32_t p = 0; p < M; ++p) {
        ArdRegionEntry& e = st.entries[p];
        if (active_mask.test(p)) {
            const float* a = mid_buf + static_cast<size_t>(p) * 256;
            float sq = 0.0f;
            for (uint32_t j = 0; j < 256; ++j) sq += a[j] * a[j];
            const float obs_rho = meta.down_spec_est[p] * std::sqrt(sq) * inv_h;
            const float old_k   = fp16_to_fp32(e.gain_kappa_fp16);
            const float r_est   = raw_rho ? raw_rho[p] : obs_rho;
            const float ratio   = obs_rho / (r_est + 1e-6f);
            const float new_k   = 0.85f * old_k + 0.15f * ratio;
            const float err     = std::fabs(obs_rho - new_k * r_est);
            const float new_rad = 0.85f * fp16_to_fp32(e.ucb_rad_fp16) + 0.15f * err;

            e.gain_kappa_fp16 = fp32_to_fp16(new_k);
            e.ucb_rad_fp16    = fp32_to_fp16(new_rad);
            e.last_rho_fp16   = fp32_to_fp16(obs_rho);
            e.staleness       = 0;
            e.state_flags     = 0u; // ACTIVE, streak = 0

            // Squared-space Horvitz-Thompson audit feedback (§21.6: S_hat = rho_j^2 / q_j, NO sqrt!)
            if (p == audited_panel && audit_prob > 0.0f) {
                const float s_hat    = (obs_rho * obs_rho) / audit_prob;
                const float target_s = eps_budget_ * eps_budget_;
                const float step     = 0.02f * target_s;
                if (s_hat > target_s) {
                    st.tau_sq = (st.tau_sq > step) ? (st.tau_sq - step) : 0.0f;
                } else {
                    const float max_tau = 4.0f * target_s;
                    st.tau_sq = (st.tau_sq + 0.05f * step < max_tau) ? (st.tau_sq + 0.05f * step) : max_tau;
                }
            }
        } else {
            if (e.staleness < 255) e.staleness++;
            const uint8_t prev_streak = static_cast<uint8_t>(e.state_flags >> 2);
            const uint8_t streak      = (prev_streak < 63u) ? static_cast<uint8_t>(prev_streak + 1u) : 63u;
            const uint8_t state_lo    = (streak >= 8u) ? 3u /*HIBERNATING*/ : 1u /*DORMANT*/;
            e.state_flags             = static_cast<uint8_t>((streak << 2) | state_lo);
        }
    }
}

} // namespace moksha
