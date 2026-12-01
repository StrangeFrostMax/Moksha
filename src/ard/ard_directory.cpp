#include "src/ard/ard_directory.h"
#include <cmath>

namespace moksha {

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
        for (uint32_t p = 0; p < 64; ++p) {
            st.entries[p].gain_kappa_fp16 = one_h;
            st.entries[p].ucb_rad_fp16    = init_u;
            st.entries[p].last_rho_fp16   = init_u;
            st.entries[p].staleness       = 0;
            st.entries[p].state_flags     = 2u; // UNCERTAIN -> compute conservatively!
        }
    }
}

uint64_t ArdController::apply_frobenius_certificate(const ArdLayerWeightsMeta& meta, float* mid_buf,
                                                    float h_mid_l2_norm, uint64_t* io_panels_total,
                                                    uint64_t* io_panels_omitted) const noexcept {
    const uint32_t M = meta.n_panels;
    if (M == 0 || M > 64 || !meta.down_frob_norm) return 0xFFFFFFFFFFFFFFFFULL;
    if (io_panels_total) (*io_panels_total) += M;

    // Compute exact deterministic upper bound b_i = ||W_down[:, i]||_F * ||a_i||_2 per panel
    float b_bound[64];
    uint32_t order[64];
    for (uint32_t p = 0; p < M; ++p) {
        const float* a = mid_buf + static_cast<size_t>(p) * 256;
        float sq = 0.0f;
        for (uint32_t j = 0; j < 256; ++j) sq += a[j] * a[j];
        b_bound[p] = meta.down_frob_norm[p] * std::sqrt(sq);
        order[p]   = p;
    }

    // Sort panels ascending by b_bound[p]
    for (uint32_t i = 1; i < M; ++i) {
        const uint32_t cur = order[i];
        int32_t j = static_cast<int32_t>(i) - 1;
        while (j >= 0 && b_bound[order[j]] > b_bound[cur]) {
            order[j + 1] = order[j];
            --j;
        }
        order[j + 1] = cur;
    }

    // Shared cumulative layer omission budget: sum_{p in D} b_p <= eps_l (ARD v0.2 §9.2!)
    const float eps_l = eps_budget_ * (h_mid_l2_norm + 1e-6f);
    float cum_b       = 0.0f;
    uint64_t active   = (M == 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << M) - 1ULL);

    for (uint32_t k = 0; k + 1 < M; ++k) { // Always retain at least 1 active panel
        const uint32_t p = order[k];
        if (cum_b + b_bound[p] <= eps_l) {
            cum_b += b_bound[p];
            active &= ~(1ULL << p);
            std::memset(mid_buf + static_cast<size_t>(p) * 256, 0, 256 * sizeof(float));
            if (io_panels_omitted) (*io_panels_omitted)++;
        } else {
            break;
        }
    }
    return active;
}

uint64_t ArdController::screen_panels_pre_ffn(uint32_t layer, uint32_t seq_pos, uint32_t gen_step,
                                              const KernelTable& kernels, const ArdLayerWeightsMeta& meta,
                                              const float* x_norm, const block_q8_0* x_q80,
                                              float h_mid_l2_norm, uint32_t* out_audited_panel,
                                              float* out_audit_prob, float* out_raw_rho) noexcept {
    const uint32_t M = meta.n_panels;
    const uint64_t all_on = (M >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << M) - 1ULL);
    if (out_audited_panel) *out_audited_panel = 0xFFFFFFFFu;
    if (out_audit_prob) *out_audit_prob = 1.0f;
    if (mode_ != MOKSHA_ARD_STATEFUL_UCB || !states_ || M == 0 || M > 64 || !meta.up_sketch_q8) {
        return all_on;
    }

    ArdLayerState& st = states_[layer];
    const uint32_t d_est = 32; // Compute input shift on first 16 coordinates
    float diff_sq = 0.0f, cur_sq = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float v = x_norm[i];
        cur_sq += v * v;
        if (st.has_prev_x) {
            const float d = v - st.prev_x_proj[i];
            diff_sq += d * d;
        }
        st.prev_x_proj[i] = v;
    }
    const float delta_x = st.has_prev_x ? (std::sqrt(diff_sq) / (std::sqrt(cur_sq) + 1e-6f)) : 1.0f;
    st.has_prev_x = true;
    (void)d_est;

    // Evaluate rank-4 INT8 sketch across all M panels
    float ucb[64];
    uint32_t order[64];
    const float inv_h = 1.0f / (h_mid_l2_norm + 1e-6f);

    const uint32_t q8_per_row = meta.d_model / 32;
    for (uint32_t p = 0; p < M; ++p) {
        float up_e = 0.0f, gate_e = 1.0f;
        float band_out[4];
        kernels.gemv_rows(GgmlType::Q8_0, meta.up_sketch_q8 + static_cast<size_t>(p) * 4 * q8_per_row,
                          x_norm, nullptr, x_q80, band_out, 4, meta.d_model, 0ULL, false);
        up_e = std::sqrt(band_out[0] * band_out[0] + band_out[1] * band_out[1] +
                         band_out[2] * band_out[2] + band_out[3] * band_out[3]);
        if (meta.gate_sketch_q8) {
            kernels.gemv_rows(GgmlType::Q8_0, meta.gate_sketch_q8 + static_cast<size_t>(p) * 4 * q8_per_row,
                              x_norm, nullptr, x_q80, band_out, 4, meta.d_model, 0ULL, false);
            const float gz = std::sqrt(band_out[0] * band_out[0] + band_out[1] * band_out[1] +
                                       band_out[2] * band_out[2] + band_out[3] * band_out[3]);
            gate_e = gz / (1.0f + std::exp(-gz));
        }
        const float raw = meta.down_spec_est[p] * gate_e * up_e * inv_h + 1e-6f;
        out_raw_rho[p]  = raw;

        const ArdRegionEntry& e = st.entries[p];
        const float kappa = fp16_to_fp32(e.gain_kappa_fp16);
        const float rad   = fp16_to_fp32(e.ucb_rad_fp16);
        const float last  = fp16_to_fp32(e.last_rho_fp16);
        const float stale = static_cast<float>(e.staleness < 32 ? e.staleness : 32);
        ucb[p]            = kappa * raw + 1.5f * rad + 0.25f * delta_x * stale * last;
        order[p]          = p;
    }

    // Safe execution zones (§21.8): sink prefix [0..64) and first 8 generated tokens run 100% dense!
    if (seq_pos < 64 || gen_step < 8) {
        return all_on;
    }

    for (uint32_t i = 1; i < M; ++i) {
        const uint32_t cur = order[i];
        int32_t j = static_cast<int32_t>(i) - 1;
        while (j >= 0 && ucb[order[j]] > ucb[cur]) {
            order[j + 1] = order[j];
            --j;
        }
        order[j + 1] = cur;
    }

    uint64_t dormant_mask = 0;
    uint32_t dormant_list[64];
    uint32_t n_dormant = 0;
    float    cum_sq    = 0.0f;
    const uint32_t max_skip = (M * 3) / 4; // Keep at least 25% panels active

    for (uint32_t k = 0; k < M && n_dormant < max_skip; ++k) {
        const uint32_t p = order[k];
        const float u2   = ucb[p] * ucb[p];
        if (cum_sq + u2 <= st.tau_sq) {
            cum_sq += u2;
            dormant_mask |= (1ULL << p);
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
        float draw = rng.next_f32_01();
        uint32_t chosen_idx = n_dormant - 1;
        float chosen_q      = 1.0f / static_cast<float>(n_dormant);

        for (uint32_t i = 0; i < n_dormant; ++i) {
            const uint32_t p = dormant_list[i];
            const float qi = (sum_ucb > 0.0f)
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
        dormant_mask &= ~(1ULL << audit_p); // Wake audited panel so we observe its true contribution!
        if (out_audited_panel) *out_audited_panel = audit_p;
        if (out_audit_prob) *out_audit_prob = chosen_q;
    }

    return all_on & ~dormant_mask;
}

void ArdController::update_post_ffn(uint32_t layer, const ArdLayerWeightsMeta& meta,
                                    uint64_t active_mask, uint32_t audited_panel, float audit_prob,
                                    const float* raw_rho, const float* mid_buf,
                                    float h_mid_l2_norm) noexcept {
    if (mode_ != MOKSHA_ARD_STATEFUL_UCB || !states_ || layer >= n_layers_) return;
    ArdLayerState& st = states_[layer];
    const uint32_t M  = meta.n_panels;
    const float inv_h = 1.0f / (h_mid_l2_norm + 1e-6f);

    for (uint32_t p = 0; p < M && p < 64; ++p) {
        ArdRegionEntry& e = st.entries[p];
        if ((active_mask >> p) & 1ULL) {
            const float* a = mid_buf + static_cast<size_t>(p) * 256;
            float sq = 0.0f;
            for (uint32_t j = 0; j < 256; ++j) sq += a[j] * a[j];
            const float obs_rho = meta.down_spec_est[p] * std::sqrt(sq) * inv_h;
            const float old_k   = fp16_to_fp32(e.gain_kappa_fp16);
            const float ratio   = obs_rho / (raw_rho[p] + 1e-6f);
            const float new_k   = 0.85f * old_k + 0.15f * ratio;
            const float err     = std::fabs(obs_rho - new_k * raw_rho[p]);
            const float new_rad = 0.85f * fp16_to_fp32(e.ucb_rad_fp16) + 0.15f * err;

            e.gain_kappa_fp16 = fp32_to_fp16(new_k);
            e.ucb_rad_fp16    = fp32_to_fp16(new_rad);
            e.last_rho_fp16   = fp32_to_fp16(obs_rho);
            e.staleness       = 0;
            e.state_flags     = 0; // ACTIVE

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
            e.state_flags = 1u; // DORMANT
        }
    }
}

} // namespace moksha
