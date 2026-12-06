#include "src/kv/kv_cache.h"
#include "src/vm/layer_trace.h"
#include "src/core/topology.h"
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace moksha {

namespace {

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#define MOKSHA_KV_AVX2 __attribute__((target("avx2")))
#else
#define MOKSHA_KV_AVX2
#endif

MOKSHA_KV_AVX2 void gdn_decay_pred_avx2(float* MOKSHA_RESTRICT S, float* MOKSHA_RESTRICT v_pred,
                                        const float* MOKSHA_RESTRICT k_hat,
                                        float alpha, uint32_t kd, uint32_t vd) noexcept {
    const __m256 valpha = _mm256_set1_ps(alpha);
    for (uint32_t r = 0; r < kd; ++r) {
        const __m256 vkr = _mm256_set1_ps(k_hat[r]);
        float* sr = S + static_cast<size_t>(r) * vd;
        uint32_t c = 0;
        for (; c + 8 <= vd; c += 8) {
            __m256 vs  = _mm256_mul_ps(_mm256_loadu_ps(sr + c), valpha);
            _mm256_storeu_ps(sr + c, vs);
            __m256 vp  = _mm256_loadu_ps(v_pred + c);
            _mm256_storeu_ps(v_pred + c, _mm256_add_ps(vp, _mm256_mul_ps(vs, vkr)));
        }
        const float kr = k_hat[r];
        for (; c < vd; ++c) {
            sr[c] *= alpha;
            v_pred[c] += sr[c] * kr;
        }
    }
}

MOKSHA_KV_AVX2 void gdn_delta_query_avx2(float* MOKSHA_RESTRICT S, const float* MOKSHA_RESTRICT v,
                                         const float* MOKSHA_RESTRICT v_pred,
                                         const float* MOKSHA_RESTRICT k_hat,
                                         const float* MOKSHA_RESTRICT q_hat,
                                         float* MOKSHA_RESTRICT oh,
                                         float beta, uint32_t kd, uint32_t vd) noexcept {
    for (uint32_t r = 0; r < kd; ++r) {
        const __m256 vbkr = _mm256_set1_ps(beta * k_hat[r]);
        const __m256 vqr  = _mm256_set1_ps(q_hat[r]);
        float* sr = S + static_cast<size_t>(r) * vd;
        uint32_t c = 0;
        for (; c + 8 <= vd; c += 8) {
            __m256 vdlt = _mm256_sub_ps(_mm256_loadu_ps(v + c), _mm256_loadu_ps(v_pred + c));
            __m256 vs   = _mm256_add_ps(_mm256_loadu_ps(sr + c), _mm256_mul_ps(vbkr, vdlt));
            _mm256_storeu_ps(sr + c, vs);
            __m256 vo   = _mm256_loadu_ps(oh + c);
            _mm256_storeu_ps(oh + c, _mm256_add_ps(vo, _mm256_mul_ps(vs, vqr)));
        }
        const float b_kr = beta * k_hat[r];
        const float qr   = q_hat[r];
        for (; c < vd; ++c) {
            sr[c] += b_kr * (v[c] - v_pred[c]);
            oh[c] += sr[c] * qr;
        }
    }
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
inline void gdn_decay_pred_neon(float* MOKSHA_RESTRICT S, float* MOKSHA_RESTRICT v_pred,
                                const float* MOKSHA_RESTRICT k_hat,
                                float alpha, uint32_t kd, uint32_t vd) noexcept {
    const float32x4_t valpha = vdupq_n_f32(alpha);
    for (uint32_t r = 0; r < kd; ++r) {
        const float32x4_t vkr = vdupq_n_f32(k_hat[r]);
        float* sr = S + static_cast<size_t>(r) * vd;
        uint32_t c = 0;
        for (; c + 4 <= vd; c += 4) {
            float32x4_t vs = vmulq_f32(vld1q_f32(sr + c), valpha);
            vst1q_f32(sr + c, vs);
            float32x4_t vp = vld1q_f32(v_pred + c);
            vst1q_f32(v_pred + c, vaddq_f32(vp, vmulq_f32(vs, vkr)));
        }
        const float kr = k_hat[r];
        for (; c < vd; ++c) {
            sr[c] *= alpha;
            v_pred[c] += sr[c] * kr;
        }
    }
}

inline void gdn_delta_query_neon(float* MOKSHA_RESTRICT S, const float* MOKSHA_RESTRICT v,
                                 const float* MOKSHA_RESTRICT v_pred,
                                 const float* MOKSHA_RESTRICT k_hat,
                                 const float* MOKSHA_RESTRICT q_hat,
                                 float* MOKSHA_RESTRICT oh,
                                 float beta, uint32_t kd, uint32_t vd) noexcept {
    for (uint32_t r = 0; r < kd; ++r) {
        const float32x4_t vbkr = vdupq_n_f32(beta * k_hat[r]);
        const float32x4_t vqr  = vdupq_n_f32(q_hat[r]);
        float* sr = S + static_cast<size_t>(r) * vd;
        uint32_t c = 0;
        for (; c + 4 <= vd; c += 4) {
            float32x4_t vdlt = vsubq_f32(vld1q_f32(v + c), vld1q_f32(v_pred + c));
            float32x4_t vs   = vaddq_f32(vld1q_f32(sr + c), vmulq_f32(vbkr, vdlt));
            vst1q_f32(sr + c, vs);
            float32x4_t vo   = vld1q_f32(oh + c);
            vst1q_f32(oh + c, vaddq_f32(vo, vmulq_f32(vs, vqr)));
        }
        const float b_kr = beta * k_hat[r];
        const float qr   = q_hat[r];
        for (; c < vd; ++c) {
            sr[c] += b_kr * (v[c] - v_pred[c]);
            oh[c] += sr[c] * qr;
        }
    }
}
#endif

uint32_t compute_layer_kv_cap(const ModelHParams& hp, uint32_t l, uint32_t max_seq_len) noexcept {
    if (l < hp.n_layers) {
        if (hp.layer_is_gdn(l)) return 0u;
        const uint32_t win = hp.layers[l].sliding_window;
        if (win > 0 && win < max_seq_len) {
            // Reserve 16 slots of speculative ring slack so draft/verify writes never overwrite live SWA keys
            const uint32_t slack = win + 16u;
            return (slack < max_seq_len) ? slack : max_seq_len;
        }
        return max_seq_len;
    }
    // NextN MTP layers force full causal attention
    return max_seq_len;
}



} // namespace

// ---------------------------------------------------------------------------------
// Mamba-2 selective scan (Falcon-H1 / parallel hybrid layers).
//
// Written against the reference implementation in llama.cpp (src/models/mamba-base.cpp
// `build_mamba2_layer` + ggml's `ssm_scan` CPU kernel), because the GDN delta-rule
// kernels already in this file compute something DIFFERENT:
//   GDN:  S <- alpha*S + beta*k*(v - S^T k)        rank-1 correction toward v
//   M2 :  S <- exp(softplus(dt)*A) * S + dt*x (x) B   decay + additive outer product
// They agree on nothing but the shape of S. Substituting one for the other produces
// fluent, structurally-plausible text that is simply wrong -- which is exactly what the
// architecture-registry comment warns about, so they are kept apart deliberately.
//
// Per step, with g = h / (n_head / n_group):
//   dt   = softplus(dt_h + dt_bias[h])                    [per head, one scalar]
//   dA   = exp(dt * A[h])
//   h[i] = dA * h[i] + dt * x[i] * B[i]                   [i over d_state, for this (head, dim)]
//   y    = sum_i h[i] * C[i] + D[h] * x                     [D applied outside, per dim]
// then z-gating (silu(z) * y) and an optional grouped RMS norm, then ssm_out projection.
//
// Convolution: the fused projection is split into z / xBC / dt. xBC carries a causal
// depthwise conv over the previous (d_conv - 1) steps, held in a per-layer ring.
// ---------------------------------------------------------------------------------
bool KvCache::mamba2_step(uint32_t layer, const float* xbc, const float* conv_w,
                          const float* conv_b, const float* a, const float* d, const float* norm,
                          const float* dt_bias, float* out) noexcept {
    if (!mamba2_state_ || layer >= n_kv_layers_ || mamba2_layer_slot_[layer] < 0) return false;
    if (!xbc || !conv_w || !a) return false;

    const uint32_t n_head  = hp_.mamba2_n_head;
    const uint32_t d_state = hp_.mamba2_d_state;
    const uint32_t d_inner = hp_.mamba2_d_inner;
    const uint32_t n_group = hp_.mamba2_n_group ? hp_.mamba2_n_group : 1u;
    const uint32_t d_conv  = hp_.mamba2_d_conv ? hp_.mamba2_d_conv : 4u;
    if (n_head == 0 || d_state == 0 || d_inner == 0 || (d_inner % n_head) != 0) return false;
    // `taps` below has a fixed extent of 8; d_conv is clamped to [2, 8] at parse time, and
    // this refuses rather than overrunning if a caller ever builds hparams by hand.
    if (d_conv < 2 || d_conv > 8) return false;
    const uint32_t head_dim = d_inner / n_head;
    // xBC only. The z slice is NOT convolved: upstream reshapes the conv state to
    // {d_conv-1, d_inner + 2*n_group*d_state} and drops z before it. Folding z in here
    // read past the projection and produced NaN.
    const uint32_t conv_dim = d_inner + 2u * n_group * d_state;
    const uint32_t hist     = d_conv - 1u;
    const uint32_t g_span   = n_head / n_group;

    const size_t slot   = static_cast<size_t>(mamba2_layer_slot_[layer]);
    float* const S      = mamba2_state_ + slot * mamba2_tot_floats_;
    float* const ring   = S + mamba2_ssm_floats_;                 // [hist][conv_dim] oldest first

    // Layout inside the fused projection.
    const float* const z    = xbc;
    const float* const xin  = xbc + d_inner;   // start of xBC (x | B | C)
    const float* const Bp   = xin + d_inner;
    const float* const Cp   = Bp + static_cast<size_t>(n_group) * d_state;
    const float* const dtp  = Cp + static_cast<size_t>(n_group) * d_state;

    // --- causal depthwise conv over xBC, silu applied afterwards ---------------------
    // xbcc holds the convolved-and-activated channels, in the same fused order.
    // The ring keeps raw (pre-conv) rows so a rewind is a ring reset, not a replay.
    // Tap order matters and is easy to get backwards. Upstream builds
    //   conv_x = concat(conv_state, xBC)          <- OLDEST first, current LAST
    // and then does `sumf += s[i0] * c[i0]`, so conv1d.weight index 0 multiplies the
    // OLDEST sample and index d_conv-1 multiplies the current one. Indexing the current
    // row at 0 time-reverses the whole convolution -- it still produces finite, plausible
    // numbers, so nothing crashes; the model just answers wrongly.
    // Fixed extent, not `taps[d_conv]`: a variable-length array is not standard C++ and
    // MSVC/Android NDK reject it. d_conv is validated to <= 8 at parse time.
    const float* taps[8];
    for (uint32_t t = 0; t < hist; ++t) taps[t] = ring + static_cast<size_t>(t) * conv_dim;
    taps[hist] = xin;                                 // newest sample, last tap

    // Recompute B and C AFTER convolution: upstream convolves the whole xBC block and
    // then views B/C out of the result, so the conv output is what the scan consumes.
    // +d_inner for the pre-gate scan output, kept only so the trace can report it.
    scratch_m2_.resize(static_cast<size_t>(conv_dim) + d_inner);
    float* conv_out = scratch_m2_.data();
    float* scan_raw = conv_out + conv_dim;
    for (uint32_t ch = 0; ch < conv_dim; ++ch) {
        float acc = conv_b ? conv_b[ch] : 0.0f;
        for (uint32_t t = 0; t < d_conv; ++t) {
            acc += conv_w[static_cast<size_t>(ch) * d_conv + t] * taps[t][ch];
        }
        // SiLU comes AFTER the conv and BEFORE the split into x / B / C, per upstream
        // (ggml_silu is applied to the whole xBC block). Missing it left B and C raw and
        // the scan immediately diverged.
        conv_out[ch] = acc / (1.0f + std::exp(-acc));
    }
    // Advance the ring with the CURRENT raw row (before it is overwritten next step).
    if (hist > 0) {
        // memmove, not memcpy: this shifts the window LEFT in place, so source and
        // destination overlap. AddressSanitizer flagged the memcpy (memcpy-param-overlap).
        std::memmove(ring, ring + conv_dim, static_cast<size_t>(hist - 1) * conv_dim * sizeof(float));
        std::memcpy(ring + static_cast<size_t>(hist - 1) * conv_dim, xin,
                    static_cast<size_t>(conv_dim) * sizeof(float));
    }

    trace::tensor_here("m2_conv_silu", layer, conv_out, conv_dim);

    const float* const cb_x = conv_out;                                   // x
    const float* const cb_B = conv_out + d_inner;                         // B
    const float* const cb_C = cb_B + static_cast<size_t>(n_group) * d_state; // C

    // --- selective scan -------------------------------------------------------------
    // h is {d_state, d_inner} indexed [dim][state]; d_inner splits as head*dim.
    for (uint32_t h = 0; h < n_head; ++h) {
        const float dt_raw = dtp[h] + (dt_bias ? dt_bias[h] : 0.0f);
        // softplus, in the same form as ggml_compute_softplus_f32.
        const float dt = (dt_raw > 20.0f) ? dt_raw : std::log1p(std::exp(dt_raw));
        const float dA = std::exp(dt * a[h]);
        const uint32_t g = h / g_span;

        for (uint32_t j = 0; j < head_dim; ++j) {
            const uint32_t dim = h * head_dim + j;
            const float xv  = cb_x[dim];
            const float xdt = xv * dt;
            float* hs = S + static_cast<size_t>(dim) * d_state;
            const float* Bg = cb_B + static_cast<size_t>(g) * d_state;
            float acc = 0.0f;
            for (uint32_t i = 0; i < d_state; ++i) {
                const float hv = dA * hs[i] + xdt * Bg[i];
                hs[i] = hv;
                acc += hv * cb_C[static_cast<size_t>(g) * d_state + i];
            }
            // D skip connection. Upstream adds it BEFORE the gate: y = scan + D*x.
            const float yv = d ? (acc + d[h] * xv) : acc;
            // Gate is a GLU against z. ggml_swiglu_split(a=z, b=y) yields
            //     dst = silu(a) * b
            // -- silu applies to z, NOT to the scan output. Applying it to the scan output
            // instead is a different function and was the last discrepancy here.
            const float zz = z[dim];
            scan_raw[dim] = yv;   // pre-gate, for the trace only
            out[dim] = (zz / (1.0f + std::exp(-zz))) * yv;
        }
    }

    trace::tensor_here("m2_scan_pre_gate", layer, scan_raw, d_inner);
    trace::tensor_here("m2_out", layer, out, d_inner);

    // --- optional grouped RMS norm (no weight => no norm, per upstream) --------------
    if (norm) {
        const float eps = hp_.mamba2_norm_eps > 0.0f ? hp_.mamba2_norm_eps : hp_.rms_eps;
        const uint32_t row = d_inner / n_group;
        for (uint32_t g = 0; g < n_group; ++g) {
            float* base = out + static_cast<size_t>(g) * row;
            float ss = 0.0f;
            for (uint32_t i = 0; i < row; ++i) ss += base[i] * base[i];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(row) + eps);
            for (uint32_t i = 0; i < row; ++i) base[i] = base[i] * inv * norm[i];
        }
    }
    return true;
}

size_t KvCache::estimate_arena_bytes(const ModelHParams& hp, uint32_t max_seq_len,
                                     moksha_kv_mode_t mode,
                                     uint32_t exact_seq_slots) noexcept {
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
    uint32_t n_m2      = 0;
    for (uint32_t l = 0; l < n_tot; ++l) {
        const uint32_t cap = compute_layer_kv_cap(hp, l, eff_seq);
        pos_slots += cap;
        if (cap > 0) n_attn++;
        if (l < hp.n_layers && hp.layer_is_gdn(l)) n_gdn++;
        if (l < hp.n_layers && hp.layer_is_mamba2(l)) n_m2++;
    }

    size_t bytes = pos_slots * hp.n_kv_heads * (kb + vb + sizeof(uint64_t));
    if ((km != MOKSHA_KV_FP16 || vm != MOKSHA_KV_FP16) && n_attn > 0) {
        // Islands are per-sequence-slot: the planner must reserve one set per batched
        // sequence or open() overruns the arena it sized.
        const uint32_t nseq = (exact_seq_slots < 1) ? 1u
                              : (exact_seq_slots > kMaxSeqSlots ? kMaxSeqSlots : exact_seq_slots);
        bytes += static_cast<size_t>(nseq) * n_attn * kExactSlotsPerLayer * hp.n_kv_heads *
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
    if (n_m2 > 0) {
        const uint32_t d_inner = hp.mamba2_d_inner;
        const uint32_t d_state = hp.mamba2_d_state;
        const uint32_t n_group = hp.mamba2_n_group ? hp.mamba2_n_group : 1u;
        const uint32_t hist    = (hp.mamba2_d_conv > 1) ? (hp.mamba2_d_conv - 1u) : 3u;
        const uint32_t conv_ch = d_inner + 2u * n_group * d_state;
        const size_t per = static_cast<size_t>(d_state) * d_inner +
                           static_cast<size_t>(hist) * conv_ch +
                           static_cast<size_t>(conv_ch);
        bytes += static_cast<size_t>(n_m2) * per * sizeof(float);
    }
    bytes += static_cast<size_t>(n_tot) * 64 + 4096;
    // Calibration capture buffer: one row per HEAD (see arm_capture_layer), sized for the
    // longest sequence this cache can hold. This is not a per-token cost, but it IS a real
    // allocation at open, and leaving it out of the estimator made an arena sized by this
    // function too small by (n_heads - 1) * max_seq * 4 bytes.
    // Only attention layers are capturable, so a pure-recurrent stack pays nothing and
    // stays context-independent (H2 asserts that).
    if (n_attn > 0) {
        // A capture row is at most as long as the longest ATTENTION layer's ring, not the
        // requested context: a sliding-window stack cannot produce a longer row than its
        // window, and charging it 1M positions would break the "SWA KV stops growing"
        // property the estimator exists to report.
        uint32_t cap_max = 0;
        for (uint32_t l = 0; l < n_tot; ++l) {
            const uint32_t c = compute_layer_kv_cap(hp, l, eff_seq);
            if (c > cap_max) cap_max = c;
        }
        bytes += static_cast<size_t>(cap_max) * (hp.n_heads ? hp.n_heads : 1u) * sizeof(float);
    }
    return bytes;
}

bool KvCache::init(const ModelHParams& hp, uint32_t max_seq_len, moksha_kv_mode_t mode,
                   StaticArena& arena, uint32_t sparse_top_m, uint32_t exact_seq_slots) noexcept {
    hp_           = hp;
    max_seq_len_  = max_seq_len ? max_seq_len : 4096u;
    set_sparse_top_m(sparse_top_m);
    // Calibration capture buffer, sized for the largest sequence this cache can hold.
    // Allocated unconditionally (it is max_seq_len floats, not a per-token cost) so the
    // armed check in the hot loop is a single bool test rather than a null test.
    cap_cap_   = max_seq_len_;
    cap_count_ = 0;
    cap_armed_ = false;
    // Capture buffer allocation is deferred until the per-layer caps are known: a row can
    // be no longer than the longest attention layer's ring, so sizing it at max_seq_len
    // would over-allocate by the context ratio on sliding-window models.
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
    // Immutable copy: select_slot() re-derives the per-slot caps from this, so the
    // native layer stride survives any number of re-prefixings.
    layer_caps_native_ = arena.alloc_array<uint32_t>(n_kv_layers_);
    layer_pos_offsets_ = arena.alloc_array<size_t>(n_kv_layers_);
    attn_layer_slot_   = arena.alloc_array<int32_t>(n_kv_layers_);
    gdn_layer_slot_    = arena.alloc_array<int32_t>(n_kv_layers_);
    mamba2_layer_slot_ = arena.alloc_array<int32_t>(n_kv_layers_);
    if (!layer_caps_ || !layer_caps_native_ || !layer_pos_offsets_ || !attn_layer_slot_ ||
        !gdn_layer_slot_ || !mamba2_layer_slot_) {
        return false;
    }

    size_t pos_cur = 0;
    for (uint32_t l = 0; l < n_kv_layers_; ++l) {
        const uint32_t cap     = compute_layer_kv_cap(hp, l, max_seq_len_);
        layer_caps_[l]         = cap;
        layer_caps_native_[l]  = cap;
        layer_pos_offsets_[l]  = pos_cur;
        pos_cur               += cap;
        attn_layer_slot_[l]    = (cap > 0) ? static_cast<int32_t>(n_attn_layers_++) : -1;
        gdn_layer_slot_[l]     = (l < hp.n_layers && hp.layer_is_gdn(l))
                                     ? static_cast<int32_t>(n_gdn_layers_++)
                                     : -1;
        // Counted separately from GDN: a parallel-hybrid layer has no KV rows of its own
        // for the SSM half, but it does own scan state, and the two must not share slots.
        mamba2_layer_slot_[l]  = (l < hp.n_layers && hp.layer_is_mamba2(l))
                                     ? static_cast<int32_t>(n_m2_layers_++)
                                     : -1;
    }
    total_pos_slots_ = pos_cur;
    kv_bytes_total_  = 0;

    // [n_heads][cap_cap_]: a layer capture records every head's row at once (see
    // arm_capture_layer). Allocated once at open like the rest of the cache -- not a
    // per-token cost, and never for a stack with no attention layers.
    {
        uint32_t cap_max = 0;
        for (uint32_t l = 0; l < n_kv_layers_; ++l) {
            if (layer_caps_[l] > cap_max) cap_max = layer_caps_[l];
        }
        cap_cap_ = cap_max;
        cap_row_ = cap_max ? cap_max : 1u;
        cap_count_ = 0;
        cap_armed_ = false;
        if (n_attn_layers_ > 0) {
            const size_t cap_floats = static_cast<size_t>(cap_row_) * (hp.n_heads ? hp.n_heads : 1u);
            cap_buf_ = arena.alloc_array<float>(cap_floats, kCacheLine);
            if (!cap_buf_) return false;
            // It is cache-owned memory, so the live footprint must include it: a reporter
            // that omits a real allocation is worse than one that reports slightly high.
            kv_bytes_total_ += cap_floats * sizeof(float);
        }
    }

    if (total_pos_slots_ > 0) {
        const size_t k_pool_bytes = total_pos_slots_ * hp.n_kv_heads * k_vec_bytes_;
        const size_t v_pool_bytes = total_pos_slots_ * hp.n_kv_heads * v_vec_bytes_;
        k_pool_ = static_cast<uint8_t*>(arena.alloc(k_pool_bytes, kCacheLine));
        v_pool_ = static_cast<uint8_t*>(arena.alloc(v_pool_bytes, kCacheLine));
        if (!k_pool_ || !v_pool_) return false;
        kv_bytes_total_ += k_pool_bytes + v_pool_bytes;
    }

    exact_seq_slots_ = (exact_seq_slots < 1) ? 1u
                       : (exact_seq_slots > kMaxSeqSlots ? kMaxSeqSlots : exact_seq_slots);
    if (use_exact_islands_ && n_attn_layers_ > 0) {
        const size_t ek_elems = static_cast<size_t>(exact_seq_slots_) * n_attn_layers_ *
                                kExactSlotsPerLayer * hp.n_kv_heads * kd;
        const size_t ev_elems = static_cast<size_t>(exact_seq_slots_) * n_attn_layers_ *
                                kExactSlotsPerLayer * hp.n_kv_heads * vd;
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

    if (n_m2_layers_ > 0) {
        const uint32_t d_inner = hp.mamba2_d_inner;
        const uint32_t d_state = hp.mamba2_d_state;
        const uint32_t n_group = hp.mamba2_n_group ? hp.mamba2_n_group : 1u;
        const uint32_t hist    = (hp.mamba2_d_conv > 1) ? (hp.mamba2_d_conv - 1u) : 3u;
        const uint32_t conv_ch = d_inner + 2u * n_group * d_state;
        mamba2_conv_dim_     = conv_ch;
        mamba2_ssm_floats_   = static_cast<size_t>(d_state) * d_inner;
        mamba2_conv_floats_  = static_cast<size_t>(hist) * conv_ch;
        mamba2_x_floats_     = conv_ch;
        mamba2_tot_floats_   = mamba2_ssm_floats_ + mamba2_conv_floats_ + mamba2_x_floats_;
        mamba2_state_        = arena.alloc_array<float>(
            static_cast<size_t>(n_m2_layers_) * mamba2_tot_floats_);
        if (!mamba2_state_) return false;
        kv_bytes_total_ += static_cast<size_t>(n_m2_layers_) * mamba2_tot_floats_ * sizeof(float);
    }

    reset();
    return true;
}

void KvCache::reset() noexcept {
    cur_pos_ = 0;
    for (uint32_t i = 0; i < kMaxSeqSlots; ++i) slot_pos_[i] = 0;
    n_slots_         = 1;
    slot_            = 0;
    slot_window_end_ = 0;
    fetch_idx_.reset();
    if (mamba2_state_ && mamba2_tot_floats_ > 0 && n_m2_layers_ > 0) {
        std::memset(mamba2_state_, 0,
                    static_cast<size_t>(n_m2_layers_) * mamba2_tot_floats_ * sizeof(float));
    }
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

    // Position inside the slot window: cap has been clamped to the slot size, so the
    // ring must index from the slot base, not from the absolute sequence position.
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
        // Both are addressed by the position INSIDE this sequence's window: with
        // multiplexing, seq_pos carries a slot base and the sink slot of the second
        // sequence would otherwise land at island index 4 instead of 0.
        if (use_exact_islands_ && aslot >= 0) {
            const uint32_t ai  = static_cast<uint32_t>(aslot);
            const uint32_t rel = seq_pos;
            if (rel < kExactSinkSlots) {
                encode_rotated_kv(MOKSHA_KV_FP16, k_src, kd, exact_k_ptr(ai, rel, kh), false);
                encode_rotated_kv(MOKSHA_KV_FP16, v_src, vd, exact_v_ptr(ai, rel, kh), false);
            }
            const uint32_t lslot = kExactSinkSlots + (rel & (kExactLocalRing - 1u));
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
        KvCache*           self;   // mutable: calibration capture writes scratch
        const KernelTable* kernels;
        uint32_t           layer;
        uint32_t           seq_pos;
        const float*       q_heads;
        float*             attn_out;
    };

    HeadTask task{this, &kernels, layer, seq_pos, q_heads, attn_out};

    auto head_fn = [](uint32_t h, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<HeadTask*>(raw);
        KvCache* self         = c->self;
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
        // Looped-Transformer reuse of physical layers is keyed on the projected block index,
        // which never exceeds hp_.n_layers: the SWA window lookup above stays in range.
        //
        // The SWA window and the ring capacity are both PER-SEQUENCE quantities, so this
        // range must be computed in the slot-relative frame. Computing it from the
        // absolute seq_pos made the second batched sequence believe it had already
        // consumed a whole slot's worth of history, which silently evicted its own
        // prompt: slot 1's prefill stopped matching the single-sequence result.
        // SWA window and ring capacity are both per-sequence, and seq_pos is already a
        // per-sequence position, so this needs no slot arithmetic.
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
                // Derive WHOSE sequence this position is from seq_pos itself. Reading
                // the currently-selected slot_ here made slot 1's prefill overwrite the
                // islands slot 0 had just decoded against.
                const uint32_t sq = self->pos_slot_of(c->seq_pos);
                const void* k_ptr = self->exact_k_ptr_seq(sq, ai, eslot, kh);
                v_ptr             = self->exact_v_ptr_seq(sq, ai, eslot, kh);
                score             = dot_rotated_q_key(MOKSHA_KV_FP16, q_src, nullptr, k_ptr, kd) * inv_sq;
            } else {
                // `t` is already absolute, and cap has been clamped to the slot size, so
                // t % cap reduces to (t - slot_base) % sub -- exactly the relative ring
                // index. Using c->seq_pos here instead would read the SAME cell for every
                // attended position, which is a silent, plausible-looking disaster
                // (caught by Gate D TASK-05: KVFetch cosine fell 1.0000 -> 0.9943).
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

            // Calibration capture (see arm_capture). Disarmed by default, so this is
            // one predictable branch on the decode hot path. The value recorded is the
            // unnormalised weight p_t; DualBandPlanner::observe normalises the row
            // itself, so accumulating p_t directly is equivalent to the softmax
            // element (the 1/l_prev factor is common to the whole row).
            if (self->cap_armed_ && c->layer == self->cap_layer_ &&
                (self->cap_all_heads_ || h == self->cap_head_)) {
                const uint32_t from_end = c->seq_pos - t;   // 0 = newest
                if (from_end < self->cap_cap_) {
                    float* row = self->cap_buf_ +
                                 (self->cap_all_heads_ ? static_cast<size_t>(h) * self->cap_row_ : 0u);
                    row[from_end] = p_t;
                    if (from_end + 1u > self->cap_count_) self->cap_count_ = from_end + 1u;
                }
            }
        };

        // Budget for THIS head. With no per-head budget set this is exactly
        // sparse_top_m_, so the global path is unchanged bit-for-bit.
        const uint32_t top_m = self->head_top_m_set_ ? self->head_top_m(c->layer, h)
                                                     : self->sparse_top_m_;
        if (top_m > 0 && span > top_m) {
            MOKSHA_ALIGN64 float q_sketch_vec[kMaxHeadDim];
            const float* q_for_sketch = q_rot;
            if (self->k_mode_ == MOKSHA_KV_FP16 && (kd % 16 == 0)) {
                turbo_rotate(q_src, q_sketch_vec, kd, seed);
                q_for_sketch = q_sketch_vec;
            }
            // The sketch directory is indexed in the per-sequence frame (see
            // store_kv), so the recall query must run in that frame as well, and the
            // returned positions must be lifted back to absolute before attending.
            uint32_t sparse_pos[KvFetchIndex::kMaxRecallM];
            const uint32_t n_sel = self->fetch_idx_.select_sparse_positions(
                c->layer, kh, start_t, c->seq_pos, q_for_sketch, kd,
                top_m, sparse_pos);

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
                                 bool l2_norm_q, float* attn_out,
                                 ThreadPool* pool) noexcept {
    MOKSHA_ASSERT(gdn_state_ != nullptr && layer < n_kv_layers_ && gdn_layer_slot_[layer] >= 0,
                  "gdn_step_and_query called on non-GDN layer or without GDN state allocated");
    const size_t gslot = static_cast<size_t>(gdn_layer_slot_[layer]);
#if defined(__x86_64__) || defined(_M_X64)
    const bool use_avx2 = detect_cpu_features().has_avx2;
#endif

    if (hp_.ssm_dt_rank > 0) {
        const uint32_t nk     = hp_.gdn_n_k_heads();
        const uint32_t nv     = hp_.gdn_n_v_heads();
        const uint32_t dk     = hp_.gdn_k_head_dim();
        const uint32_t dv     = hp_.gdn_v_head_dim();
        const uint32_t rep    = (nk > 0 && nv >= nk) ? (nv / nk) : 1u;
        const float    inv_sq = l2_norm_q ? (1.0f / std::sqrt(static_cast<float>(dk))) : 1.0f;

        struct GdnVHeadCtx {
            KvCache*     self;
            size_t       gslot;
            uint32_t     nk, nv, dk, dv, rep;
            float        inv_sq;
            const float* q_heads;
            const float* k_heads;
            const float* v_heads;
            const float* alpha_per_head;
            const float* beta_per_head;
            float        default_decay;
            const float* z_gate;
            const float* ssm_norm_f32;
            bool         l2_norm_q;
            float*       attn_out;
#if defined(__x86_64__) || defined(_M_X64)
            bool         use_avx2;
#endif
        } ctx{this, gslot, nk, nv, dk, dv, rep, inv_sq, q_heads, k_heads, v_heads,
              alpha_per_head, beta_per_head, default_decay, z_gate, ssm_norm_f32,
              l2_norm_q, attn_out
#if defined(__x86_64__) || defined(_M_X64)
              , use_avx2
#endif
        };

        auto run_vhead = [](uint32_t vh, uint32_t /*tid*/, void* raw) noexcept {
            auto* c = static_cast<GdnVHeadCtx*>(raw);
            float k_hat[kMaxHeadDim];
            float v_pred[kMaxHeadDim];
            float q_hat[kMaxHeadDim];

            const uint32_t kh = c->self->hp_.gdn_tiled_kv_heads ? (vh % c->nk) : (vh / c->rep);
            float* S          = c->self->gdn_state_ + (c->gslot * c->nv + vh) * c->dk * c->dv;
            const float* qh   = c->q_heads + static_cast<size_t>(kh) * c->dk;
            const float* kh_p = c->k_heads + static_cast<size_t>(kh) * c->dk;
            const float* vh_p = c->v_heads + static_cast<size_t>(vh) * c->dv;
            float* oh         = c->attn_out + static_cast<size_t>(vh) * c->dv;

            const float alpha = c->alpha_per_head ? c->alpha_per_head[vh] : c->default_decay;
            const float beta  = c->beta_per_head  ? c->beta_per_head[vh]  : 1.0f;

            float kn2 = 0.0f;
            for (uint32_t i = 0; i < c->dk; ++i) kn2 += kh_p[i] * kh_p[i];
            const float inv_kn = 1.0f / std::sqrt(kn2 + c->self->hp_.rms_eps);
            for (uint32_t i = 0; i < c->dk; ++i) k_hat[i] = kh_p[i] * inv_kn;

            if (c->l2_norm_q) {
                float qn2 = 0.0f;
                for (uint32_t i = 0; i < c->dk; ++i) qn2 += qh[i] * qh[i];
                const float sc = c->inv_sq / std::sqrt(qn2 + c->self->hp_.rms_eps);
                for (uint32_t i = 0; i < c->dk; ++i) q_hat[i] = qh[i] * sc;
            } else {
                std::memcpy(q_hat, qh, c->dk * sizeof(float));
            }

            std::memset(v_pred, 0, c->dv * sizeof(float));
            std::memset(oh, 0, c->dv * sizeof(float));
#if defined(__x86_64__) || defined(_M_X64)
            if (c->use_avx2) {
                gdn_decay_pred_avx2(S, v_pred, k_hat, alpha, c->dk, c->dv);
                gdn_delta_query_avx2(S, vh_p, v_pred, k_hat, q_hat, oh, beta, c->dk, c->dv);
            } else
#elif defined(__aarch64__) || defined(_M_ARM64)
            {
                gdn_decay_pred_neon(S, v_pred, k_hat, alpha, c->dk, c->dv);
                gdn_delta_query_neon(S, vh_p, v_pred, k_hat, q_hat, oh, beta, c->dk, c->dv);
            }
            if (false)
#endif
            {
                for (uint32_t r = 0; r < c->dk; ++r) {
                    const float kr = k_hat[r];
                    float* sr      = S + static_cast<size_t>(r) * c->dv;
                    for (uint32_t col = 0; col < c->dv; ++col) {
                        sr[col] *= alpha;
                        v_pred[col] += sr[col] * kr;
                    }
                }
                for (uint32_t r = 0; r < c->dk; ++r) {
                    const float b_kr = beta * k_hat[r];
                    const float qr   = q_hat[r];
                    float* sr        = S + static_cast<size_t>(r) * c->dv;
                    for (uint32_t col = 0; col < c->dv; ++col) {
                        sr[col] += b_kr * (vh_p[col] - v_pred[col]);
                        oh[col] += sr[col] * qr;
                    }
                }
            }

            if (c->ssm_norm_f32) {
                float ss = 0.0f;
                for (uint32_t col = 0; col < c->dv; ++col) ss += oh[col] * oh[col];
                const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(c->dv) + c->self->hp_.rms_eps);
                for (uint32_t col = 0; col < c->dv; ++col) oh[col] = oh[col] * inv_rms * c->ssm_norm_f32[col];
            }
            if (c->z_gate) {
                const float* zh = c->z_gate + static_cast<size_t>(vh) * c->dv;
                for (uint32_t col = 0; col < c->dv; ++col) {
                    const float z = zh[col];
                    oh[col] *= z / (1.0f + std::exp(-z));
                }
            }
        };

        if (pool && nv > 1) {
            pool->parallel_for_tiles(nv, run_vhead, &ctx);
        } else {
            for (uint32_t vh = 0; vh < nv; ++vh) run_vhead(vh, 0, &ctx);
        }
        return;
    }

    const uint32_t kd  = hp_.head_dim;
    const uint32_t vd  = hp_.eff_v_head_dim();
    const uint32_t gqa = hp_.n_heads / hp_.n_kv_heads;
    const float inv_sq = l2_norm_q ? (1.0f / std::sqrt(static_cast<float>(kd))) : 1.0f;

    struct GdnKhCtx {
        KvCache*     self;
        size_t       gslot;
        uint32_t     kd, vd, gqa;
        float        inv_sq;
        const float* q_heads;
        const float* k_heads;
        const float* v_heads;
        const float* alpha_per_head;
        const float* beta_per_head;
        float        default_decay;
        const float* z_gate;
        const float* ssm_norm_f32;
        bool         l2_norm_q;
        float*       attn_out;
#if defined(__x86_64__) || defined(_M_X64)
        bool         use_avx2;
#endif
    } kctx{this, gslot, kd, vd, gqa, inv_sq, q_heads, k_heads, v_heads,
           alpha_per_head, beta_per_head, default_decay, z_gate, ssm_norm_f32,
           l2_norm_q, attn_out
#if defined(__x86_64__) || defined(_M_X64)
           , use_avx2
#endif
    };

    auto run_khead = [](uint32_t kh, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<GdnKhCtx*>(raw);
        float k_hat[kMaxHeadDim];
        float v_pred[kMaxHeadDim];
        float q_hat[kMaxHeadDim];

        float* S       = c->self->gdn_state_ + (c->gslot * c->self->hp_.n_kv_heads + kh) * c->kd * c->vd;
        const float* k = c->k_heads + static_cast<size_t>(kh) * c->kd;
        const float* v = c->v_heads + static_cast<size_t>(kh) * c->vd;

        const float alpha = c->alpha_per_head ? c->alpha_per_head[kh] : c->default_decay;
        const float beta  = c->beta_per_head  ? c->beta_per_head[kh]  : 1.0f;

        float kn2 = 0.0f;
        for (uint32_t i = 0; i < c->kd; ++i) kn2 += k[i] * k[i];
        const float inv_kn = 1.0f / std::sqrt(kn2 + 1e-6f);
        for (uint32_t i = 0; i < c->kd; ++i) k_hat[i] = k[i] * inv_kn;

        std::memset(v_pred, 0, c->vd * sizeof(float));
#if defined(__x86_64__) || defined(_M_X64)
        if (c->use_avx2) {
            gdn_decay_pred_avx2(S, v_pred, k_hat, alpha, c->kd, c->vd);
        } else
#elif defined(__aarch64__) || defined(_M_ARM64)
        {
            gdn_decay_pred_neon(S, v_pred, k_hat, alpha, c->kd, c->vd);
        }
        if (false)
#endif
        {
            for (uint32_t r = 0; r < c->kd; ++r) {
                const float kr = k_hat[r];
                float* sr      = S + static_cast<size_t>(r) * c->vd;
                for (uint32_t col = 0; col < c->vd; ++col) {
                    sr[col] *= alpha;
                    v_pred[col] += sr[col] * kr;
                }
            }
        }

        for (uint32_t r = 0; r < c->kd; ++r) {
            const float b_kr = beta * k_hat[r];
            float* sr        = S + static_cast<size_t>(r) * c->vd;
            for (uint32_t col = 0; col < c->vd; ++col) {
                sr[col] += b_kr * (v[col] - v_pred[col]);
            }
        }

        for (uint32_t g = 0; g < c->gqa; ++g) {
            const uint32_t h  = kh * c->gqa + g;
            const float*   qh = c->q_heads + static_cast<size_t>(h) * c->kd;
            float*         oh = c->attn_out + static_cast<size_t>(h) * c->vd;

            if (c->l2_norm_q) {
                float qn2 = 0.0f;
                for (uint32_t i = 0; i < c->kd; ++i) qn2 += qh[i] * qh[i];
                const float sc = c->inv_sq / std::sqrt(qn2 + 1e-6f);
                for (uint32_t i = 0; i < c->kd; ++i) q_hat[i] = qh[i] * sc;
            } else {
                std::memcpy(q_hat, qh, c->kd * sizeof(float));
            }

            std::memset(oh, 0, c->vd * sizeof(float));
            for (uint32_t r = 0; r < c->kd; ++r) {
                const float qr  = q_hat[r];
                const float* sr = S + static_cast<size_t>(r) * c->vd;
                for (uint32_t col = 0; col < c->vd; ++col) {
                    oh[col] += sr[col] * qr;
                }
            }

            if (c->ssm_norm_f32) {
                float ss = 0.0f;
                for (uint32_t col = 0; col < c->vd; ++col) ss += oh[col] * oh[col];
                const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(c->vd) + c->self->hp_.rms_eps);
                for (uint32_t col = 0; col < c->vd; ++col) oh[col] = oh[col] * inv_rms * c->ssm_norm_f32[col];
            }
            if (c->z_gate) {
                const float* zh = c->z_gate + static_cast<size_t>(h) * c->vd;
                for (uint32_t col = 0; col < c->vd; ++col) {
                    const float z = zh[col];
                    oh[col] *= z / (1.0f + std::exp(-z));
                }
            }
        }
    };

    if (pool && hp_.n_kv_heads > 1) {
        pool->parallel_for_tiles(hp_.n_kv_heads, run_khead, &kctx);
    } else {
        for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) run_khead(kh, 0, &kctx);
    }
}

} // namespace moksha
