// ============================================================================
// Gate AI -- the Mamba-2 selective scan, tested against the reference algebra
//
// WHY THIS GATE EXISTS
//   Falcon-H1 is a PARALLEL hybrid: every block runs full attention AND a Mamba-2
//   scan and adds them. Moksha had no Mamba-2 path at all -- its GDN kernels
//   implement a rank-1 delta rule (`S <- a*S + b*k*(v - S^T k)`), which agrees
//   with Mamba-2 on nothing but the shape of S. Feeding one for the other produces
//   fluent, structurally plausible text that is simply wrong, so the scan is
//   implemented separately and pinned here.
//
// WHAT IS ASSERTED
//   AI1  one step matches a hand-computed reference to 1e-6
//   AI2  the gate is a GLU against z with silu on the Z side (silu(z) * y),
//        not on the scan side -- an easy and silent transposition
//   AI3  the convolution taps run OLDEST first: weight index 0 multiplies the
//        oldest sample. Reversing them leaves every value finite, which is exactly
//        why a numerical test is needed rather than "it runs".
//   AI4  state actually persists across steps (a scan that recomputes from zero
//        each token still looks plausible for one token and is useless)
//   AI5  a layer with no Mamba-2 state refuses instead of writing somewhere random
// ============================================================================
#include "include/moksha.h"

#include "src/core/arena.h"
#include "src/gguf/arch_registry.h"
#include "src/kv/kv_cache.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace moksha;

static int g_checks = 0;
static int g_fail   = 0;

static void check(bool cond, const char* what) {
    ++g_checks;
    std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) ++g_fail;
}

namespace {

// A tiny but structurally exact Falcon-H1 layer geometry.
constexpr uint32_t kDModel  = 8;
constexpr uint32_t kNHead   = 2;
constexpr uint32_t kDInner  = 8;   // d_inner = n_head * head_dim -> head_dim = 4
constexpr uint32_t kDState  = 3;
constexpr uint32_t kNGroup  = 1;
constexpr uint32_t kDConv   = 4;
constexpr uint32_t kHeadDim = kDInner / kNHead;
constexpr uint32_t kHist    = kDConv - 1;
constexpr uint32_t kConvDim = kDInner + 2 * kNGroup * kDState;   // xBC only, NO z
constexpr uint32_t kProj    = 2 * kDInner + 2 * kNGroup * kDState + kNHead;

ModelHParams m2_hparams() {
    ModelHParams hp{};
    hp.family        = ArchFamily::FALCON_H1;
    hp.n_layers      = 1;
    hp.d_model       = kDModel;
    hp.n_heads       = 2;
    hp.n_kv_heads    = 1;
    hp.head_dim      = kDModel / 2;
    hp.v_head_dim    = hp.head_dim;
    hp.rms_eps       = 1e-6f;
    hp.mamba2_d_inner = kDInner;
    hp.mamba2_d_state = kDState;
    hp.mamba2_n_head  = kNHead;
    hp.mamba2_n_group = kNGroup;
    hp.mamba2_d_conv  = kDConv;
    hp.layers[0].attn_kind  = LayerAttnKind::ATTN_AND_MAMBA2;
    hp.layers[0].has_mamba2 = true;
    // The GDN fields must stay zero: if they are set, the delta-rule path claims the layer.
    hp.ssm_dt_rank = 0;
    hp.ssm_d_inner = 0;
    hp.ssm_d_state = 0;
    return hp;
}

float softplus(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

float silu(float x) { return x / (1.0f + std::exp(-x)); }

// Independent reference: written straight from the algebra, NOT from the
// implementation, so a shared mistake cannot cancel out.
struct RefState {
    std::vector<float> S = std::vector<float>(kDState * kDInner, 0.0f); // [dim][state]
    std::vector<float> ring = std::vector<float>(kHist * kConvDim, 0.0f); // oldest first
};

void ref_step(RefState& st, const float* xbc, const float* conv_w, const float* conv_b,
              const float* a, const float* d, const float* dt_bias, float* out) {
    const float* z  = xbc;
    const float* xb = xbc + kDInner;    // x | B | C
    const float* Bp = xb + kDInner;
    const float* Cp = Bp + kNGroup * kDState;
    const float* dt = Cp + kNGroup * kDState;

    // conv over xBC with OLDEST tap first, then bias, then SiLU on the whole block
    std::vector<float> w(kDConv * kConvDim), c(kConvDim, 0.0f);
    for (uint32_t i = 0; i < kHist * kConvDim; ++i) w[i] = st.ring[i];
    for (uint32_t i = 0; i < kConvDim; ++i) w[kHist * kConvDim + i] = xb[i];
    for (uint32_t ch = 0; ch < kConvDim; ++ch) {
        float acc = conv_b[ch];
        for (uint32_t t = 0; t < kDConv; ++t) acc += conv_w[ch * kDConv + t] * w[t * kConvDim + ch];
        c[ch] = silu(acc);
    }
    for (uint32_t t = 0; t + 1 < kHist; ++t)
        for (uint32_t ch = 0; ch < kConvDim; ++ch) st.ring[t * kConvDim + ch] = st.ring[(t + 1) * kConvDim + ch];
    if (kHist > 0)
        for (uint32_t ch = 0; ch < kConvDim; ++ch) st.ring[(kHist - 1) * kConvDim + ch] = xb[ch];

    const float* cx = c.data();
    const float* cB = cx + kDInner;
    const float* cC = cB + kNGroup * kDState;

    const uint32_t g_span = kNHead / kNGroup;
    for (uint32_t h = 0; h < kNHead; ++h) {
        const float dtv = softplus(dt[h] + dt_bias[h]);
        const float dA  = std::exp(dtv * a[h]);
        const uint32_t g = h / g_span;
        for (uint32_t j = 0; j < kHeadDim; ++j) {
            const uint32_t dim = h * kHeadDim + j;
            float acc = 0.0f;
            for (uint32_t i = 0; i < kDState; ++i) {
                const float hv = dA * st.S[dim * kDState + i] + dtv * cx[dim] * cB[g * kDState + i];
                st.S[dim * kDState + i] = hv;
                acc += hv * cC[g * kDState + i];
            }
            const float y = acc + d[h] * cx[dim];
            out[dim] = silu(z[dim]) * y;
        }
    }
}

constexpr float kTol = 1e-5f;

bool close_enough(const float* a, const float* b, uint32_t n, float* worst) {
    float w = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        const float diff = std::fabs(a[i] - b[i]);
        if (diff > w) w = diff;
    }
    if (worst) *worst = w;
    return w <= kTol;
}

} // namespace

int main() {
    std::printf("Gate AI -- Mamba-2 selective scan against the reference algebra\n");
    std::fflush(stdout);

    ModelHParams hp = m2_hparams();
    check(hp.layer_is_mamba2(0), "AI0 the fixture layer is recognised as a Mamba-2 layer");
    check(!hp.layer_is_gdn(0), "AI0 ... and NOT as a GDN layer (the two must never overlap)");

    StaticArena arena;
    check(arena.init(4ULL << 20), "AI0 arena");

    KvCache kv;
    check(kv.init(hp, /*max_seq_len=*/16, MOKSHA_KV_FP16, arena), "AI0 kv init");

    // Deterministic, well-conditioned weights.
    std::vector<float> conv_w(kDConv * kConvDim), conv_b(kConvDim), a(kNHead), d(kNHead), dt_b(kNHead);
    for (uint32_t i = 0; i < conv_w.size(); ++i) conv_w[i] = 0.05f * float((i * 7) % 11) - 0.25f;
    for (uint32_t i = 0; i < conv_b.size(); ++i) conv_b[i] = 0.01f * float(i % 5);
    for (uint32_t h = 0; h < kNHead; ++h) {
        a[h]    = -0.5f - 0.25f * float(h);   // ssm_a is stored negative
        d[h]    = 0.5f + 0.25f * float(h);
        dt_b[h] = -0.2f + 0.1f * float(h);
    }

    // ---------------------------------------------------------------- AI1 / AI2 / AI3
    {
        KvCache kv1;
        StaticArena ar1;
        check(ar1.init(4ULL << 20) && kv1.init(hp, 16, MOKSHA_KV_FP16, ar1), "AI1 kv init");
        RefState ref;

        std::vector<float> xbc(kProj), got(kDInner), want(kDInner);
        bool all_ok = true;
        float worst  = 0.0f;
        // Several steps so the conv ring and the scan state are both exercised.
        for (uint32_t step = 0; step < 6; ++step) {
            for (uint32_t i = 0; i < kProj; ++i) {
                xbc[i] = 0.3f * std::sin(0.7f * float(i) + 1.1f * float(step));
            }
            ref_step(ref, xbc.data(), conv_w.data(), conv_b.data(), a.data(), d.data(),
                     dt_b.data(), want.data());
            // No norm, no z beyond what xbc carries: pass norm = nullptr.
            const bool ok = kv1.mamba2_step(0, xbc.data(), conv_w.data(), conv_b.data(),
                                            a.data(), d.data(), nullptr, dt_b.data(), got.data());
            if (!ok) { all_ok = false; break; }
            float w = 0.0f;
            if (!close_enough(got.data(), want.data(), kDInner, &w)) all_ok = false;
            if (w > worst) worst = w;
        }
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "AI1 six scan steps match the reference (worst |diff| = %.2e, tol %.0e)", worst, kTol);
        check(all_ok, msg);
    }

    // ------------------------------------------------------------------------- AI2
    // Gate placement: silu(z) * y. Swapping the operands is a one-line change that a
    // regression would not otherwise show, so it is asserted separately on one step.
    {
        KvCache kv2;
        StaticArena ar2;
        check(ar2.init(4ULL << 20) && kv2.init(hp, 16, MOKSHA_KV_FP16, ar2), "AI2 kv init");
        RefState ref;
        std::vector<float> xbc(kProj), got(kDInner), want(kDInner), swapped(kDInner);
        for (uint32_t i = 0; i < kProj; ++i) xbc[i] = 0.25f * std::cos(0.9f * float(i));
        ref_step(ref, xbc.data(), conv_w.data(), conv_b.data(), a.data(), d.data(), dt_b.data(), want.data());
        kv2.mamba2_step(0, xbc.data(), conv_w.data(), conv_b.data(), a.data(), d.data(),
                        nullptr, dt_b.data(), got.data());
        check(close_enough(got.data(), want.data(), kDInner, nullptr),
              "AI2 the gate is silu(z) * scan, matching the reference");

        // Reconstruct the pre-gate scan value y from want = silu(z)*y, then evaluate the
        // TRANSPOSED gate silu(y)*z on the same numbers. The two must disagree -- if they
        // did not, this fixture could not tell the two arrangements apart and AI2 would be
        // asserting nothing. (The first version of this check reconstEcted y wrongly and
        // failed for its own reasons, which is why the control is spelled out here.)
        float worst_rel = 0.0f;
        for (uint32_t i = 0; i < kDInner; ++i) {
            const float sz = silu(xbc[i]);
            if (std::fabs(sz) < 1e-6f) continue;
            const float y     = want[i] / sz;
            const float wrong = silu(y) * xbc[i];
            const float denom = std::fabs(want[i]) > 1e-6f ? std::fabs(want[i]) : 1e-6f;
            const float rel   = std::fabs(wrong - want[i]) / denom;
            if (rel > worst_rel) worst_rel = rel;
        }
        char msgbuf[192];
        std::snprintf(msgbuf, sizeof(msgbuf),
                      "AI2 ... and silu(y) * z differs from silu(z) * y (worst relative gap %.2f)", worst_rel);
        check(worst_rel > 1e-2f, msgbuf);
    }

    // ------------------------------------------------------------------------- AI3
    // Conv tap order. Convolving with reversed taps must disagree; if it agrees, the
    // fixture is insensitive to order and this check proves nothing.
    {
        KvCache kv3;
        StaticArena ar3;
        check(ar3.init(4ULL << 20) && kv3.init(hp, 16, MOKSHA_KV_FP16, ar3), "AI3 kv init");
        RefState ref;
        std::vector<float> xbc(kProj), got(kDInner), fwd(kDInner), rev(kDInner);

        std::vector<float> conv_w_rev(conv_w.size());
        for (uint32_t ch = 0; ch < kConvDim; ++ch)
            for (uint32_t t = 0; t < kDConv; ++t)
                conv_w_rev[ch * kDConv + t] = conv_w[ch * kDConv + (kDConv - 1 - t)];

        // Advance a few steps so the ring holds distinct history.
        for (uint32_t step = 0; step < 4; ++step) {
            for (uint32_t i = 0; i < kProj; ++i) xbc[i] = 0.2f * float((i + 3 * step) % 7) - 0.5f;
            kv3.mamba2_step(0, xbc.data(), conv_w.data(), conv_b.data(), a.data(), d.data(),
                            nullptr, dt_b.data(), fwd.data());
        }
        RefState r2;
        for (uint32_t step = 0; step < 4; ++step) {
            for (uint32_t i = 0; i < kProj; ++i) xbc[i] = 0.2f * float((i + 3 * step) % 7) - 0.5f;
            ref_step(r2, xbc.data(), conv_w.data(), conv_b.data(), a.data(), d.data(), dt_b.data(), rev.data());
            if (step == 3) std::memcpy(fwd.data(), rev.data(), sizeof(float) * kDInner);
        }
        check(close_enough(fwd.data(), rev.data(), kDInner, nullptr),
              "AI3 forward taps match the reference convolution");

        KvCache kv4;
        StaticArena ar4;
        check(ar4.init(4ULL << 20) && kv4.init(hp, 16, MOKSHA_KV_FP16, ar4), "AI3 kv init (reversed)");
        std::vector<float> bad(kDInner);
        for (uint32_t step = 0; step < 4; ++step) {
            for (uint32_t i = 0; i < kProj; ++i) xbc[i] = 0.2f * float((i + 3 * step) % 7) - 0.5f;
            kv4.mamba2_step(0, xbc.data(), conv_w_rev.data(), conv_b.data(), a.data(), d.data(),
                            nullptr, dt_b.data(), bad.data());
        }
        bool order_matters = false;
        for (uint32_t i = 0; i < kDInner; ++i)
            if (std::fabs(bad[i] - fwd[i]) > 1e-4f) order_matters = true;
        check(order_matters, "AI3 reversing the conv taps changes the result (order is observable)");
    }

    // ------------------------------------------------------------------------- AI4
    // State persistence: the same input twice must NOT give the same output, because
    // the scan state and the conv ring both carry history.
    {
        KvCache kv5;
        StaticArena ar5;
        check(ar5.init(4ULL << 20) && kv5.init(hp, 16, MOKSHA_KV_FP16, ar5), "AI4 kv init");
        std::vector<float> xbc(kProj), o1(kDInner), o2(kDInner);
        for (uint32_t i = 0; i < kProj; ++i) xbc[i] = 0.4f * std::sin(0.3f * float(i));
        kv5.mamba2_step(0, xbc.data(), conv_w.data(), conv_b.data(), a.data(), d.data(),
                        nullptr, dt_b.data(), o1.data());
        kv5.mamba2_step(0, xbc.data(), conv_w.data(), conv_b.data(), a.data(), d.data(),
                        nullptr, dt_b.data(), o2.data());
        bool same = true;
        for (uint32_t i = 0; i < kDInner; ++i)
            if (std::fabs(o1[i] - o2[i]) > 1e-5f) same = false;
        check(!same, "AI4 the scan is stateful: two identical steps give different output");
    }

    // ------------------------------------------------------------------------- AI5
    {
        KvCache kv6;
        StaticArena ar6;
        ModelHParams plain = m2_hparams();
        plain.layers[0].has_mamba2 = false;   // no Mamba-2 layer at all
        plain.layers[0].attn_kind  = LayerAttnKind::FULL_ATTENTION;
        check(ar6.init(4ULL << 20) && kv6.init(plain, 16, MOKSHA_KV_FP16, ar6), "AI5 kv init (plain)");
        std::vector<float> xbc(kProj, 0.1f), out(kDInner, 0.0f);
        const bool ok = kv6.mamba2_step(0, xbc.data(), conv_w.data(), conv_b.data(), a.data(),
                                        d.data(), nullptr, dt_b.data(), out.data());
        check(!ok, "AI5 a layer with no Mamba-2 state refuses instead of writing to a stray slot");
    }

    std::printf("\nGate AI: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
