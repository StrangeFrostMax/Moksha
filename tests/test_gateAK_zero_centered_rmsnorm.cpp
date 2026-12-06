// ============================================================================
// Gate AK -- zero-centered RMSNorm (Qwen3.8-Next) is applied, and can be
//             believed.
//
// WHAT THIS IS
//   Qwen3.8-Next stores RMSNorm weights as a RESIDUAL, so the effective gain is
//   (1 + w) rather than w (arXiv:2608.30320 Sec. 2.1.1: "Following Qwen3-Next,
//   we adopt zero-centered RMSNorm ... The same formulation is consistently
//   applied to all other RMSNorm layers used throughout the model").
//
//   Feeding a (1 + w) checkpoint through plain-w RMSNorm does not crash and does
//   not produce garbage. It produces a smooth, plausible, wrong model -- the same
//   failure class as the Falcon-H1 attn_norm gain, which cost this project
//   several sessions. So the flag must be asserted in both directions.
//
// THE CONTRACT
//   AK1  The zc kernel really computes (1 + w): for a weight of all zeros it is a
//        pure unit gain, and for a known vector it equals the reference formula
//        elementwise. A twin that silently copied the non-zc arithmetic fails here
//        because w = 0 would give an all-zero output instead of x * inv_rms.
//   AK2  The zc and non-zc kernels DIFFER on a non-zero weight. If they agree, the
//        flag is decorative -- which is exactly the failure this gate exists for.
//   AK3  Every dispatch table that will ever be selected on this machine fills
//        rmsnorm_zc. A null pointer is refused by the engine, but a null here
//        would mean the scalar fallback was the only thing keeping it alive.
//   AK4  qwen3_8_flash parses with zero_centered_rmsnorm set, and a non-Qwen
//        architecture parses with it clear. Both directions, or the flag is
//        "always on" or "always off" and neither is support.
//   AK5  The kernels are consistent WITH EACH OTHER across backends: the scalar
//        zc and the selected-optimal zc agree to fp tolerance on the same input.
//        A NEON/AVX2 twin that forgot the +1 passes a scalar-only test.
//
// WHAT THIS GATE DOES NOT PROVE
//   It cannot prove a real Qwen3.8 checkpoint is correct -- that needs a real
//   checkpoint diffed against llama.cpp, which this repo does not have. It proves
//   the mechanism and the selection, not the numbers of any shipped model.
// ============================================================================
#include "include/moksha.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"
#include "tests/synthetic_gguf.h"

static int g_checks = 0;
static int g_fail = 0;

static void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    } else {
        std::printf("  [ ok ] %s\n", what);
    }
}

// Independent reference for (1 + w) RMSNorm, written from the formula rather than
// copied from the kernel, so a bug in the kernel is not reproduced here.
static void ref_rmsnorm(const float* x, const float* w, size_t d, float eps,
                        bool zc, std::vector<float>& out, float* eff_gain_out) {
    double ss = 0.0;
    for (size_t i = 0; i < d; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = 1.0f / float(std::sqrt(ss / double(d) + double(eps)));
    out.resize(d);
    for (size_t i = 0; i < d; ++i) {
        const float g = w ? (zc ? (1.0f + w[i]) : w[i]) : 1.0f;
        out[i] = x[i] * inv * g;
    }
    if (eff_gain_out && w) *eff_gain_out = zc ? (1.0f + w[0]) : w[0];
}

static bool close_vec(const std::vector<float>& a, const std::vector<float>& b, float tol) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(a[i] - b[i]) > tol) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    std::printf("Gate AK -- zero-centered RMSNorm (Qwen3.8-Next)\n");

    const size_t d = 64;
    const float eps = 1e-6f;
    std::vector<float> x(d), w(d);
    for (size_t i = 0; i < d; ++i) {
        x[i] = std::sin(0.3f * float(i)) * 2.0f + 0.1f * float(i);
        w[i] = 0.05f * float(int(i) % 7 - 3);   // small residuals around zero
    }

    const moksha::KernelTable& opt = moksha::get_optimal_kernels();
    const moksha::KernelTable& sc  = moksha::get_scalar_kernels();

    // ------------------------------------------------------------------ AK1 --
    {
        // w = 0 must be a unit gain under zc, and an ANNIHILATION under non-zc.
        std::vector<float> zero(d, 0.0f), got(d), want;
        sc.rmsnorm(&got[0], &x[0], &zero[0], d, eps);
        bool all_zero = true;
        for (size_t i = 0; i < d; ++i) if (std::fabs(got[i]) > 1e-6f) all_zero = false;
        check(all_zero, "AK1 plain RMSNorm with w = 0 annihilates (gain is w)");

        sc.rmsnorm_zc(&got[0], &x[0], &zero[0], d, eps);
        ref_rmsnorm(&x[0], &zero[0], d, eps, /*zc=*/true, want, nullptr);
        check(close_vec(got, want, 1e-5f),
              "AK1 zc RMSNorm with w = 0 is a unit gain (x * inv_rms), not zero");

        // A real weight vector: exact match against the independent formula.
        sc.rmsnorm_zc(&got[0], &x[0], &w[0], d, eps);
        ref_rmsnorm(&x[0], &w[0], d, eps, /*zc=*/true, want, nullptr);
        check(close_vec(got, want, 1e-5f), "AK1 zc RMSNorm matches (1 + w) reference exactly");
    }

    // ------------------------------------------------------------------ AK2 --
    {
        // The two must DIFFER. If they agree the flag is decorative.
        std::vector<float> a(d), b(d);
        sc.rmsnorm(&a[0], &x[0], &w[0], d, eps);
        sc.rmsnorm_zc(&b[0], &x[0], &w[0], d, eps);
        float max_diff = 0.0f;
        for (size_t i = 0; i < d; ++i) {
            max_diff = std::fmax(max_diff, std::fabs(a[i] - b[i]));
        }
        check(max_diff > 1e-3f,
              "AK2 zc and plain RMSNorm produce DIFFERENT output on a residual weight");
    }

    // ------------------------------------------------------------------ AK3 --
    {
        check(sc.rmsnorm_zc  != nullptr, "AK3 scalar table fills rmsnorm_zc");
        check(opt.rmsnorm_zc != nullptr,
              "AK3 the selected-optimal table fills rmsnorm_zc (no silent scalar-only path)");
        check(opt.rmsnorm != nullptr, "AK3 the selected-optimal table fills rmsnorm");
    }

    // ------------------------------------------------------------------ AK5 --
    // Cross-backend consistency. This is the check a NEON/AVX2 twin that forgot
    // the +1 would fail, and a scalar-only test would not.
    {
        std::vector<float> a(d), b(d);
        sc.rmsnorm_zc(&a[0], &x[0], &w[0], d, eps);
        opt.rmsnorm_zc(&b[0], &x[0], &w[0], d, eps);
        float max_diff = 0.0f;
        for (size_t i = 0; i < d; ++i) max_diff = std::fmax(max_diff, std::fabs(a[i] - b[i]));
        // fp32 accumulation order differs between scalar and SIMD; 1e-4 is generous
        // relative to the ~1e-3 signal that a missing +1 produces.
        check(max_diff < 1e-4f,
              "AK5 every backend's zc kernel agrees with the scalar zc (same +1)");

        // And the same for the plain kernel, so a broken twin is not attributed to zc.
        sc.rmsnorm(&a[0], &x[0], &w[0], d, eps);
        opt.rmsnorm(&b[0], &x[0], &w[0], d, eps);
        max_diff = 0.0f;
        for (size_t i = 0; i < d; ++i) max_diff = std::fmax(max_diff, std::fabs(a[i] - b[i]));
        check(max_diff < 1e-4f, "AK5 every backend's plain kernel agrees with the scalar plain");
    }

    // ------------------------------------------------------------------ AK4 --
    // Selection, both directions.
    {
        auto parse = [](const char* arch) -> bool {
            moksha::test::SynthModelSpec s{};
            s.arch       = arch;
            s.n_layers   = 2;
            s.d_model    = 128;
            s.n_heads    = 4;
            s.n_kv_heads = 2;
            s.n_ff       = 256;
            s.n_experts  = 0;
            s.n_experts_used = 0;
            s.n_shared_experts = 0;
            const std::string path =
                moksha::test::temp_file_path((std::string("gateAK_") + arch + ".gguf").c_str());
            if (!moksha::test::write_synthetic_model_gguf(path.c_str(), s)) return false;
            moksha::GgufReader r;
            if (!r.open(path.c_str(), false, true)) return false;
            moksha::ModelHParams hp{};
            const bool ok = moksha::parse_model_hparams(r, &hp);
            r.close();
            if (!ok) return false;
            return hp.zero_centered_rmsnorm;
        };
        check(parse("qwen3_8_flash"), "AK4 qwen3_8_flash selects zero-centered RMSNorm");
        check(!parse("qwen3"), "AK4 qwen3 does NOT select zero-centered RMSNorm "
                               "(a flag that is always on is not support)");
    }

    std::printf("\nGate AK: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
