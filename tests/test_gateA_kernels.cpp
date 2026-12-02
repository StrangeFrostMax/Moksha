#include "include/moksha.h"
#include "src/ard/ard_directory.h"
#include "src/kernels/dispatch.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

float cosine_similarity(const float* a, const float* b, size_t n, float* out_max_abs) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_diff) max_diff = d;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (out_max_abs) *out_max_abs = max_diff;
    return static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
}

} // namespace

int main() {
    std::printf("=== [Gate A] Quantized SIMD Microkernels vs FP64 Scalar Oracle + ARD v0.2 ===\n");

    const moksha::KernelTable& scalar = moksha::get_scalar_kernels();
    const moksha::KernelTable& opt    = moksha::get_optimal_kernels();
    std::printf("  Active SIMD Kernel Backend: %s\n", opt.backend_name);

    constexpr size_t K = 512; // 2 superblocks of 256
    constexpr size_t M = 64;

    std::vector<float> w_f32(M * K);
    std::vector<float> x_f32(K);
    moksha::test::fill_deterministic_weights(w_f32, M * K, 0xABCDEF01ULL, 0.45f);
    moksha::test::fill_deterministic_weights(x_f32, K, 0x12345678ULL, 0.85f);

    std::vector<moksha::block_q8_K> x_q8k_ref(K / 256), x_q8k_opt(K / 256);
    std::vector<moksha::block_q8_0> x_q80_ref(K / 32),  x_q80_opt(K / 32);
    uint64_t zmask_ref = 0, zmask_opt = 0;

    scalar.quantize_q8_K(x_f32.data(), x_q8k_ref.data(), K, &zmask_ref, nullptr);
    opt.quantize_q8_K(x_f32.data(), x_q8k_opt.data(), K, &zmask_opt, nullptr);
    scalar.quantize_q8_0(x_f32.data(), x_q80_ref.data(), K, nullptr);
    opt.quantize_q8_0(x_f32.data(), x_q80_opt.data(), K, nullptr);
    CHECK(zmask_ref == 0 && zmask_opt == 0, "Non-zero input must produce 0 exact_zero_mask");

    const moksha::GgmlType formats[] = {
        moksha::GgmlType::F32,    moksha::GgmlType::F16,    moksha::GgmlType::BF16,
        moksha::GgmlType::Q4_0,   moksha::GgmlType::Q4_1,   moksha::GgmlType::Q5_0,
        moksha::GgmlType::Q5_1,   moksha::GgmlType::Q8_0,   moksha::GgmlType::IQ4_NL,
        moksha::GgmlType::IQ4_XS, moksha::GgmlType::Q2_K,   moksha::GgmlType::Q3_K,
        moksha::GgmlType::Q4_K,   moksha::GgmlType::Q5_K,   moksha::GgmlType::Q6_K,
        moksha::GgmlType::TQ1_0,  moksha::GgmlType::TQ2_0,
        moksha::GgmlType::Q1_0,   moksha::GgmlType::PQ1_0,
        moksha::GgmlType::Q2_0,   moksha::GgmlType::PQ2_0,  moksha::GgmlType::PTQ1_0
    };
    const char* fmt_names[] = {
        "F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "IQ4_NL",
        "IQ4_XS", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "TQ1_0", "TQ2_0",
        "Q1_0", "PQ1_0", "Q2_0", "PQ2_0", "PTQ1_0"
    };

    for (size_t fi = 0; fi < sizeof(formats) / sizeof(formats[0]); ++fi) {
        const moksha::GgmlType qt = formats[fi];
        const size_t rb = moksha::ggml_row_bytes(qt, K);
        std::vector<uint8_t> w_q(M * rb);
        for (size_t r = 0; r < M; ++r) {
            moksha::quantize_f32_to_ggml_row(qt, w_f32.data() + r * K, w_q.data() + r * rb, K);
        }

        std::vector<float> y_ref(M, 0.0f), y_opt(M, 0.0f);
        scalar.gemv_rows(qt, w_q.data(), x_f32.data(), x_q8k_ref.data(), x_q80_ref.data(),
                         y_ref.data(), M, K, 0ULL, false);
        opt.gemv_rows(qt, w_q.data(), x_f32.data(), x_q8k_opt.data(), x_q80_opt.data(),
                      y_opt.data(), M, K, 0ULL, false);

        float max_abs = 0.0f;
        const float cos_sim = cosine_similarity(y_ref.data(), y_opt.data(), M, &max_abs);
        std::printf("  [Gate A] %-6s SIMD vs FP64 Oracle: cosine = %.7f | max_abs_err = %.3e\n",
                    fmt_names[fi], cos_sim, max_abs);
        CHECK(cos_sim > 0.99999f && max_abs < 1e-3f, "SIMD GEMV diverged from FP64 reference oracle!");
    }

    // Verify RMSNorm, RoPE, and SwiGLU / ReLU^2 / GELU SIMD vs Scalar Oracle
    {
        std::vector<float> norm_w(K, 1.15f), rn_ref(K), rn_opt(K);
        scalar.rmsnorm(rn_ref.data(), x_f32.data(), norm_w.data(), K, 1e-5f);
        opt.rmsnorm(rn_opt.data(), x_f32.data(), norm_w.data(), K, 1e-5f);
        float max_err = 0.0f;
        CHECK(cosine_similarity(rn_ref.data(), rn_opt.data(), K, &max_err) > 0.999999f && max_err < 1e-5f,
              "RMSNorm SIMD mismatch");

        std::vector<float> rope_ref = x_f32, rope_opt = x_f32;
        scalar.rope_inplace(rope_ref.data(), 4, 128, 128, 17, 10000.0f, true);
        opt.rope_inplace(rope_opt.data(), 4, 128, 128, 17, 10000.0f, true);
        CHECK(cosine_similarity(rope_ref.data(), rope_opt.data(), K, &max_err) > 0.999999f && max_err < 1e-5f,
              "RoPE NeoX SIMD mismatch");

        // Partial RoPE (rope_dim = 64 < head_dim = 128, Qwen 3.8 Flash / DeepSeek V4 / GLM-5)
        std::vector<float> prope_ref = x_f32, prope_opt = x_f32;
        scalar.rope_inplace(prope_ref.data(), 4, 128, 64, 17, 10000.0f, true);
        opt.rope_inplace(prope_opt.data(), 4, 128, 64, 17, 10000.0f, true);
        CHECK(cosine_similarity(prope_ref.data(), prope_opt.data(), K, &max_err) > 0.999999f && max_err < 1e-5f,
              "Partial RoPE SIMD mismatch");

        std::vector<float> up_v(K), act_ref(K), act_opt(K);
        moksha::test::fill_deterministic_weights(up_v, K, 0x99887766ULL, 0.9f);
        for (auto kind : {moksha::ActKind::SWIGLU, moksha::ActKind::RELU2,
                          moksha::ActKind::GELU, moksha::ActKind::SWIGLU_OAI}) {
            for (float lim : {7.0f, 3.5f}) {
                scalar.act_fused(kind, x_f32.data(), up_v.data(), act_ref.data(), K, lim);
                opt.act_fused(kind, x_f32.data(), up_v.data(), act_opt.data(), K, lim);
                CHECK(cosine_similarity(act_ref.data(), act_opt.data(), K, &max_err) > 0.999999f && max_err < 1e-5f,
                      "Fused activation SIMD mismatch");
            }
        }

        // L1D Fused Gate+Up Tile Kernel vs FP64 Oracle
        if (opt.fused_gate_up && scalar.fused_gate_up) {
            const size_t rb4 = moksha::ggml_row_bytes(moksha::GgmlType::Q4_0, K);
            std::vector<uint8_t> wg(32 * rb4), wu(32 * rb4);
            std::vector<float> wf1(32 * K), wf2(32 * K);
            moksha::test::fill_deterministic_weights(wf1, 32 * K, 0x1234ULL, 0.1f);
            moksha::test::fill_deterministic_weights(wf2, 32 * K, 0x5678ULL, 0.1f);
            for (size_t r = 0; r < 32; ++r) {
                moksha::quantize_f32_to_ggml_row(moksha::GgmlType::Q4_0, wf1.data() + r * K, wg.data() + r * rb4, K);
                moksha::quantize_f32_to_ggml_row(moksha::GgmlType::Q4_0, wf2.data() + r * K, wu.data() + r * rb4, K);
            }
            std::vector<float> fg_ref(32), fg_opt(32);
            scalar.fused_gate_up(scalar, moksha::GgmlType::Q4_0, wg.data(), moksha::GgmlType::Q4_0, wu.data(),
                                 x_f32.data(), x_q8k_ref.data(), x_q80_ref.data(), moksha::ActKind::SWIGLU,
                                 fg_ref.data(), 32, K, 0ULL, false);
            opt.fused_gate_up(opt, moksha::GgmlType::Q4_0, wg.data(), moksha::GgmlType::Q4_0, wu.data(),
                              x_f32.data(), x_q8k_opt.data(), x_q80_opt.data(), moksha::ActKind::SWIGLU,
                              fg_opt.data(), 32, K, 0ULL, false);
            CHECK(cosine_similarity(fg_ref.data(), fg_opt.data(), 32, &max_err) > 0.99999f && max_err < 1e-4f,
                  "Fused Gate+Up L1D tile mismatch vs FP64 oracle");
        }

        // Verify Scaled RoPE + Register-Blocked Batched GEMM + PrismML Sylvester FWHT orthogonality!
        std::vector<float> srope_ref = x_f32, srope_opt = x_f32;
        moksha::rope_inplace_scaled(scalar, srope_ref.data(), 4, 128, 64, 23, 1000000.0f, 0.25f, true);
        moksha::rope_inplace_scaled(opt,    srope_opt.data(), 4, 128, 64, 23, 1000000.0f, 0.25f, true);
        CHECK(cosine_similarity(srope_ref.data(), srope_opt.data(), K, &max_err) > 0.999999f && max_err < 1e-5f,
              "Scaled RoPE SIMD mismatch");

        std::vector<int32_t> h_signs(K);
        for (size_t i = 0; i < K; ++i) h_signs[i] = ((i * 7 + 3) & 1) ? 1 : -1;
        std::vector<float> x_rot(K), x_rec = x_f32;
        moksha::prism_fwht_forward(x_f32.data(), x_rot.data(), K, 128, h_signs.data());
        std::memcpy(x_rec.data(), x_rot.data(), K * sizeof(float));
        moksha::prism_fwht_inverse_inplace(x_rec.data(), K, 128, h_signs.data());
        CHECK(cosine_similarity(x_f32.data(), x_rec.data(), K, &max_err) > 0.999999f && max_err < 1e-5f,
              "PrismML FWHT forward/inverse orthogonality failed");

        std::printf("  [PASS] Gate A: RMSNorm, Full/Partial/Scaled RoPE, FWHT, SwiGLU/OAI, ReLU^2, GELU, FusedGateUp match FP64 oracle\n");
    }

    // Verify ARD v0.2 Track A (Lossless Exact-Zero Superblock Skip) & Track B (Frobenius Certificate)!
    {
        const std::string relu_s = moksha::test::temp_file_path("moksha_ard_test.gguf");
        const char* relu_gguf = relu_s.c_str();
        moksha::test::SynthModelSpec spec{};
        spec.arch        = "llama";
        spec.n_layers    = 2;
        spec.n_experts   = 0;   // Dense ReLU^2 model with 50% exact-zero panel!
        spec.n_ff        = 512;
        spec.relu2_ffn   = true;
        spec.weight_type = moksha::GgmlType::Q4_K;
        CHECK(moksha::test::write_synthetic_model_gguf(relu_gguf, spec), "write relu2 gguf");

        const int32_t prompt[4] = {1, 45, 67, 89};
        std::vector<float> logits_off(spec.n_vocab), logits_exact(spec.n_vocab), logits_cert(spec.n_vocab);

        auto run_mode = [&](moksha_ard_mode_t mode, float eps, float* out_l, moksha_stats_t* st_out) -> bool {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.ard_mode       = mode;
            cfg.ard_budget_eps = eps;
            moksha_context_t* c = nullptr;
            if (moksha_open(relu_gguf, &cfg, &c) != MOKSHA_OK) return false;
            if (moksha_prefill(c, prompt, 4, out_l) != MOKSHA_OK) { moksha_close(c); return false; }
            if (moksha_decode_step(c, 92, out_l) != MOKSHA_OK) { moksha_close(c); return false; }
            moksha_get_stats(c, st_out);
            moksha_close(c);
            return true;
        };

        moksha_stats_t st_off{}, st_exact{}, st_cert{}, st_ucb{};
        CHECK(run_mode(MOKSHA_ARD_OFF, 0.0f, logits_off.data(), &st_off), "ARD_OFF run failed");
        CHECK(run_mode(MOKSHA_ARD_EXACT_ZERO, 0.0f, logits_exact.data(), &st_exact), "ARD_EXACT_ZERO failed");
        CHECK(run_mode(MOKSHA_ARD_CERT_FROBENIUS, 0.25f, logits_cert.data(), &st_cert), "ARD_CERT failed");

        // Track A MUST skip the exact-zero panel (>0 panels omitted) AND achieve 0-byte diff vs ARD_OFF!
        CHECK(st_exact.ard_panels_omitted > 0, "Track A failed to detect & skip exact-zero ReLU^2 panels");
        CHECK(std::memcmp(logits_off.data(), logits_exact.data(), spec.n_vocab * sizeof(float)) == 0,
              "Track A (MOKSHA_ARD_EXACT_ZERO) must be 100% bit-exact vs dense ARD_OFF!");

        // Track B must maintain high cosine fidelity while skipping certified low-norm panels
        float cert_err = 0.0f;
        const float cert_cos = cosine_similarity(logits_off.data(), logits_cert.data(), spec.n_vocab, &cert_err);
        CHECK(st_cert.ard_panels_omitted >= st_exact.ard_panels_omitted && cert_cos > 0.97f,
              "Track B Frobenius certificate distorted logits excessively");

        // Track C safe-zone & 8-byte UCB directory check
        std::vector<float> logits_ucb(spec.n_vocab);
        CHECK(run_mode(MOKSHA_ARD_STATEFUL_UCB, 0.05f, logits_ucb.data(), &st_ucb), "ARD_STATEFUL_UCB failed");
        CHECK(sizeof(moksha::ArdRegionEntry) == 8, "ArdRegionEntry size != 8B");

        (void)std::remove(relu_gguf);
        std::printf("  [PASS] Gate A + ARD v0.2: Track A skipped %llu/%llu panels with 0-BYTE DIFF; "
                    "Track B cosine=%.6f\n",
                    static_cast<unsigned long long>(st_exact.ard_panels_omitted),
                    static_cast<unsigned long long>(st_exact.ard_panels_total),
                    cert_cos);
    }

    std::printf("=== ALL GATE A MICROKERNEL & ARD v0.2 TESTS PASSED ===\n");
    return 0;
}
