#include "include/moksha.h"
#include "src/core/topology.h"
#include "src/kernels/dispatch.h"
#include "src/pal/pal.h"
#include "tests/synthetic_gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    const char* emit_path  = nullptr;
    bool use_synthetic     = false;
    uint32_t prompt_len    = 32;
    uint32_t gen_len       = 32;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (!std::strcmp(argv[i], "--emit-synthetic") && i + 1 < argc) {
            emit_path = argv[++i];
        } else if (!std::strcmp(argv[i], "--synthetic")) {
            use_synthetic = true;
        } else if (!std::strcmp(argv[i], "--pp") && i + 1 < argc) {
            prompt_len = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(argv[i], "--tg") && i + 1 < argc) {
            gen_len = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    if (emit_path) {
        moksha::test::SynthModelSpec spec{};
        spec.arch           = "qwen3moe";
        spec.n_layers       = 4;
        spec.d_model        = 256;
        spec.n_experts      = 8;
        spec.n_experts_used = 2;
        spec.expert_type    = moksha::GgmlType::Q4_0;
        if (!moksha::test::write_synthetic_model_gguf(emit_path, spec)) {
            std::fprintf(stderr, "Failed to write synthetic MoE GGUF to %s\n", emit_path);
            return 1;
        }
        return 0;
    }

    const moksha::CpuFeatures cpu = moksha::detect_cpu_features();
    const moksha::KernelTable& kt = moksha::get_optimal_kernels();
    std::printf("=== Moksha Roofline & Dual-Regime MoE Benchmark ===\n");
    std::printf("  CPU     : %s (%u logical, %u physical cores)\n",
                cpu.brand, cpu.logical_cpus, cpu.physical_compute_cores);
    std::printf("  ISA     : AVX2=%d FMA3=%d F16C=%d BMI2=%d AVX_VNNI(VEX256)=%d | Kernel=%s\n",
                cpu.has_avx2, cpu.has_fma3, cpu.has_f16c, cpu.has_bmi2, cpu.has_avx_vnni, kt.backend_name);

    // 1. Microkernel Q4_K / IQ4_NL GEMV Bandwidth Benchmark
    {
        constexpr size_t K = 2048;
        constexpr size_t M = 512;
        const size_t rb = moksha::ggml_row_bytes(moksha::GgmlType::Q4_K, K);
        std::vector<float> wf(M * K, 0.1f), xf(K, 0.25f), yf(M);
        std::vector<uint8_t> wq(M * rb);
        for (size_t r = 0; r < M; ++r) {
            moksha::quantize_f32_to_ggml_row(moksha::GgmlType::Q4_K, wf.data() + r * K, wq.data() + r * rb, K);
        }
        std::vector<moksha::block_q8_K> xq(K / 256);
        kt.quantize_q8_K(xf.data(), xq.data(), K, nullptr, nullptr);

        // Warmup
        for (int w = 0; w < 10; ++w) {
            kt.gemv_rows(moksha::GgmlType::Q4_K, wq.data(), xf.data(), xq.data(), nullptr, yf.data(), M, K, 0ULL, false);
        }
        constexpr int kIters = 200;
        const uint64_t t0 = moksha::pal::monotonic_ns();
        for (int it = 0; it < kIters; ++it) {
            kt.gemv_rows(moksha::GgmlType::Q4_K, wq.data(), xf.data(), xq.data(), nullptr, yf.data(), M, K, 0ULL, false);
        }
        const double sec = double(moksha::pal::monotonic_ns() - t0) * 1e-9;
        const double gbps = (double(M * rb) * double(kIters)) / (sec * 1e9);
        const double gops = (2.0 * double(M * K) * double(kIters)) / (sec * 1e9);
        std::printf("  Q4_K GEMV (1 thread): %.2f GB/s effective weight BW | %.2f GFLOP/s\n", gbps, gops);
    }

    const std::string synth_file_str = moksha::test::temp_file_path("moksha_bench_synth.gguf");
    const char* synth_file = synth_file_str.c_str();
    if (!model_path || use_synthetic) {
        moksha::test::SynthModelSpec spec{};
        spec.n_layers       = 4;
        spec.d_model        = 256;
        spec.n_experts      = 8;
        spec.n_experts_used = 2;
        if (!moksha::test::write_synthetic_model_gguf(synth_file, spec)) {
            std::fprintf(stderr, "Failed to synthesize benchmark GGUF\n");
            return 1;
        }
        model_path    = synth_file;
        use_synthetic = true;
    }

    for (moksha_io_regime_t reg : {MOKSHA_IO_RESIDENT, MOKSHA_IO_PAGED_ASYNC}) {
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.io_regime            = reg;
        cfg.expert_slot_fraction = (reg == MOKSHA_IO_PAGED_ASYNC) ? 0.35f : 1.0f;
        cfg.kv_mode              = MOKSHA_KV_ROTO4;

        moksha_context_t* ctx = nullptr;
        if (moksha_open(model_path, &cfg, &ctx) != MOKSHA_OK) {
            std::fprintf(stderr, "moksha_open failed on %s\n", model_path);
            if (use_synthetic) (void)std::remove(synth_file);
            return 1;
        }

        std::vector<int32_t> ptoks(prompt_len, 12);
        ptoks[0] = moksha_bos_token(ctx);
        std::vector<float> logits(moksha_vocab_size(ctx));
        (void)moksha_prefill(ctx, ptoks.data(), prompt_len, logits.data());

        int32_t tok = 17;
        for (uint32_t i = 0; i < gen_len; ++i) {
            (void)moksha_decode_step(ctx, tok, logits.data());
            tok = (tok + 3) % static_cast<int32_t>(moksha_vocab_size(ctx));
        }

        moksha_stats_t st{};
        moksha_get_stats(ctx, &st);
        std::printf("  [%s] pp%u: %.1f tok/s | tg%u: %.1f tok/s | P hits=%llu misses=%llu | ColdRead=%.1f KB\n",
                    reg == MOKSHA_IO_RESIDENT ? "RESIDENT   " : "PAGED_ASYNC",
                    prompt_len, 1000.0 * double(st.prefill_tokens) / (st.prefill_ms + 1e-9),
                    gen_len,    1000.0 * double(st.decode_tokens)  / (st.decode_ms  + 1e-9),
                    static_cast<unsigned long long>(st.physical_slot_hits),
                    static_cast<unsigned long long>(st.physical_slot_misses),
                    double(st.cold_bytes_read) / 1024.0);
        moksha_close(ctx);
    }

    if (use_synthetic) (void)std::remove(synth_file);
    return 0;
}
