#include "include/moksha.h"
#include "src/vm/drafter_capture.h"
#include "tests/synthetic_gguf.h"

#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#else
#include <unistd.h>
#endif
#include <vector>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    std::printf("=== [Gate B] Dual-Regime L+P MoE Determinism, Speculative Verify & Drafter v3.1 ===\n");

    const std::string moe_s = moksha::test::temp_file_path("moksha_gateB_moe.gguf");
    const std::string log_s = moksha::test::temp_file_path("moksha_drafter_v31_logs");
    const char* moe_gguf = moe_s.c_str();
    const char* log_dir  = log_s.c_str();

    moksha::test::SynthModelSpec spec{};
    spec.arch             = "qwen3moe";
    spec.n_layers         = 4;
    spec.d_model          = 256;
    spec.n_heads          = 4;
    spec.n_kv_heads       = 2;
    spec.n_ff             = 256;
    spec.n_ff_exp         = 256;
    spec.n_experts        = 8;
    spec.n_experts_used   = 2;
    spec.n_shared_experts = 1;
    spec.gdn_stride       = 2;    // Exercise hybrid Gated DeltaNet + full attention!
    spec.include_mtp      = true; // Exercise MTP speculative head + verification!
    spec.weight_type      = moksha::GgmlType::Q4_K;
    spec.expert_type      = moksha::GgmlType::Q4_0;
    CHECK(moksha::test::write_synthetic_model_gguf(moe_gguf, spec), "write MoE GGUF failed");

    const int32_t prompt[10] = {1, 20, 35, 48, 61, 20, 35, 48, 77, 91};
    constexpr int kDecodeSteps = 12;

    auto run_trajectory = [&](moksha_io_regime_t regime, float slot_frac, bool do_mid_trim,
                              std::vector<int32_t>& out_tokens, std::vector<float>& out_final_logits,
                              std::vector<uint8_t>& out_routes, moksha_stats_t* out_st) -> bool {
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.io_regime            = regime;
        cfg.expert_slot_fraction = slot_frac;
        cfg.n_logical_experts    = 4;
        cfg.routing_beta         = 0.05f; // Exercise non-zero PSR routing bonus beta > 0 too!
        cfg.kv_mode              = MOKSHA_KV_ROTO4;

        moksha_context_t* ctx = nullptr;
        if (moksha_open(moe_gguf, &cfg, &ctx) != MOKSHA_OK) return false;

        out_final_logits.resize(spec.n_vocab);
        if (moksha_prefill(ctx, prompt, 10, out_final_logits.data()) != MOKSHA_OK) {
            moksha_close(ctx);
            return false;
        }

        moksha_sample_params_t sp;
        moksha_default_sample_params(&sp);
        sp.temperature = 0.0f; // Deterministic greedy trajectory

        int32_t cur = moksha_sample(ctx, out_final_logits.data(), &sp, nullptr, 0);
        out_tokens.clear();
        out_tokens.push_back(cur);

        for (int s = 0; s < kDecodeSteps; ++s) {
            if (do_mid_trim && s == 5) {
                // Trigger mobile mzCache memory-pressure page discard right in the middle of decode!
                (void)moksha_trim_memory(ctx, 1024 * 1024);
            }
            if (moksha_decode_step(ctx, cur, out_final_logits.data()) != MOKSHA_OK) {
                moksha_close(ctx);
                return false;
            }
            cur = moksha_sample(ctx, out_final_logits.data(), &sp, nullptr, 0);
            out_tokens.push_back(cur);
        }

        const size_t rbytes = moksha_export_route_trace(ctx, nullptr, 0);
        out_routes.resize(rbytes);
        (void)moksha_export_route_trace(ctx, out_routes.data(), rbytes);
        moksha_get_stats(ctx, out_st);
        moksha_close(ctx);
        return true;
    };

    std::vector<int32_t> tok_res, tok_paged, tok_trimmed;
    std::vector<float>   lgt_res, lgt_paged, lgt_trimmed;
    std::vector<uint8_t> rte_res, rte_paged, rte_trimmed;
    moksha_stats_t       st_res{}, st_paged{}, st_trimmed{};

    // Run 1: Regime A — 100% Zero-Copy Resident
    CHECK(run_trajectory(MOKSHA_IO_RESIDENT, 1.0f, false, tok_res, lgt_res, rte_res, &st_res),
          "Regime A (RESIDENT) run failed");

    // Run 2: Regime B — Constrained Paged Async (25% physical P-slots -> heavy eviction + async DMA!)
    CHECK(run_trajectory(MOKSHA_IO_PAGED_ASYNC, 0.25f, false, tok_paged, lgt_paged, rte_paged, &st_paged),
          "Regime B (PAGED_ASYNC 25%) run failed");

    // Run 3: Regime B + mid-stream mzCache moksha_trim_memory() page discard!
    CHECK(run_trajectory(MOKSHA_IO_PAGED_ASYNC, 0.30f, true, tok_trimmed, lgt_trimmed, rte_trimmed, &st_trimmed),
          "Regime B + trim_memory run failed");

    CHECK(st_paged.cold_bytes_read > 0 && st_paged.physical_slot_misses > 0,
          "PAGED_ASYNC test did not exercise cold misses / disk reads");

    // CORE GATE B INVARIANTS (INV-1 + INV-2 + INV-7):
    // 1. Exported routed-expert trace MUST be 100% byte-for-byte identical across all 3 runs!
    CHECK(rte_res.size() > 0 && rte_res == rte_paged && rte_res == rte_trimmed,
          "INV-1/INV-2 VIOLATION: Routed expert trace differed between RESIDENT and PAGED_ASYNC!");

    // 2. Generated token IDs MUST be 100% identical!
    CHECK(tok_res == tok_paged && tok_res == tok_trimmed,
          "Gate B VIOLATION: Generated token trajectory differed between RESIDENT and PAGED_ASYNC!");

    // 3. Final FP32 logits MUST have ZERO-BYTE DIFF (memcmp == 0)!
    CHECK(std::memcmp(lgt_res.data(), lgt_paged.data(), spec.n_vocab * sizeof(float)) == 0,
          "INV-7 VIOLATION: Non-zero FP32 logit diff between RESIDENT and PAGED_ASYNC!");
    CHECK(std::memcmp(lgt_res.data(), lgt_trimmed.data(), spec.n_vocab * sizeof(float)) == 0,
          "mzCache VIOLATION: moksha_trim_memory altered FP32 logits!");

    std::printf("  [PASS] Gate B: RESIDENT vs PAGED_ASYNC (cold_read=%llu KB) vs TRIMMED -> "
                "0-BYTE LOGIT & ROUTE DIFF across %zu routed selections!\n",
                static_cast<unsigned long long>(st_paged.cold_bytes_read / 1024),
                rte_res.size() / sizeof(uint16_t));

    // 4. Verify Speculative Decoding (MTP + Prompt-Suffix Lookup + GDN checkpoint/rollback) + Drafter v3.1!
    {
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.io_regime          = MOKSHA_IO_PAGED_ASYNC;
        cfg.expert_slot_fraction = 0.35f;
        cfg.n_logical_experts  = 4;
        cfg.routing_beta       = 0.05f;
        cfg.enable_speculative = true;
        cfg.max_draft_tokens   = 4;
        cfg.drafter_log_dir    = log_dir;
        cfg.session_no_log     = false;

        moksha_context_t* sctx = nullptr;
        CHECK(moksha_open(moe_gguf, &cfg, &sctx) == MOKSHA_OK, "speculative open failed");

        std::vector<float> pf_logits(spec.n_vocab);
        CHECK(moksha_prefill(sctx, prompt, 10, pf_logits.data()) == MOKSHA_OK, "speculative prefill failed");

        moksha_sample_params_t sp;
        moksha_default_sample_params(&sp);
        sp.temperature = 0.0f;

        std::vector<int32_t> spec_tokens;
        int32_t cur = moksha_sample(sctx, pf_logits.data(), &sp, nullptr, 0);
        spec_tokens.push_back(cur);

        while (spec_tokens.size() < tok_res.size()) {
            int32_t accepted[8];
            const int32_t n_acc = moksha_decode_speculative(sctx, cur, &sp, accepted, 8);
            CHECK(n_acc >= 1, "moksha_decode_speculative failed");
            for (int32_t i = 0; i < n_acc && spec_tokens.size() < tok_res.size(); ++i) {
                cur = accepted[i];
                spec_tokens.push_back(cur);
            }
        }

        // Flush & close so background ChaCha20 writer commits encrypted v3.1 segment shard!
        moksha_stats_t spec_st{};
        moksha_reset_kv(sctx);
#if defined(_WIN32)
        Sleep(25);
#else
        usleep(20000); // Allow async writer ring to drain
#endif
        moksha_get_stats(sctx, &spec_st);
        moksha_close(sctx);

        // Speculative decoding MUST match exact greedy target trajectory token-for-token!
        CHECK(spec_tokens == tok_res,
              "Speculative verification trajectory diverged from exact single-step target!");
        CHECK(spec_st.drafter_segments_logged >= 1, "DrafterCapture v3.1 did not write encrypted segment");

        // Verify shard + ephemeral DEK exist with 0600 permissions, then test Crypto-Shredding (§9.5)!
        char dek_file[300], enc_file[300];
        std::snprintf(dek_file, sizeof(dek_file), "%s/shard_000000.dek", log_dir);
        std::snprintf(enc_file, sizeof(enc_file), "%s/shard_000000.enc", log_dir);
        struct stat sb{};
#if !defined(_WIN32)
        CHECK(::stat(dek_file, &sb) == 0 && (sb.st_mode & 0777) == 0600, "DEK file missing or not 0600");
#else
        CHECK(::stat(dek_file, &sb) == 0 && sb.st_size == 32, "DEK file missing");
#endif
        CHECK(::stat(enc_file, &sb) == 0 && sb.st_size > 0, "Encrypted shard missing");
        CHECK(moksha::DrafterCapture::crypto_shred_shard(log_dir, 0), "crypto_shred_shard failed");
        CHECK(::stat(dek_file, &sb) != 0 && ::stat(enc_file, &sb) != 0,
              "Crypto-shredded DEK & shard must be destroyed!");
#if defined(_WIN32)
        (void)_rmdir(log_dir);
#else
        (void)::rmdir(log_dir);
#endif

        std::printf("  [PASS] Speculative Verify + Drafter Refresh v3.1: 100%% exact target tokens + "
                    "ChaCha20 0600 shard crypto-shredded cleanly!\n");
    }

    (void)std::remove(moe_gguf);
    std::printf("=== ALL GATE B DETERMINISM, SPECULATIVE & DRAFTER v3.1 TESTS PASSED ===\n");
    return 0;
}
