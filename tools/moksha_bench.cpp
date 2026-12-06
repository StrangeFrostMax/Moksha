#include "include/moksha.h"
#include "src/core/topology.h"
#include "src/gguf/bitplane_pack.h"
#include "src/kernels/dispatch.h"
#include "src/kv/kv_cache.h"
#include "src/pal/pal.h"
#include "src/vm/engine.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

const char* kv_name(moksha_kv_mode_t m) noexcept {
    switch (m) {
        case MOKSHA_KV_FP16:   return "FP16  ";
        case MOKSHA_KV_ROTO4:  return "ROTO4 ";
        case MOKSHA_KV_TURBO4: return "TURBO4";
        case MOKSHA_KV_ROTO3:  return "ROTO3 ";
        case MOKSHA_KV_TURBO3: return "TURBO3";
        default:               return "UNKN  ";
    }
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    if (a.size() != b.size() || a.empty()) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    if (a.size() != b.size() || a.empty()) return 999.0f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// ----------------------------------------------------------------------------
// Repetition statistics (N3).
//
// A single timing pass on a shared machine is not a measurement, it is a sample of
// one. Ten identical runs of this tool, unchanged, produced decode rates from 8605
// to 12180 tok/s -- a 1.42x spread -- and the tool reported whichever one it
// happened to run. Two separate readings of that noise were made during the
// adversarial analysis: three --slot-frac sweeps that were identical runs described
// as an experiment, and a loose --threads loop whose 5.7x swings were scheduler
// noise rather than scaling.
//
// So: report the median, and report the interquartile range beside it. The median
// because it is what a rerun tends to reproduce; the IQR because it is the honest
// width of "tends to", and a difference smaller than the IQR is not a difference.
// The first pass is discarded as warm-up: it pays for page faults and for the
// allocator and the disk touching every weight for the first time, which none of
// the later passes pay.
// ----------------------------------------------------------------------------
constexpr uint32_t kDefaultRepeat = 5;

struct Sample {
    std::vector<double> v;
    void add(double x) {
        if (!(x > 0.0) || !std::isfinite(x)) return;   // a broken pass is not a slow pass
        v.push_back(x);
    }
    bool empty() const { return v.empty(); }
    double median() {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    }
    // Linear-interpolated percentile over the SORTED copy. Only ever called after
    // median(), which sorts; the array is small enough that re-sorting would also be
    // fine, but keeping one sort keeps median and quartiles consistent by construction.
    double pct(double q) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        const double x = q * static_cast<double>(v.size() - 1);
        const size_t i = static_cast<size_t>(x);
        const double f = x - static_cast<double>(i);
        if (i + 1 >= v.size()) return v.back();
        return v[i] * (1.0 - f) + v[i + 1] * f;
    }
    double lo() { return pct(0.0); }
    double hi() { return pct(1.0); }
    double p25() { return pct(0.25); }
    double p75() { return pct(0.75); }
};

// One measured regime: every per-pass quantity a caller could average wrongly.
struct RegimeSamples {
    Sample pp_tok_s, tg_tok_s, miss_pct, cold_mb;
};

uint32_t probe_max_ctx_under_budget(const char* path, float slot_frac, moksha_kv_mode_t kvm,
                                    uint64_t budget_bytes) noexcept {
    uint32_t best = 0;
    // Probe through 1M tokens: the planner has no context cap and neither does this sweep.
    for (uint32_t ctx = 512; ctx <= 1048576u; ctx *= 2) {
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
        cfg.expert_slot_fraction = slot_frac;
        cfg.kv_mode              = kvm;
        cfg.max_seq_len          = ctx;
        cfg.ram_budget_bytes     = budget_bytes;

        moksha_context_t* mctx = nullptr;
        if (moksha_open(path, &cfg, &mctx) == MOKSHA_OK) {
            best = ctx;
            moksha_close(mctx);
        } else {
            break;
        }
    }
    return best;
}

int run_eval_matrix() {
    std::printf("\n========================================================================================\n");
    std::printf("  MOKSHA EMPIRICAL EVALUATION: DENSE & MOE x (REGULAR vs STREAMED) x (KV OPTIMIZATIONS)\n");
    std::printf("========================================================================================\n");

    const std::string dense_path = moksha::test::temp_file_path("moksha_eval_dense.gguf");
    const std::string moe_path   = moksha::test::temp_file_path("moksha_eval_moe.gguf");

    // ------------------------------------------------------------------------
    // 1. Synthesize Live Dense Model (Qwen3 GQA geometry: 12 layers, d=512, d_head=128, n_ff=1536)
    // ------------------------------------------------------------------------
    moksha::test::SynthModelSpec dspec{};
    dspec.arch              = "qwen3";
    dspec.n_layers          = 12;
    dspec.d_model           = 512;
    dspec.n_heads           = 4;
    dspec.n_kv_heads        = 2;
    dspec.head_dim_override = 128;
    dspec.n_ff              = 1536;
    dspec.n_experts         = 0;
    dspec.include_qk_norm   = true;
    dspec.weight_type       = moksha::GgmlType::Q4_K;
    if (!moksha::test::write_synthetic_model_gguf(dense_path.c_str(), dspec)) {
        std::fprintf(stderr, "Failed to write Dense eval GGUF\n");
        return 1;
    }

    // ------------------------------------------------------------------------
    // 2. Synthesize Live MoE Model (Qwen3-MoE geometry: 8 layers, 16 experts Top-2, d=512, d_head=128)
    // ------------------------------------------------------------------------
    moksha::test::SynthModelSpec mspec{};
    mspec.arch              = "qwen3moe";
    mspec.n_layers          = 8;
    mspec.d_model           = 512;
    mspec.n_heads           = 4;
    mspec.n_kv_heads        = 2;
    mspec.head_dim_override = 128;
    mspec.n_ff              = 1024;
    mspec.n_ff_exp          = 768;
    mspec.n_experts         = 16;
    mspec.n_experts_used    = 2;
    mspec.n_shared_experts  = 1;
    mspec.include_qk_norm   = true;
    mspec.weight_type       = moksha::GgmlType::Q4_K;
    mspec.expert_type       = moksha::GgmlType::Q4_0;
    if (!moksha::test::write_synthetic_model_gguf(moe_path.c_str(), mspec)) {
        std::fprintf(stderr, "Failed to write MoE eval GGUF\n");
        (void)std::remove(dense_path.c_str());
        return 1;
    }

    moksha::pal::FileHandle fh_d{}, fh_m{};
    (void)moksha::pal::file_open(dense_path.c_str(), false, false, &fh_d);
    (void)moksha::pal::file_open(moe_path.c_str(), false, false, &fh_m);
    const double dense_gguf_mb = double(fh_d.file_size) / (1024.0 * 1024.0);
    const double moe_gguf_mb   = double(fh_m.file_size) / (1024.0 * 1024.0);
    moksha::pal::file_close(&fh_d);
    moksha::pal::file_close(&fh_m);

    std::printf("\n--- [A] LIVE DENSE MODEL (12L Qwen3 GQA, d=512, d_head=128, Q4_K, GGUF=%.2f MiB, ctx=16384) ---\n",
                dense_gguf_mb);
    std::printf("  %-24s | %-6s | %10s | %10s | %9s | %10s | %9s | %8s\n",
                "Weight Loading Mode", "KV", "Arena Used", "Cold Read", "Hit/Miss", "MaxErr/R4", "Cos/FP16", "Decode");
    std::printf("  -------------------------+--------+------------+------------+-----------+------------+-----------+---------\n");

    const int32_t prompt[16] = {1, 15, 29, 43, 57, 71, 85, 99, 113, 127, 141, 155, 169, 183, 197, 211};
    std::vector<float> dense_ref_fp16;
    std::vector<float> dense_ref_by_kv[5];
    uint64_t reg_fp16_arena = 0;

    struct WeightCfg {
        const char* label;
        float       frac;
    };
    const WeightCfg w_cfgs[] = {
        {"Regular (100% Resident)", 1.00f},
        {"Ping-Pong (50% Pinned) ", 0.50f},
        {"Ping-Pong (25% Pinned) ", 0.25f},
        {"Ping-Pong ( 0% Pure 2S)", 0.005f}
    };
    const moksha_kv_mode_t kv_modes[] = {
        MOKSHA_KV_FP16, MOKSHA_KV_ROTO4, MOKSHA_KV_TURBO4, MOKSHA_KV_ROTO3, MOKSHA_KV_TURBO3
    };

    for (const auto& wc : w_cfgs) {
        for (moksha_kv_mode_t kvm : kv_modes) {
            // Print full KV sweep on Regular & 25%-Pinned, and key endpoints (FP16/ROTO4/TURBO4) on 50%/0%
            if ((wc.frac == 0.50f || wc.frac == 0.005f) &&
                (kvm == MOKSHA_KV_ROTO3 || kvm == MOKSHA_KV_TURBO3)) {
                continue;
            }

            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
            cfg.expert_slot_fraction = wc.frac;
            cfg.kv_mode              = kvm;
            cfg.max_seq_len          = 16384;

            moksha_context_t* ctx = nullptr;
            if (moksha_open(dense_path.c_str(), &cfg, &ctx) != MOKSHA_OK) {
                std::fprintf(stderr, "moksha_open failed on dense config\n");
                return 1;
            }
            std::vector<float> lgt(moksha_vocab_size(ctx));
            (void)moksha_prefill(ctx, prompt, 16, lgt.data());
            for (int s = 0; s < 8; ++s) {
                (void)moksha_decode_step(ctx, 25 + s * 7, lgt.data());
            }
            moksha_stats_t st{};
            moksha_get_stats(ctx, &st);
            moksha_close(ctx);

            if (wc.frac == 1.00f) {
                dense_ref_by_kv[static_cast<int>(kvm)] = lgt;
                if (kvm == MOKSHA_KV_FP16) {
                    dense_ref_fp16 = lgt;
                    reg_fp16_arena = st.arena_bytes_used;
                }
            }

            const float err_same_kv = max_abs_diff(lgt, dense_ref_by_kv[static_cast<int>(kvm)]);
            const float cos_fp16    = cosine_sim(lgt, dense_ref_fp16);
            const double tps        = 1000.0 * double(st.decode_tokens) / (st.decode_ms + 1e-9);
            char hm[32];
            std::snprintf(hm, sizeof(hm), "%llu/%llu",
                          static_cast<unsigned long long>(st.physical_slot_hits),
                          static_cast<unsigned long long>(st.physical_slot_misses));

            std::printf("  %-24s | %-6s | %7.2f MB | %7.2f MB | %9s | %10.2e | %9.6f | %5.1f t/s\n",
                        wc.label, kv_name(kvm),
                        double(st.arena_bytes_used) / (1024.0 * 1024.0),
                        double(st.cold_bytes_read) / (1024.0 * 1024.0),
                        hm, err_same_kv, cos_fp16, tps);

        }
    }

    // Live Dense Context-Length Expansion under Tight RAM Budget!
    // Set hard budget = 80% of Regular+FP16@16K so Regular+FP16@16K OOMs!
    const uint64_t tight_dense_budget = (reg_fp16_arena * 82) / 100;
    std::printf("\n  [Live Dense Tight-RAM Context-Length Test @ Hard Cap = %.2f MiB]:\n",
                double(tight_dense_budget) / (1024.0 * 1024.0));
    std::printf("    * Regular Dense (100%%) + FP16   -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(dense_path.c_str(), 1.00f, MOKSHA_KV_FP16, tight_dense_budget));
    std::printf("    * Regular Dense (100%%) + ROTO4  -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(dense_path.c_str(), 1.00f, MOKSHA_KV_ROTO4, tight_dense_budget));
    std::printf("    * Regular Dense (100%%) + TURBO4 -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(dense_path.c_str(), 1.00f, MOKSHA_KV_TURBO4, tight_dense_budget));
    std::printf("    * Ping-Pong (25%% Pin)  + FP16   -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(dense_path.c_str(), 0.25f, MOKSHA_KV_FP16, tight_dense_budget));
    std::printf("    * Ping-Pong (25%% Pin)  + ROTO4  -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(dense_path.c_str(), 0.25f, MOKSHA_KV_ROTO4, tight_dense_budget));
    std::printf("    * Ping-Pong (25%% Pin)  + TURBO4 -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(dense_path.c_str(), 0.25f, MOKSHA_KV_TURBO4, tight_dense_budget));
    std::printf("    * Ping-Pong ( 0%% Pin)  + TURBO4 -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(dense_path.c_str(), 0.005f, MOKSHA_KV_TURBO4, tight_dense_budget));

    // ------------------------------------------------------------------------
    // 3. Live Sparse MoE Model Evaluation (8L x 16E Top-2, GGUF, ctx=16384)
    // ------------------------------------------------------------------------
    std::printf("\n--- [B] LIVE SPARSE MOE MODEL (8L x 16E Top-2, d=512, d_head=128, GGUF=%.2f MiB, ctx=16384) ---\n",
                moe_gguf_mb);
    std::printf("  %-24s | %-6s | %10s | %10s | %9s | %10s | %9s | %8s\n",
                "MoE Residency Mode", "KV", "Arena Used", "Cold Read", "Hit/Miss", "MaxErr/KV", "Cos/FP16", "Decode");
    std::printf("  -------------------------+--------+------------+------------+-----------+------------+-----------+---------\n");

    std::vector<float> moe_ref_fp16;
    std::vector<float> moe_ref_by_kv[5];
    uint64_t moe_reg_fp16_arena = 0;

    const WeightCfg m_cfgs[] = {
        {"Regular (100% Experts) ", 1.00f},
        {"Paged   ( 25% Experts) ", 0.25f}
    };

    for (const auto& mc : m_cfgs) {
        for (moksha_kv_mode_t kvm : kv_modes) {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
            cfg.expert_slot_fraction = mc.frac;
            cfg.kv_mode              = kvm;
            cfg.max_seq_len          = 16384;

            moksha_context_t* ctx = nullptr;
            if (moksha_open(moe_path.c_str(), &cfg, &ctx) != MOKSHA_OK) {
                std::fprintf(stderr, "moksha_open failed on MoE config\n");
                return 1;
            }
            std::vector<float> lgt(moksha_vocab_size(ctx));
            (void)moksha_prefill(ctx, prompt, 16, lgt.data());
            for (int s = 0; s < 8; ++s) {
                (void)moksha_decode_step(ctx, 25 + s * 7, lgt.data());
            }
            moksha_stats_t st{};
            moksha_get_stats(ctx, &st);
            moksha_close(ctx);

            if (mc.frac == 1.00f) {
                moe_ref_by_kv[static_cast<int>(kvm)] = lgt;
                if (kvm == MOKSHA_KV_FP16) {
                    moe_ref_fp16       = lgt;
                    moe_reg_fp16_arena = st.arena_bytes_used;
                }
            }

            const float err_same_kv = max_abs_diff(lgt, moe_ref_by_kv[static_cast<int>(kvm)]);
            const float cos_fp16    = cosine_sim(lgt, moe_ref_fp16);
            const double tps        = 1000.0 * double(st.decode_tokens) / (st.decode_ms + 1e-9);
            char hm[32];
            std::snprintf(hm, sizeof(hm), "%llu/%llu",
                          static_cast<unsigned long long>(st.physical_slot_hits),
                          static_cast<unsigned long long>(st.physical_slot_misses));

            std::printf("  %-24s | %-6s | %7.2f MB | %7.2f MB | %9s | %10.2e | %9.6f | %5.1f t/s\n",
                        mc.label, kv_name(kvm),
                        double(st.arena_bytes_used) / (1024.0 * 1024.0),
                        double(st.cold_bytes_read) / (1024.0 * 1024.0),
                        hm, err_same_kv, cos_fp16, tps);
        }
    }

    const uint64_t tight_moe_budget = (moe_reg_fp16_arena * 68) / 100;
    std::printf("\n  [Live MoE Tight-RAM Context-Length Test @ Hard Cap = %.2f MiB]:\n",
                double(tight_moe_budget) / (1024.0 * 1024.0));
    std::printf("    * Regular MoE (100%%) + FP16   -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(moe_path.c_str(), 1.00f, MOKSHA_KV_FP16, tight_moe_budget));
    std::printf("    * Paged MoE   ( 25%%) + FP16   -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(moe_path.c_str(), 0.25f, MOKSHA_KV_FP16, tight_moe_budget));
    std::printf("    * Paged MoE   ( 25%%) + ROTO4  -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(moe_path.c_str(), 0.25f, MOKSHA_KV_ROTO4, tight_moe_budget));
    std::printf("    * Paged MoE   ( 25%%) + TURBO4 -> max_seq_len = %6u tokens\n",
                probe_max_ctx_under_budget(moe_path.c_str(), 0.25f, MOKSHA_KV_TURBO4, tight_moe_budget));

    // ------------------------------------------------------------------------
    // 4. Exact Production-Scale KvCache::estimate_arena_bytes + Weight Tables!
    // ------------------------------------------------------------------------
    std::printf("\n--- [C] PRODUCTION-SCALE MEMORY & MAX-CONTEXT PROJECTIONS (KvCache::estimate_arena_bytes) ---\n");
    {
        // Qwen3-8B / Llama-3.1-8B Dense Q4_K_M: 32L, d=4096, n_ff=14336, GQA 32/8, d_head=128
        // Non-FFN backbone (emb + lm_head + attn) ~ 1.68 GiB; 32 Dense FFN layers ~ 3.15 GiB (98.4 MiB/layer)
        moksha::ModelHParams hp8{};
        hp8.n_layers   = 32;
        hp8.d_model    = 4096;
        hp8.n_heads    = 32;
        hp8.n_kv_heads = 8;
        hp8.head_dim   = 128;
        hp8.n_ff       = 14336;
        const double fixed_8b_gib  = 1.68;
        const double ffn_8b_gib    = 3.15;
        const double slot2_8b_gib  = 2.0 * (3.15 / 32.0);

        std::printf("\n  [1] 8B Dense Q4_K_M (32L, GQA 8x128, Total Weights = 4.83 GiB: 1.68 GiB Attn/Emb + 3.15 GiB FFN):\n");
        std::printf("      %-26s | %9s | %9s | %9s | %9s | %14s\n",
                    "Configuration", "ctx=4K", "ctx=32K", "ctx=64K", "ctx=128K", "Max Ctx in 6GB");
        std::printf("      ---------------------------+-----------+-----------+-----------+-----------+----------------\n");

        struct PRow { const char* name; double w_gib; moksha_kv_mode_t kv; };
        const PRow rows8[] = {
            {"Regular + FP16 KV",          fixed_8b_gib + ffn_8b_gib,                  MOKSHA_KV_FP16},
            {"Regular + ROTO4 KV",         fixed_8b_gib + ffn_8b_gib,                  MOKSHA_KV_ROTO4},
            {"Regular + TURBO4 KV",        fixed_8b_gib + ffn_8b_gib,                  MOKSHA_KV_TURBO4},
            {"Ping-Pong (25% Pin) + FP16", fixed_8b_gib + 0.25 * ffn_8b_gib + slot2_8b_gib, MOKSHA_KV_FP16},
            {"Ping-Pong (25% Pin) + ROTO4",fixed_8b_gib + 0.25 * ffn_8b_gib + slot2_8b_gib, MOKSHA_KV_ROTO4},
            {"Ping-Pong (25% Pin) + TURBO4",fixed_8b_gib+ 0.25 * ffn_8b_gib + slot2_8b_gib, MOKSHA_KV_TURBO4},
            {"Ping-Pong ( 0% Pin) + TURBO4",fixed_8b_gib+ slot2_8b_gib,                     MOKSHA_KV_TURBO4},
        };
        for (const auto& r : rows8) {
            auto tot_gib = [&](uint32_t c) {
                const double kv_g = double(moksha::KvCache::estimate_arena_bytes(hp8, c, r.kv)) / double(1ULL << 30);
                return r.w_gib + kv_g + 0.12; // +120 MiB scratch
            };
            uint32_t max_c = 0;
            for (uint32_t c = 1024; c <= 524288; c *= 2) {
                if (tot_gib(c) <= 6.0) max_c = c;
            }
            std::printf("      %-26s | %7.2f G | %7.2f G | %7.2f G | %7.2f G | %9uK tok\n",
                        r.name, tot_gib(4096), tot_gib(32768), tot_gib(65536), tot_gib(131072), max_c / 1024);
        }

        // Qwen3-14B Dense Q4_K_M: 40L, d=5120, n_ff=17408, GQA 40/8, d_head=128
        moksha::ModelHParams hp14{};
        hp14.n_layers   = 40;
        hp14.d_model    = 5120;
        hp14.n_heads    = 40;
        hp14.n_kv_heads = 8;
        hp14.head_dim   = 128;
        hp14.n_ff       = 17408;
        const double fixed_14b_gib = 2.45;
        const double ffn_14b_gib   = 6.15;
        const double slot2_14b_gib = 2.0 * (6.15 / 40.0);

        std::printf("\n  [2] 14B Dense Q4_K_M (40L, GQA 8x128, Total Weights = 8.60 GiB: 2.45 GiB Attn/Emb + 6.15 GiB FFN):\n");
        std::printf("      %-26s | %9s | %9s | %9s | %9s | %14s\n",
                    "Configuration", "ctx=4K", "ctx=32K", "ctx=64K", "ctx=128K", "Max Ctx in 8GB");
        std::printf("      ---------------------------+-----------+-----------+-----------+-----------+----------------\n");
        const PRow rows14[] = {
            {"Regular + FP16 KV",           fixed_14b_gib + ffn_14b_gib,                       MOKSHA_KV_FP16},
            {"Regular + TURBO4 KV",         fixed_14b_gib + ffn_14b_gib,                       MOKSHA_KV_TURBO4},
            {"Ping-Pong (25% Pin) + FP16",  fixed_14b_gib + 0.25 * ffn_14b_gib + slot2_14b_gib,MOKSHA_KV_FP16},
            {"Ping-Pong (25% Pin) + ROTO4", fixed_14b_gib + 0.25 * ffn_14b_gib + slot2_14b_gib,MOKSHA_KV_ROTO4},
            {"Ping-Pong (25% Pin) + TURBO4",fixed_14b_gib + 0.25 * ffn_14b_gib + slot2_14b_gib,MOKSHA_KV_TURBO4},
            {"Ping-Pong ( 0% Pin) + TURBO4",fixed_14b_gib + slot2_14b_gib,                     MOKSHA_KV_TURBO4},
        };
        for (const auto& r : rows14) {
            auto tot_gib = [&](uint32_t c) {
                const double kv_g = double(moksha::KvCache::estimate_arena_bytes(hp14, c, r.kv)) / double(1ULL << 30);
                return r.w_gib + kv_g + 0.15;
            };
            uint32_t max_c = 0;
            for (uint32_t c = 1024; c <= 524288; c *= 2) {
                if (tot_gib(c) <= 8.0) max_c = c;
            }
            if (max_c == 0) {
                std::printf("      %-26s | %7.2f G | %7.2f G | %7.2f G | %7.2f G | %14s\n",
                            r.name, tot_gib(4096), tot_gib(32768), tot_gib(65536), tot_gib(131072), "OOM (>8 GB)");
            } else {
                std::printf("      %-26s | %7.2f G | %7.2f G | %7.2f G | %7.2f G | %9uK tok\n",
                            r.name, tot_gib(4096), tot_gib(32768), tot_gib(65536), tot_gib(131072), max_c / 1024);
            }
        }

        // Qwen3-30B-A3B MoE Q4_K: 48L, 128E Top-8, GQA 32/4, d_head=128 (Weights ~ 16.8 GiB: 1.5 GiB Trunk + 15.3 GiB Experts)
        moksha::ModelHParams hp30{};
        hp30.n_layers   = 48;
        hp30.d_model    = 2048;
        hp30.n_heads    = 32;
        hp30.n_kv_heads = 4;
        hp30.head_dim   = 128;
        const double fixed_30b_gib = 1.50;
        const double exp_30b_gib   = 15.30;

        std::printf("\n  [3] 30B-A3B MoE Q4_K (48L x 128E Top-8, GQA 4x128, Total = 16.80 GiB: 1.50 GiB Trunk + 15.30 GiB Exp):\n");
        std::printf("      %-26s | %9s | %9s | %9s | %9s | %14s\n",
                    "Configuration", "ctx=4K", "ctx=32K", "ctx=64K", "ctx=128K", "Max Ctx in 10GB");
        std::printf("      ---------------------------+-----------+-----------+-----------+-----------+----------------\n");
        const PRow rows30[] = {
            {"Regular MoE (100%) + FP16",   fixed_30b_gib + exp_30b_gib,        MOKSHA_KV_FP16},
            {"Paged MoE (25% Exp) + FP16",  fixed_30b_gib + 0.25 * exp_30b_gib, MOKSHA_KV_FP16},
            {"Paged MoE (25% Exp) + ROTO4", fixed_30b_gib + 0.25 * exp_30b_gib, MOKSHA_KV_ROTO4},
            {"Paged MoE (25% Exp) + TURBO4",fixed_30b_gib + 0.25 * exp_30b_gib, MOKSHA_KV_TURBO4},
            {"Paged MoE (25% Exp) + TURBO3",fixed_30b_gib + 0.25 * exp_30b_gib, MOKSHA_KV_TURBO3},
        };
        for (const auto& r : rows30) {
            auto tot_gib = [&](uint32_t c) {
                const double kv_g = double(moksha::KvCache::estimate_arena_bytes(hp30, c, r.kv)) / double(1ULL << 30);
                return r.w_gib + kv_g + 0.20;
            };
            uint32_t max_c = 0;
            for (uint32_t c = 1024; c <= 524288; c *= 2) {
                if (tot_gib(c) <= 10.0) max_c = c;
            }
            if (max_c == 0) {
                std::printf("      %-26s | %7.2f G | %7.2f G | %7.2f G | %7.2f G | %14s\n",
                            r.name, tot_gib(4096), tot_gib(32768), tot_gib(65536), tot_gib(131072), "OOM (>10 GB)");
            } else {
                std::printf("      %-26s | %7.2f G | %7.2f G | %7.2f G | %7.2f G | %9uK tok\n",
                            r.name, tot_gib(4096), tot_gib(32768), tot_gib(65536), tot_gib(131072), max_c / 1024);
            }
        }

        // Qwen 3.5-27B / Gemma 3-27B Dense Q4_K_M: 64L, d=5120, n_ff=17408, GQA 40/8, d_head=128
        moksha::ModelHParams hp27{};
        hp27.n_layers   = 64;
        hp27.d_model    = 5120;
        hp27.n_heads    = 40;
        hp27.n_kv_heads = 8;
        hp27.head_dim   = 128;
        hp27.n_ff       = 17408;
        const double fixed_27b_gib = 3.80;
        const double ffn_27b_gib   = 11.50;
        const double slot_27b_gib  = 2.0 * (ffn_27b_gib / 64.0);

        std::printf("\n  [4] 27B Dense Q4_K_M (64L, GQA 8x128, Total = 15.30 GiB: 3.80 GiB Trunk + 11.50 GiB FFN):\n");
        std::printf("      %-26s | %9s | %9s | %9s | %9s | %14s\n",
                    "Configuration", "ctx=4K", "ctx=32K", "ctx=64K", "ctx=128K", "Max Ctx in 12GB");
        std::printf("      ---------------------------+-----------+-----------+-----------+-----------+----------------\n");
        const PRow rows27[] = {
            {"Regular + FP16 KV",          fixed_27b_gib + ffn_27b_gib,                           MOKSHA_KV_FP16},
            {"Ping-Pong (25% Pin) + FP16", fixed_27b_gib + 0.25 * ffn_27b_gib + slot_27b_gib,     MOKSHA_KV_FP16},
            {"Ping-Pong (25% Pin) + ROTO4",fixed_27b_gib + 0.25 * ffn_27b_gib + slot_27b_gib,     MOKSHA_KV_ROTO4},
            {"Ping-Pong (25% Pin) + TURBO4",fixed_27b_gib + 0.25 * ffn_27b_gib + slot_27b_gib,    MOKSHA_KV_TURBO4},
            {"Ping-Pong ( 0% Pin) + TURBO4",fixed_27b_gib + slot_27b_gib,                         MOKSHA_KV_TURBO4},
        };
        for (const auto& r : rows27) {
            auto tot_gib = [&](uint32_t c) {
                const double kv_g = double(moksha::KvCache::estimate_arena_bytes(hp27, c, r.kv)) / double(1ULL << 30);
                return r.w_gib + kv_g + 0.25;
            };
            uint32_t max_c = 0;
            for (uint32_t c = 1024; c <= 524288; c *= 2) {
                if (tot_gib(c) <= 12.0) max_c = c;
            }
            if (max_c == 0) {
                std::printf("      %-26s | %7.2f G | %7.2f G | %7.2f G | %7.2f G | %14s\n",
                            r.name, tot_gib(4096), tot_gib(32768), tot_gib(65536), tot_gib(131072), "OOM (>12 GB)");
            } else {
                std::printf("      %-26s | %7.2f G | %7.2f G | %7.2f G | %7.2f G | %9uK tok\n",
                            r.name, tot_gib(4096), tot_gib(32768), tot_gib(65536), tot_gib(131072), max_c / 1024);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 5. Live v3.1 Dense .moksha.bp Sidecar & RAM-Spine Self-Speculative Gate
    // ------------------------------------------------------------------------
    std::printf("\n--- [D] LIVE v3.1 DENSE .moksha.bp SIDECAR & RAM-SPINE SELF-SPECULATIVE SCORECARD ---\n");
    {
        const std::string dense_bp_path = moksha::test::temp_file_path("moksha_eval_dense.moksha.bp");
        bool any_two = false;
        if (moksha::build_bitplane_sidecar(dense_path.c_str(), dense_bp_path.c_str(), true, &any_two) && any_two) {
            auto eval_bp = [&](float tail_thresh, std::vector<float>& out_lgt, moksha_stats_t& out_st) {
                moksha_config_t cfg{};
                moksha_default_config(&cfg);
                cfg.io_regime               = MOKSHA_IO_PAGED_ASYNC;
                cfg.expert_slot_fraction    = 0.25f;
                cfg.kv_mode                 = MOKSHA_KV_FP16;
                cfg.max_seq_len             = 1024;
                cfg.enable_speculative      = false;
                cfg.bitplane_sidecar_path   = dense_bp_path.c_str();
                cfg.bitplane_tail_threshold = tail_thresh;

                moksha_context_t* ctx = nullptr;
                if (moksha_open(dense_path.c_str(), &cfg, &ctx) != MOKSHA_OK) return false;
                out_lgt.resize(moksha_vocab_size(ctx));
                (void)moksha_prefill(ctx, prompt, 16, out_lgt.data());
                for (int s = 0; s < 8; ++s) {
                    (void)moksha_decode_step(ctx, 25 + s * 7, out_lgt.data());
                }
                moksha_get_stats(ctx, &out_st);
                moksha_close(ctx);
                return true;
            };

            std::vector<float> lgt_full, lgt_p0;
            moksha_stats_t st_full{}, st_p0{};
            if (eval_bp(0.0f, lgt_full, st_full) && eval_bp(1.0f, lgt_p0, st_p0)) {
                const double io_pct = 100.0 * double(st_p0.cold_bytes_read) /
                                      double(st_full.cold_bytes_read ? st_full.cold_bytes_read : 1);
                std::printf("  * Dense .moksha.bp Full (P0+P1) : ColdRead=%6.2f MB | MaxErr vs Resident = %.2e | Cos = %.6f\n",
                            double(st_full.cold_bytes_read) / (1024.0 * 1024.0),
                            max_abs_diff(lgt_full, dense_ref_fp16),
                            cosine_sim(lgt_full, dense_ref_fp16));
                std::printf("  * Dense .moksha.bp Plane-0 MSB  : ColdRead=%6.2f MB (%.1f%% I/O) | P0 Reads=%llu | Cos = %.6f\n",
                            double(st_p0.cold_bytes_read) / (1024.0 * 1024.0), io_pct,
                            static_cast<unsigned long long>(st_p0.bitplane_plane0_reads),
                            cosine_sim(lgt_p0, dense_ref_fp16));
            }

            moksha_config_t scfg{};
            moksha_default_config(&scfg);
            scfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
            scfg.expert_slot_fraction = 0.25f;
            scfg.kv_mode              = MOKSHA_KV_TURBO4;
            scfg.max_seq_len          = 1024;
            scfg.enable_speculative   = true;
            scfg.max_draft_tokens     = 3;

            moksha::MokshaEngine eng;
            if (eng.open(dense_path.c_str(), &scfg) == MOKSHA_OK) {
                moksha_sample_params_t sp{};
                moksha_default_sample_params(&sp);
                sp.temperature = 0.0f;
                std::vector<float> slgt(eng.vocab_size());
                (void)eng.prefill(prompt, 16, slgt.data());
                int32_t cur = eng.sample(slgt.data(), &sp, nullptr, 0);
                (void)eng.decode_step(cur, slgt.data());
                cur = eng.sample(slgt.data(), &sp, nullptr, 0);

                moksha_stats_t b0{}, b1{};
                eng.get_stats(&b0);
                int32_t drafts[8]{};
                const uint32_t nd = eng.preview_draft_tokens(cur, 3, drafts);
                eng.get_stats(&b1);
                const uint64_t cold_draft = b1.cold_bytes_read - b0.cold_bytes_read;

                int32_t emitted[8]{};
                const int32_t n_acc = eng.decode_speculative(cur, &sp, emitted, 8);
                moksha_stats_t b2{};
                eng.get_stats(&b2);
                eng.close();

                std::printf("  * RAM-Spine Drafter (INV-2 K=%u) : Draft ColdRead = %llu B | Batched Verify Misses = %llu (for %u verify toks, %d emitted)\n",
                            nd, static_cast<unsigned long long>(cold_draft),
                            static_cast<unsigned long long>(b2.physical_slot_misses - b1.physical_slot_misses),
                            nd + 1u, n_acc);
            }
        }
        (void)std::remove(dense_bp_path.c_str());
    }

    (void)std::remove(dense_path.c_str());
    (void)std::remove(moe_path.c_str());
    return 0;
}

} // namespace

// ============================================================================
// Provenance. A throughput number with no machine attached is not a measurement,
// it is a rumour.
//
// Taken from flyx, whose commit history is largely an inventory of ways a
// benchmark can lie about itself: a load that "succeeded" with its log cut short
// counted as zero; nvidia-smi read the FIRST GPU on a host that ran the second;
// a headless card inherited its desktop twin's speeds. Every one of those is a
// provenance failure -- the number was real, the attribution was not.
//
// Two rules are enforced here:
//
//   1. ABSENT IS NOT ZERO. If a field cannot be determined, it prints as
//      "unknown", never as 0. A 0 says "measured, and it was zero"; a guess in
//      that slot is worse than a gap.
//   2. NAME THE THING THAT MEASURED. The CPU model string, the core count the
//      engine actually used, the build flags the binary was compiled with, the
//      source revision, and the KV mode. Without these two runs cannot be
//      compared, and this repository has argued repeatedly that comparing them
//      anyway is how benchmarks become fiction.
// ============================================================================
struct Provenance {
    char cpu[192];
    char os[64];
    char features[128];
    uint32_t logical  = 0;
    uint32_t cores    = 0;
    uint32_t io_cores = 0;
    const char* revision = nullptr;
    const char* build = nullptr;
};

static void read_first_line_containing(const char* path, const char* needle,
                                       char* out, size_t cap) noexcept {
    out[0] = '\0';
    std::FILE* f = std::fopen(path, "r");
    if (!f) return;
    char line[512];
    while (std::fgets(line, sizeof(line), f)) {
        if (needle && !std::strstr(line, needle)) continue;
        size_t n = std::strlen(line);
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n >= cap) n = cap - 1;
        std::memcpy(out, line, n);
        out[n] = '\0';
        break;
    }
    std::fclose(f);
}

static Provenance collect_provenance() noexcept {
    Provenance p{};
#if defined(_WIN32)
    std::snprintf(p.os, sizeof(p.os), "windows");
#else
    std::snprintf(p.os, sizeof(p.os), "unix");
#endif
    // The engine already probes CPUID and, on Linux, the topology. Use that rather
    // than re-deriving it from /proc/cpuinfo: two parsers of the same machine will
    // eventually disagree, and then the benchmark and the engine would be reporting
    // different hardware for the same run.
    const moksha::CpuFeatures& f = moksha::detect_cpu_features();
    if (f.brand[0] && f.arch_name[0]) {
        std::snprintf(p.cpu, sizeof(p.cpu), "%s (%s)", f.brand, f.arch_name);
    } else if (f.brand[0]) {
        std::snprintf(p.cpu, sizeof(p.cpu), "%s", f.brand);
    } else if (f.arch_name[0]) {
        std::snprintf(p.cpu, sizeof(p.cpu), "%s", f.arch_name);
    } else {
        // Fall back to the kernel's own string, and say where it came from.
        char line[192] = {0};
        read_first_line_containing("/proc/cpuinfo", "model name", line, sizeof(line));
        if (!line[0])
            read_first_line_containing("/proc/cpuinfo", "Hardware", line, sizeof(line));
        if (line[0]) {
            char* colon = std::strchr(line, ':');
            const char* v = colon ? colon + 1 : line;
            while (*v == ' ' || *v == '\t') ++v;
            // Bound the source explicitly. At -O1 the compiler can see that `v`
            // points into a 192-byte buffer and that "%s (procfs)" could therefore
            // need 201 bytes, so it refuses under -Werror=format-truncation; at -O3
            // it cannot see that far and the warning does not fire. The build must
            // not depend on which optimisation level is chosen.
            // Precision, not a second buffer: "%s" with an explicit maximum field
            // width tells the compiler exactly how many bytes can be written, so the
            // warning stops because the truncation is now deliberate and bounded
            // rather than because a smaller buffer happened to satisfy it.
            std::snprintf(p.cpu, sizeof(p.cpu), "%.150s (procfs)", v);
        } else {
            std::snprintf(p.cpu, sizeof(p.cpu), "unknown");
        }
    }
    p.logical  = f.logical_cpus;
    p.cores    = f.physical_compute_cores;
    p.io_cores = f.io_efficiency_cores;
    p.features[0] = '\0';
    if (f.has_avx2)      std::strncat(p.features, "avx2 ", sizeof(p.features) - std::strlen(p.features) - 1);
    if (f.has_fma3)      std::strncat(p.features, "fma3 ", sizeof(p.features) - std::strlen(p.features) - 1);
    if (f.has_f16c)      std::strncat(p.features, "f16c ", sizeof(p.features) - std::strlen(p.features) - 1);
    if (f.has_avx_vnni)  std::strncat(p.features, "avx-vnni ", sizeof(p.features) - std::strlen(p.features) - 1);
    if (f.has_neon)      std::strncat(p.features, "neon ", sizeof(p.features) - std::strlen(p.features) - 1);
    if (f.has_arm_dotprod) std::strncat(p.features, "dotprod ", sizeof(p.features) - std::strlen(p.features) - 1);
    if (f.has_arm_i8mm)  std::strncat(p.features, "i8mm ", sizeof(p.features) - std::strlen(p.features) - 1);
    if (p.features[0]) p.features[std::strlen(p.features) - 1] = '\0';  // drop trailing space
    p.revision = MOKSHA_GIT_REVISION;
    p.build    = MOKSHA_BUILD_FLAGS;
    return p;
}

static void print_provenance(const Provenance& p) noexcept {
    std::printf("  ---- provenance (what measured this) ----\n");
    std::printf("      cpu      : %s\n", p.cpu);
    std::printf("      os       : %s\n", p.os);
    // Rule 1 in practice: an undetermined count prints as "unknown", never 0.
    if (p.logical > 0) std::printf("      logical  : %u\n", p.logical);
    else               std::printf("      logical  : unknown\n");
    if (p.cores > 0)   std::printf("      compute  : %u physical (P+E, SMT deduplicated)\n", p.cores);
    else               std::printf("      compute  : unknown\n");
    if (p.io_cores > 0) std::printf("      io-cores : %u\n", p.io_cores);
    std::printf("      features : %s\n", p.features[0] ? p.features : "none detected");
    std::printf("      revision : %s\n",
                (p.revision && p.revision[0]) ? p.revision : "unknown (built outside git)");
    std::printf("      build    : %s\n",
                (p.build && p.build[0]) ? p.build : "unknown");
    std::printf("      note     : timings on a shared or virtualised host are not "
                "comparable to bare metal.\n");
}

void print_usage(const char* argv0) {
    std::printf(
        "usage: %s [options]\n"
        "  --model <path>         measure a GGUF (default: a synthesized MoE fixture)\n"
        "  --synthetic            ignore --model and measure the synthetic fixture\n"
        "  --emit-synthetic <p>   write the synthetic MoE fixture and exit\n"
        "  --eval-matrix          run the kernel/quantization matrix and exit\n"
        "  --pp <n>               prefill length in tokens (default 32)\n"
        "  --tg <n>               decode length in tokens (default 32)\n"
        "  --ctx <n>              override context length\n"
        "  --loop <n>             depth recurrence count (default 1)\n"
        "  --loop-layers <n>      loop only the first N layers\n"
        "  --loop-renorm          re-apply output_norm between loop passes\n"
        "  --repeat <n>           timed repetitions; 1 is discarded as warm-up\n"
        "                         (default %u). Reports median and IQR, not one pass.\n"
        "  --regime <resident|paged|both>  which I/O regimes to measure (default both)\n"
        "  --threads <n>          compute threads (default: engine auto-detect)\n"
        "  --slot-frac <f>        P-arena expert slot fraction (default: 1.0/0.35)\n"
        "  --ram-mb <n>           RAM budget in MiB (default: auto-detect)\n"
        "  --help                 this message\n"
        "\n"
        "Every option here is honoured. An unrecognized option is an error, not a\n"
        "no-op: a benchmark that silently ignores an argument measures the wrong thing.\n"
        "  --slot-frac/--regime: for RESIDENT the default is 1.0, for PAGED_ASYNC 0.35.\n",
        argv0, kDefaultRepeat);
}

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    const char* emit_path  = nullptr;
    bool use_synthetic     = false;
    bool eval_matrix       = false;
    uint32_t prompt_len    = 32;
    uint32_t gen_len       = 32;
    uint32_t ctx_override  = 0;     // 0 = per-test defaults
    uint32_t loop_count    = 0;     // 0 = engine default (1)
    uint32_t loop_layers   = 0;
    bool     loop_renorm   = false;
    uint32_t repeat        = kDefaultRepeat;
    uint32_t threads       = 0;     // 0 = engine auto-detect
    uint64_t ram_mb        = 0;     // 0 = auto-detect
    float    slot_frac     = -1.0f; // <0 = per-regime default
    int      regime_sel    = 0;     // 0 both, 1 resident only, 2 paged only

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        // Options that take a value are matched as a pair so a missing value is
        // reported as such rather than silently consuming the next flag.
        auto value = [&](const char* name) -> const char* {
            if (std::strcmp(a, name) != 0) return nullptr;
            if (i + 1 >= argc) {
                std::fprintf(stderr, "moksha-bench: %s requires a value\n", name);
                print_usage(argv[0]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
            print_usage(argv[0]);
            return 0;
        } else if (const char* v = value("--model")) {
            model_path = v;
        } else if (const char* v = value("--emit-synthetic")) {
            emit_path = v;
        } else if (!std::strcmp(a, "--synthetic")) {
            use_synthetic = true;
        } else if (!std::strcmp(a, "--eval-matrix")) {
            eval_matrix = true;
        } else if (const char* v = value("--pp")) {
            prompt_len = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (const char* v = value("--tg")) {
            gen_len = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (const char* v = value("--ctx")) {
            ctx_override = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (const char* v = value("--loop")) {
            loop_count = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (const char* v = value("--loop-layers")) {
            loop_layers = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--loop-renorm")) {
            loop_renorm = true;
        } else if (const char* v = value("--repeat")) {
            repeat = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            if (repeat == 0) {
                std::fprintf(stderr, "moksha-bench: --repeat must be >= 1\n");
                return 2;
            }
        } else if (const char* v = value("--threads")) {
            threads = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (const char* v = value("--ram-mb")) {
            ram_mb = std::strtoull(v, nullptr, 10);
        } else if (const char* v = value("--slot-frac")) {
            slot_frac = static_cast<float>(std::strtod(v, nullptr));
            if (!(slot_frac > 0.0f && slot_frac <= 1.0f)) {
                std::fprintf(stderr, "moksha-bench: --slot-frac must be in (0, 1]\n");
                return 2;
            }
        } else if (const char* v = value("--regime")) {
            if      (!std::strcmp(v, "resident")) regime_sel = 1;
            else if (!std::strcmp(v, "paged"))    regime_sel = 2;
            else if (!std::strcmp(v, "both"))     regime_sel = 0;
            else {
                std::fprintf(stderr, "moksha-bench: --regime must be resident, paged or both\n");
                return 2;
            }
        } else {
            // The whole point of N3. Until this branch existed, `--threads`,
            // `--regime`, `--slot-frac` and `--ram-mb` were accepted and discarded,
            // and three sweeps of --slot-frac in one analysis session produced three
            // identical runs that were read as "budget does not affect residency".
            // A dead argument is not a harmless argument: it manufactures evidence.
            std::fprintf(stderr, "moksha-bench: unrecognized option '%s'\n", a);
            print_usage(argv[0]);
            return 2;
        }
    }
    if (prompt_len == 0 || gen_len == 0) {
        std::fprintf(stderr, "moksha-bench: --pp and --tg must be >= 1\n");
        return 2;
    }

    // Provenance goes FIRST, before any number is printed, and on both paths.
    // A reader who sees a throughput figure must already know what produced it;
    // printing it afterwards makes it possible to quote the number and drop the
    // context, which is how benchmarks become fiction.
    const Provenance prov = collect_provenance();
    print_provenance(prov);

    if (eval_matrix) {
        return run_eval_matrix();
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

    double gemv_gbps = 0.0;   // read by the DRAM-triad block below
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

        for (int w = 0; w < 10; ++w) {
            kt.gemv_rows(moksha::GgmlType::Q4_K, wq.data(), xf.data(), xq.data(), nullptr, yf.data(), M, K, 0ULL, false);
        }
        // BEST OF N, not one sample. Measured on a shared 1-core VM, one pass of
        // this loop reported 9.31, 4.76 and 8.55 GB/s on three identical runs --
        // a 2x spread from scheduler interference alone. A single sample of this
        // number is not a measurement and must not be the basis of a roofline
        // claim; the best of N is the closest available estimate of what the
        // kernel does when it is not being preempted.
        constexpr int kIters = 200;
        double best_sec = 0.0;
        for (int rep = 0; rep < 7; ++rep) {
            const uint64_t t0 = moksha::pal::monotonic_ns();
            for (int it = 0; it < kIters; ++it) {
                kt.gemv_rows(moksha::GgmlType::Q4_K, wq.data(), xf.data(), xq.data(), nullptr, yf.data(), M, K, 0ULL, false);
            }
            const double sec = double(moksha::pal::monotonic_ns() - t0) * 1e-9;
            if (best_sec == 0.0 || sec < best_sec) best_sec = sec;
        }
        const double sec  = best_sec;
        const double gbps = (double(M * rb) * double(kIters)) / (sec * 1e9);
        const double gops = (2.0 * double(M * K) * double(kIters)) / (sec * 1e9);
        gemv_gbps = gbps;
        std::printf("  Q4_K GEMV (1 thread, best of 7): %.2f GB/s effective weight BW | %.2f GFLOP/s\n", gbps, gops);
    }

    // ------------------------------------------------------------------------
    // DRAM triad, the number the GEMV line above has to be read against.
    //
    // "Effective weight BW" is bytes of weights divided by wall time, so it can
    // only ever be a LOWER bound on what the kernel achieved: part of every row
    // was already in cache. Without a measured ceiling the figure invites the
    // wrong conclusion -- that the kernel is at roofline when it is at 94% of a
    // cache-resident ceiling and the real headroom is recomputation, or vice
    // versa. This is a streaming read whose working set is chosen larger than
    // any consumer L3, so it is bounded by memory, not by the kernel.
    //
    // It is a ceiling for READ bandwidth. Anything measured below it is not
    // "at roofline"; anything measured above it means the working set fit in
    // cache and the comparison does not apply.
    {
        // 4 buffers of 64 MiB = 256 MiB, well past consumer L3 (<= 32 MiB per CCD
        // on Zen3, 96 MiB on the X3D parts) and past what a VM slice usually gets.
        constexpr size_t kBufBytes = 64u << 20;
        constexpr size_t kN        = kBufBytes / sizeof(float);
        constexpr int    kIters    = 3;
        std::vector<float> a(kN, 1.0f), b(kN, 2.0f), c(kN, 0.0f);
        float* pa = a.data();
        float* pb = b.data();
        float* pc = c.data();
        auto triad_once = [&]() {
            for (size_t i = 0; i < kN; ++i) pc[i] = pa[i] + 2.0f * pb[i];
        };
        triad_once();   // fault the pages in and populate cache before timing
        double tsec = 0.0;
        for (int rep = 0; rep < 5; ++rep) {
            const uint64_t tt0 = moksha::pal::monotonic_ns();
            for (int it = 0; it < kIters; ++it) triad_once();
            const double sec = double(moksha::pal::monotonic_ns() - tt0) * 1e-9;
            if (tsec == 0.0 || sec < tsec) tsec = sec;
        }
        // c[i] = a[i] + 2*b[i]: two reads plus one write per element. Both
        // figures are reported, because the weight-streaming kernel only READS --
        // comparing it against the read+write total would understate how close it
        // is to the limit it is actually subject to.
        const double rd_bytes  = double(kN) * sizeof(float) * 2.0 * double(kIters);
        const double tot_bytes = double(kN) * sizeof(float) * 3.0 * double(kIters);
        const double tgbps     = tot_bytes / (tsec * 1e9);
        const double rgbps     = rd_bytes / (tsec * 1e9);
        std::printf("  DRAM stream (1 thread, best of 5): %.2f GB/s read+write | %.2f GB/s read | "
                    "%.0f MiB working set\n", tgbps, rgbps,
                    double(4 * kBufBytes) / (1024.0 * 1024.0));
        const double ratio = gemv_gbps / (rgbps > 0.0 ? rgbps : 1.0);
        // Whether the GEMV microbenchmark above can be memory-bound at all depends
        // entirely on whether its weights fit in cache, and that is a property of
        // the fixture (512 rows x 2048 cols of Q4_K), not of the kernel under test.
        const double gemv_mib = double(512 * 2048 / 256 * 144) / (1024.0 * 1024.0);
        std::printf("  Q4_K GEMV above streams %.2f MiB of weights -- %s\n", gemv_mib,
                    gemv_mib < 8.0 ? "L2-RESIDENT, so that figure is a cache throughput, not DRAM"
                                   : "large enough to reach DRAM");
        std::printf("  GEMV as a fraction of the read ceiling: %.0f%%%s\n", ratio * 100.0,
                    ratio > 100.0 ? "  -- above 100%, which is the proof that the GEMV fixture "
                                    "does not reach DRAM: do not cite it as a memory-bandwidth result"
                                  : "");
        std::printf("  A model whose weights do not fit in L3 is bounded by the read ceiling above, "
                    "not by the GEMV kernel. Optimising instruction selection moves the first number; "
                    "only prefetch and cache policy move the second.\n");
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

    const moksha_io_regime_t regimes[2] = {MOKSHA_IO_RESIDENT, MOKSHA_IO_PAGED_ASYNC};
    for (moksha_io_regime_t reg : regimes) {
        if (regime_sel == 1 && reg != MOKSHA_IO_RESIDENT) continue;
        if (regime_sel == 2 && reg != MOKSHA_IO_PAGED_ASYNC) continue;

        RegimeSamples acc;
        uint32_t n_effective = 0;
        moksha_config_t eff_cfg{};
        uint32_t eff_ctx = 0;
        uint32_t eff_layers = 0;

        // rep 0 is warm-up and is discarded. With --repeat 1 there is nothing to
        // discard, so rep 0 is measured and the report says n=1 and refuses to quote
        // an IQR -- printing an interval from one point would be the same mistake in
        // a new costume.
        const bool have_warmup = repeat > 1;
        for (uint32_t rep = 0; rep < repeat; ++rep) {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime            = reg;
            cfg.expert_slot_fraction = (slot_frac > 0.0f)
                                           ? slot_frac
                                           : ((reg == MOKSHA_IO_PAGED_ASYNC) ? 0.35f : 1.0f);
            if (threads > 0)   cfg.n_compute_threads = threads;
            if (ram_mb > 0)    cfg.ram_budget_bytes = ram_mb * (1ULL << 20);
            cfg.kv_mode              = MOKSHA_KV_TURBO4;
            if (ctx_override) cfg.max_seq_len = ctx_override;
            if (loop_count)   cfg.loop_count  = loop_count;
            if (loop_layers)  cfg.loop_mid_layers = loop_layers;
            if (loop_renorm)  cfg.loop_renorm = true;

            moksha_context_t* ctx = nullptr;
            const moksha_status_t st = moksha_open(model_path, &cfg, &ctx);
            if (st != MOKSHA_OK) {
                // Say WHY. The old message was "moksha_open failed on <path>", which
                // discarded the one piece of information the engine had gone to the
                // trouble of producing.
                std::fprintf(stderr, "moksha-bench: open failed on %s: %s (%s)\n",
                             model_path, moksha_status_string(st),
                             moksha_last_error(nullptr));
                if (use_synthetic) (void)std::remove(synth_file);
                return 1;
            }
            if (rep == 0) {
                eff_cfg    = cfg;
                eff_ctx    = moksha_max_context(ctx);
                eff_layers = moksha_effective_layers(ctx);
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

            moksha_stats_t stats{};
            moksha_get_stats(ctx, &stats);
            moksha_close(ctx);

            if (rep == 0 && have_warmup) continue;   // discarded, deliberately

            ++n_effective;
            acc.pp_tok_s.add(1000.0 * static_cast<double>(stats.prefill_tokens) /
                             (stats.prefill_ms + 1e-9));
            acc.tg_tok_s.add(1000.0 * static_cast<double>(stats.decode_tokens) /
                             (stats.decode_ms + 1e-9));
            const unsigned long long routed = stats.physical_slot_hits + stats.physical_slot_misses;
            acc.miss_pct.add(routed ? (100.0 * static_cast<double>(stats.physical_slot_misses) /
                                       static_cast<double>(routed)) : 0.0);
            acc.cold_mb.add(static_cast<double>(stats.cold_bytes_read) / (1024.0 * 1024.0));
        }

        const char* label = (reg == MOKSHA_IO_RESIDENT) ? "RESIDENT   " : "PAGED_ASYNC";
        std::printf("  [%s] ctx=%u | loop x%u (%u passes/token, %u looped layers) | "
                    "pp%u / tg%u | n=%u (+1 warm-up)\n",
                    label, eff_ctx, loop_count ? loop_count : 1u, eff_layers, loop_layers,
                    prompt_len, gen_len, n_effective);
        std::printf("      slot-frac=%.2f threads=%u ram=%s\n",
                    eff_cfg.expert_slot_fraction,
                    eff_cfg.n_compute_threads,
                    ram_mb ? "explicit" : "auto");

        if (n_effective <= 1) {
            // One sample. Report it and say so. Quoting an IQR here would be
            // pretending to an uncertainty we did not measure.
            std::printf("      prefill %8.1f tok/s | decode %8.1f tok/s | misses %5.1f%% | cold %7.2f MB\n",
                        acc.pp_tok_s.median(), acc.tg_tok_s.median(),
                        acc.miss_pct.median(), acc.cold_mb.median());
            std::printf("      NOTE: single sample (--repeat %u). No dispersion is "
                        "reported, so no difference measured this way is\n"
                        "            distinguishable from run-to-run variation. Use "
                        "--repeat 5 or more to compare two configurations.\n", repeat);
        } else {
            std::printf("      prefill  median %8.1f tok/s  [p25 %.1f, p75 %.1f]  min %.1f max %.1f\n",
                        acc.pp_tok_s.median(), acc.pp_tok_s.p25(), acc.pp_tok_s.p75(),
                        acc.pp_tok_s.lo(), acc.pp_tok_s.hi());
            std::printf("      decode   median %8.1f tok/s  [p25 %.1f, p75 %.1f]  min %.1f max %.1f\n",
                        acc.tg_tok_s.median(), acc.tg_tok_s.p25(), acc.tg_tok_s.p75(),
                        acc.tg_tok_s.lo(), acc.tg_tok_s.hi());
            std::printf("      misses   median %5.1f%%       cold read median %.2f MB\n",
                        acc.miss_pct.median(), acc.cold_mb.median());
            const double med = acc.tg_tok_s.median();
            const double iqr = acc.tg_tok_s.p75() - acc.tg_tok_s.p25();
            if (med > 0.0) {
                std::printf("      decode IQR is %.1f%% of the median -- a difference "
                            "smaller than this is not a difference.\n",
                            100.0 * iqr / med);
            }
        }
        (void)eff_layers;
    }

    if (use_synthetic) (void)std::remove(synth_file);
    return 0;
}
