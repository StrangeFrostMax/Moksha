#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/core/threadpool.h"
#include "src/kernels/dispatch.h"
#include "src/kv/kv_cache.h"
#include "src/kv/turbo_roto_kv.h"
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

int main() {
    std::printf("=== [KV Fidelity Gate] TurboQuant (turbo3) + Roto4/Roto3 Orthogonality & Needle MRR ===\n");

    // 1. Verify Exact Mathematical Orthogonality of R = (1/sqrt(c)) H S and R^-1 = S (1/sqrt(c)) H
    //    across BOTH power-of-two (64, 128, 256) and composite non-power-of-two (96 = 64+32, 80 = 64+16)!
    for (uint32_t dim : {64u, 80u, 96u, 128u, 256u}) {
        std::vector<float> q(dim), k(dim), q_rot(dim), k_rot(dim), q_rec(dim);
        moksha::SplitMix64 rng(0x13579BDFULL + dim);
        for (uint32_t i = 0; i < dim; ++i) {
            q[i] = (rng.next_f32_01() * 2.0f - 1.0f);
            k[i] = (rng.next_f32_01() * 2.0f - 1.0f);
        }
        // Inject realistic massive channel outlier (e.g. Qwen/Llama RoPE outlier channel = 25.0!)
        q[3] = 24.5f;
        k[3] = -19.2f;

        const uint64_t seed = moksha::make_kv_head_seed(3, 1);
        moksha::turbo_rotate(q.data(), q_rot.data(), dim, seed);
        moksha::turbo_rotate(k.data(), k_rot.data(), dim, seed);
        moksha::turbo_unrotate(q_rot.data(), q_rec.data(), dim, seed);

        float max_inv_err = 0.0f;
        double dot_orig = 0.0, dot_rot = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const float err = std::fabs(q[i] - q_rec[i]);
            if (err > max_inv_err) max_inv_err = err;
            dot_orig += static_cast<double>(q[i]) * static_cast<double>(k[i]);
            dot_rot  += static_cast<double>(q_rot[i]) * static_cast<double>(k_rot[i]);
        }
        const double ip_err = std::fabs(dot_orig - dot_rot);
        CHECK(max_inv_err < 1e-4f && ip_err < 1e-3,
              "FWHT R / R^-1 orthogonality or inner-product preservation failed!");
    }
    std::printf("  [PASS] FWHT R / R^-1 orthogonality & inner-product invariance exact across dims {64,80,96,128,256}\n");

    // 2. 512-Token Multi-Head Needle-in-a-Haystack Associative Retrieval MRR Benchmark!
    //    Embed 32 random associative needles across a 512-token context with massive channel outliers,
    //    and compare Exact FP16 vs ROTO4 (3.56x), ROTO3 (4.57x), and TURBO3 (5.12x + QJL)!
    constexpr uint32_t kSeqLen   = 512;
    constexpr uint32_t kHeadDim  = 128;
    constexpr uint32_t kNHeads   = 4;
    constexpr uint32_t kNKvHeads = 2;
    constexpr uint32_t kTrials   = 32;

    moksha::ModelHParams hp{};
    hp.n_layers   = 1;
    hp.n_heads    = kNHeads;
    hp.n_kv_heads = kNKvHeads;
    hp.head_dim   = kHeadDim;
    hp.d_model    = kNHeads * kHeadDim;

    moksha::ThreadPool pool;
    CHECK(pool.init(2), "ThreadPool init");
    const moksha::KernelTable& kernels = moksha::get_optimal_kernels();

    // Generate haystack keys & values with strong channel outliers (destroys naive uniform Q4_0!),
    // normalized per-head to realistic constant L2 radius (sqrt(d)) so Exact FP16 needle MRR = 1.0000!
    std::vector<float> hay_k(kSeqLen * kNKvHeads * kHeadDim);
    std::vector<float> hay_v(kSeqLen * kNKvHeads * kHeadDim);
    moksha::SplitMix64 rng(0x20261201ULL);
    for (size_t i = 0; i < hay_k.size(); ++i) {
        hay_k[i] = (rng.next_f32_01() * 2.0f - 1.0f);
        hay_v[i] = (rng.next_f32_01() * 2.0f - 1.0f);
    }
    const float target_norm = std::sqrt(static_cast<float>(kHeadDim));
    for (uint32_t t = 0; t < kSeqLen; ++t) {
        for (uint32_t kh = 0; kh < kNKvHeads; ++kh) {
            float* kvp = &hay_k[(t * kNKvHeads + kh) * kHeadDim];
            // Inject 12x channel outlier anisotropy on channels 0 & 17 BEFORE L2-normalization!
            kvp[0]  *= 12.0f;
            kvp[17] *= 10.0f;
            float sq = 0.0f;
            for (uint32_t d = 0; d < kHeadDim; ++d) sq += kvp[d] * kvp[d];
            const float scale = target_norm / std::sqrt(sq + 1e-12f);
            for (uint32_t d = 0; d < kHeadDim; ++d) kvp[d] *= scale;
        }
    }

    auto eval_mode = [&](moksha_kv_mode_t mode, std::vector<float>& out_all, size_t* out_bytes,
                         double* out_mrr) -> bool {
        moksha::StaticArena arena;
        if (!arena.init(16ULL << 20)) return false;
        moksha::KvCache kv;
        if (!kv.init(hp, kSeqLen, mode, arena)) return false;
        *out_bytes = kv.footprint_bytes();

        for (uint32_t t = 0; t < kSeqLen; ++t) {
            kv.store_kv(0, t, hay_k.data() + t * kNKvHeads * kHeadDim,
                        hay_v.data() + t * kNKvHeads * kHeadDim);
            kv.advance_pos(1);
        }

        out_all.resize(kTrials * hp.d_model);
        double sum_rr = 0.0;

        for (uint32_t tr = 0; tr < kTrials; ++tr) {
            const uint32_t needle_pos = 17 + tr * 15; // Spread needles across [17 .. 482]
            std::vector<float> q(hp.d_model);
            // Construct query aligned with needle_pos key (scaled for sharp retrieval)
            for (uint32_t h = 0; h < kNHeads; ++h) {
                const uint32_t kh = h / (kNHeads / kNKvHeads);
                const float* nk   = hay_k.data() + (needle_pos * kNKvHeads + kh) * kHeadDim;
                for (uint32_t d = 0; d < kHeadDim; ++d) {
                    q[h * kHeadDim + d] = nk[d] * 2.2f;
                }
            }

            float* attn_out = out_all.data() + tr * hp.d_model;
            kv.attention_decode(0, kSeqLen - 1, kernels, pool, q.data(), attn_out);

            // Rank retrieved attention output against all 512 candidate values to compute exact MRR!
            std::vector<float> sims(kSeqLen, 0.0f);
            for (uint32_t t = 0; t < kSeqLen; ++t) {
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (uint32_t h = 0; h < kNHeads; ++h) {
                    const uint32_t kh = h / (kNHeads / kNKvHeads);
                    const float* vt   = hay_v.data() + (t * kNKvHeads + kh) * kHeadDim;
                    const float* ao   = attn_out + h * kHeadDim;
                    for (uint32_t d = 0; d < kHeadDim; ++d) {
                        dot += static_cast<double>(ao[d]) * static_cast<double>(vt[d]);
                        na  += static_cast<double>(ao[d]) * static_cast<double>(ao[d]);
                        nb  += static_cast<double>(vt[d]) * static_cast<double>(vt[d]);
                    }
                }
                sims[t] = static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
            }
            uint32_t rank = 1;
            for (uint32_t t = 0; t < kSeqLen; ++t) {
                if (t != needle_pos && sims[t] >= sims[needle_pos]) rank++;
            }
            sum_rr += 1.0 / static_cast<double>(rank);
        }

        *out_mrr = sum_rr / static_cast<double>(kTrials);

        // Also verify KVFetch 16-bit positional key-sketch index recalls exact needle in top-16!
        if (mode == MOKSHA_KV_ROTO4) {
            const uint32_t test_pos = 137;
            float q_rot[kHeadDim];
            moksha::turbo_rotate(hay_k.data() + (test_pos * kNKvHeads + 0) * kHeadDim,
                                 q_rot, kHeadDim, moksha::make_kv_head_seed(0, 0));
            uint32_t top_pos[16];
            const uint32_t n_top = kv.fetch_index().top_matching_positions(0, 0, kSeqLen, q_rot, kHeadDim, 16, top_pos);
            bool found = false;
            for (uint32_t i = 0; i < n_top; ++i) {
                if (top_pos[i] == test_pos) found = true;
            }
            if (!found) return false;
        }
        return true;
    };

    std::vector<float> ref_fp16, out_r4, out_t4, out_r3, out_t3;
    size_t b_fp16 = 0, b_r4 = 0, b_t4 = 0, b_r3 = 0, b_t3 = 0;
    double mrr_fp16 = 0.0, mrr_r4 = 0.0, mrr_t4 = 0.0, mrr_r3 = 0.0, mrr_t3 = 0.0;

    CHECK(eval_mode(MOKSHA_KV_FP16,   ref_fp16, &b_fp16, &mrr_fp16), "FP16 eval");
    CHECK(eval_mode(MOKSHA_KV_ROTO4,  out_r4,   &b_r4,   &mrr_r4),   "ROTO4 eval");
    CHECK(eval_mode(MOKSHA_KV_TURBO4, out_t4,   &b_t4,   &mrr_t4),   "TURBO4 eval");
    CHECK(eval_mode(MOKSHA_KV_ROTO3,  out_r3,   &b_r3,   &mrr_r3),   "ROTO3 eval");
    CHECK(eval_mode(MOKSHA_KV_TURBO3, out_t3,   &b_t3,   &mrr_t3),   "TURBO3 eval");

    auto global_cos = [&](const std::vector<float>& v) -> float {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < v.size(); ++i) {
            dot += static_cast<double>(ref_fp16[i]) * static_cast<double>(v[i]);
            na  += static_cast<double>(ref_fp16[i]) * static_cast<double>(ref_fp16[i]);
            nb  += static_cast<double>(v[i]) * static_cast<double>(v[i]);
        }
        return static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
    };

    const float cos_r4 = global_cos(out_r4);
    const float cos_t4 = global_cos(out_t4);
    const float cos_r3 = global_cos(out_r3);
    const float cos_t3 = global_cos(out_t3);

    std::printf("  [KV] FP16   : %6zu B (1.00x) | Needle MRR = %.4f\n", b_fp16, mrr_fp16);
    std::printf("  [KV] ROTO4  : %6zu B (%.2fx) | Needle MRR = %.4f | cos_vs_fp16 = %.6f\n",
                b_r4, double(b_fp16) / double(b_r4), mrr_r4, cos_r4);
    std::printf("  [KV] TURBO4 : %6zu B (%.2fx) | Needle MRR = %.4f | cos_vs_fp16 = %.6f (Per-Head Sigma + 4b Lloyd-Max)\n",
                b_t4, double(b_fp16) / double(b_t4), mrr_t4, cos_t4);
    std::printf("  [KV] ROTO3  : %6zu B (%.2fx) | Needle MRR = %.4f | cos_vs_fp16 = %.6f\n",
                b_r3, double(b_fp16) / double(b_r3), mrr_r3, cos_r3);
    std::printf("  [KV] TURBO3 : %6zu B (%.2fx) | Needle MRR = %.4f | cos_vs_fp16 = %.6f\n",
                b_t3, double(b_fp16) / double(b_t3), mrr_t3, cos_t3);

    // Note: Max (1960) 3-bit Gaussian Lloyd-Max theoretical ceiling is sqrt(1 - 0.03454) = 0.98258!
    CHECK(b_t4 < b_r4, "TURBO4 must consume strictly fewer bytes than symmetric ROTO4");
    CHECK(mrr_r4 >= 0.99 && cos_r4 > 0.99f,  "ROTO4 Needle MRR / cosine below threshold");
    CHECK(mrr_t4 >= 0.99 && cos_t4 > 0.982f, "TURBO4 Needle MRR / cosine below threshold");
    CHECK(mrr_r3 >= 0.99 && cos_r3 > 0.980f, "ROTO3 Needle MRR / cosine below 3-bit theoretical bound");
    CHECK(mrr_t3 >= 0.99 && cos_t3 > 0.980f, "TURBO3 Needle MRR / cosine below 3-bit theoretical bound");

    // 3. End-to-End Dense Ping-Pong Streaming (32B Unaligned GGUF!) + TURBO4 KV Gate B Parity!
    {
        const std::string dense_path = moksha::test::temp_file_path("moksha_dense_unaligned32.gguf");
        moksha::test::SynthModelSpec dspec{};
        dspec.arch              = "qwen3";
        dspec.n_layers          = 8;
        dspec.d_model           = 256;
        dspec.n_heads           = 4;
        dspec.n_kv_heads        = 2;
        dspec.head_dim_override = 64;
        dspec.n_ff              = 768;
        dspec.n_experts         = 0; // Pure Dense LLM!
        dspec.include_qk_norm   = true;
        dspec.include_mtp       = true;
        dspec.weight_type       = moksha::GgmlType::Q4_K;
        dspec.file_alignment    = 32; // Exercise 32B unaligned community GGUF envelope + lead_pad!
        CHECK(moksha::test::write_synthetic_model_gguf(dense_path.c_str(), dspec),
              "write unaligned 32B Dense GGUF failed");

        const int32_t prompt[8] = {1, 14, 29, 43, 58, 72, 86, 101};
        auto run_dense = [&](moksha_io_regime_t reg, float frac, moksha_kv_mode_t kvm,
                             std::vector<float>& out_lgt, moksha_stats_t* out_st) -> bool {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime            = reg;
            cfg.expert_slot_fraction = frac;
            cfg.kv_mode              = kvm;
            cfg.max_seq_len          = 512;

            moksha_context_t* ctx = nullptr;
            if (moksha_open(dense_path.c_str(), &cfg, &ctx) != MOKSHA_OK) return false;
            out_lgt.resize(moksha_vocab_size(ctx));
            if (moksha_prefill(ctx, prompt, 8, out_lgt.data()) != MOKSHA_OK) {
                moksha_close(ctx);
                return false;
            }
            moksha_sample_params_t sp;
            moksha_default_sample_params(&sp);
            sp.temperature = 0.0f;
            int32_t accepted[8];
            int32_t cur = moksha_sample(ctx, out_lgt.data(), &sp, nullptr, 0);
            for (int step = 0; step < 4; ++step) {
                const int32_t n_acc = moksha_decode_speculative(ctx, cur, &sp, accepted, 8);
                if (n_acc <= 0) { moksha_close(ctx); return false; }
                cur = accepted[n_acc - 1];
            }
            if (moksha_decode_step(ctx, cur, out_lgt.data()) != MOKSHA_OK) {
                moksha_close(ctx);
                return false;
            }
            moksha_get_stats(ctx, out_st);
            moksha_close(ctx);
            return true;
        };

        std::vector<float> lgt_reg, lgt_pp25, lgt_pp0;
        moksha_stats_t st_reg{}, st_pp25{}, st_pp0{};
        CHECK(run_dense(MOKSHA_IO_PAGED_ASYNC, 1.0f,   MOKSHA_KV_TURBO4, lgt_reg,  &st_reg),  "Dense regular arena");
        CHECK(run_dense(MOKSHA_IO_PAGED_ASYNC, 0.25f,  MOKSHA_KV_TURBO4, lgt_pp25, &st_pp25), "Dense Ping-Pong 25%");
        CHECK(run_dense(MOKSHA_IO_PAGED_ASYNC, 0.005f, MOKSHA_KV_TURBO4, lgt_pp0,  &st_pp0),  "Dense Ping-Pong 0%");

        CHECK(std::memcmp(lgt_reg.data(), lgt_pp25.data(), lgt_reg.size() * sizeof(float)) == 0,
              "Dense Ping-Pong (25% pinned) vs Regular must have 0-BYTE LOGIT DIFF!");
        CHECK(std::memcmp(lgt_reg.data(), lgt_pp0.data(), lgt_reg.size() * sizeof(float)) == 0,
              "Dense Ping-Pong (0% pinned) vs Regular must have 0-BYTE LOGIT DIFF!");
        CHECK(st_pp25.arena_bytes_used < st_reg.arena_bytes_used &&
              st_pp0.arena_bytes_used  < st_pp25.arena_bytes_used &&
              st_pp0.cold_bytes_read   > 0,
              "Dense Ping-Pong must strictly reduce StaticArena RAM footprint and stream cold FFN bytes!");

        std::printf("  [PASS] Dense Ping-Pong (32B unaligned GGUF + TURBO4): Regular=%llu KB -> 25%%=%llu KB -> 0%%=%llu KB | 0-BYTE LOGIT DIFF!\n",
                    static_cast<unsigned long long>(st_reg.arena_bytes_used / 1024),
                    static_cast<unsigned long long>(st_pp25.arena_bytes_used / 1024),
                    static_cast<unsigned long long>(st_pp0.arena_bytes_used / 1024));
        (void)std::remove(dense_path.c_str());
    }

    pool.shutdown();
    std::printf("=== ALL KV COMPRESSION FIDELITY & NEEDLE MRR GATES PASSED ===\n");
    return 0;
}
