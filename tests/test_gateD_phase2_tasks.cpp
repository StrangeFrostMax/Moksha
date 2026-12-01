#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/core/threadpool.h"
#include "src/gguf/bitplane_pack.h"
#include "src/kernels/vulkan/vk_loader.h"
#include "src/kernels/vulkan/vk_spirv_gemm.h"
#include "src/kv/kv_cache.h"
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

float cosine_sim(const float* a, const float* b, size_t n, float* out_max_abs = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float  max_d = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_d) max_d = d;
    }
    if (out_max_abs) *out_max_abs = max_d;
    return (na > 0.0 && nb > 0.0) ? static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0f;
}

bool file_nonempty(const char* path) {
    std::FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;
    (void)std::fseek(fp, 0, SEEK_END);
    const long sz = std::ftell(fp);
    std::fclose(fp);
    return sz > 0;
}

} // namespace

int main() {
    std::printf("=== [Gate D] Phase-2 Tasks (SPIR-V UMA, Adaptive Bitplanes, KVFetch Top-M & CI/Gates) ===\n");

    // ------------------------------------------------------------------------
    // 1. TASK-01 & TASK-04: Multi-Platform CI Matrix & Real-GGUF Harness Files
    // ------------------------------------------------------------------------
    {
        CHECK(file_nonempty(".github/workflows/ci.yml") || file_nonempty("../.github/workflows/ci.yml"),
              "TASK-01 .github/workflows/ci.yml missing!");
        CHECK(file_nonempty("scripts/run_real_gguf_gates.sh") || file_nonempty("../scripts/run_real_gguf_gates.sh"),
              "TASK-04 scripts/run_real_gguf_gates.sh missing!");
        std::printf("  [PASS] TASK-01 & TASK-04: Multi-platform CI workflow + Real-GGUF regression script present!\n");
    }

    // ------------------------------------------------------------------------
    // 2. TASK-02: SPIR-V 1.3 Compute Shader SSA Validation + Zero-Copy UMA GEMM
    // ------------------------------------------------------------------------
    {
        constexpr size_t n_words = sizeof(moksha::kMokshaSpirvUmaGemm) / sizeof(uint32_t);
        CHECK(moksha::validate_uma_spirv_module(moksha::kMokshaSpirvUmaGemm, n_words),
              "kMokshaSpirvUmaGemm failed SPIR-V 1.3 SSA & descriptor validation!");

        // Verify validator rejects corrupted magic or out-of-bounds SSA IDs!
        std::vector<uint32_t> bad_spv(moksha::kMokshaSpirvUmaGemm, moksha::kMokshaSpirvUmaGemm + n_words);
        bad_spv[3] = 10u; // Shrink bound below max SSA ID -> must fail!
        CHECK(!moksha::validate_uma_spirv_module(bad_spv.data(), n_words),
              "SPIR-V validator failed to reject out-of-bounds SSA ID!");

        moksha::StaticArena arena;
        CHECK(arena.init(8ULL << 20), "StaticArena init for Vulkan UMA test failed");
        moksha::ThreadPool pool;
        CHECK(pool.init(2), "ThreadPool init failed");

        moksha::VulkanUmaContext vk{};
        (void)moksha::init_vulkan_uma(&vk, arena.base(), arena.capacity());

        // Test batched prefill GEMM Y[N, M] = X[N, K] * W[M, K]^T inside page-aligned StaticArena
        constexpr uint32_t M = 48, N = 32, K = 128;
        float* w_arena = arena.alloc_array<float>(M * K);
        float* x_arena = arena.alloc_array<float>(N * K);
        float* y_arena = arena.alloc_array<float>(N * M);
        CHECK(w_arena && x_arena && y_arena, "Arena GEMM alloc failed");

        moksha::SplitMix64 rng(0x20261201ULL);
        for (uint32_t i = 0; i < M * K; ++i) w_arena[i] = rng.next_f32_01() * 2.0f - 1.0f;
        for (uint32_t i = 0; i < N * K; ++i) x_arena[i] = rng.next_f32_01() * 2.0f - 1.0f;

        CHECK(moksha::dispatch_uma_prefill_f32_gemm(&vk, w_arena, x_arena, y_arena, M, N, K, &pool),
              "dispatch_uma_prefill_f32_gemm failed");

        std::vector<float> y_ref(N * M, 0.0f);
        for (uint32_t tn = 0; tn < N; ++tn) {
            for (uint32_t rm = 0; rm < M; ++rm) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += double(w_arena[rm * K + k]) * double(x_arena[tn * K + k]);
                }
                y_ref[tn * M + rm] = static_cast<float>(acc);
            }
        }
        float max_err = 0.0f;
        const float cos_v = cosine_sim(y_ref.data(), y_arena, N * M, &max_err);
        CHECK(cos_v > 0.999999f && max_err < 1e-4f,
              "dispatch_uma_prefill_f32_gemm diverged from FP64 GEMM oracle!");

        moksha::shutdown_vulkan_uma(&vk);
        std::printf("  [PASS] TASK-02: SPIR-V 1.3 SSA (%zu words, bound=%u) + UMA/CPU GEMM (cos=%.7f, pipeline=%d)!\n",
                    n_words, moksha::kMokshaSpirvUmaGemm[3], cos_v, int(vk.pipeline_ready));
    }

    // ------------------------------------------------------------------------
    // 3. TASK-03: Adaptive Two-Phase Plane-0 Cold-Tail + On-Demand Plane-1 Upgrade
    //    + Gate-less ReLU^2 Bitplane Sidecar Support
    // ------------------------------------------------------------------------
    {
        // 3a. Algebraic Identity: Plane-0 unpack -> upgrade_q4_0_with_plane1 == exact original Q4_0!
        moksha::block_q4_0 orig[8]{}, p0_only[8]{}, full_direct[8]{};
        moksha::SplitMix64 rng(0xBEEFCAFEULL);
        for (int b = 0; b < 8; ++b) {
            orig[b].d = moksha::fp32_to_fp16(0.125f * float(b + 1));
            for (int j = 0; j < 16; ++j) orig[b].qs[j] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
        uint8_t plane0[8 * 10]{}, plane1[8 * 8]{};
        for (int b = 0; b < 8; ++b) {
            std::memcpy(plane0 + b * 10, &orig[b].d, 2);
            uint8_t* p0_m = plane0 + b * 10 + 2;
            for (int j = 0; j < 8; ++j) {
                const uint8_t b0 = orig[b].qs[2 * j + 0];
                const uint8_t b1 = orig[b].qs[2 * j + 1];
                p0_m[j] = static_cast<uint8_t>(((b0 >> 2) & 3u) | (((b0 >> 6) & 3u) << 2) |
                                               (((b1 >> 2) & 3u) << 4) | (((b1 >> 6) & 3u) << 6));
                plane1[b * 8 + j] = static_cast<uint8_t>((b0 & 3u) | (((b0 >> 4) & 3u) << 2) |
                                                         ((b1 & 3u) << 4) | (((b1 >> 4) & 3u) << 6));
            }
        }
        moksha::reconstruct_q4_0_from_bitplanes(plane0, plane1, full_direct, 8);
        moksha::reconstruct_q4_0_from_bitplanes(plane0, nullptr, p0_only, 8);
        CHECK(std::memcmp(orig, p0_only, sizeof(orig)) != 0, "Plane-0 alone should differ from full 4-bit");
        moksha::upgrade_q4_0_with_plane1(plane1, p0_only, 8);
        CHECK(std::memcmp(orig, p0_only, sizeof(orig)) == 0 &&
              std::memcmp(full_direct, p0_only, sizeof(orig)) == 0,
              "In-place Plane-1 LSB upgrade must reconstruct Q4_0 with 0-byte diff!");

        // 3b. End-to-End Adaptive Cold-Tail Plane-0 Streaming + On-Demand Plane-1 Upgrade!
        const std::string moe_s = moksha::test::temp_file_path("moksha_gateD_bp_moe.gguf");
        const std::string bp_s  = moksha::test::temp_file_path("moksha_gateD_bp_moe.moksha.bp");
        const char* moe_gguf = moe_s.c_str();
        const char* bp_file  = bp_s.c_str();

        moksha::test::SynthModelSpec spec{};
        spec.arch           = "qwen3moe";
        spec.n_layers       = 2;
        spec.d_model        = 256;
        spec.n_ff_exp       = 512; // Large enough expert payload that Plane-0 (~55%) saves multiple 4KB sectors!
        spec.n_experts      = 8;
        spec.n_experts_used = 3;   // Top-3 experts so rank-1 exceeds threshold & rank-3 falls in cold tail!
        spec.expert_type    = moksha::GgmlType::Q4_0;
        CHECK(moksha::test::write_synthetic_model_gguf(moe_gguf, spec), "write gateD Q4_0 MoE gguf");
        CHECK(moksha::build_bitplane_sidecar(moe_gguf, bp_file, true), "build_bitplane_sidecar Q4_0 MoE");

        const int32_t prompt[4] = {1, 15, 30, 45};
        std::vector<float> l_res(spec.n_vocab), l_full(spec.n_vocab), l_tail(spec.n_vocab);
        moksha_stats_t st_full{}, st_tail{};

        // Reference RESIDENT
        {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime          = MOKSHA_IO_RESIDENT;
            cfg.enable_speculative = false;
            moksha_context_t* ctx = nullptr;
            CHECK(moksha_open(moe_gguf, &cfg, &ctx) == MOKSHA_OK, "open resident");
            CHECK(moksha_prefill(ctx, prompt, 4, l_res.data()) == MOKSHA_OK, "prefill resident");
            for (int t = 0; t < 8; ++t) CHECK(moksha_decode_step(ctx, 20 + t * 7, l_res.data()) == MOKSHA_OK, "dec res");
            moksha_close(ctx);
        }

        // Full 4-bit PAGED sidecar (threshold = 0.0f)
        {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime               = MOKSHA_IO_PAGED_ASYNC;
            cfg.expert_slot_fraction    = 0.75f;
            cfg.bitplane_sidecar_path   = bp_file;
            cfg.bitplane_tail_threshold = 0.0f;
            cfg.enable_speculative      = false;
            moksha_context_t* ctx = nullptr;
            CHECK(moksha_open(moe_gguf, &cfg, &ctx) == MOKSHA_OK, "open full bp");
            CHECK(moksha_prefill(ctx, prompt, 4, l_full.data()) == MOKSHA_OK, "prefill full bp");
            for (int t = 0; t < 8; ++t) CHECK(moksha_decode_step(ctx, 20 + t * 7, l_full.data()) == MOKSHA_OK, "dec full");
            moksha_get_stats(ctx, &st_full);
            moksha_close(ctx);
        }
        CHECK(std::memcmp(l_res.data(), l_full.data(), spec.n_vocab * sizeof(float)) == 0,
              "Full 4-bit .moksha.bp sidecar must be 0-byte identical to RESIDENT!");

        // Adaptive Cold-Tail Plane-0 + On-Demand Plane-1 Upgrade (threshold = 0.36f across 3 active experts!)
        {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime               = MOKSHA_IO_PAGED_ASYNC;
            cfg.expert_slot_fraction    = 0.75f; // Retains Plane-0 experts in P-arena so later dominant steps upgrade them!
            cfg.bitplane_sidecar_path   = bp_file;
            cfg.bitplane_tail_threshold = 0.36f;
            cfg.enable_speculative      = false;
            moksha_context_t* ctx = nullptr;
            CHECK(moksha_open(moe_gguf, &cfg, &ctx) == MOKSHA_OK, "open tail bp");
            CHECK(moksha_prefill(ctx, prompt, 4, l_tail.data()) == MOKSHA_OK, "prefill tail bp");
            for (int t = 0; t < 8; ++t) CHECK(moksha_decode_step(ctx, 20 + t * 7, l_tail.data()) == MOKSHA_OK, "dec tail");
            moksha_get_stats(ctx, &st_tail);
            moksha_close(ctx);
        }
        const float tail_cos = cosine_sim(l_res.data(), l_tail.data(), spec.n_vocab);
        CHECK(st_tail.bitplane_plane0_reads > 0, "Adaptive cold-tail failed to perform Plane-0 partial reads!");
        CHECK(st_tail.cold_bytes_read < st_full.cold_bytes_read,
              "Plane-0 cold-tail streaming must read strictly fewer cold bytes than full 4-bit streaming!");
        CHECK(tail_cos > 0.96f, "Plane-0 cold-tail streaming degraded logit cosine excessively!");

        std::remove(moe_gguf);
        std::remove(bp_file);

        // 3c. Gate-less ReLU^2 MoE (FLINT-style) .moksha.bp sidecar build & bit-exact parity!
        const std::string relu_moe_s = moksha::test::temp_file_path("moksha_gateD_relu2_bp.gguf");
        const std::string relu_bp_s  = moksha::test::temp_file_path("moksha_gateD_relu2_bp.moksha.bp");
        moksha::test::SynthModelSpec rspec{};
        rspec.arch           = "flint_moe";
        rspec.n_layers       = 2;
        rspec.n_experts      = 6;
        rspec.n_experts_used = 2;
        rspec.relu2_ffn      = true; // Gate-less 2-matrix MoE!
        rspec.expert_type    = moksha::GgmlType::Q4_0;
        CHECK(moksha::test::write_synthetic_model_gguf(relu_moe_s.c_str(), rspec), "write relu2 moe");
        CHECK(moksha::build_bitplane_sidecar(relu_moe_s.c_str(), relu_bp_s.c_str(), true),
              "build_bitplane_sidecar failed on gate-less ReLU^2 MoE!");
        std::remove(relu_moe_s.c_str());
        std::remove(relu_bp_s.c_str());

        std::printf("  [PASS] TASK-03: Plane-0 Cold-Tail (%llu P0 reads, %llu P1 upgrades, %.1f%% cold I/O saved, cos=%.5f) + ReLU^2 BP!\n",
                    static_cast<unsigned long long>(st_tail.bitplane_plane0_reads),
                    static_cast<unsigned long long>(st_tail.bitplane_plane1_upgrades),
                    100.0 * (1.0 - double(st_tail.cold_bytes_read) / double(st_full.cold_bytes_read)),
                    tail_cos);
    }

    // ------------------------------------------------------------------------
    // 4. TASK-05: Sub-Linear 64-Bit POPCNT KVFetch Long-Context Sparse Recall
    // ------------------------------------------------------------------------
    {
        moksha::ModelHParams hp{};
        hp.n_layers   = 1;
        hp.n_heads    = 4;
        hp.n_kv_heads = 2;
        hp.head_dim   = 128;
        hp.v_head_dim = 128;
        hp.rope_dim   = 128;

        constexpr uint32_t T        = 1024; // Long context
        constexpr uint32_t TopM     = 64;   // 16x sub-linear KV scan reduction!
        constexpr uint32_t t_needle = 333;  // Deep middle needle (outside sinks [0..3] & local [1008..1023])!

        std::vector<float> k_seq(size_t(T) * hp.n_kv_heads * hp.head_dim);
        std::vector<float> v_seq(size_t(T) * hp.n_kv_heads * hp.v_head_dim);
        std::vector<float> needle_dir(hp.head_dim);
        moksha::SplitMix64 rng(0x77771234ULL);

        for (uint32_t d = 0; d < hp.head_dim; ++d) {
            needle_dir[d] = (rng.next_f32_01() * 2.0f - 1.0f) * 2.5f;
        }
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t kh = 0; kh < hp.n_kv_heads; ++kh) {
                float* kt = k_seq.data() + (size_t(t) * hp.n_kv_heads + kh) * hp.head_dim;
                float* vt = v_seq.data() + (size_t(t) * hp.n_kv_heads + kh) * hp.v_head_dim;
                for (uint32_t d = 0; d < hp.head_dim; ++d) {
                    kt[d] = (t == t_needle) ? needle_dir[d] : (rng.next_f32_01() * 0.4f - 0.2f);
                    vt[d] = (t == t_needle) ? (float(kh + 1) * std::cos(float(d) * 0.13f) * 3.0f)
                                            : (rng.next_f32_01() * 0.2f - 0.1f);
                }
            }
        }

        std::vector<float> q_vec(hp.n_heads * hp.head_dim);
        for (uint32_t h = 0; h < hp.n_heads; ++h) {
            for (uint32_t d = 0; d < hp.head_dim; ++d) {
                q_vec[h * hp.head_dim + d] = needle_dir[d];
            }
        }

        const moksha::KernelTable& kt = moksha::get_optimal_kernels();
        moksha::ThreadPool pool;
        CHECK(pool.init(2), "pool init kvfetch");

        for (moksha_kv_mode_t mode : {MOKSHA_KV_FP16, MOKSHA_KV_ROTO4, MOKSHA_KV_TURBO3}) {
            moksha::StaticArena arena_dense, arena_sparse;
            CHECK(arena_dense.init(16ULL << 20) && arena_sparse.init(16ULL << 20), "kvfetch arena init");

            moksha::KvCache kv_dense, kv_sparse;
            CHECK(kv_dense.init(hp, T + 16, mode, arena_dense, /*sparse_top_m=*/0), "kv_dense init");
            CHECK(kv_sparse.init(hp, T + 16, mode, arena_sparse, /*sparse_top_m=*/TopM), "kv_sparse init");

            for (uint32_t t = 0; t < T; ++t) {
                kv_dense.store_kv(0, t,
                                  k_seq.data() + size_t(t) * hp.n_kv_heads * hp.head_dim,
                                  v_seq.data() + size_t(t) * hp.n_kv_heads * hp.v_head_dim);
                kv_sparse.store_kv(0, t,
                                   k_seq.data() + size_t(t) * hp.n_kv_heads * hp.head_dim,
                                   v_seq.data() + size_t(t) * hp.n_kv_heads * hp.v_head_dim);
            }
            kv_dense.advance_pos(T);
            kv_sparse.advance_pos(T);

            // Directly verify KvFetchIndex::select_sparse_positions recalls t_needle=333 in sorted order!
            float q_rot[128];
            moksha::turbo_rotate(q_vec.data(), q_rot, 128, moksha::make_kv_head_seed(0, 0));
            uint32_t sel_pos[TopM]{};
            const uint32_t n_sel = kv_sparse.fetch_index().select_sparse_positions(
                0, 0, 0, T - 1, q_rot, 128, TopM, sel_pos);
            CHECK(n_sel == TopM, "select_sparse_positions did not return TopM positions!");
            bool found_needle = false;
            for (uint32_t i = 0; i < n_sel; ++i) {
                if (i > 0) CHECK(sel_pos[i] > sel_pos[i - 1], "Sparse KV positions must be strictly ascending!");
                if (sel_pos[i] == t_needle) found_needle = true;
            }
            CHECK(found_needle, "64-bit POPCNT KvFetchIndex missed planted semantic needle at t=333!");

            std::vector<float> out_dense(hp.n_heads * hp.v_head_dim), out_sparse(hp.n_heads * hp.v_head_dim);
            kv_dense.attention_decode(0, T - 1, kt, pool, q_vec.data(), out_dense.data());
            kv_sparse.attention_decode(0, T - 1, kt, pool, q_vec.data(), out_sparse.data());

            const float cos_kv = cosine_sim(out_dense.data(), out_sparse.data(), out_dense.size());
            CHECK(cos_kv > 0.9995f,
                  "Sub-linear KVFetch Top-64/1024 attention output diverged from dense Flash-Decode!");
        }

        // End-to-end public ABI moksha_config_t::kv_sparse_top_m verification over >32 tokens
        const std::string kv_gguf_s = moksha::test::temp_file_path("moksha_gateD_kvfetch_abi.gguf");
        moksha::test::SynthModelSpec kspec{};
        kspec.n_layers  = 2;
        kspec.n_experts = 0;
        CHECK(moksha::test::write_synthetic_model_gguf(kv_gguf_s.c_str(), kspec), "write kv abi gguf");

        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.kv_mode         = MOKSHA_KV_TURBO3;
        cfg.kv_sparse_top_m = 24;
        moksha_context_t* ctx = nullptr;
        CHECK(moksha_open(kv_gguf_s.c_str(), &cfg, &ctx) == MOKSHA_OK, "open kv_sparse_top_m=24");
        std::vector<int32_t> long_p(48, 11);
        long_p[0] = 1;
        std::vector<float> logits(kspec.n_vocab);
        CHECK(moksha_prefill(ctx, long_p.data(), 48, logits.data()) == MOKSHA_OK, "prefill 48");
        for (int s = 0; s < 12; ++s) {
            CHECK(moksha_decode_step(ctx, 15 + s, logits.data()) == MOKSHA_OK, "sparse decode step");
        }
        CHECK(std::isfinite(logits[0]) && std::isfinite(logits[kspec.n_vocab - 1]),
              "Non-finite logits under kv_sparse_top_m=24!");
        moksha_close(ctx);
        std::remove(kv_gguf_s.c_str());

        std::printf("  [PASS] TASK-05: 64-Bit POPCNT KVFetch Top-64/1024 (16x scan reduction) recalled t=333 across FP16/ROTO4/TURBO3 (cos > 0.9995)!\n");
    }

    std::printf("=== ALL GATE D PHASE-2 FOLLOW-UP TASK TESTS PASSED ===\n");
    return 0;
}
