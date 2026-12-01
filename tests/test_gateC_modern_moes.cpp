#include "include/moksha.h"
#include "src/gguf/arch_registry.h"
#include "src/gguf/bitplane_pack.h"
#include "src/moe/expert_index.h"
#include "src/moe/logical_cache.h"
#include "src/vm/drafter_capture.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <vector>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return !v.empty();
}

bool verify_resident_vs_paged_parity(const char* gguf_path, uint32_t n_vocab,
                                     const char* sidecar_path = nullptr,
                                     std::vector<uint8_t>* out_route = nullptr) {
    const int32_t prompt[6] = {1, 42, 87, 123, 42, 87};
    std::vector<float> l_res(n_vocab), l_pag(n_vocab);
    std::vector<uint8_t> rt_res, rt_pag;

    for (int mode = 0; mode < 2; ++mode) {
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.n_compute_threads     = 2;
        cfg.n_io_threads          = 2;
        cfg.io_regime             = (mode == 0) ? MOKSHA_IO_RESIDENT : MOKSHA_IO_PAGED_ASYNC;
        cfg.expert_slot_fraction  = (mode == 0) ? 0.0f : 0.40f;
        cfg.bitplane_sidecar_path = (mode == 1) ? sidecar_path : nullptr;
        cfg.enable_speculative    = false;

        moksha_context_t* ctx = nullptr;
        const moksha_status_t st_open = moksha_open(gguf_path, &cfg, &ctx);
        if (st_open != MOKSHA_OK) {
            std::fprintf(stderr, "  [diag] mode=%d moksha_open(%s) failed: %s\n",
                         mode, gguf_path, moksha_status_string(st_open));
            return false;
        }
        float* dst = (mode == 0) ? l_res.data() : l_pag.data();
        if (moksha_prefill(ctx, prompt, 6, dst) != MOKSHA_OK) {
            std::fprintf(stderr, "  [diag] mode=%d prefill failed\n", mode);
            moksha_close(ctx);
            return false;
        }
        for (int s = 0; s < 4; ++s) {
            const int32_t tok = moksha_sample(ctx, dst, nullptr, nullptr, 0);
            if (moksha_decode_step(ctx, tok, dst) != MOKSHA_OK) {
                std::fprintf(stderr, "  [diag] mode=%d decode_step failed\n", mode);
                moksha_close(ctx);
                return false;
            }
        }
        const size_t rbytes = moksha_export_route_trace(ctx, nullptr, 0);
        auto& rt = (mode == 0) ? rt_res : rt_pag;
        rt.resize(rbytes);
        if (rbytes > 0) moksha_export_route_trace(ctx, rt.data(), rbytes);
        moksha_close(ctx);
    }

    if (out_route) *out_route = rt_res;
    if (!all_finite(l_res)) std::fprintf(stderr, "  [diag] l_res non-finite!\n");
    if (l_res != l_pag) std::fprintf(stderr, "  [diag] l_res != l_pag (l_res[0]=%g l_pag[0]=%g)!\n", l_res[0], l_pag[0]);
    if (rt_res != rt_pag) std::fprintf(stderr, "  [diag] rt_res != rt_pag!\n");
    return all_finite(l_res) && (l_res == l_pag) && (rt_res == rt_pag);
}

} // namespace

int main() {
    std::printf("=== [Gate C] Modern MoEs (Qwen 3.8 Flash GDN, DeepSeek V4 MLA, FLINT, Llama-4) + Remediation ===\n");

    // ------------------------------------------------------------------------
    // 1. Qwen 3.8 Flash (3:1 Gated DeltaNet + conv1d + alpha/beta + QK-norm +
    //    partial RoPE + gated shared expert + batched speculative rollback F-01!)
    // ------------------------------------------------------------------------
    const std::string qwen38_s = moksha::test::temp_file_path("moksha_qwen38_flash.gguf");
    const char* qwen38_gguf = qwen38_s.c_str();
    {
        moksha::test::SynthModelSpec s{};
        s.arch             = "qwen3_8_flash";
        s.n_layers         = 4; // Layers 0,1,2 = Gated DeltaNet; Layer 3 = Full Attn + QK-norm + partial RoPE!
        s.d_model          = 256;
        s.n_heads          = 4;
        s.n_kv_heads       = 2;
        s.rope_dim         = 32; // Partial RoPE (50% of head_dim=64)
        s.n_experts        = 8;
        s.n_experts_used   = 2;
        s.n_shared_experts = 1;
        s.gdn_stride       = 4;
        s.include_qk_norm  = true;
        s.include_full_gdn = true;
        s.include_mtp      = true; // Forces MTP draft proposals (with rejections!)
        CHECK(moksha::test::write_synthetic_model_gguf(qwen38_gguf, s), "write qwen3_8_flash gguf");

        CHECK(verify_resident_vs_paged_parity(qwen38_gguf, s.n_vocab),
              "Qwen 3.8 Flash GDN RESIDENT vs PAGED_ASYNC zero-mmap parity failed!");

        // Verify F-01: Batched (K+1) Speculative Verification + GDN/conv1d Rollback == Exact Greedy!
        const int32_t prompt[6] = {1, 50, 60, 70, 50, 60};
        std::vector<int32_t> ref_tokens, spec_tokens;

        // Reference single-step greedy run
        {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.enable_speculative = false;
            moksha_context_t* ctx = nullptr;
            CHECK(moksha_open(qwen38_gguf, &cfg, &ctx) == MOKSHA_OK, "open qwen38 ref");
            std::vector<float> logits(s.n_vocab);
            CHECK(moksha_prefill(ctx, prompt, 6, logits.data()) == MOKSHA_OK, "prefill qwen38 ref");
            int32_t cur = moksha_sample(ctx, logits.data(), nullptr, nullptr, 0);
            ref_tokens.push_back(cur);
            while (ref_tokens.size() < 12) {
                CHECK(moksha_decode_step(ctx, cur, logits.data()) == MOKSHA_OK, "step qwen38 ref");
                cur = moksha_sample(ctx, logits.data(), nullptr, nullptr, 0);
                ref_tokens.push_back(cur);
            }
            moksha_close(ctx);
        }

        // Batched speculative verify run (MTP drafts K=3 tokens per verify step; rejections trigger rollback!)
        {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime             = MOKSHA_IO_PAGED_ASYNC;
            cfg.expert_slot_fraction  = 0.50f;
            cfg.enable_speculative    = true;
            cfg.max_draft_tokens      = 3;
            moksha_context_t* ctx = nullptr;
            CHECK(moksha_open(qwen38_gguf, &cfg, &ctx) == MOKSHA_OK, "open qwen38 spec");
            std::vector<float> logits(s.n_vocab);
            CHECK(moksha_prefill(ctx, prompt, 6, logits.data()) == MOKSHA_OK, "prefill qwen38 spec");
            int32_t cur = moksha_sample(ctx, logits.data(), nullptr, nullptr, 0);
            spec_tokens.push_back(cur);
            while (spec_tokens.size() < 12) {
                int32_t acc[8];
                const int32_t n_acc = moksha_decode_speculative(ctx, cur, nullptr, acc, 8);
                CHECK(n_acc >= 1, "moksha_decode_speculative failed on Qwen 3.8 Flash");
                for (int32_t i = 0; i < n_acc && spec_tokens.size() < 12; ++i) {
                    spec_tokens.push_back(acc[i]);
                }
                cur = acc[n_acc - 1];
            }
            moksha_close(ctx);
        }

        CHECK(ref_tokens == spec_tokens,
              "Batched speculative verification + GDN/conv1d rollback diverged from exact greedy trajectory!");
        std::printf("  [PASS] Qwen 3.8 Flash (3:1 Gated DeltaNet + conv1d + alpha/beta + QK-Norm + Spec Rollback): 100%% Bit-Exact!\n");
    }

    // ------------------------------------------------------------------------
    // 2. DeepSeek V4 (MLA + Aux-Loss-Free Bias + Group-Limited Top-K + Leading Dense)
    // ------------------------------------------------------------------------
    const std::string dsv4_s = moksha::test::temp_file_path("moksha_deepseek_v4.gguf");
    const char* dsv4_gguf = dsv4_s.c_str();
    {
        moksha::test::SynthModelSpec s{};
        s.arch                = "deepseek_v4";
        s.n_layers            = 3;
        s.n_dense_layers      = 1;   // Layer 0 dense, Layers 1..2 MoE!
        s.d_model             = 256;
        s.n_heads             = 4;
        s.n_kv_heads          = 2;
        s.q_lora_rank         = 128;
        s.kv_lora_rank        = 128;
        s.qk_nope_head_dim    = 64;
        s.qk_rope_head_dim    = 32;  // Asymmetric MLA head_dim = 96, v_head_dim = 64!
        s.v_head_dim          = 64;
        s.n_experts           = 16;
        s.n_experts_used      = 4;
        s.n_expert_groups     = 4;   // 4 groups of 4 experts
        s.n_group_used        = 2;   // Top-2 groups selected!
        s.include_router_bias = true;
        s.include_mtp         = true;
        CHECK(moksha::test::write_synthetic_model_gguf(dsv4_gguf, s), "write deepseek_v4 gguf");

        CHECK(verify_resident_vs_paged_parity(dsv4_gguf, s.n_vocab),
              "DeepSeek V4 MLA + Bias + Group-Limited MoE RESIDENT vs PAGED_ASYNC parity failed!");

        // Also test stochastic Leviathan et al. rejection sampling (temperature = 0.8f) stability!
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.enable_speculative = true;
        cfg.max_draft_tokens   = 3;
        moksha_context_t* ctx = nullptr;
        CHECK(moksha_open(dsv4_gguf, &cfg, &ctx) == MOKSHA_OK, "open dsv4 stochastic");
        const int32_t prompt[4] = {1, 25, 50, 75};
        std::vector<float> logits(s.n_vocab);
        CHECK(moksha_prefill(ctx, prompt, 4, logits.data()) == MOKSHA_OK, "prefill dsv4");
        moksha_sample_params_t sp;
        moksha_default_sample_params(&sp);
        sp.temperature = 0.80f;
        sp.top_p       = 0.90f;
        sp.rng_seed    = 0xCAFEBABE12345678ULL;
        int32_t acc[8];
        const int32_t n_acc = moksha_decode_speculative(ctx, 80, &sp, acc, 8);
        CHECK(n_acc >= 1 && acc[0] >= 0 && static_cast<uint32_t>(acc[0]) < s.n_vocab,
              "DeepSeek V4 stochastic speculative rejection sampling failed");
        moksha_close(ctx);
        std::printf("  [PASS] DeepSeek V4 (MLA d_qk=96/d_v=64 + Aux-Loss-Free Bias + Group Top-K + MTP): 100%% Bit-Exact!\n");
    }

    // ------------------------------------------------------------------------
    // 3. Large-Head MLA (head_dim = 576 > 256, F-02 Stack Buffer Remediation!)
    // ------------------------------------------------------------------------
    {
        const std::string mla576_s = moksha::test::temp_file_path("moksha_mla_576.gguf");
        const char* mla576_gguf = mla576_s.c_str();
        moksha::test::SynthModelSpec s{};
        s.arch             = "deepseek2";
        s.n_layers         = 2;
        s.n_experts        = 0;
        s.d_model          = 256;
        s.n_heads          = 2;
        s.n_kv_heads       = 2;
        s.q_lora_rank      = 128;
        s.kv_lora_rank     = 128;
        s.qk_nope_head_dim = 512;
        s.qk_rope_head_dim = 64;  // Total key/query head_dim = 576 (> 256)!
        s.v_head_dim       = 128; // Asymmetric value head_dim = 128!
        CHECK(moksha::test::write_synthetic_model_gguf(mla576_gguf, s), "write mla576 gguf");

        const int32_t prompt[4] = {1, 12, 34, 56};
        for (moksha_kv_mode_t kvm : {MOKSHA_KV_FP16, MOKSHA_KV_ROTO4, MOKSHA_KV_TURBO3}) {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.kv_mode = kvm;
            moksha_context_t* ctx = nullptr;
            CHECK(moksha_open(mla576_gguf, &cfg, &ctx) == MOKSHA_OK, "open mla576");
            std::vector<float> logits(s.n_vocab);
            CHECK(moksha_prefill(ctx, prompt, 4, logits.data()) == MOKSHA_OK, "prefill mla576");
            CHECK(moksha_decode_step(ctx, 78, logits.data()) == MOKSHA_OK, "decode mla576");
            CHECK(all_finite(logits), "Non-finite logits on head_dim=576 MLA!");
            moksha_close(ctx);
        }
        std::remove(mla576_gguf);
        std::printf("  [PASS] F-02 Verified: MLA head_dim=576 (512 NoPE + 64 RoPE) x {FP16, ROTO4, TURBO3} executes cleanly!\n");
    }

    // ------------------------------------------------------------------------
    // 4. FLINT MoE (Null-Expert + Confidence Threshold Adaptive Variable-K + ReLU^2)
    // ------------------------------------------------------------------------
    {
        const std::string flint_s = moksha::test::temp_file_path("moksha_flint_moe.gguf");
        const char* flint_gguf = flint_s.c_str();
        moksha::test::SynthModelSpec s{};
        s.arch               = "flint_moe";
        s.n_layers           = 2;
        s.d_model            = 256;
        s.n_heads            = 4;
        s.n_kv_heads         = 2;
        s.n_experts          = 8;
        s.n_experts_used     = 4;
        s.n_null_experts     = 2;     // 2 null/zero-compute experts in router!
        s.router_prob_thresh = 0.12f; // Adaptive variable-K pruning!
        s.relu2_ffn          = true;  // Intra-expert ReLU^2 exact-zero panel skipping!
        s.include_qk_norm    = true;
        CHECK(moksha::test::write_synthetic_model_gguf(flint_gguf, s), "write flint_moe gguf");

        std::vector<uint8_t> route_bytes;
        CHECK(verify_resident_vs_paged_parity(flint_gguf, s.n_vocab, nullptr, &route_bytes),
              "FLINT MoE RESIDENT vs PAGED_ASYNC parity failed!");

        // Verify null/pruned expert slots (0xFFFF) were genuinely emitted in variable-K routing!
        uint32_t null_slots = 0;
        const auto* r16 = reinterpret_cast<const uint16_t*>(route_bytes.data());
        const size_t n16 = route_bytes.size() / sizeof(uint16_t);
        for (size_t i = 0; i < n16; ++i) {
            if (r16[i] == 0xFFFFu) null_slots++;
        }
        CHECK(null_slots > 0, "FLINT MoE adaptive variable-K router did not activate null-expert skipping!");
        std::remove(flint_gguf);
        std::printf("  [PASS] FLINT MoE (Adaptive Variable-K + Null Experts [%u/%zu skipped] + ReLU^2): 100%% Bit-Exact!\n",
                    null_slots, n16);
    }

    // ------------------------------------------------------------------------
    // 5. Llama-4 iRoPE (Interleaved NoPE Chunked SWA + RoPE Full + Sigmoid MoE)
    // ------------------------------------------------------------------------
    {
        const std::string llama4_s = moksha::test::temp_file_path("moksha_llama4_irope.gguf");
        const char* llama4_gguf = llama4_s.c_str();
        moksha::test::SynthModelSpec s{};
        s.arch           = "llama4";
        s.n_layers       = 4;
        s.irope_stride   = 4;
        s.swa_window     = 8;
        s.n_experts      = 8;
        s.n_experts_used = 2;
        CHECK(moksha::test::write_synthetic_model_gguf(llama4_gguf, s), "write llama4 gguf");
        CHECK(verify_resident_vs_paged_parity(llama4_gguf, s.n_vocab),
              "Llama-4 iRoPE RESIDENT vs PAGED_ASYNC parity failed!");
        std::remove(llama4_gguf);
        std::printf("  [PASS] Llama-4 (3:1 iRoPE Chunked SWA/NoPE + Sigmoid MoE): 100%% Bit-Exact!\n");
    }

    // ------------------------------------------------------------------------
    // 5b. Additional Latest Intelligent MoEs (Kimi-K2, GLM-5, MiniMax-M2, GPT-OSS, Step-3.5, Dots1)
    // ------------------------------------------------------------------------
    for (const char* arch_name : {"kimi_k2", "glm5_moe", "minimax_m2", "gpt-oss", "step3_5_flash", "dots1"}) {
        const std::string mod_s = moksha::test::temp_file_path("moksha_extra_moe.gguf");
        const char* mod_gguf = mod_s.c_str();
        moksha::test::SynthModelSpec s{};
        s.arch           = arch_name;
        s.n_layers       = 2;
        s.n_experts      = 6;
        s.n_experts_used = 2;
        if (std::strcmp(arch_name, "kimi_k2") == 0) {
            s.kv_lora_rank     = 128;
            s.qk_nope_head_dim = 64;
            s.qk_rope_head_dim = 32;
            s.v_head_dim       = 64;
        }
        CHECK(moksha::test::write_synthetic_model_gguf(mod_gguf, s), "write extra moe gguf");
        CHECK(verify_resident_vs_paged_parity(mod_gguf, s.n_vocab), "extra modern MoE parity failed");
        std::remove(mod_gguf);
    }
    std::printf("  [PASS] Kimi-K2, GLM-5, MiniMax-M2, GPT-OSS, Step-3.5-Flash & Dots1 MoEs: 100%% Bit-Exact!\n");

    // ------------------------------------------------------------------------
    // 6. .moksha.bp Bitplane Sidecar End-to-End Streaming (F-03 Remediation!)
    // ------------------------------------------------------------------------
    {
        const std::string bp_gguf_s = moksha::test::temp_file_path("moksha_bp_test.gguf");
        const std::string bp_file_s = moksha::test::temp_file_path("moksha_bp_test.moksha.bp");
        const char* bp_gguf = bp_gguf_s.c_str();
        const char* bp_file = bp_file_s.c_str();
        moksha::test::SynthModelSpec s{};
        s.arch           = "qwen3moe";
        s.n_layers       = 2;
        s.n_experts      = 6;
        s.n_experts_used = 2;
        s.expert_type    = moksha::GgmlType::Q4_0;
        CHECK(moksha::test::write_synthetic_model_gguf(bp_gguf, s), "write bp test gguf");

        CHECK(moksha::build_bitplane_sidecar(bp_gguf, bp_file, true), "build_bitplane_sidecar failed");

        CHECK(verify_resident_vs_paged_parity(bp_gguf, s.n_vocab, bp_file),
              "F-03 .moksha.bp bitplane sidecar streaming diverged from base GGUF!");

        std::remove(bp_gguf);
        std::remove(bp_file);
        std::printf("  [PASS] F-03 Verified: .moksha.bp Bitplane Sidecar 1-Extent DMA + Unpack == 0-Byte Logit & Route Diff!\n");
    }

    // ------------------------------------------------------------------------
    // 7. Drafter Refresh v3.1 AEAD Round-Trip Decryption + .idx + Shredding (F-06)
    // ------------------------------------------------------------------------
    {
        const std::string log_dir_s = moksha::test::temp_file_path("moksha_drafter_f06");
        const char* log_dir = log_dir_s.c_str();
        moksha::DrafterCapture::crypto_shred_shard(log_dir, 0);

        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.drafter_log_dir    = log_dir;
        cfg.session_no_log     = false;
        cfg.enable_speculative = false;

        moksha_context_t* ctx = nullptr;
        CHECK(moksha_open(qwen38_gguf, &cfg, &ctx) == MOKSHA_OK, "open drafter f06");
        const int32_t prompt[3] = {1, 40, 41};
        std::vector<float> logits(320);
        CHECK(moksha_prefill(ctx, prompt, 3, logits.data()) == MOKSHA_OK, "prefill f06");
        for (int i = 0; i < 6; ++i) {
            CHECK(moksha_decode_step(ctx, 42 + i, logits.data()) == MOKSHA_OK, "decode f06");
        }
        moksha_close(ctx); // Flushes final segment to shard_000000.{enc,idx,dek}

        char idx_file[300];
        std::snprintf(idx_file, sizeof(idx_file), "%s/shard_000000.idx", log_dir);
        struct stat st_idx{};
        CHECK(::stat(idx_file, &st_idx) == 0 && st_idx.st_size > 0,
              "Companion shard_000000.idx index missing!");
#if !defined(_WIN32)
        CHECK((st_idx.st_mode & 0777) == 0600, "shard_000000.idx permissions must be 0600!");
#endif

        moksha::DrafterCapture::DecryptedSegmentMeta meta{};
        CHECK(moksha::DrafterCapture::read_and_decrypt_segment(log_dir, 0, 0, &meta),
              "DrafterCapture::read_and_decrypt_segment failed before crypto-shred!");
        CHECK(meta.len == 6 && meta.tokens[0] == 42 && std::isfinite(meta.log_z[0]),
              "Decrypted Drafter segment metadata or causal +1 token alignment corrupted!");

        CHECK(moksha::DrafterCapture::crypto_shred_shard(log_dir, 0), "crypto_shred_shard failed");
        CHECK(!moksha::DrafterCapture::read_and_decrypt_segment(log_dir, 0, 0, &meta),
              "Segment remained decryptable AFTER crypto_shred_shard()!");
        std::printf("  [PASS] F-06 Verified: Drafter Refresh v3.1 .idx Index + ChaCha20 Round-Trip Decrypt + Crypto-Shred!\n");
    }

    std::remove(qwen38_gguf);
    std::remove(dsv4_gguf);
    std::printf("=== ALL GATE C MODERN MOE & AUDIT REMEDIATION TESTS PASSED ===\n");
    return 0;
}
