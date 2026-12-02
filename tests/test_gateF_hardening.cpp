#include "include/moksha.h"
#include "src/ard/ard_directory.h"
#include "src/ard/ard_sketch.h"
#include "src/core/arena.h"
#include "src/gguf/bitplane_pack.h"
#include "src/gguf/gguf_reader.h"
#include "src/kv/kv_cache.h"
#include "src/kv/turbo_roto_kv.h"
#include "src/tokenizer/sampler.h"
#include "src/vm/drafter_capture.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    std::printf("=== [Gate F] Security, Crypto AEAD, >64-Panel ARD, Odd-Dim KV & Adversarial Hardening ===\n");

    // ------------------------------------------------------------------------
    // 1. GGUF Adversarial Header & Weight-Sensitive Hash Verification ([F-002..F-005])
    // ------------------------------------------------------------------------
    {
        const std::string g1 = moksha::test::temp_file_path("moksha_hash_a.gguf");
        const std::string g2 = moksha::test::temp_file_path("moksha_hash_b.gguf");
        moksha::test::SynthModelSpec s1{};
        s1.n_layers       = 2;
        s1.d_model        = 128;
        s1.n_heads        = 4;
        s1.n_kv_heads     = 2;
        s1.n_ff           = 256;
        s1.n_experts      = 4;
        s1.n_experts_used = 2;

        CHECK(moksha::test::write_synthetic_model_gguf(g1.c_str(), s1), "synth g1 failed");
        CHECK(moksha::test::write_synthetic_model_gguf(g2.c_str(), s1), "synth g2 failed");

        moksha::GgufReader r1;
        CHECK(r1.open(g1.c_str(), true, false), "open g1 failed");
        CHECK(r1.n_tensors() > 0 && r1.tensors() != nullptr, "g1 has tensors");

        // Perturb 4 bytes inside tensor 0's actual weight payload in g2 (identical header/shape/KV, different weights!)
        {
            std::FILE* fg2 = std::fopen(g2.c_str(), "r+b");
            CHECK(fg2 != nullptr, "r+b g2");
            (void)std::fseek(fg2, static_cast<long>(r1.tensors()[0].abs_offset), SEEK_SET);
            uint32_t w = 0;
            CHECK(std::fread(&w, sizeof(w), 1, fg2) == 1, "fread g2");
            w ^= 0xA5A55A5Au;
            (void)std::fseek(fg2, static_cast<long>(r1.tensors()[0].abs_offset), SEEK_SET);
            CHECK(std::fwrite(&w, sizeof(w), 1, fg2) == 1, "fwrite g2");
            std::fclose(fg2);
        }

        moksha::GgufReader r2;
        CHECK(r2.open(g2.c_str(), true, false), "open g2 failed");
        CHECK(r1.quant_hash() != r2.quant_hash(),
              "quant_hash failed to distinguish identical-shape GGUFs with different tensor bytes!");

        // Corrupt GGUF by truncating file -> must fail cleanly without crash/UB!
        const std::string g_trunc = moksha::test::temp_file_path("moksha_trunc.gguf");
        {
            std::FILE* fi = std::fopen(g1.c_str(), "rb");
            CHECK(fi != nullptr, "fopen g1");
            std::vector<uint8_t> buf(512);
            const size_t got = std::fread(buf.data(), 1, buf.size(), fi);
            std::fclose(fi);
            std::FILE* fo = std::fopen(g_trunc.c_str(), "wb");
            CHECK(fo != nullptr, "fopen g_trunc");
            (void)std::fwrite(buf.data(), 1, got, fo);
            std::fclose(fo);
        }
        moksha_context_t* bad_ctx = nullptr;
        CHECK(moksha_open(g_trunc.c_str(), nullptr, &bad_ctx) == MOKSHA_ERR_BAD_GGUF,
              "Truncated GGUF was not rejected with MOKSHA_ERR_BAD_GGUF!");
        CHECK(std::strlen(moksha_last_error(nullptr)) > 0, "moksha_last_error(nullptr) empty after failed open");

        // Sidecar tamper & cross-checkpoint binding check ([F-005])
        const std::string bp1 = moksha::test::temp_file_path("moksha_hash_a.moksha.bp");
        CHECK(moksha::build_bitplane_sidecar(g1.c_str(), bp1.c_str(), true), "build_bitplane_sidecar failed");

        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.io_regime             = MOKSHA_IO_PAGED_ASYNC;
        cfg.bitplane_sidecar_path = bp1.c_str();

        // Attaching g1's sidecar to g2 (same shape, different weights!) MUST fail!
        CHECK(moksha_open(g2.c_str(), &cfg, &bad_ctx) != MOKSHA_OK,
              "Mismatched-weight GGUF accepted foreign .moksha.bp sidecar!");

        // Corrupt 1 byte inside bp1 header/entry table -> checksum/validation MUST reject!
        {
            std::FILE* fbp = std::fopen(bp1.c_str(), "r+b");
            CHECK(fbp != nullptr, "r+b bp1");
            (void)std::fseek(fbp, sizeof(moksha::BitplaneFileHeader) + 4, SEEK_SET);
            uint8_t b = 0;
            CHECK(std::fread(&b, 1, 1, fbp) == 1, "fread bp1");
            b ^= 0x7Fu;
            (void)std::fseek(fbp, -1, SEEK_CUR);
            CHECK(std::fwrite(&b, 1, 1, fbp) == 1, "fwrite bp1");
            std::fclose(fbp);
        }
        CHECK(moksha_open(g1.c_str(), &cfg, &bad_ctx) != MOKSHA_OK,
              "Tampered .moksha.bp sidecar entry descriptor was not rejected!");

        r1.close();
        r2.close();
        (void)std::remove(g1.c_str());
        (void)std::remove(g2.c_str());
        (void)std::remove(g_trunc.c_str());
        (void)std::remove(bp1.c_str());
        std::printf("  [PASS] GGUF truncation guard, weight-sensitive quant_hash & .moksha.bp tamper rejection verified\n");
    }

    // ------------------------------------------------------------------------
    // 2. Drafter Capture v3.1 ChaCha20-Poly1305 AEAD, Provisional Reconciliation & Crypto-Shredding ([F-006])
    // ------------------------------------------------------------------------
    {
        const std::string log_dir = moksha::test::temp_file_path("moksha_dr_aead_test");
        (void)moksha::DrafterCapture::crypto_shred_shard(log_dir.c_str(), 0);

        moksha::DrafterCapture cap;
        CHECK(cap.init(log_dir.c_str(), 64, 0xCAFEBABE12345678ULL, 0xDEADBEEF87654321ULL, false),
              "DrafterCapture::init failed");

        std::vector<float> h(64, 0.25f), logits(128, -1.0f);
        for (int s = 0; s < 10; ++s) {
            logits[static_cast<size_t>((s * 7 + 3) % 128)] = 9.5f;
            // Record provisional step (greedy_guess=0), then next step reconciles actual token (99 + s)!
            cap.record_verified_step(1, static_cast<uint32_t>(s), 99 + s, /*greedy_guess=*/0,
                                     h.data(), logits.data(), 128, false, -1, false,
                                     /*provisional_next_token=*/true);
        }
        cap.flush_sequence();
        cap.shutdown();
        CHECK(cap.segments_logged() >= 1, "Expected >= 1 encrypted segment logged after flush_sequence");

        moksha::DrafterCapture::DecryptedSegmentMeta meta{};
        CHECK(moksha::DrafterCapture::read_and_decrypt_segment(log_dir.c_str(), 0, 0, &meta),
              "Valid ChaCha20-Poly1305 drafter segment failed AEAD authentication!");
        CHECK(meta.len == 10 && meta.tokens[0] == 99 && meta.tokens[1] == 100 && meta.tokens[2] == 101,
              "Provisional next_token_id was NOT reconciled to actual sampled token stream!");

        // Flip 1 bit inside shard_000000.enc ciphertext -> Poly1305 MAC MUST reject!
        const std::string enc_f = log_dir + "/shard_000000.enc";
        {
            std::FILE* fe = std::fopen(enc_f.c_str(), "r+b");
            CHECK(fe != nullptr, "r+b shard_000000.enc");
            (void)std::fseek(fe, -8, SEEK_END); // Flip bit in Poly1305 tag / ciphertext tail
            uint8_t b = 0;
            CHECK(std::fread(&b, 1, 1, fe) == 1, "fread enc");
            b ^= 0x01u;
            (void)std::fseek(fe, -1, SEEK_CUR);
            CHECK(std::fwrite(&b, 1, 1, fe) == 1, "fwrite enc");
            std::fclose(fe);
        }
        CHECK(!moksha::DrafterCapture::read_and_decrypt_segment(log_dir.c_str(), 0, 0, &meta),
              "Poly1305 failed to reject 1-bit tampered .enc shard!");

        // Restore flipped bit, verify OK again, then crypto-shred shard 0 and verify irrecoverable!
        {
            std::FILE* fe = std::fopen(enc_f.c_str(), "r+b");
            CHECK(fe != nullptr, "r+b restore shard_000000.enc");
            (void)std::fseek(fe, -8, SEEK_END);
            uint8_t b = 0;
            CHECK(std::fread(&b, 1, 1, fe) == 1, "fread enc restore");
            b ^= 0x01u;
            (void)std::fseek(fe, -1, SEEK_CUR);
            CHECK(std::fwrite(&b, 1, 1, fe) == 1, "fwrite enc restore");
            std::fclose(fe);
        }
        CHECK(moksha::DrafterCapture::read_and_decrypt_segment(log_dir.c_str(), 0, 0, &meta),
              "Restored ChaCha20-Poly1305 shard should authenticate!");
        CHECK(moksha::DrafterCapture::crypto_shred_shard(log_dir.c_str(), 0),
              "crypto_shred_shard failed!");
        CHECK(!moksha::DrafterCapture::read_and_decrypt_segment(log_dir.c_str(), 0, 0, &meta),
              "Crypto-shredded shard was still readable!");
        std::printf("  [PASS] ChaCha20-Poly1305 AEAD, provisional token reconciliation & crypto-shredding verified\n");
    }

    // ------------------------------------------------------------------------
    // 3. Odd-Dimension RotoKV (head_dim = 80, 80 % 32 != 0) & Exact Sink+Local KV Tier ([F-012])
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t D    = 80; // Non-multiple of 32 (e.g., Phi / StarCoder / custom GQA)!
        const uint64_t     seed = moksha::make_kv_head_seed(1, 0);
        std::vector<float> orig(D), rot(D), dec_rot(D), recon(D);
        for (uint32_t i = 0; i < D; ++i) {
            orig[i] = std::sin(float(i) * 0.31f) * 1.4f;
        }

        for (moksha_kv_mode_t m : {MOKSHA_KV_ROTO4, MOKSHA_KV_ROTO3, MOKSHA_KV_TURBO3}) {
            std::vector<uint8_t> comp(moksha::kv_vec_bytes(m, D), 0);
            moksha::turbo_rotate(orig.data(), rot.data(), D, seed);
            moksha::encode_rotated_kv(m, rot.data(), D, comp.data(), true);
            moksha::decode_rotated_kv(m, comp.data(), D, dec_rot.data());
            moksha::turbo_unrotate(dec_rot.data(), recon.data(), D, seed);

            double dot = 0.0, n0 = 0.0, n1 = 0.0;
            for (uint32_t i = 0; i < D; ++i) {
                dot += double(orig[i]) * double(recon[i]);
                n0  += double(orig[i]) * double(orig[i]);
                n1  += double(recon[i]) * double(recon[i]);
            }
            const double cos_v = dot / (std::sqrt(n0) * std::sqrt(n1));
            CHECK(cos_v > 0.999, "Odd-dim (D=80) RotoKV safe FP16 fallback round-trip failed!");
        }
        std::printf("  [PASS] Odd-dim (head_dim=80) RotoKV4/3/Turbo3 memory-safe round-trip verified\n");
    }

    // ------------------------------------------------------------------------
    // 4. ARD v0.2 >64-Panel (80 Panels, n_ff=20480) Cumulative Budget & Hibernation ([F-016])
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t n_panels = 80; // > 64 bits! Exercises 5-word ArdPanelMask!
        constexpr uint32_t n_ff     = n_panels * 256;
        constexpr uint32_t d_model  = 128;

        moksha::StaticArena arena;
        CHECK(arena.init(32ULL << 20), "Arena init failed");

        const moksha::KernelTable& kt = moksha::get_optimal_kernels();
        std::vector<float> w_gate(static_cast<size_t>(n_ff) * d_model, 0.01f);
        std::vector<float> w_up(static_cast<size_t>(n_ff) * d_model, 0.01f);
        std::vector<float> w_down(static_cast<size_t>(d_model) * n_ff, 0.01f);

        moksha::ArdLayerWeightsMeta meta{};
        CHECK(moksha::build_ard_layer_meta(kt, moksha::GgmlType::F32, w_gate.data(),
                                           moksha::GgmlType::F32, w_up.data(),
                                           moksha::GgmlType::F32, w_down.data(),
                                           d_model, n_ff, true, arena, &meta),
              "build_ard_layer_meta for 80 panels failed");
        CHECK(meta.n_panels == n_panels, "Expected 80 panels in ArdLayerWeightsMeta");

        moksha::ArdController ard;
        CHECK(ard.init(1, MOKSHA_ARD_STATEFUL_UCB, 0.05f, arena), "ARD >64 panel init failed");

        std::vector<float> x_norm(d_model, 0.1f);
        std::vector<moksha::block_q8_0> x_q80(d_model / 32);
        kt.quantize_q8_0(x_norm.data(), x_q80.data(), d_model, nullptr);

        std::vector<float> mid(n_ff, 0.0f);
        for (uint32_t j = 0; j < 4 * 256; ++j) mid[j] = 4.0f;

        uint32_t omitted_hi_panels = 0;
        for (uint32_t step = 0; step < 32; ++step) {
            uint32_t aud_p = 0xFFFFFFFFu;
            float    aud_q = 1.0f;
            float    raw_rho[moksha::kMaxArdPanels]{};
            const moksha::ArdPanelMask mask = ard.screen_panels_pre_ffn(
                0, 64 + step, step, kt, meta, x_norm.data(), x_q80.data(), 50.0f,
                &aud_p, &aud_q, raw_rho, nullptr);
            for (uint32_t p = 64; p < n_panels; ++p) {
                if (!mask.test(p)) omitted_hi_panels++;
            }
            ard.update_post_ffn(0, meta, mask, aud_p, aud_q, raw_rho, mid.data(), 50.0f);
        }
        CHECK(omitted_hi_panels > 0, "ARD >64-panel ArdPanelMask never omitted dormant panels >= 64!");

        uint64_t tot = 0, omit = 0;
        const moksha::ArdPanelMask cert_m = ard.apply_frobenius_certificate(meta, mid.data(), 50.0f, &tot, &omit);
        CHECK(tot == n_panels && omit >= 70 && !cert_m.test(79) && cert_m.test(0),
              "ARD cumulative Frobenius certificate failed on 80-panel FFN!");
        std::printf("  [PASS] ARD v0.2 80-panel (>64) ArdPanelMask UCB hibernation & cumulative certificate verified\n");
    }

    // ------------------------------------------------------------------------
    // 5. Speculative Decode at pos=0 (No Prior Prefill) + MTP + Sampler <1.0 ([F-009, F-011])
    // ------------------------------------------------------------------------
    {
        const std::string mtp_gguf = moksha::test::temp_file_path("moksha_mtp_pos0.gguf");
        moksha::test::SynthModelSpec spec{};
        spec.arch           = "qwen3moe";
        spec.n_layers       = 2;
        spec.d_model        = 128;
        spec.n_heads        = 4;
        spec.n_kv_heads     = 2;
        spec.n_ff           = 256;
        spec.n_experts      = 4;
        spec.n_experts_used = 2;
        spec.n_ff_exp       = 128;
        spec.include_mtp    = true;
        CHECK(moksha::test::write_synthetic_model_gguf(mtp_gguf.c_str(), spec), "synth mtp moe failed");

        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.enable_speculative = true;
        cfg.max_draft_tokens   = 3;

        moksha_context_t* ctx = nullptr;
        CHECK(moksha_open(mtp_gguf.c_str(), &cfg, &ctx) == MOKSHA_OK, "moksha_open mtp moe failed");

        // Call moksha_decode_speculative directly at pos=0 WITHOUT moksha_prefill!
        moksha_sample_params_t sp;
        moksha_default_sample_params(&sp);
        sp.temperature     = 0.8f;
        sp.xtc_probability = 0.5f;
        sp.xtc_threshold   = 0.05f;
        sp.repeat_penalty  = 0.85f;
        sp.rng_seed        = 1337ULL;
        int32_t acc[8]{};
        const int32_t n1 = moksha_decode_speculative(ctx, moksha_bos_token(ctx), &sp, acc, 8);
        CHECK(n1 >= 1, "moksha_decode_speculative at pos=0 failed!");
        const int32_t n2 = moksha_decode_speculative(ctx, acc[n1 - 1], &sp, acc, 8);
        CHECK(n2 >= 1, "moksha_decode_speculative at pos>=1 with XTC + repeat_penalty < 1.0 failed!");

        // Verify repeat_penalty < 1.0f rewards recent token in sample_logits!
        float lgt[8] = {1.0f, 1.05f, 0.5f, 0.2f, -1.0f, -2.0f, 0.0f, 0.1f};
        moksha::CandToken cands[8]{};
        moksha::SplitMix64 rng(42);
        moksha_sample_params_t sp_rep;
        moksha_default_sample_params(&sp_rep);
        sp_rep.temperature    = 0.0f;
        sp_rep.repeat_penalty = 0.5f; // < 1.0 rewards repetition: 1.0 / 0.5 = 2.0 > 1.05!
        const int32_t rec[1]  = {0};
        const int32_t picked  = moksha::sample_logits(lgt, 8, sp_rep, rng, rec, 1, cands);
        CHECK(picked == 0, "repeat_penalty < 1.0f failed to boost recent positive-logit token!");

        moksha_close(ctx);
        (void)std::remove(mtp_gguf.c_str());
        std::printf("  [PASS] Speculative pos=0 entry, XTC verify & repeat_penalty < 1.0f verified\n");
    }

    std::printf("=== [Gate F] ALL SECURITY & HARDENING GATES PASSED ===\n");
    return 0;
}
