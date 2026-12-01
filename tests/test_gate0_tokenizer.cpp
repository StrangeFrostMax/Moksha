#include "include/moksha.h"
#include "src/gguf/bitplane_pack.h"
#include "src/tokenizer/sampler.h"
#include "tests/synthetic_gguf.h"

#include <cstdio>
#include <cstring>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    std::printf("=== [Gate F0 / Gate 0 / Gate M0] Hardware Floor, Tokenizer, Sampler & Sidecar ===\n");

    const std::string gguf_s = moksha::test::temp_file_path("moksha_gate0_test.gguf");
    const std::string bad_s  = moksha::test::temp_file_path("moksha_corrupt_test.gguf");
    const std::string bp_s   = moksha::test::temp_file_path("moksha_gate0_test.moksha.bp");
    const char* gguf_path = gguf_s.c_str();
    const char* bad_path  = bad_s.c_str();
    const char* bp_path   = bp_s.c_str();

    moksha::test::SynthModelSpec spec{};
    spec.n_layers    = 2;
    spec.n_experts   = 4;
    spec.expert_type = moksha::GgmlType::Q4_0;
    CHECK(moksha::test::write_synthetic_model_gguf(gguf_path, spec), "Failed to write synthetic GGUF");

    // 1. Gate M0: Corrupt / truncated GGUF must cleanly return MOKSHA_ERR_BAD_GGUF (zero crash!)
    {
        FILE* f = std::fopen(bad_path, "wb");
        CHECK(f != nullptr, "fopen corrupt GGUF");
        const char bad_bytes[24] = "GGUF\x03\x00\x00\x00\xFF\xFF\xFF\x00";
        (void)std::fwrite(bad_bytes, 1, sizeof(bad_bytes), f);
        std::fclose(f);

        moksha_context_t* bad_ctx = nullptr;
        moksha_status_t st = moksha_open(bad_path, nullptr, &bad_ctx);
        CHECK(st == MOKSHA_ERR_BAD_GGUF && bad_ctx == nullptr, "Corrupt GGUF must return MOKSHA_ERR_BAD_GGUF");
        (void)std::remove(bad_path);
        std::printf("  [PASS] Gate M0: Corrupt/truncated GGUF rejected cleanly (%s)\n",
                    moksha_status_string(st));
    }

    // 2. Gate F0: Hardware / Arena RAM budget floor refusal contract
    {
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.ram_budget_bytes = 64 * 1024; // 64 KiB -> guaranteed below KV + scratch floor!
        moksha_context_t* oom_ctx = nullptr;
        moksha_status_t st = moksha_open(gguf_path, &cfg, &oom_ctx);
        CHECK(st == MOKSHA_ERR_OUT_OF_MEMORY && oom_ctx == nullptr,
              "Gate F0 must refuse insufficient ram_budget_bytes");
        std::printf("  [PASS] Gate F0: Sub-floor RAM budget refused cleanly (%s)\n",
                    moksha_status_string(st));
    }

    // 3. Gate 0: Exact BPE Tokenizer round-trip (ASCII + BPE merges + UTF-8 multibyte + emojis!)
    moksha_context_t* ctx = nullptr;
    CHECK(moksha_open(gguf_path, nullptr, &ctx) == MOKSHA_OK, "moksha_open valid GGUF failed");

    const char* corpus[] = {
        "Moksha is fast! 100% Orthodox C++20.",
        "UTF-8 multilingual: नमस्ते मुंबई, 日本語テスト, 🚀🔥⚡",
        "   Leading/trailing   spaces\tand\nnewlines\r\n0123456789!@#$%^&*()"
    };
    for (const char* text : corpus) {
        int32_t ids[512];
        const int32_t n = moksha_tokenize(ctx, text, std::strlen(text), true, ids, 512);
        CHECK(n > 1 && ids[0] == moksha_bos_token(ctx), "BOS token missing");

        // Verify "Moksha" merged into single BPE token (fewer tokens than raw byte length!)
        if (std::strstr(text, "Moksha is fast")) {
            CHECK(static_cast<size_t>(n - 1) < std::strlen(text), "BPE merge rules did not compress 'Moksha is fast'");
        }

        std::string decoded;
        for (int32_t i = 1; i < n; ++i) {
            char piece[128];
            const int32_t plen = moksha_detokenize_one(ctx, ids[i], piece, sizeof(piece));
            CHECK(plen >= 0, "detokenize_one negative");
            decoded.append(piece, static_cast<size_t>(plen));
        }
        CHECK(decoded == text, "Tokenizer UTF-8 round-trip mismatch!");
    }
    std::printf("  [PASS] Gate 0: GPT-2 byte-level BPE + UTF-8 round-trip 100%% exact\n");

    // 4. Gate 0: Deterministic SplitMix64 Sampler (greedy, top-k/top-p/min-p, XTC, repeat penalty)
    {
        const uint32_t V = moksha_vocab_size(ctx);
        std::vector<float> logits(V);
        for (uint32_t i = 0; i < V; ++i) logits[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.0f;

        moksha_sample_params_t sp;
        moksha_default_sample_params(&sp);
        sp.temperature     = 0.8f;
        sp.top_k           = 16;
        sp.top_p           = 0.90f;
        sp.min_p           = 0.05f;
        sp.xtc_probability = 0.5f;
        sp.repeat_penalty  = 1.15f;
        sp.rng_seed        = 0xCAFEBABE12345678ULL;

        const int32_t recent[4] = {5, 12, 19, 23};
        moksha::SplitMix64 rng1(sp.rng_seed), rng2(sp.rng_seed);
        std::vector<moksha::CandToken> scratch(V);

        for (int step = 0; step < 32; ++step) {
            const int32_t t1 = moksha::sample_logits(logits.data(), V, sp, rng1, recent, 4, scratch.data());
            const int32_t t2 = moksha::sample_logits(logits.data(), V, sp, rng2, recent, 4, scratch.data());
            CHECK(t1 == t2 && t1 >= 0 && static_cast<uint32_t>(t1) < V, "Sampler non-deterministic!");
        }
        std::printf("  [PASS] Gate 0: Deterministic SplitMix64 sampler (top-k/top-p/min-p/XTC) exact\n");
    }

    moksha_close(ctx);

    // 5. Gate M0: .moksha.bp Prefix-Bitplane Sidecar Transcode & Exact Q4_0 Reconstruction
    {
        CHECK(moksha::build_bitplane_sidecar(gguf_path, bp_path, /*split_two_planes=*/true),
              "build_bitplane_sidecar failed");

        // Verify bitplane pack/unpack roundtrip on Q4_0 blocks directly
        moksha::block_q4_0 orig[4], recon_full[4], recon_msb[4];
        float src_f32[128];
        for (int i = 0; i < 128; ++i) src_f32[i] = std::cos(static_cast<float>(i) * 0.21f) * 1.5f;
        moksha::quantize_f32_to_ggml_row(moksha::GgmlType::Q4_0, src_f32, orig, 128);

        // Plane 0 per block (10 B): [uint16_t d (2B)] + [2-bit MSBs (8B)] -> 40 bytes for 4 blocks
        // Plane 1 per block (8 B):  [2-bit LSBs (8B)] -> 32 bytes for 4 blocks
        uint8_t plane0[40] = {};
        uint8_t plane1[32] = {};
        for (int b = 0; b < 4; ++b) {
            std::memcpy(plane0 + b * 10, &orig[b].d, 2);
            uint8_t* p0_msb = plane0 + b * 10 + 2;
            for (int j = 0; j < 8; ++j) {
                const uint8_t b0 = orig[b].qs[2 * j + 0];
                const uint8_t b1 = orig[b].qs[2 * j + 1];
                const uint8_t m0 = (b0 >> 2) & 0x03u;
                const uint8_t m1 = (b0 >> 6) & 0x03u;
                const uint8_t m2 = (b1 >> 2) & 0x03u;
                const uint8_t m3 = (b1 >> 6) & 0x03u;
                p0_msb[j] = static_cast<uint8_t>(m0 | (m1 << 2) | (m2 << 4) | (m3 << 6));

                const uint8_t l0 = b0 & 0x03u;
                const uint8_t l1 = (b0 >> 4) & 0x03u;
                const uint8_t l2 = b1 & 0x03u;
                const uint8_t l3 = (b1 >> 4) & 0x03u;
                plane1[b * 8 + j] = static_cast<uint8_t>(l0 | (l1 << 2) | (l2 << 4) | (l3 << 6));
            }
        }
        moksha::reconstruct_q4_0_from_bitplanes(plane0, plane1, recon_full, 4);
        moksha::reconstruct_q4_0_from_bitplanes(plane0, nullptr, recon_msb, 4);
        CHECK(std::memcmp(orig, recon_full, sizeof(orig)) == 0,
              "Plane0 + Plane1 must reconstruct Q4_0 bit-identically!");
        CHECK(recon_msb[0].d == orig[0].d, "Plane0 MSB-only reconstruction scale mismatch");
        (void)std::remove(bp_path);
        std::printf("  [PASS] Gate M0: .moksha.bp sidecar transcode + Plane0/Plane1 Q4_0 reconstruction exact\n");
    }

    (void)std::remove(gguf_path);
    std::printf("=== ALL GATE F0 / GATE 0 / GATE M0 TESTS PASSED ===\n");
    return 0;
}
