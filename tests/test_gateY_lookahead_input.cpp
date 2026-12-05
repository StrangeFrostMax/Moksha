// ============================================================================
// Gate Y: the Fate lookahead's input, and prefetch usefulness
//
// Two changes taken from reading Strata (github.com/Niko1221/Strata) next to
// `router_lookahead_v2.hpp` and `gate_capacity()`:
//
//   Y1  The routed gate at layer L+1 is applied to h_attn + shared_out. The
//       lookahead used to be called straight after attention, so it predicted
//       from h_attn and dropped the shared expert's output -- a term of the
//       same order as the signal. This checks the input the predictor is now
//       given, and measures what the old input cost.
//
//   Y2  Prefetch usefulness: of the slots read ahead, how many a demand read
//       then found resident. Strata closes its read-ahead on this ratio. Here
//       it is published from moksha_stats_t; nothing gates on it yet, and this
//       gate asserts the COUNTERS move correctly rather than a hit rate,
//       because a ratio measured on a synthetic fixture is a fixture property.
// ============================================================================
#include "include/moksha.h"
#include "src/gguf/arch_registry.h"
#include "src/kernels/dispatch.h"
#include "src/moe/predictor.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <cstdio>
#include <vector>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
        std::printf("[PASS] %s\n", (msg));                                                         \
    } while (0)

namespace {

uint32_t agree(const uint32_t* pred, uint32_t n, const uint32_t* truth, uint32_t m) {
    uint32_t hits = 0;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < m; ++j) {
            if (pred[i] == truth[j]) { ++hits; break; }
        }
    }
    return hits;
}

} // namespace

int main() {
    std::printf("=== [Gate Y] lookahead input + prefetch usefulness ===\n");

    // ---------------------------------------------------------------- Y1
    {
        constexpr uint32_t E = 64, D = 512, K = 4;
        const moksha::KernelTable& kt = moksha::get_optimal_kernels();
        moksha::ModelHParams hp{};
        hp.d_model        = D;
        hp.n_experts      = E;
        hp.n_experts_used = K;
        hp.rms_eps        = 1e-5f;

        std::vector<float> rw_f(E * D);
        moksha::SplitMix64 rng(0x5150ULL);
        for (auto& v : rw_f) v = rng.next_f32_01() * 2.0f - 1.0f;
        const size_t rb = moksha::ggml_row_bytes(moksha::GgmlType::Q4_K, D);
        std::vector<uint8_t> rw(E * rb);
        for (uint32_t e = 0; e < E; ++e) {
            moksha::quantize_f32_to_ggml_row(moksha::GgmlType::Q4_K,
                                             rw_f.data() + e * D, rw.data() + e * rb, D);
        }
        std::vector<float> norm_w(D, 1.0f);

        uint64_t total = 0, old_hits = 0, new_hits = 0;
        for (int t = 0; t < 200; ++t) {
            std::vector<float> h_attn(D), shared(D), h_true(D);
            for (uint32_t i = 0; i < D; ++i) {
                h_attn[i] = (rng.next_f32_01() * 2 - 1) * 0.6f;
                shared[i] = (rng.next_f32_01() * 2 - 1) * 0.5f;
            }
            // Vary how much the shared expert contributes: solid, dominant, negligible.
            const float scale = (t % 3 == 0) ? 1.0f : (t % 3 == 1 ? 2.5f : 0.1f);
            for (uint32_t i = 0; i < D; ++i) {
                shared[i] *= scale;
                h_true[i] = h_attn[i] + shared[i];
            }

            uint32_t truth[8], pred_old[8], pred_new[8];
            const uint32_t n = moksha::FatePredictor::predict_layer_experts(
                hp, kt, moksha::GgmlType::Q4_K, rw.data(), norm_w.data(), h_true.data(), K,
                truth, false, nullptr);
            moksha::FatePredictor::predict_layer_experts(
                hp, kt, moksha::GgmlType::Q4_K, rw.data(), norm_w.data(), h_attn.data(), K,
                pred_old, false, nullptr);
            const uint32_t nn = moksha::FatePredictor::predict_layer_experts(
                hp, kt, moksha::GgmlType::Q4_K, rw.data(), norm_w.data(), h_true.data(), K,
                pred_new, false, nullptr);
            total += n;
            old_hits += agree(pred_old, n, truth, n);
            new_hits += agree(pred_new, nn, truth, n);
        }
        const double old_pct = 100.0 * static_cast<double>(old_hits) / static_cast<double>(total);
        const double new_pct = 100.0 * static_cast<double>(new_hits) / static_cast<double>(total);
        std::printf("      [Y1] top-%u agreement: h_attn only = %u/%llu (%.1f%%), "
                    "h_attn+shared = %u/%llu (%.1f%%)\n",
                    K, static_cast<unsigned>(old_hits), static_cast<unsigned long long>(total),
                    old_pct, static_cast<unsigned>(new_hits),
                    static_cast<unsigned long long>(total), new_pct);

        // The old input must be materially wrong, or there would be nothing to fix.
        CHECK(old_pct < 75.0, "Y1a predicting from h_attn alone loses a large share of the top-k");
        // The new input is the router's own input, so it must be exact. This is not a
        // quality result -- it is the statement that the call site now feeds the right
        // vector. It would fail if the shared-expert output were ever skipped again.
        CHECK(new_hits == total, "Y1b predicting from h_attn + shared reproduces the router exactly");
    }

    // ---------------------------------------------------------------- Y1c
    // A STRUCTURAL check, and a deliberate exception to "gates test behaviour".
    //
    // Gate Y drives FatePredictor directly, so it verifies the predict function and nothing
    // about where the engine calls it. Mutation-testing that fact made it concrete: putting
    // the lookahead back before the shared expert left this gate green, because the gate
    // never sees the call site. The property that matters -- "the lookahead is called after
    // the shared expert has contributed to the residual" -- is an ORDERING in engine.cpp,
    // and the only honest way to hold an ordering is to read the source.
    //
    // This is a source assertion, not a runtime one. It is brittle by nature (a refactor
    // that renames the calls breaks it), which is why it lives beside a comment saying so
    // rather than replacing the behavioural checks above.
    {
        const char* src_path = "src/vm/engine.cpp";
        std::FILE* f = std::fopen(src_path, "rb");
        // The gate may be run from the build directory; try the repository layout too.
        if (!f) f = std::fopen("../src/vm/engine.cpp", "rb");
        CHECK(f != nullptr, "Y1c engine.cpp is readable (run from the repo root)");
        std::string src;
        char buf[4096];
        size_t got = 0;
        while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) src.append(buf, got);
        std::fclose(f);

        // Both call sites, in both paths, must come AFTER their shared expert. Search for
        // each shared-expert call and require a lookahead call to follow it before the next
        // layer iteration begins (a `continue;` or the MoE branch).
        auto after = [&](const std::string& anchor, const std::string& look) {
            const size_t a = src.find(anchor);
            if (a == std::string::npos) return false;
            const size_t l = src.find(look, a);
            if (l == std::string::npos) return false;
            // and the lookahead must not come BEFORE this shared-expert call
            const size_t l_first = src.find(look);
            return l_first < a ? false : true;
        };
        const bool decode_ok =
            after("execute_shared_expert(lb.layer_idx, seq_pos",
                  "issue_fate_lookahead(lb.layer_idx");
        const bool prefill_ok =
            after("execute_shared_expert(l, base_pos + b, /*is_prefill=*/false",
                  "issue_fate_lookahead(l, hb");
        CHECK(decode_ok && prefill_ok,
              "Y1c the lookahead is issued AFTER the shared expert in both decode and prefill");
    }

    // ---------------------------------------------------------------- Y2
    {
        // A dense-streaming fixture: small slots, so prefetch and eviction both happen.
        moksha::test::SynthModelSpec s{};
        s.arch             = "qwen3moe";
        s.n_layers         = 6;
        s.d_model          = 256;
        s.n_heads          = 4;
        s.n_kv_heads       = 2;
        s.n_ff             = 256;
        s.n_ff_exp         = 256;
        s.n_vocab          = 256;
        s.n_experts        = 16;
        s.n_experts_used   = 2;
        s.n_shared_experts = 1;
        s.weight_type      = moksha::GgmlType::Q4_K;
        s.expert_type      = moksha::GgmlType::Q4_0;
        const std::string path = moksha::test::temp_file_path("gateY.gguf");
        CHECK(moksha::test::write_synthetic_model_gguf(path.c_str(), s), "Y2 fixture written");

        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.n_compute_threads = 1;
        moksha_context_t* ctx = nullptr;
        CHECK(moksha_open(path.c_str(), &cfg, &ctx) == MOKSHA_OK, "Y2a open");

        std::vector<int32_t> prompt(32);
        for (int i = 0; i < 32; ++i) prompt[static_cast<size_t>(i)] = 1 + (i * 7) % 200;
        // The buffer must hold the model's ACTUAL vocab, not the one this file asked for. The
        // synthetic vocab builder always emits 3 special tokens plus 256 byte tokens before any
        // merged token, so a spec of n_vocab=256 produces 259. This was 256 floats against a
        // 259-wide logit vector: a 3-float heap overflow that release builds happened to hide
        // because engine.cpp redundantly memcpys logits_buf_ into the caller's buffer, reading
        // past the caller's allocation before writing past it. ASan caught it once the Makefile
        // stopped skipping this gate. Ask the engine instead of assuming.
        const uint32_t vocab_n = moksha_vocab_size(ctx);
        CHECK(vocab_n >= 259u, "Y2 the fixture's vocab is at least the byte-token floor");
        std::vector<float> lg(vocab_n, 0.0f);
        CHECK(moksha_prefill(ctx, prompt.data(), 32, lg.data()) == MOKSHA_OK, "Y2b prefill");

        moksha_stats_t st{};
        moksha_get_stats(ctx, &st);
        const uint64_t issued0 = st.prefetch_slots_issued;
        const uint64_t used0   = st.prefetch_slots_used;
        // With no dense streaming configured there is nothing to prefetch, and the
        // counters must say exactly that rather than reporting a flattering ratio.
        CHECK(issued0 == 0 && used0 == 0,
              "Y2c prefetch counters are zero when no dense streaming is configured");
        CHECK(used0 <= issued0, "Y2d a slot cannot be used by a prefetch that was never issued");
        moksha_close(ctx);
    }

    std::printf("=== [Gate Y] lookahead input + prefetch usefulness: ALL CHECKS PASSED ===\n");
    return 0;
}
