// ============================================================================
// Gate AC -- batch width that does not divide the context must not fail the batch
//
// THE BUG THIS EXISTS FOR. `MokshaEngine::batch_begin(width)` refused any width
// where `max_seq_len % width != 0`, because `KvCache::select_slot()` cannot carve
// an evenly-addressable sub-window otherwise. Refusing is correct for select_slot.
// It was wrong for batch_begin, because the width it receives is not a
// reservation -- it is the number of requests the HTTP server happened to admit
// this cycle (`const uint32_t W = resident_` in openai_server.cpp). So an unlucky
// ARRIVAL COUNT decided whether the batch worked:
//
//   max_seq_len 4096 + three concurrent requests -> 4096 % 3 != 0
//   -> batch_begin false -> the server marks every slot failed
//   -> all three requests answered with an error, deterministically.
//
// Refused widths by context (width 2..8): 4096 -> {3,5,6,7}, 8192 -> {3,5,6,7},
// 32768 -> {3,5,6,7}, 12288 -> {5,7}. Those are common model configuration -- a
// 4096-context model is the single most common GGUF context length.
//
// WHY NO EXISTING GATE CAUGHT IT. Every gate that batches uses a fixture whose
// context length is a power of two times the widths it exercises: Gate M uses
// 1024 and width 2, Gate L uses the synthetic default 2048. 1024 % 2 == 0 and
// 2048 % 2 == 0 and 2048 % 4 == 0, so the refusal path was never entered. The
// gate below deliberately picks a context where the REQUESTED width does not
// divide, which is the only way to reach the code.
//
// AC1  batch_begin(3) on a 4096-context model succeeds (it did not before).
// AC2  the accepted width is 2 -- the largest divisor of 4096 below the request.
// AC3  the fitted batch still produces bit-identical logits to running each
//      sequence alone. Narrowing the width must change HOW MANY sequences share
//      the pass, never WHAT they compute; Gate G9's contract is not relaxed.
// AC4  a width that divides exactly is passed through unchanged (no silent
//      narrowing when the caller's request is already serviceable).
// AC5  batch_end() clears the fitted marker, so a narrowed batch cannot make the
//      next batch believe it was narrowed.
// ============================================================================

#include "include/moksha.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    if (cond) {
        std::printf("  [PASS] %s\n", what);
    } else {
        std::printf("  [FAIL] %s\n", what);
        ++g_fail;
    }
}

constexpr uint32_t kCtx     = 4096;   // divisible by 2 and 4, NOT by 3, 5, 6 or 7
constexpr uint32_t kSeed    = 8;
constexpr uint32_t kSlots   = 4;

moksha_context_t* open_ctx(const char* path) {
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.io_regime          = MOKSHA_IO_RESIDENT;
    cfg.max_seq_len        = kCtx;
    cfg.kv_mode            = MOKSHA_KV_TURBO4;
    cfg.enable_speculative = false;
    cfg.n_decode_slots     = kSlots;
    cfg.n_compute_threads  = 1;
    moksha_context_t* ctx = nullptr;
    if (moksha_open(path, &cfg, &ctx) != MOKSHA_OK) return nullptr;
    return ctx;
}

} // namespace

int main() {
    std::printf("Gate AC -- batch width fitting against a context that does not divide\n");
    std::printf("  context = %u (refuses widths 3, 5, 6, 7)\n", kCtx);

    moksha::test::SynthModelSpec s{};
    s.arch             = "qwen3moe";
    s.n_layers         = 4;
    s.d_model          = 128;
    s.n_heads          = 4;
    s.n_kv_heads       = 2;
    s.n_ff             = 128;
    s.n_ff_exp         = 128;
    s.n_vocab          = 256;
    s.n_experts        = 8;
    s.n_experts_used   = 2;
    s.n_shared_experts = 1;
    s.weight_type      = moksha::GgmlType::Q4_K;
    s.expert_type      = moksha::GgmlType::Q4_0;

    const std::string path = moksha::test::temp_file_path("gateAC.gguf");
    check(moksha::test::write_synthetic_model_gguf(path.c_str(), s), "AC0 fixture written");

    // ---- reference: each sequence alone, single-sequence path ----------------
    int32_t prompts[4][kSeed];
    for (uint32_t p = 0; p < 4; ++p) {
        for (uint32_t i = 0; i < kSeed; ++i) {
            prompts[p][i] = static_cast<int32_t>(1 + (p * 37 + i * 11) % 200);
        }
    }
    const int32_t step_tok = 7;

    moksha_context_t* ref = open_ctx(path.c_str());
    check(ref != nullptr, "AC0 single-sequence context opens at a 4096 context");
    if (!ref) return 1;

    const uint32_t V = moksha_vocab_size(ref);
    std::vector<std::vector<float>> solo(4);
    {
        std::vector<float> scratch(V, 0.0f);
        for (uint32_t p = 0; p < 2; ++p) {
            solo[p].assign(V, 0.0f);
            const bool ok =
                moksha_prefill(ref, prompts[p], kSeed, scratch.data()) == MOKSHA_OK &&
                moksha_decode_step(ref, step_tok, solo[p].data()) == MOKSHA_OK;
            check(ok, "AC0 reference prefill+decode");
            moksha_reset_kv(ref);
        }
    }
    moksha_close(ref);

    // ---- AC1: a 3-wide batch on a 4096 context must be accepted --------------
    moksha_context_t* ctx = open_ctx(path.c_str());
    check(ctx != nullptr, "AC0 batch context opens");
    if (!ctx) return 1;

    check(moksha_batch_supported(ctx), "AC1 the fixture reports batch support");

    const bool began = moksha_batch_begin(ctx, 3);
    check(began,
          "AC1 batch_begin(3) succeeds on a 4096 context (was a hard refusal; "
          "the server then failed all three requests)");
    if (!began) {
        // Report what the engine said, so a future regression names its reason.
        const char* err = moksha_last_error(ctx);
        std::printf("       engine said: %s\n", (err && err[0]) ? err : "(no message)");
        moksha_close(ctx);
        std::remove(path.c_str());
        return 1;
    }

    // ---- AC2: it was fitted down to 2, not silently widened or kept at 3 -----
    const uint32_t got = moksha_batch_width(ctx);
    std::printf("       requested 3, accepted %u\n", got);
    check(got == 2, "AC2 width fitted to 2 (the largest divisor of 4096 below 3)");

    // ---- AC3: the fitted batch is still bit-identical to solo runs ----------
    {
        std::vector<float> scratch(V, 0.0f);
        bool prefill_ok = true;
        for (uint32_t i = 0; i < got; ++i) {
            if (moksha_batch_prefill_slot(ctx, i, prompts[i], kSeed, scratch.data()) != MOKSHA_OK) {
                prefill_ok = false;
            }
        }
        check(prefill_ok, "AC3 every fitted slot prefills");

        std::vector<float> bat(static_cast<size_t>(got) * V, 0.0f);
        int32_t toks[4] = {step_tok, step_tok, step_tok, step_tok};
        const uint32_t adv = moksha_batch_decode_step(ctx, toks, bat.data());
        check(adv == got, "AC3 decode advanced every fitted slot");

        for (uint32_t i = 0; i < got; ++i) {
            float worst = 0.0f;
            for (uint32_t v = 0; v < V; ++v) {
                const float d = std::fabs(bat[static_cast<size_t>(i) * V + v] - solo[i][v]);
                if (d > worst) worst = d;
            }
            std::printf("       slot %u max|diff| = %.3e\n", i, static_cast<double>(worst));
            check(worst == 0.0f,
                  "AC3 fitted-width logits are bit-identical to the single-sequence path");
        }
    }

    moksha_batch_end(ctx);

    // ---- AC5: the fitted marker does not leak into the next batch -----------
    check(moksha_batch_width(ctx) == 0, "AC5 batch_end clears the width");

    // ---- AC4: a width that divides exactly is honoured verbatim -------------
    {
        const bool ok4 = moksha_batch_begin(ctx, 4);
        check(ok4, "AC4 batch_begin(4) on a 4096 context is accepted");
        if (ok4) {
            check(moksha_batch_width(ctx) == 4,
                  "AC4 an exactly-dividing width is NOT narrowed");
            moksha_batch_end(ctx);
        }
    }

    moksha_close(ctx);
    std::remove(path.c_str());

    if (g_fail) {
        std::printf("Gate AC: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("Gate AC: all checks passed\n");
    return 0;
}
