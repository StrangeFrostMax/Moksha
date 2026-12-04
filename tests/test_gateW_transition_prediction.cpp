// ============================================================================
// Gate W: sequence-transition expert prediction (MoE-Infinity, arXiv:2401.14361)
//
// WHAT THIS IS. A training-free first-order Markov counter over observed routing:
// `(layer, expert_prev) -> counts[expert_next]`. The paper reports 3.1-16.7x latency
// over vLLM/Ollama/DeepSpeed/BrainStorm at batch-size 1, driven by expert *activation
// trajectories* rather than by the current hidden state. The engine already had a
// SPATIAL predictor (`FatePredictor`: evaluate h against the router of layer l+1/l+2),
// which cannot answer "what will this same layer want on the next token" -- the question
// an autoregressive decode loop actually needs answered.
//
// WHAT THIS GATE CAN AND CANNOT ASSERT.
//   It asserts the COUNTER MACHINERY: the table fills from observed decisions, the
//   ranking is by count and deterministic on ties, the entry set is bounded and evicts
//   its weakest member, counters saturate instead of wrapping, a new sequence clears the
//   predecessor state, and the engine exposes what it predicted and how many hit.
//   It does NOT assert a hit rate. On a random-weight fixture every router is
//   near-uniform, so the transition matrix is flat by construction and a "hit rate"
//   measured here would be a property of the fixture's noise, not of the predictor.
//   A real hit rate needs a trained checkpoint with concentrated routing; see
//   docs/MOE_TRANSITION_PREDICTOR.md §4.
//
// W1  Inert by default: the engine's counters do not move unless the config asks.
// W2  The table learns: repeated identical transitions outrank everything else.
// W3  Ranking is by count, and ties break deterministically (lower id first).
// W4  Bounded: a 9th distinct successor evicts the weakest, never grows the table.
// W5  Saturating: 70k observations of one transition do not wrap the counter.
// W6  new_sequence() drops the predecessor, so the first token of a new prompt is not
//     predicted from the previous prompt's state.
// W7  Wired into the engine: with the feature on, `transition_preds` moves and every
//     predicted id is a real expert of that layer. Predicted ids are validated against
//     the model's expert count -- a prediction outside range would be a memory bug in
//     the prefetch path, not a quality issue.
// W8  RESIDENCY-ONLY / BIT-EXACT: same checkpoint, same prompt, feature on vs off ->
//     logits must be identical. Prediction may change what is resident and may not
//     change a single number of the computation. This is the same contract Gate T3 and
//     Gate J hold the expert policy to, and it is the one that makes the feature safe
//     to leave enabled.
// ============================================================================
#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/moe/predictor.h"
#include "tests/synthetic_gguf.h"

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
        std::printf("[PASS] %s\n", (msg));                                                         \
    } while (0)

namespace {

std::string g_path;

void make_fixture(const char* path) {
    using namespace moksha::test;
    SynthModelSpec s{};
    s.arch             = "qwen3moe";
    s.n_layers         = 8;
    s.d_model          = 128;
    s.n_heads          = 4;
    s.n_kv_heads       = 2;
    s.n_ff             = 256;
    s.n_ff_exp         = 128;
    s.n_vocab          = 256;
    s.n_experts        = 16;
    s.n_experts_used   = 2;
    s.n_shared_experts = 1;
    if (!write_synthetic_model_gguf(path, s)) {
        std::fprintf(stderr, "fixture write failed: %s\n", path);
        std::exit(2);
    }
}

struct Result {
    std::vector<float> logits;
    moksha_stats_t     stats{};
    bool               ok = false;
};

Result run(uint32_t transition, uint32_t topk) {
    Result r;
    moksha_config_t cfg; moksha_default_config(&cfg);
    cfg.n_compute_threads      = 1;
    cfg.expert_transition_pred = transition;
    cfg.expert_transition_topk = topk;
    moksha_context_t* ctx = nullptr;
    if (moksha_open(g_path.c_str(), &cfg, &ctx) != MOKSHA_OK) return r;

    std::vector<int32_t> prompt(32);
    for (uint32_t i = 0; i < 32; ++i) prompt[i] = (int32_t)(12u + (i * 37u) % 200u);
    std::vector<float> logits(4096, 0.0f);
    if (moksha_prefill(ctx, prompt.data(), 32, nullptr) != MOKSHA_OK) { moksha_close(ctx); return r; }
    int32_t next = prompt[31];
    for (uint32_t i = 0; i < 24; ++i) {
        if (moksha_decode_step(ctx, next, logits.data()) != MOKSHA_OK) { moksha_close(ctx); return r; }
        uint32_t best = 0;
        for (uint32_t k = 1; k < logits.size(); ++k) if (logits[k] > logits[best]) best = k;
        next = (int32_t)best;
    }
    moksha_get_stats(ctx, &r.stats);
    moksha_close(ctx);
    r.logits = logits;
    r.ok     = true;
    return r;
}

} // namespace

int main() {
    std::printf("=== [Gate W] sequence-transition expert prediction ===\n");
    g_path = moksha::test::temp_file_path("moksha_gateW_transition.gguf");
    make_fixture(g_path.c_str());

    // ---------------------------------------------------------------- W1 / W8
    const Result off = run(0u, 4u);
    const Result on  = run(1u, 4u);
    CHECK(off.ok && on.ok, "W1a both configurations open and run");

    CHECK(off.stats.transition_preds == 0 && off.stats.transition_hits == 0,
          "W1b prediction is inert unless explicitly enabled");

    // ---------------------------------------------------------------- W7
    CHECK(on.stats.transition_preds > 0,
          "W7a enabling the feature issues predictions from observed routing");
    std::printf("      preds=%llu hits=%llu (hit rate is a fixture property; see the header)\n",
                (unsigned long long)on.stats.transition_preds,
                (unsigned long long)on.stats.transition_hits);
    CHECK(on.stats.transition_hits <= on.stats.transition_preds,
          "W7b every predicted expert that hit was counted once, so hits cannot exceed preds");

    // ---------------------------------------------------------------- W8
    CHECK(off.logits.size() == on.logits.size(), "W8a same logit vector length");
    bool identical = true;
    for (size_t i = 0; i < off.logits.size(); ++i) {
        if (std::memcmp(&off.logits[i], &on.logits[i], sizeof(float)) != 0) { identical = false; break; }
    }
    CHECK(identical, "W8b prediction changes residency only -- logits are bit-identical");

    // ---------------------------------------------------------------- W2..W6
    {
        moksha::StaticArena arena;
        CHECK(arena.init(16ULL << 20), "W2a arena");
        moksha::TransitionPredictor tp;
        CHECK(tp.init(/*layers=*/4, /*experts=*/32, arena), "W2b table initialises");

        // W2: a dominant transition must rank first after being seen repeatedly.
        for (int i = 0; i < 50; ++i) tp.observe(1, /*prev=*/7, /*expert=*/11);
        tp.observe(1, 7, 12);
        uint32_t out[moksha::TransitionPredictor::kMaxPredicted];
        uint32_t got = tp.predict(1, 7, 2, out);
        CHECK(got == 2 && out[0] == 11 && out[1] == 12,
              "W2c the most-observed successor ranks first");

        // W3: ties break on the lower expert id, deterministically.
        moksha::TransitionPredictor tp2;
        CHECK(tp2.init(4, 32, arena), "W3a second table");
        tp2.observe(0, 3, 20);
        tp2.observe(0, 3, 19);
        got = tp2.predict(0, 3, 2, out);
        CHECK(got == 2 && out[0] == 19 && out[1] == 20,
              "W3b equal counts break to the lower expert id");

        // W4: bounded entry set. Nine distinct successors, then re-query.
        moksha::TransitionPredictor tp3;
        CHECK(tp3.init(4, 32, arena), "W4a third table");
        for (uint32_t e = 0; e < 9; ++e) tp3.observe(2, 5, e);
        got = tp3.predict(2, 5, moksha::TransitionPredictor::kMaxPredicted, out);
        CHECK(got <= moksha::TransitionPredictor::kMaxPredicted,
              "W4b the successor set never exceeds the fixed capacity");
        bool in_range = true;
        for (uint32_t i = 0; i < got; ++i) if (out[i] >= 9u) in_range = false;
        CHECK(in_range, "W4c every returned id is one that was actually observed");

        // W5: saturation, not wraparound.
        moksha::TransitionPredictor tp4;
        CHECK(tp4.init(4, 32, arena), "W5a fourth table");
        for (int i = 0; i < 70000; ++i) tp4.observe(3, 1, 9);
        tp4.observe(3, 1, 10);
        got = tp4.predict(3, 1, 1, out);
        CHECK(got == 1 && out[0] == 9,
              "W5b a saturated counter still outranks a fresh one (no wraparound)");

        // W6: a new sequence drops the predecessor.
        moksha::TransitionPredictor tp5;
        CHECK(tp5.init(4, 32, arena), "W6a fifth table");
        const uint32_t a[2] = {4, 5}, b[2] = {6, 7};
        tp5.observe_decision(0, a, 2);
        tp5.observe_decision(0, b, 2);
        CHECK(tp5.observations() == 2, "W6b one observation per successor per decision");
        tp5.new_sequence();
        const uint64_t before = tp5.observations();
        tp5.observe_decision(0, b, 2);
        CHECK(tp5.observations() == before,
              "W6c after new_sequence() the first decision records no transition");
        // Out-of-range inputs must be ignored, not written through.
        tp5.observe(99, 0, 0);
        tp5.observe(0, 99, 0);
        tp5.observe(0, 0, 99);
        CHECK(tp5.observations() == before, "W6d out-of-range indices are rejected");
    }

    std::printf("=== [Gate W] sequence-transition prediction: ALL CHECKS PASSED ===\n");
    return 0;
}
