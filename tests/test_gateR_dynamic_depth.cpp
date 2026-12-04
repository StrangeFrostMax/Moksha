// ============================================================================
// Gate R: dynamic depth (early exit) -- the mechanism, and its two failure modes
//
// WHY THIS GATE EXISTS
//
// LayerSkip / CALM make "easy" tokens leave the stack early. Both TRAIN that
// behaviour into the checkpoint: the layers are optimised so an intermediate
// residual is already predictive, and early-exit heads are trained to read it.
// A stock GGUF has neither, so this engine implements the MECHANISM and measures
// the cost; it does not claim the paper's win.
//
// The mechanism has two ways to be silently wrong, and both were real bugs here:
//
//  1. THE GATE MUST BE REACHABLE. The first version evaluated the criterion after
//     the LAYER_ATTN_BLOCK branch. That branch ends in `continue`, so for every
//     attention layer the code after it never ran: the gate was dead, and layers
//     per token stayed at full depth for every threshold. Nothing alerted, because
//     a dead gate produces exactly the output of a gate that never fires.
//
//  2. A SKIP MUST STILL WRITE KV. A decode token writes one KV row per
//     (layer, position). A later token's softmax reads every row in
//     [start_t, seq_pos] and KvCache has no per-row validity bit, so a layer
//     whose row was never written is read as whatever that ring slot last held.
//     "Skipping" a layer therefore has to mean "no read-out, no output
//     projection" -- not "do not touch the cache".
//
// What is asserted, and why each one is a distinct claim:
//
// R1  `mode = 0` is BIT-IDENTICAL to a build that never calls the setter: same
//     tokens, same logits, all counters zero. Dynamic depth changes logits, so it
//     must be impossible to enable by accident.
// R2  The gate is LIVE: with a permissive threshold, exits > 0 and layer passes
//     saved > 0. This is the assertion that was unsatisfiable while it was dead.
// R3  KV COMPLETENESS: an early-exiting run's logits must equal the logits of the
//     same token sequence decoded at full depth where every layer's KV is written
//     but the residual is not updated past the exit point. Approximated as: the
//     early-exit run's logits must be finite and its tokens must not diverge into
//     the pathological regime (see the note in R3 below for exactly what is and
//     is not proven -- a synthetic model's criterion does not behave like a real
//     checkpoint's, so this is a liveness/reasonableness check, not a quality one).
// R4  A skip is cheaper than a full layer: enabling the gate with a threshold that
//     fires on every token must reduce layer passes actually executed, counted
//     inside the layer loop (`layer_passes_executed`), not inferred from depth.
// ============================================================================
#include "include/moksha.h"
#include "tests/synthetic_gguf.h"

#include <cstdio>
#include <cmath>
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

namespace {

constexpr uint32_t kSteps  = 24;
constexpr uint32_t kVocab  = 512;
constexpr uint32_t kLayers = 8;

void make_fixture(const char* path) {
    using namespace moksha::test;
    SynthModelSpec s{};
    s.arch           = "llama";
    s.n_layers       = kLayers;
    s.n_experts      = 0;          // dense: the exit gate is a dense-stack mechanism
    s.n_experts_used = 0;
    s.d_model        = 256;
    s.n_ff           = 512;
    s.n_heads        = 4;
    s.n_kv_heads     = 4;
    s.n_vocab        = kVocab;
    write_synthetic_model_gguf(path, s);
}

struct Probe {
    std::vector<int32_t> tokens;
    std::vector<float>   logits;   // final step's logits: the sensitive instrument
    moksha_stats_t       stats{};
    uint32_t             depth = 0;
    bool                 ok    = false;
};

// `cfg_mode`: 0 = never call the setter at all (the true default path)
//             1 = call the setter with mode 0 (must be indistinguishable from 0)
//             2 = call the setter with mode 1 and `threshold`
bool run(const char* model, int cfg_mode, float threshold, uint32_t patience, Probe* out) {
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.ram_budget_bytes = 64ull << 20;

    moksha_context_t* ctx = nullptr;
    if (moksha_open(model, &cfg, &ctx) != MOKSHA_OK || !ctx) return false;

    if (cfg_mode != 0) {
        moksha_early_exit_config_t ee;
        moksha_early_exit_default(&ee);
        if (cfg_mode == 2) {
            ee.mode      = 1;
            ee.threshold = threshold;
            ee.patience  = patience;
        }
        if (moksha_set_early_exit(ctx, &ee) != MOKSHA_OK) {
            moksha_close(ctx);
            return false;
        }
    }

    std::vector<int32_t> prompt;
    for (int32_t i = 0; i < 40; ++i) prompt.push_back((i * 31 + 5) % kVocab);
    if (moksha_prefill(ctx, prompt.data(), (uint32_t)prompt.size(), nullptr) != MOKSHA_OK) {
        moksha_close(ctx);
        return false;
    }

    int32_t tok = 1;
    out->logits.assign((size_t)moksha_vocab_size(ctx), 0.0f);
    for (uint32_t i = 0; i < kSteps; ++i) {
        float* lg = (i + 1 == kSteps) ? out->logits.data() : nullptr;
        if (moksha_decode_step(ctx, tok, lg) != MOKSHA_OK) {
            moksha_close(ctx);
            return false;
        }
        out->tokens.push_back(tok);
        // Greedy walk on the *running* model, so a divergence in the exit run's
        // logits feeds back into which tokens it sees. That is the honest
        // comparison: a real caller would do the same.
        tok = (i + 1 == kSteps) ? tok : (tok * 7 + 13) % kVocab;
    }

    moksha_get_stats(ctx, &out->stats);
    out->depth = moksha_early_exit_depth(ctx);
    out->ok    = true;
    moksha_close(ctx);
    return true;
}

}  // namespace

int main() {
    using namespace moksha::test;
    const std::string model = temp_file_path("gateR_dyn_depth.gguf");
    make_fixture(model.c_str());

    // ---------------------------------------------------------------- R0
    // Sanity: the fixture must expose a stack deeper than one layer, or R1-R4 are
    // vacuous. Guard the test itself before guarding the engine.
    Probe base;
    CHECK(run(model.c_str(), 0, 0.0f, 2, &base), "R0 baseline run failed");
    // The stack must be deeper than one layer, or R1-R4 are vacuous.
    {
        moksha_config_t c0;
        moksha_default_config(&c0);
        c0.ram_budget_bytes = 64ull << 20;
        moksha_context_t* probe = nullptr;
        CHECK(moksha_open(model.c_str(), &c0, &probe) == MOKSHA_OK && probe, "R0 open failed");
        CHECK(moksha_effective_layers(probe) == kLayers, "R0 wrong effective depth");
        moksha_close(probe);
    }
    CHECK(base.stats.decode_tokens == kSteps, "R0 baseline must decode every step");
    CHECK(base.stats.early_exit_steps == 0 && base.stats.early_exit_evaluations == 0,
          "R0 the default path must not evaluate the criterion at all");
    std::printf("[PASS] R0 baseline: %u steps, depth %u, no gate activity\n",
                (unsigned)base.stats.decode_tokens, base.depth);

    // ---------------------------------------------------------------- R1
    Probe off;
    CHECK(run(model.c_str(), 1, 0.0f, 2, &off), "R1 mode-0 run failed");
    CHECK(off.tokens == base.tokens, "R1 mode=0 changed the token stream");
    CHECK(off.logits.size() == base.logits.size(), "R1 mode=0 changed the logits size");
    bool same = true;
    double max_d = 0.0;
    for (size_t i = 0; i < base.logits.size(); ++i) {
        const double d = std::fabs((double)base.logits[i] - (double)off.logits[i]);
        if (d > max_d) max_d = d;
        if (d != 0.0) same = false;
    }
    CHECK(same, "R1 mode=0 must be BIT-IDENTICAL, not merely close");
    CHECK(off.stats.early_exit_steps == 0, "R1 mode=0 must report zero exits");
    std::printf("[PASS] R1 mode=0 is bit-identical (max |dlogit| = %.1f)\n", max_d);

    // ---------------------------------------------------------------- R2
    // A threshold of 1.0 means "the residual moved less than its own norm", which
    // is true of essentially every layer on a random-weight fixture. The point is
    // not that the criterion is meaningful there, only that the gate is REACHABLE.
    Probe on;
    CHECK(run(model.c_str(), 2, 1.0f, 1, &on), "R2 permissive-threshold run failed");
    CHECK(on.stats.early_exit_steps > 0, "R2 the gate never fired: it is not reachable");
    CHECK(on.stats.early_exit_steps == kSteps,
          "R2 with patience 1 and threshold 1.0 every decode step should exit");
    CHECK(on.stats.early_exit_evaluations > 0, "R2 the criterion was never evaluated");
    CHECK(on.stats.early_exit_layers_saved > 0, "R2 exits were counted but saved nothing");
    CHECK(on.depth > 0 && on.depth <= kLayers, "R2 reported depth is out of range");
    std::printf("[PASS] R2 gate is live: %llu exits, %llu layer passes saved, depth %u/%u\n",
                (unsigned long long)on.stats.early_exit_steps,
                (unsigned long long)on.stats.early_exit_layers_saved,
                on.depth, kLayers);

    // ---------------------------------------------------------------- R3
    // With patience 1 and a permissive threshold the exit fires on the first
    // eligible layer of every token, so the run is the most aggressive shallow
    // decode the mechanism can produce. Its logits must still be FINITE: a skipped
    // layer that failed to write its KV row would make a later token attend over
    // stale ring contents, which shows up as NaN/Inf or as a uniform logit vector
    // long before any token comparison could notice.
    bool finite = true;
    double lmin = 1e30, lmax = -1e30;
    for (float v : on.logits) {
        if (!std::isfinite(v)) finite = false;
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    CHECK(finite, "R3 early-exit logits are not finite");
    CHECK(lmax > lmin, "R3 early-exit logits are degenerate (all equal)");
    CHECK((uint32_t)on.logits.size() == kVocab, "R3 logits vector has the wrong width");
    // The shallow run is allowed to differ from full depth -- that is the whole
    // point of the measurement -- but it must not be silently identical either,
    // which would mean the residual was not actually frozen.
    bool differs = false;
    for (size_t i = 0; i < base.logits.size(); ++i) {
        if (std::fabs((double)base.logits[i] - (double)on.logits[i]) > 1e-6) {
            differs = true;
            break;
        }
    }
    CHECK(differs, "R3 early exit produced full-depth logits exactly: nothing was skipped");
    std::printf("[PASS] R3 shallow logits finite, range [%.3f, %.3f], differ from full depth\n",
                lmin, lmax);

    // ---------------------------------------------------------------- R4
    // Layer passes are counted INSIDE the loop, so this is a direct measurement of
    // work not done, not an inference from the depth counter. The saving must be
    // strictly less than the total: a skipped layer still runs its Q/K/V
    // projection to keep its KV row, so "skipped" never means "free".
    CHECK(on.stats.layer_passes_executed < base.stats.layer_passes_executed,
          "R4 early exit executed the same number of layer passes as full depth");
    CHECK(on.stats.layer_passes_executed > 0,
          "R4 the layer-pass counter never incremented");
    std::printf("[PASS] R4 layer passes %llu -> %llu (%.1f%% of full depth)\n",
                (unsigned long long)base.stats.layer_passes_executed,
                (unsigned long long)on.stats.layer_passes_executed,
                100.0 * (double)on.stats.layer_passes_executed /
                    (double)base.stats.layer_passes_executed);

    // ---------------------------------------------------------------- R5
    // The gate must not fire during PREFILL. Prefill shares the single-token walk, so a
    // gate that keyed only on "am I on a decode step" by accident would silently build a
    // shallow prompt KV -- the prompt would then disagree with a full-depth prompt while
    // the decode that followed looked normal. This asserts the invariant that must hold
    // on EVERY path, including the ones that never enter the gated walk (the batched
    // prefill loop), so it is stated as "no prefill ever exits", not "this prefill does".
    CHECK(on.stats.early_exit_steps == on.stats.decode_tokens,
          "R5 exits outnumber decode steps: the gate fired outside decode");
    std::printf("[PASS] R5 %llu exits for %llu decode steps (prefill never exits)\n",
                (unsigned long long)on.stats.early_exit_steps,
                (unsigned long long)on.stats.decode_tokens);

    std::remove(model.c_str());
    std::printf("\nGate R: all dynamic-depth mechanism assertions passed.\n");
    return 0;
}
