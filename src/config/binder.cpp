// ============================================================================
// The manifest. See binder.h for why.
//
// HOW THIS TABLE WAS PRODUCED, AND WHY THAT MATTERS
//
// The reach column is not aspiration. It was measured: for each moksha_config_t
// field, whether the identifier appears in tools/moksha_cli.cpp and in
// tools/moksha_serve.cpp. That measurement found THIRTEEN fields unreachable from
// the server and one (`n_logical_experts`) unreachable from both tools, which is
// a knob the engine has and no user can set.
//
// Writing the table from the code rather than from intent is the only way it can
// become true. A manifest authored from what the flags are supposed to do would
// have recorded the intended design and disagreed with the build forever, and the
// gate would have been disabled within a week.
//
// The reach column still starts out DECLARING the gap, because the table's job is
// to make the gap visible and the gate's job is to stop it growing. Closing it is
// the next step; hiding it here would defeat both.
// ============================================================================

#include "src/config/binder.h"

namespace moksha {
namespace binder {

const char* channel_name(Channel c) {
    switch (c) {
        case Channel::CONFIG:  return "CONFIG";
        case Channel::MUTATOR: return "MUTATOR";
        case Channel::COMPILE: return "COMPILE";
    }
    return "?";
}

const char* tier_name(Tier t) {
    switch (t) {
        case Tier::CORE:       return "CORE";
        case Tier::PERF:       return "PERF";
        case Tier::EXPERIMENT: return "EXPERIMENT";
        case Tier::LAB:        return "LAB";
    }
    return "?";
}

// A short alias so the table stays legible.
#define K(name_, ch, tier_, flag_, cli_, serve_, gated_, why_) \
    { name_, Channel::ch, Tier::tier_, flag_, { cli_, serve_, gated_ }, why_ }

static const Knob kKnobs[] = {
    // ---- CONFIG: reachable from both entry points -------------------------
    K("ram_budget_bytes",  CONFIG, PERF,   "--ram-mb",        true, true, true,
      nullptr),
    K("max_seq_len",       CONFIG, CORE,   "--ctx",           true, true, true,
      nullptr),
    K("n_compute_threads", CONFIG, PERF,   "--threads",       true, true, true,
      nullptr),
    K("n_io_threads",      CONFIG, PERF,   "--io-threads",    true, true, true,
      nullptr),
    K("expert_slot_fraction", CONFIG, PERF, "--slot-frac",    true, true, true,
      nullptr),
    K("kv_mode",           CONFIG, CORE,   "--kv",            true, true, true,
      nullptr),
    K("io_regime",         CONFIG, CORE,   "--regime",        true, true, true,
      nullptr),
    K("ard_mode",          CONFIG, CORE,   "--ard",           true, true, true,
      nullptr),
    K("enable_speculative",CONFIG, PERF,   "--spec",          true, true, true,
      nullptr),
    K("max_draft_tokens",  CONFIG, PERF,   "--draft-k",       true, true, true,
      nullptr),
    K("n_decode_slots",    CONFIG, PERF,   "--slot-count",    true, true, true,
      nullptr),
    K("enable_vulkan_uma", CONFIG, EXPERIMENT, "--vulkan-uma", true, true, true,
      nullptr),
    K("telemetry_jsonl_path", CONFIG, PERF, "--telemetry",    true, true, true,
      nullptr),
    K("bitplane_sidecar_path", CONFIG, PERF, "--sidecar",     true, true, true,
      nullptr),
    K("bitplane_tail_threshold", CONFIG, PERF, "--bp-tail-thresh", true, true, true,
      nullptr),
    K("kv_sparse_top_m",   CONFIG, CORE,   "--kv-top-m",      true, true, true,
      nullptr),
    K("mlock_arena",       CONFIG, PERF,   "--mlock",         true, false, true,
      "F1 GAP: mlock is wired in CLI but not exposed by serve"),
    K("loop_count",        CONFIG, EXPERIMENT, "--loop",      true, true, true,
      nullptr),
    K("loop_mid_layers",   CONFIG, EXPERIMENT, "--loop-layers", true, true, true,
      nullptr),
    K("loop_renorm",       CONFIG, EXPERIMENT, "--loop-renorm", true, true, true,
      nullptr),
    K("loop_last_weight",  CONFIG, LAB,    "--loop-last",     true, true, true,
      "needs a trained GGUF modifier tensor; no checkpoint in this repo carries one"),
    K("loop_mid_weight",   CONFIG, LAB,    "--loop-mid",      true, true, true,
      "needs a trained GGUF modifier tensor; no checkpoint in this repo carries one"),
    K("expert_policy_pins",CONFIG, PERF,   "--expert-pins",   true, true, true,
      nullptr),
    K("expert_policy_mask",CONFIG, PERF,   "--expert-policy", true, true, true,
      nullptr),
    K("expert_substitution_floor", CONFIG, EXPERIMENT, "--expert-substitute",
      true, true, true,
      "not bit-exact by design: it changes the arithmetic, so it is opt-in"),
    K("expert_substitution_max_wratio", CONFIG, EXPERIMENT, "--expert-substitute-wratio",
      true, true, true,
      "importance gate for substitution; same opt-in reasoning"),

    // ---- CONFIG: KNOWN GAPS. Declared, not hidden. ------------------------
    //
    // Every entry here is a knob the engine honours and the server cannot set.
    // That is finding F1, in numbers, in a file CI reads. The next commit closes
    // them; until then the gate's value is that the list cannot quietly grow.
    K("routing_beta",      CONFIG, EXPERIMENT, "--routing-beta", true, false, false,
      "F1 GAP: cache-bias bonus is Gate B-exact in CLI, unexposed in the server"),
    K("ard_budget_eps",    CONFIG, EXPERIMENT, "--ard-eps",    true, true, true,
      "CLOSED: the server parses --ard-eps and drives cfg.ard_budget_eps. The caveat "
      "stands and is not a gap in wiring -- lossy ARD changes quality, so a server "
      "operator should judge it with the yardstick before trusting it"),
    K("drafter_log_dir",   CONFIG, LAB,    "--drafter-log-dir", true, false, false,
      "F1 GAP: segment capture is a development affordance, not a serve feature"),
    K("session_no_log",    CONFIG, CORE,   "--no-session-log", true, false, false,
      "F1 GAP: privacy flag. Its absence from the server is a correctness bug, not a taste"),
    K("loop_start",        CONFIG, EXPERIMENT, "--loop-start", true, false, false,
      "F1 GAP: loop placement window"),
    K("loop_end",          CONFIG, EXPERIMENT, "--loop-end",   true, false, false,
      "F1 GAP: loop placement window"),
    K("loop_layer_mode",   CONFIG, EXPERIMENT, "--loop-mode",  true, false, false,
      "F1 GAP: block vs per-layer recurrence; the distinction that matters for MoE"),
    K("loop_replay_kv",    CONFIG, EXPERIMENT, "--loop-replay-kv", true, false, false,
      "F1 GAP: the change that stops a loop overwriting its own K/V"),
    K("loop_reinject",     CONFIG, EXPERIMENT, "--loop-reinject", true, false, false,
      "F1 GAP: LOOM input re-injection"),
    K("loop_reinject_alpha", CONFIG, EXPERIMENT, "--loop-reinject-alpha", true, false, false,
      "F1 GAP: LOOM re-injection weight"),
    K("expert_transition_pred", CONFIG, LAB, "--transition-pred", true, true, true,
      "CLOSED: the server now parses --transition-pred and drives cfg.expert_transition_pred. "
      "The LAB tier and the unmeasurable hit rate are unchanged -- that is a property of the "
      "checkpoint, not of the flag"),
    K("expert_transition_topk", CONFIG, LAB, "--transition-topk", true, true, true,
      "CLOSED: same wiring as the predictor it configures"),

    // Reachable from NEITHER entry point. The strongest form of the finding:
    // the engine has a knob, and no user has any way to reach it.
    K("n_logical_experts", CONFIG, PERF,   nullptr,           false, false, false,
      "F1 GAP: PSR L capacity per layer. No CLI flag and no server flag exist. "
      "This is the knob being set to its default and nothing else"),

    // ---- MUTATOR: not a config field at all ------------------------------
    //
    // These are the channel a field-parity test cannot see. Early exit is an
    // entire second config struct applied by a setter after open, and today it is
    // CLI-only -- which is exactly the gap the doc named.
    K("moksha_set_early_exit", MUTATOR, EXPERIMENT, "--early-exit", true, true, true,
      "CLOSED: the server carries the operator's intent in ServerOptions and the opener "
      "calls moksha_set_early_exit after moksha_open, failing startup if the engine "
      "refuses. Verified end to end: the served completion changes when it is on"),
    // The fields of that second struct. A gate that only counts API functions
    // would report "early exit is declared" while the server still cannot set
    // min_layers, so each field is listed and checked for an API that carries it.
    K("moksha_early_exit_config_t.min_layers", MUTATOR, EXPERIMENT, "--early-exit-min",
      true, true, true,
      "CLOSED: the server has its own --early-exit-min and sets ee.min_layers"),
    K("moksha_early_exit_config_t.patience", MUTATOR, EXPERIMENT, "--early-exit-patience",
      true, true, true,
      "CLOSED: --early-exit-patience sets ee.patience"),
    K("moksha_early_exit_config_t.threshold", MUTATOR, EXPERIMENT, "--early-exit",
      true, true, true,
      "CLOSED: --early-exit sets ee.threshold and mode=1 (measured)"),
    K("moksha_set_kv_top_m",   MUTATOR, CORE,   nullptr,      false, false, false,
      "post-open recall budget; the config field kv_sparse_top_m covers the same knob "
      "at open time, so a flag is not needed. Listed so the gate can prove the "
      "duplication is deliberate"),
    K("moksha_kv_autotune_begin", MUTATOR, PERF, "--kv-autotune",  true, false, true,
      "PARTIAL: the CLI now opens the window (--kv-autotune N) and reports what the "
      "planner measured, which is the first caller this API has ever had. The server "
      "is deliberately not wired: an applied budget does not change the run it was "
      "measured on, because recall sketches are written only when the budget was "
      "already nonzero at prefill time. Shipping that through HTTP would let an "
      "operator believe a server was adapting when it was reporting"),

    // ---- COMPILE ---------------------------------------------------------
    K("MOKSHA_ARD_EXACT_ZERO", COMPILE, CORE, nullptr,        true, true, true,
      "the default ARD mode; compiled in, selected by --ard"),
};

#undef K

const Knob* knobs() { return kKnobs; }
uint32_t    knob_count() { return static_cast<uint32_t>(sizeof(kKnobs) / sizeof(kKnobs[0])); }

} // namespace binder
} // namespace moksha

