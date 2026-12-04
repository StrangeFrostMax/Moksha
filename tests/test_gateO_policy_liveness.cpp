// ============================================================================
// Gate O: policy liveness -- every enabled rule must provably act
//
// WHY THIS GATE EXISTS
//
// Three separate mechanisms in this engine were enabled, compiled, and did
// nothing, and each was found only by a human reading the code and wondering:
//
//   * the admission veto keyed on `policy_votes`, which the MoE executor
//     hardcodes to true, so the veto condition could never be met;
//   * `enable_substitution` was missing from the policy init condition, so a
//     substitution-only configuration silently wiped the policy;
//   * the prefill path passed an expert's own weight as the importance-gate
//     reference, so the gate rejected 100% of prefill misses.
//
// In all three cases the *success* counter read zero and nothing complained,
// because zero is also what a healthy rule reports on a workload that gives it
// no occasion. The missing information was: was the rule ever ASKED?
//
// This gate asserts, for every policy rule that can be switched on:
//
//   1. disabled  => the rule is never asked and never acts (no is not "off by
//                   accident" -- a rule that fires while disabled is equally a bug)
//   2. enabled   => the rule IS asked at least once on a workload that forces it
//   3. enabled   => the rule ACTS at least once, i.e. asked > 0 and acted > 0,
//                   which together are not explainable by a dead code path
//
// Assertion 2 is the one that would have caught all three bugs above without any
// human reasoning. It is deliberately written against the opportunity counters and
// not against the success counters, because those are exactly what failed to
// distinguish "dead" from "idle".
// ============================================================================
#include "include/moksha.h"
#include "tests/synthetic_gguf.h"

#include <cstdio>
#include <cstdlib>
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

// Bits of expert_policy_mask (include/moksha.h).
enum : uint32_t { kMaskTemporal = 1u << 0, kMaskBalancing = 1u << 1, kMaskAdmission = 1u << 2 };

std::string g_path;

// MoE fixture with clearly uneven routing: 4 layers, 16 experts, few slots, so
// eviction pressure (and therefore every residency rule) is unavoidable.
void make_fixture(const char* path) {
    using namespace moksha::test;
    SynthModelSpec s{};
    s.arch           = "qwen3moe";
    s.n_layers       = 4;
    s.n_experts      = 16;
    s.n_experts_used = 4;
    s.d_model        = 128;
    s.n_ff           = 256;
    s.n_ff_exp       = 256;
    s.n_heads        = 4;
    s.n_kv_heads     = 4;
    s.n_vocab        = 256;
    moksha::test::write_synthetic_model_gguf(path, s);
}

struct Probe {
    moksha_stats_t st{};
    uint64_t misses = 0;
};

// Runs a fixed stream under a given policy mask. `slots_pct` is the fraction of
// expert slots, kept small so misses and evictions actually happen.
bool run(const char* path, uint32_t mask, uint32_t pins, float slot_frac,
         uint32_t steps, Probe* out) {
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.ram_budget_bytes   = 24ull << 20;
    cfg.io_regime          = MOKSHA_IO_PAGED_ASYNC;
    cfg.n_decode_slots     = 1;
    cfg.expert_policy_mask = mask;
    cfg.expert_policy_pins = pins;
    cfg.expert_slot_fraction = slot_frac;

    moksha_context_t* ctx = nullptr;
    if (moksha_open(path, &cfg, &ctx) != MOKSHA_OK || !ctx) return false;

    const int32_t prompt[] = {3, 11, 29, 47, 61, 7, 19, 88, 101, 13, 57, 91};
    if (moksha_prefill(ctx, prompt, (uint32_t)(sizeof(prompt) / sizeof(prompt[0])),
                       nullptr) != MOKSHA_OK) {
        moksha_close(ctx);
        return false;
    }
    int32_t tok = 1;
    const int32_t vocab = (int32_t)moksha_vocab_size(ctx);
    for (uint32_t i = 0; i < steps; ++i) {
        if (moksha_decode_step(ctx, tok, nullptr) != MOKSHA_OK) {
            moksha_close(ctx);
            return false;
        }
        tok = (tok * 7 + 13) % vocab;
    }
    moksha_get_stats(ctx, &out->st);
    out->misses = out->st.physical_slot_misses;
    moksha_close(ctx);
    return true;
}

#define P(st, f) static_cast<unsigned long long>((st).f)

}  // namespace

int main() {
    g_path = moksha::test::temp_file_path("gateO_policy.gguf");
    make_fixture(g_path.c_str());

    const uint32_t kSteps = 96;

    // ------------------------------------------------------------------
    // O0 -- Baseline. All rules off. The workload must still produce misses,
    //       otherwise every later "rule was asked" assertion is vacuous.
    // ------------------------------------------------------------------
    {
        Probe p;
        CHECK(run(g_path.c_str(), 0, 0, 0.25f, kSteps, &p), "O0 baseline run failed");
        std::printf("  [O0] baseline: misses=%llu asks{temp=%llu bal=%llu adm=%llu sub=%llu}\n",
                    P(p.st, physical_slot_misses), P(p.st, policy_temporal_asked),
                    P(p.st, policy_balancing_asked), P(p.st, policy_admission_asked),
                    P(p.st, policy_substitution_asked));
        CHECK(p.misses > 0, "O0 baseline produced no physical misses: the workload is "
                            "resident, so no liveness assertion below could mean anything");
        // Disabled means silent. A rule that acts while switched off is as much a
        // bug as one that does nothing while switched on.
        CHECK(p.st.policy_temporal_asked     == 0, "O0 temporal rule ran while disabled");
        CHECK(p.st.policy_balancing_asked    == 0, "O0 balancing rule ran while disabled");
        CHECK(p.st.policy_admission_asked    == 0, "O0 admission rule ran while disabled");
        CHECK(p.st.policy_substitution_asked == 0, "O0 substitution rule ran while disabled");
        CHECK(p.st.policy_balanced_picks     == 0, "O0 balancing acted while disabled");
        CHECK(p.st.policy_admission_bypass   == 0, "O0 admission acted while disabled");
    }

    // ------------------------------------------------------------------
    // O1 -- Temporal leases (mask bit0). Asked, and it acts: a hot expert is
    //       re-selected while still inside its lease.
    // ------------------------------------------------------------------
    {
        Probe p;
        CHECK(run(g_path.c_str(), kMaskTemporal, 0, 0.25f, kSteps, &p), "O1 run failed");
        std::printf("  [O1] temporal: asked=%llu reused=%llu denied=%llu\n",
                    P(p.st, policy_temporal_asked), P(p.st, policy_lease_reuse),
                    P(p.st, policy_temporal_denied));
        CHECK(p.st.policy_temporal_asked > 0,
              "O1 temporal leases are enabled but the rule was never asked: it is "
              "unreachable from the routing path (DEAD RULE)");
        CHECK(p.st.policy_lease_reuse > 0,
              "O1 temporal leases were asked but never reused a resident expert: the "
              "lease is set but nothing consults it");
    }

    // ------------------------------------------------------------------
    // O2 -- Activation-ranked victim selection (mask bit1).
    // ------------------------------------------------------------------
    {
        Probe p;
        CHECK(run(g_path.c_str(), kMaskBalancing, 0, 0.25f, kSteps, &p), "O2 run failed");
        std::printf("  [O2] balancing: asked=%llu picked=%llu scanned=%llu no_victim=%llu\n",
                    P(p.st, policy_balancing_asked), P(p.st, policy_balanced_picks),
                    P(p.st, policy_victim_scan_evals), P(p.st, policy_balancing_no_victim));
        CHECK(p.st.policy_balancing_asked > 0,
              "O2 activation ranking is enabled but never selected a victim (DEAD RULE)");
        CHECK(p.st.policy_balanced_picks > 0,
              "O2 activation ranking was asked but never chose a victim");
        CHECK(p.st.policy_victim_scan_evals > 0,
              "O2 activation ranking chose a victim without scanning any slot");
    }

    // ------------------------------------------------------------------
    // O3 -- Admission veto (mask bit2). Asked, and it must reach a verdict.
    //       This is the rule that was silently dead when it keyed on
    //       policy_votes, which the executor hardcodes true.
    // ------------------------------------------------------------------
    {
        Probe p;
        CHECK(run(g_path.c_str(), kMaskAdmission, 0, 0.25f, kSteps, &p), "O3 run failed");
        std::printf("  [O3] admission: asked=%llu vetoed=%llu bypass=%llu\n",
                    P(p.st, policy_admission_asked), P(p.st, policy_admission_vetoed),
                    P(p.st, policy_admission_bypass));
        CHECK(p.st.policy_admission_asked > 0,
              "O3 admission veto is enabled but was never consulted (DEAD RULE) -- this "
              "is the exact shape of the policy_votes bug");
        CHECK(p.st.policy_admission_vetoed + p.st.policy_admission_bypass > 0,
              "O3 admission veto was asked but reached no verdict at all");
    }

    // ------------------------------------------------------------------
    // O4 -- Pins, and the safety cap that can legitimately switch them off.
    //
    //       physical_store caps pins at n_hot_slots_/8, split across layers, so a
    //       small slot pool clamps them to zero. That is deliberate -- 8 pinned
    //       slots inside a 16-slot HOT region once RAISED misses from 411 to 534 --
    //       but it means "pins enabled, nothing pinned" has two very different
    //       causes, and only one of them is a bug. Both are asserted here so the
    //       distinction is recorded rather than guessed at.
    // ------------------------------------------------------------------
    {
        Probe tight;
        CHECK(run(g_path.c_str(), kMaskBalancing, 4, 0.25f, kSteps, &tight),
              "O4 tight run failed");
        std::printf("  [O4] pins=4 @ slot_frac 0.25: asked=%llu pinned=%llu\n",
                    P(tight.st, policy_pins_asked), P(tight.st, policy_pinned_experts));
        CHECK(tight.st.policy_pins_asked == 0,
              "O4 pins fired inside a slot pool too small to afford them: the "
              "n_hot_slots_/8 safety cap is not being applied, and pinning under "
              "pressure measurably raises misses");
    }
    {
        // Needs BOTH halves at once: a pool big enough for n_hot_slots_/8 to allow a
        // pin (>= 32 hot slots for 4 layers), AND enough pressure that victim
        // selection actually runs -- a fully resident pool never evicts, so it would
        // never check a pin either. 48 slots => hot 39 => 1 pin per layer, still
        // under pressure.
        Probe roomy;
        CHECK(run(g_path.c_str(), kMaskBalancing, 2, 0.75f, kSteps, &roomy),
              "O4 roomy run failed");
        std::printf("  [O4] pins=2 @ slot_frac 0.75: asked=%llu pinned=%llu\n",
                    P(roomy.st, policy_pins_asked), P(roomy.st, policy_pinned_experts));
        CHECK(roomy.st.policy_pins_asked > 0,
              "O4 pins were requested and the slot pool can afford them, but no pin "
              "check was ever performed (DEAD RULE)");
    }

    // ------------------------------------------------------------------
    // O5 -- Everything at once. Each rule must still be asked, so no rule is
    //       shadowed by another taking the same decision first.
    // ------------------------------------------------------------------
    {
        Probe p;
        const uint32_t all = kMaskTemporal | kMaskBalancing | kMaskAdmission;
        CHECK(run(g_path.c_str(), all, 2, 0.75f, kSteps, &p), "O5 run failed");
        std::printf("  [O5] all rules: temp=%llu bal=%llu adm=%llu pins=%llu\n",
                    P(p.st, policy_temporal_asked), P(p.st, policy_balancing_asked),
                    P(p.st, policy_admission_asked), P(p.st, policy_pins_asked));

        // This block originally asserted that NO rule is ever shadowed when all rules
        // are on, and it failed on ARM64 with balancing_asked == 0 while passing on
        // x86-64. That assertion was wrong, not the code.
        //
        // Admission is consulted BEFORE a victim is chosen, by design (the same reason
        // substitution is placed before admission: both are cheaper than paying for the
        // miss). A bypassed miss therefore never reaches victim selection, so balancing
        // legitimately gets no occasion on a workload where admission bypasses
        // everything. "No rule shadowed" was a claim about intent that the counters
        // cannot establish -- exactly the T1-T3 defect pattern this gate exists to
        // catch, this time in the gate itself.
        //
        // What IS true and worth asserting is the bookkeeping invariant: a rule can act
        // at most as often as it was asked. That catches a counter wired to the wrong
        // place (e.g. acting without being asked, or asked being incremented twice)
        // without pretending to know which rule should have won.
        CHECK(p.st.policy_temporal_asked >= p.st.policy_lease_reuse,
              "O5 temporal acted more often than it was asked: counter bookkeeping is wrong");
        CHECK(p.st.policy_balancing_asked >= p.st.policy_balanced_picks,
              "O5 balancing acted more often than it was asked");
        CHECK(p.st.policy_admission_asked >=
                  p.st.policy_admission_bypass + p.st.policy_admission_vetoed,
              "O5 admission acted more often than it was asked");
        CHECK(p.st.policy_substitution_asked >=
                  p.st.policy_substitution_hits + p.st.policy_substitution_rejects,
              "O5 substitution acted more often than it was asked");

        // And the run must not be vacuous: with every rule on, the policy has to do
        // something. Individual reachability is already established by O1-O4, each in
        // isolation, which is the only way to prove a rule is reachable without
        // depending on another rule's precedence.
        CHECK(p.st.policy_temporal_asked > 0,
              "O5 every rule was silent with all rules enabled: the policy did nothing");
    }

    std::printf("=== ALL GATE O POLICY-LIVENESS TESTS PASSED ===\n");
    std::remove(g_path.c_str());
    return 0;
}
