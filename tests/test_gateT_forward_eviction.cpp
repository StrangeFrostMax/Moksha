// ============================================================================
// Gate T: M5 forward (next-use) victim selection
//
//   T1  Default is INERT. With the policy bit clear the forward filter is never
//       reached and nothing is ever protected, so the v1.6 heat path is untouched.
//   T2  With bit3 set, the router lookahead's predictions actually reach the
//       victim scan: both the scan counter and the protected counter move. This
//       is what separates "the class has a field" from "the feature is wired".
//   T3  RESIDENCY-ONLY. Same checkpoint, same prompt, policy on vs off: logits
//       must be bit-identical. A feature that changes *which expert is evicted*
//       may not change routing or arithmetic. If this fails, every miss-count
//       number measured for it is measuring a different computation.
//   T4  The scope is honest: on random-weight experts nothing is special about
//       any of them, so a prediction is worth no more than a heat rank. This
//       asserts the feature *works*, not that it *wins* -- the win is a separate,
//       fixture-dependent measurement (see docs/M5_FORWARD_EVICTION.md).
// ============================================================================
#include "include/moksha.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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

// Enough layers and experts that 20% residency forces real eviction, small enough
// that the gate runs in seconds on one core.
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

Result run(uint32_t mask) {
    Result r;
    moksha_config_t cfg; moksha_default_config(&cfg);
    cfg.n_compute_threads    = 2;
    cfg.expert_policy_mask   = mask;
    cfg.expert_slot_fraction = 0.20f;   // 20% of experts resident -> real paging
    moksha_context_t* ctx = nullptr;
    if (moksha_open(g_path.c_str(), &cfg, &ctx) != MOKSHA_OK) return r;

    const uint32_t prompt_len = 48, gen = 32;
    std::vector<int32_t> toks(prompt_len);
    for (uint32_t i = 0; i < prompt_len; ++i) toks[i] = (int32_t)(10u + (i * 37u) % 200u);
    // Generous: the engine writes n_vocab floats, and the fixture vocab is padded.
    std::vector<float> logits(4096, 0.0f);
    if (moksha_prefill(ctx, toks.data(), prompt_len, nullptr) != MOKSHA_OK) { moksha_close(ctx); return r; }
    int32_t next = toks[prompt_len - 1];
    for (uint32_t i = 0; i < gen; ++i) {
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
    g_path = moksha::test::temp_file_path("moksha_gateT_forward.gguf");
    make_fixture(g_path.c_str());

    const Result off = run(0u);
    CHECK(off.ok, "T0 baseline (policy off) runs");

    // ---------------------------------------------------------------- T1
    CHECK(off.stats.policy_forward_scanned   == 0,
          "T1a forward filter is not consulted when the policy bit is clear");
    CHECK(off.stats.policy_forward_protected == 0,
          "T1b nothing is protected when the policy bit is clear");

    const Result on = run(8u);
    CHECK(on.ok, "T0' forward-victim arm (bit3) runs");

    // ---------------------------------------------------------------- T2
    CHECK(on.stats.policy_forward_scanned > 0,
          "T2a victim scans consult the forward filter when enabled");
    CHECK(on.stats.policy_forward_protected > 0,
          "T2b the router lookahead's predictions protect slots from eviction");
    std::printf("      scanned=%llu protected=%llu misses off=%llu on=%llu\n",
                (unsigned long long)on.stats.policy_forward_scanned,
                (unsigned long long)on.stats.policy_forward_protected,
                (unsigned long long)off.stats.physical_slot_misses,
                (unsigned long long)on.stats.physical_slot_misses);

    // ---------------------------------------------------------------- T3
    double max_d = 0.0;
    if (off.logits.size() == on.logits.size()) {
        for (size_t i = 0; i < off.logits.size(); ++i) {
            const double d = std::fabs((double)off.logits[i] - (double)on.logits[i]);
            if (d > max_d) max_d = d;
        }
    }
    CHECK(max_d == 0.0, "T3 residency-only: logits are BIT-IDENTICAL with M5 on vs off");

    // ---------------------------------------------------------------- T4
    // Stated as a claim about scope, not a quality bar: random experts have no
    // structure to exploit, so this must not be read as a speedup assertion.
    CHECK(off.stats.physical_slot_misses > 0,
          "T4 the fixture actually streams (misses > 0), so T2 was not vacuous");

    std::printf("\n=== GATE T PASSED: forward victim selection is wired and residency-only ===\n");
    return 0;
}
