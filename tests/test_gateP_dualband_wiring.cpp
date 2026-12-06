// ============================================================================
// Gate P: DualBandPlanner is actually wired (closes register entry K10)
//
// The audit found `DualBandPlanner` was a complete, Gate-J-tested estimator with
// NO caller outside a test, and that `KvCache::set_sparse_top_m()` was called only
// from `init()`. The documentation implied the engine sized its recall budget from
// measured attention mass; it did not. `--kv-top-m` was whatever the user typed.
//
// That is the exact "disconnected component" failure this audit exists to find, so
// fixing it is not enough -- it needs a gate that fails if it comes apart again.
//
// This gate checks the three links of the loop, each of which can independently be
// broken:
//
//   P1  the setter works at all after open (this is the call that did not exist)
//   P2  the planner observes real attention rows during a calibration window
//       (i.e. the capture hook fires -- otherwise observe() is never reached)
//   P3  calibration is NON-PERTURBING: logits through a calibration window are
//       bit-identical to the same run without one. This is the contract that makes
//       autotuning safe to leave available; if it breaks, every calibrated run
//       silently returns different numbers and no other gate would notice.
//   P4  the suggestion is derived from the measurement, not a constant: a
//       synthetic row with a different mass profile moves it
//   P5  off by default: no calibration runs and the budget does not move unless
//       explicitly asked
// ============================================================================
#include "include/moksha.h"
#include "src/kv/dual_band.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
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

// ---------------------------------------------------------------------------
// Heap-allocation counter. "Zero post-init heap allocations" is a headline claim in
// README, but until now nothing measured it: StaticArena::freeze() catches only arena
// allocs, and the hot path is full of ordinary C++ that could allocate silently.
//
// This caught a real violation in this very feature. The first version of the
// calibration drain used `static thread_local std::vector<float>` with a resize();
// measured 1 heap allocation inside a calibration window, after freeze(), i.e. exactly
// the invariant the README promises is impossible. It also would have been shared by
// every open context on the thread. The scratch buffer is now arena-allocated at open.
// ---------------------------------------------------------------------------
static unsigned long g_heap_allocs = 0;

}  // namespace

// Count allocations by replacing the global operator new. --wrap=malloc does NOT work
// here: GCC rebinds and sometimes elides C++ std::malloc even at -O0 and even through a
// volatile pointer, so the wrapper was never called (verified: counted=0 in a
// standalone case where the C version counted=1). operator new is the one hook the
// compiler cannot route around for C++ allocations.
//
// ALL of the replaceable forms are replaced, scalar and array, and that is not
// belt-and-braces -- it is a measured requirement. Only the scalar form used to be
// here, and the self-probe below allocates with `new char[64]`, which is
// operator new[]. On glibc/libstdc++ operator new[] is implemented in terms of
// operator new, so the scalar override saw it and the probe passed. On Windows the
// replacement is fine but libstdc++'s operator new[] delegates to its own operator
// new INSIDE the libstdc++ DLL, so a definition in this executable is shadowed for
// every array allocation and the count stays at 0. The MinGW CI job failed this
// gate at P6 -- correctly: the counter really was not observing array allocations
// there. Defining the array forms removes the delegation step entirely, so the
// result no longer depends on which way the standard library happens to implement
// it.
//
// The replacement must pair new with delete; GCC's -Wmismatched-new-delete (an error in
// this tree) flags that pairing, so it is suppressed for exactly these two definitions
// rather than for the whole file.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
static void* count_and_allocate(std::size_t n) {
    ++g_heap_allocs;
    void* p = std::malloc(n ? n : 1);
    if (!p) std::abort();
    return p;
}

void* operator new(std::size_t n) { return count_and_allocate(n); }
void* operator new[](std::size_t n) { return count_and_allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#pragma GCC diagnostic pop

namespace {

std::string g_path;

void make_fixture(const char* path) {
    using namespace moksha::test;
    SynthModelSpec s{};
    s.arch           = "qwen3moe";
    s.n_layers       = 3;
    s.n_experts      = 8;
    s.n_experts_used = 2;
    s.d_model        = 128;
    s.n_ff           = 256;
    s.n_ff_exp       = 256;
    s.n_heads        = 4;
    s.n_kv_heads     = 4;
    s.n_vocab        = 256;
    write_synthetic_model_gguf(path, s);
}

struct Run {
    std::vector<float> logits;
    uint32_t top_m     = 0;
    uint32_t suggest   = 0;
    uint32_t observed  = 0;
    float    near_mass = 0.0f;
    moksha_kv_autotune_state_t state = MOKSHA_KV_AUTOTUNE_OFF;
    bool ok = false;
};

// `autotune_steps` = 0 means never calibrate.
bool run(const char* path, uint32_t top_m, uint32_t autotune_steps, uint32_t steps, Run* out) {
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.ram_budget_bytes   = 32ull << 20;
    cfg.io_regime          = MOKSHA_IO_PAGED_ASYNC;
    cfg.n_decode_slots     = 1;
    cfg.kv_sparse_top_m    = top_m;

    moksha_context_t* ctx = nullptr;
    if (moksha_open(path, &cfg, &ctx) != MOKSHA_OK || !ctx) return false;

    // Long enough prompt that far recall is a real decision, not a vacuous one.
    std::vector<int32_t> prompt;
    for (int32_t i = 0; i < 48; ++i) prompt.push_back((i * 37 + 11) % 256);
    if (moksha_prefill(ctx, prompt.data(), (uint32_t)prompt.size(), nullptr) != MOKSHA_OK) {
        moksha_close(ctx);
        return false;
    }
    if (autotune_steps > 0) {
        if (moksha_kv_autotune_begin(ctx, autotune_steps) != MOKSHA_OK) {
            moksha_close(ctx);
            return false;
        }
    }

    out->logits.assign((size_t)moksha_vocab_size(ctx), 0.0f);
    int32_t tok = 1;
    const int32_t vocab = (int32_t)moksha_vocab_size(ctx);
    for (uint32_t i = 0; i < steps; ++i) {
        float* lg = (i + 1 == steps) ? out->logits.data() : nullptr;
        if (moksha_decode_step(ctx, tok, lg) != MOKSHA_OK) {
            moksha_close(ctx);
            return false;
        }
        tok = (tok * 7 + 13) % vocab;
    }
    out->top_m    = moksha_kv_top_m(ctx);
    out->suggest  = moksha_kv_autotune_suggest(ctx);
    out->near_mass = moksha_kv_autotune_near_mass(ctx);
    out->state    = moksha_kv_autotune_state(ctx);
    moksha_close(ctx);
    out->ok = true;
    return true;
}

}  // namespace

int main() {
    g_path = moksha::test::temp_file_path("gateP_dualband.gguf");
    make_fixture(g_path.c_str());

    const uint32_t kSteps = 40;

    // ------------------------------------------------------------------
    // P1 -- the post-open setter exists and takes effect. This is the piece
    //       the audit found missing entirely.
    // ------------------------------------------------------------------
    {
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.ram_budget_bytes = 32ull << 20;
        cfg.kv_sparse_top_m  = 0;
        moksha_context_t* ctx = nullptr;
        CHECK(moksha_open(g_path.c_str(), &cfg, &ctx) == MOKSHA_OK && ctx, "P1 open failed");

        CHECK(moksha_kv_top_m(ctx) == 0, "P1 budget should start at the configured 0");
        CHECK(moksha_set_kv_top_m(ctx, 64) == MOKSHA_OK, "P1 setter failed");
        CHECK(moksha_kv_top_m(ctx) == 64, "P1 setter did not take effect after open");

        // The setter must clamp, not truncate silently somewhere deeper in the index.
        moksha_set_kv_top_m(ctx, 999999u);
        const uint32_t clamped = moksha_kv_top_m(ctx);
        CHECK(clamped > 0 && clamped <= 1024u, "P1 setter did not clamp to the recall cap");
        std::printf("  [P1] setter: 0 -> 64 -> clamped %u\n", clamped);
        moksha_close(ctx);
    }

    // ------------------------------------------------------------------
    // P5 -- OFF BY DEFAULT. No calibration, budget unchanged, state OFF.
    // ------------------------------------------------------------------
    Run plain;
    CHECK(run(g_path.c_str(), 32, /*autotune=*/0, kSteps, &plain), "P5 run failed");
    std::printf("  [P5] default: top_m=%u suggest=%u state=%d\n",
                plain.top_m, plain.suggest, (int)plain.state);
    CHECK(plain.state == MOKSHA_KV_AUTOTUNE_OFF, "P5 autotune state is not OFF by default");
    CHECK(plain.suggest == 0, "P5 a suggestion exists without any calibration pass");
    CHECK(plain.top_m == 32, "P5 the recall budget moved without being asked to");

    // ------------------------------------------------------------------
    // P2/P3 -- calibration observes real rows AND does not perturb logits.
    // ------------------------------------------------------------------
    Run tuned;
    CHECK(run(g_path.c_str(), 32, /*autotune=*/8, kSteps, &tuned), "P2 run failed");
    std::printf("  [P2] calibrated: top_m=%u suggest=%u state=%d\n",
                tuned.top_m, tuned.suggest, (int)tuned.state);
    CHECK(tuned.state == MOKSHA_KV_AUTOTUNE_DONE,
          "P2 calibration window did not complete: the tick is not reaching the planner "
          "(the capture hook or the decode-step call site is disconnected)");
    CHECK(tuned.suggest > 0,
          "P2 calibration completed but produced no suggestion: observe() received no "
          "usable attention mass, so the planner is still effectively unwired");

    // The suggestion must be backed by a measurement that looks like a distribution.
    // A near mass of exactly 0 or exactly 1 means the histogram was empty or the near
    // window swallowed the whole context -- either way nothing was learned, and the
    // suggestion would be an artifact rather than an answer.
    std::printf("  [P2] near-band mass = %.4f\n", (double)tuned.near_mass);
    CHECK(tuned.near_mass > 0.0f && tuned.near_mass <= 1.0f,
          "P2 near-band mass is out of range: the planner saw no real distribution");
    CHECK(plain.near_mass == 0.0f, "P2 near-band mass is non-zero without a calibration pass");

    // P3 -- the exactness contract. Identical configuration, identical tokens, one run
    // with a calibration window and one without. Only the capture differs.
    CHECK(plain.logits.size() == tuned.logits.size(), "P3 logits size mismatch");
    const bool bitwise =
        std::memcmp(plain.logits.data(), tuned.logits.data(),
                    plain.logits.size() * sizeof(float)) == 0;
    if (!bitwise) {
        double max_d = 0.0;
        for (size_t i = 0; i < plain.logits.size(); ++i) {
            const double d = std::fabs((double)plain.logits[i] - (double)tuned.logits[i]);
            if (d > max_d) max_d = d;
        }
        std::fprintf(stderr, "  [P3] max |delta| = %.9g\n", max_d);
    }
    CHECK(bitwise,
          "P3 calibration CHANGED the logits. A calibration window must be purely "
          "observational: arming capture must not alter any arithmetic. This is the "
          "contract that lets autotuning be offered at all.");

    // ------------------------------------------------------------------
    // P4 -- the suggestion is derived from the measured mass profile, not a
    //       constant.
    //
    // An earlier version of this check only asserted determinism, and passed with
    // suggest=1 on every run -- which is equally consistent with the planner returning
    // a hardcoded 1. Determinism is not evidence of measurement. So drive the planner
    // directly with two fabricated rows whose mass profiles are unambiguously
    // different and require different answers:
    //   (a) all mass on the newest positions  => almost nothing needs recalling
    //   (b) mass spread into the far band     => many positions must be recalled
    // ------------------------------------------------------------------
    {
        moksha::StaticArena arena;
        CHECK(arena.init(2ull << 20), "P4 arena init failed");

        const uint32_t kN = 512;
        std::vector<float> near_row(kN), far_row(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            // oldest-to-newest: index kN-1 is newest.
            near_row[i] = (i + 32u >= kN) ? 1.0f : 0.0f;      // only the last 32 positions
            far_row[i]  = (i % 6u == 0u) ? 1.0f : 0.0f;       // spread across the whole row
        }

        moksha::DualBandPlanner a, b;
        a.init(arena); b.init(arena);
        a.observe(near_row.data(), kN);
        b.observe(far_row.data(), kN);

        const uint32_t near_w_a = a.suggest_near_window(0.90f, kN);
        const uint32_t near_w_b = b.suggest_near_window(0.90f, kN);
        const uint32_t far_a    = a.suggest_far_budget(0.95f, near_w_a, kN);
        const uint32_t far_b    = b.suggest_far_budget(0.95f, near_w_b, kN);
        std::printf("  [P4] concentrated: near_w=%u far_budget=%u | spread: near_w=%u far_budget=%u\n",
                    near_w_a, far_a, near_w_b, far_b);

        CHECK(far_b > far_a,
              "P4 the planner returned the same or smaller far budget for a spread-out "
              "mass profile than for a concentrated one: the suggestion is not derived "
              "from the measured distribution (it is a constant)");

        // Determinism on identical input, asserted separately so a real measurement
        // that happens to be stable is still covered.
        moksha::DualBandPlanner c;
        c.init(arena);
        c.observe(far_row.data(), kN);
        CHECK(c.suggest_far_budget(0.95f, near_w_b, kN) == far_b,
              "P4 the same input produced two different suggestions: the planner is "
              "reading uninitialised state");
    }

    // ------------------------------------------------------------------
    // P6 -- the calibration path performs ZERO heap allocations after open.
    //
    // README's headline invariant. Measuring it here is what caught the original
    // std::vector scratch: the first calibrated decode window allocated exactly once.
    // A window is the most allocation-prone thing in the feature, so if the invariant
    // holds here it holds on the paths this gate covers.
    // ------------------------------------------------------------------
    {
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.ram_budget_bytes = 32ull << 20;
        cfg.io_regime        = MOKSHA_IO_PAGED_ASYNC;
        cfg.kv_sparse_top_m  = 32;
        moksha_context_t* ctx = nullptr;
        CHECK(moksha_open(g_path.c_str(), &cfg, &ctx) == MOKSHA_OK && ctx, "P6 open failed");

        std::vector<int32_t> prompt;
        for (int32_t i = 0; i < 48; ++i) prompt.push_back((i * 37 + 11) % 256);
        CHECK(moksha_prefill(ctx, prompt.data(), (uint32_t)prompt.size(), nullptr) == MOKSHA_OK,
              "P6 prefill failed");
        CHECK(moksha_kv_autotune_begin(ctx, 16) == MOKSHA_OK, "P6 autotune begin failed");

        // Everything above is setup; measure only the calibrated decode window.
        const unsigned long before = g_heap_allocs;
        for (int32_t i = 0; i < 32; ++i) {
            CHECK(moksha_decode_step(ctx, i % 256, nullptr) == MOKSHA_OK, "P6 decode failed");
        }
        const unsigned long during = g_heap_allocs - before;
        // Prove the counter is live before trusting a zero from it. If the gate is
        // built without -Wl,--wrap=..., g_heap_allocs never moves and every run would
        // look clean -- a check that cannot fail, which is the exact defect T1-T3
        // were about. One deliberate allocation settles it.
        {
            // Allocate with `new`, not malloc: operator new is what the counter
            // intercepts, and malloc does not route through it. Using malloc here made
            // the probe report the counter inactive when it was working perfectly.
            const unsigned long probe_before = g_heap_allocs;
            volatile char* probe = new char[64];
            delete[] const_cast<char*>(probe);
            const unsigned long probe_delta = g_heap_allocs - probe_before;

            // Sanitizer builds replace operator new with their own interceptor, so this
            // override is bypassed and the counter stays at zero. That is a property of
            // the instrument, not a code defect: report the limitation instead of
            // failing, because a red sanitizer job teaches people to ignore the job.
            // The assertion runs in the normal build, which is where it means something.
#if defined(__SANITIZE_ADDRESS__)
            const bool sanitized = true;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
            const bool sanitized = true;
#  else
            const bool sanitized = false;
#  endif
#else
            const bool sanitized = false;
#endif
            if (probe_delta == 0 && sanitized) {
                std::printf("  [P6] allocation counter unavailable under a sanitizer "
                            "(its operator new interposes); heap assertion skipped\n");
                moksha_close(ctx);
                goto p6_skipped;
            }
            CHECK(probe_delta >= 1,
                  "P6 the allocation counter did not observe a deliberate allocation in "
                  "a NON-sanitizer build: the override is not linked in, so the zero "
                  "below would be meaningless");
        }
        std::printf("  [P6] heap allocations across a calibrated decode window: %lu\n", during);
        CHECK(during == 0,
              "P6 a calibrated decode window performed a heap allocation. The engine's "
              "headline invariant is zero post-freeze allocations; an allocating "
              "calibration path makes the feature unusable on the platforms it targets.");
        moksha_close(ctx);
    }
p6_skipped:;


    std::printf("=== ALL GATE P DUAL-BAND WIRING TESTS PASSED ===\n");
    std::remove(g_path.c_str());
    return 0;
}
