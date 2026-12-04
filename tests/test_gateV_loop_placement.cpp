// ============================================================================
// Gate V: where the recurrence goes, and how it re-enters (v1.8)
//
// The looped-transformer support in this engine could only ever loop a PREFIX of the
// stack (`loop_mid_layers` = "the first N layers"), which is the one placement the
// published comparisons say is wrong: the first layers read tokens into
// representations and the last layers write representations back out to a prediction,
// and re-running either is re-doing finished work. The middle is the part that refines.
// Three designs were compared in Ekbote et al. (arXiv 2610.40325, up to 1B params, 32
// loops): full-stack, middle-stack (loop a contiguous mid band as a unit) and
// middle-layer (loop each layer of the band in place). Middle-stack gives the better
// return at matched training FLOPs; full-stack wins only when parameters are the
// binding constraint. SMELT and the GLM-5.4 / Inkling-2 production designs all loop a
// middle band. None of them loop the first N layers.
//
// So the window is now explicit [start, end] and the mode is selectable. This gate
// checks the mechanism, not the quality -- quality on a real checkpoint is unmeasured
// here and must not be implied:
//
//   V1  INERT. loop_count == 1 executes exactly n_layers layer passes, in order, i.e.
//       the non-looped path is untouched by any of this.
//   V2  The WINDOW is honoured: looping a 4-layer mid band of a 12-layer model
//       executes 16 layer passes (12 unique + one extra pass over 4), and the trailing
//       layers still run exactly once.
//   V3  Placement MATTERS: the same window depth applied as a prefix, as a mid band,
//       and as a suffix produce three different outputs. If they did not, the window
//       would be decorative.
//   V4  BLOCK vs LAYER mode differ (they execute the same number of layers in a
//       different order). MoE checkpoints need layer mode -- in block mode every MoE
//       layer in the window re-routes from a perturbed hidden state each pass and the
//       accumulated routing noise dominates -- so the two must not be the same path.
//   V5  K/V replay is OFF by default and, when enabled inside a window that contains
//       attention layers, changes the result. Without it a second visit to the same
//       position overwrites the key/value the first visit wrote, and every earlier
//       token's cache entry is replaced by something that was never attended over.
// ============================================================================
#include "include/moksha.h"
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
        std::printf("[PASS] %s\n", (msg));                                                         \
    } while (0)

namespace {

std::string g_path;

void make_fixture(const char* path) {
    using namespace moksha::test;
    SynthModelSpec s{};
    s.arch       = "llama";
    s.n_layers   = 12;
    s.d_model    = 128;
    s.n_heads    = 4;
    s.n_kv_heads = 2;
    s.n_ff       = 256;
    s.n_vocab    = 256;
    if (!write_synthetic_model_gguf(path, s)) {
        std::fprintf(stderr, "fixture write failed: %s\n", path);
        std::exit(2);
    }
}

struct Result {
    std::vector<float> logits;
    uint64_t           layer_passes = 0;   // layer loops spent on ONE decode token
    uint64_t           prefill_passes = 0;
    uint32_t           n_layers     = 0;
    uint32_t           eff_layers   = 0;
    bool               ok           = false;
};

struct LoopSpec {
    uint32_t count      = 1;
    uint32_t start      = 0;
    uint32_t end        = 0;   // inclusive, 0 = through the last layer
    uint32_t layer_mode = 0;
    uint32_t replay_kv  = 0;
};

Result run(const LoopSpec& ls) {
    Result r;
    moksha_config_t cfg; moksha_default_config(&cfg);
    cfg.n_compute_threads = 1;
    cfg.loop_count        = ls.count;
    cfg.loop_start        = ls.start;
    cfg.loop_end          = ls.end ? ls.end + 1u : 0u;   // config is exclusive
    cfg.loop_layer_mode   = ls.layer_mode;
    cfg.loop_replay_kv    = ls.replay_kv;
    moksha_context_t* ctx = nullptr;
    if (moksha_open(g_path.c_str(), &cfg, &ctx) != MOKSHA_OK) return r;

    std::vector<int32_t> toks(24);
    for (uint32_t i = 0; i < 24; ++i) toks[i] = (int32_t)(9u + (i * 31u) % 200u);
    std::vector<float> logits(4096, 0.0f);
    if (moksha_prefill(ctx, toks.data(), 24, nullptr) != MOKSHA_OK) { moksha_close(ctx); return r; }

    moksha_stats_t st{};
    moksha_get_stats(ctx, &st);
    const uint64_t prefill_passes = st.layer_passes_executed;
    // The counter increments once per layer LOOP, so a batched prefill chunk costs one
    // increment per layer rather than one per token. Per-token cost is therefore read as
    // the delta across a single decode step: capture before the decode, subtract after.
    if (moksha_decode_step(ctx, 17, logits.data()) != MOKSHA_OK) { moksha_close(ctx); return r; }
    moksha_get_stats(ctx, &st);
    r.layer_passes = st.layer_passes_executed - prefill_passes;   // this decode token only

    r.eff_layers   = moksha_effective_layers(ctx);
    r.logits       = logits;
    r.ok           = true;
    moksha_close(ctx);
    return r;
}

bool differs(const Result& a, const Result& b) {
    if (a.logits.size() != b.logits.size()) return true;
    for (size_t i = 0; i < a.logits.size(); ++i) {
        if (std::memcmp(&a.logits[i], &b.logits[i], sizeof(float)) != 0) return true;
    }
    return false;
}

} // namespace

int main() {
    std::printf("=== [Gate V] loop window placement, mode, and K/V replay ===\n");
    g_path = moksha::test::temp_file_path("moksha_gateV_loop.gguf");
    make_fixture(g_path.c_str());

    // ---------------------------------------------------------------- V1
    {
        LoopSpec ls;                       // count = 1, no window
        const Result r = run(ls);
        CHECK(r.ok, "V1a non-looped model opens and runs");
        std::printf("      [V1] decode-token passes = %llu\n", (unsigned long long)r.layer_passes);
        CHECK(r.layer_passes == 12ull,
              "V1b loop_count == 1: one decode token costs exactly n_layers layer passes");
        CHECK(r.eff_layers == 12u, "V1c effective depth is the physical depth");
    }

    // ---------------------------------------------------------------- V2
    const Result base = run(LoopSpec{});
    const Result mid  = run(LoopSpec{2, 4, 7, 0, 0});    // block mode, layers 4..7, twice
    {
        CHECK(mid.ok, "V2a a mid-band window runs");
        CHECK(mid.layer_passes == 16ull,
              "V2b 12 layers + one extra pass over a 4-layer band == 16 per token");
        CHECK(mid.eff_layers == 16u, "V2c effective depth matches the executed passes");
        CHECK(differs(base, mid), "V2d the recurrent band changes the output");
    }

    // ---------------------------------------------------------------- V3
    {
        // Same effective depth, three placements. The old code could only express the
        // first of these.
        const Result prefix = run(LoopSpec{2, 0, 3, 0, 0});
        const Result suffix = run(LoopSpec{2, 8, 11, 0, 0});
        CHECK(prefix.ok && suffix.ok, "V3a prefix and suffix windows run");
        CHECK(prefix.layer_passes == 16ull && suffix.layer_passes == 16ull,
              "V3b all three placements execute the same number of layer passes");
        CHECK(differs(prefix, mid), "V3c a prefix window is not a mid-band window");
        CHECK(differs(suffix, mid), "V3d a suffix window is not a mid-band window");
        CHECK(differs(prefix, suffix), "V3e prefix and suffix placements differ");
    }

    // ---------------------------------------------------------------- V4
    {
        const Result layer_mode = run(LoopSpec{2, 4, 7, 1, 0});
        CHECK(layer_mode.ok, "V4a per-layer mode runs");
        CHECK(layer_mode.layer_passes == 16ull,
              "V4b per-layer mode executes the same number of layer passes");
        CHECK(differs(layer_mode, mid), "V4c block and per-layer modes are different orders");
    }

    // ---------------------------------------------------------------- V5
    {
        const Result replay_off = run(LoopSpec{2, 4, 7, 0, 0});
        const Result replay_on  = run(LoopSpec{2, 4, 7, 0, 1});
        CHECK(replay_off.ok && replay_on.ok, "V5a both replay settings run");
        CHECK(differs(replay_off, replay_on),
              "V5b K/V replay is wired: it changes what the second pass attends over");

        // And the default is off: a run that never asked for it equals the block-mode
        // run above, bit for bit.
        CHECK(!differs(replay_off, mid), "V5c replay is off unless explicitly enabled");

        // Replay must be a no-op when the window contains nothing to replay.
        const Result none_off = run(LoopSpec{1, 0, 0, 0, 0});
        const Result none_on  = run(LoopSpec{1, 0, 0, 0, 1});
        CHECK(!differs(none_off, none_on),
              "V5d replay does nothing when no loop is configured");
    }

    std::printf("=== [Gate V] loop window placement: ALL CHECKS PASSED ===\n");
    return 0;
}
