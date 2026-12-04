// ============================================================================
// Gate H: Elastic RAM Envelope, Ultra-Long Context Planning (800K-1M tokens),
//         KVFetch Maximum-Recall Bound and Looped-Transformer Depth Recurrence
// ============================================================================
#include "include/moksha.h"
#include "src/kv/kv_cache.h"
#include "src/vm/engine.h"
#include "src/pal/pal.h"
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
    } while (0)

namespace {

// Production geometry used by the README scorecard (values are hardware facts, not tunables)
struct ProdShape {
    const char* name;
    uint32_t    n_layers;
    uint32_t    d_model;
    uint32_t    n_heads;
    uint32_t    n_kv_heads;
    uint32_t    head_dim;
    uint32_t    n_ff;
    double      weights_gib;
};

moksha::ModelHParams hp_from(const ProdShape& s) {
    moksha::ModelHParams hp{};
    hp.n_layers   = s.n_layers;
    hp.d_model    = s.d_model;
    hp.n_heads    = s.n_heads;
    hp.n_kv_heads = s.n_kv_heads;
    hp.head_dim   = s.head_dim;
    hp.n_ff       = s.n_ff;
    hp.n_vocab    = 151936;
    for (uint32_t l = 0; l < s.n_layers && l < moksha::ModelHParams::kMaxLayers; ++l) {
        hp.layers[l].attn_kind = moksha::LayerAttnKind::FULL_ATTENTION;
    }
    return hp;
}

double MiB(uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

} // namespace

int main() {
    std::printf("=== [Gate H] Elastic RAM Envelope, Ultra-Long Context & Looped Transformer ===\n");

    // ------------------------------------------------------------------------
    // H1: KV cache growth is exactly linear in context, and 1M-token KV for an
    //     8B-class GQA model stays far below the model weights themselves.
    // ------------------------------------------------------------------------
    {
        const ProdShape s8 = {"8B Dense Q4_K_M (Qwen3-8B geometry)",
                              32, 4096, 32, 8, 128, 14336, 4.83};
        const moksha::ModelHParams hp8 = hp_from(s8);

        const uint64_t kv_8k    = moksha::KvCache::estimate_arena_bytes(hp8, 8192, MOKSHA_KV_FP16);
        const uint64_t kv_128k  = moksha::KvCache::estimate_arena_bytes(hp8, 131072, MOKSHA_KV_FP16);
        const uint64_t kv_1m    = moksha::KvCache::estimate_arena_bytes(hp8, 1048576, MOKSHA_KV_FP16);
        const uint64_t kv_1m_t4 = moksha::KvCache::estimate_arena_bytes(hp8, 1048576, MOKSHA_KV_TURBO4);

        std::printf("  [H1] 8B FP16 KV: 8K=%.1f MiB | 128K=%.1f MiB | 1M=%.1f MiB | 1M TURBO4=%.1f MiB\n",
                    MiB(kv_8k), MiB(kv_128k), MiB(kv_1m), MiB(kv_1m_t4));

        // Exact per-token cost keeps the documented budget arithmetic honest.
        // FP16 K+V = 2 * 32 layers * 8 kv-heads * 128 dims * 2 B = 133,120 B/token (incl. sketch).
        const double fp16_per_tok = double(kv_1m - kv_128k) / double(1048576u - 131072u);
        const double t4_per_tok   = double(kv_1m_t4) / double(1048576u);
        std::printf("  [H1] per-token KV: FP16 = %.0f B (%.1f KiB) | TURBO4 = %.0f B (%.1f KiB)\n",
                    fp16_per_tok, fp16_per_tok / 1024.0, t4_per_tok, t4_per_tok / 1024.0);

        // Linearity: KV must scale with context (no caps and no rounding cliffs).
        const double ratio = double(kv_1m) / double(kv_8k);
        CHECK(ratio > 127.0 && ratio < 129.0,
              "KV footprint is not linear in context length (expected ~128x from 8K to 1M)");
        CHECK(kv_1m > kv_128k && kv_128k > kv_8k, "KV footprint must grow with context");
        // Compressed KV must be strictly smaller (no silent fallback to FP16 at huge contexts).
        CHECK(kv_1m_t4 * 3u < kv_1m, "TURBO4 KV must compress >3x even at 1M tokens");
        CHECK(fp16_per_tok > 130000.0 && fp16_per_tok < 136000.0,
              "8B FP16 per-token KV outside the expected 2*32*8*128*2 + sketch byte envelope");
        CHECK(t4_per_tok < 37000.0, "8B TURBO4 per-token KV unexpectedly large");
    }

    // ------------------------------------------------------------------------
    // H2: The recursive-architecture case (all layers GDN) keeps KV flat: a 1M
    //     context costs the same tiny recurrent state as a 4K context.
    // ------------------------------------------------------------------------
    {
        moksha::ModelHParams hp{};
        hp.n_layers    = 40;
        hp.d_model     = 5120;
        hp.n_heads     = 40;
        hp.n_kv_heads  = 8;
        hp.head_dim    = 128;
        hp.n_ff        = 17408;
        hp.ssm_d_state = 128;
        hp.ssm_dt_rank = 32;
        hp.ssm_n_group = 16;
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            hp.layers[l].attn_kind = moksha::LayerAttnKind::GATED_DELTANET;
        }
        const uint64_t flat_4k = moksha::KvCache::estimate_arena_bytes(hp, 4096, MOKSHA_KV_ROTO4);
        const uint64_t flat_1m = moksha::KvCache::estimate_arena_bytes(hp, 1048576, MOKSHA_KV_ROTO4);
        std::printf("  [H2] All-GDN 40L: KV @4K=%.1f MiB, @1M=%.1f MiB (context-independent)\n",
                    MiB(flat_4k), MiB(flat_1m));
        CHECK(flat_4k == flat_1m, "Pure Gated DeltaNet stack must have context-independent KV");
    }

    // ------------------------------------------------------------------------
    // H3: Short-window (SWA) models: KV is bounded by window + 16 speculative
    //     slack slots regardless of the requested context.
    // ------------------------------------------------------------------------
    {
        moksha::ModelHParams hp{};
        hp.n_layers   = 16;
        hp.d_model    = 2048;
        hp.n_heads    = 16;
        hp.n_kv_heads = 4;
        hp.head_dim   = 128;
        hp.n_ff       = 8192;
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            hp.layers[l].attn_kind      = moksha::LayerAttnKind::SLIDING_WINDOW;
            hp.layers[l].sliding_window = 4096;
        }
        const uint64_t swa_8k = moksha::KvCache::estimate_arena_bytes(hp, 8192, MOKSHA_KV_FP16);
        const uint64_t swa_1m = moksha::KvCache::estimate_arena_bytes(hp, 1048576, MOKSHA_KV_FP16);
        std::printf("  [H3] SWA(window=4096) 16L: KV @8K=%.1f MiB, @1M=%.1f MiB\n",
                    MiB(swa_8k), MiB(swa_1m));
        CHECK(swa_8k == swa_1m, "Sliding-window KV must stop growing past window + 16 slack slots");
    }

    // ------------------------------------------------------------------------
    // H4: Planner (`moksha_plan_memory`) agrees with the real `moksha_open()`
    //     arena, and reports honest KV / streamed / resident splits.
    // ------------------------------------------------------------------------
    const std::string gguf_path = moksha::test::temp_file_path("moksha_gateH_dense.gguf");
    {
        moksha::test::SynthModelSpec spec{};
        spec.arch        = "qwen3";
        spec.n_layers    = 6;
        spec.d_model     = 512;
        spec.n_heads     = 4;
        spec.n_kv_heads  = 2;
        spec.head_dim_override = 128;
        spec.n_ff        = 1536;
        spec.n_experts   = 0;
        spec.weight_type = moksha::GgmlType::Q4_K;
        CHECK(moksha::test::write_synthetic_model_gguf(gguf_path.c_str(), spec),
              "write synthetic dense GGUF failed");

        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.max_seq_len       = 32768;
        cfg.kv_mode           = MOKSHA_KV_TURBO4;
        cfg.io_regime         = MOKSHA_IO_PAGED_ASYNC;
        cfg.expert_slot_fraction = 0.25f;

        moksha_mem_plan_t plan{};
        CHECK(moksha_plan_memory(gguf_path.c_str(), &cfg, &plan) == MOKSHA_OK,
              "moksha_plan_memory failed");
        std::printf("  [H4] plan: ctx=%u kv=%.2f MiB arena=%.2f MiB streamed=%.2f MiB paged=%u\n",
                    plan.max_seq_len, MiB(plan.kv_cache_bytes), MiB(plan.arena_capacity_bytes),
                    MiB(plan.streamed_weight_bytes), plan.paged_regime);
        CHECK(plan.max_seq_len == 32768, "plan must echo the requested context");
        CHECK(plan.kv_cache_bytes > 0, "plan must report a non-zero KV footprint");
        CHECK(plan.recall_index_bytes > 0 && plan.recall_index_bytes < plan.kv_cache_bytes,
              "recall index must be a strict subset of the KV footprint");
        CHECK(plan.loop_unroll == spec.n_layers, "loop_unroll must equal the layer count when not looping");

        moksha_context_t* ctx = nullptr;
        CHECK(moksha_open(gguf_path.c_str(), &cfg, &ctx) == MOKSHA_OK, "moksha_open failed");
        moksha_stats_t st{};
        moksha_get_stats(ctx, &st);
        std::printf("  [H4] live: ctx=%u kv=%.2f MiB arena=%.2f MiB layers/pass=%u\n",
                    moksha_max_context(ctx), MiB(moksha_kv_bytes(ctx)),
                    MiB(st.arena_bytes_capacity), moksha_effective_layers(ctx));
        CHECK(moksha_max_context(ctx) == 32768, "live context must match the request");
        // The plan is a byte-exact upper bound: the live arena may differ only by 4096B
        // page-alignment rounding, and the live KV only by the fixed per-layer bookkeeping.
        std::printf("  [H4] exact: plan arena=%llu live arena=%llu | plan kv=%llu live kv=%llu\n",
                    static_cast<unsigned long long>(plan.arena_capacity_bytes),
                    static_cast<unsigned long long>(st.arena_bytes_capacity),
                    static_cast<unsigned long long>(plan.kv_cache_bytes),
                    static_cast<unsigned long long>(moksha_kv_bytes(ctx)));
        const uint64_t arena_delta = (plan.arena_capacity_bytes > st.arena_bytes_capacity)
                                         ? (plan.arena_capacity_bytes - st.arena_bytes_capacity)
                                         : (st.arena_bytes_capacity - plan.arena_capacity_bytes);
        CHECK(arena_delta <= 4096ull,
              "planner arena capacity must match open() within page alignment");
        CHECK(plan.kv_cache_bytes >= moksha_kv_bytes(ctx) &&
                  plan.kv_cache_bytes - moksha_kv_bytes(ctx) <= 8192ull,
              "planner KV must be a tight upper bound on the live KV footprint");
        CHECK(moksha_effective_layers(ctx) == spec.n_layers, "effective depth must equal layer count");
        moksha_close(ctx);
    }

    // ------------------------------------------------------------------------
    // H5: `moksha_suggest_ctx` is monotone and honest about the RAM envelope:
    //     a tiny budget cannot buy a 1M context, a generous budget can.
    // ------------------------------------------------------------------------
    {
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.kv_mode   = MOKSHA_KV_FP16;
        cfg.io_regime = MOKSHA_IO_PAGED_ASYNC;
        cfg.max_seq_len = 1048576; // upper search bound

        uint32_t ctx_tight = 0, ctx_roomy = 0;
        CHECK(moksha_suggest_ctx(gguf_path.c_str(), &cfg, 192ULL << 20, &ctx_tight) == MOKSHA_OK,
              "moksha_suggest_ctx (tight) failed");
        CHECK(moksha_suggest_ctx(gguf_path.c_str(), &cfg, 8ULL << 30, &ctx_roomy) == MOKSHA_OK,
              "moksha_suggest_ctx (roomy) failed");
        std::printf("  [H5] K=0.25 pinned dense: max ctx @192MiB=%u, @8GiB=%u tokens\n",
                    ctx_tight, ctx_roomy);
        CHECK(ctx_tight > 0 && ctx_roomy > ctx_tight,
              "more RAM must unlock more context (elastic envelope)");
        CHECK(ctx_roomy >= 800000u,
              "8 GiB of budget must reach at least 800K context on this 6L toy model");
        // Sanity: the suggestion must never exceed the requested upper bound.
        CHECK(ctx_roomy <= 1048576u, "suggested context must respect the cfg.max_seq_len bound");
    }

    // ------------------------------------------------------------------------
    // H6: KVFetch maximum-recall bound is exposed, clamped, and reachable.
    // ------------------------------------------------------------------------
    {
        CHECK(MOKSHA_KV_MAX_RECALL == 1024u, "public recall bound must match KvFetchIndex::kMaxRecallM");
        CHECK(moksha::KvFetchIndex::kMaxRecallM == MOKSHA_KV_MAX_RECALL,
              "public and internal recall bounds diverged");

        moksha::ModelHParams hp{};
        hp.n_layers   = 1;
        hp.d_model    = 512;
        hp.n_heads    = 4;
        hp.n_kv_heads = 2;
        hp.head_dim   = 128;
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            hp.layers[l].attn_kind = moksha::LayerAttnKind::FULL_ATTENTION;
        }
        // Size the arena from the same estimator the engine uses, plus 1 MiB of slack.
        const uint64_t kv_need = moksha::KvCache::estimate_arena_bytes(hp, 262144, MOKSHA_KV_ROTO4);
        moksha::StaticArena arena;
        CHECK(arena.init(static_cast<size_t>(kv_need + (1ULL << 20))), "arena init");
        moksha::KvCache kv;
        // Request far above the cap: it must clamp rather than overflow a 1024-slot scratch.
        CHECK(kv.init(hp, 262144, MOKSHA_KV_ROTO4, arena, /*sparse_top_m=*/65536),
              "KvCache init with oversized recall budget");
        CHECK(kv.sparse_top_m() == MOKSHA_KV_MAX_RECALL, "recall budget must clamp to the cap");
        std::printf("  [H6] recall budget 65536 -> clamped to %u positions/head\n", kv.sparse_top_m());
    }

    // ------------------------------------------------------------------------
    // H7: Looped Transformer — depth recurrence over shared weights is exact,
    //     deterministic, requires no extra RAM, and ships optional loop scales.
    // ------------------------------------------------------------------------
    {
        moksha::test::SynthModelSpec spec{};
        spec.arch        = "qwen3";
        spec.n_layers    = 4;
        spec.d_model     = 256;
        spec.n_heads     = 4;
        spec.n_kv_heads  = 2;
        spec.n_ff        = 512;
        spec.n_experts   = 0;
        spec.weight_type = moksha::GgmlType::Q4_K;

        const std::string loop_path = moksha::test::temp_file_path("moksha_gateH_loop.gguf");
        CHECK(moksha::test::write_synthetic_model_gguf(loop_path.c_str(), spec),
              "write synthetic loop GGUF failed");

        const int32_t prompt[6] = {1, 7, 13, 21, 34, 55};
        auto run = [&](uint32_t loop_count, float* out_logits, moksha_context_t** out_ctx) -> bool {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime          = MOKSHA_IO_RESIDENT;
            cfg.kv_mode            = MOKSHA_KV_FP16;
            cfg.max_seq_len        = 256;
            cfg.enable_speculative = false;
            cfg.n_compute_threads  = 2;
            cfg.loop_count         = loop_count;
            if (moksha_open(loop_path.c_str(), &cfg, out_ctx) != MOKSHA_OK) return false;
            return moksha_prefill(*out_ctx, prompt, 6, out_logits) == MOKSHA_OK;
        };

        std::vector<float> lgt_x1(4200), lgt_x1b(4200), lgt_x3(4200);
        moksha_context_t* c1 = nullptr;
        moksha_context_t* c1b = nullptr;
        moksha_context_t* c3 = nullptr;
        CHECK(run(1, lgt_x1.data(), &c1), "loop=1 prefill failed");
        CHECK(run(1, lgt_x1b.data(), &c1b), "loop=1 repeat prefill failed");
        CHECK(run(3, lgt_x3.data(), &c3), "loop=3 prefill failed");

        // moksha_effective_layers() is pure arithmetic over the configuration
        // (loop_count_ * loop_span_ in engine.h), so on its own it cannot tell a
        // working loop path from one that never runs a single layer body. Keep it
        // as a cheap config check, but the work assertion below uses the counter
        // that is incremented inside the layer loop.
        CHECK(moksha_effective_layers(c1) == 4, "loop=1 must report 4 effective layers");
        CHECK(moksha_effective_layers(c3) == 12, "loop=3 must report 12 effective layers");

        // Determinism: identical configuration yields byte-identical logits.
        CHECK(std::memcmp(lgt_x1.data(), lgt_x1b.data(), lgt_x1.size() * sizeof(float)) == 0,
              "looped execution must be bit-deterministic across runs");

        // Recurrence must actually change the computation (otherwise loops are a no-op).
        CHECK(std::memcmp(lgt_x1.data(), lgt_x3.data(), lgt_x1.size() * sizeof(float)) != 0,
              "loop=3 produced identical logits to loop=1: depth recurrence is a no-op!");

        // Finite logits: no overflow/NaN across repeated residual accumulation.
        for (float v : lgt_x3) {
            CHECK(std::isfinite(v), "loop=3 produced non-finite logits");
        }

        moksha_stats_t st1{}, st3{};
        moksha_get_stats(c1, &st1);
        moksha_get_stats(c3, &st3);
        std::printf("  [H7] loop x1: prefill %.2f ms | loop x3: prefill %.2f ms (%.2fx work)\n",
                    st1.prefill_ms, st3.prefill_ms, st3.prefill_ms / (st1.prefill_ms + 1e-9));
        // "loop x3 must cost more compute" used to be checked against wall clock:
        //   CHECK(st3.prefill_ms > st1.prefill_ms)
        // That is a race, not an assertion. It failed on Windows, where both
        // prefills finished inside one clock tick and printed 0.00/0.00 ms, so the
        // comparison was 0.00 > 0.00. It would also pass on a machine slow enough
        // for noise to supply the difference. Count the work instead: the counter is
        // incremented once per executed layer body, so it is exact and deterministic.
        std::printf("  [H7] layer passes executed: loop x1 = %llu | loop x3 = %llu\n",
                    (unsigned long long)st1.layer_passes_executed,
                    (unsigned long long)st3.layer_passes_executed);
        CHECK(st1.layer_passes_executed > 0, "loop=1 executed no layer passes at all");
        CHECK(st3.layer_passes_executed == 3 * st1.layer_passes_executed,
              "loop=3 did not execute exactly 3x the layer passes of loop=1: the "
              "recurrence is not re-running the stack, so depth is a no-op");
        // Timing stays as diagnostics only -- it is informative, never asserted.
        std::printf("  [H7] prefill wall clock: loop x1 = %.2f ms | loop x3 = %.2f ms\n",
                    st1.prefill_ms, st3.prefill_ms);
        // Parameter RAM is unchanged: identical arena capacity for loop x1 and loop x3.
        //
        // NOTE: arena_bytes_capacity is derived from the MODEL, not the loop count, so
        // comparing it alone is close to a tautology -- it would stay equal even if the
        // loop path leaked. Assert the capacity AND the actually-used extents, which is
        // what "identical RAM at N x depth" has to mean.
        std::printf("  [H7] arena: loop x1 = %.2f MiB cap / %llu B used | "
                    "loop x3 = %.2f MiB cap / %llu B used\n",
                    MiB(st1.arena_bytes_capacity),
                    (unsigned long long)st1.arena_bytes_used,
                    MiB(st3.arena_bytes_capacity),
                    (unsigned long long)st3.arena_bytes_used);
        std::printf("  [H7] delta loop x3 vs x1 = %lld B\n",
                    (long long)st3.arena_bytes_used - (long long)st1.arena_bytes_used);
        CHECK(st1.arena_bytes_capacity == st3.arena_bytes_capacity,
              "looping must not allocate extra parameter RAM");
        // The live footprint is NOT bit-identical, and it should not be: the compiler
        // unrolls the loop into explicit BytecodeInst ops (64 B each), so depth costs
        // O(loop_count * loop_span) bytes of PROGRAM TEXT while the weights are shared.
        // That is a per-model constant, independent of model size -- assert the
        // constant, which is the real invariant, instead of "identical".
        const auto prog_bytes = [&](uint64_t used, uint64_t loops) {
            constexpr uint64_t kInst = 64;              // sizeof(BytecodeInst)
            const uint64_t per_pass  = 4ull * 2ull;     // 2 ops per layer per pass
            return per_pass * kInst * (loops - 1ull);   // delta vs loop_count == 1
        };
        CHECK(st3.arena_bytes_used == st1.arena_bytes_used + prog_bytes(st1.arena_bytes_used, 3),
              "loop arena growth is not proportional to unrolled program text: "
              "depth is allocating per-pass state instead of sharing weights");
        // And the growth must be negligible next to the weights: that is what
        // "identical RAM at 3x depth" actually claims.
        CHECK(st3.arena_bytes_used < st1.arena_bytes_used * 1.01,
              "3x depth grew the arena by more than 1%: weights are not being shared");

        moksha_close(c1);
        moksha_close(c1b);
        moksha_close(c3);

        // H7b: partial-stack looping (first N layers looped, the rest run once)
        {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime          = MOKSHA_IO_RESIDENT;
            cfg.kv_mode            = MOKSHA_KV_FP16;
            cfg.max_seq_len        = 256;
            cfg.enable_speculative = false;
            cfg.n_compute_threads  = 2;
            cfg.loop_count         = 2;
            cfg.loop_mid_layers    = 2; // loop blk.0/blk.1 twice, then blk.2/blk.3 once
            cfg.loop_renorm        = true;

            moksha_context_t* cpart = nullptr;
            CHECK(moksha_open(loop_path.c_str(), &cfg, &cpart) == MOKSHA_OK,
                  "partial-stack loop open failed");
            // 2 looped layers x 2 passes + 2 trailing layers that run exactly once.
            CHECK(moksha_effective_layers(cpart) == 6,
                  "loop-layers=2 x2 + 2 trailing layers must be 6 passes");
            CHECK(moksha_effective_layers(cpart) != 2 * 4,
                  "trailing layers must not be looped");
            std::vector<float> lgt_part(4200);
            CHECK(moksha_prefill(cpart, prompt, 6, lgt_part.data()) == MOKSHA_OK,
                  "partial-stack loop prefill failed");
            for (float v : lgt_part) CHECK(std::isfinite(v), "partial-stack loop non-finite logits");
            std::printf("  [H7b] loop-layers=2 x2 + trailing 2 = %u passes, renorm on, logits finite\n",
                        moksha_effective_layers(cpart));
            moksha_close(cpart);
        }

        // H7d: the RAM-Spine Secant tables must be sized over the FULL (pass, layer)
        // key space, not one pass.
        //
        // This is a regression gate for a measured bug: secant_slot() keyed on
        // n_layers*kSecantRank *slots* while the formula multiplied by pass, so at
        // loop_count>1 it wrote up to 120 MiB past a 16 KiB array. ASan could not see
        // it (StaticArena is a single vm_alloc, so an intra-arena overrun looks like a
        // legal access to a live mapping) and the corruption landed on scratch tensors,
        // silently changing results rather than crashing.
        //
        // So this gate does not rely on a sanitizer. It reads the documented geometry
        // and asserts the bound that must hold, and it drives the decode path with
        // dense-FFN streaming active -- the only configuration where the secant update
        // is reached at all -- across several loop passes.
        {
            // 1. The sizing contract itself, for every shape the engine accepts.
            for (uint32_t nl : {1u, 2u, 4u, 8u, 32u, 61u, 256u}) {
                // Sizing must cover the REACHABLE pass count, and must never shrink
                // below one pass's worth of rings.
                for (uint32_t passes : {1u, 2u, 8u, 31u, 32u}) {
                    const size_t slots = moksha::MokshaEngine::secant_slots_for(nl, passes);
                    CHECK(slots == static_cast<size_t>(nl) * passes * 4u,
                          "secant_slots_for() does not cover every (pass, layer) key");
                }
                const size_t slots = moksha::MokshaEngine::secant_slots_for(nl, 32u);

                // The KEY FUNCTION must agree with the SIZER. Testing only
                // secant_slots_for() is useless: the original bug was that secant_slot()
                // used kMaxLayers while the allocation used n_layers. Drive the real
                // helper for every reachable (layer, pass) and assert the resulting byte
                // range lies inside the allocation. This is the assertion that fails if
                // anyone reintroduces the kMaxLayers keying.
                moksha::MokshaEngine probe;
                moksha::ModelHParams php{};
                php.n_layers = nl;
                php.d_model  = 64;
                probe.set_test_hparams_for_gate(php, 32u);
                bool saw_large  = false;
                size_t max_ring = 0;
                for (uint32_t pass = 0; pass < 32u; ++pass) {
                    for (uint32_t layer = 0; layer < nl; ++layer) {
                        const uint32_t key = probe.secant_slot_for_gate(layer, pass);
                        // One ring is kSecantRank slots; the write touches
                        // [key*rank, key*rank + rank) * d_model floats.
                        CHECK(moksha::MokshaEngine::secant_ring_in_bounds(key, slots),
                              "secant_slot() produced a ring outside the allocation "
                              "(key space and allocation have drifted apart)");
                        const size_t first = static_cast<size_t>(key) * 4u + 3u;
                        if (first > max_ring) max_ring = first;
                        if (key >= nl) saw_large = true;
                    }
                }
                CHECK(saw_large, "gate is vacuous: no pass>0 key was ever produced");
                CHECK(max_ring < slots, "highest reachable secant index escapes the allocation");
            }

            // 2. End-to-end: streaming dense FFN + looped decode must stay finite and
            //    must actually execute more depth passes than loop_count=1.
            moksha::test::SynthModelSpec sspec{};
            sspec.arch      = "qwen3";
            sspec.n_layers  = 4;
            sspec.d_model   = 256;
            sspec.n_heads   = 4;
            sspec.n_kv_heads = 2;
            sspec.n_ff      = 512;
            sspec.n_experts = 0;
            sspec.weight_type = moksha::GgmlType::Q4_K;
            const std::string spath = moksha::test::temp_file_path("moksha_gateH_secant.gguf");
            CHECK(moksha::test::write_synthetic_model_gguf(spath.c_str(), sspec),
                  "write synthetic secant GGUF failed");

            std::vector<float> got(sspec.n_vocab);
            uint32_t passes_seen = 0;
            for (uint32_t loops : {1u, 2u, 8u, 32u}) {
                moksha_config_t cfg;
                moksha_default_config(&cfg);
                cfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
                cfg.expert_slot_fraction = 0.25f; // forces dense FFN streaming
                cfg.max_seq_len          = 256;
                cfg.enable_speculative   = true;
                cfg.n_compute_threads    = 2;
                cfg.loop_count           = loops;
                moksha_context_t* c = nullptr;
                CHECK(moksha_open(spath.c_str(), &cfg, &c) == MOKSHA_OK,
                      "looped streaming open failed");
                std::vector<int32_t> pr(6);
                for (int i = 0; i < 6; ++i) pr[static_cast<size_t>(i)] = 1 + i * 7;
                CHECK(moksha_prefill(c, pr.data(), 6, got.data()) == MOKSHA_OK,
                      "looped streaming prefill failed");
                moksha_sample_params_t sp;
                moksha_default_sample_params(&sp);
                sp.temperature = 0.0f;
                int32_t cur = moksha_sample(c, got.data(), &sp, nullptr, 0);
                // Several decode steps: the secant UPDATE only runs on the decode path.
                for (int step = 0; step < 3; ++step) {
                    CHECK(moksha_decode_step(c, cur, got.data()) == MOKSHA_OK,
                          "looped streaming decode failed");
                    for (float v : got) {
                        CHECK(std::isfinite(v),
                              "looped streaming decode produced non-finite logits");
                    }
                    cur = moksha_sample(c, got.data(), &sp, nullptr, 0);
                }
                passes_seen = moksha_effective_layers(c);
                CHECK(passes_seen == sspec.n_layers * loops,
                      "effective depth does not match loop_count");
                moksha_close(c);
            }
            std::printf("  [H7d] secant geometry covers all (pass,layer) keys for n=1..256; "
                        "streamed looped decode finite at loops=1,2,8,32 (max depth %u)\n",
                        passes_seen);
            // 3. Plan/live agreement. plan_arena() must reserve at least what open()
            //    actually allocates. These two used to compute the secant extent with
            //    DIFFERENT formulas (n_layers*kSecantRank vs the real key space), which
            //    is how the overrun got through: the live allocation was smaller than
            //    the index space, and the planner agreed with the wrong number.
            {
                moksha_config_t cfg;
                moksha_default_config(&cfg);
                cfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
                cfg.expert_slot_fraction = 0.25f;
                cfg.max_seq_len          = 256;
                cfg.loop_count           = 8; // more passes => more unrolled program
                moksha_mem_plan_t plan{};
                CHECK(moksha_plan_memory(spath.c_str(), &cfg, &plan) == MOKSHA_OK,
                      "plan_memory failed for the streamed looped model");
                moksha_context_t* c = nullptr;
                CHECK(moksha_open(spath.c_str(), &cfg, &c) == MOKSHA_OK,
                      "open failed for the streamed looped model");
                moksha_stats_t st{};
                moksha_get_stats(c, &st);
                CHECK(st.arena_bytes_used <= plan.arena_capacity_bytes,
                      "plan_arena under-reserved: live usage exceeds the planned capacity");
                std::printf("  [H7d] plan %.3f MiB >= live %.3f MiB (loop_count=8)\n",
                            MiB(plan.arena_capacity_bytes), MiB(st.arena_bytes_used));
                moksha_close(c);
            }

            (void)std::remove(spath.c_str());
        }

        // H7c: a declared but missing loop-scale tensor must be refused, never ignored.
        {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.max_seq_len     = 256;
            cfg.loop_count      = 2;
            cfg.loop_last_weight = "does_not_exist.weight";
            moksha_context_t* bad = nullptr;
            const moksha_status_t st = moksha_open(loop_path.c_str(), &cfg, &bad);
            CHECK(st != MOKSHA_OK && bad == nullptr,
                  "missing loop-scale tensor must fail open() instead of being ignored");
            // The diagnostic must name the offending tensor. "Corrupt or incomplete
            // GGUF" alone leaves a user with a 40 GiB file and no idea which of their
            // flags pointed at a tensor that is not there.
            const char* msg = moksha_last_error(nullptr);
            CHECK(msg && std::strstr(msg, "does_not_exist.weight") != nullptr,
                  "refusal did not name the missing loop-scale tensor");
            CHECK(std::strstr(msg, "not found") != nullptr,
                  "refusal did not distinguish 'not found' from 'wrong shape'");
            std::printf("  [H7c] missing loop-scale tensor refused: %s\n", msg);
            if (bad) moksha_close(bad);
        }

        // NOTE: the "exists but too short" branch of bind_loop_modifier() is not
        // exercised here. The synthetic GGUF writer emits no tensor narrower than
        // d_model, so every real tensor in the fixture passes the shape check and the
        // case would be vacuous. Covering it needs a synthetic tensor of, say,
        // head_dim elements; that belongs with the fixture, not this gate.

        // H7f: speculative verification must stay lossless under depth recurrence.
        //
        // Each (physical layer, loop pass) keeps its own Secant surrogate, and the fix
        // for the secant overrun changed WHICH surrogate a pass reads. A drafter that
        // proposed tokens using a different linearization than the target verified them
        // with would still produce plausible text while silently violating the
        // losslessness guarantee -- so assert token-for-token equality against exact
        // single-step greedy at depth, not just "it runs".
        {
            moksha::test::SynthModelSpec mspec{};
            mspec.arch             = "qwen3moe";
            mspec.n_layers         = 4;
            mspec.d_model          = 256;
            mspec.n_heads          = 4;
            mspec.n_kv_heads       = 2;
            mspec.n_ff             = 512;
            mspec.n_experts        = 8;
            mspec.n_experts_used   = 2;
            mspec.n_shared_experts = 1;
            mspec.weight_type      = moksha::GgmlType::Q4_K;
            mspec.expert_type      = moksha::GgmlType::Q4_0;
            const std::string mpath = moksha::test::temp_file_path("moksha_gateH_specloop.gguf");
            CHECK(moksha::test::write_synthetic_model_gguf(mpath.c_str(), mspec),
                  "write synthetic spec-loop GGUF failed");

            const int32_t mprompt[10] = {1, 7, 13, 21, 34, 55, 89, 144, 233, 377};

            auto trajectory = [&](uint32_t loops, bool spec, std::vector<int32_t>* out) -> bool {
                moksha_config_t cfg;
                moksha_default_config(&cfg);
                cfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
                cfg.expert_slot_fraction = 0.35f;
                cfg.n_logical_experts    = 4;
                cfg.routing_beta         = 0.05f;
                cfg.enable_speculative   = spec;
                cfg.max_draft_tokens     = 4;
                cfg.n_compute_threads    = 2;
                cfg.loop_count           = loops;
                cfg.max_seq_len          = 256;
                moksha_context_t* c = nullptr;
                if (moksha_open(mpath.c_str(), &cfg, &c) != MOKSHA_OK) return false;
                std::vector<float> lg(mspec.n_vocab);
                if (moksha_prefill(c, mprompt, 10, lg.data()) != MOKSHA_OK) {
                    moksha_close(c);
                    return false;
                }
                moksha_sample_params_t sp;
                moksha_default_sample_params(&sp);
                sp.temperature = 0.0f;
                int32_t cur = moksha_sample(c, lg.data(), &sp, nullptr, 0);
                while (out->size() < 8) {
                    if (spec) {
                        int32_t acc[8];
                        const int32_t n = moksha_decode_speculative(c, cur, &sp, acc, 8);
                        if (n < 1) { moksha_close(c); return false; }
                        for (int32_t i = 0; i < n && out->size() < 8; ++i) {
                            cur = acc[i];
                            out->push_back(cur);
                        }
                    } else {
                        if (moksha_decode_step(c, cur, lg.data()) != MOKSHA_OK) {
                            moksha_close(c);
                            return false;
                        }
                        cur = moksha_sample(c, lg.data(), &sp, nullptr, 0);
                        out->push_back(cur);
                    }
                }
                moksha_close(c);
                return true;
            };

            for (uint32_t loops : {1u, 2u, 8u, 32u}) {
                std::vector<int32_t> exact, spec;
                CHECK(trajectory(loops, false, &exact), "exact trajectory failed");
                CHECK(trajectory(loops, true, &spec), "speculative trajectory failed");
                CHECK(exact.size() == 8 && spec.size() == 8, "short trajectory");
                CHECK(exact == spec,
                      "speculative verification diverged from exact greedy under loop depth: "
                      "the drafter and the target disagree about a (layer, pass) surrogate");
            }
            std::printf("  [H7f] speculative == exact greedy at loops=1,2,8,32 (4-layer MoE, "
                        "streamed, 8 tokens each)\n");
            (void)std::remove(mpath.c_str());
        }

        (void)std::remove(loop_path.c_str());
    }

    // ---------------------------------------------------------------------------------
    // H8: a 1,048,576-token context opens, allocates its full KV, and serves a prompt
    // end to end. This is the actual 1M-context claim: not just arithmetic on top of
    // estimate_arena_bytes(), but a live moksha_context_t with a 1M-position KV cache.
    // ---------------------------------------------------------------------------------
    {
        moksha::test::SynthModelSpec spec{};
        spec.arch        = "qwen3";
        spec.n_layers    = 2;
        spec.d_model     = 128;
        spec.n_heads     = 2;
        spec.n_kv_heads  = 1;
        spec.v_head_dim  = 64;
        spec.n_ff        = 256;
        spec.n_experts   = 0;
        spec.weight_type = moksha::GgmlType::Q4_0;
        const std::string capped = moksha::test::temp_file_path("moksha_gateH_1m.gguf");
        if (moksha::test::write_synthetic_model_gguf(capped.c_str(), spec)) {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime        = MOKSHA_IO_RESIDENT;
            cfg.kv_mode          = MOKSHA_KV_TURBO4;
            cfg.max_seq_len      = 1048576u;
            cfg.enable_speculative = false;
            cfg.n_compute_threads  = 2;

            moksha_context_t* c1m = nullptr;
            const moksha_status_t st = moksha_open(capped.c_str(), &cfg, &c1m);
            CHECK(st == MOKSHA_OK, "a 1,048,576-token context must open when RAM allows");
            if (st == MOKSHA_OK && c1m) {
                CHECK(moksha_max_context(c1m) == 1048576u, "1M context must be reported verbatim");
                const uint64_t live_kv = moksha_kv_bytes(c1m);
                CHECK(live_kv > 0, "1M context must allocate a non-empty KV cache");

                // A 4K-token prompt must run through that context unchanged.
                constexpr uint32_t kPrompt = 4096;
                std::vector<int32_t> big(kPrompt, 12);
                big[0] = moksha_bos_token(c1m);
                std::vector<float> lgt(static_cast<size_t>(moksha_vocab_size(c1m)));
                const uint64_t t0 = moksha::pal::monotonic_ns();
                CHECK(moksha_prefill(c1m, big.data(), kPrompt, lgt.data()) == MOKSHA_OK,
                      "4K-token prefill inside a 1M-token context failed");
                const double ms = double(moksha::pal::monotonic_ns() - t0) * 1e-6;
                for (float v : lgt) CHECK(std::isfinite(v), "1M-context logits must be finite");
                std::printf("  [H8] ctx=1,048,576 live: KV=%.2f MiB | %u-token prefill OK in %.1f ms "
                            "(%.0f tok/s)\n",
                            double(live_kv) / (1024.0 * 1024.0), kPrompt, ms,
                            1000.0 * double(kPrompt) / (ms + 1e-9));
                moksha_close(c1m);
            }
        }
        (void)std::remove(capped.c_str());
    }

    (void)std::remove(gguf_path.c_str());
    std::printf("=== ALL GATE H ELASTIC-RAM, ULTRA-LONG-CONTEXT & LOOPED-TRANSFORMER TESTS PASSED ===\n");
    return 0;
}
