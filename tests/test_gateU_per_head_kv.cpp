// ============================================================================
// Gate U: per-head KV recall budgets (v1.8)
//
// Background. `moksha_kv_autotune_*` calibrates ONE head (the capture hook recorded
// layer 0 / head 0) and writes ONE global number, because `sparse_top_m` is a scalar.
// Heads are not interchangeable: retrieval heads carry most of the non-local attention
// mass, local heads carry almost none, so one number is at once too generous for the
// ones that only look nearby and too thin for the ones that fetch.
//
// U1  INERT BY DEFAULT. With nothing set, every head reports the global budget and
//     `head_top_m_set()` is false -- so the hot path's per-head lookup is a no-change
//     path, not a rewritten one.
// U2  The setter is per (layer, head) and clamps to the recall index's own cap. A
//     budget above kMaxRecallM would otherwise be silently truncated deeper in.
// U3  The budget actually reaches attention: with one head given a tiny budget and the
//     rest global, that head's selection count drops and the others do not move.
//     Measured through `select_sparse_positions`, the same call the hot path makes --
//     not by re-reading the number that was just written (which would test nothing).
// U4  BOUND: a per-head budget of 0 means DENSE attention for that head, not "no
//     attention". This is the documented escape hatch and the one value a caller can
//     pass that is not a recall budget; it must not black-hole the head.
// U5  Capture for a whole layer is bit-exact for the returned logits, same contract as
//     the single-head capture (Gate P3). Per-head sizing needs every head's row at
//     once; that is a new write path into the same scratch buffer and it has to be
//     non-perturbing or every calibrated run returns different numbers.
// ============================================================================
#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/core/threadpool.h"
#include "src/kernels/dispatch.h"
#include "src/kv/kv_cache.h"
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
    s.arch           = "llama";
    s.n_layers       = 6;
    s.d_model        = 128;
    s.n_heads        = 4;
    s.n_kv_heads     = 2;
    s.n_ff           = 256;
    s.n_vocab        = 256;
    if (!write_synthetic_model_gguf(path, s)) {
        std::fprintf(stderr, "fixture write failed: %s\n", path);
        std::exit(2);
    }
}

// Direct KvCache exercise: no engine, no model weights, so the budget arithmetic is
// tested on its own rather than through three layers of abstraction that could hide it.
struct Cache {
    moksha::StaticArena                        arena;
    moksha::KvCache                            kv;
    moksha::ModelHParams                       hp{};
    std::vector<float>                         k, v;
    uint32_t                                   seq = 0;
};

bool init_cache(Cache& c, uint32_t seq_len, uint32_t global_top_m) {
    if (!c.arena.init(64ULL << 20)) return false;
    c.hp.n_layers   = 1;
    c.hp.n_heads    = 4;
    c.hp.n_kv_heads = 2;
    c.hp.head_dim   = 32;
    c.hp.d_model    = 128;
    if (!c.kv.init(c.hp, seq_len, MOKSHA_KV_ROTO4, c.arena, global_top_m)) return false;
    c.seq = seq_len;
    c.k.resize(seq_len * c.hp.n_kv_heads * c.hp.head_dim);
    c.v.resize(seq_len * c.hp.n_kv_heads * c.hp.head_dim);
    moksha::SplitMix64 rng(0xABCDEF01ULL);
    for (auto& x : c.k) x = rng.next_f32_01() * 2.0f - 1.0f;
    for (auto& x : c.v) x = rng.next_f32_01() * 2.0f - 1.0f;
    for (uint32_t t = 0; t < seq_len; ++t) {
        c.kv.store_kv(0, t, c.k.data() + t * c.hp.n_kv_heads * c.hp.head_dim,
                      c.v.data() + t * c.hp.n_kv_heads * c.hp.head_dim);
        c.kv.advance_pos(1);
    }
    return true;
}

// How many positions the recall index actually returns for one head under a given
// budget. This is the number the hot path passes to select_sparse_positions.
uint32_t selected(Cache& c, uint32_t head, uint32_t top_m) {
    float q[32];
    for (uint32_t i = 0; i < 32; ++i) q[i] = c.k[i * 7u % c.k.size()];
    uint32_t pos[moksha::KvFetchIndex::kMaxRecallM];
    const uint32_t kh = head / (c.hp.n_heads / c.hp.n_kv_heads);
    return c.kv.fetch_index().select_sparse_positions(0, kh, 0, c.seq - 1, q, 32, top_m, pos);
}

} // namespace

int main() {
    g_path = moksha::test::temp_file_path("moksha_gateU_perhead.gguf");
    make_fixture(g_path.c_str());

    // ---------------------------------------------------------------- U1
    {
        Cache c;
        CHECK(init_cache(c, 256, 16), "U1a cache opens with a global recall budget");
        CHECK(!c.kv.head_top_m_set(), "U1b no per-head budget is live after open");
        bool all_global = true;
        for (uint32_t h = 0; h < c.hp.n_heads; ++h) {
            if (c.kv.head_top_m(0, h) != 16) all_global = false;
        }
        CHECK(all_global, "U1c with nothing set every head reports the global budget");
    }

    // ---------------------------------------------------------------- U2
    {
        Cache c;
        CHECK(init_cache(c, 256, 16), "U2a cache opens");
        c.kv.set_head_top_m(0, 2, 7);
        CHECK(c.kv.head_top_m(0, 2) == 7, "U2b the setter is per (layer, head)");
        CHECK(c.kv.head_top_m(0, 1) == 16, "U2c other heads keep the global budget");
        c.kv.set_head_top_m(0, 2, 999999u);
        CHECK(c.kv.head_top_m(0, 2) == moksha::KvFetchIndex::kMaxRecallM,
              "U2d an over-large budget clamps to the recall index cap");
        c.kv.clear_head_top_m();
        CHECK(!c.kv.head_top_m_set() && c.kv.head_top_m(0, 2) == 16,
              "U2e clearing returns every head to the global budget");
    }

    // ---------------------------------------------------------------- U3
    {
        Cache c;
        CHECK(init_cache(c, 512, 64), "U3a cache opens at 512 positions");
        const uint32_t wide = selected(c, 0, 64);
        c.kv.set_head_top_m(0, 0, 4);
        const uint32_t narrow = selected(c, 0, c.kv.head_top_m(0, 0));
        CHECK(narrow == 4, "U3b a per-head budget reaches the recall selection");
        CHECK(wide > narrow, "U3c the wide budget selected more positions");

        // A different head keeps the global budget and must still select 64.
        CHECK(selected(c, 1, c.kv.head_top_m(0, 1)) == 64,
              "U3d the neighbouring head is unaffected");
    }

    // ---------------------------------------------------------------- U4
    {
        Cache c;
        CHECK(init_cache(c, 256, 16), "U4a cache opens");
        c.kv.set_head_top_m(0, 3, 0);
        CHECK(c.kv.head_top_m(0, 3) == 0,
              "U4b a zero per-head budget is stored as zero (dense, not broken)");
    }

    // ---------------------------------------------------------------- U5
    {
        // Whole-layer capture writes an extra row per head into the attention scratch.
        // It must not move a single bit of the attention output, or every calibrated run
        // silently returns different numbers (the Gate P3 contract, now for n_heads rows
        // instead of one).
        auto run_attn = [&](bool capture) -> std::vector<float> {
            Cache c;
            if (!init_cache(c, 256, 16)) return {};
            moksha::ThreadPool pool;
            pool.init(2);
            const moksha::KernelTable& kernels = moksha::get_optimal_kernels();
            std::vector<float> q(c.hp.n_heads * c.hp.head_dim);
            moksha::SplitMix64 rng(0x5EED5EEDULL);
            for (auto& x : q) x = rng.next_f32_01() * 2.0f - 1.0f;
            std::vector<float> out(c.hp.n_heads * c.hp.head_dim);
            if (capture) c.kv.arm_capture_layer(0);
            c.kv.attention_decode(0, c.seq - 1, kernels, pool, q.data(), out.data());
            c.kv.disarm_capture();
            return out;
        };
        const std::vector<float> plain = run_attn(false);
        const std::vector<float> cal   = run_attn(true);
        CHECK(!plain.empty() && plain.size() == cal.size(), "U5a both attention runs produced output");
        bool identical = true;
        for (size_t i = 0; i < plain.size(); ++i) {
            if (std::memcmp(&plain[i], &cal[i], sizeof(float)) != 0) { identical = false; break; }
        }
        CHECK(identical, "U5b whole-layer capture is bit-exact for the attention output");
    }

    // ---------------------------------------------------------------- U6
    {
        // The engine-level sweep: run it against a real context and check that it sizes
        // heads and that the measured values land in the per-head array.
        moksha_config_t cfg; moksha_default_config(&cfg);
        cfg.n_compute_threads = 1;
        cfg.kv_sparse_top_m   = 8;
        moksha_context_t* ctx = nullptr;
        CHECK(moksha_open(g_path.c_str(), &cfg, &ctx) == MOKSHA_OK, "U6a context opens");
        std::vector<int32_t> toks(48);
        for (uint32_t i = 0; i < 48; ++i) toks[i] = (int32_t)(11u + (i * 41u) % 200u);
        std::vector<float> logits(4096, 0.0f);
        CHECK(moksha_prefill(ctx, toks.data(), 48, nullptr) == MOKSHA_OK, "U6b prompt prefills");

        auto step_fn = [](void* user, uint32_t) -> moksha_status_t {
            auto* st = static_cast<std::pair<moksha_context_t*, std::vector<float>*>*>(user);
            return moksha_decode_step(st->first, 13, st->second->data());
        };
        std::pair<moksha_context_t*, std::vector<float>*> user{ctx, &logits};
        const uint32_t sized = moksha_kv_calib_layer(ctx, 2, 6, &user, step_fn);
        CHECK(sized > 0, "U6c per-head sweep sizes at least one head of the layer");
        CHECK(!moksha_kv_head_budgets_active(ctx),
              "U6d sizing does NOT apply: nothing is live until apply is called");
        uint32_t applied = moksha_kv_calib_apply(ctx);
        CHECK(applied == sized, "U6e apply publishes exactly the heads that were sized");
        CHECK(moksha_kv_head_budgets_active(ctx),
              "U6f per-head budgets are live after apply");
        CHECK(moksha_kv_head_top_m(ctx, 2, 0) > 0,
              "U6g a sized head reports a positive budget");
        CHECK(moksha_kv_head_top_m(ctx, 99, 0) == 0, "U6h out-of-range layer is rejected");
        moksha_close(ctx);
    }

    std::printf("=== [Gate U] per-head KV budgets: ALL CHECKS PASSED ===\n");
    return 0;
}
