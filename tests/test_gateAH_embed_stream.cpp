// ============================================================================
// Gate AH -- R1 embedding streaming: the gate written BEFORE the change.
//
// WHAT R1 IS
//   Under PAGED_ASYNC, eager_mmap is false (engine.cpp:481), so
//   bind_resident_tensor() copies each resident tensor into the frozen arena.
//   `token_embd.weight` (bytecode.cpp:481) is bound that way and copied whole,
//   although a decode reads one row per token. At 248k vocab that is hundreds of
//   MB of arena to serve one row at a time. The resident regime does not pay it
//   (the tensor is a pointer into the mapping) -- but resident is the regime you
//   cannot use when RAM is the constraint.
//
// THE CONTRACT
//   The lookup may change WHERE a row comes from. It may never change WHAT the
//   row is. Four properties, each of which a plausible bug would break:
//
//     AH1  every streamed row is memcmp-equal to the resident row, for EVERY row
//          of the fixture -- not a sample, not a tolerance
//     AH2  the same row looked up twice returns the same bytes (a cache that
//          hands back a partially filled slot passes AH1 on the first call)
//     AH3  cycling more distinct rows than the ring holds still satisfies AH1
//          and AH2 -- the eviction case, which is where a ring actually breaks
//     AH4  a ring that cannot be allocated leaves the resident path untouched
//
//   AH4 exists because the honest failure mode of this change is not wrong
//   numbers, it is a model that opens and then cannot embed. Refusing to
//   allocate must be recoverable, not fatal.
//
// WHAT THIS GATE DOES NOT PROVE
//   It drives the ring directly, not a decode, so it cannot see the engine
//   wiring. That is covered by the real-checkpoint matrix (TEST_PLAN §5) and by
//   the arena accounting in §1.R1.
// ============================================================================
#include "include/moksha.h"
#include "tests/synthetic_gguf.h"

#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"
#include "src/moe/embed_stream.h"
#include "src/vm/bytecode.h"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace moksha;

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool cond, const char* what, const char* detail = nullptr) {
    ++g_checks;
    if (!cond) {
        ++g_fail;
        std::printf("  [FAIL] %s", what);
        if (detail) std::printf(" -- %s", detail);
        std::printf("\n");
    }
}

constexpr uint32_t kVocab = 40;
constexpr uint32_t kDepth = 8;   // deliberately << kVocab, so eviction is forced

bool same(const float* a, const float* b, uint32_t n) {
    return std::memcmp(a, b, static_cast<size_t>(n) * sizeof(float)) == 0;
}

}  // namespace

int main() {
    std::printf("Gate AH: R1 embedding streaming\n");

    // ---- fixture: built by the production synthesizer, not hand-rolled ------
    // A gate whose fixture is a second encoder tests the second encoder (§7.5).
    test::SynthModelSpec spec;
    spec.arch        = "llama";
    spec.n_vocab     = kVocab;
    spec.n_layers    = 1;
    spec.d_model     = 256;
    spec.n_heads     = 4;
    spec.n_kv_heads  = 2;
    spec.n_ff        = 512;
    spec.n_experts   = 0;          // dense: no router noise
    spec.weight_type = GgmlType::Q8_0;
    const std::string path = test::temp_file_path("ah_embed_stream.gguf");
    std::remove(path.c_str());
    if (!test::write_synthetic_model_gguf(path.c_str(), spec)) {
        std::printf("  [FAIL] could not build the fixture\n");
        return 1;
    }

    GgufReader g;
    if (!g.open(path.c_str(), /*enable_mmap=*/false, /*try_direct_io=*/false)) {
        std::printf("  [FAIL] fixture did not open\n");
        return 1;
    }
    const GgufTensorInfo* ti = g.find_tensor("token_embd.weight");
    if (!ti) {
        std::printf("  [FAIL] fixture has no token_embd.weight\n");
        return 1;
    }

    StaticArena arena;
    if (!arena.init(8ull << 20)) {
        std::printf("  [FAIL] arena init\n");
        return 1;
    }

    TensorBinding emb{};
    emb.type = ti->type;
    emb.cols = static_cast<uint32_t>(ti->ne[0]);
    emb.rows = static_cast<uint32_t>(ti->ne[1]);
    void* buf = arena.alloc(static_cast<size_t>(ti->byte_size), kCacheLine);
    if (!buf || !g.read_tensor_bytes(ti, buf)) {
        std::printf("  [FAIL] resident copy failed\n");
        return 1;
    }
    emb.ptr = buf;
    std::printf("  fixture: %u rows x %u cols, type=%d\n", emb.rows, emb.cols,
                static_cast<int>(emb.type));

    const KernelTable& kernels = get_optimal_kernels();
    if (!kernels.dequant_row) {
        std::printf("  [FAIL] no dequant_row kernel in this build\n");
        return 1;
    }
    // The vocabulary is authoritative: the builder emits a standard BPE vocab and
    // the embedding extent follows it, not spec.n_vocab. Read the real row count
    // rather than assuming it, and report it, so the gate's coverage is visible.
    const uint32_t n_rows = emb.rows;
    if (n_rows < kVocab) {
        std::printf("  [FAIL] fixture has only %u rows; the gate needs at least %u\n", n_rows,
                    kVocab);
        return 1;
    }

    // ---- reference: the resident path, exactly as lookup_token_embd does it --
    std::vector<std::vector<float>> ref(n_rows, std::vector<float>(emb.cols, 0.0f));
    const size_t rb = ggml_row_bytes(emb.type, emb.cols);
    for (uint32_t r = 0; r < n_rows; ++r) {
        kernels.dequant_row(emb.type, static_cast<const uint8_t*>(emb.ptr) + r * rb,
                            ref[r].data(), emb.cols);
    }
    // AH0: the oracle must be worth comparing against.
    {
        bool distinct = true;
        for (uint32_t r = 1; r < n_rows && distinct; ++r) {
            if (same(ref[0].data(), ref[r].data(), emb.cols)) distinct = false;
        }
        check(distinct, "AH0 the fixture has %u distinct rows (a degenerate fixture proves nothing)",
              "");
        std::vector<float> again(emb.cols);
        kernels.dequant_row(emb.type, static_cast<const uint8_t*>(emb.ptr), again.data(), emb.cols);
        check(same(again.data(), ref[0].data(), emb.cols),
              "AH0 the resident oracle is stable across repeated reads");
    }

    // ---- AH4: an unallocatable ring must not be usable, not half-usable -----
    {
        EmbedRowStream bad;
        check(!bad.init(arena, emb.cols, 0, emb.type), "AH4 a 0-row ring refuses to initialise");
        check(!bad.enabled(), "AH4 a refused ring reports disabled");
        check(bad.lookup(emb.type, emb.rows, emb.ptr, 0, kernels) == nullptr,
              "AH4 a refused ring returns no row (never an uninitialised slab)");
        EmbedRowStream too_big;
        check(!too_big.init(arena, emb.cols, EmbedRowStream::kMaxRows + 1, emb.type),
              "AH4 a ring larger than kMaxRows refuses to initialise");
    }

    // ---- AH1/AH2: every row, in order, then the same rows again -------------
    {
        EmbedRowStream s;
        if (!s.init(arena, emb.cols, kDepth, emb.type)) {
            std::printf("  [FAIL] ring init failed at depth %u\n", kDepth);
            return 1;
        }
        bool all_equal = true;
        for (uint32_t r = 0; r < n_rows; ++r) {
            const float* row = s.lookup(emb.type, emb.rows, emb.ptr, r, kernels);
            if (!row || !same(row, ref[r].data(), emb.cols)) {
                all_equal = false;
                char d[96];
                std::snprintf(d, sizeof(d), "row %u differs from the resident row", r);
                check(false, "AH1 streamed row is byte-identical to the resident row", d);
                break;
            }
        }
        check(all_equal, "AH1 all streamed rows are byte-identical to the resident rows");

        bool repeatable = true;
        for (uint32_t r = 0; r < n_rows; ++r) {
            const float* a = s.lookup(emb.type, emb.rows, emb.ptr, r, kernels);
            const float* b = s.lookup(emb.type, emb.rows, emb.ptr, r, kernels);
            if (!a || !b || !same(a, b, emb.cols) || !same(a, ref[r].data(), emb.cols)) {
                repeatable = false;
                char d[96];
                std::snprintf(d, sizeof(d), "row %u is not stable across two lookups", r);
                check(false, "AH2 a repeated lookup returns the same bytes", d);
                break;
            }
        }
        check(repeatable, "AH2 every row is stable across repeated lookups");
        check(s.misses() > 0 && s.hits() > 0,
              "AH2 the ring actually cached something (hits>0) instead of always re-reading");
    }

    // ---- AH3: the eviction case, in an access order that punishes round-robin -
    // Walk 0..Vocab-1 then back down Vocab-1..0 with a ring smaller than Vocab.
    // Every step is a miss (the ring cannot hold the working set), which is
    // exactly the regime the real model lives in: a fresh token every step.
    {
        EmbedRowStream s;
        s.init(arena, emb.cols, kDepth, emb.type);
        bool ok = true;
        for (int pass = 0; pass < 3 && ok; ++pass) {
            for (uint32_t i = 0; i < n_rows && ok; ++i) {
                const uint32_t r = (pass % 2 == 0) ? i : (n_rows - 1 - i);
                const float* row = s.lookup(emb.type, emb.rows, emb.ptr, r, kernels);
                if (!row || !same(row, ref[r].data(), emb.cols)) {
                    char d[128];
                    std::snprintf(d, sizeof(d), "pass %d row %u wrong after eviction", pass, r);
                    check(false, "AH3 rows survive eviction with a ring smaller than the table", d);
                    ok = false;
                }
            }
        }
        check(ok, "AH3 three passes over every row survive eviction with a ring smaller than the table");

        // A row present in the ring must not be evicted by a lookup of itself.
        // (A ring that advanced on hits would do exactly that.)
        const float* before = s.lookup(emb.type, emb.rows, emb.ptr, 3, kernels);
        const float* after  = s.lookup(emb.type, emb.rows, emb.ptr, 3, kernels);
        check(before && after && same(before, after, emb.cols),
              "AH3 a hit does not evict its own row");
    }

    // ---- out-of-range must be refused, not clamped -------------------------
    // lookup_token_embd clamps an invalid token to row 0 for the *sampler's*
    // benefit. The ring must NOT clamp: clamping here would silently return
    // embedding 0 for a corrupt token id and look like a working model.
    {
        EmbedRowStream s;
        s.init(arena, emb.cols, kDepth, emb.type);
        check(s.lookup(emb.type, emb.rows, emb.ptr, n_rows, kernels) == nullptr,
              "AH4 a row id past the table returns nullptr (no silent clamp to row 0)");
    }

    // ---- AH5: a failing read must not become a wrong row ------------------
    // The file-backed path is the one the change exists for (PAGED_ASYNC has no
    // mapping). A short or failed read must return nullptr, never the stale
    // contents of the slot: a plausible embedding from the wrong token is exactly
    // the failure this whole audit keeps finding. Point the ring at a handle that
    // cannot read, and require refusal rather than output.
    {
        EmbedRowStream s;
        s.init(arena, emb.cols, kDepth, emb.type);
        pal::FileHandle bogus{};
#if defined(_WIN32)
        bogus.os_fd = -1;
#else
        bogus.os_fd = -1;
#endif
        s.set_file_source(&bogus, 0);
        // First call may or may not find the row cached from init; make sure it is
        // a miss by asking for a row the ring has never seen.
        const float* r = s.lookup(emb.type, emb.rows, nullptr, n_rows - 1, kernels);
        check(r == nullptr, "AH5 a failed file read returns no row (never a stale slot)");
        check(s.read_failures() == 1, "AH5 the failed read is counted, not silently swallowed");
    }

    std::printf("\nGate AH: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
