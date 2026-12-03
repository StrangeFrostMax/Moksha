// ============================================================================
// Gate M: batched MoE execution
//
//   M1  A MoE model can be batched (batch_supported / batch_begin / decode_step)
//   M2  Batched decode reproduces the single-sequence path EXACTLY, per slot
//       (this is the whole gate: bit-exactness is the contract)
//   M3  Slots are independent: different prompts give different routing, and
//       slot 0's answer does not change when slot 1's prompt changes
//   M4  More slots than the top-k count still work (the workspace is
//       slot-indexed, not top-k-indexed -- this is what aliased before)
//   M5  A non-MoE model is unaffected by the MoE batch path
//
// Background: batch_decode_step() used to `return 0` for LAYER_MOE_FFN, so a MoE
// model passed batch_supported(), passed batch_begin(), prefilled every slot, and
// then failed on the first decode -- every HTTP request would 400. The single-
// sequence MoE routine owns one MoeWorkspace indexed by top-k, so it cannot be
// called per slot; the batch needs its own slot-indexed scratch. M4 is the
// regression test for exactly that aliasing.
// ============================================================================
#include "include/moksha.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

constexpr uint32_t kSeedTokens = 8;

// Opens a context on `path` with `slots` reserved decode slots.
moksha_context_t* open_ctx(const char* path, uint32_t slots) {
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.io_regime          = MOKSHA_IO_RESIDENT;
    cfg.max_seq_len        = 1024;
    cfg.kv_mode            = MOKSHA_KV_TURBO4;
    cfg.enable_speculative = false;
    cfg.n_decode_slots     = slots;
    cfg.n_compute_threads  = 2;
    moksha_context_t* ctx = nullptr;
    if (moksha_open(path, &cfg, &ctx) != MOKSHA_OK) return nullptr;
    return ctx;
}

// Reference: prefill + one decode step on a single-sequence context.
bool solo_step(moksha_context_t* ctx, const int32_t* prompt, int32_t tok, float* out) {
    if (moksha_prefill(ctx, prompt, kSeedTokens, out) != MOKSHA_OK) return false;
    if (moksha_decode_step(ctx, tok, out) != MOKSHA_OK) return false;
    moksha_reset_kv(ctx);
    return true;
}

} // namespace

int main() {
    std::printf("Gate M: batched MoE execution\n");

    // ---- fixture: a MoE model with 8 experts, 2 used, plus a shared expert -----
    moksha::test::SynthModelSpec spec{};
    spec.arch             = "qwen3moe";
    spec.n_layers         = 4;
    spec.n_dense_layers   = 1; // layer 0 dense, 1..3 MoE
    spec.d_model          = 256;
    spec.n_heads          = 4;
    spec.n_kv_heads       = 2;
    spec.v_head_dim       = 64;
    spec.n_ff             = 256;
    spec.n_ff_exp         = 256;
    spec.n_experts        = 8;
    spec.n_experts_used   = 2;
    spec.n_shared_experts = 1;
    spec.n_vocab          = 1024;
    spec.weight_type      = moksha::GgmlType::Q4_0;

    const std::string path = moksha::test::temp_file_path("moksha_gateM_moe.gguf");
    CHECK(moksha::test::write_synthetic_model_gguf(path.c_str(), spec), "write MoE gguf");

    // Three prompts that route differently (different leading tokens).
    const int32_t pA[kSeedTokens] = {1, 20, 30, 40, 50, 60, 70, 80};
    const int32_t pB[kSeedTokens] = {1, 90, 91, 92, 93, 94, 95, 96};
    const int32_t pC[kSeedTokens] = {1, 3, 5, 7, 9, 11, 13, 15};
    const int32_t* prompts[3] = {pA, pB, pC};
    const int32_t  step_tok  = 1;

    // ---- single-sequence references -------------------------------------------
    moksha_context_t* ref = open_ctx(path.c_str(), 1);
    CHECK(ref != nullptr, "reference open");
    const uint32_t V = moksha_vocab_size(ref);

    std::vector<float> solo[3];
    for (int s = 0; s < 3; ++s) {
        solo[s].assign(V, 0.0f);
        CHECK(solo_step(ref, prompts[s], step_tok, solo[s].data()),
              "single-sequence prefill+decode");
    }
    moksha_close(ref);

    // ---- M1: the model is batchable at all -----------------------------------
    moksha_context_t* bctx = open_ctx(path.c_str(), 4);
    CHECK(bctx != nullptr, "batch open");
    CHECK(moksha_batch_supported(bctx), "[M1] MoE model must report batch support");
    CHECK(moksha_batch_begin(bctx, 2), "[M1] batch_begin(2)");
    std::printf("  [M1] MoE model batches: batch_supported and batch_begin(2) both accept\n");

    // ---- M2/M3: batched decode == single-sequence decode, per slot ------------
    {
        std::vector<float> scratch(V, 0.0f);
        for (int s = 0; s < 2; ++s) {
            CHECK(moksha_batch_prefill_slot(bctx, static_cast<uint32_t>(s), prompts[s],
                                            kSeedTokens, scratch.data()) == MOKSHA_OK,
                  "[M2] batched prefill");
        }
        std::vector<float> bat(static_cast<size_t>(2) * V, 0.0f);
        const int32_t toks[2] = {step_tok, step_tok};
        const uint32_t adv = moksha_batch_decode_step(bctx, toks, bat.data());
        CHECK(adv == 2, "[M2] decode advanced both slots (0 means the MoE path refused)");

        for (int s = 0; s < 2; ++s) {
            float worst = 0.0f;
            for (uint32_t i = 0; i < V; ++i) {
                const float d = std::fabs(bat[static_cast<size_t>(s) * V + i] - solo[s][i]);
                if (d > worst) worst = d;
            }
            if (worst != 0.0f) {
                std::fprintf(stderr,
                             "[FAIL] M2 slot %d differs from the single-sequence path: "
                             "max|diff| = %.3e\n", s, static_cast<double>(worst));
                return 1;
            }
        }
        std::printf("  [M2] batched MoE logits bit-identical to the single-sequence path, "
                    "both slots (0.000e+00)\n");

        // M3: slot identity is stable -- rerun with slot 1 carrying a DIFFERENT prompt
        // and confirm slot 0's output is unchanged.
        CHECK(moksha_batch_prefill_slot(bctx, 0, pA, kSeedTokens, scratch.data()) == MOKSHA_OK,
              "rep prefill 0");
        CHECK(moksha_batch_prefill_slot(bctx, 1, pC, kSeedTokens, scratch.data()) == MOKSHA_OK,
              "rep prefill 1");
        std::vector<float> bat2(static_cast<size_t>(2) * V, 0.0f);
        CHECK(moksha_batch_decode_step(bctx, toks, bat2.data()) == 2, "rep decode");
        float worst0 = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            const float d = std::fabs(bat2[i] - bat[i]);
            if (d > worst0) worst0 = d;
        }
        CHECK(worst0 == 0.0f, "[M3] slot 0 output changed when slot 1's prompt changed");
        std::printf("  [M3] slot 0 bit-identical after slot 1's prompt changed "
                    "(slots do not alias)\n");
        moksha_batch_end(bctx);
    }

    // ---- M4: width 4 with top_k = 2 -----------------------------------------
    // The old failure mode: a per-slot workspace indexed by top-k would write past its
    // end at slot 2. The slot-indexed reservation must handle width > top_k.
    {
        CHECK(moksha_batch_begin(bctx, 4), "[M4] batch_begin(4)");
        std::vector<float> scratch(V, 0.0f);
        for (uint32_t s = 0; s < 4; ++s) {
            CHECK(moksha_batch_prefill_slot(bctx, s, prompts[s % 3], kSeedTokens,
                                            scratch.data()) == MOKSHA_OK,
                  "[M4] prefill with width 4");
        }
        std::vector<float> bat(static_cast<size_t>(4) * V, 0.0f);
        const int32_t toks4[4] = {step_tok, step_tok, step_tok, step_tok};
        CHECK(moksha_batch_decode_step(bctx, toks4, bat.data()) == 4,
              "[M4] decode advanced all four slots with width > top_k");
        for (uint32_t s = 0; s < 4; ++s) {
            float worst = 0.0f;
            const int which = static_cast<int>(s % 3);
            for (uint32_t i = 0; i < V; ++i) {
                const float d = std::fabs(bat[static_cast<size_t>(s) * V + i] - solo[which][i]);
                if (d > worst) worst = d;
            }
            CHECK(worst == 0.0f, "[M4] slot differs from its single-sequence reference");
        }
        std::printf("  [M4] width 4 > top_k 2: all slots exact, workspace slot-indexed\n");
        moksha_batch_end(bctx);
    }
    moksha_close(bctx);

    // ---- M5: a dense model is unaffected ------------------------------------
    {
        moksha::test::SynthModelSpec dense{};
        dense.arch        = "qwen3";
        dense.n_layers    = 2;
        dense.d_model     = 128;
        dense.n_heads     = 2;
        dense.n_kv_heads  = 1;
        dense.v_head_dim  = 64;
        dense.n_ff        = 256;
        dense.n_experts   = 0;
        dense.weight_type = moksha::GgmlType::Q4_0;
        const std::string dpath = moksha::test::temp_file_path("moksha_gateM_dense.gguf");
        CHECK(moksha::test::write_synthetic_model_gguf(dpath.c_str(), dense), "write dense gguf");

        moksha_context_t* d = open_ctx(dpath.c_str(), 2);
        CHECK(d != nullptr, "[M5] dense open");
        const uint32_t dv = moksha_vocab_size(d);
        std::vector<float> ref_l(dv, 0.0f);
        {
            float* tmp = static_cast<float*>(std::malloc(dv * sizeof(float)));
            CHECK(tmp != nullptr, "[M5] alloc");
            CHECK(solo_step(d, pA, step_tok, tmp), "[M5] dense solo");
            for (uint32_t i = 0; i < dv; ++i) ref_l[i] = tmp[i];
            std::free(tmp);
        }
        CHECK(moksha_batch_begin(d, 2), "[M5] dense batch_begin");
        std::vector<float> scratch(dv, 0.0f);
        CHECK(moksha_batch_prefill_slot(d, 0, pA, kSeedTokens, scratch.data()) == MOKSHA_OK,
              "[M5] dense prefill 0");
        CHECK(moksha_batch_prefill_slot(d, 1, pB, kSeedTokens, scratch.data()) == MOKSHA_OK,
              "[M5] dense prefill 1");
        std::vector<float> bat(static_cast<size_t>(2) * dv, 0.0f);
        const int32_t toks[2] = {step_tok, step_tok};
        CHECK(moksha_batch_decode_step(d, toks, bat.data()) == 2, "[M5] dense decode");
        float worst = 0.0f;
        for (uint32_t i = 0; i < dv; ++i) {
            const float df = std::fabs(bat[i] - ref_l[i]);
            if (df > worst) worst = df;
        }
        CHECK(worst == 0.0f, "[M5] dense batched path regressed");
        std::printf("  [M5] dense model unchanged by the MoE batch path (0.000e+00)\n");
        moksha_batch_end(d);
        moksha_close(d);
    }

    std::printf("ALL GATE M CHECKS PASSED\n");
    return 0;
}
