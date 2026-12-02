// ============================================================================
// Gate K: GPU half of activation-aware expert balancing.
//
// >>> NO VULKAN ICD EXISTS IN CI OR IN THE DEVELOPMENT SANDBOX. <<<
// This gate therefore verifies everything that does NOT require a device:
// the mirror budget math, the refusals (never a silent approximation), the
// heat-ranked hot set with hysteresis, the COPE crossover gate, the arena
// failure path, the forced-CPU-fallback guarantee, and the CPU reference
// implementation that the device path must eventually match.
//
// The one thing it cannot prove is that the device dispatch produces correct
// numbers. That work is tagged MOKSHA_TODO_VULKAN_EXPERT and listed in
// docs/VULKAN_EXPERT_AFFINITY_TODO.md. When a device is available, K6 and K8
// become the accuracy/timing harness.
// ============================================================================
#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/kernels/vulkan/vk_expert_affinity.h"
#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"
#include "src/moe/expert_index.h"
#include "src/moe/expert_policy.h"
#include "src/vm/engine.h"
#include "tests/synthetic_gguf.h"

#include <algorithm>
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

moksha::ModelHParams moe_hparams(uint32_t layers, uint32_t d_model, uint32_t n_ff, uint32_t experts) {
    moksha::ModelHParams hp{};
    hp.n_layers    = layers;
    hp.d_model     = d_model;
    hp.n_ff_exp    = n_ff;
    hp.n_ff        = n_ff;
    hp.n_experts   = experts;
    hp.n_experts_used = 2;
    hp.n_vocab     = 256;
    hp.act_kind    = moksha::ActKind::SWIGLU;
    for (uint32_t l = 0; l < layers && l < moksha::ModelHParams::kMaxLayers; ++l) {
        hp.layers[l].is_moe = true;
    }
    return hp;
}

} // namespace

int main() {
    std::printf("=== [Gate K] Vulkan expert affinity: GPU half of activation-aware balancing ===\n");

    // ------------------------------------------------------------------
    // K1: mirror budget math, and the cheap "feature off" default.
    // ------------------------------------------------------------------
    {
        const moksha::ModelHParams hp = moe_hparams(4, 256, 256, 8);

        uint32_t per_layer = 0;
        CHECK(moksha::VulkanExpertAffinity::plan_mirror_bytes(hp, 0, &per_layer) == 0,
              "zero hot experts must cost zero bytes");
        CHECK(per_layer == 0, "per-layer bytes must be zero when disabled");

        const uint64_t one_per_layer =
            moksha::VulkanExpertAffinity::plan_mirror_bytes(hp, 1, &per_layer);
        // SwiGLU => 3 matrices x d_model x n_ff x 4 B = 3 * 256 * 256 * 4 = 786,432 B
        const uint64_t expected_per_expert = 3ull * 256ull * 256ull * 4ull;
        CHECK(per_layer == expected_per_expert, "per-layer mirror bytes do not match 3*d*n_ff*4");
        CHECK(one_per_layer == expected_per_expert * 4ull,
              "total mirror bytes do not scale with the MoE layer count");

        const uint64_t two = moksha::VulkanExpertAffinity::plan_mirror_bytes(hp, 2, nullptr);
        CHECK(two == one_per_layer * 2ull, "mirror budget does not scale linearly with K");

        // Gate-less (ReLU^2) MoE families need only up+down: 2 matrices, not 3.
        moksha::ModelHParams relu2 = hp;
        relu2.act_kind             = moksha::ActKind::RELU2;
        const uint64_t gated   = moksha::VulkanExpertAffinity::plan_mirror_bytes(hp, 4, nullptr);
        const uint64_t gateless = moksha::VulkanExpertAffinity::plan_mirror_bytes(relu2, 4, nullptr);
        CHECK(gateless * 3ull == gated * 2ull,
              "gate-less mirror cost is not 2/3 of the gated cost");

        std::printf("  [K1] mirror budget: %llu B/layer for K=1, %llu B total K=2, "
                    "gate-less = 2/3 of SwiGLU\n",
                    static_cast<unsigned long long>(per_layer), static_cast<unsigned long long>(two));
    }

    // ------------------------------------------------------------------
    // K2: refusals. This is the most important block in the gate: an engine that
    // silently runs approximate arithmetic while claiming 0-byte determinism is
    // worse than one that has no GPU path at all.
    // ------------------------------------------------------------------
    {
        moksha::StaticArena arena;
        CHECK(arena.init(64u << 20), "arena init failed");
        const moksha::ModelHParams hp = moe_hparams(4, 256, 256, 8);

        moksha::VulkanExpertConfig cfg{};
        cfg.hot_experts_per_layer = 2;
        cfg.approx_allowed        = false; // <-- the dangerous setting

        moksha::VulkanExpertAffinity aff;
        CHECK(!aff.init(hp, cfg, nullptr, arena),
              "approximate GPU path was enabled without explicit opt-in");
        CHECK(!aff.enabled(), "affinity reports enabled after refusing to initialise");
        CHECK(aff.stats().mirror_bytes == 0, "refused init still consumed mirror bytes");

        // Feature off entirely must succeed and do nothing.
        moksha::VulkanExpertConfig off{};
        moksha::VulkanExpertAffinity aff_off;
        CHECK(aff_off.init(hp, off, nullptr, arena), "feature-off init must succeed");
        CHECK(!aff_off.enabled(), "feature-off init reported enabled");
        CHECK(!aff_off.device_ready(), "feature-off reported a usable device path");

        // Dense models are not an error, just not applicable.
        moksha::ModelHParams dense = hp;
        dense.n_experts            = 0;
        moksha::VulkanExpertAffinity aff_dense;
        CHECK(aff_dense.init(dense, cfg, nullptr, arena), "dense model init must succeed");
        CHECK(!aff_dense.enabled(), "dense model must not enable expert mirroring");

        std::printf("  [K2] refusals: approx-without-opt-in rejected, feature-off is a no-op, "
                    "dense models are not applicable\n");
    }

    // ------------------------------------------------------------------
    // K3: arena exhaustion -> clean disable, never a partial enable.
    // ------------------------------------------------------------------
    {
        moksha::StaticArena tiny;
        CHECK(tiny.init(1024u * 1024u), "tiny arena init failed");
        const moksha::ModelHParams hp = moe_hparams(8, 512, 512, 16);

        moksha::VulkanExpertConfig cfg{};
        cfg.hot_experts_per_layer = 8; // 8 layers x 8 experts x ~3 MiB each: far too big
        cfg.approx_allowed        = true;

        moksha::VulkanExpertAffinity aff;
        const bool ok = aff.init(hp, cfg, nullptr, tiny);
        CHECK(!ok, "mirror allocation succeeded in a 1 MiB arena");
        CHECK(!aff.enabled(), "arena exhaustion left the feature half-enabled");
        CHECK(aff.stats().mirror_bytes == 0, "failed init left a stale mirror byte count");
        aff.shutdown();
        CHECK(!aff.enabled(), "shutdown did not clear enabled state");
        std::printf("  [K3] arena exhaustion -> clean disable (no partial enable, no stale stats)\n");
    }

    // ------------------------------------------------------------------
    // K4: heat-ranked hot set with hysteresis and refresh cadence.
    // ------------------------------------------------------------------
    {
        moksha::StaticArena arena;
        CHECK(arena.init(128u << 20), "arena init failed");
        const moksha::ModelHParams hp = moe_hparams(2, 256, 256, 16);

        moksha::ExpertPolicyConfig pc{};
        pc.enable_temporal  = true;
        pc.enable_balancing = true;
        moksha::ExpertPolicy policy;
        CHECK(policy.init(hp.n_layers, hp.n_experts, pc, arena), "policy init failed");

        moksha::VulkanExpertConfig cfg{};
        cfg.hot_experts_per_layer = 2;
        cfg.approx_allowed        = true;
        cfg.refresh_interval      = 1; // every tick, so the test is deterministic
        cfg.promote_margin        = 1.25f;

        moksha::VulkanExpertAffinity aff;
        CHECK(aff.init(hp, cfg, nullptr, arena), "affinity init failed");
        CHECK(aff.enabled(), "affinity did not enable");

        // Make experts 5 and 9 dramatically hotter than everything else on layer 0.
        for (uint32_t t = 1; t <= 64; ++t) {
            (void)policy.observe(0, 5, 0.8f, t);
            (void)policy.observe(0, 9, 0.6f, t);
            (void)policy.observe(0, 1, 0.01f, t);
        }
        for (uint32_t t = 1; t <= 8; ++t) aff.refresh_hot_set(policy, t);

        CHECK(aff.find_mirror(0, 5) != nullptr, "hottest expert was not promoted to the hot set");
        CHECK(aff.find_mirror(0, 9) != nullptr, "second-hottest expert was not promoted");
        CHECK(aff.find_mirror(0, 1) == nullptr, "cold expert was promoted into the hot set");
        CHECK(aff.stats().promotions >= 2, "promotion counter did not move");
        CHECK(aff.stats().mirrored_experts >= 2, "mirrored expert count did not move");

        // Hysteresis: a newcomer that merely ties the incumbent must NOT take a slot.
        const uint64_t promotions_before = aff.stats().promotions;
        for (uint32_t t = 9; t <= 16; ++t) {
            (void)policy.observe(0, 12, 0.62f, t); // ~ ties expert 9's heat
            aff.refresh_hot_set(policy, t);
        }
        CHECK(aff.find_mirror(0, 5) != nullptr, "the hottest expert lost its mirror slot to a tie");
        CHECK(aff.stats().promotions == promotions_before,
              "hysteresis did not hold: a tying expert displaced an incumbent");
        std::printf("  [K4] hot set: experts 5 & 9 mirrored, cold expert 1 rejected, "
                    "promotions=%llu unchanged across a tying candidate (hysteresis held)\n",
                    static_cast<unsigned long long>(aff.stats().promotions));

        // A marginally hotter newcomer DOES displace the coldest incumbent.
        for (uint32_t t = 17; t <= 96; ++t) {
            (void)policy.observe(0, 12, 0.99f, t);
            aff.refresh_hot_set(policy, t);
        }
        CHECK(aff.find_mirror(0, 12) != nullptr,
              "a clearly hotter expert did not displace the coldest incumbent");
        CHECK(aff.stats().demotions > 0, "displacement did not record a demotion");
        std::printf("  [K4] displacement: expert 12 (hotter) promoted, demotions=%llu\n",
                    static_cast<unsigned long long>(aff.stats().demotions));
    }

    // ------------------------------------------------------------------
    // K5: the COPE crossover gate. One token must never go to the device; a real
    // prefill sweep may. And with no device, nothing may claim to be dispatched.
    // ------------------------------------------------------------------
    {
        moksha::StaticArena arena;
        CHECK(arena.init(128u << 20), "arena init failed");
        const moksha::ModelHParams hp = moe_hparams(2, 256, 256, 16);

        moksha::ExpertPolicyConfig pc{};
        moksha::ExpertPolicy policy;
        CHECK(policy.init(hp.n_layers, hp.n_experts, pc, arena), "policy init failed");

        moksha::VulkanExpertConfig cfg{};
        cfg.hot_experts_per_layer = 1;
        cfg.approx_allowed        = true;
        cfg.min_batch_tokens      = 8;
        cfg.refresh_interval      = 1;

        moksha::VulkanExpertAffinity aff;
        CHECK(aff.init(hp, cfg, nullptr, arena), "affinity init failed");
        for (uint32_t t = 1; t <= 16; ++t) (void)policy.observe(0, 3, 0.9f, t);
        aff.refresh_hot_set(policy, 16);
        CHECK(aff.find_mirror(0, 3) != nullptr, "expert 3 was not mirrored");

        CHECK(!aff.should_dispatch(0, 3, 1), "single-token decode must stay on the CPU");
        CHECK(!aff.should_dispatch(0, 3, 7), "batch below the crossover must stay on the CPU");
        // Even above the crossover, no device means no dispatch.
        CHECK(!aff.should_dispatch(0, 3, 64), "dispatch claimed without a usable device");
        CHECK(!aff.device_ready(), "device_ready reported true without a Vulkan context");
        CHECK(!aff.should_dispatch(0, 4, 64), "a non-mirrored expert was eligible for dispatch");
        std::printf("  [K5] COPE: B=1 and B=7 stay on CPU, B=64 blocked by device_ready=false "
                    "(no ICD in this environment)\n");
    }

    // ------------------------------------------------------------------
    // K6: the CPU reference oracle. The device path must eventually reproduce
    // this exactly (in approx mode). Verified here against an independently
    // computed naive reference so the oracle itself is not trusted blindly.
    // ------------------------------------------------------------------
    {
        moksha::StaticArena arena;
        CHECK(arena.init(64u << 20), "arena init failed");
        const moksha::ModelHParams hp = moe_hparams(1, 32, 16, 4);

        moksha::VulkanExpertConfig cfg{};
        cfg.hot_experts_per_layer = 1;
        cfg.approx_allowed        = true;
        cfg.refresh_interval      = 1;

        moksha::VulkanExpertAffinity aff;
        CHECK(aff.init(hp, cfg, nullptr, arena), "affinity init failed");

        // Build a mirror region by hand: we are testing the oracle, not the
        // (still unbuilt) dequantize wiring.
        const uint32_t d_m = hp.d_model, n_ff = hp.n_ff_exp;
        std::vector<float> mirror(static_cast<size_t>(3) * d_m * n_ff);
        for (size_t i = 0; i < mirror.size(); ++i) {
            mirror[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.01f;
        }
        // x for two tokens
        const uint32_t toks[2] = {0, 1};
        const float    wts[2]  = {0.5f, 0.25f};
        std::vector<float> x(2 * d_m), y_ref(2 * d_m, 0.0f), y_got(2 * d_m, 0.0f);
        for (uint32_t i = 0; i < 2 * d_m; ++i) {
            x[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.05f;
        }

        // Independent naive reference (must not call into the class under test).
        const float* Wg = mirror.data();
        const float* Wu = mirror.data() + static_cast<size_t>(d_m) * n_ff;
        const float* Wd = mirror.data() + static_cast<size_t>(2) * d_m * n_ff;
        std::vector<float> mid(n_ff);
        for (uint32_t m = 0; m < 2; ++m) {
            for (uint32_t r = 0; r < n_ff; ++r) {
                double gu = 0.0, gg = 0.0;
                for (uint32_t k = 0; k < d_m; ++k) {
                    const double xv = x[static_cast<size_t>(toks[m]) * d_m + k];
                    gu += static_cast<double>(Wu[static_cast<size_t>(r) * d_m + k]) * xv;
                    gg += static_cast<double>(Wg[static_cast<size_t>(r) * d_m + k]) * xv;
                }
                const double silu = gg / (1.0 + std::exp(-gg));
                mid[r]           = static_cast<float>(gu * silu);
            }
            for (uint32_t a = 0; a < d_m; ++a) {
                double acc = 0.0;
                for (uint32_t r = 0; r < n_ff; ++r) {
                    acc += static_cast<double>(Wd[static_cast<size_t>(a) * n_ff + r]) * mid[r];
                }
                y_ref[static_cast<size_t>(toks[m]) * d_m + a] +=
                    static_cast<float>(static_cast<double>(wts[m]) * acc);
            }
        }

        // Run the real oracle through the public contract.
        moksha::ExpertMirror mir{};
        mir.layer     = 0;
        mir.expert_id = 0;
        mir.valid     = true;
        mir.mirrored  = true;
        mir.has_gate  = true;
        mir.d_model   = d_m;
        mir.n_ff      = n_ff;
        mir.gate_off  = 0;
        mir.up_off    = static_cast<size_t>(d_m) * n_ff * sizeof(float);
        mir.down_off  = static_cast<size_t>(2) * d_m * n_ff * sizeof(float);

        moksha::VulkanExpertAffinity::reference_expert_gemm(
            mir, reinterpret_cast<const uint8_t*>(mirror.data()), toks, wts, 2,
            x.data(), y_got.data(), mid.data());

        double max_abs = 0.0;
        double magnitude = 0.0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_abs   = std::max(max_abs, std::fabs(static_cast<double>(y_ref[i]) - y_got[i]));
            magnitude = std::max(magnitude, std::fabs(static_cast<double>(y_ref[i])));
        }
        CHECK(magnitude > 1e-6, "the oracle test is degenerate: reference output is all zero");
        CHECK(max_abs < 1e-5 * magnitude + 1e-7,
              "the CPU reference oracle disagrees with an independent naive reference");

        // ReLU^2 (gate-less) variant must take the 2-matrix path, not read garbage
        // where a gate matrix would have been.
        std::vector<float> y_relu(2 * d_m, 0.0f);
        moksha::ExpertMirror mir2 = mir;
        mir2.has_gate             = false;
        // gate-less: up occupies the first matrix
        mir2.up_off   = 0;
        mir2.down_off = static_cast<size_t>(d_m) * n_ff * sizeof(float);
        moksha::VulkanExpertAffinity::reference_expert_gemm(
            mir2, reinterpret_cast<const uint8_t*>(mirror.data()), toks, wts, 2,
            x.data(), y_relu.data(), mid.data());
        bool nonzero = false;
        for (float v : y_relu) nonzero = nonzero || (v != 0.0f);
        CHECK(nonzero, "gate-less (ReLU^2) oracle produced all zeros");

        std::printf("  [K6] CPU reference oracle vs independent naive reference: "
                    "max abs err %.3e (|y|max %.3e), ReLU^2 path non-degenerate\n",
                    max_abs, magnitude);
    }

    // ------------------------------------------------------------------
    // K7: the safety guarantee that matters today. A candidate-only slot (no
    // mirrored bytes yet) must return false and let the caller use the normal
    // quantized CPU path. Returning true would silently compute from a zeroed
    // mirror and corrupt every logit downstream.
    // ------------------------------------------------------------------
    {
        moksha::StaticArena arena;
        CHECK(arena.init(128u << 20), "arena init failed");
        const moksha::ModelHParams hp = moe_hparams(2, 256, 256, 16);

        moksha::ExpertPolicyConfig pc{};
        moksha::ExpertPolicy policy;
        CHECK(policy.init(hp.n_layers, hp.n_experts, pc, arena), "policy init failed");

        moksha::VulkanExpertConfig cfg{};
        cfg.hot_experts_per_layer = 1;
        cfg.approx_allowed        = true;
        cfg.refresh_interval      = 1;

        moksha::VulkanExpertAffinity aff;
        CHECK(aff.init(hp, cfg, nullptr, arena), "affinity init failed");
        for (uint32_t t = 1; t <= 16; ++t) (void)policy.observe(0, 7, 0.9f, t);
        aff.refresh_hot_set(policy, 16);
        CHECK(aff.find_mirror(0, 7) != nullptr, "expert 7 was not put in the hot set");

        const uint32_t toks[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        float          wts[8];
        for (uint32_t i = 0; i < 8; ++i) wts[i] = 0.125f;
        std::vector<float> x(8 * hp.d_model, 0.0f), y(8 * hp.d_model, 0.0f), mid(hp.n_ff_exp, 0.0f);

        const uint64_t fallbacks_before = aff.stats().cpu_fallbacks;
        const bool ran = aff.execute_expert_moe(0, 7, x.data(), hp, toks, wts, 8,
                                                x.data(), y.data(), mid.data());
        CHECK(!ran, "execute_expert_moe claimed to run a mirror with no mirrored bytes");
        CHECK(aff.stats().gpu_dispatches == 0, "a GPU dispatch was counted without a device");
        CHECK(aff.stats().cpu_fallbacks > fallbacks_before,
              "the CPU-fallback counter did not record the refusal");

        // And an expert that is not mirrored at all is also refused, cleanly.
        const bool ran2 = aff.execute_expert_moe(1, 999u, x.data(), hp, toks, wts, 8,
                                                 x.data(), y.data(), mid.data());
        CHECK(!ran2, "execute_expert_moe accepted an expert outside the hot set");

        std::printf("  [K7] safety: candidate-only mirror and non-mirrored expert both refused "
                    "(fallback=%llu, gpu_dispatches=%llu)\n",
                    static_cast<unsigned long long>(aff.stats().cpu_fallbacks),
                    static_cast<unsigned long long>(aff.stats().gpu_dispatches));
    }

    // ------------------------------------------------------------------
    // K9: the mirror dequantizer. THIS is the step that makes the GPU half
    // possible at all -- the Vulkan path can only see the imported host arena, and
    // GGUF expert tensors live outside it. So the numeric content of the mirror must
    // be verified, not merely that the call returns true.
    //
    // Strategy: build a real GGUF, index it, dequantize expert 0's three matrices
    // through the production path, then independently dequantize the same tensors
    // from the file with dequant_row and compare bit-for-bit. A mirror that is
    // stale, mis-strided, or transposed fails here without needing a GPU.
    // ------------------------------------------------------------------
    {
        const std::string kpath = moksha::test::temp_file_path("moksha_gateK_mirror.gguf");
        moksha::test::SynthModelSpec kspec{};
        kspec.arch             = "qwen3moe";
        kspec.n_layers         = 2;
        kspec.d_model          = 128;
        kspec.n_heads          = 4;
        kspec.n_kv_heads       = 2;
        kspec.n_ff             = 256;
        kspec.n_ff_exp         = 128;
        kspec.n_experts        = 8;
        kspec.n_experts_used   = 2;
        kspec.n_shared_experts = 1;
        kspec.weight_type      = moksha::GgmlType::Q4_K;
        kspec.expert_type      = moksha::GgmlType::Q4_0;
        CHECK(moksha::test::write_synthetic_model_gguf(kpath.c_str(), kspec), "write K9 GGUF failed");

        moksha::GgufReader rd;
        CHECK(rd.open(kpath.c_str(), true, false), "open K9 GGUF failed");

        moksha::ModelHParams khp{};
        CHECK(moksha::parse_model_hparams(rd, &khp), "parse K9 hparams failed");
        CHECK(khp.is_moe(), "K9 fixture is not MoE");

        moksha::StaticArena kres;
        CHECK(kres.init(256u << 20), "K9 engine arena init failed");
        moksha::ExpertIndex idx;
        CHECK(idx.init(rd, khp, kres), "ExpertIndex init failed");
        CHECK(idx.has_gate(), "K9 fixture should carry a gate matrix");

        moksha::StaticArena kaff;
        CHECK(kaff.init(256u << 20), "K9 affinity arena init failed");

        moksha::VulkanExpertConfig kcfg{};
        kcfg.hot_experts_per_layer = 2;
        kcfg.approx_allowed        = true;
        kcfg.refresh_interval      = 1;

        moksha::VulkanExpertAffinity k_aff;
        CHECK(k_aff.init(khp, kcfg, nullptr, kaff), "K9 affinity init failed");
        k_aff.set_kernels(&moksha::get_optimal_kernels());

        moksha::ExpertPolicyConfig kpc{};
        moksha::ExpertPolicy k_pol;
        CHECK(k_pol.init(khp.n_layers, khp.n_experts, kpc, kaff), "K9 policy init failed");
        // Put expert 0 in the hot set for layer 0.
        for (uint32_t t = 1; t <= 32; ++t) (void)k_pol.observe(0, 0, 0.95f, t);
        k_aff.refresh_hot_set(k_pol, 32);
        CHECK(k_aff.find_mirror(0, 0) != nullptr, "expert 0 was not admitted to the hot set");

        const void* gbase = rd.file().mapped_base;
        CHECK(gbase != nullptr, "K9 GGUF is not mmapped");

        const auto& ent = idx.entry(0, 0);
        CHECK(k_aff.mirror_expert(0, 0, ent, gbase), "mirror_expert() failed");

        const moksha::ExpertMirror* mir = k_aff.find_mirror(0, 0);
        CHECK(mir != nullptr && mir->mirrored, "mirror not published after dequantize");
        CHECK(k_aff.layer_has_mirror(0), "layer_has_mirror() false after mirroring");
        CHECK(k_aff.stats().mirror_refresh_bytes > 0, "mirror byte counter did not advance");

        // Independent dequantize of the same three tensors, straight from the file.
        const moksha::KernelTable& K = moksha::get_optimal_kernels();
        const uint32_t dm = khp.d_model;
        const uint32_t nf = khp.n_ff_exp;
        std::vector<float> ref_gate(static_cast<size_t>(nf) * dm);
        std::vector<float> ref_up(static_cast<size_t>(nf) * dm);
        std::vector<float> ref_down(static_cast<size_t>(dm) * nf);

        auto deq = [&](const moksha::ExpertSlice& sl, float* dst, uint32_t rows, uint32_t cols) {
            const uint8_t* src = static_cast<const uint8_t*>(gbase) + sl.aligned_off + sl.lead_pad;
            const size_t   rb  = moksha::ggml_row_bytes(sl.type, cols);
            for (uint32_t r = 0; r < rows; ++r) {
                K.dequant_row(sl.type, src + static_cast<size_t>(r) * rb,
                              dst + static_cast<size_t>(r) * cols, cols);
            }
        };
        deq(ent.slices[0], ref_gate.data(), nf, dm);
        deq(ent.slices[1], ref_up.data(), nf, dm);
        deq(ent.slices[2], ref_down.data(), dm, nf);

        // The mirror base is not exposed, so compare through the public oracle by
        // taking a byte view from the arena the affinity owns.
        // (mirror_buffer_base() is intentionally not public API; the oracle below is
        // the contract, and it reads the same bytes the device path would.)
        uint8_t* mbase = k_aff.debug_mirror_base();
        CHECK(mbase != nullptr, "mirror base unavailable");

        const float* got_gate = reinterpret_cast<const float*>(mbase + mir->gate_off);
        const float* got_up   = reinterpret_cast<const float*>(mbase + mir->up_off);
        const float* got_down = reinterpret_cast<const float*>(mbase + mir->down_off);

        CHECK(std::memcmp(got_gate, ref_gate.data(), ref_gate.size() * sizeof(float)) == 0,
              "mirrored gate matrix differs from the file's dequantized values");
        CHECK(std::memcmp(got_up, ref_up.data(), ref_up.size() * sizeof(float)) == 0,
              "mirrored up matrix differs from the file's dequantized values");
        CHECK(std::memcmp(got_down, ref_down.data(), ref_down.size() * sizeof(float)) == 0,
              "mirrored down matrix differs from the file's dequantized values");

        // Offsets must satisfy the 256 B storage-buffer alignment the shader needs.
        CHECK(mir->gate_off % 256u == 0 && mir->up_off % 256u == 0 && mir->down_off % 256u == 0,
              "mirror offsets are not 256-byte aligned (minStorageBufferOffsetAlignment)");

        std::printf("  [K9] mirror == independent dequantize for gate/up/down "
                    "(%u x %u, Q4_0), offsets %zu/%zu/%zu B, %llu B copied\n",
                    nf, dm, mir->gate_off, mir->up_off, mir->down_off,
                    static_cast<unsigned long long>(k_aff.stats().mirror_refresh_bytes));

        // An expert that is NOT in the hot set must be refused, not silently mirrored.
        CHECK(!k_aff.mirror_expert(0, 7, idx.entry(0, 7), gbase),
              "mirror_expert() accepted an expert outside the hot set");

        k_aff.shutdown();
        rd.close();
        (void)std::remove(kpath.c_str());
    }

    // ------------------------------------------------------------------
    // K8: end-to-end. The flag must exist and must be byte-neutral when off.
    // The engine has no Vulkan device here, so this proves the wiring cannot
    // change results -- the property that lets this ship before 3.3 is done.
    // ------------------------------------------------------------------
    {
        const std::string path = moksha::test::temp_file_path("moksha_gateK_moe.gguf");
        moksha::test::SynthModelSpec spec{};
        spec.arch             = "qwen3moe";
        spec.n_layers         = 4;
        spec.d_model          = 256;
        spec.n_heads          = 4;
        spec.n_kv_heads       = 2;
        spec.n_ff             = 256;
        spec.n_ff_exp         = 256;
        spec.n_experts        = 8;
        spec.n_experts_used   = 2;
        spec.n_shared_experts = 1;
        spec.weight_type      = moksha::GgmlType::Q4_K;
        spec.expert_type      = moksha::GgmlType::Q4_0;
        CHECK(moksha::test::write_synthetic_model_gguf(path.c_str(), spec), "write Gate K GGUF failed");

        const int32_t prompt[9] = {1, 20, 35, 48, 61, 20, 35, 48, 61};

        auto run = [&](bool vulkan, std::vector<float>& logits, std::vector<uint8_t>& routes) -> bool {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime          = MOKSHA_IO_PAGED_ASYNC;
            cfg.expert_slot_fraction = 0.5f;
            cfg.expert_policy_mask = 0x7u;
            cfg.enable_vulkan_uma  = vulkan;
            moksha_context_t* ctx  = nullptr;
            if (moksha_open(path.c_str(), &cfg, &ctx) != MOKSHA_OK) return false;
            logits.resize(spec.n_vocab);
            if (moksha_prefill(ctx, prompt, 9, logits.data()) != MOKSHA_OK) {
                moksha_close(ctx);
                return false;
            }
            const size_t n = moksha_export_route_trace(ctx, nullptr, 0);
            routes.resize(n);
            (void)moksha_export_route_trace(ctx, routes.data(), n);
            moksha_close(ctx);
            return true;
        };

        std::vector<float> l_cpu, l_vk;
        std::vector<uint8_t> r_cpu, r_vk;
        CHECK(run(false, l_cpu, r_cpu), "CPU-only run failed");
        CHECK(run(true, l_vk, r_vk), "Vulkan-probe run failed");
        CHECK(l_cpu.size() == l_vk.size() && !l_cpu.empty(), "logit vectors differ in size");
        CHECK(std::memcmp(l_cpu.data(), l_vk.data(), l_cpu.size() * sizeof(float)) == 0,
              "enabling the Vulkan probe changed the logits without a device");
        CHECK(r_cpu == r_vk, "enabling the Vulkan probe changed the expert route");
        std::printf("  [K8] --vulkan-uma on/off on a device-less host: 0-byte logit and route diff "
                    "(%zu routed bytes)\n", r_cpu.size());
    }

    // ------------------------------------------------------------------
    // [K10] Expert FFN geometry contract (ne[] validated before dequant).
    //
    // dequantize_expert_into_mirror assumes gate/up are [n_ff][d_model] and down
    // is [d_model][n_ff]. That assumption used to be unvalidated: a transposing
    // arch would have silently produced garbage. ExpertIndex::init now checks
    // rows=ne[1]/cols=ne[0] (and the implied byte length) for every slice and
    // rejects the checkpoint. This block proves the contract holds on a correct
    // fixture and that both a transposed and a ragged tensor are refused.
    // ------------------------------------------------------------------
    {
        const std::string kpath = moksha::test::temp_file_path("moksha_gateK_geometry.gguf");
        moksha::test::SynthModelSpec kspec{};
        kspec.arch           = "qwen3moe";
        kspec.n_layers       = 2;
        kspec.d_model        = 128;
        kspec.n_heads        = 4;
        kspec.n_kv_heads     = 2;
        kspec.n_ff           = 256;
        kspec.n_ff_exp       = 192;   // deliberately != d_model so a transpose is detectable
        kspec.n_experts      = 4;
        kspec.n_experts_used = 2;
        kspec.weight_type    = moksha::GgmlType::Q4_K;
        kspec.expert_type    = moksha::GgmlType::Q4_0;
        CHECK(moksha::test::write_synthetic_model_gguf(kpath.c_str(), kspec), "write K10 GGUF failed");

        moksha::GgufReader rd;
        CHECK(rd.open(kpath.c_str(), true, false), "open K10 GGUF failed");
        moksha::ModelHParams khp{};
        CHECK(moksha::parse_model_hparams(rd, &khp), "parse K10 hparams failed");
        CHECK(khp.is_moe(), "K10 fixture is not MoE");

        // (a) Correct geometry is accepted, and the convention is the one the
        //     dequantizer assumes: up is [n_ff][d_model] => rows=n_ff, cols=d_model;
        //     down is [d_model][n_ff] => rows=d_model, cols=n_ff.
        {
            moksha::StaticArena res;
            CHECK(res.init(256u << 20), "K10 arena init failed");
            moksha::ExpertIndex idx;
            CHECK(idx.init(rd, khp, res), "K10 correct-geometry fixture was rejected");
            const moksha::ExpertEntry& e = idx.entry(0, 0);
            CHECK(e.slices[1].rows == khp.n_ff_exp && e.slices[1].cols == khp.d_model,
                  "K10: up is not [n_ff][d_model]");
            CHECK(e.slices[2].rows == khp.d_model && e.slices[2].cols == khp.n_ff_exp,
                  "K10: down is not [d_model][n_ff]");
            std::printf("  [K10] geometry contract holds: up=[%u][%u] down=[%u][%u] (n_ff=%u d_model=%u)\n",
                        e.slices[1].rows, e.slices[1].cols, e.slices[2].rows, e.slices[2].cols,
                        khp.n_ff_exp, khp.d_model);
        }

        // (b) A transposed expert tensor must be refused, not silently misread.
        {
            moksha::test::SynthModelSpec tspec = kspec;
            tspec.transpose_expert_tensors = true;   // up/down emitted as [d_model][n_ff]
            const std::string tpath = moksha::test::temp_file_path("moksha_gateK_transposed.gguf");
            CHECK(moksha::test::write_synthetic_model_gguf(tpath.c_str(), tspec),
                  "write K10 transposed GGUF failed");
            moksha::GgufReader trd;
            CHECK(trd.open(tpath.c_str(), true, false), "open K10 transposed GGUF failed");
            moksha::ModelHParams thp{};
            CHECK(moksha::parse_model_hparams(trd, &thp), "parse K10 transposed hparams failed");
            moksha::StaticArena tres;
            CHECK(tres.init(256u << 20), "K10 transposed arena init failed");
            moksha::ExpertIndex tidx;
            const bool accepted = tidx.init(trd, thp, tres);
            CHECK(!accepted, "K10: a transposed expert tensor was accepted");
            std::printf("  [K10] transposed expert tensor refused by the geometry contract\n");
        }

        // (c) A ragged (geometry/byte-length disagreeing) tensor must be refused.
        //     Emulate by lying about n_ff_exp in the hparams the index is built with.
        {
            moksha::ModelHParams rhp = khp;
            rhp.n_ff_exp = khp.n_ff_exp * 2;   // declares geometry the bytes cannot satisfy
            moksha::StaticArena rres;
            CHECK(rres.init(256u << 20), "K10 ragged arena init failed");
            moksha::ExpertIndex ridx;
            const bool accepted = ridx.init(rd, rhp, rres);
            CHECK(!accepted, "K10: a ragged expert tensor was accepted");
            std::printf("  [K10] ragged expert tensor refused by the geometry contract\n");
        }
    }

    std::printf("=== ALL GATE K VULKAN-EXPERT-AFFINITY TESTS PASSED ===\n");
    std::printf("NOTE: the device dispatch is MOKSHA_TODO_VULKAN_EXPERT -- see "
                "docs/VULKAN_EXPERT_AFFINITY_TODO.md\n");
    return 0;
}
