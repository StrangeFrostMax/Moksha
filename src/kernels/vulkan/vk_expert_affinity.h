#ifndef MOKSHA_KERNELS_VULKAN_VK_EXPERT_AFFINITY_H
#define MOKSHA_KERNELS_VULKAN_VK_EXPERT_AFFINITY_H

#include "src/core/types.h"
#include "src/kernels/vulkan/vk_loader.h"
#include "src/moe/logical_cache.h"

#include <cstddef>
#include <cstdint>

namespace moksha {

// Forward declarations. Two rules, both learned from CI failures:
//   1. the class-key MUST match the definition exactly -- clang diagnoses a
//      mismatch (-Wmismatched-tags) as an error under -Werror on Android NDK;
//   2. they MUST live inside `namespace moksha`, or every method below silently
//      refers to ::ExpertPolicy and fails to match its definition.
struct ExpertEntry;   // struct in src/moe/expert_index.h
class  ExpertPolicy;  // class  in src/moe/expert_policy.h
class  StaticArena;   // class  in src/core/arena.h

// ============================================================================
// ============================================================================
//   GPU HALF OF ACTIVATION-AWARE EXPERT BALANCING
//
//   >>> STATUS: **TODO / NOT VALIDATED ON A REAL VULKAN DEVICE.** <<<
//   >>> Search for the tag  MOKSHA_TODO_VULKAN_EXPERT  to find every          <<<
//   >>> incomplete or unverified piece of this file. See the checklist in      <<<
//   >>> docs/VULKAN_EXPERT_AFFINITY_TODO.md before claiming this works.        <<<
//
//   What this is
//   ------------
//   v1.6.0 shipped the CPU half of activation-aware balancing: per-layer
//   activation heat drives which expert *stays resident* and which slot is
//   evicted (src/moe/expert_policy.*). The GPU half is the other direction --
//   deciding which *device* executes a hot expert's GEMM.
//
//   The honest design, given this engine's constraints:
//
//     * The Vulkan path can only reach weights inside the imported host arena
//       (VK_EXT_external_memory_host imports ONE contiguous range). Quantized
//       expert weights in a GGUF mapping are NOT in that arena, and the existing
//       SPIR-V shader (kMokshaSpirvUmaGemm) only computes F32 x F32.
//
//     * Therefore a GPU-routed expert must first be dequantized into an
//       arena-resident F32 mirror. That is a real memory cost, and it is why
//       --vulkan-experts defaults to 0 and must be explicitly sized.
//
//     * A F32 mirror is NOT bit-identical to the quantized CPU path (dequant ->
//       F32 GEMM differs in the last ULP from quantized integer dot products).
//       So the GPU half is routed through an explicit "approximate" mode
//       (--vulkan-experts-approx) that also implies a *separate* route digest.
//       The exact-path guarantee that gates B and J enforce is never weakened:
//       with approx off, this module refuses to run.
//
//   Memory budget (per MoE layer):
//       mirror_bytes = budget * 3 matrices * K * n_ff_exp * d_model * 4
//   With --vulkan-experts 0 (the default) this module allocates nothing.
//
//   Hot set selection
//   -----------------
//   Reuses ExpertPolicy's activation heat, which is already an EMA of the router
//   mass each expert receives. The top-K by heat become the GPU candidate set;
//   everything else stays on the CPU exactly as it does today. This is precisely
//   the "activation-aware CPU/GPU expert balancing" idea: the device split
//   follows the activation distribution rather than a static round-robin.
//
//   What is already implemented and testable WITHOUT a GPU
//   -----------------------------------------------------
//     * heat-ranked hot-set selection + hysteresis (promote/demote thresholds)
//     * mirror layout math and the arena budget check
//     * batch-vs-single crossover decision (COPE-style)
//     * the dequantize-a-slice-to-F32-mirror step itself
//     * a deterministic CPU reference implementation of the routed GEMM, so the
//       *routing decision* can be compared bit-for-bit against the GPU path the
//       moment a device is available
//     * a forced-CPU fallback whenever anything is missing (never a crash)
//
//   What genuinely CANNOT be finished here (no ICD in this sandbox)
//   --------------------------------------------------------------
//     * vkCmdDispatch of the expert mirror GEMM: written against the existing
//       zero-SDK function-pointer pattern, but NEVER EXECUTED. Tagged
//       MOKSHA_TODO_VULKAN_EXPERT.
//     * The mirror needs its own descriptor set + storage range past the existing
//       128 MiB spec floor check in vk_uma_ctx.cpp -> needs a second buffer or a
//       bump of the range validation.
//     * Real-hardware accuracy/timing is unknown. Any number in the docs about
//       this path would be fabricated until someone runs it on UMA silicon.
// ============================================================================
// ============================================================================

struct VulkanExpertConfig {
    // >0 enables the GPU half. This many experts PER LAYER get an arena-resident
    // F32 mirror and become eligible for UMA offload. 0 = feature off (v1.6.0
    // behaviour, byte-identical).
    uint32_t hot_experts_per_layer = 0;

    // Approximate mode. Dequantizing to F32 and running an F32 GEMM is *not*
    // bit-identical to the quantized integer path, so this must be opted into
    // explicitly and is refused otherwise. Callers must also expose a distinct
    // route digest / telemetry flag so a run can never be mistaken for an exact one.
    bool approx_allowed = false;

    // COPE-style crossover: below this many tokens the CPU SIMD path wins even
    // for mirrored experts (dispatch + barrier latency dominates a single token).
    uint32_t min_batch_tokens = 8;

    // Mirror refresh cadence in decode steps. Re-ranking every token would spend
    // more time copying weights than it saves on dispatch.
    uint32_t refresh_interval = 64;

    // Hysteresis: a candidate must beat the incumbent's heat by this ratio before
    // it takes a mirror slot. Stops the hot set thrashing between near-equal experts
    // (each swap costs a full dequantize of the layer).
    float promote_margin = 1.25f;

    bool enabled() const noexcept { return hot_experts_per_layer > 0; }
};

struct VulkanExpertStats {
    uint32_t mirrored_experts      = 0; // total mirror slots in use across layers
    uint64_t mirror_bytes          = 0; // arena bytes consumed by the mirrors
    uint64_t gpu_dispatches        = 0; // expert GEMMs actually issued to the device
    uint64_t cpu_fallbacks         = 0; // routed-to-GPU but executed on CPU (no device/crossover)
    uint64_t promotions            = 0; // hot-set promotions (with hysteresis)
    uint64_t demotions             = 0;
    uint64_t mirror_refresh_bytes  = 0; // bytes dequantized into mirrors
    uint64_t approx_gemm_calls     = 0; // CPU reference calls done in approximate mode
};

// One expert's arena-resident F32 mirror.
//
// `valid` and `mirrored` are deliberately SEPARATE: a hot-set *candidate* knows
// which expert it wants but has no bytes yet, and confusing the two is how a
// zeroed mirror gets multiplied into real logits.
struct ExpertMirror {
    uint32_t layer      = 0xFFFFFFFFu;
    uint32_t expert_id  = 0xFFFFFFFFu;
    bool     valid      = false; // slot holds this expert in the hot set
    bool     mirrored   = false; // dequantized bytes are present and usable
    bool     has_gate   = false; // false for gate-less MoE (ReLU^2); gate_off is then unused
    uint32_t heat_q16   = 0;
    // Byte offsets INSIDE the mirrored region of the imported host arena.
    size_t   gate_off   = 0;
    size_t   up_off     = 0;
    size_t   down_off   = 0;
    uint32_t n_ff       = 0;
    uint32_t d_model    = 0;
};

class VulkanExpertAffinity {
public:
    VulkanExpertAffinity() noexcept = default;
    ~VulkanExpertAffinity() noexcept { shutdown(); }

    VulkanExpertAffinity(const VulkanExpertAffinity&) = delete;
    VulkanExpertAffinity& operator=(const VulkanExpertAffinity&) = delete;

    // Validates the configuration against the model geometry, computes the mirror
    // budget and refuses (returns false, leaves the feature off) when the arena
    // cannot hold it. Never partially enables:
    bool init(const ModelHParams& hp, const VulkanExpertConfig& cfg, VulkanUmaContext* vk,
              StaticArena& arena) noexcept;
    void shutdown() noexcept;

    bool enabled() const noexcept { return enabled_; }
    bool approx_mode() const noexcept { return cfg_.approx_allowed; }
    const VulkanExpertStats& stats() const noexcept { return stats_; }
    const VulkanExpertConfig& config() const noexcept { return cfg_; }

    // Total arena bytes this feature would need for the requested budget. Exposed
    // so `--plan` can report it BEFORE open() and so a user can size the budget.
    static uint64_t plan_mirror_bytes(const ModelHParams& hp, uint32_t hot_experts_per_layer,
                                      uint32_t* out_per_layer_bytes = nullptr) noexcept;

    // True when the device path is genuinely usable (device + pipeline + mirror
    // arena all present). Everything gracefully falls back to CPU when false.
    bool device_ready() const noexcept;

    // Re-rank the per-layer hot set from the policy's activation heat and
    // dequantize any newly promoted experts into their mirrors. Called on the
    // refresh cadence; safe to call at any time (no-op when disabled).
    void refresh_hot_set(const ExpertPolicy& policy, uint32_t tick) noexcept;

    // Is (layer, expert) currently mirrored, i.e. eligible for the device path?
    const ExpertMirror* find_mirror(uint32_t layer, uint32_t expert_id) const noexcept;

    // COPE decision: given the number of tokens sharing this expert in a prefill
    // sweep, should this expert's GEMM go to the device?
    bool should_dispatch(uint32_t layer, uint32_t expert_id, uint32_t matched_tokens) const noexcept;

    // THE ORACLE. Deterministic F32 CPU reference for the routed expert GEMM, over
    // a caller-supplied mirror. Public because it is a contract, not an
    // implementation detail: whenever the device branch (3.3) is finally enabled,
    // its output MUST be compared against this on the same mirror, and the max
    // absolute error reported in the gate. Nothing else is allowed to be the
    // definition of "correct" for the approximate path.
    //
    //   up   = W_up   @ x            [n_ff][d_model] row-major
    //   gate = W_gate @ x            (skipped when mir.gate_off == 0: ReLU^2 MoE)
    //   mid  = silu(gate) * up       (or max(0,up)^2 when gate is absent)
    //   y[t] += weight * (W_down @ mid)   [d_model][n_ff] row-major
    static void reference_expert_gemm(const ExpertMirror& mir, const uint8_t* mirror_base,
                                      const uint32_t* matched_tokens,
                                      const float* matched_weights, uint32_t n_matched,
                                      const float* x_batch, float* y_accum_batch,
                                      float* scratch_mid) noexcept;

    // Accumulate y[t] += weight * down(silu(gate(x_t) * up(x_t))) for one expert
    // over its matched tokens. Returns false when the caller must use the normal
    // CPU path instead (not mirrored / not dispatched / no device).
    //
    // MOKSHA_TODO_VULKAN_EXPERT: the device branch here is WRITTEN BUT UNEXECUTED.
    // It must be validated on UMA hardware and its outputs compared against the
    // CPU reference in approx mode before this returns true on a real device.
    bool execute_expert_moe(uint32_t layer, uint32_t expert_id, const float* mirror_base,
                            const ModelHParams& hp,
                            const uint32_t* matched_tokens, const float* matched_weights,
                            uint32_t n_matched,
                            const float* x_norm_batch, float* y_accum_batch,
                            float* scratch_mid) noexcept;

private:
    bool dequantize_expert_into_mirror(uint32_t layer, uint32_t expert_id,
                                       const ExpertEntry& ent, const void* gguf_base,
                                       ExpertMirror& out) noexcept;

    VulkanExpertConfig   cfg_{};
    VulkanUmaContext*    vk_       = nullptr;
    bool                 enabled_  = false;
    ModelHParams         hp_{};
    ExpertMirror*        mirrors_  = nullptr; // [n_layers * hot_per_layer]
    uint8_t*             mirror_buf_ = nullptr;
    size_t               mirror_region_bytes_ = 0;
    size_t               per_expert_bytes_    = 0;
    uint32_t             next_refresh_tick_   = 0;
    VulkanExpertStats    stats_{};
};

} // namespace moksha

#endif // MOKSHA_KERNELS_VULKAN_VK_EXPERT_AFFINITY_H
