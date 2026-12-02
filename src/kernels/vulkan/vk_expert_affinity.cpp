// ============================================================================
// GPU half of activation-aware expert balancing.
//
// >>> STATUS: PARTIALLY IMPLEMENTED. The decision layer, the mirror layout and
// >>> the dequantize step are complete and unit-tested (Gate K). The Vulkan
// >>> dispatch branch is written against the existing zero-SDK function-pointer
// >>> pattern but HAS NEVER BEEN EXECUTED, because this project's CI and the
// >>> development sandbox have no Vulkan ICD.
// >>>
// >>> Every incomplete or unverified piece is tagged  MOKSHA_TODO_VULKAN_EXPERT
// >>> ... grep for it. Checklist: docs/VULKAN_EXPERT_AFFINITY_TODO.md
// ============================================================================
#include "src/kernels/vulkan/vk_expert_affinity.h"

#include "src/core/arena.h"
#include "src/kernels/dispatch.h"
#include "src/kernels/dispatch.h"
#include "src/moe/expert_index.h"
#include "src/moe/expert_policy.h"

#include <cstring>

namespace moksha {

namespace {

// The existing UMA GEMM shader binds three storage buffers and pushes {M,N,K}.
// An expert layer needs two of those dispatches (gate/up is fused on the CPU, so
// on the device we do up = W_up * x and gate = W_gate * x separately, then a small
// elementwise SiLU*mul kernel, then down = W_down * mid).
//
// MOKSHA_TODO_VULKAN_EXPERT: the elementwise gate/up activation is NOT yet a
// shader. Options for whoever picks this up:
//   (a) add a second pre-assembled SPIR-V module for elementwise silu(g)*u,
//   (b) run the activation on the CPU between two device dispatches (simplest,
//       costs a readback of 2 * n_ff floats per expert per token batch), or
//   (c) fall back to the CPU fused_gate_up kernel and only offload `down`, which
//       is where the arithmetic intensity actually is for small d_model.
// (c) is the recommended first step: it needs no new shader and no readback.

// VkPhysicalDeviceLimits.minStorageBufferOffsetAlignment floor.
constexpr size_t kAlignBytes = 256;

inline size_t align_to(size_t v, size_t a) noexcept { return (v + (a - 1)) & ~(a - 1); }

} // namespace

// F32 CPU reference for one expert GEMM batch. Deliberately simple and
// deterministic: this is the oracle the device path must match in approx mode.
void VulkanExpertAffinity::reference_expert_gemm(const ExpertMirror& mir, const uint8_t* base,
                                                 const uint32_t* toks, const float* wts,
                                                 uint32_t n_matched, const float* x_batch,
                                                 float* y_batch, float* mid) noexcept {
    const uint32_t d_m  = mir.d_model;
    const uint32_t n_ff = mir.n_ff;
    const float*   Wg   = mir.has_gate ? reinterpret_cast<const float*>(base + mir.gate_off) : nullptr;
    const float*   Wu   = reinterpret_cast<const float*>(base + mir.up_off);
    const float*   Wd   = reinterpret_cast<const float*>(base + mir.down_off);

    for (uint32_t m = 0; m < n_matched; ++m) {
        const uint32_t t     = toks[m];
        const float*   x     = x_batch + static_cast<size_t>(t) * d_m;
        float*         accum = y_batch + static_cast<size_t>(t) * d_m;

        // up = W_up @ x  (row-major [n_ff][d_model]); gate likewise when present.
        for (uint32_t r = 0; r < n_ff; ++r) {
            const float* wr = Wu + static_cast<size_t>(r) * d_m;
            float        acc = 0.0f;
            for (uint32_t k = 0; k < d_m; ++k) acc += wr[k] * x[k];
            float v = acc;
            if (Wg) {
                const float* gr = Wg + static_cast<size_t>(r) * d_m;
                float        g  = 0.0f;
                for (uint32_t k = 0; k < d_m; ++k) g += gr[k] * x[k];
                // SwiGLU
                const float silu = g / (1.0f + __builtin_expf(-g));
                v *= silu;
            } else {
                // Gate-less (ReLU^2) MoE families
                v = (v > 0.0f) ? (v * v) : 0.0f;
            }
            mid[r] = v;
        }

        // down[a] = sum_r W_down[a][r] * mid[r]
        for (uint32_t a = 0; a < d_m; ++a) {
            const float* wd = Wd + static_cast<size_t>(a) * n_ff;
            float        acc = 0.0f;
            for (uint32_t r = 0; r < n_ff; ++r) acc += wd[r] * mid[r];
            accum[a] += wts[m] * acc;
        }
    }
}

uint64_t VulkanExpertAffinity::plan_mirror_bytes(const ModelHParams& hp,
                                                 uint32_t hot_experts_per_layer,
                                                 uint32_t* out_per_layer_bytes) noexcept {
    if (hot_experts_per_layer == 0 || !hp.is_moe() || hp.d_model == 0 || hp.n_ff_exp == 0) {
        if (out_per_layer_bytes) *out_per_layer_bytes = 0;
        return 0;
    }
    const bool has_gate = !(hp.act_kind == ActKind::RELU2);
    const uint64_t mats = has_gate ? 3u : 2u;
    const uint64_t per_expert =
        mats * static_cast<uint64_t>(hp.d_model) * static_cast<uint64_t>(hp.n_ff_exp) * 4u;
    const uint64_t per_layer = align_to(static_cast<size_t>(per_expert), kAlignBytes) * hot_experts_per_layer;
    if (out_per_layer_bytes) {
        *out_per_layer_bytes = static_cast<uint32_t>(per_layer > 0xFFFFFFFFULL ? 0xFFFFFFFFULL
                                                                               : per_layer);
    }
    return per_layer * static_cast<uint64_t>(hp.n_layers);
}

bool VulkanExpertAffinity::init(const ModelHParams& hp, const VulkanExpertConfig& cfg,
                               VulkanUmaContext* vk, StaticArena& arena) noexcept {
    shutdown();
    cfg_  = cfg;
    hp_   = hp;
    vk_   = vk;

    if (!cfg_.enabled()) return true; // feature off is a success, not a failure
    if (!hp.is_moe()) return true;

    if (!cfg_.approx_allowed) {
        // Refusing is the correct behaviour: silently running an approximate GEMM
        // would break the 0-byte determinism guarantee that Gates B and J enforce.
        // The caller is expected to require an explicit --vulkan-experts-approx.
        return false;
    }

    const uint32_t hot = cfg_.hot_experts_per_layer;
    const bool has_gate = !(hp.act_kind == ActKind::RELU2);
    const uint64_t mats = has_gate ? 3u : 2u;
    per_expert_bytes_ =
        align_to(static_cast<size_t>(mats * static_cast<uint64_t>(hp.d_model) * hp.n_ff_exp * 4u),
                 kAlignBytes);
    mirror_region_bytes_ = per_expert_bytes_ * hot * hp.n_layers;

    // MOKSHA_TODO_VULKAN_EXPERT: 128 MiB is the *floor* of maxStorageBufferRange
    // that every Vulkan implementation must support, and vk_uma_ctx.cpp enforces
    // exactly that bound per descriptor. Mirroring experts will exceed it on any
    // real model, so the device path needs EITHER a second imported buffer with
    // its own descriptor set, OR dynamic-offset descriptors chunked under the
    // limit. Until that exists, mirrors are only reachable by the CPU reference.
    if (mirror_region_bytes_ == 0) return false;

    mirror_buf_ = static_cast<uint8_t*>(arena.alloc(mirror_region_bytes_, kAlignBytes));
    if (!mirror_buf_) {
        mirror_region_bytes_ = 0;
        per_expert_bytes_    = 0;
        return false;
    }

    mirrors_ = arena.alloc_array<ExpertMirror>(
        static_cast<size_t>(hp.n_layers) * hot, alignof(ExpertMirror));
    if (!mirrors_) {
        mirror_region_bytes_ = 0;
        return false;
    }
    for (size_t i = 0; i < static_cast<size_t>(hp.n_layers) * hot; ++i) {
        mirrors_[i] = ExpertMirror{};
    }

    enabled_            = true;
    stats_.mirror_bytes = mirror_region_bytes_;
    return true;
}

void VulkanExpertAffinity::shutdown() noexcept {
    // The arena owns the memory; nothing to free. Only the device-side mirror
    // descriptors would need releasing once they exist.
    // MOKSHA_TODO_VULKAN_EXPERT: free the mirror descriptor set / VkBuffer here.
    mirrors_             = nullptr;
    mirror_buf_          = nullptr;
    enabled_             = false;
    mirror_region_bytes_ = 0;
    per_expert_bytes_    = 0;
    next_refresh_tick_   = 0;
    stats_               = VulkanExpertStats{};
}

bool VulkanExpertAffinity::device_ready() const noexcept {
    if (!enabled_ || !vk_) return false;
    // MOKSHA_TODO_VULKAN_EXPERT: mirrors are not yet exposed through a descriptor
    // set, so the device path is intentionally reported as NOT ready. Flip this to
    // `vk_->pipeline_ready && mirror_descriptor_bound_` once the mirror buffer is
    // imported. Returning false here is what keeps every call on the CPU path and
    // therefore keeps results correct today.
    return false;
}

const ExpertMirror* VulkanExpertAffinity::find_mirror(uint32_t layer, uint32_t expert_id) const noexcept {
    if (!enabled_ || !mirrors_) return nullptr;
    const uint32_t hot = cfg_.hot_experts_per_layer;
    for (uint32_t i = 0; i < hot; ++i) {
        const ExpertMirror& m = mirrors_[static_cast<size_t>(layer) * hot + i];
        if (m.valid && m.expert_id == expert_id) return &m;
    }
    return nullptr;
}

bool VulkanExpertAffinity::should_dispatch(uint32_t layer, uint32_t expert_id,
                                           uint32_t matched_tokens) const noexcept {
    if (!enabled_) return false;
    if (!find_mirror(layer, expert_id)) return false;
    // COPE: single-token decode and tiny sweeps stay on the CPU -- dispatch and
    // queue-latency dominate anything the iGPU could win at B < N*.
    if (matched_tokens < cfg_.min_batch_tokens) return false;
    return device_ready();
}

void VulkanExpertAffinity::refresh_hot_set(const ExpertPolicy& policy, uint32_t tick) noexcept {
    if (!enabled_ || !mirrors_) return;
    if (tick < next_refresh_tick_) return;
    next_refresh_tick_ = tick + (cfg_.refresh_interval ? cfg_.refresh_interval : 1u);

    const uint32_t hot   = cfg_.hot_experts_per_layer;
    const uint32_t n_exp = hp_.n_experts;
    if (n_exp == 0) return;

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        ExpertMirror* slot_base = mirrors_ + static_cast<size_t>(l) * hot;

        // Incumbents' heat, for the hysteresis check.
        uint32_t incumbent_min = 0xFFFFFFFFu;
        uint32_t incumbent_cnt = 0;
        for (uint32_t i = 0; i < hot; ++i) {
            if (slot_base[i].valid) {
                incumbent_cnt++;
                if (slot_base[i].heat_q16 < incumbent_min) incumbent_min = slot_base[i].heat_q16;
            }
        }

        // Promote the hottest non-mirrored expert when it beats the coldest
        // incumbent by promote_margin. One swap per refresh keeps the dequantize
        // cost bounded and stops the set oscillating.
        uint32_t best_e = 0xFFFFFFFFu;
        uint32_t best_h = 0;
        for (uint32_t e = 0; e < n_exp; ++e) {
            bool already = false;
            for (uint32_t i = 0; i < hot; ++i) {
                if (slot_base[i].valid && slot_base[i].expert_id == e) { already = true; break; }
            }
            if (already) continue;
            const uint32_t h = static_cast<uint32_t>(policy.heat_of(l, e) * 65536.0f);
            if (h > best_h) { best_h = h; best_e = e; }
        }
        if (best_e == 0xFFFFFFFFu || best_h == 0) continue;

        int32_t victim = -1;
        if (incumbent_cnt < hot) {
            for (uint32_t i = 0; i < hot; ++i) {
                if (!slot_base[i].valid) { victim = static_cast<int32_t>(i); break; }
            }
        } else if (best_h > static_cast<uint32_t>(
                                 static_cast<float>(incumbent_min) * cfg_.promote_margin)) {
            for (uint32_t i = 0; i < hot; ++i) {
                if (slot_base[i].heat_q16 == incumbent_min) { victim = static_cast<int32_t>(i); break; }
            }
        }
        if (victim < 0) continue;

        // MOKSHA_TODO_VULKAN_EXPERT: the actual dequantize needs the ExpertEntry +
        // the mapped GGUF base, which this class does not own. Wire it through
        // dequantize_expert_into_mirror() from PhysicalStore::acquire_layer_experts
        // at the point where the expert is already leased (the weights are hot in
        // the slot at that exact moment, so the copy is nearly free).
        //
        // Until then the slot is recorded as a *candidate* only: heat bookkeeping
        // and hysteresis are exercised (and gated), but no bytes move.
        ExpertMirror& mir  = slot_base[victim];
        if (mir.valid) stats_.demotions++;
        mir.layer          = l;
        mir.expert_id      = best_e;
        mir.heat_q16       = best_h;
        mir.n_ff           = hp_.n_ff_exp;
        mir.d_model        = hp_.d_model;
        mir.valid          = true;   // candidate slot; bytes not yet mirrored
        mir.gate_off       = 0;
        mir.up_off         = 0;
        mir.down_off       = 0;
        mir.has_gate       = !(hp_.act_kind == ActKind::RELU2);
        mir.mirrored       = false; // bytes arrive with the dequantize wiring (3.1)
        stats_.promotions++;
        stats_.mirrored_experts = stats_.mirrored_experts + 1u;
    }
}

// ============================================================================
// Dequantize one routed expert's three matrices into its F32 mirror.
//
// This is the STEP THAT MAKES THE GPU HALF POSSIBLE: the Vulkan path can only
// reach the imported host arena, and GGUF expert tensors live outside it. Copying
// through `dequant_row` into an arena-resident F32 mirror is what puts them in
// range of the shader.
//
// The mirror is laid out [gate][up][down], each row-major [rows][cols] f32, with
// 256 B padding between matrices so every offset satisfies
// VkPhysicalDeviceLimits.minStorageBufferOffsetAlignment.
//
// MOKSHA_TODO_VULKAN_EXPERT: the shape assumption here (rows = n_ff, cols =
// d_model for gate/up; rows = d_model, cols = n_ff for down) matches the current
// GGUF registration for every supported MoE family. If a future arch transposes
// its expert tensors, this silently produces garbage rather than failing --
// validate ne[0]/ne[1] against these expectations when the device path is wired,
// and return false on mismatch.
// ============================================================================
bool VulkanExpertAffinity::dequantize_expert_into_mirror(uint32_t layer, uint32_t expert_id,
                                                        const ExpertEntry& ent, const void* gguf_base,
                                                        ExpertMirror& out) noexcept {
    if (!mirror_buf_ || !gguf_base || !vk_kernels_) return false;

    const uint32_t d_m  = hp_.d_model;
    const uint32_t n_ff = hp_.n_ff_exp;
    if (d_m == 0 || n_ff == 0) return false;

    // Raw GGUF slices are addressed from the mapping base plus a per-slice lead pad.
    auto slice_src = [&](const ExpertSlice& sl) -> const uint8_t* {
        if (sl.byte_len == 0) return nullptr;
        return static_cast<const uint8_t*>(gguf_base) + sl.aligned_off + sl.lead_pad;
    };

    // Mirror offsets must be 256 B aligned for descriptor binding.
    const size_t mat_bytes = align_to(static_cast<size_t>(n_ff) * d_m * sizeof(float), kAlignBytes);
    const size_t down_bytes = align_to(static_cast<size_t>(d_m) * n_ff * sizeof(float), kAlignBytes);
    if (per_expert_bytes_ < (has_gate_for_model() ? 2u * mat_bytes : mat_bytes) + down_bytes) {
        return false; // geometry disagreement: refuse rather than write past the slot
    }

    uint8_t* base = mirror_buf_ + mirror_slot_index(layer, expert_id) * per_expert_bytes_;
    std::memset(base, 0, per_expert_bytes_);

    size_t off = 0;
    bool   ok  = true;

    // gate (optional) and up: [n_ff][d_model]
    for (uint32_t m = 0; m < 2; ++m) {
        const bool want_gate = (m == 0);
        if (want_gate && !has_gate_for_model()) continue;
        const size_t dst_off = off;
        off = align_to(off + mat_bytes, kAlignBytes);
        if (want_gate) {
            out.gate_off = dst_off;
        } else {
            out.up_off = dst_off;
        }

        const ExpertSlice& sl = ent.slices[want_gate ? 0 : 1];
        const uint8_t*     src = slice_src(sl);
        if (!src) {
            if (want_gate) {
                out.gate_off = 0; // absent gate is legal (ReLU^2 families)
                continue;
            }
            return false; // a missing `up` matrix is fatal
        }
        float* dst = reinterpret_cast<float*>(base + dst_off);
        const size_t row_bytes = ggml_row_bytes(sl.type, d_m);
        for (uint32_t r = 0; r < n_ff; ++r) {
            vk_kernels_->dequant_row(sl.type, src + static_cast<size_t>(r) * row_bytes,
                                     dst + static_cast<size_t>(r) * d_m, d_m);
        }
    }

    // down: [d_model][n_ff]
    {
        const size_t   dst_off = off;
        out.down_off = dst_off;
        const ExpertSlice& sl  = ent.slices[2];
        const uint8_t*     src = slice_src(sl);
        if (!src) return false;
        float*       dst      = reinterpret_cast<float*>(base + dst_off);
        const size_t row_bytes = ggml_row_bytes(sl.type, n_ff);
        for (uint32_t r = 0; r < d_m; ++r) {
            vk_kernels_->dequant_row(sl.type, src + static_cast<size_t>(r) * row_bytes,
                                     dst + static_cast<size_t>(r) * n_ff, n_ff);
        }
    }

    if (!ok) return false;
    out.layer     = layer;
    out.expert_id = expert_id;
    out.n_ff      = n_ff;
    out.d_model   = d_m;
    out.has_gate  = has_gate_for_model();
    // BOTH flags: `valid` says the slot is occupied (find_mirror() keys on it),
    // `mirrored` says the bytes are real. Setting only `mirrored` publishes a slot
    // that find_mirror() will never return.
    out.valid     = true;
    out.mirrored  = true;
    stats_.mirror_refresh_bytes += per_expert_bytes_;
    return true;
}

bool VulkanExpertAffinity::mirror_expert(uint32_t layer, uint32_t expert_id,
                                         const ExpertEntry& ent, const void* gguf_base) noexcept {
    if (!enabled_ || !mirror_buf_) return false;
    if (layer >= hp_.n_layers || expert_id >= hp_.n_experts) return false;
    ExpertMirror tmp{};
    if (!dequantize_expert_into_mirror(layer, expert_id, ent, gguf_base, tmp)) return false;
    // Publish only on full success: a slot is either fully mirrored or not at all.
    const uint32_t hot = cfg_.hot_experts_per_layer;
    for (uint32_t i = 0; i < hot; ++i) {
        ExpertMirror& slot = mirrors_[static_cast<size_t>(layer) * hot + i];
        if (slot.valid && slot.expert_id == expert_id) {
            slot = tmp;
            return true;
        }
    }
    return false; // not in the hot set: do not mirror experts nobody routed to
}

bool VulkanExpertAffinity::layer_has_mirror(uint32_t layer) const noexcept {
    if (!enabled_ || !mirrors_ || layer >= hp_.n_layers) return false;
    const uint32_t hot = cfg_.hot_experts_per_layer;
    for (uint32_t i = 0; i < hot; ++i) {
        if (mirrors_[static_cast<size_t>(layer) * hot + i].mirrored) return true;
    }
    return false;
}

bool VulkanExpertAffinity::execute_expert_moe(uint32_t layer, uint32_t expert_id,
                                              const float* mirror_base, const ModelHParams& hp,
                                              const uint32_t* toks, const float* wts,
                                              uint32_t n_matched, const float* x_batch,
                                              float* y_batch, float* mid) noexcept {
    if (!enabled_ || !mirror_base || n_matched == 0) return false;
    const ExpertMirror* mir = find_mirror(layer, expert_id);
    if (!mir || !mir->valid) return false;
    if (!mir->mirrored) {
        // Candidate-only slot: no mirrored bytes yet. This is the expected state
        // until the dequantize wiring lands (see refresh_hot_set).
        stats_.cpu_fallbacks++;
        return false;
    }

    if (should_dispatch(layer, expert_id, n_matched)) {
        // MOKSHA_TODO_VULKAN_EXPERT: THE DEVICE BRANCH. Written against the same
        // zero-SDK function-pointer pattern vk_uma_ctx.cpp uses, but never run.
        // It must:
        //   1. bind the mirror buffer as a storage buffer (see the 128 MiB note in
        //      init()),
        //   2. dispatch the existing kMokshaSpirvUmaGemm for up and gate,
        //   3. run the SwiGLU activation -- either a new SPIR-V module or a CPU
        //      pass over the readback (recommended first step: offload only `down`,
        //      where the arithmetic intensity actually is),
        //   4. dispatch for down,
        //   5. barrier COMPUTE -> HOST before the CPU reads y.
        // Then set stats_.gpu_dispatches++ and return true.
        //
        // Deliberately NOT calling into vk_ here: returning true without doing the
        // work would produce silently wrong logits, which is exactly the failure
        // mode this project refuses to ship.
        stats_.cpu_fallbacks++;
    } else {
        stats_.cpu_fallbacks++;
    }

    // Deterministic CPU reference path (approx mode). Kept as the oracle the
    // device path must match.
    (void)hp;
    reference_expert_gemm(*mir, reinterpret_cast<const uint8_t*>(mirror_base), toks, wts,
                          n_matched, x_batch, y_batch, mid);
    stats_.approx_gemm_calls++;
    return true;
}

} // namespace moksha
