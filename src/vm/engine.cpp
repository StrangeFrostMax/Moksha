#include "src/vm/engine.h"
#include "src/vm/binding_spec.h"
#include "src/vm/tensor_accounting.h"
#include "src/core/route_digest.h"
#include "src/core/threadpool.h"
#include "src/pal/pal.h"
#include <cstdlib>

// ---- Phase timing accumulator (debug instrumentation) ----
namespace {
struct EnginePhaseTimer {
    uint64_t attn_ns      = 0;
    uint64_t attn_qkv_ns  = 0;
    uint64_t attn_wo_ns   = 0;
    uint64_t attn_read_ns = 0;
    uint64_t router_ns    = 0;
    uint64_t shared_ns    = 0;
    uint64_t moe_total_ns = 0;
    uint64_t logits_ns    = 0;
    uint64_t logits_bytes = 0;
    uint32_t logits_calls = 0;
    uint32_t logits_rows  = 0;
    uint32_t logits_cols  = 0;
    uint64_t norm_ns      = 0;
    uint32_t norm_calls   = 0;
    uint64_t gemv_bytes   = 0;
    uint32_t gemv_calls   = 0;
    uint64_t attn_gemv_bytes = 0;
    uint32_t attn_gemv_calls = 0;
    uint64_t ffn_gemv_bytes  = 0;
    uint32_t ffn_gemv_calls  = 0;
    uint64_t sample_ns    = 0;
    uint32_t count        = 0;
};
static EnginePhaseTimer g_ephase = {};
#define PHASE_BEGIN(field) \
    uint64_t _t0_##field = pal::monotonic_ns();
#define PHASE_END(field) \
    g_ephase.field += pal::monotonic_ns() - _t0_##field;
} // namespace

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <new>
#include "src/vm/layer_trace.h"

namespace moksha {

namespace {

float vec_l2_norm(const float* x, uint32_t n) noexcept {
    float sq = 0.0f;
    for (uint32_t i = 0; i < n; ++i) sq += x[i] * x[i];
    return std::sqrt(sq);
}

void sort_cands_desc(CandToken* arr, uint32_t n, uint32_t k) noexcept {
    if (k > n) k = n;
    if (k < n && k <= 128) {
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t best = i;
            for (uint32_t j = i + 1; j < n; ++j) {
                if (arr[j].val > arr[best].val ||
                    (arr[j].val == arr[best].val && arr[j].id < arr[best].id)) {
                    best = j;
                }
            }
            if (best != i) {
                const CandToken tmp = arr[i];
                arr[i]              = arr[best];
                arr[best]           = tmp;
            }
        }
        return;
    }
    for (uint32_t gap = n / 2; gap > 0; gap /= 2) {
        for (uint32_t i = gap; i < n; ++i) {
            const CandToken temp = arr[i];
            uint32_t j = i;
            while (j >= gap && (temp.val > arr[j - gap].val ||
                                (temp.val == arr[j - gap].val && temp.id < arr[j - gap].id))) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = temp;
        }
    }
}

// Compute normalized target distribution p(x) under temperature/top_k/top_p/min_p/xtc/repeat_penalty
// into probs_out[0..n_vocab-1] for exact Leviathan et al. lossless speculative rejection sampling!
void build_target_probs(const float* logits, uint32_t n_vocab, const moksha_sample_params_t& sp,
                        SplitMix64* rng, const int32_t* recent_tokens, uint32_t n_recent,
                        CandToken* cands, float* probs_out) noexcept {
    std::memset(probs_out, 0, n_vocab * sizeof(float));
    if (n_vocab == 0) return;

    for (uint32_t i = 0; i < n_vocab; ++i) {
        cands[i].id  = static_cast<int32_t>(i);
        cands[i].val = logits[i];
    }
    if (sp.repeat_penalty > 0.0f && std::fabs(sp.repeat_penalty - 1.0f) > 1e-6f &&
        recent_tokens && n_recent > 0) {
        for (uint32_t r = 0; r < n_recent; ++r) {
            const int32_t tid = recent_tokens[r];
            if (tid >= 0 && static_cast<uint32_t>(tid) < n_vocab) {
                const float v  = logits[tid];
                cands[tid].val = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
            }
        }
    }

    const float inv_t = 1.0f / (sp.temperature > 1e-5f ? sp.temperature : 1.0f);
    uint32_t n_keep = n_vocab;
    if (sp.top_k > 0 && sp.top_k < n_keep) {
        sort_cands_desc(cands, n_keep, sp.top_k);
        n_keep = sp.top_k;
    } else {
        sort_cands_desc(cands, n_keep, n_keep);
    }

    const float max_l = cands[0].val * inv_t;
    double sum = 0.0;
    for (uint32_t i = 0; i < n_keep; ++i) {
        cands[i].val = std::exp(cands[i].val * inv_t - max_l);
        sum += cands[i].val;
    }
    const float inv_sum = static_cast<float>(1.0 / (sum + 1e-12));
    for (uint32_t i = 0; i < n_keep; ++i) {
        cands[i].val *= inv_sum;
    }

    if (sp.min_p > 0.0f && sp.min_p < 1.0f && n_keep > 1) {
        const float thr = sp.min_p * cands[0].val;
        uint32_t kept = 1;
        while (kept < n_keep && cands[kept].val >= thr) kept++;
        n_keep = kept;
    }

    if (sp.top_p > 0.0f && sp.top_p < 1.0f && n_keep > 1) {
        float cum = 0.0f;
        uint32_t kept = 0;
        while (kept < n_keep) {
            cum += cands[kept++].val;
            if (cum >= sp.top_p) break;
        }
        n_keep = kept;
    }

    if (sp.xtc_probability > 0.0f && n_keep > 1 && rng && rng->next_f32_01() < sp.xtc_probability) {
        uint32_t above = 0;
        while (above < n_keep && cands[above].val >= sp.xtc_threshold) above++;
        if (above >= 2) {
            const uint32_t drop = above - 1;
            for (uint32_t i = drop; i < n_keep; ++i) {
                cands[i - drop] = cands[i];
            }
            n_keep -= drop;
        }
    }

    float z = 0.0f;
    for (uint32_t i = 0; i < n_keep; ++i) z += cands[i].val;
    const float inv_z = 1.0f / (z + 1e-12f);
    for (uint32_t i = 0; i < n_keep; ++i) {
        probs_out[cands[i].id] = cands[i].val * inv_z;
    }
}

} // namespace

namespace {

// Routed-expert tensor classifier shared by the planner and open() (3D *_exps.* and 2D
// per-expert ffn_{gate,up,down}.<e>.* layouts), so expert bytes are never double-counted.
bool is_routed_expert_tensor(const char* nm) noexcept {
    if (!nm) return false;
    if (std::strstr(nm, "_exps.") != nullptr) return true;
    for (const char* tag : {".ffn_gate.", ".ffn_up.", ".ffn_down."}) {
        if (const char* p = std::strstr(nm, tag)) {
            const char c = p[std::strlen(tag)];
            if (c >= '0' && c <= '9') return true;
        }
    }
    return false;
}

} // namespace

// ============================================================================
// plan_arena — the single source of truth for StaticArena sizing.
//   Mirrors MokshaEngine::open() exactly: regime resolution, Gate F0 floor test,
//   Dense Ping-Pong plan, MoE slot pool and scratch floor. Used both by
//   moksha_plan_memory() (pre-flight, no allocation) and by open() itself.
// ============================================================================
void ArenaReservation::reserve_ring_floor(size_t slot_stride_bytes) {
    // Depth 2 is the floor: the ring exists to overlap one layer's DMA with another's compute,
    // and depth 1 has nothing to overlap with. Nothing here can go below it.
    pingpong_ring_depth = 2;
    if (spare == 0 || slot_stride_bytes == 0) return;
    const uint32_t affordable = DensePingPongStore::slot_count_for_bytes(spare, slot_stride_bytes);
    if (affordable > pingpong_ring_depth) pingpong_ring_depth = affordable;
    // Take what the ring floor used off the top so experts see the truth.
    const uint64_t used = static_cast<uint64_t>(pingpong_ring_depth) * slot_stride_bytes;
    spare = (spare > used) ? (spare - used) : 0;
}

void ArenaReservation::spend_remainder_on_ring(size_t slot_stride_bytes) {
    // Called AFTER the expert pool has taken its share. Whatever survives buys ring depth,
    // because a deeper ring is strictly faster and the alternative is returning the bytes.
    if (spare == 0 || slot_stride_bytes == 0) return;
    const uint64_t per_level = slot_stride_bytes;
    while (pingpong_ring_depth < DensePingPongStore::kMaxSlots && spare >= per_level) {
        ++pingpong_ring_depth;
        spare -= per_level;
    }
}

// Render an arena shortfall into `buf`. The point is that a refusal names the allocation
// that failed and how far short it fell, instead of returning a code with no sentence --
// which is what forced a bisection to find that --ram-mb 44 failed at all.
static void format_arena_shortfall(char* buf, size_t cap, const moksha::StaticArena& arena,
                                   const char* what) noexcept {
    if (!buf || cap == 0) return;
    if (arena.failed_bytes() == 0 && arena.failed_align() != 0) {
        std::snprintf(buf, cap,
                      "StaticArena rejected %s: invalid alignment %zu (capacity %zu B, used %zu B)",
                      what, arena.failed_align(), arena.capacity(), arena.used());
        return;
    }
    const size_t want = arena.failed_bytes();
    std::snprintf(buf, cap,
                  "StaticArena exhausted allocating %s: wanted %zu B, had %zu B free "
                  "(capacity %zu B, used %zu B) -- raise --ram-mb or lower --ctx",
                  what, want, arena.remaining(), arena.capacity(), arena.used());
}

// Which RMSNorm entry point this model uses, per site kind.
//
// Qwen3.8-Next stores zero-centered RMSNorm weights (effective gain 1 + w) on every
// transformer RMSNorm; everything else stores plain weights (gain w). Applying the wrong
// one is silent: a smooth, plausible, wrong model, which is the same failure class as the
// Falcon-H1 attn_norm gain. So the choice is made from an explicit parsed property and
// asserted non-null, never inferred at the call site.
//
// The two kinds are kept separate because the paper's "all RMSNorm layers" sentence
// covers the transformer norms and the per-head QK norms; the MLA latent norms are a
// different projection and stay on the plain path unless a checkpoint says otherwise.

bool plan_arena(const GgufReader& gguf, const ModelHParams& hp,
                const moksha_config_t& cfg, ArenaPlanResult* out_plan) noexcept {
    if (!out_plan) return false;
    ArenaPlanResult p{};

    const uint32_t max_seq = cfg.max_seq_len ? cfg.max_seq_len : 4096u;
    p.max_seq_len   = max_seq;
    p.weights_bytes = gguf.file().file_size;

    // Looped-Transformer effective depth (parameter count is unchanged by looping)
    //
    // n_main_layers, NOT n_layers. A file may declare block_count = N + 1 with the
    // last block holding the NextN/MTP head (unsloth, bartowski, lmstudio-community
    // all publish this), and that block carries no decoder weights. Reporting
    // n_layers here meant a 24-layer Qwen3.5 with an inline MTP head printed
    // "25 layer passes per token" while the forward pass correctly executed 24 --
    // the printed depth and the executed depth disagreed, and the reader is
    // entitled to believe the printed one.
    const uint32_t n_dec_layers =
        (hp.n_main_layers > 0 && hp.n_main_layers <= hp.n_layers) ? hp.n_main_layers : hp.n_layers;
    const uint32_t loop_count = (cfg.loop_count > 1u) ? cfg.loop_count : 1u;
    // Same window arithmetic as compile_model_bytecode: explicit [start,end) wins, then
    // the legacy prefix spelling, then the whole stack. Kept in lockstep deliberately --
    // if these two disagree the planner reports an effective depth the engine never runs.
    uint32_t loop_span = n_dec_layers;
    if (cfg.loop_start > 0u || cfg.loop_end > 0u) {
        uint32_t w0 = cfg.loop_start;
        uint32_t w1 = (cfg.loop_end > 0u) ? (cfg.loop_end - 1u)
                                          : (n_dec_layers ? n_dec_layers - 1u : 0u);
        if (w1 >= n_dec_layers) w1 = n_dec_layers ? n_dec_layers - 1u : 0u;
        if (w0 > w1) { w0 = 0; w1 = n_dec_layers ? n_dec_layers - 1u : 0u; }
        loop_span = (w1 - w0) + 1u;
    } else if (cfg.loop_mid_layers > 0u && cfg.loop_mid_layers < n_dec_layers) {
        loop_span = cfg.loop_mid_layers;
    }
    // Effective depth per token = looped passes + trailing layers that run exactly once.
    const uint32_t trailing = (n_dec_layers > loop_span) ? (n_dec_layers - loop_span) : 0u;
    p.loop_unroll = (n_dec_layers == 0) ? 1u : ((loop_span * loop_count) + trailing);

    const uint32_t plan_seq_slots =
        (cfg.n_decode_slots < 1) ? 1u
        : (cfg.n_decode_slots > MokshaEngine::kMaxBatchSeqs ? MokshaEngine::kMaxBatchSeqs
                                              : static_cast<uint32_t>(cfg.n_decode_slots));
    const size_t kv_gdn_est = KvCache::estimate_arena_bytes(hp, max_seq, cfg.kv_mode, plan_seq_slots);
    p.kv_bytes = kv_gdn_est;
    {
        // Recall index = 64-bit sign sketch per (layer, kv-head, position) actually cached
        size_t pos_slots = 0;
        for (uint32_t l = 0; l < hp.n_layers + hp.nextn_predict_layers; ++l) {
            if (l < hp.n_layers && hp.layer_is_gdn(l)) continue;
            const uint32_t win = (l < hp.n_layers) ? hp.layers[l].sliding_window : hp.swa_window;
            uint32_t cap = max_seq;
            if (win > 0 && win + 16u < max_seq) cap = win + 16u;
            pos_slots += cap;
        }
        p.recall_index_bytes = pos_slots * static_cast<size_t>(hp.n_kv_heads) * sizeof(uint64_t);
    }

    const uint32_t est_ff = (hp.n_ff > hp.n_ff_exp) ? hp.n_ff : hp.n_ff_exp;
    const size_t   pf_est = static_cast<size_t>(kPrefillScratchRows) *
                            (est_ff * 2 + hp.d_model * 6) * sizeof(float);
    const size_t   scratch_floor =
        ((4ULL << 20) > pf_est + (2ULL << 20)) ? (4ULL << 20) : (pf_est + (2ULL << 20));
    const size_t   min_req = kv_gdn_est + scratch_floor;
    p.min_req = min_req;
    p.scratch_bytes = scratch_floor;

    const uint64_t avail_ram = pal::system_avail_ram_bytes();
    p.resolved_budget = (cfg.ram_budget_bytes > 0) ? cfg.ram_budget_bytes : avail_ram;

    // Resolve MOKSHA_IO_AUTO into concrete MOKSHA_IO_RESIDENT vs MOKSHA_IO_PAGED_ASYNC
    moksha_io_regime_t eff_regime = cfg.io_regime;
    if (eff_regime == MOKSHA_IO_AUTO) {
        const bool has_bp       = (cfg.bitplane_sidecar_path && cfg.bitplane_sidecar_path[0]);
        const bool partial_frac = (cfg.expert_slot_fraction > 0.0f && cfg.expert_slot_fraction < 0.999f);
        const uint64_t res_need = gguf.file().file_size + min_req + (64ULL << 20);
        if (!has_bp && !partial_frac &&
            ((cfg.ram_budget_bytes == 0 && (avail_ram == 0 || res_need <= (avail_ram * 3) / 4)) ||
             (cfg.ram_budget_bytes >= res_need))) {
            eff_regime = MOKSHA_IO_RESIDENT;
        } else {
            eff_regime = MOKSHA_IO_PAGED_ASYNC;
        }
    }
    p.paged = (eff_regime == MOKSHA_IO_PAGED_ASYNC);

    size_t total_expert_bytes = 0;
    if (hp.is_moe() && gguf.tensors()) {
        for (uint32_t ti = 0; ti < gguf.n_tensors(); ++ti) {
            const GgufTensorInfo& t = gguf.tensors()[ti];
            if (is_routed_expert_tensor(t.name)) total_expert_bytes += static_cast<size_t>(t.byte_size);
        }
    }
    const size_t non_expert_bytes = (gguf.file().file_size > total_expert_bytes)
                                        ? static_cast<size_t>(gguf.file().file_size - total_expert_bytes)
                                        : static_cast<size_t>(gguf.file().file_size);

    DensePingPongStore::Plan prelim_dplan = DensePingPongStore::compute_plan(
        gguf, hp, MOKSHA_IO_RESIDENT, 1.0f, 0, 0);
    const size_t fixed_non_dense_bytes =
        (non_expert_bytes > prelim_dplan.total_dense_ffn_bytes)
            ? (non_expert_bytes - prelim_dplan.total_dense_ffn_bytes)
            : 0u;
    const uint64_t plan_budget =
        (cfg.ram_budget_bytes > 0)
            ? cfg.ram_budget_bytes
            : ((cfg.io_regime == MOKSHA_IO_AUTO && eff_regime == MOKSHA_IO_PAGED_ASYNC && avail_ram > 0)
                   ? ((avail_ram * 3) / 4)
                   : 0ULL);
    const DensePingPongStore::Plan dplan = DensePingPongStore::compute_plan(
        gguf, hp, eff_regime, cfg.expert_slot_fraction, plan_budget,
        min_req + fixed_non_dense_bytes + (48ULL << 20));
    p.dplan = dplan;

    // Whether the weights live in the file's mapping or in the arena is a property of the
    // RESOLVED regime, not of whether a mapping happens to exist at plan time.
    //
    // It used to be `eff_regime == RESIDENT && mapped_base != nullptr`, and under
    // MOKSHA_IO_AUTO (the default) the file is deliberately opened WITHOUT mmap so the
    // regime can be resolved first -- so `mapped_base` was always null here and this was
    // always false. The planner then budgeted a full in-arena copy of every weight tensor
    // while open(), which calls enable_mmap() exactly for this case, mapped the file
    // instead. Measured on the 90M fixture at ctx 4096: --regime auto reported resident
    // 103.88 MiB / arena 128.26 MiB, --regime resident reported 32.00 / 112.26 -- two
    // different plans for the same resolved regime, and the pessimistic one was the
    // default. The file is read-only and already open; enable_mmap() is expected to
    // succeed, and if it ever does not, open()'s Gate F0 refuses honestly rather than
    // silently allocating a copy.
    const bool use_mmap = (eff_regime == MOKSHA_IO_RESIDENT);

    size_t backbone_est = 0;
    size_t streamed_est = 0;
    ArenaReservation reserve{};
    // Planner safety margins. These are deliberately generous, which is right for sizing an arena
    // that must not fail to allocate, but wrong for answering "will this run": measured on a
    // 24-layer dense fixture the margin alone was the difference between a predicted 185.6 MiB
    // requirement and a real 130 MiB floor. Tracked separately so `fits` can answer the real
    // question instead of the padded one.
    size_t safety_margin = 0;
    if (use_mmap) {
        backbone_est = (32ULL << 20);
        safety_margin = (32ULL << 20);
    } else if (dplan.active) {
        const size_t res_non_exp = (non_expert_bytes > dplan.streamed_ffn_bytes)
                                       ? (non_expert_bytes - dplan.streamed_ffn_bytes)
                                       : 0u;
        // u + v are [slots * d_model] f32; xnorm is [slots] f32. Sized over the full
        // (pass, layer) key space, matching the live allocation in open().
        const uint32_t plan_passes = (cfg.loop_count > 1u) ? cfg.loop_count : 1u;
        const size_t secant_slots = MokshaEngine::secant_slots_for(hp.n_layers, plan_passes);
        const size_t secant_est   = secant_slots * (2u * static_cast<size_t>(hp.d_model) + 1u) * sizeof(float);
        safety_margin = (56ULL << 20);
        // Ring depth. The ring is the double-buffered window through which streamed FFN
        // weights are read, and depth is a pure speed/RAM trade: measured on an 8-layer
        // 4096-n_ff streamed fixture, 16 steps took 68.8 ms at depth 2 and 42.1 ms at depth 6
        // (1.63x) for +4 MiB of RSS. It used to be 2 always, decided by an environment
        // variable that knew nothing about the budget. Now the budget buys depth, and what is
        // left over after the mandatory reservations is what it spends.
        reserve.mandatory = min_req + res_non_exp + secant_est + safety_margin;
        reserve.spare     = (cfg.ram_budget_bytes > reserve.mandatory)
                                ? (cfg.ram_budget_bytes - reserve.mandatory) : 0ULL;
        reserve.reserve_ring_floor(dplan.slot_stride_bytes);
        streamed_est = dplan.streamed_ffn_bytes;
    } else {
        safety_margin = (48ULL << 20);
        backbone_est  = non_expert_bytes + safety_margin;
    }

    size_t moe_est = 0;
    p.expert_slot_fraction_used = 0.0f;
    if (hp.is_moe()) {
        if (!use_mmap || (cfg.bitplane_sidecar_path && cfg.bitplane_sidecar_path[0]) ||
            eff_regime != MOKSHA_IO_RESIDENT) {
            float frac = cfg.expert_slot_fraction;
            // An explicit --slot-frac always wins. Otherwise the fraction is DERIVED FROM THE
            // BUDGET, not from a constant.
            //
            // It used to be a hardcoded 0.25 here whatever the budget said, and the effect was
            // that `--ram-mb` shrank `arena_cap` while `resident_weight_bytes` and the streamed
            // figure stayed frozen -- so the plan answered "does not fit" for every budget below
            // full residency instead of trading RAM for I/O. Measured on a 32-expert/12-layer
            // fixture: 512 MiB budget -> fits, resident 528.25 MiB, streamed 0; 16 MiB budget ->
            // resident 528.25 MiB, streamed 0, does not fit. Identical residency claims for a 32x
            // difference in budget. That is not a conservative estimate, it is an unanswered
            // question, and it is exactly the question Strata answers by mapping experts from
            // disk. See docs/RAM_FLOOR_VS_STRATA.md.
            const bool frac_explicit = (frac > 0.0f && frac <= 1.0f);
            if (!frac_explicit) {
                frac = (!use_mmap && total_expert_bytes > (512ULL << 20)) ? 0.25f : 1.0f;
                if (cfg.ram_budget_bytes > 0 && total_expert_bytes > 0) {
                    // Reserve what cannot be traded away: KV + scratch, the backbone, and the
                    // slot-table overhead term. What is left sizes the expert pool.
                    // The ring floor has ALREADY been taken from `reserve.spare` (it is a
                    // streaming precondition, not a luxury). What is left is what experts can
                    // have; then any residual goes back to the ring, because a deeper ring is
                    // strictly faster and unspent budget helps nobody.
                    const size_t fixed_part = min_req + backbone_est + (64ULL << 20);
                    const uint64_t spare = (cfg.ram_budget_bytes > fixed_part)
                                               ? (cfg.ram_budget_bytes - fixed_part) : 0ULL;
                    // slot_pool = total_expert_bytes * frac * 1.25, inverted:
                    double fit = static_cast<double>(spare) /
                                 (static_cast<double>(total_expert_bytes) * 1.25);
                    // Never size the pool below the store's own floor (n_experts_used*2+4 slots),
                    // because a pool that cannot hold one layer's top-k is not a smaller cache,
                    // it is a broken one.
                    // The store's floor is n_experts_used*2+4 slots TOTAL (across all layers),
                    // computed in PhysicalStore::init. Mirror exactly that, or the plan and the
                    // allocator disagree about the smallest legal pool.
                    // Count MoE layers from the tensors, the same way the planner obtained
                    // total_expert_bytes a few lines above -- there is no ExpertIndex here.
                    uint32_t moe_layers = 0;
                    if (gguf.tensors()) {
                        for (uint32_t ti = 0; ti < gguf.n_tensors(); ++ti) {
                            if (!is_routed_expert_tensor(gguf.tensors()[ti].name)) continue;
                            const char* blk = std::strstr(gguf.tensors()[ti].name, "blk.");
                            if (!blk) continue;
                            const uint32_t l = static_cast<uint32_t>(std::strtoul(blk + 4, nullptr, 10));
                            if (l >= moe_layers) moe_layers = l + 1u;
                        }
                    }
                    const uint32_t total_slots_avail = moe_layers * hp.n_experts;
                    double floor_frac = 0.0;
                    if (total_slots_avail > 0) {
                        floor_frac = static_cast<double>(hp.n_experts_used * 2u + 4u) /
                                     static_cast<double>(total_slots_avail);
                    }
                    if (fit < floor_frac) fit = floor_frac;
                    if (fit > 1.0) fit = 1.0;
                    frac = static_cast<float>(fit);
                }
            }
            p.expert_slot_fraction_used = frac;  // always report what was actually used
            // Hand the leftover back to the ring now that the expert pool has been sized.
            reserve.spend_remainder_on_ring(dplan.slot_stride_bytes);
            const size_t slot_pool = static_cast<size_t>(
                static_cast<double>(total_expert_bytes) * static_cast<double>(frac) * 1.25);
            moe_est       = slot_pool + (64ULL << 20);
            streamed_est += static_cast<size_t>(static_cast<double>(total_expert_bytes) *
                                                static_cast<double>(1.0f - frac));
        } else {
            moe_est = (32ULL << 20);
            p.expert_slot_fraction_used = 1.0f;
        }
    }

    // The ring depth is final only now: the MoE branch above may have handed its leftover back.
    // Re-derive the backbone term from the final depth, and publish the depth on the plan so
    // open() builds the store at the size the report describes.
    if (dplan.active && !use_mmap) {
        const size_t res_non_exp2 = (non_expert_bytes > dplan.streamed_ffn_bytes)
                                        ? (non_expert_bytes - dplan.streamed_ffn_bytes)
                                        : 0u;
        const size_t bp_extra2 = (cfg.bitplane_sidecar_path && cfg.bitplane_sidecar_path[0])
                                     ? (DensePingPongStore::slot_count_from_env() * dplan.slot_stride_bytes)
                                     : 0u;
        const uint32_t plan_passes2 = (cfg.loop_count > 1u) ? cfg.loop_count : 1u;
        const size_t secant_slots2 = MokshaEngine::secant_slots_for(hp.n_layers, plan_passes2);
        const size_t secant_est2 = secant_slots2 * (2u * static_cast<size_t>(hp.d_model) + 1u) * sizeof(float);
        backbone_est = res_non_exp2 + reserve.pingpong_ring_depth * dplan.slot_stride_bytes +
                       bp_extra2 + secant_est2 + safety_margin;
    }
    p.pingpong_ring_depth = reserve.pingpong_ring_depth;

    // `need` is what the plan genuinely requires: the KV+scratch floor, plus whatever has to be
    // resident (backbone + expert slot pool), plus the mmap'd weights when RESIDENT keeps the
    // checkpoint mapped on top of the arena.
    const size_t need = min_req + static_cast<size_t>(backbone_est) + static_cast<size_t>(moe_est) +
                        (use_mmap ? static_cast<size_t>(p.weights_bytes) : 0ULL);

    // An explicit budget is a hard cap, not a request: clamp rather than silently exceeding it.
    const size_t arena_cap = (cfg.ram_budget_bytes > 0)
                                 ? (static_cast<size_t>(cfg.ram_budget_bytes) < need
                                        ? static_cast<size_t>(cfg.ram_budget_bytes)
                                        : need)
                                 : need;
    const size_t auto_cap = need;

    p.resident_weight_bytes = static_cast<uint64_t>(backbone_est) + static_cast<uint64_t>(moe_est);
    p.streamed_weight_bytes = static_cast<uint64_t>(streamed_est);
    p.arena_cap             = arena_cap;
    p.peak_budget_bytes     = p.arena_cap + (use_mmap ? p.weights_bytes : 0ULL);
    p.below_floor           = (cfg.ram_budget_bytes > 0) && (cfg.ram_budget_bytes < min_req);

    // `fits` used to be `peak_budget <= ram_budget`, but peak_budget is derived FROM ram_budget,
    // so with any budget set it reduced to `x <= x` and was essentially always true. It reported
    // FITS for a 128 MiB budget that the engine then refused to open (see TEST_PLAN F7.3).
    // Compare the actual requirement against the budget instead.
    // Report the planner estimate, but do NOT let it decide `fits`: the estimate carries +56 MiB
    // and +48 MiB fudge terms and runs ~40% high on a measured fixture (185.6 MiB estimated vs
    // 130 MiB actually working), so gating on it would refuse budgets that demonstrably work.
    // The arena is init'ed at min(budget, need) and fails allocation honestly if it is too small,
    // and below_floor catches the KV+scratch case up front.
    // The real floor: what the arena genuinely must hold, without the safety margin.
    p.required_bytes = need - safety_margin;
    p.fits           = !p.below_floor &&
             (cfg.ram_budget_bytes == 0 ||
              p.required_bytes <= static_cast<uint64_t>(cfg.ram_budget_bytes));
    (void)auto_cap;

    // Publish the arithmetic, not just the conclusion. `need` and `required_bytes` differ
    // by exactly safety_margin, and the allocator is sized by the larger of the two, so
    // any budget inside [required_bytes, need) used to be answered "fits" and then fail
    // to open. That band is reported rather than left implicit: a reader who can see its
    // width can see whether the verdict is trustworthy, and the regression test for this
    // asserts the verdict against a real open() across the band.
    p.safety_margin_bytes   = static_cast<uint64_t>(safety_margin);
    p.slot_stride_bytes     = static_cast<uint64_t>(dplan.slot_stride_bytes);
    p.ring_bytes            = static_cast<uint64_t>(p.pingpong_ring_depth) *
                              static_cast<uint64_t>(dplan.slot_stride_bytes);
    p.fit_uncertainty_bytes = (need > p.required_bytes) ? (static_cast<uint64_t>(need) - p.required_bytes) : 0ULL;

    *out_plan = p;
    return true;
}

moksha_status_t MokshaEngine::open(const char* gguf_path, const moksha_config_t* user_cfg) noexcept {
    close();
    if (!gguf_path) {
        std::snprintf(last_err_, sizeof(last_err_), "Null gguf_path");
        return MOKSHA_ERR_INVALID_ARG;
    }

    if (user_cfg) {
        cfg_ = *user_cfg;
    } else {
        moksha_default_config(&cfg_);
    }

    cpu_     = detect_cpu_features();
    kernels_ = get_optimal_kernels();

    // Regime B (PAGED_ASYNC) strictly disables mmap() on the GGUF file (F-04):
    // open metadata first without mmap when MOKSHA_IO_AUTO is active, resolve the concrete
    // regime against available RAM / budget, and enable mmap ONLY for MOKSHA_IO_RESIDENT!
    const bool eager_mmap = (cfg_.io_regime == MOKSHA_IO_RESIDENT);
    const bool try_direct = (cfg_.io_regime != MOKSHA_IO_RESIDENT);

    if (!gguf_.open(gguf_path, eager_mmap, try_direct)) {
        std::snprintf(last_err_, sizeof(last_err_), "Invalid or unreadable GGUF: %s", gguf_path);
        return MOKSHA_ERR_BAD_GGUF;
    }
    if (!parse_model_hparams(gguf_, &hp_)) {
        // `contract_error` is non-empty when the refusal was structural rather than a
        // plain unknown-architecture, and names the tensor that is missing. Losing that
        // detail would turn a one-line diagnosis back into a guessing game.
        if (hp_.contract_error[0] != '\0') {
            // The declared model name goes in front: it is what lets a reader notice that
            // the file does not describe the checkpoint it claims to be.
            std::snprintf(last_err_, sizeof(last_err_), "%s -- file declares '%s' (%u layers, d_model %u)",
                          hp_.contract_error, hp_.model_name[0] ? hp_.model_name : "unnamed",
                          hp_.n_layers, hp_.d_model);
        } else {
            std::snprintf(last_err_, sizeof(last_err_), "Unsupported GGUF architecture");
        }
        return MOKSHA_ERR_UNSUPPORTED_ARCH;
    }
    kernels_.swiglu_limit = hp_.swiglu_limit;

    const uint32_t max_seq = cfg_.max_seq_len ? cfg_.max_seq_len : 4096u;

    // ------------------------------------------------------------------------
    // Static arena plan (single source of truth shared with moksha_plan_memory()).
    // ------------------------------------------------------------------------
    ArenaPlanResult plan{};
    if (!plan_arena(gguf_, hp_, cfg_, &plan)) {
        std::snprintf(last_err_, sizeof(last_err_), "Arena planning failed");
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }
    const moksha_io_regime_t eff_regime =
        plan.paged ? MOKSHA_IO_PAGED_ASYNC : MOKSHA_IO_RESIDENT;
    const size_t min_req                = static_cast<size_t>(plan.min_req);
    const size_t arena_cap              = static_cast<size_t>(plan.arena_cap);
    const DensePingPongStore::Plan dplan = plan.dplan;

    if (eff_regime == MOKSHA_IO_RESIDENT && !gguf_.file().mapped_base) {
        (void)gguf_.enable_mmap();
    }

    // Gate F0 Hardware / Arena Floor Contract!
    if (cfg_.ram_budget_bytes > 0 && min_req > cfg_.ram_budget_bytes) {
        std::snprintf(last_err_, sizeof(last_err_),
                      "Gate F0 refusal: ram_budget_bytes (%llu) below minimum KV+scratch floor (%zu)",
                      static_cast<unsigned long long>(cfg_.ram_budget_bytes), min_req);
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }

    if (!arena_.init(arena_cap)) {
        std::snprintf(last_err_, sizeof(last_err_), "StaticArena allocation failed (%zu B)", arena_cap);
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }

    uint32_t n_threads = cfg_.n_compute_threads;
    const int32_t* aff_ptr = nullptr;
    if (n_threads == 0) {
        n_threads = cpu_.physical_compute_cores ? cpu_.physical_compute_cores : 1u;
        if (n_threads > ThreadPool::kMaxThreads) n_threads = ThreadPool::kMaxThreads;
        aff_ptr = cpu_.compute_cpu_ids;
    }
    if (!pool_.init(n_threads, aff_ptr)) {
        return MOKSHA_ERR_IO;
    }

    if (!tokenizer_.init(gguf_, arena_)) {
        std::snprintf(last_err_, sizeof(last_err_), "Tokenizer init failed");
        return MOKSHA_ERR_BAD_GGUF;
    }

    bool stream_dense_mask[DensePingPongStore::kMaxLayers]{};
    if (dplan.active) {
        for (uint32_t l = 0; l < hp_.n_layers && l < DensePingPongStore::kMaxLayers; ++l) {
            stream_dense_mask[l] = dplan.is_dense_ffn[l] && !dplan.is_pinned[l];
        }
    }

    LoopConfig loop_cfg;
    loop_cfg.loop_count            = cfg_.loop_count ? cfg_.loop_count : 1u;
    loop_cfg.loop_mid_layers       = cfg_.loop_mid_layers;
    loop_cfg.loop_start            = cfg_.loop_start;
    loop_cfg.loop_end              = cfg_.loop_end;
    loop_cfg.loop_layer_mode       = (cfg_.loop_layer_mode > 1u) ? 1u : cfg_.loop_layer_mode;
    loop_cfg.loop_renorm           = cfg_.loop_renorm;
    loop_cfg.loop_last_weight_name = cfg_.loop_last_weight;
    loop_cfg.loop_mid_weight_name  = cfg_.loop_mid_weight;

    // ------------------------------------------------------------------------
    // Declared-requirement validation, BEFORE a single byte is bound or spent.
    //
    // This runs ahead of compile_model_bytecode on purpose. The binder can only
    // report the tensors whose absence someone thought to check, and that set was
    // incomplete in exactly the places where absence is expensive: a shared-expert
    // triple and a dense FFN gate could both be missing from a file whose
    // architecture block declares them, and the model would open, prefill and decode
    // with the corresponding term silently dropped from the forward pass (reproduced
    // in docs/N1_N3_REPRODUCTION.md, R1 and R2).
    //
    // The declaration is derived from the hyper-parameters, so a file cannot talk its
    // way out of a requirement: `expert_shared_count = 1` in the header is what
    // creates the obligation, and the obligation is checked against the tensor index.
    // Nothing here reads tensor bytes, so a bad file is rejected in milliseconds
    // instead of after the arena has been populated.
    //
    // The requirements are enumerated rather than materialised: the full declaration
    // is about 1 MiB, and building it here would have put that on open()'s stack,
    // which blows the 1 MiB default Windows thread stack. check_required_tensors()
    // walks the same enumeration and keeps one failure.
    // ------------------------------------------------------------------------
    {
        RequiredFailure bad{};
        const uint32_t n_bad = check_required_tensors(gguf_, hp_, dplan.active, &bad);
        if (n_bad > 0) {
            // Name the tensor, the role, and the consequence. "Missing
            // blk.0.ffn_up_shexp.weight" alone does not tell a user why the engine
            // refuses a file other runtimes load.
            // Say WHY the file cannot be used, not just which tensor is absent. Most
            // refusals land here rather than in the structural contract, and the plain
            // "required and it is missing" sentence reads as a loader limitation -- it
            // sent a diagnosis hunting a loader bug for three rounds when the checkpoint
            // was the problem. The file's own declared identity goes in the same
            // sentence, because a mismatch between name and geometry is often visible
            // on its own.
            std::snprintf(last_err_, sizeof(last_err_),
                          "%s is required (%s) and %s; %u required tensor(s) failed "
                          "validation. The file cannot be evaluated as declared -- this is "
                          "a fault in the checkpoint or its conversion, not a loader "
                          "limitation -- file declares '%s' (%u layers, d_model %u)",
                          bad.name, role_name(bad.role),
                          bad.present ? "its shape does not match the declared geometry"
                                      : "it is missing from the file",
                          n_bad,
                          hp_.model_name[0] ? hp_.model_name : "unnamed",
                          hp_.n_layers, hp_.d_model);
            return MOKSHA_ERR_BAD_GGUF;
        }
    }

    if (!compile_model_bytecode(gguf_, hp_, kernels_, cfg_.ard_mode,
                                arena_, &bindings_, last_err_, sizeof(last_err_),
                                dplan.active ? stream_dense_mask : nullptr, &loop_cfg,
                                open_warn_, sizeof(open_warn_))) {
        // `compile_model_bytecode` reports "Missing <tensor>" whenever a bind fails, and
        // it cannot tell an absent tensor from an allocation it could not satisfy: both
        // come back as `bind_resident_tensor() == false`. The arena's own oom flag can,
        // and it is the only difference that matters to a reader -- one means the file is
        // wrong, the other means the budget is. Reporting the first for the second sends
        // an operator to re-download a checkpoint that is perfectly good. Measured: the
        // 90M fixture at --ram-mb 36 returned "Corrupt or incomplete GGUF (Missing
        // blk.19.ssm_in.weight)" while the same file loads fine at 68 MiB.
        //
        // Note this can only happen when the weights are being COPIED into the arena
        // (no mmap). In the mapped regime binding allocates nothing, so an oom here is
        // always a real budget shortfall and never a checkpoint fault.
        if (arena_.had_oom()) {
            const size_t need_now = min_req + (cfg_.ram_budget_bytes ? 0u : 0u);
            std::snprintf(last_err_, sizeof(last_err_),
                          "Out of static arena memory while binding weights (arena %zu B, "
                          "ram_budget %llu B, KV+scratch floor %zu B): the budget cannot "
                          "hold the weight copy this regime requires. The checkpoint is "
                          "not at fault -- raise --ram-mb, or let the regime stay "
                          "RESIDENT so the weights are mapped rather than copied",
                          arena_cap,
                          static_cast<unsigned long long>(cfg_.ram_budget_bytes),
                          need_now);
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
        return MOKSHA_ERR_BAD_GGUF;
    }
    // ------------------------------------------------------------------------
    // R1: token_embd rows on demand, instead of a whole resident copy.
    //
    // Under PAGED_ASYNC the file is not mapped (eager_mmap is false above), so
    // bind_resident_tensor COPIES token_embd.weight into the arena. That copy is
    // touched one row per token. For a 248k-vocab table at ~1.7 bpw it is
    // hundreds of MiB of frozen arena bought for a sequential read of a few rows.
    //
    // What is dropped is the ARENA copy. The rows themselves are still read
    // through the SAME handle and the SAME dequantizer as before, so the values
    // are bit-identical by construction (Gate AH checks that against the resident
    // path row by row). What is added is a fixed ring of dequantized rows, whose
    // size does not depend on the vocabulary.
    //
    // Three conditions, all required: a mapped file (otherwise there is no
    // "source without a copy" to read from), an enabled ring, and a table big
    // enough to be worth it. Below the threshold the copy is cheaper than the
    // ring, and a change that loses on small models for no reason is not a change
    // worth making.
    // ------------------------------------------------------------------------
    // R1: the binding decided whether token_embd is streamed (bytecode.cpp); adopt
    // that verdict here rather than re-deciding it, so there is one place that can
    // be wrong instead of two that can disagree.
    if (bindings_.emb_streamed) {
        tok_embd_streamed_ = true;
        std::snprintf(open_warn_, sizeof(open_warn_),
                      "R1: token_embd rows streamed through a %u-row ring "
                      "(%llu MiB resident copy avoided)",
                      static_cast<unsigned>(bindings_.emb_stream.depth()),
                      static_cast<unsigned long long>(bindings_.emb_stream_bytes >> 20));
        // The output projection aliases token_embd on TIED models, and that alias
        // is a pointer INTO the mapping. Losing the arena copy must not disturb it.
        if (bindings_.output_lm_head.ptr == nullptr) {
            std::snprintf(last_err_, sizeof(last_err_),
                          "R1: token_embd is streamed but the output projection does not "
                          "have its own binding");
            return MOKSHA_ERR_BAD_GGUF;
        }
    }

    loop_count_  = bindings_.loop_count ? bindings_.loop_count : 1u;
    // n_main_layers: the MTP block is not a decoder layer. Bindings may override.
    loop_span_   = bindings_.loop_span ? bindings_.loop_span
                                        : ((hp_.n_main_layers > 0 && hp_.n_main_layers <= hp_.n_layers)
                                               ? hp_.n_main_layers : hp_.n_layers);
    loop_first_  = bindings_.loop_first;
    loop_last_   = bindings_.loop_last;
    loop_layer_mode_ = bindings_.loop_layer_mode;
    loop_renorm_ = bindings_.loop_renorm;
    loop_replay_kv_ = (cfg_.loop_replay_kv != 0u) && (loop_count_ > 1u);
    if (loop_replay_kv_) {
        // One K/V row per looped layer, held aside on the first pass so the recurrence
        // attends over the key/value it actually wrote rather than over a recomputed
        // replacement for the same position.
        const size_t hd_f = static_cast<size_t>(hp_.n_kv_heads) *
                            (static_cast<size_t>(hp_.head_dim) + hp_.eff_v_head_dim());
        loop_kv_save_ = arena_.alloc_array<float>(hd_f * loop_span_ + 1u, kCacheLine);
        if (!loop_kv_save_) {
            format_arena_shortfall(last_err_, sizeof(last_err_), arena_, "RAM-Spine loop KV save");
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
    }
    loop_reinject_ = cfg_.loop_reinject;
    loop_reinject_alpha_ = (cfg_.loop_reinject_alpha > 0.0f) ? cfg_.loop_reinject_alpha : 0.5f;
    loop_mid_w_   = bindings_.loop_mid_w_f32;
    loop_final_w_ = bindings_.loop_final_w_f32;
    // Effective depth per token = looped passes + trailing layers that run exactly once.
    // Effective depth per token: the looped window runs loop_count times (block or layer
    // mode -- same instruction count), everything outside it runs once.
    loop_unroll_ = loop_count_ * loop_span_ +
                   ((loop_span_ <= hp_.n_layers) ? (hp_.n_layers - loop_span_) : 0u);
    loop_pass_   = 0;
    if (loop_count_ > kMaxLoopPasses) {
        std::snprintf(last_err_, sizeof(last_err_),
                      "loop_count %u exceeds the supported maximum of %u", loop_count_, kMaxLoopPasses);
        return MOKSHA_ERR_INVALID_ARG;
    }

    if (dplan.active || (!hp_.is_moe() && cfg_.bitplane_sidecar_path && cfg_.bitplane_sidecar_path[0])) {
        const uint32_t io_t = cfg_.n_io_threads ? cfg_.n_io_threads : 2u;
        if (!dense_store_.init(gguf_, hp_, dplan, io_t, arena_, cfg_.bitplane_sidecar_path,
                               try_direct, cfg_.bitplane_tail_threshold,
                               plan.pingpong_ring_depth)) {
            if (cfg_.bitplane_sidecar_path && cfg_.bitplane_sidecar_path[0]) {
                std::snprintf(last_err_, sizeof(last_err_), "Invalid or mismatched Dense .moksha.bp sidecar: %s",
                              cfg_.bitplane_sidecar_path);
                return MOKSHA_ERR_IO;
            }
            std::snprintf(last_err_, sizeof(last_err_), "DensePingPongStore init failed");
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
    }

    // Reserve exact-island storage for every sequence slot the caller may batch. The
    // islands are the hottest KV region, so sharing them would let batched sequences
    // read each other's recent tokens; they are per-sequence, and sized here rather
    // than on the hot path.
    const uint32_t exact_seq_slots =
        (cfg_.n_decode_slots < 1) ? 1u
        : (cfg_.n_decode_slots > kMaxBatchSeqs ? kMaxBatchSeqs
                                               : static_cast<uint32_t>(cfg_.n_decode_slots));
    if (!kv_.init(hp_, max_seq, cfg_.kv_mode, arena_, cfg_.kv_sparse_top_m, exact_seq_slots)) {
        format_arena_shortfall(last_err_, sizeof(last_err_), arena_, "KV cache + exact-residual islands");
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }
    // DualBandPlanner exists from open so a caller can calibrate later without a
    // re-open. Its histogram is the only allocation, and it is never touched unless an
    // autotune window is opened.
    band_planner_.init(arena_);
    band_planner_ready_ = true;

    // Sequence-transition expert prediction (MoE-Infinity). Allocated only when asked,
    // because it costs ~160 KiB at 64x256x8 and a model that never enables it should not
    // pay for the table.
    transition_pred_on_ = (cfg_.expert_transition_pred != 0u) && hp_.is_moe();
    if (transition_pred_on_) {
        transition_topk_ = cfg_.expert_transition_topk ? cfg_.expert_transition_topk : 4u;
        if (transition_topk_ > TransitionPredictor::kMaxPredicted) {
            transition_topk_ = TransitionPredictor::kMaxPredicted;
        }
        if (!transition_pred_.init(hp_.n_layers, hp_.n_experts + hp_.n_null_experts, arena_)) {
            format_arena_shortfall(last_err_, sizeof(last_err_), arena_, "MoE transition predictor");
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }

    }
    kv_autotune_scratch_ = arena_.alloc_array<float>(DualBandPlanner::kMaxPositions, kCacheLine);
    head_budget_ = arena_.alloc_array<uint32_t>(
        static_cast<size_t>(hp_.n_layers ? hp_.n_layers : 1u) * (hp_.n_heads ? hp_.n_heads : 1u));
    if (!head_budget_) {
        format_arena_shortfall(last_err_, sizeof(last_err_), arena_, "per-head recall budgets");
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }
    // Early-exit comparison buffer. Allocated unconditionally (one d_model array) so the
    // enabled check stays a single bool and no path allocates after freeze().
    ee_prev_h_ = arena_.alloc_array<float>(hp_.d_model ? hp_.d_model : 1u, kCacheLine);
    if (!kv_autotune_scratch_) {
        format_arena_shortfall(last_err_, sizeof(last_err_), arena_, "KV autotune scratch");
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }
    if (!ard_.init(hp_.n_layers + hp_.nextn_predict_layers, cfg_.ard_mode, cfg_.ard_budget_eps, arena_)) {
        format_arena_shortfall(last_err_, sizeof(last_err_), arena_, "ARD superblock directory");
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }

    if (hp_.is_moe()) {
        if (!expert_idx_.init(gguf_, hp_, arena_)) {
            return MOKSHA_ERR_BAD_GGUF;
        }
        if (cfg_.bitplane_sidecar_path && cfg_.bitplane_sidecar_path[0]) {
            if (!expert_idx_.attach_sidecar(cfg_.bitplane_sidecar_path, try_direct,
                                            gguf_.model_hash(), gguf_.quant_hash())) {
                std::snprintf(last_err_, sizeof(last_err_), "Invalid or mismatched .moksha.bp sidecar: %s",
                              cfg_.bitplane_sidecar_path);
                return MOKSHA_ERR_IO;
            }
        }
        const uint32_t n_log = cfg_.n_logical_experts ? cfg_.n_logical_experts : (hp_.n_experts_used * 2);
        if (!logical_cache_.init(hp_, n_log, cfg_.routing_beta, arena_)) {
            format_arena_shortfall(last_err_, sizeof(last_err_), arena_, "logical expert cache");
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
        const uint32_t io_t = cfg_.n_io_threads ? cfg_.n_io_threads : 2u;
        ExpertPolicyConfig epc{};
        epc.enable_temporal  = (cfg_.expert_policy_mask & 1u) != 0;
        epc.enable_balancing = (cfg_.expert_policy_mask & 2u) != 0;
        epc.enable_admission = (cfg_.expert_policy_mask & 4u) != 0;
        // M1b (bit4): alternative victim key -- read age above heat. Requires balancing
        // to be on, because it is the same victim_cost function.
        epc.band_heat_under_age = (cfg_.expert_policy_mask & 16u) != 0;
        // M5 (bit3): forward/next-use victim selection. Turned on after the store is
        // initialised, because it needs n_layers_ x n_experts_ to size its stamp table.
        const bool want_forward_victim = (cfg_.expert_policy_mask & 8u) != 0;
        epc.pinned_experts   = cfg_.expert_policy_pins;
        // (E) Resident substitution configuration. Set BEFORE the store is initialised,
        // because init() consumes this struct by value.
        const bool want_substitution = (cfg_.expert_substitution_floor > 0.0f) && hp_.is_moe();
        if (want_substitution) {
            epc.enable_substitution           = true;
            epc.similarity_floor              = cfg_.expert_substitution_floor;
            epc.substitution_max_weight_ratio = cfg_.expert_substitution_max_wratio;
            epc.substitution_min_hits         = 0;
        }
        const bool policy_on = (cfg_.expert_policy_mask & 7u) != 0 || epc.pinned_experts > 0 ||
                               want_substitution;
        // The fraction the store is built with must be the fraction the plan reported, or the
        // plan is describing a cache the process does not actually have. `plan` is the same
        // ArenaPlanResult moksha_plan_memory() returns, so this cannot drift from the report.
        const float slot_frac_for_store = (plan.expert_slot_fraction_used > 0.0f)
                                              ? plan.expert_slot_fraction_used
                                              : cfg_.expert_slot_fraction;
        if (!physical_store_.init(gguf_, hp_, expert_idx_, eff_regime,
                                  slot_frac_for_store, io_t, arena_,
                                  cfg_.bitplane_tail_threshold,
                                  policy_on ? &epc : nullptr)) {
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
        if (want_forward_victim) {
            // Horizon 1 tick: the lookahead covers layers cur+1..cur+2, i.e. the next
            // one or two MoE layers, which is at most a tick away. A longer horizon
            // would pin slots on a prediction that has already been consumed.
            physical_store_.enable_forward_victim(/*horizon_ticks=*/2u);
        }

        // LOOM re-injection buffer. Allocated HERE, in the arena, because the first
        // caller of note_loop_input_embedding is execute_program -- i.e. the first
        // decode step. It used to malloc there on first use, which put a heap
        // allocation on the hot path after moksha_open() and made the engine's
        // "zero post-init heap allocation" guarantee false for --loop-reinject.
        // docs/SERVER.md has always said callers allocate their own buffers before
        // the first token; the engine owes itself the same rule.
        // The loop-boundary stabiliser needs the input embedding to blend the residual
        // stream toward (damped sub-stepping). Capture it whenever looping is active,
        // not only under the explicit --loop-reinject flag: without a loop-modifier
        // scale weight, the recurrence must be damped to stay coherent, and damping
        // needs the embedding. Allocated from the static arena (sized at open), so
        // this is not a post-init heap allocation.
        if (loop_count_ > 1u) {
            loop_emb_ = arena_.alloc_array<float>(hp_.d_model ? hp_.d_model : 1u, kCacheLine);
            loop_emb_cap_ = loop_emb_ ? hp_.d_model : 0;
            if (!loop_emb_) {
                format_arena_shortfall(last_err_, sizeof(last_err_), arena_, "loop embedding bridge");
                return MOKSHA_ERR_OUT_OF_MEMORY;
            }
        }

        // ---- (E) build per-layer expert signatures ----
        //
        // Substitution compares experts by what they compute, so it needs one vector per
        // expert summarising its function. The signature is the column-mean of the
        // expert's up-projection: for input x the expert's hidden pre-activation is
        // W_up x, and sum_r W_up[r][d] is exactly sum_r <W_up[r], e_d>. Two experts with
        // parallel signatures therefore have parallel row spaces -- the cheap summary of
        // "these two emit similar values for similar inputs". It is the mean ACROSS ROWS
        // on purpose: a mean down each row would only say "do these two have the same
        // average bias", which is not the question.
        //
        // Costs one dequantise pass over every expert's up matrix at open -- the same
        // bytes the first token would have read anyway. Runs only when requested.
        // In the RESIDENT regime every expert is already mapped, so no acquisition can
        // miss and substitution can never fire. Refuse to spend a full read pass building
        // signatures that no call site will consult -- and say so, rather than reporting a
        // failure that looks like a bug.
        const bool sub_effective = want_substitution && !physical_store_.resident_regime();
        if (want_substitution && !sub_effective) {
            std::fprintf(stderr,
                         "[moksha] expert substitution inactive: model is fully resident "
                         "(no expert misses exist to substitute for). Use --regime paged to "
                         "measure it.\n");
        }
        if (sub_effective) {
            if (!build_expert_signatures()) {
                // Non-fatal by design: a failed signature build must never stop the model
                // from loading. It only forfeits the optimisation.
                std::fprintf(stderr,
                             "[moksha] expert substitution disabled: signature build failed\n");
            }
        }

        // Batch-decode MoE scratch, reserved here because the arena is frozen after
        // open() and the decode path must never allocate. Sized for the slot count the
        // caller paid for, capped at the engine's batch ceiling: a batch wider than that
        // is refused in batch_begin(), so this can never be under-sized in use.
        {
            const uint32_t bw = (cfg_.n_decode_slots < 2) ? 0u
                              : (cfg_.n_decode_slots > kMaxBatchSeqs ? kMaxBatchSeqs
                                                                     : static_cast<uint32_t>(cfg_.n_decode_slots));
            if (bw >= 2 && hp_.is_moe()) {
                const uint32_t tk    = hp_.n_experts_used;
                const uint32_t q8ks  = (hp_.n_ff_exp + QK_K - 1) / QK_K + 1;
                const uint32_t q80s  = (hp_.n_ff_exp + QK8_0 - 1) / QK8_0 + 1;
                const uint32_t dq8ks = (hp_.d_model + QK_K - 1) / QK_K + 1;
                const uint32_t dq80s = (hp_.d_model + QK8_0 - 1) / QK8_0 + 1;
                batch_moe_ws_.mid     = arena_.alloc_array<float>(
                                            static_cast<size_t>(bw) * tk * hp_.n_ff_exp);
                batch_moe_ws_.down    = arena_.alloc_array<float>(
                                            static_cast<size_t>(bw) * tk * hp_.d_model);
                batch_moe_ws_.x_q8k   = arena_.alloc_array<block_q8_K>(
                                            static_cast<size_t>(bw) * dq8ks);
                batch_moe_ws_.x_q80   = arena_.alloc_array<block_q8_0>(
                                            static_cast<size_t>(bw) * dq80s);
                batch_moe_ws_.mid_q8k = arena_.alloc_array<block_q8_K>(
                                            static_cast<size_t>(bw) * tk * q8ks);
                batch_moe_ws_.mid_q80 = arena_.alloc_array<block_q8_0>(
                                            static_cast<size_t>(bw) * tk * q80s);
                batch_had_   = arena_.alloc_array<float>(static_cast<size_t>(bw) * hp_.d_model);
                h_norm_batch_= arena_.alloc_array<float>(static_cast<size_t>(bw) * hp_.d_model);
                if (!batch_moe_ws_.mid || !batch_moe_ws_.down || !batch_moe_ws_.x_q8k ||
                    !batch_moe_ws_.x_q80 || !batch_moe_ws_.mid_q8k || !batch_moe_ws_.mid_q80 ||
                    !batch_had_ || !h_norm_batch_) {
                    return MOKSHA_ERR_OUT_OF_MEMORY;
                }
                batch_moe_ws_.width    = bw;
                batch_moe_ws_.n_ff_exp = hp_.n_ff_exp;
                batch_moe_ws_.d_model  = hp_.d_model;
                batch_moe_ws_.topk     = tk;
            }
        }

        const uint32_t max_b = (kPrefillChunk > hp_.n_experts_used) ? kPrefillChunk : hp_.n_experts_used;
        moe_ws_.exp_gate    = arena_.alloc_array<float>(static_cast<size_t>(max_b) * hp_.n_ff_exp);
        moe_ws_.exp_up      = arena_.alloc_array<float>(static_cast<size_t>(max_b) * hp_.n_ff_exp);
        moe_ws_.exp_mid     = arena_.alloc_array<float>(static_cast<size_t>(max_b) * hp_.n_ff_exp);
        moe_ws_.exp_mid_q8k = arena_.alloc_array<block_q8_K>(static_cast<size_t>(max_b) * ((hp_.n_ff_exp + 255) / 256 + 1));
        moe_ws_.exp_mid_q80 = arena_.alloc_array<block_q8_0>(static_cast<size_t>(max_b) * ((hp_.n_ff_exp + 31) / 32 + 1));
        moe_ws_.exp_down    = arena_.alloc_array<float>(static_cast<size_t>(max_b) * hp_.d_model);
        moe_ws_.x_q8k       = arena_.alloc_array<block_q8_K>(static_cast<size_t>(kPrefillChunk) * ((hp_.d_model + 255) / 256 + 1));
        moe_ws_.x_q80       = arena_.alloc_array<block_q8_0>(static_cast<size_t>(kPrefillChunk) * ((hp_.d_model + 31) / 32 + 1));
        if (!moe_ws_.exp_mid || !moe_ws_.exp_down || !moe_ws_.x_q80) {
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
    }

    // ------------------------------------------------------------------------
    // Tensor accounting: name anything in the file that nothing read.
    //
    // Everything above proves the tensors the engine WANTED were present and shaped
    // right. None of it notices a tensor the engine never asked for. A checkpoint that
    // carries an attention indexer, a renamed projection or an extra norm loads
    // cleanly, runs, and computes a different model -- and `deepseek32` is a live
    // example: its tag binds the V2/V3 path and its sparse-attention tensors are
    // silently inert.
    //
    // This does not refuse the file: an unread tensor is not proof of a broken
    // checkpoint (quantisers leave metadata tensors behind, and this engine
    // deliberately does not implement everything). Naming them turns "silently
    // wrong" into "loudly partial", which is the difference between a bug report and
    // a wrong answer. Appended to the existing warning buffer so there is one channel.
    //
    // Placed AFTER expert-index construction, because that stage is the last thing in
    // open() that asks the index for a name: an expert stack is read through
    // ExpertIndex, by byte range, never through find_tensor(). Running the audit before
    // it reported every healthy MoE file's expert tensors as unread -- a false alarm on
    // a correct checkpoint is the one outcome a warning like this cannot afford, and
    // Gate AD1 caught it.
    //
    // The test is "asked, not bound", and that is deliberate: find_tensor records the
    // question. A tensor that was asked for and then refused is the business of the
    // error path; a tensor nobody asked for is the business of this audit, and only the
    // second one can be a spelling this engine does not know.
    // ------------------------------------------------------------------------
    {
        const size_t used_now = std::strlen(open_warn_);
        if (used_now + 1 < sizeof(open_warn_)) {
            audit_tensor_consumption(gguf_, hp_, last_err_,
                                     open_warn_ + used_now,
                                     sizeof(open_warn_) - used_now);
        }
    }

    const uint32_t vd      = hp_.eff_v_head_dim();
    const uint32_t q_dim   = hp_.n_heads * hp_.head_dim;
    const uint32_t k_dim   = hp_.n_kv_heads * hp_.head_dim;
    const uint32_t v_dim   = hp_.n_kv_heads * vd;
    const uint32_t ao_dim  = hp_.n_heads * vd;
    const uint32_t g_qdim  = (hp_.ssm_dt_rank > 0) ? (hp_.gdn_n_k_heads() * hp_.gdn_k_head_dim()) : q_dim;
    const uint32_t g_kdim  = (hp_.ssm_dt_rank > 0) ? (hp_.gdn_n_k_heads() * hp_.gdn_k_head_dim()) : k_dim;
    const uint32_t g_vdim  = (hp_.ssm_dt_rank > 0) ? (hp_.gdn_n_v_heads() * hp_.gdn_v_head_dim()) : v_dim;
    const uint32_t g_zdim  = (hp_.ssm_dt_rank > 0) ? (hp_.gdn_n_v_heads() * hp_.gdn_v_head_dim()) : ao_dim;
    const uint32_t max_q   = (2 * q_dim > g_qdim) ? (2 * q_dim) : g_qdim;
    const uint32_t max_k   = (k_dim > g_kdim) ? k_dim : g_kdim;
    const uint32_t max_v   = (v_dim > g_vdim) ? v_dim : g_vdim;
    const uint32_t max_ao  = (ao_dim > g_zdim) ? ao_dim : g_zdim;
    const uint32_t max_ff  = (hp_.n_ff > hp_.n_ff_exp) ? hp_.n_ff : hp_.n_ff_exp;
    uint32_t       max_act = hp_.d_model * 2;
    for (uint32_t x : {max_ff, max_q, max_ao, hp_.q_lora_rank, hp_.kv_lora_rank + hp_.qk_rope_head_dim}) {
        if (x > max_act) max_act = x;
    }

    h_cur_        = arena_.alloc_array<float>(hp_.d_model);
    h_pre_norm_   = arena_.alloc_array<float>(hp_.d_model);
    h_norm_       = arena_.alloc_array<float>(hp_.d_model);
    had_buf_      = arena_.alloc_array<float>(max_act + 64);
    nextn_cat_    = arena_.alloc_array<float>(2 * hp_.d_model);
    nextn_h_      = arena_.alloc_array<float>(hp_.d_model);
    qg_buf_       = arena_.alloc_array<float>(max_q);
    q_buf_        = arena_.alloc_array<float>(max_q);
    k_buf_        = arena_.alloc_array<float>(max_k);
    v_buf_        = arena_.alloc_array<float>(max_v);
    z_gate_buf_   = arena_.alloc_array<float>(max_ao > q_dim ? max_ao : q_dim);
    mla_latent_   = arena_.alloc_array<float>((hp_.q_lora_rank > hp_.kv_lora_rank ? hp_.q_lora_rank : hp_.kv_lora_rank) + hp_.qk_rope_head_dim + 64);
    mla_kv_up_    = arena_.alloc_array<float>(static_cast<size_t>(hp_.n_kv_heads) * (hp_.qk_nope_head_dim + vd) + 64);
    gdn_conv_buf_ = arena_.alloc_array<float>(g_qdim + g_kdim + g_vdim + g_zdim + 64);
    attn_out_     = arena_.alloc_array<float>(max_ao > q_dim ? max_ao : q_dim);
    if (hp_.mamba2_d_inner > 0) {
        // Fused projection (z | x | B | C | dt) followed in the same buffer by the scan
        // read-out, so one allocation carries both halves of mamba2_step.
        const uint32_t m2_grp  = hp_.mamba2_n_group ? hp_.mamba2_n_group : 1u;
        const uint32_t m2_proj = 2u * hp_.mamba2_d_inner + 2u * m2_grp * hp_.mamba2_d_state +
                                 hp_.mamba2_n_head;
        // m2_out_ must be sized to the WIDER of {d_model, mamba2_d_inner}: ssm_out maps
        // d_inner -> d_model, so on Falcon-H1 (768 -> 512) a d_model-sized destination is
        // 256 floats short and the GEMV writes past the end of it.
        const uint32_t m2_out_w = (hp_.mamba2_d_inner > hp_.d_model) ? hp_.mamba2_d_inner
                                                                     : hp_.d_model;
        m2_buf_ = arena_.alloc_array<float>(static_cast<size_t>(m2_proj) + hp_.mamba2_d_inner +
                                            m2_out_w + 64);
        m2_out_ = m2_buf_ + m2_proj + hp_.mamba2_d_inner;
        if (!m2_buf_) return MOKSHA_ERR_OUT_OF_MEMORY;
    }
    proj_out_     = arena_.alloc_array<float>(hp_.d_model);
    ffn_gate_     = arena_.alloc_array<float>(max_ff ? max_ff : hp_.d_model);
    ffn_up_       = arena_.alloc_array<float>(max_ff ? max_ff : hp_.d_model);
    ffn_out_      = arena_.alloc_array<float>(hp_.d_model);
    router_lgt_   = arena_.alloc_array<float>(
        static_cast<size_t>(kPrefillChunk) *
        ((hp_.n_experts + hp_.n_null_experts) ? (hp_.n_experts + hp_.n_null_experts) : 16), 256);
    logits_buf_   = arena_.alloc_array<float>(hp_.n_vocab);
    act_q8k_      = arena_.alloc_array<block_q8_K>((max_act + QK_K - 1) / QK_K + 2);
    act_q80_      = arena_.alloc_array<block_q8_0>((max_act + QK8_0 - 1) / QK8_0 + 2);
    sample_cands_ = arena_.alloc_array<CandToken>(hp_.n_vocab);

    const uint32_t eff_ff = max_ff ? max_ff : hp_.d_model;
    pf_h_         = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * hp_.d_model, 256);
    pf_h_prev_    = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * hp_.d_model, 256);
    pf_ffn_in_    = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * (2 * hp_.d_model), 256);
    pf_ffn_out_   = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * hp_.d_model, 256);
    pf_q_         = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * max_q, 256);
    pf_k_         = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * max_k, 256);
    pf_v_         = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * max_v, 256);
    pf_z_gate_    = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * (max_ao > q_dim ? max_ao : q_dim), 256);
    pf_attn_out_  = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * (max_ao > q_dim ? max_ao : q_dim), 256);
    pf_ffn_gate_  = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * eff_ff, 256);
    pf_ffn_up_    = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * eff_ff, 256);
    pf_q8k_       = arena_.alloc_array<block_q8_K>(static_cast<size_t>(kPrefillChunk) * ((max_act + QK_K - 1) / QK_K + 2));
    pf_q80_       = arena_.alloc_array<block_q8_0>(static_cast<size_t>(kPrefillChunk) * ((max_act + QK8_0 - 1) / QK8_0 + 2));
    spec_h_norm_  = arena_.alloc_array<float>(static_cast<size_t>(kMaxSpecBatch) * hp_.d_model, 256);
    spec_logits_  = arena_.alloc_array<float>(static_cast<size_t>(kMaxSpecBatch) * hp_.n_vocab, 256);
    pf_routes_    = arena_.alloc_array<SelectedExpert>(static_cast<size_t>(kPrefillChunk) *
                                                       (hp_.n_experts_used ? hp_.n_experts_used : 1));

    tok_hist_cap_ = max_seq;
    tok_hist_     = arena_.alloc_array<int32_t>(tok_hist_cap_);
    nextn_kv_pos_ = 0;

    route_cap_    = hp_.is_moe() ? (static_cast<size_t>(max_seq) * hp_.n_layers * hp_.n_experts_used) : 64;
    route_trace_  = arena_.alloc_array<uint16_t>(route_cap_);

    std::memset(secant_head_, 0, sizeof(secant_head_));
    std::memset(secant_cnt_, 0, sizeof(secant_cnt_));
    lm_cluster_ready_ = false;
    n_lm_clusters_    = 0;

    if (dense_store_.enabled()) {
        // Must cover EVERY (pass, layer) pair the execution path can key on -- see
        // secant_slot(). Sizing this per single pass is what caused the loop_count>1
        // overrun (up to 120 MiB past a 16 KiB array at loop_count=32).
        const size_t sec_slots = secant_slots_for(hp_.n_layers, loop_count_);
        secant_cap_slots_ = sec_slots;
        secant_u_     = arena_.alloc_array<float>(sec_slots * hp_.d_model, 64);
        secant_v_     = arena_.alloc_array<float>(sec_slots * hp_.d_model, 64);
        secant_xnorm_ = arena_.alloc_array<float>(sec_slots, 64);
        if (!secant_u_ || !secant_v_ || !secant_xnorm_) {
            std::snprintf(last_err_, sizeof(last_err_), "StaticArena exhausted allocating RAM-Spine secants");
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
    }

    const bool paged_spec = cfg_.enable_speculative &&
                            (dense_store_.enabled() || (hp_.is_moe() && !physical_store_.is_zero_copy_resident()));
    if (paged_spec && hp_.n_vocab >= 4096 && (hp_.d_model % QK8_0) == 0) {
        n_lm_clusters_     = (hp_.n_vocab + kLmClusterSize - 1) / kLmClusterSize;
        lm_cluster_q8_     = arena_.alloc_array<block_q8_0>(static_cast<size_t>(n_lm_clusters_) * (hp_.d_model / QK8_0));
        lm_cluster_scores_ = arena_.alloc_array<float>(n_lm_clusters_, 64);
        if (!lm_cluster_q8_ || !lm_cluster_scores_) {
            n_lm_clusters_     = 0;
            lm_cluster_q8_     = nullptr;
            lm_cluster_scores_ = nullptr;
        }
    }

    if (arena_.had_oom() || !h_cur_ || !h_pre_norm_ || !had_buf_ || !logits_buf_ ||
        !act_q8k_ || !act_q80_ || !sample_cands_ || !pf_h_ || !pf_q_ || !pf_ffn_gate_ ||
        !pf_q8k_ || !pf_q80_ || !spec_h_norm_ || !spec_logits_ || !tok_hist_ || !route_trace_) {
        std::snprintf(last_err_, sizeof(last_err_), "StaticArena exhausted during engine open");
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }

    if (cfg_.enable_vulkan_uma) {
        (void)init_vulkan_uma(&vk_ctx_, arena_.base(), arena_.capacity());
    }

    if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
        (void)drafter_cap_.init(cfg_.drafter_log_dir, hp_.d_model, gguf_.model_hash(),
                                gguf_.quant_hash(), cfg_.session_no_log);
    }

    std::memset(&stats_, 0, sizeof(stats_));
    stats_.arena_bytes_used     = arena_.used();
    stats_.arena_bytes_capacity = arena_.capacity();

    if (cfg_.telemetry_jsonl_path) {
        if (tlog_.open(cfg_.telemetry_jsonl_path)) {
            tlog_.log_open_event(gguf_path, cpu_, cfg_, arena_.capacity(),
                                 physical_store_.uses_kernel_io_ring());
        }
    }

    // FREEZE ARENA! Zero dynamic allocations permitted on the hot path from here onward!
    arena_.freeze();
    trace::open(hp_);

    // Optional: lock the StaticArena in physical memory so hot weights and workspace
    // never incur a page fault. On a 32 MB L3 cache Zen 3, keeping the resident
    // weight slots pinned means they stay cache-resident across decode steps.
    if (cfg_.mlock_arena && arena_.base() && arena_.capacity() > 0) {
        if (!pal::vm_lock(arena_.base(), arena_.capacity())) {
            std::fprintf(stderr,
                "[moksha] WARNING: --mlock failed (RLIMIT_MEMLOCK too low?). "
                "Run 'ulimit -l unlimited' or set a higher soft limit. Continuing without locking.\n");
        }
    }
    return MOKSHA_OK;
}

void MokshaEngine::close() noexcept {
    trace::close();
    if (arena_.capacity() > 0) {
        moksha_stats_t snap;
        get_stats(&snap);
        tlog_.log_summary_event(snap);
    }
    tlog_.close();
    drafter_cap_.shutdown();
    pool_.shutdown();
    dense_store_.shutdown();
    physical_store_.shutdown();
    expert_idx_.close_sidecar();
    shutdown_vulkan_uma(&vk_ctx_);
    gguf_.close();
    // Arena-backed since the move into open(); the StaticArena owns the memory,
    // so this only drops the pointer. It must NOT be std::free()d.
    loop_emb_     = nullptr;
    loop_emb_cap_ = 0;
    arena_.release();
    tok_hist_len_ = 0;
    tok_hist_len_ = 0;
    nextn_kv_pos_ = 0;
    route_len_    = 0;
    gen_steps_    = 0;
}

void MokshaEngine::lookup_token_embd(const TensorBinding& emb, bool had_inv, int32_t token,
                                     float* dst) noexcept {
    const uint32_t u_tok = (token >= 0 && static_cast<uint32_t>(token) < hp_.n_vocab)
                               ? static_cast<uint32_t>(token)
                               : 0u;
    // R1: when the binding streams this tensor, take the row from its ring. The
    // ring dequantizes through the same kernel with the same arguments, so the row
    // is byte-identical to the resident path below (Gate AH proves that for every
    // row of a fixture). A failed read returns nullptr and falls through to the
    // resident path, which can only happen when that path is still valid.
    if (bindings_.emb_streamed && &emb == &bindings_.tok_embd) {
        if (const float* r = bindings_.emb_stream.lookup(emb.type, emb.rows, emb.ptr, u_tok,
                                                         kernels_)) {
            std::memcpy(dst, r, static_cast<size_t>(hp_.d_model) * sizeof(float));
            if (had_inv && hp_.hadamard.enabled) {
                prism_fwht_inverse_inplace(dst, hp_.d_model, hp_.hadamard.block_size,
                                           hp_.hadamard.find_signs(hp_.d_model));
            }
            return;
        }
    }
    const size_t rb  = ggml_row_bytes(emb.type, hp_.d_model);
    const void*  row = static_cast<const uint8_t*>(emb.ptr) + static_cast<size_t>(u_tok) * rb;
    kernels_.dequant_row(emb.type, row, dst, hp_.d_model);
    if (had_inv && hp_.hadamard.enabled) {
        prism_fwht_inverse_inplace(dst, hp_.d_model, hp_.hadamard.block_size,
                                   hp_.hadamard.find_signs(hp_.d_model));
    }
}

const float* MokshaEngine::prepare_act_for_weights(const float* x_in, uint32_t k,
                                                   bool hadamard_fwd, bool gdn_v_grouped,
                                                   bool need_q8k, bool need_q80,
                                                   uint64_t* out_zero_words) noexcept {
    const float* x_eff = x_in;
    if (hadamard_fwd && hp_.hadamard.enabled) {
        const uint32_t p_nk = gdn_v_grouped ? hp_.gdn_n_k_heads() : 0u;
        const uint32_t p_nv = gdn_v_grouped ? hp_.gdn_n_v_heads() : 0u;
        prism_fwht_forward(x_in, had_buf_, k, hp_.hadamard.block_size,
                           hp_.hadamard.find_signs(k), p_nk, p_nv);
        x_eff = had_buf_;
    }
    if (out_zero_words) {
        out_zero_words[0] = out_zero_words[1] = out_zero_words[2] = out_zero_words[3] = 0ULL;
    }
    const bool z_q8k = (out_zero_words != nullptr) && !need_q80;
    if ((k % QK_K == 0) && (need_q8k || z_q8k)) {
        if (!z_q8k || k <= 16384) {
            kernels_.quantize_q8_K(x_eff, act_q8k_, k, z_q8k ? &out_zero_words[0] : nullptr, nullptr);
        } else {
            for (uint32_t c = 0; c * 16384 < k; ++c) {
                const uint32_t off = c * 16384;
                const uint32_t ck  = (off + 16384 <= k) ? 16384 : (k - off);
                kernels_.quantize_q8_K(x_eff + off, act_q8k_ + c * 64, ck,
                                       (c < 4) ? &out_zero_words[c] : nullptr, nullptr);
            }
        }
    }
    if ((k % QK8_0 == 0) && need_q80) {
        const bool z_q80 = (!need_q8k && out_zero_words != nullptr);
        if (!z_q80 || k <= 16384) {
            kernels_.quantize_q8_0(x_eff, act_q80_, k, z_q80 ? &out_zero_words[0] : nullptr);
        } else {
            for (uint32_t c = 0; c * 16384 < k; ++c) {
                const uint32_t off = c * 16384;
                const uint32_t ck  = (off + 16384 <= k) ? 16384 : (k - off);
                kernels_.quantize_q8_0(x_eff + off, act_q80_ + c * 512, ck,
                                       (c < 4) ? &out_zero_words[c] : nullptr);
            }
        }
    }
    return x_eff;
}

void MokshaEngine::parallel_gemv(const TensorBinding& w, const float* x_f32,
                                 const block_q8_K* x_q8k, const block_q8_0* x_q80,
                                 float* y_out, const uint64_t* exact_zero_words) noexcept {
    struct GemvCtx {
        const KernelTable*   kernels;
        const TensorBinding* w;
        const float*         x_f32;
        const block_q8_K*    x_q8k;
        const block_q8_0*    x_q80;
        float*               y_out;
        const uint64_t*      exact_zero_words;
        uint32_t             rows_per_tile;
        size_t               row_bytes;
    };

    const uint32_t tile_r  = (w.rows >= 256) ? 64u : 16u;
    const uint32_t n_tiles = (w.rows + tile_r - 1) / tile_r;
    GemvCtx ctx{&kernels_, &w, x_f32, x_q8k, x_q80, y_out, exact_zero_words,
                tile_r, ggml_row_bytes(w.type, w.cols)};
    g_ephase.gemv_bytes += static_cast<uint64_t>(ctx.row_bytes) * w.rows;
    g_ephase.gemv_calls += 1;

    auto fn = [](uint32_t tile_idx, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<GemvCtx*>(raw);
        const uint32_t r0 = tile_idx * c->rows_per_tile;
        if (r0 >= c->w->rows) return;
        const uint32_t nr = (r0 + c->rows_per_tile <= c->w->rows) ? c->rows_per_tile : (c->w->rows - r0);
        const void* w_sub = static_cast<const uint8_t*>(c->w->ptr) + static_cast<size_t>(r0) * c->row_bytes;
        gemv_rows_mask256(*c->kernels, c->w->type, w_sub, c->x_f32, c->x_q8k, c->x_q80,
                          c->y_out + r0, nr, c->w->cols, c->exact_zero_words, false);
    };

    pool_.parallel_for_tiles(n_tiles, fn, &ctx);
}

void MokshaEngine::parallel_gemv_qkv(const TensorBinding& wq, float* yq,
                                     const TensorBinding& wk, float* yk,
                                     const TensorBinding& wv, float* yv,
                                     const float* x_f32, const block_q8_K* x_q8k,
                                     const block_q8_0* x_q80) noexcept {
    struct QkvGemvCtx {
        const KernelTable*   kernels;
        const TensorBinding* wq;
        const TensorBinding* wk;
        const TensorBinding* wv;
        float*               yq;
        float*               yk;
        float*               yv;
        const float*         x_f32;
        const block_q8_K*    x_q8k;
        const block_q8_0*    x_q80;
        uint32_t             tr_q, nt_q;
        uint32_t             tr_k, nt_k;
        uint32_t             tr_v, nt_v;
        size_t               rb_q, rb_k, rb_v;
    };

    const uint32_t tr_q = (wq.rows >= 256) ? 64u : 16u;
    const uint32_t tr_k = (wk.rows >= 256) ? 64u : 16u;
    const uint32_t tr_v = (wv.rows >= 256) ? 64u : 16u;
    const uint32_t nt_q = (wq.rows + tr_q - 1) / tr_q;
    const uint32_t nt_k = (wk.rows + tr_k - 1) / tr_k;
    const uint32_t nt_v = (wv.rows + tr_v - 1) / tr_v;

    QkvGemvCtx ctx{
        &kernels_, &wq, &wk, &wv, yq, yk, yv, x_f32, x_q8k, x_q80,
        tr_q, nt_q, tr_k, nt_k, tr_v, nt_v,
        ggml_row_bytes(wq.type, wq.cols),
        ggml_row_bytes(wk.type, wk.cols),
        ggml_row_bytes(wv.type, wv.cols)
    };
    g_ephase.gemv_bytes += (uint64_t)ctx.rb_q * wq.rows + (uint64_t)ctx.rb_k * wk.rows + (uint64_t)ctx.rb_v * wv.rows;
    g_ephase.gemv_calls += 3;

    auto fn = [](uint32_t flat_idx, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<QkvGemvCtx*>(raw);
        const TensorBinding* w   = nullptr;
        float*               dst = nullptr;
        uint32_t             t_i = 0, tr = 0;
        size_t               rb  = 0;

        if (flat_idx < c->nt_q) {
            w = c->wq; dst = c->yq; t_i = flat_idx; tr = c->tr_q; rb = c->rb_q;
        } else if (flat_idx < c->nt_q + c->nt_k) {
            w = c->wk; dst = c->yk; t_i = flat_idx - c->nt_q; tr = c->tr_k; rb = c->rb_k;
        } else {
            w = c->wv; dst = c->yv; t_i = flat_idx - c->nt_q - c->nt_k; tr = c->tr_v; rb = c->rb_v;
        }

        const uint32_t r0 = t_i * tr;
        if (r0 >= w->rows) return;
        const uint32_t nr    = (r0 + tr <= w->rows) ? tr : (w->rows - r0);
        const void*    w_sub = static_cast<const uint8_t*>(w->ptr) + static_cast<size_t>(r0) * rb;
        c->kernels->gemv_rows(w->type, w_sub, c->x_f32, c->x_q8k, c->x_q80,
                              dst + r0, nr, w->cols, 0ULL, false);
    };

    pool_.parallel_for_tiles(nt_q + nt_k + nt_v, fn, &ctx);
}

void MokshaEngine::parallel_fused_gate_up(const TensorBinding& w_gate, const TensorBinding& w_up,
                                          ActKind act, const float* x_f32, const block_q8_K* x_q8k,
                                          const block_q8_0* x_q80, float* y_mid) noexcept {
    struct FusedUpCtx {
        const KernelTable*   kernels;
        const TensorBinding* w_gate;
        const TensorBinding* w_up;
        ActKind              act;
        const float*         x_f32;
        const block_q8_K*    x_q8k;
        const block_q8_0*    x_q80;
        float*               y_mid;
        uint32_t             tile_r;
        size_t               rb_gate;
        size_t               rb_up;
    };

    const uint32_t tile_r  = (w_up.rows >= 256) ? 64u : 16u;
    const uint32_t n_tiles = (w_up.rows + tile_r - 1) / tile_r;
    FusedUpCtx ctx{
        &kernels_, &w_gate, &w_up, act, x_f32, x_q8k, x_q80, y_mid, tile_r,
        w_gate.ptr ? ggml_row_bytes(w_gate.type, w_gate.cols) : 0,
        ggml_row_bytes(w_up.type, w_up.cols)
    };

    auto fn = [](uint32_t tile_idx, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<FusedUpCtx*>(raw);
        const uint32_t r0 = tile_idx * c->tile_r;
        if (r0 >= c->w_up->rows) return;
        const uint32_t nr     = (r0 + c->tile_r <= c->w_up->rows) ? c->tile_r : (c->w_up->rows - r0);
        const void*    up_sub = static_cast<const uint8_t*>(c->w_up->ptr) + static_cast<size_t>(r0) * c->rb_up;
        const void*    g_sub  = c->w_gate->ptr
                                    ? (static_cast<const uint8_t*>(c->w_gate->ptr) + static_cast<size_t>(r0) * c->rb_gate)
                                    : nullptr;
        c->kernels->fused_gate_up(*c->kernels, c->w_gate->type, g_sub, c->w_up->type, up_sub,
                                  c->x_f32, c->x_q8k, c->x_q80, c->act, c->y_mid + r0,
                                  nr, c->w_up->cols, 0ULL, false);
    };

    pool_.parallel_for_tiles(n_tiles, fn, &ctx);
}

void MokshaEngine::parallel_gemm(const TensorBinding& w, const float* X_f32, uint32_t x_stride,
                                 const block_q8_K* X_q8k, const block_q8_0* X_q80,
                                 float* Y_out, uint32_t y_stride, uint32_t B,
                                 const uint64_t* zero_masks) noexcept {
    // ------------------------------------------------------------------
    // Bit-exact batch: call the SAME gemv kernel the single-sequence path calls,
    // once per sequence, instead of the fused batch kernel.
    //
    // The fused kernels (avx2_gemm_batch_rows / arm_gemm_batch_rows) accumulate
    // differently from gemv_rows -- they sum whole rows into a scalar per sub-block
    // rather than per-lane partials. On x86 that happens to round identically to
    // gemv_rows, so Gate G9 was bit-exact for weeks; on ARM dotprod it does not, and
    // CI reported a 3.98e-02 logit difference. A gate that passes on one ISA and
    // fails on another because of summation order is a bad gate: it asserts a
    // property of the compiler, not of the batching design.
    //
    // So the guarantee is now structural rather than numerical. batching shares the
    // WEIGHT READ (one acquire_layer per layer, which is where every cold byte comes
    // from); it does not re-associate the arithmetic. Sequences remain bit-identical
    // to running alone on every backend, including a future one.
    //
    // Prefill is deliberately NOT routed here: it uses large chunks (up to 32 rows)
    // where the fused kernel is a genuine compute win and correctness is measured
    // against a single chunked pass anyway.
    // ------------------------------------------------------------------
    if (B > 1 && exact_batch_) {
        const size_t q8k_stride = (w.cols % QK_K == 0) ? (w.cols / QK_K) : 0;
        const size_t q80_stride = (w.cols % QK8_0 == 0) ? (w.cols / QK8_0) : 0;
        for (uint32_t b = 0; b < B; ++b) {
            kernels_.gemv_rows(w.type, w.ptr,
                               X_f32 ? (X_f32 + static_cast<size_t>(b) * x_stride) : nullptr,
                               X_q8k ? (X_q8k + b * q8k_stride) : nullptr,
                               X_q80 ? (X_q80 + b * q80_stride) : nullptr,
                               Y_out + static_cast<size_t>(b) * y_stride, w.rows, w.cols,
                               zero_masks ? zero_masks[b] : 0ULL, false);
        }
        return;
    }

    if (w.type == GgmlType::F32 && !zero_masks && x_stride == w.cols && y_stride == w.rows &&
        should_offload_batch_to_uma(vk_ctx_, B)) {
        if (dispatch_uma_prefill_f32_gemm(&vk_ctx_, static_cast<const float*>(w.ptr),
                                          X_f32, Y_out, w.rows, B, w.cols, &pool_)) {
            return;
        }
    }

    struct GemmCtx {
        const KernelTable*   kernels;
        const TensorBinding* w;
        const float*         X_f32;
        uint32_t             x_stride;
        const block_q8_K*    X_q8k;
        const block_q8_0*    X_q80;
        float*               Y_out;
        uint32_t             y_stride;
        uint32_t             B;
        const uint64_t*      zero_masks;
        uint32_t             tile_r;
        size_t               rb;
    };

    const uint32_t tile_r  = (w.rows >= 256) ? 64u : 16u;
    const uint32_t n_tiles = (w.rows + tile_r - 1) / tile_r;
    GemmCtx ctx{&kernels_, &w, X_f32, x_stride, X_q8k, X_q80, Y_out, y_stride, B,
                zero_masks, tile_r, ggml_row_bytes(w.type, w.cols)};

    auto fn = [](uint32_t tile_idx, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<GemmCtx*>(raw);
        const uint32_t r0 = tile_idx * c->tile_r;
        if (r0 >= c->w->rows) return;
        const uint32_t nr    = (r0 + c->tile_r <= c->w->rows) ? c->tile_r : (c->w->rows - r0);
        const void*    w_sub = static_cast<const uint8_t*>(c->w->ptr) + static_cast<size_t>(r0) * c->rb;
        gemm_batch_rows(*c->kernels, c->w->type, w_sub, c->X_f32, c->x_stride,
                        c->X_q8k, c->X_q80, c->Y_out + r0, c->y_stride,
                        c->B, nr, c->w->cols, c->zero_masks);
    };

    pool_.parallel_for_tiles(n_tiles, fn, &ctx);
}

void MokshaEngine::parallel_gemm_qkv(const TensorBinding& wq, float* Yq, uint32_t yq_stride,
                                     const TensorBinding& wk, float* Yk, uint32_t yk_stride,
                                     const TensorBinding& wv, float* Yv, uint32_t yv_stride,
                                     const float* X_f32, uint32_t x_stride,
                                     const block_q8_K* X_q8k, const block_q8_0* X_q80,
                                     uint32_t B) noexcept {
    struct QkvGemmCtx {
        const KernelTable*   kernels;
        const TensorBinding* wq;
        const TensorBinding* wk;
        const TensorBinding* wv;
        float*               Yq;
        float*               Yk;
        float*               Yv;
        uint32_t             yqs, yks, yvs;
        const float*         X_f32;
        uint32_t             x_stride;
        const block_q8_K*    X_q8k;
        const block_q8_0*    X_q80;
        uint32_t             B;
        uint32_t             tr_q, nt_q;
        uint32_t             tr_k, nt_k;
        uint32_t             tr_v, nt_v;
        size_t               rb_q, rb_k, rb_v;
    };

    const uint32_t tr_q = (wq.rows >= 256) ? 64u : 16u;
    const uint32_t tr_k = (wk.rows >= 256) ? 64u : 16u;
    const uint32_t tr_v = (wv.rows >= 256) ? 64u : 16u;
    const uint32_t nt_q = (wq.rows + tr_q - 1) / tr_q;
    const uint32_t nt_k = (wk.rows + tr_k - 1) / tr_k;
    const uint32_t nt_v = (wv.rows + tr_v - 1) / tr_v;

    QkvGemmCtx ctx{
        &kernels_, &wq, &wk, &wv, Yq, Yk, Yv, yq_stride, yk_stride, yv_stride,
        X_f32, x_stride, X_q8k, X_q80, B,
        tr_q, nt_q, tr_k, nt_k, tr_v, nt_v,
        ggml_row_bytes(wq.type, wq.cols),
        ggml_row_bytes(wk.type, wk.cols),
        ggml_row_bytes(wv.type, wv.cols)
    };

    // Bit-exact batch (see parallel_gemm for the full rationale): q/k/v use the same
    // gemv_rows kernel as the single-sequence path, so decode logits stay identical
    // across backends. The weight rows are already resident, so nothing is re-read.
    if (B > 1 && exact_batch_) {
        struct QkvTriple { const TensorBinding* w; float* y; uint32_t ys; };
        const QkvTriple trips[3] = {{&wq, Yq, yq_stride}, {&wk, Yk, yk_stride}, {&wv, Yv, yv_stride}};
        for (const QkvTriple& t : trips) {
            if (!t.w->ptr) continue;
            const size_t q8k_stride = (t.w->cols % QK_K == 0) ? (t.w->cols / QK_K) : 0;
            const size_t q80_stride = (t.w->cols % QK8_0 == 0) ? (t.w->cols / QK8_0) : 0;
            for (uint32_t b = 0; b < B; ++b) {
                kernels_.gemv_rows(t.w->type, t.w->ptr,
                                   X_f32 ? (X_f32 + static_cast<size_t>(b) * x_stride) : nullptr,
                                   X_q8k ? (X_q8k + b * q8k_stride) : nullptr,
                                   X_q80 ? (X_q80 + b * q80_stride) : nullptr,
                                   t.y + static_cast<size_t>(b) * t.ys, t.w->rows, t.w->cols,
                                   0ULL, false);
            }
        }
        return;
    }

    auto fn = [](uint32_t flat_idx, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<QkvGemmCtx*>(raw);
        const TensorBinding* w   = nullptr;
        float*               dst = nullptr;
        uint32_t             ys  = 0, t_i = 0, tr = 0;
        size_t               rb  = 0;

        if (flat_idx < c->nt_q) {
            w = c->wq; dst = c->Yq; ys = c->yqs; t_i = flat_idx; tr = c->tr_q; rb = c->rb_q;
        } else if (flat_idx < c->nt_q + c->nt_k) {
            w = c->wk; dst = c->Yk; ys = c->yks; t_i = flat_idx - c->nt_q; tr = c->tr_k; rb = c->rb_k;
        } else {
            w = c->wv; dst = c->Yv; ys = c->yvs; t_i = flat_idx - c->nt_q - c->nt_k; tr = c->tr_v; rb = c->rb_v;
        }

        const uint32_t r0 = t_i * tr;
        if (r0 >= w->rows) return;
        const uint32_t nr    = (r0 + tr <= w->rows) ? tr : (w->rows - r0);
        const void*    w_sub = static_cast<const uint8_t*>(w->ptr) + static_cast<size_t>(r0) * rb;
        gemm_batch_rows(*c->kernels, w->type, w_sub, c->X_f32, c->x_stride,
                        c->X_q8k, c->X_q80, dst + r0, ys, c->B, nr, w->cols, nullptr);
    };

    pool_.parallel_for_tiles(nt_q + nt_k + nt_v, fn, &ctx);
}

void MokshaEngine::parallel_gemm_gate_up(const TensorBinding& w_gate, const TensorBinding& w_up,
                                         ActKind act, const float* X_f32, uint32_t x_stride,
                                         const block_q8_K* X_q8k, const block_q8_0* X_q80,
                                         float* Y_gate_out, float* Y_up_tmp, uint32_t ff_stride,
                                         uint32_t B) noexcept {
    // Same reasoning as parallel_gemm(): in a multi-sequence batch we reuse the weight
    // ROWS (already resident after one acquire_layer) but keep gemv_rows' arithmetic,
    // so every sequence's gate/up activations are bit-identical to running alone.
    if (B > 1 && exact_batch_) {
        const size_t q8k_stride = (w_up.cols % QK_K == 0) ? (w_up.cols / QK_K) : 0;
        const size_t q80_stride = (w_up.cols % QK8_0 == 0) ? (w_up.cols / QK8_0) : 0;
        for (uint32_t b = 0; b < B; ++b) {
            kernels_.gemv_rows(w_up.type, w_up.ptr,
                               X_f32 ? (X_f32 + static_cast<size_t>(b) * x_stride) : nullptr,
                               X_q8k ? (X_q8k + b * q8k_stride) : nullptr,
                               X_q80 ? (X_q80 + b * q80_stride) : nullptr,
                               Y_up_tmp + static_cast<size_t>(b) * ff_stride, w_up.rows, w_up.cols,
                               0ULL, false);
            if (w_gate.ptr) {
                kernels_.gemv_rows(w_gate.type, w_gate.ptr,
                                   X_f32 ? (X_f32 + static_cast<size_t>(b) * x_stride) : nullptr,
                                   X_q8k ? (X_q8k + b * q8k_stride) : nullptr,
                                   X_q80 ? (X_q80 + b * q80_stride) : nullptr,
                                   Y_gate_out + static_cast<size_t>(b) * ff_stride, w_gate.rows,
                                   w_gate.cols, 0ULL, false);
            }
        }
        return;
    }

    struct GateUpGemmCtx {
        const KernelTable*   kernels;
        const TensorBinding* w_gate;
        const TensorBinding* w_up;
        ActKind              act;
        const float*         X_f32;
        uint32_t             x_stride;
        const block_q8_K*    X_q8k;
        const block_q8_0*    X_q80;
        float*               Y_gate_out;
        float*               Y_up_tmp;
        uint32_t             ff_stride;
        uint32_t             B;
        uint32_t             tile_r;
        size_t               rb_gate;
        size_t               rb_up;
    };

    const uint32_t tile_r  = (w_up.rows >= 256) ? 64u : 16u;
    const uint32_t n_tiles = (w_up.rows + tile_r - 1) / tile_r;
    GateUpGemmCtx ctx{
        &kernels_, &w_gate, &w_up, act, X_f32, x_stride, X_q8k, X_q80,
        Y_gate_out, Y_up_tmp, ff_stride, B, tile_r,
        w_gate.ptr ? ggml_row_bytes(w_gate.type, w_gate.cols) : 0,
        ggml_row_bytes(w_up.type, w_up.cols)
    };

    auto fn = [](uint32_t tile_idx, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<GateUpGemmCtx*>(raw);
        const uint32_t r0 = tile_idx * c->tile_r;
        if (r0 >= c->w_up->rows) return;
        const uint32_t nr     = (r0 + c->tile_r <= c->w_up->rows) ? c->tile_r : (c->w_up->rows - r0);
        const void*    up_sub = static_cast<const uint8_t*>(c->w_up->ptr) + static_cast<size_t>(r0) * c->rb_up;
        gemm_batch_rows(*c->kernels, c->w_up->type, up_sub, c->X_f32, c->x_stride,
                        c->X_q8k, c->X_q80, c->Y_up_tmp + r0, c->ff_stride, c->B, nr, c->w_up->cols, nullptr);
        if (c->w_gate->ptr) {
            const void* g_sub = static_cast<const uint8_t*>(c->w_gate->ptr) + static_cast<size_t>(r0) * c->rb_gate;
            gemm_batch_rows(*c->kernels, c->w_gate->type, g_sub, c->X_f32, c->x_stride,
                            c->X_q8k, c->X_q80, c->Y_gate_out + r0, c->ff_stride, c->B, nr, c->w_gate->cols, nullptr);
        }
        for (uint32_t b = 0; b < c->B; ++b) {
            float* g_b = c->Y_gate_out + static_cast<size_t>(b) * c->ff_stride + r0;
            float* u_b = c->Y_up_tmp + static_cast<size_t>(b) * c->ff_stride + r0;
            if (c->w_gate->ptr) {
                c->kernels->act_fused(c->act, g_b, u_b, g_b, nr, c->kernels->swiglu_limit);
            } else if (c->act == ActKind::GELU) {
                c->kernels->act_fused(ActKind::GELU, u_b, nullptr, g_b, nr, c->kernels->swiglu_limit);
            } else {
                c->kernels->act_fused(ActKind::RELU2, u_b, u_b, g_b, nr, c->kernels->swiglu_limit);
            }
        }
    };

    pool_.parallel_for_tiles(n_tiles, fn, &ctx);
}

// Shared body of the attention layer. `read_out` selects how far it runs:
//   true  -- full layer: Q/K/V, KV store, attention read-out, output projection.
//   false -- projection half only: Q/K/V and the KV store, then return. No attention is
//            read and no output projection is applied, so the residual stream is untouched
//            while this token's KV row still gets written.
// Dynamic depth needs the second form: skipping a layer must not leave a hole in the KV
// cache, because a later token's softmax would otherwise read whatever the ring slot held
// before. The two forms are one function so the K/V path (RoPE, QK-norm, MLA up-projection,
// optional K/V biases) cannot drift between them.
bool MokshaEngine::execute_layer_attention_impl(const LayerBindings& lb, uint32_t seq_pos,
                                                const float* h_in, float* out_proj,
                                                bool read_out) noexcept {
    const uint32_t kd     = hp_.head_dim;
    const uint32_t vd     = hp_.eff_v_head_dim();
    const uint32_t q_dim  = hp_.n_heads * kd;
    const uint32_t k_dim  = hp_.n_kv_heads * kd;
    const uint32_t v_dim  = hp_.n_kv_heads * vd;
    const uint32_t ao_dim = hp_.n_heads * vd;
    uint32_t       wo_in  = ao_dim;

    { uint64_t _tn = pal::monotonic_ns(); block_norm_fn()(h_norm_, h_in, lb.attn_norm_f32, hp_.d_model, hp_.rms_eps); g_ephase.norm_ns += pal::monotonic_ns() - _tn; g_ephase.norm_calls++; }
    if (trace::enabled()) {
        trace::tensor_here("h_in_residual", lb.layer_idx, h_in, hp_.d_model);
        trace::tensor_here("attn_norm_out", lb.layer_idx, h_norm_, hp_.d_model);
    }

    if (lb.is_mla) {
        // ====================================================================
        // DeepSeek V2/V3/V4/V4.1 & Kimi-K2 Multi-Head Latent Attention (MLA)
        // ====================================================================
        if (hp_.q_lora_rank > 0) {
            const float* x_qa = prepare_act_for_weights(
                h_norm_, hp_.d_model, lb.wq_a.hadamard_fwd, false,
                ggml_uses_q8_K(lb.wq_a.type), ggml_uses_q8_0(lb.wq_a.type));
            parallel_gemv(lb.wq_a, x_qa, act_q8k_, act_q80_, mla_latent_);
            if (lb.q_a_norm_f32) {
                kernels_.rmsnorm(mla_latent_, mla_latent_, lb.q_a_norm_f32, hp_.q_lora_rank, hp_.rms_eps);
            }
            const float* x_qb = prepare_act_for_weights(
                mla_latent_, hp_.q_lora_rank, lb.wq_b.hadamard_fwd, false,
                ggml_uses_q8_K(lb.wq_b.type), ggml_uses_q8_0(lb.wq_b.type));
            parallel_gemv(lb.wq_b, x_qb, act_q8k_, act_q80_, q_buf_);
        } else {
            const float* x_q = prepare_act_for_weights(
                h_norm_, hp_.d_model, lb.wq.hadamard_fwd, false,
                ggml_uses_q8_K(lb.wq.type), ggml_uses_q8_0(lb.wq.type));
            parallel_gemv(lb.wq, x_q, act_q8k_, act_q80_, q_buf_);
        }

        // Joint KV latent compression: [c_kv (kv_lora_rank), k_pe_shared (qk_rope_head_dim)]
        const float* x_kva = prepare_act_for_weights(
            h_norm_, hp_.d_model, lb.wkv_a_mqa.hadamard_fwd, false,
            ggml_uses_q8_K(lb.wkv_a_mqa.type), ggml_uses_q8_0(lb.wkv_a_mqa.type));
        parallel_gemv(lb.wkv_a_mqa, x_kva, act_q8k_, act_q80_, mla_latent_);
        float* c_kv        = mla_latent_;
        float* k_pe_shared = mla_latent_ + hp_.kv_lora_rank;

        if (lb.kv_a_norm_f32) {
            kernels_.rmsnorm(c_kv, c_kv, lb.kv_a_norm_f32, hp_.kv_lora_rank, hp_.rms_eps);
        }
        if (lb.use_rope && hp_.qk_rope_head_dim > 0) {
            rope_inplace_scaled(kernels_, k_pe_shared, 1, hp_.qk_rope_head_dim, hp_.qk_rope_head_dim,
                                seq_pos, hp_.rope_freq_base, hp_.rope_freq_scale, hp_.rope_neox);
            for (uint32_t h = 0; h < hp_.n_heads; ++h) {
                float* q_rope = q_buf_ + static_cast<size_t>(h) * kd + hp_.qk_nope_head_dim;
                rope_inplace_scaled(kernels_, q_rope, 1, hp_.qk_rope_head_dim, hp_.qk_rope_head_dim,
                                    seq_pos, hp_.rope_freq_base, hp_.rope_freq_scale, hp_.rope_neox);
            }
        }

        // Up-project c_kv -> [n_kv_heads, (qk_nope_head_dim + v_head_dim)]
        const float* x_kvb = prepare_act_for_weights(
            c_kv, hp_.kv_lora_rank, lb.wkv_b.hadamard_fwd, false,
            ggml_uses_q8_K(lb.wkv_b.type), ggml_uses_q8_0(lb.wkv_b.type));
        parallel_gemv(lb.wkv_b, x_kvb, act_q8k_, act_q80_, mla_kv_up_);

        const uint32_t kv_up_stride = hp_.qk_nope_head_dim + vd;
        for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
            const float* up_h = mla_kv_up_ + static_cast<size_t>(kh) * kv_up_stride;
            float*       kh_d = k_buf_ + static_cast<size_t>(kh) * kd;
            float*       vh_d = v_buf_ + static_cast<size_t>(kh) * vd;
            std::memcpy(kh_d, up_h, hp_.qk_nope_head_dim * sizeof(float));
            std::memcpy(kh_d + hp_.qk_nope_head_dim, k_pe_shared, hp_.qk_rope_head_dim * sizeof(float));
            std::memcpy(vh_d, up_h + hp_.qk_nope_head_dim, vd * sizeof(float));
        }

        loop_kv_store(lb.layer_idx, loop_pass_, k_buf_, v_buf_);
        // On a replay pass the row is restored from the first pass instead of being
        // recomputed: the same keys and values the cache already holds.
        if (!loop_kv_load(lb.layer_idx, loop_pass_, k_buf_, v_buf_)) {
            kv_.store_kv(lb.layer_idx, seq_pos, k_buf_, v_buf_);
        }
        if (!read_out) return true;   // projection half only: KV row written, no read-out
        kv_.attention_decode(lb.layer_idx, seq_pos, kernels_, pool_, q_buf_, attn_out_);
    } else if (lb.is_gdn) {
        // ====================================================================
        // Qwen 3.5 / Qwen 3.5 MoE / Qwen 3.8 Flash / Qwen3-Next Gated DeltaNet
        // ====================================================================
        const uint32_t g_nk   = (hp_.ssm_dt_rank > 0) ? hp_.gdn_n_k_heads() : hp_.n_kv_heads;
        const uint32_t g_nv   = (hp_.ssm_dt_rank > 0) ? hp_.gdn_n_v_heads() : hp_.n_kv_heads;
        const uint32_t g_dk   = (hp_.ssm_dt_rank > 0) ? hp_.gdn_k_head_dim() : kd;
        const uint32_t g_dv   = (hp_.ssm_dt_rank > 0) ? hp_.gdn_v_head_dim() : vd;
        const uint32_t g_qdim = (hp_.ssm_dt_rank > 0) ? (g_nk * g_dk) : q_dim;
        const uint32_t g_kdim = g_nk * g_dk;
        const uint32_t g_vdim = g_nv * g_dv;
        const uint32_t g_zdim = (hp_.ssm_dt_rank > 0) ? (g_nv * g_dv) : ao_dim;
        wo_in                 = g_zdim;

        const bool any_had = (lb.ssm_in.ptr ? lb.ssm_in.hadamard_fwd : lb.wq.hadamard_fwd);
        bool need_q8k = false, need_q80 = false;
        for (const TensorBinding* tb : {&lb.ssm_in, &lb.wq, &lb.wk, &lb.wv, &lb.attn_gate, &lb.ssm_alpha, &lb.ssm_beta}) {
            if (tb->ptr) {
                need_q8k |= ggml_uses_q8_K(tb->type);
                need_q80 |= ggml_uses_q8_0(tb->type);
            }
        }
        const float* x_gdn = prepare_act_for_weights(h_norm_, hp_.d_model, any_had, false, need_q8k, need_q80);

        const float* z_ptr = nullptr;
        if (lb.ssm_in.ptr) {
            parallel_gemv(lb.ssm_in, x_gdn, act_q8k_, act_q80_, gdn_conv_buf_);
            std::memcpy(q_buf_, gdn_conv_buf_, g_qdim * sizeof(float));
            std::memcpy(k_buf_, gdn_conv_buf_ + g_qdim, g_kdim * sizeof(float));
            std::memcpy(v_buf_, gdn_conv_buf_ + g_qdim + g_kdim, g_vdim * sizeof(float));
            // attn_qkvz carries z inside ssm_in. When it does, slicing z here is the
            // whole gate: running the attn_gate GEMV afterwards would overwrite it, and
            // on a qkvz file attn_gate is absent anyway -- so the two cases are
            // exclusive by construction rather than by preference.
            if (!lb.ssm_in_is_qkv_only && lb.ssm_in.rows >= g_qdim + g_kdim + g_vdim + g_zdim) {
                std::memcpy(z_gate_buf_, gdn_conv_buf_ + g_qdim + g_kdim + g_vdim, g_zdim * sizeof(float));
                z_ptr = z_gate_buf_;
            } else if (lb.attn_gate.ptr) {
                parallel_gemv(lb.attn_gate, x_gdn, act_q8k_, act_q80_, z_gate_buf_);
                z_ptr = z_gate_buf_;
            }
        } else {
            parallel_gemv_qkv(lb.wq, q_buf_, lb.wk, k_buf_, lb.wv, v_buf_, x_gdn, act_q8k_, act_q80_);
            if (lb.attn_gate.ptr) {
                parallel_gemv(lb.attn_gate, x_gdn, act_q8k_, act_q80_, z_gate_buf_);
                z_ptr = z_gate_buf_;
            }
        }

        // Optional causal depthwise short conv1d + SiLU across [q, k, v]
        if (lb.ssm_conv1d_w_f32) {
            const uint32_t conv_ch = g_qdim + g_kdim + g_vdim;
            std::memcpy(gdn_conv_buf_, q_buf_, g_qdim * sizeof(float));
            std::memcpy(gdn_conv_buf_ + g_qdim, k_buf_, g_kdim * sizeof(float));
            std::memcpy(gdn_conv_buf_ + g_qdim + g_kdim, v_buf_, g_vdim * sizeof(float));
            kv_.gdn_conv1d_silu_inplace(lb.layer_idx, gdn_conv_buf_, conv_ch,
                                        lb.ssm_conv1d_w_f32, lb.ssm_conv1d_b_f32);
            std::memcpy(q_buf_, gdn_conv_buf_, g_qdim * sizeof(float));
            std::memcpy(k_buf_, gdn_conv_buf_ + g_qdim, g_kdim * sizeof(float));
            std::memcpy(v_buf_, gdn_conv_buf_ + g_qdim + g_kdim, g_vdim * sizeof(float));
        }

        const uint32_t ssm_heads = (hp_.ssm_dt_rank > 0) ? g_nv : hp_.n_kv_heads;
        float alpha_h[256];
        float beta_h[256];
        const float* alpha_ptr = nullptr;
        const float* beta_ptr  = nullptr;

        if (lb.ssm_alpha.ptr && ssm_heads <= 256) {
            const float* x_al = (lb.ssm_alpha.hadamard_fwd == any_had)
                                    ? x_gdn
                                    : prepare_act_for_weights(h_norm_, hp_.d_model, lb.ssm_alpha.hadamard_fwd, false,
                                                              ggml_uses_q8_K(lb.ssm_alpha.type),
                                                              ggml_uses_q8_0(lb.ssm_alpha.type));
            kernels_.gemv_rows(lb.ssm_alpha.type, lb.ssm_alpha.ptr, x_al, act_q8k_, act_q80_,
                               alpha_h, ssm_heads, hp_.d_model, 0ULL, false);
            for (uint32_t sh = 0; sh < ssm_heads; ++sh) {
                const float raw_a = alpha_h[sh] + (lb.ssm_dt_bias_f32 ? lb.ssm_dt_bias_f32[sh] : 0.0f);
                if (lb.ssm_a_f32) {
                    const float sp = (raw_a > 20.0f) ? raw_a : std::log1p(std::exp(raw_a));
                    alpha_h[sh]    = lb.gdn_a_is_neg_exp
                                         ? std::exp(lb.ssm_a_f32[sh] * sp)
                                         : std::exp(-std::exp(lb.ssm_a_f32[sh]) * sp);
                } else {
                    alpha_h[sh] = 1.0f / (1.0f + std::exp(-raw_a));
                }
            }
            alpha_ptr = alpha_h;
        }
        if (lb.ssm_beta.ptr && ssm_heads <= 256) {
            const float* x_bt = (lb.ssm_beta.hadamard_fwd == (lb.ssm_alpha.ptr ? lb.ssm_alpha.hadamard_fwd : any_had))
                                    ? (lb.ssm_alpha.ptr && lb.ssm_alpha.hadamard_fwd != any_had ? had_buf_ : x_gdn)
                                    : prepare_act_for_weights(h_norm_, hp_.d_model, lb.ssm_beta.hadamard_fwd, false,
                                                              ggml_uses_q8_K(lb.ssm_beta.type),
                                                              ggml_uses_q8_0(lb.ssm_beta.type));
            kernels_.gemv_rows(lb.ssm_beta.type, lb.ssm_beta.ptr, x_bt, act_q8k_, act_q80_,
                               beta_h, ssm_heads, hp_.d_model, 0ULL, false);
            for (uint32_t sh = 0; sh < ssm_heads; ++sh) {
                beta_h[sh] = 1.0f / (1.0f + std::exp(-beta_h[sh]));
            }
            beta_ptr = beta_h;
        }

        // A GDN layer's projection and its recurrence are not separable: gdn_step_and_query
        // both advances the persistent SSM state and produces the read-out. There is no
        // "write the KV row and stop" form, so the gate must never skip such a layer.
        if (!read_out) return false;
        const bool use_q_l2 = (lb.ssm_alpha.ptr != nullptr || lb.ssm_conv1d_w_f32 != nullptr);
        kv_.gdn_step_and_query(lb.layer_idx, q_buf_, k_buf_, v_buf_,
                               alpha_ptr, beta_ptr, 0.92f, z_ptr, lb.ssm_norm_f32,
                               use_q_l2, attn_out_, &pool_);
    } else {
        // ====================================================================
        // Full / SWA / iRoPE / Partial-RoPE / QK-Norm / Qwen3.5 Gated Attention
        // ====================================================================
        const bool need_q8k = ggml_uses_q8_K(lb.wq.type) || ggml_uses_q8_K(lb.wk.type) || ggml_uses_q8_K(lb.wv.type);
        const bool need_q80 = ggml_uses_q8_0(lb.wq.type) || ggml_uses_q8_0(lb.wk.type) || ggml_uses_q8_0(lb.wv.type);
        const float* x_qkv  = prepare_act_for_weights(h_norm_, hp_.d_model, lb.wq.hadamard_fwd, false,
                                                      need_q8k, need_q80);

        PHASE_BEGIN(attn_qkv_ns);
        float* q_proj_dst = lb.wq_has_interleaved_gate ? qg_buf_ : q_buf_;
        parallel_gemv_qkv(lb.wq, q_proj_dst, lb.wk, k_buf_, lb.wv, v_buf_, x_qkv, act_q8k_, act_q80_);
        PHASE_END(attn_qkv_ns);

        if (lb.q_bias_f32) {
            for (uint32_t i = 0; i < lb.wq.rows; ++i) q_proj_dst[i] += lb.q_bias_f32[i];
        }
        if (lb.wq_has_interleaved_gate) {
            for (uint32_t h = 0; h < hp_.n_heads; ++h) {
                const float* src_h = qg_buf_ + static_cast<size_t>(h) * 2 * kd;
                std::memcpy(q_buf_ + static_cast<size_t>(h) * kd, src_h, kd * sizeof(float));
                std::memcpy(z_gate_buf_ + static_cast<size_t>(h) * kd, src_h + kd, kd * sizeof(float));
            }
        }
        if (lb.k_bias_f32) {
            for (uint32_t i = 0; i < k_dim; ++i) k_buf_[i] += lb.k_bias_f32[i];
        }
        if (lb.v_bias_f32) {
            for (uint32_t i = 0; i < v_dim; ++i) v_buf_[i] += lb.v_bias_f32[i];
        }

        if (lb.q_norm_f32) {
            for (uint32_t h = 0; h < hp_.n_heads; ++h) {
                float* qh = q_buf_ + static_cast<size_t>(h) * kd;
                qk_norm_fn()(qh, qh, lb.q_norm_f32, kd, hp_.rms_eps);
            }
        }
        if (lb.k_norm_f32) {
            for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
                float* kptr = k_buf_ + static_cast<size_t>(kh) * kd;
                qk_norm_fn()(kptr, kptr, lb.k_norm_f32, kd, hp_.rms_eps);
            }
        }
        if (lb.use_rope) {
            rope_inplace_scaled(kernels_, q_buf_, hp_.n_heads, kd, hp_.rope_dim,
                                seq_pos, hp_.rope_freq_base, hp_.rope_freq_scale, hp_.rope_neox);
            rope_inplace_scaled(kernels_, k_buf_, hp_.n_kv_heads, kd, hp_.rope_dim,
                                seq_pos, hp_.rope_freq_base, hp_.rope_freq_scale, hp_.rope_neox);
        }

        loop_kv_store(lb.layer_idx, loop_pass_, k_buf_, v_buf_);
        // On a replay pass the row is restored from the first pass instead of being
        // recomputed: the same keys and values the cache already holds.
        if (!loop_kv_load(lb.layer_idx, loop_pass_, k_buf_, v_buf_)) {
            kv_.store_kv(lb.layer_idx, seq_pos, k_buf_, v_buf_);
        }
        if (!read_out) return true;   // projection half only: KV row written, no read-out
        PHASE_BEGIN(attn_read_ns);
        kv_.attention_decode(lb.layer_idx, seq_pos, kernels_, pool_, q_buf_, attn_out_);
        PHASE_END(attn_read_ns);

        if (lb.wq_has_interleaved_gate) {
            for (uint32_t i = 0; i < ao_dim; ++i) {
                attn_out_[i] *= 1.0f / (1.0f + std::exp(-z_gate_buf_[i]));
            }
        }
    }

    const float* x_wo = prepare_act_for_weights(
        attn_out_, wo_in, lb.wo.hadamard_fwd, lb.wo.gdn_v_grouped,
        ggml_uses_q8_K(lb.wo.type), ggml_uses_q8_0(lb.wo.type));
    PHASE_BEGIN(attn_wo_ns);
    parallel_gemv(lb.wo, x_wo, act_q8k_, act_q80_, out_proj);
    PHASE_END(attn_wo_ns);
    if (lb.o_bias_f32) {
        for (uint32_t i = 0; i < hp_.d_model; ++i) out_proj[i] += lb.o_bias_f32[i];
    }

    // ---------------------------------------------------------------------
    // Falcon-H1 style PARALLEL hybrid: a Mamba-2 branch runs IN ADDITION to attention.
    //
    // The two are summed in HIDDEN space, after both projections -- reference
    // (llama.cpp src/models/falcon-h1.cpp):
    //     attn_out = build_attn(..., wo, ...)        <- wo applied inside
    //     ssm_out  = ssm_out_w @ mamba2(norm(x))
    //     cur      = attn_out + ssm_out              <- both {n_embd, n_tokens}
    //     inpSA    = inpSA + cur
    //
    // An earlier version added the SSM branch into attn_out_ BEFORE wo, which mixed a
    // {n_kv_heads*v_head_dim} read-out with a {d_model} one and fed the wrong width
    // through wo. It produced logits in the -1300s and a degenerate loop.
    // ---------------------------------------------------------------------
    if (lb.has_mamba2 && m2_buf_) {
        const uint32_t d_inner = hp_.mamba2_d_inner;
        const uint32_t n_grp   = hp_.mamba2_n_group ? hp_.mamba2_n_group : 1u;
        const uint32_t d_state = hp_.mamba2_d_state;
        const uint32_t n_head  = hp_.mamba2_n_head;
        const uint32_t proj    = 2u * d_inner + 2u * n_grp * d_state + n_head;

        // Same normalised activation the attention branch used: the branches are parallel,
        // not sequential, so neither sees the other's output.
        const float* x_m2 = prepare_act_for_weights(
            h_norm_, hp_.d_model, lb.ssm_in_m2.hadamard_fwd, lb.ssm_in_m2.gdn_v_grouped,
            ggml_uses_q8_K(lb.ssm_in_m2.type), ggml_uses_q8_0(lb.ssm_in_m2.type));
        parallel_gemv(lb.ssm_in_m2, x_m2, act_q8k_, act_q80_, m2_buf_);

        float* ssm_y = m2_buf_ + proj;
        if (kv_.mamba2_step(lb.layer_idx, m2_buf_, lb.ssm_conv1d_m2, lb.ssm_conv1d_b_m2,
                            lb.ssm_a_m2, lb.ssm_d_m2, lb.ssm_norm_m2, lb.ssm_dt_bias_m2,
                            ssm_y)) {
            const float* x_so = prepare_act_for_weights(
                ssm_y, hp_.mamba2_d_inner, lb.ssm_out_m2.hadamard_fwd, false,
                ggml_uses_q8_K(lb.ssm_out_m2.type), ggml_uses_q8_0(lb.ssm_out_m2.type));
            parallel_gemv(lb.ssm_out_m2, x_so, act_q8k_, act_q80_, m2_out_);
            for (uint32_t i = 0; i < hp_.d_model; ++i) out_proj[i] += m2_out_[i];
        }
    }
    return true;
}

// Loop K/V replay (v1.8).
//
// WHY THIS EXISTS. A looped attention layer visits the same position more than once per
// token. Without help it calls store_kv() on every visit, so the second visit OVERWRITES
// the key/value the first visit wrote -- and every earlier token that was prefilled
// against the first version now attends over a value it never saw. The cache stops being
// a record of what was computed.
//
// So: on the FIRST pass over a looped layer the row is saved aside; on later passes the
// recomputed row is replaced by the saved one, which makes the recurrence read the same
// K/V it wrote (the "reuse the first pass's keys and values" trick).
//
// Cost: one row per looped layer (n_kv_heads * (hd + vd) floats), allocated at open.
// Off unless cfg.loop_replay_kv is set: with it off the overwrite still happens, and that
// is a measured difference, not an assumed-benign one.
bool MokshaEngine::loop_kv_load(uint32_t layer, uint32_t pass,
                                float* k_io, float* v_io) noexcept {
    if (!loop_replay_kv_ || pass == 0u || !loop_kv_save_) return false;
    if (layer < loop_first_ || layer > loop_last_) return false;
    const size_t n_k = static_cast<size_t>(hp_.n_kv_heads) * hp_.head_dim;
    const size_t n_v = static_cast<size_t>(hp_.n_kv_heads) * hp_.eff_v_head_dim();
    const float* row = loop_kv_save_ + static_cast<size_t>(layer - loop_first_) * (n_k + n_v);
    std::memcpy(k_io, row, n_k * sizeof(float));
    std::memcpy(v_io, row + n_k, n_v * sizeof(float));
    return true;
}

void MokshaEngine::loop_kv_store(uint32_t layer, uint32_t pass,
                                 const float* k_in, const float* v_in) noexcept {
    if (!loop_replay_kv_ || pass != 0u || !loop_kv_save_) return;
    if (layer < loop_first_ || layer > loop_last_) return;
    const size_t n_k = static_cast<size_t>(hp_.n_kv_heads) * hp_.head_dim;
    const size_t n_v = static_cast<size_t>(hp_.n_kv_heads) * hp_.eff_v_head_dim();
    float* row = loop_kv_save_ + static_cast<size_t>(layer - loop_first_) * (n_k + n_v);
    std::memcpy(row, k_in, n_k * sizeof(float));
    std::memcpy(row + n_k, v_in, n_v * sizeof(float));
}

void MokshaEngine::execute_layer_attention(const LayerBindings& lb, uint32_t seq_pos,
                                           const float* h_in, float* out_proj) noexcept {
    (void)execute_layer_attention_impl(lb, seq_pos, h_in, out_proj, /*read_out=*/true);
}

bool MokshaEngine::execute_layer_qkv_only(const LayerBindings& lb, uint32_t seq_pos,
                                          const float* h_in) noexcept {
    return execute_layer_attention_impl(lb, seq_pos, h_in, /*out_proj=*/nullptr,
                                        /*read_out=*/false);
}

void MokshaEngine::execute_dense_ffn(uint32_t layer, uint32_t seq_pos, bool is_prefill,
                                     const LayerBindings& lb, const float* x_norm,
                                     float h_mid_l2, float* ffn_out) noexcept {
    const uint32_t n_ff = lb.w_up.rows;

    // ARD v0.2 §14.2: During prefill, execute full dense FFN (lossless Track A exact-zero only)
    // so cached prompt KV states are never contaminated by lossy Track B/C omission!
    const moksha_ard_mode_t eff_ard = is_prefill
                                          ? ((ard_.mode() == MOKSHA_ARD_OFF) ? MOKSHA_ARD_OFF : MOKSHA_ARD_EXACT_ZERO)
                                          : ard_.mode();

    const bool need_up_q8k = ggml_uses_q8_K(lb.w_up.type) || (lb.w_gate.ptr && ggml_uses_q8_K(lb.w_gate.type));
    const bool need_up_q80 = ggml_uses_q8_0(lb.w_up.type) ||
                             (lb.w_gate.ptr && ggml_uses_q8_0(lb.w_gate.type)) ||
                             (eff_ard == MOKSHA_ARD_STATEFUL_UCB);
    const float* x_up = prepare_act_for_weights(x_norm, hp_.d_model, lb.w_up.hadamard_fwd, false,
                                                need_up_q8k, need_up_q80);

    const uint32_t n_panels    = n_ff / 256;
    const bool     ard_capable = (n_panels > 0 && n_panels <= kMaxArdPanels);
    uint32_t       audited_p   = 0xFFFFFFFFu;
    float          audit_q     = 1.0f;
    float          raw_rho[kMaxArdPanels] = {};

    ArdPanelMask active_mask = ArdPanelMask::all_active(n_panels);
    bool         any_omitted = false;
    if (eff_ard == MOKSHA_ARD_STATEFUL_UCB && ard_capable && !lb.w_up.hadamard_fwd) {
        active_mask = ard_.screen_panels_pre_ffn(layer, seq_pos, gen_steps_, kernels_, lb.ard_meta,
                                                 x_up, act_q80_, h_mid_l2, &audited_p, &audit_q,
                                                 raw_rho, &pool_);
        stats_.ard_panels_total += n_panels;
        for (uint32_t p = 0; p < n_panels; ++p) {
            if (!active_mask.test(p)) {
                stats_.ard_panels_omitted++;
                any_omitted = true;
            }
        }
    }

    const ActKind act = (lb.w_gate.ptr || hp_.act_kind == ActKind::GELU) ? hp_.act_kind : ActKind::RELU2;

    if (eff_ard == MOKSHA_ARD_STATELESS_GATE && lb.w_gate.ptr && ard_capable && !lb.w_down.hadamard_fwd) {
        parallel_gemv(lb.w_gate, x_up, act_q8k_, act_q80_, ffn_gate_);
        const ArdPanelMask gate_mask = ard_.apply_stateless_gate(
            lb.ard_meta, act, kernels_.swiglu_limit, ffn_gate_, h_mid_l2,
            &stats_.ard_panels_total, &stats_.ard_panels_omitted);
        struct StatelessUpCtx {
            const KernelTable*   kernels;
            const LayerBindings* lb;
            ArdPanelMask         gate_mask;
            ActKind              act;
            const float*         x_up;
            const block_q8_K*    act_q8k;
            const block_q8_0*    act_q80;
            float*               ffn_gate;
            float*               ffn_up;
            size_t               up_rb;
        } sctx{&kernels_, &lb, gate_mask, act, x_up, act_q8k_, act_q80_, ffn_gate_, ffn_up_,
               ggml_row_bytes(lb.w_up.type, lb.w_up.cols)};
        auto sfn = [](uint32_t p, uint32_t /*tid*/, void* raw) noexcept {
            auto* c = static_cast<StatelessUpCtx*>(raw);
            if (!c->gate_mask.test(p)) {
                std::memset(c->ffn_gate + static_cast<size_t>(p) * 256, 0, 256 * sizeof(float));
            } else {
                const void* up_sub = static_cast<const uint8_t*>(c->lb->w_up.ptr) +
                                     static_cast<size_t>(p) * 256 * c->up_rb;
                c->kernels->gemv_rows(c->lb->w_up.type, up_sub, c->x_up, c->act_q8k, c->act_q80,
                                      c->ffn_up + static_cast<size_t>(p) * 256, 256, c->lb->w_up.cols, 0ULL, false);
                c->kernels->act_fused(c->act, c->ffn_gate + static_cast<size_t>(p) * 256,
                                      c->ffn_up + static_cast<size_t>(p) * 256,
                                      c->ffn_gate + static_cast<size_t>(p) * 256, 256,
                                      c->kernels->swiglu_limit);
            }
        };
        pool_.parallel_for_tiles(n_panels, sfn, &sctx);
    } else if (eff_ard == MOKSHA_ARD_STATEFUL_UCB && ard_capable && !lb.w_up.hadamard_fwd && any_omitted) {
        struct UcbPanelCtx {
            const KernelTable*   kernels;
            const LayerBindings* lb;
            ArdPanelMask         active_mask;
            ActKind              act;
            const float*         x_up;
            const block_q8_K*    act_q8k;
            const block_q8_0*    act_q80;
            float*               ffn_gate;
            float*               ffn_up;
            size_t               gate_rb;
            size_t               up_rb;
        } uctx{&kernels_, &lb, active_mask, act, x_up, act_q8k_, act_q80_, ffn_gate_, ffn_up_,
               lb.w_gate.ptr ? ggml_row_bytes(lb.w_gate.type, lb.w_gate.cols) : 0,
               ggml_row_bytes(lb.w_up.type, lb.w_up.cols)};
        auto ufn = [](uint32_t p, uint32_t /*tid*/, void* raw) noexcept {
            auto* c = static_cast<UcbPanelCtx*>(raw);
            if (!c->active_mask.test(p)) {
                std::memset(c->ffn_gate + static_cast<size_t>(p) * 256, 0, 256 * sizeof(float));
                return;
            }
            const void* up_sub = static_cast<const uint8_t*>(c->lb->w_up.ptr) +
                                 static_cast<size_t>(p) * 256 * c->up_rb;
            c->kernels->gemv_rows(c->lb->w_up.type, up_sub, c->x_up, c->act_q8k, c->act_q80,
                                  c->ffn_up + static_cast<size_t>(p) * 256, 256, c->lb->w_up.cols, 0ULL, false);
            if (c->lb->w_gate.ptr) {
                const void* g_sub = static_cast<const uint8_t*>(c->lb->w_gate.ptr) +
                                    static_cast<size_t>(p) * 256 * c->gate_rb;
                c->kernels->gemv_rows(c->lb->w_gate.type, g_sub, c->x_up, c->act_q8k, c->act_q80,
                                      c->ffn_gate + static_cast<size_t>(p) * 256, 256, c->lb->w_gate.cols, 0ULL, false);
                c->kernels->act_fused(c->act, c->ffn_gate + static_cast<size_t>(p) * 256,
                                      c->ffn_up + static_cast<size_t>(p) * 256,
                                      c->ffn_gate + static_cast<size_t>(p) * 256, 256,
                                      c->kernels->swiglu_limit);
            } else if (c->act == ActKind::GELU) {
                c->kernels->act_fused(ActKind::GELU, c->ffn_up + static_cast<size_t>(p) * 256,
                                      nullptr, c->ffn_gate + static_cast<size_t>(p) * 256, 256,
                                      c->kernels->swiglu_limit);
            } else {
                c->kernels->act_fused(ActKind::RELU2, c->ffn_up + static_cast<size_t>(p) * 256,
                                      c->ffn_up + static_cast<size_t>(p) * 256,
                                      c->ffn_gate + static_cast<size_t>(p) * 256, 256,
                                      c->kernels->swiglu_limit);
            }
        };
        pool_.parallel_for_tiles(n_panels, ufn, &uctx);
    } else {
        parallel_fused_gate_up(lb.w_gate, lb.w_up, act, x_up, act_q8k_, act_q80_, ffn_gate_);
    }

    if (eff_ard == MOKSHA_ARD_CERT_FROBENIUS && ard_capable && !lb.w_down.hadamard_fwd) {
        (void)ard_.apply_frobenius_certificate(lb.ard_meta, ffn_gate_, h_mid_l2,
                                               &stats_.ard_panels_total, &stats_.ard_panels_omitted);
    }

    if (trace_on_) {
        for (uint32_t p = 0; p < n_panels; ++p) {
            bool computed = false;
            if (eff_ard == MOKSHA_ARD_EXACT_ZERO && (n_ff % QK_K == 0) && ard_capable) {
                const float* sub = ffn_gate_ + static_cast<size_t>(p) * 256;
                computed = false;
                for (uint32_t j = 0; j < 256; ++j) {
                    if (sub[j] != 0.0f) { computed = true; break; }
                }
            } else {
                computed = active_mask.test(p);
            }
            trace_record(layer, p, computed);
        }
    }

    const bool use_skip256 = (eff_ard != MOKSHA_ARD_OFF) && (n_ff % QK_K == 0) &&
                             (n_panels <= kMaxArdPanels) && !lb.w_down.hadamard_fwd;
    uint64_t zero_words[4] = {};
    const float* x_down    = prepare_act_for_weights(
        ffn_gate_, n_ff, lb.w_down.hadamard_fwd, false,
        ggml_uses_q8_K(lb.w_down.type), ggml_uses_q8_0(lb.w_down.type),
        use_skip256 ? zero_words : nullptr);

    if (eff_ard == MOKSHA_ARD_EXACT_ZERO && (n_ff % QK_K == 0) && ard_capable && !lb.w_down.hadamard_fwd) {
        stats_.ard_panels_total += n_panels;
        if (use_skip256) {
            for (uint32_t p = 0; p < n_panels; ++p) {
                stats_.ard_panels_omitted += ((zero_words[p >> 6] >> (p & 63u)) & 1ULL);
            }
        } else {
            for (uint32_t p = 0; p < n_panels; ++p) {
                const float* sub = ffn_gate_ + static_cast<size_t>(p) * 256;
                bool all_z = true;
                for (uint32_t j = 0; j < 256; ++j) {
                    if (sub[j] != 0.0f) { all_z = false; break; }
                }
                if (all_z) stats_.ard_panels_omitted++;
            }
        }
    }

    parallel_gemv(lb.w_down, x_down, act_q8k_, act_q80_, ffn_out, use_skip256 ? zero_words : nullptr);

    if (eff_ard == MOKSHA_ARD_STATEFUL_UCB && ard_capable && !lb.w_up.hadamard_fwd) {
        ard_.update_post_ffn(layer, lb.ard_meta, active_mask, audited_p, audit_q, raw_rho,
                             ffn_gate_, h_mid_l2);
    }
}

void MokshaEngine::execute_shared_expert(uint32_t layer, uint32_t seq_pos, bool is_prefill,
                                         const LayerBindings& lb, const float* x_norm,
                                         float h_mid_l2, float* accum_h) noexcept {
    if (!lb.w_up.ptr || !lb.w_down.ptr) return;
    execute_dense_ffn(layer, seq_pos, is_prefill, lb, x_norm, h_mid_l2, proj_out_);

    float scale = 1.0f;
    if (lb.w_shexp_gate_inp.ptr) {
        const float* x_sg = prepare_act_for_weights(
            x_norm, hp_.d_model, lb.w_shexp_gate_inp.hadamard_fwd, false,
            ggml_uses_q8_K(lb.w_shexp_gate_inp.type), ggml_uses_q8_0(lb.w_shexp_gate_inp.type));
        float g_raw = 0.0f;
        kernels_.gemv_rows(lb.w_shexp_gate_inp.type, lb.w_shexp_gate_inp.ptr,
                           x_sg, act_q8k_, act_q80_, &g_raw, 1, hp_.d_model, 0ULL, false);
        scale = 1.0f / (1.0f + std::exp(-g_raw));
    }

    for (uint32_t i = 0; i < hp_.d_model; ++i) {
        accum_h[i] += scale * proj_out_[i];
    }
}

// ============================================================================
// Batched MoE / shared-expert execution.
//
// Each slot runs the SAME arithmetic the single-sequence path runs, in the same order,
// against slot-indexed scratch -- so a slot's result inside a batch equals its result
// run alone (the batch asserts this in Gate M). What the batch shares is the expert
// ACQUISITION: every slot's experts for a layer are leased in one call, so an expert
// demanded by two slots costs one read rather than two. That sharing is the whole
// point, and it is also why the order of operations below matters.
// ============================================================================

bool MokshaEngine::batch_moe_workspace_ready(uint32_t width) noexcept {
    // Pure predicate. The scratch was reserved in open(); nothing here may allocate,
    // because the arena is frozen and the decode path is allocation-free by contract.
    if (!hp_.is_moe() || hp_.n_ff_exp == 0 || hp_.d_model == 0) return false;
    if (width == 0 || width > kMaxBatchSeqs) return false;
    return batch_moe_ws_.mid != nullptr && batch_moe_ws_.down != nullptr &&
           batch_moe_ws_.x_q8k != nullptr && batch_moe_ws_.x_q80 != nullptr &&
           batch_moe_ws_.mid_q8k != nullptr && batch_moe_ws_.mid_q80 != nullptr &&
           batch_had_ != nullptr && h_norm_batch_ != nullptr &&
           batch_moe_ws_.width >= width && batch_moe_ws_.topk == hp_.n_experts_used;
}

void MokshaEngine::execute_moe_ffn_batch(uint32_t layer, uint32_t width,
                                         const float* const* x_norm,
                                         float* const* y_accum) noexcept {
    if (!batch_moe_workspace_ready(width)) return;
    const LayerBindings& lb = bindings_.layers[layer];
    const uint32_t topk = hp_.n_experts_used;
    const uint32_t n_router = hp_.n_experts + hp_.n_null_experts;

    // 1. Route each slot at its OWN position. Freeze the logical-cache state: batch
    //    decode is a measurement path, and letting routing history vote per slot would
    //    make eviction depend on which slots happened to share the batch.
    SelectedExpert sel[kMaxBatchSeqs][LogicalCache::kMaxTopK];
    MoeBatchSelected mbs{};
    const float* x_moe[kMaxBatchSeqs];
    for (uint32_t sl = 0; sl < width; ++sl) {
        const float* x_rt = prepare_act_for_weights(
            x_norm[sl], hp_.d_model, lb.w_router.hadamard_fwd, false,
            ggml_uses_q8_K(lb.w_router.type), ggml_uses_q8_0(lb.w_router.type));
        kernels_.gemv_rows(lb.w_router.type, lb.w_router.ptr, x_rt, act_q8k_, act_q80_,
                           router_lgt_, n_router, hp_.d_model, 0ULL, false);
        (void)logical_cache_.route_and_update(lb.layer_idx, kv_.slot_pos(sl), gen_steps_,
                                             router_lgt_, lb.router_bias_f32, sel[sl],
                                             /*freeze_state=*/true, nullptr, nullptr);
        mbs.sel[sl] = sel[sl];

        // Optional Hadamard rotation of the expert input, per slot as in the single path.
        const float* x = x_norm[sl];
        if (lb.ffn_exps_in_hadamard && hp_.hadamard.enabled) {
            prism_fwht_forward(x, batch_had_ + static_cast<size_t>(sl) * hp_.d_model,
                               hp_.d_model, hp_.hadamard.block_size,
                               hp_.hadamard.find_signs(hp_.d_model));
            x = batch_had_ + static_cast<size_t>(sl) * hp_.d_model;
        }
        x_moe[sl] = x;
    }

    // 2. One acquisition for the union of all slots, then per-slot expert math.
    execute_moe_decode_batch(layer, width, hp_, kernels_, pool_, physical_store_, mbs,
                             x_moe, y_accum, batch_moe_ws_.mid, batch_moe_ws_.down,
                             batch_moe_ws_.x_q8k, batch_moe_ws_.x_q80,
                             batch_moe_ws_.mid_q8k, batch_moe_ws_.mid_q80,
                             &stats_.physical_slot_hits, &stats_.physical_slot_misses,
                             &stats_.cold_bytes_read, &stats_.io_stall_ms,
                             lb.ffn_exps_down_hadamard);
    (void)topk;
}

void MokshaEngine::execute_shared_expert_batch(uint32_t layer, uint32_t width,
                                               const float* const* x_norm,
                                               float* const* y_accum) noexcept {
    const LayerBindings& lb = bindings_.layers[layer];
    if (!lb.w_up.ptr || !lb.w_down.ptr) return;
    for (uint32_t sl = 0; sl < width; ++sl) {
        execute_shared_expert(layer, kv_.slot_pos(sl), /*is_prefill=*/false, lb,
                              x_norm[sl], vec_l2_norm(x_norm[sl], hp_.d_model),
                              y_accum[sl]);
    }
}

void MokshaEngine::forward_nextn_step(const float* h_trunk_pre_norm, int32_t next_tok,
                                      uint32_t nextn_pos, float* out_h_mtp,
                                      float* out_logits) noexcept {
    const NextNBindings& nx = bindings_.nextn;
    if (!nx.enabled) return;

    lookup_token_embd(nx.embed_tokens, nx.embed_hadamard_inv, next_tok, nextn_cat_);
    block_norm_fn()(nextn_cat_, nextn_cat_, nx.enorm_f32, hp_.d_model, hp_.rms_eps);
    block_norm_fn()(nextn_cat_ + hp_.d_model, h_trunk_pre_norm, nx.hnorm_f32, hp_.d_model, hp_.rms_eps);

    const float* x_eh = prepare_act_for_weights(
        nextn_cat_, 2 * hp_.d_model, nx.eh_proj.hadamard_fwd, false,
        ggml_uses_q8_K(nx.eh_proj.type), ggml_uses_q8_0(nx.eh_proj.type));
    parallel_gemv(nx.eh_proj, x_eh, act_q8k_, act_q80_, out_h_mtp);

    execute_layer_attention(nx.block, nextn_pos, out_h_mtp, proj_out_);
    for (uint32_t i = 0; i < hp_.d_model; ++i) out_h_mtp[i] += proj_out_[i];

    const float h_l2 = vec_l2_norm(out_h_mtp, hp_.d_model);
    block_norm_fn()(ffn_out_, out_h_mtp, nx.block.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
    if (!nx.block.is_moe) {
        // Use proj_out_ as output scratch so h_norm_ of the trunk is untouched!
        execute_dense_ffn(nx.layer_idx, nextn_pos, /*is_prefill=*/true, nx.block, ffn_out_, h_l2, proj_out_);
        for (uint32_t i = 0; i < hp_.d_model; ++i) out_h_mtp[i] += proj_out_[i];
    } else {
        const uint32_t n_router = hp_.n_experts + hp_.n_null_experts;
        const float* x_rt = prepare_act_for_weights(
            ffn_out_, hp_.d_model, nx.block.w_router.hadamard_fwd, false,
            ggml_uses_q8_K(nx.block.w_router.type), ggml_uses_q8_0(nx.block.w_router.type));
        kernels_.gemv_rows(nx.block.w_router.type, nx.block.w_router.ptr, x_rt, act_q8k_, act_q80_,
                           router_lgt_, n_router, hp_.d_model, 0ULL, false);

        SelectedExpert selected[LogicalCache::kMaxTopK];
        (void)logical_cache_.route_and_update(nx.layer_idx, nextn_pos, 0,
                                              router_lgt_, nx.block.router_bias_f32,
                                              selected, /*freeze_state=*/true, nullptr, nullptr);

        execute_shared_expert(nx.layer_idx, nextn_pos, /*is_prefill=*/true, nx.block, ffn_out_, h_l2, out_h_mtp);

        const float* x_moe = ffn_out_;
        if (nx.block.ffn_exps_in_hadamard && hp_.hadamard.enabled) {
            prism_fwht_forward(ffn_out_, had_buf_, hp_.d_model, hp_.hadamard.block_size,
                               hp_.hadamard.find_signs(hp_.d_model));
            x_moe = had_buf_;
        }
        execute_moe_decode_token(nx.layer_idx, hp_, kernels_, pool_, physical_store_,
                                 selected, x_moe, moe_ws_, out_h_mtp,
                                 &stats_.physical_slot_hits, &stats_.physical_slot_misses,
                                 &stats_.cold_bytes_read, &stats_.io_stall_ms,
                                 nx.block.ffn_exps_down_hadamard);
    }

    if (out_logits) {
        block_norm_fn()(ffn_out_, out_h_mtp, nx.shared_head_norm_f32, hp_.d_model, hp_.rms_eps);
        const float* x_hd = prepare_act_for_weights(
            ffn_out_, hp_.d_model, nx.shared_head_head.hadamard_fwd, false,
            ggml_uses_q8_K(nx.shared_head_head.type), ggml_uses_q8_0(nx.shared_head_head.type));
        parallel_gemv(nx.shared_head_head, x_hd, act_q8k_, act_q80_, out_logits);
    }
}

void MokshaEngine::issue_fate_lookahead(uint32_t cur_layer, const float* h_cur_state,
                                        bool freeze_l) noexcept {
    // CAREFUL: `h_cur_state` must already be h_attn + shared_out. The correctness of the
    // prediction depends on WHERE this is called, not on anything computed here -- see the
    // call sites, which sit after execute_shared_expert() rather than after attention.
    const float* h_pred = h_cur_state;
    for (uint32_t delta = 1; delta <= 2; ++delta) {
        const uint32_t fl = cur_layer + delta;
        if (fl >= hp_.n_layers) break;
        const LayerBindings& flb = bindings_.layers[fl];
        if (!flb.is_moe || !flb.w_router.ptr) continue;

        uint32_t pred_ids[16];
        const uint32_t want = (hp_.n_experts_used < 8) ? hp_.n_experts_used : 8u;
        const uint32_t got  = FatePredictor::predict_layer_experts(
            hp_, kernels_, flb.w_router.type, flb.w_router.ptr, flb.ffn_norm_f32,
            h_pred, want, pred_ids, flb.w_router.hadamard_fwd, flb.router_bias_f32);
        if (got > 0) {
            if (!freeze_l) {
                logical_cache_.admit_lookahead(fl, pred_ids, got);
            }
            // M5: the same prediction also votes on eviction. Without this the lookahead
            // could prefetch an expert into a slot and then let that slot be evicted
            // before the layer ran, which is the one pattern next-use eviction exists to
            // stop. No-op unless the forward-victim policy was requested at open.
            physical_store_.record_prediction(fl, pred_ids, got,
                                              physical_store_.policy_tick());
            physical_store_.prefetch_experts_async(fl, pred_ids, got);
        }
    }
}

void MokshaEngine::record_route_trace(const SelectedExpert* sel, uint32_t k) noexcept {
    if (!route_trace_) return;
    for (uint32_t i = 0; i < k && route_len_ < route_cap_; ++i) {
        route_trace_[route_len_++] = static_cast<uint16_t>(sel[i].expert_id & 0xFFFFu);
    }
}

void MokshaEngine::forward_single_token_internal(int32_t token, uint32_t seq_pos,
                                                 bool policy_votes, float* out_logits) noexcept {
    const uint32_t n_router = hp_.n_experts + hp_.n_null_experts;

    for (uint32_t pc = 0; pc < bindings_.n_insts; ++pc) {
        const BytecodeInst& inst = bindings_.program[pc];
        if (inst.op == OpCode::HALT) break;
        // Which pass of the recurrence this instruction belongs to. Set on every LAYER
        // instruction, not only at boundaries: the K/V replay decision (first visit vs
        // re-visit) is made inside the attention path, far below the boundary handling,
        // and a stale pass index there silently turns replay into a no-op -- which looks
        // exactly like "replay does not help".
        if (inst.op == OpCode::LAYER_ATTN_BLOCK || inst.op == OpCode::LAYER_MOE_FFN ||
            inst.op == OpCode::LAYER_DENSE_FFN) {
            loop_pass_ = inst.loop_idx;
        }

        if (inst.op == OpCode::EMBED_LOOKUP) {
            lookup_token_embd(bindings_.tok_embd, bindings_.tok_embd_hadamard_inv, token, h_cur_);
            // The loop-boundary stabiliser needs the input the recurrence started from.
            // Captured here because this is the only place the embedding exists on its
            // own; by the first loop boundary h_cur_ has already accumulated a full
            // pass of updates. Captured whenever looping is active -- the damped
            // sub-stepping stabiliser blends the residual toward this embedding at each
            // non-final boundary to keep the recurrence coherent.
            if (loop_count_ > 1u) note_loop_input_embedding(h_cur_);
            physical_store_.advance_policy_tick();
            // `policy_votes` is true only for a decode step: prefill and speculative replay
            // pass false. The gate must respect that, because prefill and batched prefill
            // share this walk and a prefilled prompt has to be bit-identical to full depth
            // or the prompt's KV would be shallow while its successor tokens are not.
            if (ee_enabled_) begin_ee_step(policy_votes);
            continue;
        }

        if (inst.op == OpCode::LAYER_ATTN_BLOCK) {
            const LayerBindings& lb = bindings_.layers[inst.layer_idx];
            if (ee_enabled_ && gate_skips_layer(inst, seq_pos, ee_step_is_decode_))
                continue;   // FFN skipped too
            // Counted here, not in the batched layer loops only. `layer_passes_executed`
            // documented itself as "counted inside the layer loop, not inferred from
            // loop_count_", but the single-token walk never incremented it: decode runs
            // entirely through this function, so every decode run reported a count made up
            // of prefill weight passes alone.
            //
            // This counts FULL layer passes. A layer skipped by the dynamic-depth gate still
            // runs its Q/K/V projection to keep its KV row (see gate_skips_layer), and that
            // work is deliberately NOT counted here -- it is not a layer pass. So the
            // difference against a full-depth run is the saving in attention read-out plus
            // FFN work, and the true cost of a shallow token must be read from tok/s, not
            // from this counter alone.
            ++stats_.layer_passes_executed;

            if (dense_store_.enabled()) {
                dense_store_.on_enter_layer_attn(lb.layer_idx);
            }
            const bool tr = trace::wants(seq_pos);
            if (tr) trace::tensor_here("h_layer_in", lb.layer_idx, h_cur_, hp_.d_model);
            { const uint64_t _gb=g_ephase.gemv_bytes; const uint32_t _gc=g_ephase.gemv_calls;
              PHASE_BEGIN(attn_ns);
              execute_layer_attention(lb, seq_pos, h_cur_, proj_out_);
              PHASE_END(attn_ns);
              g_ephase.attn_gemv_bytes += g_ephase.gemv_bytes - _gb; g_ephase.attn_gemv_calls += g_ephase.gemv_calls - _gc; }
            if (tr) trace::tensor_here("attn_out", lb.layer_idx, proj_out_, hp_.d_model);
            for (uint32_t i = 0; i < hp_.d_model; ++i) h_cur_[i] += proj_out_[i];
            if (tr) trace::tensor_here("h_after_attn", lb.layer_idx, h_cur_, hp_.d_model);
            continue;
        }

        // Looped-Transformer: at the boundary of each non-final pass, apply the optional
        // loop scale / renorm to the residual stream before the next pass re-enters the
        // window. The boundary is where the compiler says it is (kInstFlagLoopBoundary),
        // not "layer loop_span_-1": with a mid-band window the last looped layer is not
        // the last layer of the span, and in per-layer mode there is no block boundary
        // at all. Keying on the flag is what lets both modes share this code.
        if (loop_count_ > 1u && loop_span_ > 0u &&
            ((inst.flags & kInstFlagLoopBoundary) != 0u) &&
            ((inst.flags & kInstFlagMidLoop) != 0u) &&
            (inst.op == OpCode::LAYER_MOE_FFN || inst.op == OpCode::LAYER_DENSE_FFN)) {
            loop_pass_ = inst.loop_idx;
            apply_loop_boundary(h_cur_, /*is_final=*/false);
            // The damped blend toward the embedding (and the optional renorm) is now
            // handled inside apply_loop_boundary, automatically, whenever looping is
            // active and no loop-modifier scale is bound. The former explicit --loop-reinject
            // additive step (h += alpha*emb) is superseded: a convex blend (h = (1-a)*h + a*emb)
            // bounds the state, whereas the additive form only grew it.
        }
        if (loop_count_ > 1u && ((inst.flags & kInstFlagFinalLoop) != 0u) &&
            (inst.op == OpCode::FINAL_LOGITS)) {
            apply_loop_boundary(h_cur_, /*is_final=*/true);
        }

        // NOTE: the dynamic-depth gate is NOT here. Everything below this point is
        // unreachable from the attention path -- its branch above ends in `continue` -- so a
        // gate placed here is dead code for every attention layer, and its state must be
        // advanced inside the attention branch instead. See gate_skips_layer().

        if (inst.op == OpCode::LAYER_DENSE_FFN) {
            const LayerBindings& lb = bindings_.layers[inst.layer_idx];
            const float h_l2        = vec_l2_norm(h_cur_, hp_.d_model);
            const bool  tr_ffn      = trace::wants(seq_pos);
            if (tr_ffn) trace::tensor_here("h_pre_ffn", lb.layer_idx, h_cur_, hp_.d_model);
            { uint64_t _tn = pal::monotonic_ns(); block_norm_fn()(h_norm_, h_cur_, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps); g_ephase.norm_ns += pal::monotonic_ns() - _tn; g_ephase.norm_calls++; }
            if (tr_ffn) trace::tensor_here("ffn_norm_out", lb.layer_idx, h_norm_, hp_.d_model);
            if (dense_store_.is_streamed(lb.layer_idx)) {
                LayerBindings eff_lb = lb;
                if (dense_store_.acquire_layer(lb.layer_idx, &eff_lb.w_gate.ptr, &eff_lb.w_up.ptr,
                                               &eff_lb.w_down.ptr, &stats_.physical_slot_hits,
                                               &stats_.physical_slot_misses, &stats_.cold_bytes_read,
                                               &stats_.io_stall_ms)) {
                    execute_dense_ffn(lb.layer_idx, seq_pos, /*is_prefill=*/!policy_votes,
                                      eff_lb, h_norm_, h_l2, ffn_out_);
                    dense_store_.release_layer(lb.layer_idx);
                    if (policy_votes) {
                        update_dense_secant(lb.layer_idx, loop_pass_, h_norm_, ffn_out_);
                    }
                    for (uint32_t i = 0; i < hp_.d_model; ++i) h_cur_[i] += ffn_out_[i];
                    if (tr_ffn) trace::tensor_here("h_after_ffn", lb.layer_idx, h_cur_, hp_.d_model);
                }
            } else {
                if (dense_store_.enabled() && dense_store_.is_pinned(lb.layer_idx)) {
                    stats_.physical_slot_hits++;
                }
                execute_dense_ffn(lb.layer_idx, seq_pos, /*is_prefill=*/!policy_votes, lb, h_norm_, h_l2, ffn_out_);
                if (tr_ffn) trace::tensor_here("ffn_out", lb.layer_idx, ffn_out_, hp_.d_model);
                for (uint32_t i = 0; i < hp_.d_model; ++i) h_cur_[i] += ffn_out_[i];
                if (tr_ffn) trace::tensor_here("h_after_ffn", lb.layer_idx, h_cur_, hp_.d_model);
            }
            continue;
        }

        if (inst.op == OpCode::LAYER_MOE_FFN) {
            const LayerBindings& lb = bindings_.layers[inst.layer_idx];
            const float h_l2        = vec_l2_norm(h_cur_, hp_.d_model);
            { uint64_t _tn = pal::monotonic_ns(); block_norm_fn()(h_norm_, h_cur_, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps); g_ephase.norm_ns += pal::monotonic_ns() - _tn; g_ephase.norm_calls++; }

            PHASE_BEGIN(router_ns);
            const float* x_rt = prepare_act_for_weights(
                h_norm_, hp_.d_model, lb.w_router.hadamard_fwd, false,
                ggml_uses_q8_K(lb.w_router.type), ggml_uses_q8_0(lb.w_router.type));
            kernels_.gemv_rows(lb.w_router.type, lb.w_router.ptr, x_rt, act_q8k_, act_q80_,
                               router_lgt_, n_router, hp_.d_model, 0ULL, false);

            SelectedExpert selected[LogicalCache::kMaxTopK];
            (void)logical_cache_.route_and_update(lb.layer_idx, seq_pos, gen_steps_,
                                                  router_lgt_, lb.router_bias_f32,
                                                  selected, /*freeze_state=*/!policy_votes,
                                                  &stats_.logical_cache_hits, &stats_.logical_cache_lookups);
            PHASE_END(router_ns);
            record_route_trace(selected, hp_.n_experts_used);

            if (transition_pred_on_) {
                // MoE-Infinity, inference-time half. Two things happen here and they are
                // deliberately separate from the spatial `FatePredictor` above:
                //   observe : record what this layer actually routed to, so the table
                //             learns (layer, prev) -> next from real decisions.
                //   predict : ask what it expects NEXT TOKEN at this same layer, which
                //             the spatial predictor structurally cannot answer, and hand
                //             that to the same prefetch path.
                // Routing, arithmetic and logits are untouched: this only changes which
                // experts are resident when the next token asks for them.
                uint32_t ids[LogicalCache::kMaxTopK];
                for (uint32_t i = 0; i < hp_.n_experts_used && i < LogicalCache::kMaxTopK; ++i) {
                    ids[i] = selected[i].expert_id;
                }
                transition_pred_.observe_decision(lb.layer_idx, ids, hp_.n_experts_used);

                uint32_t pred[TransitionPredictor::kMaxPredicted];
                const uint32_t prev = ids[hp_.n_experts_used > 0 ? hp_.n_experts_used - 1u : 0u];
                const uint32_t got  = transition_pred_.predict(lb.layer_idx, prev,
                                                               transition_topk_, pred);
                if (got > 0) {
                    transition_preds_ += got;
                    for (uint32_t i = 0; i < got; ++i) {
                        for (uint32_t j = 0; j < hp_.n_experts_used; ++j) {
                            if (pred[i] == ids[j]) { transition_hits_++; break; }
                        }
                    }
                    physical_store_.record_prediction(lb.layer_idx, pred, got,
                                                      physical_store_.policy_tick());
                    physical_store_.prefetch_experts_async(lb.layer_idx, pred, got);
                }
            }

            PHASE_BEGIN(shared_ns);
            execute_shared_expert(lb.layer_idx, seq_pos, /*is_prefill=*/!policy_votes, lb, h_norm_, h_l2, h_cur_);
            PHASE_END(shared_ns);
            // Lookahead AFTER the shared expert, not after attention: `h_cur_` now holds
            // h_attn + shared_out, which is the vector the next layer's routed gate is
            // actually applied to. Predicting from h_attn alone drops a term of the same
            // order as the signal being predicted (Strata's router_lookahead_v2.hpp makes
            // the same correction). Purely a prefetch hint: nothing below reads it back.
            issue_fate_lookahead(lb.layer_idx, h_cur_, !policy_votes);

            const float* x_moe = h_norm_;
            if (lb.ffn_exps_in_hadamard && hp_.hadamard.enabled) {
                prism_fwht_forward(h_norm_, had_buf_, hp_.d_model, hp_.hadamard.block_size,
                                   hp_.hadamard.find_signs(hp_.d_model));
                x_moe = had_buf_;
            }
            PHASE_BEGIN(moe_total_ns);
            execute_moe_decode_token(lb.layer_idx, hp_, kernels_, pool_, physical_store_,
                                     selected, x_moe, moe_ws_, h_cur_,
                                     &stats_.physical_slot_hits, &stats_.physical_slot_misses,
                                     &stats_.cold_bytes_read, &stats_.io_stall_ms,
                                     lb.ffn_exps_down_hadamard);
            PHASE_END(moe_total_ns);
            // Activation statistics are recorded *after* the experts were used, so the
            // admission decision for a miss compares against genuinely prior evidence
            // rather than against the observation it is about to make.
            physical_store_.observe_route(lb.layer_idx, selected, hp_.n_experts_used,
                                          physical_store_.policy_tick());
            continue;
        }

        if (inst.op == OpCode::FINAL_LOGITS) {
            if (dense_store_.enabled()) {
                // Cross-Step Keep-Busy: stage stream_schedule_[0] across LM_head + sampling + drafting!
                dense_store_.prefetch_first_streamed_layer();
            }
            std::memcpy(h_pre_norm_, h_cur_, hp_.d_model * sizeof(float));
            { uint64_t _tn = pal::monotonic_ns(); block_norm_fn()(h_norm_, h_cur_, bindings_.output_norm_f32, hp_.d_model, hp_.rms_eps); g_ephase.norm_ns += pal::monotonic_ns() - _tn; g_ephase.norm_calls++; }
            if (out_logits || (cfg_.drafter_log_dir && !cfg_.session_no_log)) {
                float* dst_l = out_logits ? out_logits : logits_buf_;
                const float* x_lm = prepare_act_for_weights(
                    h_norm_, hp_.d_model, bindings_.output_lm_head.hadamard_fwd, false,
                    ggml_uses_q8_K(bindings_.output_lm_head.type),
                    ggml_uses_q8_0(bindings_.output_lm_head.type));
                const uint64_t _t0_logits = pal::monotonic_ns();
                parallel_gemv(bindings_.output_lm_head, x_lm, act_q8k_, act_q80_, dst_l);
                g_ephase.logits_ns += pal::monotonic_ns() - _t0_logits;
                g_ephase.logits_calls += 1;
                g_ephase.logits_rows = hp_.n_vocab;
                g_ephase.logits_cols = hp_.d_model;
                g_ephase.logits_bytes += static_cast<uint64_t>(ggml_row_bytes(bindings_.output_lm_head.type, hp_.d_model)) * hp_.n_vocab;
                if (out_logits && dst_l != logits_buf_) {
                    std::memcpy(logits_buf_, dst_l, hp_.n_vocab * sizeof(float));
                }
            }
        }
    }
}

void MokshaEngine::forward_verify_batch_internal(const int32_t* tokens, uint32_t B,
                                                 uint32_t base_pos) noexcept {
    // True Batched (K+1)-Token Single-Pass Verification (F-01 fix!):
    // Processes [input_token, draft[0], ..., draft[K-1]] together layer-by-layer so
    // execute_moe_prefill_layer_major loads each active cold expert AT MOST ONCE across all B tokens!
    const uint32_t n_router = hp_.n_experts + hp_.n_null_experts;

    for (uint32_t b = 0; b < B; ++b) {
        lookup_token_embd(bindings_.tok_embd, bindings_.tok_embd_hadamard_inv,
                          tokens[b], pf_h_ + static_cast<size_t>(b) * hp_.d_model);
    }

    // One execution list, built by the compiler (see bytecode.cpp). It covers the prefix
    // before the recurrence window, loop_count passes over the window in whichever mode
    // was asked for, and the suffix -- so the geometry is defined once and this loop does
    // not need to know which of the three placements is in force.
    const uint32_t n_exec = bindings_.n_layer_order;
    for (uint32_t ei = 0; ei < n_exec; ++ei) {
        const uint32_t pass = bindings_.layer_pass[ei];
        const uint32_t l    = bindings_.layer_order[ei];
        const uint16_t lflags = bindings_.layer_flags[ei];
        loop_pass_ = pass;
        ++stats_.layer_passes_executed;   // counted, not inferred from loop_count_
        const LayerBindings& lb = bindings_.layers[l];
        if (dense_store_.enabled()) {
            dense_store_.on_enter_layer_attn(l);
        }

        for (uint32_t b = 0; b < B; ++b) {
            float* hb = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
            // Trace only the armed position. The batched prefill handles every earlier
            // prompt token; the reference is compared at one position only.
            const bool tr_fin = trace::wants(base_pos + b);
            if (tr_fin) trace::tensor("h_layer_in", l, hb, hp_.d_model, base_pos + b);
            execute_layer_attention(lb, base_pos + b, hb, proj_out_);
            if (tr_fin) trace::tensor("attn_out", l, proj_out_, hp_.d_model, base_pos + b);
            for (uint32_t i = 0; i < hp_.d_model; ++i) hb[i] += proj_out_[i];
            if (tr_fin) trace::tensor("h_after_attn", l, hb, hp_.d_model, base_pos + b);
        }

        // Loop boundary: fires on the FFN of the window's LAST layer, AFTER attention
        // (matching the decode path where kInstFlagLoopBoundary sits on the FFN
        // instruction). Same damped boundary so speculative verification and exact
        // greedy agree under loop depth.
        if (loop_count_ > 1u && (lflags & kInstFlagLoopBoundary) &&
            (lflags & kInstFlagMidLoop)) {
            for (uint32_t b = 0; b < B; ++b) {
                apply_loop_boundary(pf_h_ + static_cast<size_t>(b) * hp_.d_model,
                                    /*is_final=*/false);
            }
        }

        if (!lb.is_moe) {
            LayerBindings eff_lb = lb;
            bool leased = false;
            if (dense_store_.is_streamed(l)) {
                leased = dense_store_.acquire_layer(
                    l, &eff_lb.w_gate.ptr, &eff_lb.w_up.ptr, &eff_lb.w_down.ptr,
                    &stats_.physical_slot_hits, &stats_.physical_slot_misses,
                    &stats_.cold_bytes_read, &stats_.io_stall_ms);
            } else if (dense_store_.enabled() && dense_store_.is_pinned(l)) {
                stats_.physical_slot_hits++;
            }

            if (!dense_store_.is_streamed(l) || leased) {
                const uint32_t d_m  = hp_.d_model;
                const uint32_t n_ff = eff_lb.w_up.rows;
                const bool can_batch_ffn = (B > 1) &&
                                           (ard_.mode() == MOKSHA_ARD_OFF || ard_.mode() == MOKSHA_ARD_EXACT_ZERO) &&
                                           !eff_lb.w_up.hadamard_fwd && !eff_lb.w_down.hadamard_fwd;
                if (can_batch_ffn) {
                    const ActKind  act         = (eff_lb.w_gate.ptr || hp_.act_kind == ActKind::GELU)
                                                     ? hp_.act_kind
                                                     : ActKind::RELU2;
                    const bool     need_up_q8k = ggml_uses_q8_K(eff_lb.w_up.type) ||
                                                 (eff_lb.w_gate.ptr && ggml_uses_q8_K(eff_lb.w_gate.type));
                    const bool     need_up_q80 = ggml_uses_q8_0(eff_lb.w_up.type) ||
                                                 (eff_lb.w_gate.ptr && ggml_uses_q8_0(eff_lb.w_gate.type));
                    const uint32_t dm_q8k      = (d_m % QK_K == 0) ? (d_m / QK_K) : 0u;
                    const uint32_t dm_q80      = (d_m % QK8_0 == 0) ? (d_m / QK8_0) : 0u;

                    for (uint32_t b = 0; b < B; ++b) {
                        float* xn = pf_ffn_in_ + static_cast<size_t>(b) * d_m;
                        block_norm_fn()(xn, pf_h_ + static_cast<size_t>(b) * d_m,
                                         eff_lb.ffn_norm_f32, d_m, hp_.rms_eps);
                        if (dm_q8k && need_up_q8k) {
                            kernels_.quantize_q8_K(xn, pf_q8k_ + static_cast<size_t>(b) * dm_q8k, d_m, nullptr, nullptr);
                        }
                        if (dm_q80 && need_up_q80) {
                            kernels_.quantize_q8_0(xn, pf_q80_ + static_cast<size_t>(b) * dm_q80, d_m, nullptr);
                        }
                    }

                    parallel_gemm_gate_up(eff_lb.w_gate, eff_lb.w_up, act, pf_ffn_in_, d_m,
                                          pf_q8k_, pf_q80_, pf_ffn_gate_, pf_ffn_up_, n_ff, B);

                    const uint32_t n_panels    = n_ff / 256;
                    const bool     use_skip    = (ard_.mode() == MOKSHA_ARD_EXACT_ZERO) &&
                                                 (n_ff % QK_K == 0) && (n_panels <= 64);
                    const bool     need_dn_q8k = ggml_uses_q8_K(eff_lb.w_down.type);
                    const bool     need_dn_q80 = ggml_uses_q8_0(eff_lb.w_down.type);
                    const uint32_t ff_q8k      = (n_ff % QK_K == 0) ? (n_ff / QK_K) : 0u;
                    const uint32_t ff_q80      = (n_ff % QK8_0 == 0) ? (n_ff / QK8_0) : 0u;
                    uint64_t       zmasks[kMaxSpecBatch] = {};

                    for (uint32_t b = 0; b < B; ++b) {
                        const float* mid_b = pf_ffn_gate_ + static_cast<size_t>(b) * n_ff;
                        if (ff_q8k && (need_dn_q8k || (use_skip && !need_dn_q80))) {
                            kernels_.quantize_q8_K(mid_b, pf_q8k_ + static_cast<size_t>(b) * ff_q8k,
                                                   n_ff, use_skip ? &zmasks[b] : nullptr, nullptr);
                        }
                        if (ff_q80 && need_dn_q80) {
                            kernels_.quantize_q8_0(mid_b, pf_q80_ + static_cast<size_t>(b) * ff_q80,
                                                   n_ff, (use_skip && !need_dn_q8k) ? &zmasks[b] : nullptr);
                        }
                        if (use_skip) {
                            stats_.ard_panels_total += n_panels;
                            for (uint32_t p = 0; p < n_panels; ++p) {
                                stats_.ard_panels_omitted += ((zmasks[b] >> p) & 1ULL);
                            }
                        }
                    }

                    parallel_gemm(eff_lb.w_down, pf_ffn_gate_, n_ff, pf_q8k_, pf_q80_, pf_ffn_out_,
                                  d_m, B, use_skip ? zmasks : nullptr);
                    if (leased) {
                        update_dense_secant(l, loop_pass_, pf_ffn_in_, pf_ffn_out_);
                    }
                    for (uint32_t b = 0; b < B; ++b) {
                        float*       hb = pf_h_ + static_cast<size_t>(b) * d_m;
                        const float* yb = pf_ffn_out_ + static_cast<size_t>(b) * d_m;
                        for (uint32_t i = 0; i < d_m; ++i) hb[i] += yb[i];
                    }
                } else {
                    for (uint32_t b = 0; b < B; ++b) {
                        float* hb        = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
                        const float h_l2 = vec_l2_norm(hb, hp_.d_model);
                        block_norm_fn()(h_norm_, hb, eff_lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                        const uint32_t saved_gs = gen_steps_;
                        gen_steps_ = saved_gs + b;
                        execute_dense_ffn(l, base_pos + b, /*is_prefill=*/false, eff_lb, h_norm_, h_l2, ffn_out_);
                        gen_steps_ = saved_gs;
                        if (leased && b == 0) {
                            update_dense_secant(l, loop_pass_, h_norm_, ffn_out_);
                        }
                        for (uint32_t i = 0; i < hp_.d_model; ++i) hb[i] += ffn_out_[i];
                    }
                }
            }
            if (leased) {
                dense_store_.release_layer(l);
            }
        } else {
            for (uint32_t b = 0; b < B; ++b) {
                float* hb        = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
                float* x_in      = pf_ffn_in_ + static_cast<size_t>(b) * hp_.d_model;
                const float h_l2 = vec_l2_norm(hb, hp_.d_model);
                block_norm_fn()(x_in, hb, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                const float* x_rt = prepare_act_for_weights(
                    x_in, hp_.d_model, lb.w_router.hadamard_fwd, false,
                    ggml_uses_q8_K(lb.w_router.type), ggml_uses_q8_0(lb.w_router.type));
                kernels_.gemv_rows(lb.w_router.type, lb.w_router.ptr, x_rt, act_q8k_, act_q80_,
                                   router_lgt_, n_router, hp_.d_model, 0ULL, false);

                SelectedExpert* sel = pf_routes_ + static_cast<size_t>(b) * hp_.n_experts_used;
                (void)logical_cache_.route_and_update(l, base_pos + b, gen_steps_ + b,
                                                      router_lgt_, lb.router_bias_f32, sel,
                                                      /*freeze_state=*/false,
                                                      &stats_.logical_cache_hits, &stats_.logical_cache_lookups);
                record_route_trace(sel, hp_.n_experts_used);

                const uint32_t saved_gs = gen_steps_;
                gen_steps_ = saved_gs + b;
                execute_shared_expert(l, base_pos + b, /*is_prefill=*/false, lb, x_in, h_l2, hb);
                gen_steps_ = saved_gs;

                // Lookahead from h_attn + shared_out -- the residual the next layer's routed
                // gate sees -- and once per layer, not once per batch element: every element
                // of this batch asks the same layer the same question, and the last write
                // would otherwise win arbitrarily. Batching only ever widened PSR's lookahead,
                // never narrowed it, so this is not a loss.
                if (b + 1 == B) {
                    issue_fate_lookahead(l, hb, /*freeze_l=*/false);
                }

                if (lb.ffn_exps_in_hadamard && hp_.hadamard.enabled) {
                    prism_fwht_forward(x_in, had_buf_, hp_.d_model, hp_.hadamard.block_size,
                                       hp_.hadamard.find_signs(hp_.d_model));
                    std::memcpy(x_in, had_buf_, hp_.d_model * sizeof(float));
                }
            }

            // Single Layer-Major MoE sweep across all B = K+1 verify tokens!
            execute_moe_prefill_layer_major(
                l, B, hp_, kernels_, pool_, physical_store_, pf_routes_, pf_ffn_in_,
                moe_ws_, pf_h_, /*policy_votes=*/true, &stats_.physical_slot_hits,
                &stats_.physical_slot_misses, &stats_.cold_bytes_read, &stats_.io_stall_ms,
                lb.ffn_exps_down_hadamard);
            for (uint32_t b = 0; b < B; ++b) {
                physical_store_.observe_route(
                    l, pf_routes_ + static_cast<size_t>(b) * hp_.n_experts_used,
                    hp_.n_experts_used, physical_store_.policy_tick());
            }
        }
    }
    loop_pass_ = 0;

    // Final-loop boundary: mirrors the decode path's FINAL_LOGITS boundary.
    if (loop_count_ > 1u && loop_span_ > 0u) {
        for (uint32_t b = 0; b < B; ++b) {
            apply_loop_boundary(pf_h_ + static_cast<size_t>(b) * hp_.d_model,
                                /*is_final=*/true);
        }
    }

    if (dense_store_.enabled()) {
        dense_store_.prefetch_first_streamed_layer();
    }
    for (uint32_t b = 0; b < B; ++b) {
        const float* hb = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
        float* hn_dst   = spec_h_norm_ + static_cast<size_t>(b) * hp_.d_model;
        block_norm_fn()(hn_dst, hb, bindings_.output_norm_f32, hp_.d_model, hp_.rms_eps);
    }
    const float* lm_x_batch = spec_h_norm_;
    if (bindings_.output_lm_head.hadamard_fwd && hp_.hadamard.enabled) {
        const int32_t* signs = hp_.hadamard.find_signs(hp_.d_model);
        for (uint32_t b = 0; b < B; ++b) {
            prism_fwht_forward(spec_h_norm_ + static_cast<size_t>(b) * hp_.d_model,
                               pf_h_ + static_cast<size_t>(b) * hp_.d_model,
                               hp_.d_model, hp_.hadamard.block_size, signs);
        }
        lm_x_batch = pf_h_;
    }
    const bool lm_q8k   = ggml_uses_q8_K(bindings_.output_lm_head.type);
    const bool lm_q80   = ggml_uses_q8_0(bindings_.output_lm_head.type);
    const size_t q8k_st = (hp_.d_model + QK_K - 1) / QK_K;
    const size_t q80_st = (hp_.d_model + QK8_0 - 1) / QK8_0;
    for (uint32_t b = 0; b < B; ++b) {
        const float* xb = lm_x_batch + static_cast<size_t>(b) * hp_.d_model;
        if (lm_q8k && (hp_.d_model % QK_K == 0)) {
            kernels_.quantize_q8_K(xb, pf_q8k_ + b * q8k_st, hp_.d_model, nullptr, nullptr);
        }
        if (lm_q80 && (hp_.d_model % QK8_0 == 0)) {
            kernels_.quantize_q8_0(xb, pf_q80_ + b * q80_st, hp_.d_model, nullptr);
        }
    }
    parallel_gemm(bindings_.output_lm_head, lm_x_batch, hp_.d_model,
                  pf_q8k_, pf_q80_, spec_logits_, hp_.n_vocab, B);
}

void MokshaEngine::run_prefill_chunk_batched(const int32_t* chunk_tokens, uint32_t B,
                                             uint32_t base_pos) noexcept {
    const uint32_t d_m      = hp_.d_model;
    const uint32_t kd       = hp_.head_dim;
    const uint32_t vd       = hp_.eff_v_head_dim();
    const uint32_t k_dim    = hp_.n_kv_heads * kd;
    const uint32_t v_dim    = hp_.n_kv_heads * vd;
    const uint32_t ao_dim   = hp_.n_heads * vd;
    const uint32_t n_router = hp_.n_experts + hp_.n_null_experts;

    for (uint32_t b = 0; b < B; ++b) {
        lookup_token_embd(bindings_.tok_embd, bindings_.tok_embd_hadamard_inv,
                          chunk_tokens[b], pf_h_ + static_cast<size_t>(b) * d_m);
        if (trace::wants(base_pos + b)) {
            trace::tensor("embd", 0, pf_h_ + static_cast<size_t>(b) * d_m, d_m, base_pos + b);
        }
        record_token_history(chunk_tokens[b]);
    }

    // Looped-Transformer: re-execute the spanned stack `loop_count_` times over the same
    // weights (identical RAM / disk footprint, deeper effective network).
    // One execution list, built by the compiler (see bytecode.cpp). It covers the prefix
    // before the recurrence window, loop_count passes over the window in whichever mode
    // was asked for, and the suffix -- so the geometry is defined once and this loop does
    // not need to know which of the three placements is in force.
    const uint32_t n_exec = bindings_.n_layer_order;
    for (uint32_t ei = 0; ei < n_exec; ++ei) {
        const uint32_t pass = bindings_.layer_pass[ei];
        const uint32_t l    = bindings_.layer_order[ei];
        loop_pass_ = pass;
        ++stats_.layer_passes_executed;   // counted, not inferred from loop_count_
        const LayerBindings& lb = bindings_.layers[l];
        if (dense_store_.enabled()) {
            dense_store_.on_enter_layer_attn(l);
        }

        // --------------------------------------------------------------------
        // 1. Batched Attention Block across all B tokens
        // --------------------------------------------------------------------
        if (!lb.is_mla && !lb.is_gdn) {
            const bool need_qkv_q8k = ggml_uses_q8_K(lb.wq.type) || ggml_uses_q8_K(lb.wk.type) || ggml_uses_q8_K(lb.wv.type);
            const bool need_qkv_q80 = ggml_uses_q8_0(lb.wq.type) || ggml_uses_q8_0(lb.wk.type) || ggml_uses_q8_0(lb.wv.type);
            const uint32_t q8k_s    = (d_m % QK_K == 0) ? (d_m / QK_K) : 0u;
            const uint32_t q80_s    = (d_m % QK8_0 == 0) ? (d_m / QK8_0) : 0u;

            for (uint32_t b = 0; b < B; ++b) {
                float* xn = pf_ffn_in_ + static_cast<size_t>(b) * d_m;
                block_norm_fn()(xn, pf_h_ + static_cast<size_t>(b) * d_m, lb.attn_norm_f32, d_m, hp_.rms_eps);
                if (trace::wants(base_pos + b)) {
                    trace::tensor("attn_norm_out", l, xn, d_m, base_pos + b);
                }
                if (lb.wq.hadamard_fwd && hp_.hadamard.enabled) {
                    prism_fwht_forward(xn, had_buf_, d_m, hp_.hadamard.block_size, hp_.hadamard.find_signs(d_m));
                    std::memcpy(xn, had_buf_, d_m * sizeof(float));
                }
                if (q8k_s && need_qkv_q8k) {
                    kernels_.quantize_q8_K(xn, pf_q8k_ + static_cast<size_t>(b) * q8k_s, d_m, nullptr, nullptr);
                }
                if (q80_s && need_qkv_q80) {
                    kernels_.quantize_q8_0(xn, pf_q80_ + static_cast<size_t>(b) * q80_s, d_m, nullptr);
                }
            }

            const uint32_t q_stride = lb.wq.rows;
            parallel_gemm_qkv(lb.wq, pf_q_, q_stride,
                              lb.wk, pf_k_, k_dim,
                              lb.wv, pf_v_, v_dim,
                              pf_ffn_in_, d_m, pf_q8k_, pf_q80_, B);

            for (uint32_t b = 0; b < B; ++b) {
                float* qb_raw = pf_q_ + static_cast<size_t>(b) * q_stride;
                float* kb     = pf_k_ + static_cast<size_t>(b) * k_dim;
                float* vb     = pf_v_ + static_cast<size_t>(b) * v_dim;
                float* aob    = pf_attn_out_ + static_cast<size_t>(b) * ao_dim;

                if (lb.q_bias_f32) {
                    for (uint32_t i = 0; i < q_stride; ++i) qb_raw[i] += lb.q_bias_f32[i];
                }
                float* qb = qb_raw;
                const uint32_t q_dim    = hp_.n_heads * kd;
                const uint32_t z_stride = (ao_dim > q_dim) ? ao_dim : q_dim;
                if (lb.wq_has_interleaved_gate) {
                    qb       = q_buf_;
                    float* z = pf_z_gate_ + static_cast<size_t>(b) * z_stride;
                    for (uint32_t h = 0; h < hp_.n_heads; ++h) {
                        const float* src_h = qb_raw + static_cast<size_t>(h) * 2 * kd;
                        std::memcpy(qb + static_cast<size_t>(h) * kd, src_h, kd * sizeof(float));
                        std::memcpy(z + static_cast<size_t>(h) * kd, src_h + kd, kd * sizeof(float));
                    }
                }
                if (lb.k_bias_f32) {
                    for (uint32_t i = 0; i < k_dim; ++i) kb[i] += lb.k_bias_f32[i];
                }
                if (lb.v_bias_f32) {
                    for (uint32_t i = 0; i < v_dim; ++i) vb[i] += lb.v_bias_f32[i];
                }
                if (lb.q_norm_f32) {
                    for (uint32_t h = 0; h < hp_.n_heads; ++h) {
                        float* qh = qb + static_cast<size_t>(h) * kd;
                        qk_norm_fn()(qh, qh, lb.q_norm_f32, kd, hp_.rms_eps);
                    }
                }
                if (lb.k_norm_f32) {
                    for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
                        float* kptr = kb + static_cast<size_t>(kh) * kd;
                        qk_norm_fn()(kptr, kptr, lb.k_norm_f32, kd, hp_.rms_eps);
                    }
                }
                if (trace::wants(base_pos + b)) {
                    trace::tensor("k_pre_rope", l, kb, hp_.n_kv_heads * kd, base_pos + b);
                    trace::tensor("q_pre_rope", l, qb, hp_.n_heads * kd, base_pos + b);
                }
                if (lb.use_rope) {
                    rope_inplace_scaled(kernels_, qb, hp_.n_heads, kd, hp_.rope_dim,
                                        base_pos + b, hp_.rope_freq_base, hp_.rope_freq_scale, hp_.rope_neox);
                    rope_inplace_scaled(kernels_, kb, hp_.n_kv_heads, kd, hp_.rope_dim,
                                        base_pos + b, hp_.rope_freq_base, hp_.rope_freq_scale, hp_.rope_neox);
                }

                if (trace::wants(base_pos + b)) {
                    trace::tensor("q_post_rope", l, qb, hp_.n_heads * kd, base_pos + b);
                    trace::tensor("k_post_rope", l, kb, hp_.n_kv_heads * kd, base_pos + b);
                    trace::tensor("v_pre_kv", l, vb, hp_.n_kv_heads * vd, base_pos + b);
                }
                kv_.store_kv(l, base_pos + b, kb, vb);
                kv_.attention_decode(l, base_pos + b, kernels_, pool_, qb, aob);
                if (trace::wants(base_pos + b)) {
                    trace::tensor("attn_heads", l, aob, ao_dim, base_pos + b);
                }

                if (lb.wq_has_interleaved_gate) {
                    const float* z    = pf_z_gate_ + static_cast<size_t>(b) * z_stride;
                    const uint32_t gn = (ao_dim < q_dim) ? ao_dim : q_dim;
                    for (uint32_t i = 0; i < gn; ++i) {
                        aob[i] *= 1.0f / (1.0f + std::exp(-z[i]));
                    }
                }
            }

            const bool need_wo_q8k = ggml_uses_q8_K(lb.wo.type);
            const bool need_wo_q80 = ggml_uses_q8_0(lb.wo.type);
            const uint32_t ao_q8k  = (ao_dim % QK_K == 0) ? (ao_dim / QK_K) : 0u;
            const uint32_t ao_q80  = (ao_dim % QK8_0 == 0) ? (ao_dim / QK8_0) : 0u;
            for (uint32_t b = 0; b < B; ++b) {
                float* aob = pf_attn_out_ + static_cast<size_t>(b) * ao_dim;
                if (lb.wo.hadamard_fwd && hp_.hadamard.enabled) {
                    prism_fwht_forward(aob, had_buf_, ao_dim, hp_.hadamard.block_size,
                                       hp_.hadamard.find_signs(ao_dim));
                    std::memcpy(aob, had_buf_, ao_dim * sizeof(float));
                }
                if (ao_q8k && need_wo_q8k) {
                    kernels_.quantize_q8_K(aob, pf_q8k_ + static_cast<size_t>(b) * ao_q8k, ao_dim, nullptr, nullptr);
                }
                if (ao_q80 && need_wo_q80) {
                    kernels_.quantize_q8_0(aob, pf_q80_ + static_cast<size_t>(b) * ao_q80, ao_dim, nullptr);
                }
            }

            parallel_gemm(lb.wo, pf_attn_out_, ao_dim, pf_q8k_, pf_q80_, pf_ffn_out_, d_m, B);
            for (uint32_t b = 0; b < B; ++b) {
                float*       hb = pf_h_ + static_cast<size_t>(b) * d_m;
                const float* ob = pf_ffn_out_ + static_cast<size_t>(b) * d_m;
                if (lb.o_bias_f32) {
                    for (uint32_t i = 0; i < d_m; ++i) hb[i] += ob[i] + lb.o_bias_f32[i];
                } else {
                    for (uint32_t i = 0; i < d_m; ++i) hb[i] += ob[i];
                }
            }
        } else {
            for (uint32_t b = 0; b < B; ++b) {
                float* hb = pf_h_ + static_cast<size_t>(b) * d_m;
                // Trace the armed position only: earlier prompt tokens are compared
                // elsewhere against a reference's single-pass prefill, which is different
                // arithmetic, so dumping them would measure the schedule and not the math.
                const bool tr_b = trace::wants(base_pos + b);
                if (tr_b) trace::tensor("h_layer_in", l, hb, d_m, base_pos + b);
                execute_layer_attention(lb, base_pos + b, hb, proj_out_);
                if (tr_b) trace::tensor("attn_out", l, proj_out_, d_m, base_pos + b);
                for (uint32_t i = 0; i < d_m; ++i) hb[i] += proj_out_[i];
                if (tr_b) trace::tensor("h_after_attn", l, hb, d_m, base_pos + b);
            }
        }

        // --------------------------------------------------------------------
        // 2. Batched FFN Block (Dense or Layer-Major MoE) across all B tokens
        // --------------------------------------------------------------------
        if (!lb.is_moe) {
            LayerBindings eff_lb = lb;
            bool leased = false;
            if (dense_store_.is_streamed(l)) {
                leased = dense_store_.acquire_layer(
                    l, &eff_lb.w_gate.ptr, &eff_lb.w_up.ptr, &eff_lb.w_down.ptr,
                    &stats_.physical_slot_hits, &stats_.physical_slot_misses,
                    &stats_.cold_bytes_read, &stats_.io_stall_ms);
            } else if (dense_store_.enabled() && dense_store_.is_pinned(l)) {
                stats_.physical_slot_hits++;
            }

            if (!dense_store_.is_streamed(l) || leased) {
                const uint32_t n_ff        = eff_lb.w_up.rows;
                const ActKind  act         = eff_lb.w_gate.ptr ? hp_.act_kind : ActKind::RELU2;
                const bool     need_up_q8k = ggml_uses_q8_K(eff_lb.w_up.type) || (eff_lb.w_gate.ptr && ggml_uses_q8_K(eff_lb.w_gate.type));
                const bool     need_up_q80 = ggml_uses_q8_0(eff_lb.w_up.type) || (eff_lb.w_gate.ptr && ggml_uses_q8_0(eff_lb.w_gate.type));
                const uint32_t dm_q8k      = (d_m % QK_K == 0) ? (d_m / QK_K) : 0u;
                const uint32_t dm_q80      = (d_m % QK8_0 == 0) ? (d_m / QK8_0) : 0u;

                for (uint32_t b = 0; b < B; ++b) {
                    float* xn = pf_ffn_in_ + static_cast<size_t>(b) * d_m;
                    block_norm_fn()(xn, pf_h_ + static_cast<size_t>(b) * d_m, eff_lb.ffn_norm_f32, d_m, hp_.rms_eps);
                    if (eff_lb.w_up.hadamard_fwd && hp_.hadamard.enabled) {
                        prism_fwht_forward(xn, had_buf_, d_m, hp_.hadamard.block_size, hp_.hadamard.find_signs(d_m));
                        std::memcpy(xn, had_buf_, d_m * sizeof(float));
                    }
                    if (dm_q8k && need_up_q8k) {
                        kernels_.quantize_q8_K(xn, pf_q8k_ + static_cast<size_t>(b) * dm_q8k, d_m, nullptr, nullptr);
                    }
                    if (dm_q80 && need_up_q80) {
                        kernels_.quantize_q8_0(xn, pf_q80_ + static_cast<size_t>(b) * dm_q80, d_m, nullptr);
                    }
                }

                parallel_gemm_gate_up(eff_lb.w_gate, eff_lb.w_up, act, pf_ffn_in_, d_m,
                                      pf_q8k_, pf_q80_, pf_ffn_gate_, pf_ffn_up_, n_ff, B);

                const uint32_t n_panels    = n_ff / 256;
                const bool     use_skip    = (ard_.mode() != MOKSHA_ARD_OFF) && (n_ff % QK_K == 0) &&
                                             (n_panels <= 64) && !eff_lb.w_down.hadamard_fwd;
                const bool     need_dn_q8k = ggml_uses_q8_K(eff_lb.w_down.type);
                const bool     need_dn_q80 = ggml_uses_q8_0(eff_lb.w_down.type);
                const uint32_t ff_q8k      = (n_ff % QK_K == 0) ? (n_ff / QK_K) : 0u;
                const uint32_t ff_q80      = (n_ff % QK8_0 == 0) ? (n_ff / QK8_0) : 0u;
                uint64_t       zmasks[kPrefillChunk] = {};

                for (uint32_t b = 0; b < B; ++b) {
                    float* mid_b = pf_ffn_gate_ + static_cast<size_t>(b) * n_ff;
                    if (eff_lb.w_down.hadamard_fwd && hp_.hadamard.enabled) {
                        prism_fwht_forward(mid_b, had_buf_, n_ff, hp_.hadamard.block_size,
                                           hp_.hadamard.find_signs(n_ff));
                        std::memcpy(mid_b, had_buf_, n_ff * sizeof(float));
                    }
                    if (ff_q8k && (need_dn_q8k || (use_skip && !need_dn_q80))) {
                        kernels_.quantize_q8_K(mid_b, pf_q8k_ + static_cast<size_t>(b) * ff_q8k, n_ff,
                                               use_skip ? &zmasks[b] : nullptr, nullptr);
                    }
                    if (ff_q80 && need_dn_q80) {
                        kernels_.quantize_q8_0(mid_b, pf_q80_ + static_cast<size_t>(b) * ff_q80, n_ff,
                                               (use_skip && !need_dn_q8k) ? &zmasks[b] : nullptr);
                    }
                    if (use_skip) {
                        stats_.ard_panels_total += n_panels;
                        for (uint32_t p = 0; p < n_panels; ++p) {
                            stats_.ard_panels_omitted += ((zmasks[b] >> p) & 1ULL);
                        }
                    }
                }

                parallel_gemm(eff_lb.w_down, pf_ffn_gate_, n_ff, pf_q8k_, pf_q80_, pf_ffn_out_, d_m, B,
                              use_skip ? zmasks : nullptr);
                for (uint32_t b = 0; b < B; ++b) {
                    float*       hb = pf_h_ + static_cast<size_t>(b) * d_m;
                    const float* ob = pf_ffn_out_ + static_cast<size_t>(b) * d_m;
                    for (uint32_t i = 0; i < d_m; ++i) hb[i] += ob[i];
                }
            }
            if (leased) {
                dense_store_.release_layer(l);
            }
        } else {
            float pf_h_l2[kPrefillChunk];
            for (uint32_t b = 0; b < B; ++b) {
                float* hb   = pf_h_ + static_cast<size_t>(b) * d_m;
                float* x_in = pf_ffn_in_ + static_cast<size_t>(b) * d_m;
                pf_h_l2[b]  = vec_l2_norm(hb, d_m);
                block_norm_fn()(x_in, hb, lb.ffn_norm_f32, d_m, hp_.rms_eps);
            }

            const bool uma_routed =
                (lb.w_router.type == GgmlType::F32) &&
                !lb.w_router.hadamard_fwd &&
                should_offload_batch_to_uma(vk_ctx_, B) &&
                dispatch_uma_prefill_f32_gemm(
                    &vk_ctx_, static_cast<const float*>(lb.w_router.ptr),
                    pf_ffn_in_, router_lgt_, n_router, B, d_m, &pool_);

            for (uint32_t b = 0; b < B; ++b) {
                float* hb    = pf_h_ + static_cast<size_t>(b) * d_m;
                float* x_in  = pf_ffn_in_ + static_cast<size_t>(b) * d_m;
                float* r_lgt = router_lgt_ + static_cast<size_t>(b) * n_router;

                if (!uma_routed) {
                    const float* x_rt = prepare_act_for_weights(
                        x_in, d_m, lb.w_router.hadamard_fwd, false,
                        ggml_uses_q8_K(lb.w_router.type), ggml_uses_q8_0(lb.w_router.type));
                    kernels_.gemv_rows(lb.w_router.type, lb.w_router.ptr, x_rt, act_q8k_, act_q80_,
                                       r_lgt, n_router, d_m, 0ULL, false);
                }

                SelectedExpert* sel = pf_routes_ + static_cast<size_t>(b) * hp_.n_experts_used;
                (void)logical_cache_.route_and_update(l, base_pos + b, 0,
                                                      r_lgt, lb.router_bias_f32, sel,
                                                      /*freeze_state=*/true, nullptr, nullptr);
                record_route_trace(sel, hp_.n_experts_used);

                execute_shared_expert(l, base_pos + b, /*is_prefill=*/true, lb, x_in, pf_h_l2[b], hb);

                if (lb.ffn_exps_in_hadamard && hp_.hadamard.enabled) {
                    prism_fwht_forward(x_in, had_buf_, d_m, hp_.hadamard.block_size,
                                       hp_.hadamard.find_signs(d_m));
                    std::memcpy(x_in, had_buf_, d_m * sizeof(float));
                }
            }

            execute_moe_prefill_layer_major(
                l, B, hp_, kernels_, pool_, physical_store_, pf_routes_, pf_ffn_in_,
                moe_ws_, pf_h_, /*policy_votes=*/false, &stats_.physical_slot_hits,
                &stats_.physical_slot_misses, &stats_.cold_bytes_read, &stats_.io_stall_ms,
                lb.ffn_exps_down_hadamard);
            for (uint32_t b = 0; b < B; ++b) {
                physical_store_.observe_route(
                    l, pf_routes_ + static_cast<size_t>(b) * hp_.n_experts_used,
                    hp_.n_experts_used, physical_store_.policy_tick());
            }
        }
    }
    loop_pass_ = 0;
}

void MokshaEngine::record_token_history(int32_t tok) noexcept {
    if (!tok_hist_ || tok_hist_cap_ == 0) return;
    if (tok_hist_len_ < tok_hist_cap_) {
        tok_hist_[tok_hist_len_++] = tok;
    } else {
        std::memmove(tok_hist_, tok_hist_ + 1, (tok_hist_cap_ - 1) * sizeof(int32_t));
        tok_hist_[tok_hist_cap_ - 1] = tok;
    }
}

moksha_status_t MokshaEngine::prefill(const int32_t* tokens, uint32_t n_tokens,
                                      float* out_logits) noexcept {
    if (!tokens || n_tokens == 0) return MOKSHA_ERR_INVALID_ARG;
    if (kv_.seq_len() + n_tokens > kv_.max_seq_len()) return MOKSHA_ERR_OUT_OF_MEMORY;

    if (trace::enabled()) {
        trace::arm(static_cast<uint32_t>(kv_.seq_len()) + n_tokens - 1u);
    }

    const uint64_t t0      = pal::monotonic_ns();
    const bool     has_nx  = bindings_.nextn.enabled && cfg_.enable_speculative;
    const bool     had_prev = (kv_.seq_len() > 0);
    uint32_t       offset  = 0;

    while (offset < n_tokens) {
        const uint32_t B        = (n_tokens - offset > kPrefillChunk) ? kPrefillChunk : (n_tokens - offset);
        const uint32_t base_pos = kv_.seq_len();

        if (has_nx && (offset > 0 || had_prev)) {
            forward_nextn_step(h_pre_norm_, tokens[offset], nextn_kv_pos_++, nextn_h_, nullptr);
        }

        if (B == 1) {
            const bool need_l = (offset + 1 == n_tokens);
            forward_single_token_internal(tokens[offset], base_pos,
                                          /*policy_votes=*/false, need_l ? out_logits : nullptr);
            kv_.advance_pos(1);
            record_token_history(tokens[offset]);
        } else {
            run_prefill_chunk_batched(tokens + offset, B, base_pos);
            kv_.advance_pos(B);

            if (has_nx) {
                for (uint32_t b = 0; b + 1 < B; ++b) {
                    forward_nextn_step(pf_h_ + static_cast<size_t>(b) * hp_.d_model,
                                       tokens[offset + b + 1], nextn_kv_pos_++, nextn_h_, nullptr);
                }
            }

            const float* h_last = pf_h_ + static_cast<size_t>(B - 1) * hp_.d_model;
            std::memcpy(h_cur_, h_last, hp_.d_model * sizeof(float));
            std::memcpy(h_pre_norm_, h_last, hp_.d_model * sizeof(float));

            if (offset + B == n_tokens) {
                if (dense_store_.enabled()) {
                    dense_store_.prefetch_first_streamed_layer();
                }
                { uint64_t _tn = pal::monotonic_ns(); block_norm_fn()(h_norm_, h_cur_, bindings_.output_norm_f32, hp_.d_model, hp_.rms_eps); g_ephase.norm_ns += pal::monotonic_ns() - _tn; g_ephase.norm_calls++; }
                float* dst_l = out_logits ? out_logits : logits_buf_;
                const float* x_lm = prepare_act_for_weights(
                    h_norm_, hp_.d_model, bindings_.output_lm_head.hadamard_fwd, false,
                    ggml_uses_q8_K(bindings_.output_lm_head.type),
                    ggml_uses_q8_0(bindings_.output_lm_head.type));
                parallel_gemv(bindings_.output_lm_head, x_lm, act_q8k_, act_q80_, dst_l);
                if (out_logits && dst_l != logits_buf_) {
                    std::memcpy(logits_buf_, dst_l, hp_.n_vocab * sizeof(float));
                }
            }
        }
        offset += B;
    }

    stats_.prefill_tokens += n_tokens;
    stats_.prefill_ms     += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
    if (physical_store_.consume_io_error() || dense_store_.consume_io_error()) {
        std::snprintf(last_err_, sizeof(last_err_), "Disk I/O read failure during prefill");
        return MOKSHA_ERR_IO;
    }
    return MOKSHA_OK;
}

moksha_status_t MokshaEngine::decode_step(int32_t token_id, float* out_logits) noexcept {
    if (kv_.seq_len() >= kv_.max_seq_len()) return MOKSHA_ERR_OUT_OF_MEMORY;
    const uint64_t t0  = pal::monotonic_ns();
    const uint32_t pos = kv_.seq_len();

    if (bindings_.nextn.enabled && cfg_.enable_speculative && pos > 0) {
        std::memcpy(pf_h_prev_, h_pre_norm_, hp_.d_model * sizeof(float));
        forward_nextn_step(pf_h_prev_, token_id, nextn_kv_pos_++, nextn_h_, nullptr);
    }

    kv_autotune_arm();   // no-op unless a calibration window is open
    forward_single_token_internal(token_id, pos, /*policy_votes=*/true, out_logits);
    kv_autotune_collect();   // consumes the attention row this step just produced
    if (physical_store_.consume_io_error() || dense_store_.consume_io_error()) {
        std::snprintf(last_err_, sizeof(last_err_), "Disk I/O read failure during decode_step");
        return MOKSHA_ERR_IO;
    }
    kv_.advance_pos(1);
    record_token_history(token_id);
    gen_steps_++;

    if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
        const float* raw_l = out_logits ? out_logits : logits_buf_;
        const int32_t greedy_next = sample_greedy_argmax(raw_l, hp_.n_vocab);
        drafter_cap_.record_verified_step(seq_id_, pos, token_id, greedy_next, h_norm_, raw_l,
                                          hp_.n_vocab, false, -1, false,
                                          /*provisional_next_token=*/true);
    }

    stats_.decode_tokens += 1;
    stats_.decode_ms     += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
    trace_token_done();

    // SHERLOCK phase timing (gated by MOKSHA_TRACE=1). Printed every 20 decode steps.
    static const bool kTrace = [](){ const char* v = std::getenv("MOKSHA_TRACE"); return v && v[0] == '1'; }();
    if (kTrace && stats_.decode_tokens % 20 == 0 && (g_ephase.attn_ns + g_ephase.router_ns +
                                            g_ephase.shared_ns + g_ephase.moe_total_ns + g_ephase.logits_ns) > 0) {
        const double tot_ms = (g_ephase.attn_ns + g_ephase.router_ns + g_ephase.shared_ns +
                               g_ephase.moe_total_ns + g_ephase.logits_ns) * 1e-6;
        uint64_t tp_dispatches = 0, tp_futex_waits = 0;
        threadpool_stats(&tp_dispatches, &tp_futex_waits);
        std::fprintf(stderr, "\n[SHERLOCK] decode steps=%llu tot=%.2fms\n"
                             "  attention : %7.2fms (%4.1f%%)\n"
                             "    qkv_proj : %7.2fms\n"
                             "    read_out : %7.2fms\n"
                             "    wo_proj  : %7.2fms\n"
                             "  router    : %7.2fms (%4.1f%%)\n"
                             "  shared    : %7.2fms (%4.1f%%)\n"
                             "  moe_total : %7.2fms (%4.1f%%)\n"
                             "  logits    : %7.2fms (%4.1f%%) rows=%u cols=%u calls=%u bytes=%.2f MiB\n"
                             "  gemv      : calls=%u bytes=%.2f MiB (total) | attn calls=%u bytes=%.2f MiB | ffn+other calls=%u bytes=%.2f MiB\n"
                             "  norm      : %7.2fms  calls=%u (decode-path rmsnorm)\n"
                             "  tp_dispatches=%llu tp_futex_waits=%llu\n",
                     static_cast<unsigned long long>(stats_.decode_tokens), tot_ms,
                     g_ephase.attn_ns * 1e-6, g_ephase.attn_ns * 100.0 / (tot_ms * 1e6 + 1e-9),
                     g_ephase.attn_qkv_ns * 1e-6,
                     g_ephase.attn_read_ns * 1e-6,
                     g_ephase.attn_wo_ns * 1e-6,
                     g_ephase.router_ns * 1e-6, g_ephase.router_ns * 100.0 / (tot_ms * 1e6 + 1e-9),
                     g_ephase.shared_ns * 1e-6, g_ephase.shared_ns * 100.0 / (tot_ms * 1e6 + 1e-9),
                     g_ephase.moe_total_ns * 1e-6, g_ephase.moe_total_ns * 100.0 / (tot_ms * 1e6 + 1e-9),
                     g_ephase.logits_ns * 1e-6, g_ephase.logits_ns * 100.0 / (tot_ms * 1e6 + 1e-9),
                     g_ephase.logits_rows, g_ephase.logits_cols, g_ephase.logits_calls,
                     (double)g_ephase.logits_bytes / (1024.0 * 1024.0),
                     g_ephase.gemv_calls, (double)g_ephase.gemv_bytes / (1024.0 * 1024.0),
                     g_ephase.attn_gemv_calls, (double)g_ephase.attn_gemv_bytes / (1024.0 * 1024.0),
                     (g_ephase.gemv_calls - g_ephase.attn_gemv_calls), (double)(g_ephase.gemv_bytes - g_ephase.attn_gemv_bytes) / (1024.0 * 1024.0),
                     g_ephase.norm_ns * 1e-6, g_ephase.norm_calls,
                     static_cast<unsigned long long>(tp_dispatches),
                     static_cast<unsigned long long>(tp_futex_waits));
    }
    // MoE internal phase breakdown (gated by MOKSHA_TRACE=1)
    {
        PhaseTimer& mp = moe_phase_timing();
        if (kTrace && stats_.decode_tokens % 20 == 0 && mp.count > 0) {
            const uint64_t moe_total = mp.moe_up_ns + mp.moe_quant_ns +
                                      mp.moe_down_ns + mp.moe_reduce_ns +
                                      mp.moe_acquire_ns + mp.moe_release_ns + mp.moe_xquant_ns;
            const double moe_ms = moe_total * 1e-6;
            std::fprintf(stderr, "[SHERLOCK][MOE] experts=%u moe_total=%.2fms\n"
                                 "  acquire  : %7.2fms (%4.1f%%)\n"
                                 "  x_quant  : %7.2fms (%4.1f%%)\n"
                                 "  up_gemm  : %7.2fms (%4.1f%%)\n"
                                 "  quant    : %7.2fms (%4.1f%%)\n"
                                 "  down_gemm: %7.2fms (%4.1f%%)\n"
                                 "  reduce   : %7.2fms (%4.1f%%)\n"
                                 "  release  : %7.2fms (%4.1f%%)\n",
                         mp.count, moe_ms,
                         mp.moe_acquire_ns * 1e-6, mp.moe_acquire_ns * 100.0 / (moe_ms * 1e6 + 1e-9),
                         mp.moe_xquant_ns * 1e-6, mp.moe_xquant_ns * 100.0 / (moe_ms * 1e6 + 1e-9),
                         mp.moe_up_ns * 1e-6, mp.moe_up_ns * 100.0 / (moe_ms * 1e6 + 1e-9),
                         mp.moe_quant_ns * 1e-6, mp.moe_quant_ns * 100.0 / (moe_ms * 1e6 + 1e-9),
                         mp.moe_down_ns * 1e-6, mp.moe_down_ns * 100.0 / (moe_ms * 1e6 + 1e-9),
                         mp.moe_reduce_ns * 1e-6, mp.moe_reduce_ns * 100.0 / (moe_ms * 1e6 + 1e-9),
                         mp.moe_release_ns * 1e-6, mp.moe_release_ns * 100.0 / (moe_ms * 1e6 + 1e-9));
        }
    }
    // Print MoE prefill internal phase breakdown
    {
        PhaseTimer& mp = moe_phase_timing();
        if (mp.pf_count > 0 && (mp.pf_count % 20 == 0 || stats_.decode_tokens % 20 == 0)) {
            const uint64_t pf_total = mp.moe_pf_xquant_ns + mp.moe_pf_acquire_ns +
                                      mp.moe_pf_up_ns + mp.moe_pf_quant_ns +
                                      mp.moe_pf_down_ns + mp.moe_pf_reduce_ns +
                                      mp.moe_pf_release_ns;
            const double pf_ms = pf_total * 1e-6;
            std::fprintf(stderr, "[MOE-PF] calls=%u pf_total=%.2fms\n"
                                 "  x_quant  : %7.2fms (%4.1f%%)\n"
                                 "  acquire  : %7.2fms (%4.1f%%)\n"
                                 "  up_gemm  : %7.2fms (%4.1f%%)\n"
                                 "  quant    : %7.2fms (%4.1f%%)\n"
                                 "  down_gemm: %7.2fms (%4.1f%%)\n"
                                 "  reduce   : %7.2fms (%4.1f%%)\n"
                                 "  release  : %7.2fms (%4.1f%%)\n",
                         mp.pf_count, pf_ms,
                         mp.moe_pf_xquant_ns * 1e-6, mp.moe_pf_xquant_ns * 100.0 / (pf_ms * 1e6 + 1e-9),
                         mp.moe_pf_acquire_ns * 1e-6, mp.moe_pf_acquire_ns * 100.0 / (pf_ms * 1e6 + 1e-9),
                         mp.moe_pf_up_ns * 1e-6, mp.moe_pf_up_ns * 100.0 / (pf_ms * 1e6 + 1e-9),
                         mp.moe_pf_quant_ns * 1e-6, mp.moe_pf_quant_ns * 100.0 / (pf_ms * 1e6 + 1e-9),
                         mp.moe_pf_down_ns * 1e-6, mp.moe_pf_down_ns * 100.0 / (pf_ms * 1e6 + 1e-9),
                         mp.moe_pf_reduce_ns * 1e-6, mp.moe_pf_reduce_ns * 100.0 / (pf_ms * 1e6 + 1e-9),
                         mp.moe_pf_release_ns * 1e-6, mp.moe_pf_release_ns * 100.0 / (pf_ms * 1e6 + 1e-9));
        }
    }
    return MOKSHA_OK;
}

void MokshaEngine::note_loop_input_embedding(const float* emb) noexcept {
    if (!emb) return;
    // No allocation here: open() reserves this buffer in the arena when
    // loop_reinject_ is set, so the hot path only ever copies into it. If the
    // buffer is somehow absent (re-injection off), doing nothing is correct --
    // it is only read under the same `loop_reinject_` condition.
    if (loop_emb_ == nullptr || loop_emb_cap_ < hp_.d_model) return;
    std::memcpy(loop_emb_, emb, sizeof(float) * hp_.d_model);
}

void MokshaEngine::apply_loop_boundary(float* h, bool is_final) const noexcept {
    if (!h) return;
    const float* scale = is_final ? loop_final_w_ : loop_mid_w_;
    if (scale) {
        for (uint32_t i = 0; i < hp_.d_model; ++i) h[i] *= scale[i];
        // A bound scale already controls growth; renorm is opt-in on top of it.
        if (loop_renorm_ && bindings_.output_norm_f32) {
            block_norm_fn()(h, h, bindings_.output_norm_f32, hp_.d_model, hp_.rms_eps);
        }
        return;
    }
    // No loop-modifier tensor is bound (the common case: --loop-mid / --loop-last are
    // unset, and the checkpoint ships none). Naive identical-weights looping accumulates
    // the residual stream across passes -- each pass adds full layer outputs onto the
    // previous pass's residual, so after K passes the state is emb + K*layers(emb),
    // diverging from the embedding distribution the layers were trained on. The
    // published gains in arXiv 2605.23872 depend on sub-stepping (damped ODE
    // integration); without trained post-loop layers, the undamped recurrence degrades
    // sharply (measured 58.6x perplexity regression on Tiny-Moe).
    //
    // Damped sub-stepping, parameter-free: at every non-final boundary, normalise the
    // residual (bounds magnitude to ~1, matching the post-embedding scale the layers
    // expect) and scale it down by a damping factor gamma. Scaling preserves the
    // direction of the accumulated refinement while pulling the magnitude back toward
    // the embedding scale, so the next pass re-enters a state in the distribution the
    // layers were trained on. The final pass is left untouched so FINAL_LOGITS stays
    // the authority. gamma is loop_reinject_alpha_ (default 0.5).
    if (is_final) return;
    if (bindings_.output_norm_f32) {
        block_norm_fn()(h, h, bindings_.output_norm_f32, hp_.d_model, hp_.rms_eps);
    }
    const float gamma = loop_reinject_alpha_;
    if (gamma < 1.0f) {
        for (uint32_t i = 0; i < hp_.d_model; ++i) h[i] *= gamma;
    }
}

void MokshaEngine::update_dense_secant(uint32_t layer, uint32_t pass, const float* x_norm,
                                       const float* ffn_out) noexcept {
    const uint32_t slot_key = secant_slot(layer, pass);
    if (!secant_u_ || !secant_v_ || !secant_xnorm_ || slot_key == kInvalidSecantSlot) {
        return;
    }
    const uint32_t d = hp_.d_model;
    float xn2 = 0.0f;
    for (uint32_t i = 0; i < d; ++i) xn2 += x_norm[i] * x_norm[i];
    if (xn2 <= 1e-12f) return;
    const float xn     = std::sqrt(xn2);
    const float inv_xn = 1.0f / xn;

    const uint32_t slot = secant_head_[slot_key] % kSecantRank;
    secant_head_[slot_key] = static_cast<uint8_t>((slot + 1u) % kSecantRank);
    if (secant_cnt_[slot_key] < kSecantRank) secant_cnt_[slot_key]++;

    const size_t idx   = static_cast<size_t>(slot_key) * kSecantRank + slot;
    // Defence in depth. secant_slot() is derived from the same quantity that sizes
    // the arrays, so this is unreachable today -- but an out-of-bounds write here is
    // INVISIBLE to ASan (StaticArena is one mapping) and silently corrupts scratch
    // tensors, so the invariant is asserted in release builds too.
    if (idx >= secant_cap_slots_) return;
    float*       u_dst = secant_u_ + idx * d;
    float*       v_dst = secant_v_ + idx * d;
    for (uint32_t i = 0; i < d; ++i) {
        u_dst[i] = x_norm[i] * inv_xn;
        v_dst[i] = ffn_out[i];
    }
    secant_xnorm_[idx] = xn;
}

void MokshaEngine::eval_dense_secant(uint32_t layer, uint32_t pass, const float* x_norm,
                                     float* out_ffn) const noexcept {
    const uint32_t d = hp_.d_model;
    std::memset(out_ffn, 0, d * sizeof(float));
    const uint32_t slot_key = secant_slot(layer, pass);
    if (!secant_u_ || !secant_v_ || !secant_xnorm_ || slot_key == kInvalidSecantSlot) {
        return;
    }
    const uint32_t cnt = secant_cnt_[slot_key];
    if (cnt == 0) return;
    if (static_cast<size_t>(slot_key) * kSecantRank >= secant_cap_slots_) return;

    float xn2 = 0.0f;
    for (uint32_t i = 0; i < d; ++i) xn2 += x_norm[i] * x_norm[i];
    if (xn2 <= 1e-12f) return;
    const float xn     = std::sqrt(xn2);
    const float inv_xn = 1.0f / xn;

    float w_raw[kSecantRank]{};
    float w_sum = 0.0f;
    for (uint32_t j = 0; j < cnt; ++j) {
        const size_t       idx = static_cast<size_t>(slot_key) * kSecantRank + j;
        const float*       uj  = secant_u_ + idx * d;
        float dot = 0.0f;
        for (uint32_t i = 0; i < d; ++i) dot += x_norm[i] * uj[i];
        const float cos_sim = dot * inv_xn;
        if (cos_sim > 0.25f) {
            w_raw[j] = cos_sim * cos_sim;
            w_sum   += w_raw[j];
        }
    }
    if (w_sum <= 1e-6f) return;
    const float norm_factor = (w_sum > 1.0f) ? (1.0f / w_sum) : 1.0f;
    for (uint32_t j = 0; j < cnt; ++j) {
        if (w_raw[j] <= 0.0f) continue;
        const size_t idx = static_cast<size_t>(slot_key) * kSecantRank + j;
        const float  sc  = (w_raw[j] * norm_factor) * (xn / (secant_xnorm_[idx] + 1e-12f));
        const float* vj  = secant_v_ + idx * d;
        for (uint32_t i = 0; i < d; ++i) out_ffn[i] += sc * vj[i];
    }
}

void MokshaEngine::ensure_lm_shortlist_ready() noexcept {
    if (lm_cluster_ready_ || !lm_cluster_q8_ || n_lm_clusters_ == 0 ||
        (hp_.d_model % QK8_0) != 0) {
        return;
    }
    struct LmClusterCtx {
        const KernelTable*   kernels;
        const TensorBinding* lm;
        uint32_t             d_model;
        uint32_t             n_vocab;
        size_t               rb;
        size_t               q8_per_row;
        block_q8_0*          out_q8;
    } ctx{&kernels_, &bindings_.output_lm_head, hp_.d_model, hp_.n_vocab,
          ggml_row_bytes(bindings_.output_lm_head.type, hp_.d_model),
          hp_.d_model / QK8_0, lm_cluster_q8_};

    auto fn = [](uint32_t g, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<LmClusterCtx*>(raw);
        // thread_local, not automatic: these two arrays are 64 KiB together, and this
        // lambda runs on a pool worker whose stack size this code does not set
        // (pthread_create with default attributes). 64 KiB is 6% of a 1 MiB stack and
        // 0.8% of the 8 MiB Linux default, so it survives here and would be the first
        // thing to fail wherever the default is smaller. Per-thread storage keeps the
        // hot path allocation-free -- which an automatic array also was -- while
        // taking the bytes out of the frame. One thread cannot be inside this lambda
        // twice at once, so per-thread is sufficient and re-entrancy is not a concern.
        static thread_local float acc[8192];
        static thread_local float tmp[8192];
        if (c->d_model > 8192) return;
        std::memset(acc, 0, c->d_model * sizeof(float));
        const uint32_t v0 = g * kLmClusterSize;
        const uint32_t v1 = (v0 + kLmClusterSize <= c->n_vocab) ? (v0 + kLmClusterSize) : c->n_vocab;
        for (uint32_t v = v0; v < v1; ++v) {
            const void* sr = static_cast<const uint8_t*>(c->lm->ptr) + static_cast<size_t>(v) * c->rb;
            c->kernels->dequant_row(c->lm->type, sr, tmp, c->d_model);
            for (uint32_t j = 0; j < c->d_model; ++j) acc[j] += tmp[j];
        }
        const float inv = (v1 > v0) ? (1.0f / static_cast<float>(v1 - v0)) : 0.0f;
        for (uint32_t j = 0; j < c->d_model; ++j) acc[j] *= inv;
        c->kernels->quantize_q8_0(acc, c->out_q8 + static_cast<size_t>(g) * c->q8_per_row, c->d_model, nullptr);
    };
    pool_.parallel_for_tiles(n_lm_clusters_, fn, &ctx);
    lm_cluster_ready_ = (hp_.d_model <= 8192);
}

int32_t MokshaEngine::draft_lm_shortlist_argmax(const float* x_norm) noexcept {
    const TensorBinding& lm = bindings_.output_lm_head;
    ensure_lm_shortlist_ready();

    if (!lm_cluster_ready_ || n_lm_clusters_ <= 32) {
        const float* x_lm = prepare_act_for_weights(
            x_norm, hp_.d_model, lm.hadamard_fwd, false,
            ggml_uses_q8_K(lm.type), ggml_uses_q8_0(lm.type));
        parallel_gemv(lm, x_lm, act_q8k_, act_q80_, logits_buf_);
        return sample_greedy_argmax(logits_buf_, hp_.n_vocab);
    }

    const float* x_lm = prepare_act_for_weights(
        x_norm, hp_.d_model, lm.hadamard_fwd, false,
        ggml_uses_q8_K(lm.type), true);

    TensorBinding cl_tb{};
    cl_tb.ptr  = lm_cluster_q8_;
    cl_tb.type = GgmlType::Q8_0;
    cl_tb.rows = n_lm_clusters_;
    cl_tb.cols = hp_.d_model;
    parallel_gemv(cl_tb, x_lm, nullptr, act_q80_, lm_cluster_scores_);

    constexpr uint32_t kTopClusters = 32;
    uint32_t top_g[kTopClusters]{};
    float    top_s[kTopClusters];
    for (uint32_t i = 0; i < kTopClusters; ++i) top_s[i] = -1e30f;

    for (uint32_t g = 0; g < n_lm_clusters_; ++g) {
        const float sc = lm_cluster_scores_[g];
        if (sc <= top_s[kTopClusters - 1]) continue;
        uint32_t ins = kTopClusters - 1;
        while (ins > 0 && sc > top_s[ins - 1]) {
            top_s[ins] = top_s[ins - 1];
            top_g[ins] = top_g[ins - 1];
            --ins;
        }
        top_s[ins] = sc;
        top_g[ins] = g;
    }

    const size_t lm_rb = ggml_row_bytes(lm.type, hp_.d_model);
    struct ShortlistEvalCtx {
        const KernelTable*   kernels;
        const TensorBinding* lm;
        const float*         x_lm;
        const block_q8_K*    x_q8k;
        const block_q8_0*    x_q80;
        const uint32_t*      top_g;
        size_t               lm_rb;
        uint32_t             n_vocab;
        float*               out_best_val;
        int32_t*             out_best_tok;
    };
    float   best_vals[kTopClusters];
    int32_t best_toks[kTopClusters];
    ShortlistEvalCtx sctx{&kernels_, &lm, x_lm, act_q8k_, act_q80_, top_g, lm_rb,
                          hp_.n_vocab, best_vals, best_toks};

    auto eval_cluster = [](uint32_t ci, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<ShortlistEvalCtx*>(raw);
        const uint32_t v0 = c->top_g[ci] * kLmClusterSize;
        if (v0 >= c->n_vocab) {
            c->out_best_val[ci] = -1e30f;
            c->out_best_tok[ci] = 0;
            return;
        }
        const uint32_t nr = (v0 + kLmClusterSize <= c->n_vocab) ? kLmClusterSize : (c->n_vocab - v0);
        float row_scores[kLmClusterSize];
        const void* w_sub = static_cast<const uint8_t*>(c->lm->ptr) + static_cast<size_t>(v0) * c->lm_rb;
        c->kernels->gemv_rows(c->lm->type, w_sub, c->x_lm, c->x_q8k, c->x_q80,
                              row_scores, nr, c->lm->cols, 0ULL, false);
        float   bv = row_scores[0];
        int32_t bt = static_cast<int32_t>(v0);
        for (uint32_t j = 1; j < nr; ++j) {
            if (row_scores[j] > bv) {
                bv = row_scores[j];
                bt = static_cast<int32_t>(v0 + j);
            }
        }
        c->out_best_val[ci] = bv;
        c->out_best_tok[ci] = bt;
    };
    pool_.parallel_for_tiles(kTopClusters, eval_cluster, &sctx);

    float   best_v = best_vals[0];
    int32_t best_t = best_toks[0];
    for (uint32_t ci = 1; ci < kTopClusters; ++ci) {
        if (best_vals[ci] > best_v || (best_vals[ci] == best_v && best_toks[ci] < best_t)) {
            best_v = best_vals[ci];
            best_t = best_toks[ci];
        }
    }

    // Also evaluate recent prompt/context tokens (high self-repetition recall!)
    const uint32_t n_rec = (tok_hist_len_ < 16u) ? tok_hist_len_ : 16u;
    for (uint32_t r = 0; r < n_rec; ++r) {
        const int32_t rt = tok_hist_[tok_hist_len_ - 1u - r];
        if (rt < 0 || static_cast<uint32_t>(rt) >= hp_.n_vocab) continue;
        float sc = 0.0f;
        const void* w_sub = static_cast<const uint8_t*>(lm.ptr) + static_cast<size_t>(rt) * lm_rb;
        kernels_.gemv_rows(lm.type, w_sub, x_lm, act_q8k_, act_q80_, &sc, 1, lm.cols, 0ULL, false);
        if (sc > best_v || (sc == best_v && rt < best_t)) {
            best_v = sc;
            best_t = rt;
        }
    }
    return best_t;
}

// ============================================================================
// Multi-sequence decode batching
//
// The structural point: a streamed FFN layer is read from disk once per LAYER per
// BATCH, so B independent sequences sharing one pass divide the weight traffic by B.
// Unlike speculation this does not depend on a drafter being right -- the yield is B
// by construction -- which is why it is the largest available win for dense models
// that do not fit in RAM.
//
// The cost is context: the KV allocation is split B ways (kv_.select_slot), so each
// sequence gets max_seq_len / B positions. And it is refused on hybrid GDN models,
// where the recurrent state summarises one sequence and cannot be multiplexed.
// ============================================================================

bool MokshaEngine::has_drafter() const noexcept {
    if (bindings_.nextn.enabled) return true;
    return bindings_.mtp_proj.ptr != nullptr &&
           bindings_.mtp_proj.cols == hp_.d_model &&
           bindings_.mtp_proj.rows == hp_.d_model;
}

bool MokshaEngine::batch_supported() const noexcept {
    if (hp_.n_layers == 0) return false;
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        if (hp_.layer_is_gdn(l)) return false;
    }
    // Multiplexing needs the KV to be addressable per slot; a model with no KV at
    // all (pure recurrent) has nothing to split.
    return true;
}

bool MokshaEngine::batch_begin(uint32_t width) noexcept {
    if (batch_width_ != 0) batch_end();
    batch_width_fitted_ = 0;   // cleared here so a fitted batch never leaks into the next one
    // Every refusal states a reason: this is reached from --slot-count and from the
    // server, and "refused ()" with an empty explanation is not actionable.
    if (!batch_supported()) {
        std::snprintf(last_err_, sizeof(last_err_),
                      "model has Gated-DeltaNet layers; their recurrent state is "
                      "per-sequence and cannot be multiplexed");
        return false;
    }
    if (width < 2 || width > kMaxBatchSeqs) {
        std::snprintf(last_err_, sizeof(last_err_),
                      "batch width %u out of range [2, %u]", width, kMaxBatchSeqs);
        return false;
    }
    // Never hand out more slots than were paid for at open(): the exact-value islands
    // (and, for sparse recall, the sketch directory) are sized from n_decode_slots.
    // Silently allowing a wider batch would run slot 1 off the end of those arrays --
    // which is exactly how Gate G9 first crashed.
    if (width > cfg_.n_decode_slots) {
        std::snprintf(last_err_, sizeof(last_err_),
                      "batch width %u exceeds n_decode_slots=%u reserved at open(); "
                      "raise --slot-count", width, cfg_.n_decode_slots);
        return false;
    }
    // FIX (P0): an indivisible width used to be REFUSED, which took the whole batch down.
    //
    // KvCache::select_slot() will not carve a sub-window that does not divide the
    // allocation evenly, because the remainder positions would be unreachable and an
    // uneven split cannot be made to address cleanly. Refusing is right for select_slot,
    // but the way this function used it was wrong: `width` here is the number of
    // requests the server happens to have ADMITTED this cycle (openai_server.cpp:
    // `const uint32_t W = resident_`), not a reservation. So an unlucky arrival count
    // decided the outcome:
    //
    //   max_seq_len 4096, three concurrent requests -> 4096 % 3 != 0 -> batch_begin
    //   returns false -> the server marks EVERY slot failed and answers all three
    //   requests with an error, on every 4096-context model (Qwen2.5, Llama-3.1-8B,
    //   most 4K GGUFs). W=5 and W=6 fail the same way; 8192 and 32768 refuse 3, 5, 6, 7.
    //
    // Saturating down to the largest width that DOES divide is strictly better: those
    // requests still get served, they just share the pass three-at-a-time instead of
    // four-at-a-time. The alternative -- widening the allocation to a common multiple --
    // would silently change KV memory for every user to protect a case that only hurts
    // once in a while, so the capacity should stay where the caller set it.
    //
    // This is not a silent downgrade: the chosen width is reported through last_err_
    // (readable via moksha_last_error) and surfaced as a stat, so a caller that asked
    // for 4 and got 2 can see why.
    if (kv_.max_seq_len() % width != 0) {
        uint32_t fitted = width;
        while (fitted > 2 && (kv_.max_seq_len() % fitted != 0)) --fitted;
        if (fitted < 2 || kv_.max_seq_len() % fitted != 0) {
            // No divisible width >= 2 at all: fall back to 2 only if it divides, else
            // this really is unservable and the caller must be told.
            std::snprintf(last_err_, sizeof(last_err_),
                          "context %u does not divide evenly by any width in [2,%u]",
                          kv_.max_seq_len(), width);
            return false;
        }
        std::snprintf(last_err_, sizeof(last_err_),
                      "batch width %u reduced to %u: context %u divides evenly by %u, not %u",
                      width, fitted, kv_.max_seq_len(), fitted, width);
        batch_width_fitted_ = width;   // remember the requested width for diagnostics
        width = fitted;
    }
    if (kv_.slot_capacity(width) < 8) {
        std::snprintf(last_err_, sizeof(last_err_),
                      "context %u split %u ways leaves %u positions per sequence; 8 required",
                      kv_.max_seq_len(), width, kv_.slot_capacity(width));
        return false;
    }

    // Every slot starts empty at its own position 0.
    for (uint32_t sl = 0; sl < width; ++sl) kv_.set_slot_pos(sl, 0);
    if (!kv_.select_slot(0, width)) return false;
    // size_t zero[1] = {0};
    // (no heap on the hot path; nothing to allocate here)
    batch_width_ = width;
    // exact_batch_ stays false here on purpose. A prefill chunk is also "B > 1", and
    // switching its GEMM granularity would make a batched prefill differ from the
    // single-sequence reference prefill it is checked against. Only the multi-sequence
    // DECODE step opts in (see batch_decode_step).
    exact_batch_ = false;
    return true;
}

void MokshaEngine::batch_end() noexcept {
    if (batch_width_ == 0) return;
    batch_width_ = 0;
    batch_width_fitted_ = 0;
    exact_batch_ = false;
    // Restoring width 1 rewrites every per-layer offset back to the full allocation
    // and points cur_pos_ at slot 0's cursor, which is the pre-batching state.
    (void)kv_.select_slot(0, 1);
}

moksha_status_t MokshaEngine::batch_prefill_slot(uint32_t slot, const int32_t* tokens, uint32_t n,
                                                 float* out_logits) noexcept {
    if (batch_width_ == 0 || slot >= batch_width_ || (!tokens && n)) {
        return MOKSHA_ERR_INVALID_ARG;
    }
    if (!kv_.select_slot(slot, batch_width_)) return MOKSHA_ERR_INVALID_ARG;
    kv_.set_slot_pos(slot, 0);
    const uint32_t base = kv_.seq_len();
    (void)base;
    return prefill(tokens, n, out_logits);
}

// One batched decode step. For each opcode in the program we advance ALL slots
// before moving to the next opcode, so a streamed FFN layer is acquired once and
// used for every slot in the batch -- which is the entire point.
uint32_t MokshaEngine::batch_decode_step(const int32_t* tokens_per_slot,
                                        float* out_logits) noexcept {
    if (batch_width_ == 0 || !tokens_per_slot || !out_logits) return 0;
    const uint32_t W = batch_width_;
    // decode_ms was never accumulated here, which silently attributed every batched
    // decode to whatever was measured next (usually prefill). Any benchmark of this
    // path was reading the wrong window until this existed.
    const uint64_t t0 = pal::monotonic_ns();

    // Per-slot token for this step, consumed by the EMBED opcode.
    int32_t step_tok[kMaxBatchSeqs];
    for (uint32_t sl = 0; sl < W; ++sl) step_tok[sl] = tokens_per_slot[sl];

    // Multi-sequence decode, not a prefill chunk: from here on every projection runs
    // the same kernel the single-sequence path runs, once per sequence, so each
    // sequence's logits are bit-identical to running it alone. What the batch shares is
    // the weight READ (one acquire_layer per layer), which is where the bytes are.
    exact_batch_ = true;
    const uint32_t n_ops = bindings_.n_insts;
    for (uint32_t pc = 0; pc < n_ops; ++pc) {
        const BytecodeInst& inst = bindings_.program[pc];
        if (inst.op == OpCode::HALT) break;

        switch (inst.op) {
        case OpCode::EMBED_LOOKUP: {
            for (uint32_t sl = 0; sl < W; ++sl) {
                if (!kv_.select_slot(sl, W)) return 0;
                float* h = pf_h_ + static_cast<size_t>(sl) * hp_.d_model;
                lookup_token_embd(bindings_.tok_embd, bindings_.tok_embd_hadamard_inv,
                                  step_tok[sl], h);
            }
            break;
        }
        case OpCode::LAYER_ATTN_BLOCK: {
            const LayerBindings& lb = bindings_.layers[inst.layer_idx];
            if (dense_store_.enabled()) dense_store_.on_enter_layer_attn(lb.layer_idx);
            for (uint32_t sl = 0; sl < W; ++sl) {
                if (!kv_.select_slot(sl, W)) return 0;
                float* h = pf_h_ + static_cast<size_t>(sl) * hp_.d_model;
                // seq_pos is the slot's OWN position; the KV layer rebases it into the
                // slot window, so two slots never alias a ring cell.
                execute_layer_attention(lb, kv_.slot_pos(sl), h, proj_out_);
                for (uint32_t i = 0; i < hp_.d_model; ++i) h[i] += proj_out_[i];
            }
            break;
        }
        case OpCode::LAYER_DENSE_FFN: {
            const LayerBindings& lb   = bindings_.layers[inst.layer_idx];
            const uint32_t      d_m   = hp_.d_model;

            if (exact_batch_) {
                // ------------------------------------------------------------------
                // Bit-exact batch: run the SINGLE-SEQUENCE dense-FFN routine once per
                // sequence, against weights that were acquired ONCE.
                //
                // Re-implementing the projections here was a mistake I made once: the
                // single path goes through prepare_act_for_weights() (Hadamard rotation,
                // ARD panel screening, per-activation quantisation) and anything that
                // skips a term can still look plausible. Calling execute_dense_ffn() is
                // the only way to guarantee the batch cannot drift from the reference by
                // construction rather than by my enumeration of its terms.
                //
                // The win is preserved: acquire happens outside this loop, so the layer
                // is read from storage once and applied to W sequences.
                // ------------------------------------------------------------------
                LayerBindings eff = lb;
                bool          leased = false;
                if (dense_store_.is_streamed(inst.layer_idx)) {
                    leased = dense_store_.acquire_layer(
                        inst.layer_idx, &eff.w_gate.ptr, &eff.w_up.ptr, &eff.w_down.ptr,
                        &stats_.physical_slot_hits, &stats_.physical_slot_misses,
                        &stats_.cold_bytes_read, &stats_.io_stall_ms);
                    if (!leased) break;
                } else if (dense_store_.enabled() && dense_store_.is_pinned(inst.layer_idx)) {
                    stats_.physical_slot_hits++;
                }
                for (uint32_t sl = 0; sl < W; ++sl) {
                    float*       h     = pf_h_ + static_cast<size_t>(sl) * d_m;
                    const float  h_l2  = vec_l2_norm(h, d_m);
                    block_norm_fn()(h_norm_, h, eff.ffn_norm_f32, d_m, hp_.rms_eps);
                    const uint32_t saved_gs = gen_steps_;
                    gen_steps_ = saved_gs + sl;
                    execute_dense_ffn(inst.layer_idx, kv_.slot_pos(sl), /*is_prefill=*/false,
                                      eff, h_norm_, h_l2, ffn_out_);
                    gen_steps_ = saved_gs;
                    for (uint32_t i = 0; i < d_m; ++i) h[i] += ffn_out_[i];
                }
                if (leased) {
                    update_dense_secant(inst.layer_idx, loop_pass_, h_norm_, ffn_out_);
                    dense_store_.release_layer(inst.layer_idx);
                }
                break;
            }

            // Single-sequence behaviour must still be reachable from a batch of width 1.
            if (W == 1) {
                const uint32_t    n_ff  = lb.w_up.rows;
                LayerBindings     eff   = lb;
                bool              leased = false;
                if (dense_store_.is_streamed(inst.layer_idx)) {
                    leased = dense_store_.acquire_layer(
                        inst.layer_idx, &eff.w_gate.ptr, &eff.w_up.ptr, &eff.w_down.ptr,
                        &stats_.physical_slot_hits, &stats_.physical_slot_misses,
                        &stats_.cold_bytes_read, &stats_.io_stall_ms);
                    if (!leased) break;
                } else if (dense_store_.enabled() && dense_store_.is_pinned(inst.layer_idx)) {
                    stats_.physical_slot_hits++;
                }
                for (uint32_t sl = 0; sl < W; ++sl) {
                    float*       xn = pf_ffn_in_ + static_cast<size_t>(sl) * d_m;
                    const float* h  = pf_h_ + static_cast<size_t>(sl) * d_m;
                    block_norm_fn()(xn, h, eff.ffn_norm_f32, d_m, hp_.rms_eps);
                }
                const uint32_t dm_q8k = (d_m % QK_K == 0) ? (d_m / QK_K) : 0u;
                const uint32_t dm_q80 = (d_m % QK8_0 == 0) ? (d_m / QK8_0) : 0u;
                const bool need_up_q8k = ggml_uses_q8_K(eff.w_up.type) ||
                                         (eff.w_gate.ptr && ggml_uses_q8_K(eff.w_gate.type));
                const bool need_up_q80 = ggml_uses_q8_0(eff.w_up.type) ||
                                         (eff.w_gate.ptr && ggml_uses_q8_0(eff.w_gate.type));
                if (dm_q8k && need_up_q8k) {
                    for (uint32_t sl = 0; sl < W; ++sl) {
                        kernels_.quantize_q8_K(pf_ffn_in_ + static_cast<size_t>(sl) * d_m,
                                               pf_q8k_ + static_cast<size_t>(sl) * dm_q8k, d_m,
                                               nullptr, nullptr);
                    }
                }
                if (dm_q80 && need_up_q80) {
                    for (uint32_t sl = 0; sl < W; ++sl) {
                        kernels_.quantize_q8_0(pf_ffn_in_ + static_cast<size_t>(sl) * d_m,
                                               pf_q80_ + static_cast<size_t>(sl) * dm_q80, d_m, nullptr);
                    }
                }
                const ActKind act = (eff.w_gate.ptr || hp_.act_kind == ActKind::GELU)
                                        ? hp_.act_kind : ActKind::RELU2;
                parallel_gemm_gate_up(eff.w_gate, eff.w_up, act, pf_ffn_in_, d_m, pf_q8k_, pf_q80_,
                                      pf_ffn_gate_, pf_ffn_up_, n_ff, W);
                const uint32_t ff_q8k = (n_ff % QK_K == 0) ? (n_ff / QK_K) : 0u;
                const uint32_t ff_q80 = (n_ff % QK8_0 == 0) ? (n_ff / QK8_0) : 0u;
                const bool need_dn_q8k = ggml_uses_q8_K(eff.w_down.type);
                const bool need_dn_q80 = ggml_uses_q8_0(eff.w_down.type);
                const bool use_skip = (ard_.mode() == MOKSHA_ARD_EXACT_ZERO) &&
                                      (n_ff % QK_K == 0) && ((n_ff / 256) <= 64);
                uint64_t zmasks[kMaxSpecBatch] = {};
                for (uint32_t sl = 0; sl < W; ++sl) {
                    const float* mid = pf_ffn_gate_ + static_cast<size_t>(sl) * n_ff;
                    if (ff_q8k && (need_dn_q8k || (use_skip && !need_dn_q80))) {
                        kernels_.quantize_q8_K(mid, pf_q8k_ + static_cast<size_t>(sl) * ff_q8k, n_ff,
                                               use_skip ? &zmasks[sl] : nullptr, nullptr);
                    }
                    if (ff_q80 && need_dn_q80) {
                        kernels_.quantize_q8_0(mid, pf_q80_ + static_cast<size_t>(sl) * ff_q80, n_ff,
                                               (use_skip && !need_dn_q8k) ? &zmasks[sl] : nullptr);
                    }
                }
                parallel_gemm(eff.w_down, pf_ffn_gate_, n_ff, pf_q8k_, pf_q80_, pf_ffn_out_, d_m, W,
                              use_skip ? zmasks : nullptr);
                if (leased) update_dense_secant(inst.layer_idx, loop_pass_, pf_ffn_in_, pf_ffn_out_);
                for (uint32_t sl = 0; sl < W; ++sl) {
                    float*       h = pf_h_ + static_cast<size_t>(sl) * d_m;
                    const float* y = pf_ffn_out_ + static_cast<size_t>(sl) * d_m;
                    for (uint32_t i = 0; i < d_m; ++i) h[i] += y[i];
                }
                if (leased) dense_store_.release_layer(inst.layer_idx);
                break;
            }
            break;
        }

        case OpCode::FINAL_LOGITS: {
            // The single-sequence path mirrors the last residual into h_pre_norm_ here,
            // and the next step's attention and NextN drafting read it. Without this the
            // batched path fed attention a STALE h_pre_norm_ and diverged at step 0.
            std::memcpy(h_pre_norm_, pf_h_ + static_cast<size_t>(W - 1) * hp_.d_model,
                        hp_.d_model * sizeof(float));
            for (uint32_t sl = 0; sl < W; ++sl) {
                float* h = pf_h_ + static_cast<size_t>(sl) * hp_.d_model;
                block_norm_fn()(h_norm_, h, bindings_.output_norm_f32, hp_.d_model, hp_.rms_eps);
                const float* x_lm = prepare_act_for_weights(
                    h_norm_, hp_.d_model, bindings_.output_lm_head.hadamard_fwd, false,
                    ggml_uses_q8_K(bindings_.output_lm_head.type),
                    ggml_uses_q8_0(bindings_.output_lm_head.type));
                parallel_gemv(bindings_.output_lm_head, x_lm, act_q8k_, act_q80_,
                              out_logits + static_cast<size_t>(sl) * hp_.n_vocab);
            }
            break;
        }
        case OpCode::LAYER_MOE_FFN: {
            // Per-slot routing, ONE expert acquisition for the union of all slots.
            // The router, shared expert and expert math all run per slot at that slot's
            // own position, so a slot's logits inside a batch equal running it alone.
            const LayerBindings& lb = bindings_.layers[inst.layer_idx];
            // Allocate the per-slot scratch up front: the norm buffers are used below,
            // before execute_moe_ffn_batch() would get a chance to reserve them.
            if (!batch_moe_workspace_ready(W)) return 0;
            const float* xn[kMaxBatchSeqs];
            float*       acc[kMaxBatchSeqs];
            for (uint32_t sl = 0; sl < W; ++sl) {
                float* h = pf_h_ + static_cast<size_t>(sl) * hp_.d_model;
                block_norm_fn()(h_norm_batch_ + static_cast<size_t>(sl) * hp_.d_model, h,
                                 lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                xn[sl]  = h_norm_batch_ + static_cast<size_t>(sl) * hp_.d_model;
                acc[sl] = h;
            }
            // Shared expert first, then routed experts -- the single-sequence order.
            if (lb.w_up.ptr && lb.w_down.ptr) {
                for (uint32_t sl = 0; sl < W; ++sl) {
                    const float* x = h_norm_batch_ + static_cast<size_t>(sl) * hp_.d_model;
                    float* h = pf_h_ + static_cast<size_t>(sl) * hp_.d_model;
                    if (lb.w_shexp_gate_inp.ptr) {
                        const float* x_sg = prepare_act_for_weights(
                            x, hp_.d_model, lb.w_shexp_gate_inp.hadamard_fwd, false,
                            ggml_uses_q8_K(lb.w_shexp_gate_inp.type),
                            ggml_uses_q8_0(lb.w_shexp_gate_inp.type));
                        float g_raw = 0.0f;
                        kernels_.gemv_rows(lb.w_shexp_gate_inp.type, lb.w_shexp_gate_inp.ptr,
                                           x_sg, act_q8k_, act_q80_, &g_raw, 1, hp_.d_model,
                                           0ULL, false);
                        const float scale = 1.0f / (1.0f + std::exp(-g_raw));
                        execute_dense_ffn(inst.layer_idx, kv_.slot_pos(sl), /*is_prefill=*/false,
                                          lb, x, vec_l2_norm(x, hp_.d_model), ffn_out_);
                        for (uint32_t i = 0; i < hp_.d_model; ++i) h[i] += scale * ffn_out_[i];
                    } else {
                        execute_dense_ffn(inst.layer_idx, kv_.slot_pos(sl), /*is_prefill=*/false,
                                          lb, x, vec_l2_norm(x, hp_.d_model), ffn_out_);
                        for (uint32_t i = 0; i < hp_.d_model; ++i) h[i] += ffn_out_[i];
                    }
                }
            }
            execute_moe_ffn_batch(inst.layer_idx, W, xn, acc);
            break;
        }
        default:
            // Shared-expert and any opcode not handled here are likewise unsupported in
            // batch mode; refusing is the only safe answer.
            return 0;
        }
    }

    exact_batch_ = false;   // restore prefill/fused behaviour for any later pass
    for (uint32_t sl = 0; sl < W; ++sl) {
        if (!kv_.select_slot(sl, W)) return 0;
        kv_.set_slot_pos(sl, kv_.slot_pos(sl) + 1);
    }
    (void)kv_.select_slot(0, W);
    stats_.decode_tokens += W;
    stats_.decode_ms += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
    return W;
}

uint32_t MokshaEngine::draft_ram_spine_tokens(int32_t cur_token, uint32_t max_k,
                                              int32_t* out_draft) noexcept {
    // INV-2: RAM-Spine Self-Speculative Drafter executes ONLY when streaming/paging is active,
    // touches 0 bytes of cold storage, freezes LogicalCache + ARD state, and restores KV/GDN!
    const bool dense_paged = dense_store_.enabled();
    const bool moe_paged   = hp_.is_moe() && !physical_store_.is_zero_copy_resident();
    if ((!dense_paged && !moe_paged) || max_k == 0) return 0;

    const uint32_t base_pos = kv_.seq_len();
    // Preserve exact FP16 Attention Sinks [0..3] untouched!
    if (base_pos < 4 || base_pos + max_k >= kv_.max_seq_len()) return 0;

    uint32_t eff_k = max_k;
    if (eff_k > 3u) eff_k = 3u;

    if (!kv_.checkpoint_state(1)) return 0;

    const uint32_t n_router = hp_.n_experts + hp_.n_null_experts;
    float*         d_h      = pf_h_; // Scratch vector [d_model] (overwritten at start of verify!)
    int32_t        feed_tok = cur_token;
    uint32_t       drafted  = 0;

    for (uint32_t step = 0; step < eff_k; ++step) {
        const uint32_t pos = base_pos + step;
        lookup_token_embd(bindings_.tok_embd, bindings_.tok_embd_hadamard_inv, feed_tok, d_h);

        for (uint32_t l = 0; l < hp_.n_layers; ++l) {
            const LayerBindings& lb = bindings_.layers[l];
            execute_layer_attention(lb, pos, d_h, proj_out_);
            for (uint32_t i = 0; i < hp_.d_model; ++i) d_h[i] += proj_out_[i];

            if (!lb.is_moe) {
                if (dense_store_.is_streamed(l)) {
                    // Streamed interior layer: 0 disk I/O! Evaluate RAM-resident Rank-4 Secant Surrogate!
                    if (secant_cnt_[l] > 0) {
                        block_norm_fn()(h_norm_, d_h, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                        eval_dense_secant(l, loop_pass_, h_norm_, ffn_out_);
                        for (uint32_t i = 0; i < hp_.d_model; ++i) d_h[i] += ffn_out_[i];
                    }
                } else if (lb.w_up.ptr && lb.w_down.ptr) {
                    // Resident Pinned Anchor FFN (Prefix / Strided Interior / Final Alignment Anchor): exact RAM execution!
                    block_norm_fn()(h_norm_, d_h, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                    const bool need_up_q8k = ggml_uses_q8_K(lb.w_up.type) ||
                                             (lb.w_gate.ptr && ggml_uses_q8_K(lb.w_gate.type));
                    const bool need_up_q80 = ggml_uses_q8_0(lb.w_up.type) ||
                                             (lb.w_gate.ptr && ggml_uses_q8_0(lb.w_gate.type));
                    const float* x_up = prepare_act_for_weights(
                        h_norm_, hp_.d_model, lb.w_up.hadamard_fwd, false, need_up_q8k, need_up_q80);
                    const ActKind act = (lb.w_gate.ptr || hp_.act_kind == ActKind::GELU)
                                            ? hp_.act_kind
                                            : ActKind::RELU2;
                    parallel_fused_gate_up(lb.w_gate, lb.w_up, act, x_up, act_q8k_, act_q80_, ffn_gate_);
                    const float* x_dn = prepare_act_for_weights(
                        ffn_gate_, lb.w_up.rows, lb.w_down.hadamard_fwd, false,
                        ggml_uses_q8_K(lb.w_down.type), ggml_uses_q8_0(lb.w_down.type));
                    parallel_gemv(lb.w_down, x_dn, act_q8k_, act_q80_, ffn_out_);
                    for (uint32_t i = 0; i < hp_.d_model; ++i) d_h[i] += ffn_out_[i];
                }
            } else {
                // MoE Layer: INV-2 Zero-I/O Self-Drafter (LogicalCache frozen + Resident READY experts only!)
                block_norm_fn()(h_norm_, d_h, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                if (lb.w_up.ptr && lb.w_down.ptr) {
                    const bool need_up_q8k = ggml_uses_q8_K(lb.w_up.type) ||
                                             (lb.w_gate.ptr && ggml_uses_q8_K(lb.w_gate.type));
                    const bool need_up_q80 = ggml_uses_q8_0(lb.w_up.type) ||
                                             (lb.w_gate.ptr && ggml_uses_q8_0(lb.w_gate.type));
                    const float* x_sh = prepare_act_for_weights(
                        h_norm_, hp_.d_model, lb.w_up.hadamard_fwd, false, need_up_q8k, need_up_q80);
                    const ActKind s_act = (lb.w_gate.ptr || hp_.act_kind == ActKind::GELU)
                                              ? hp_.act_kind
                                              : ActKind::RELU2;
                    parallel_fused_gate_up(lb.w_gate, lb.w_up, s_act, x_sh, act_q8k_, act_q80_, ffn_gate_);
                    const float* x_sdn = prepare_act_for_weights(
                        ffn_gate_, lb.w_up.rows, lb.w_down.hadamard_fwd, false,
                        ggml_uses_q8_K(lb.w_down.type), ggml_uses_q8_0(lb.w_down.type));
                    parallel_gemv(lb.w_down, x_sdn, act_q8k_, act_q80_, proj_out_);
                    float sg = 1.0f;
                    if (lb.w_shexp_gate_inp.ptr) {
                        const float* x_sg = prepare_act_for_weights(
                            h_norm_, hp_.d_model, lb.w_shexp_gate_inp.hadamard_fwd, false,
                            ggml_uses_q8_K(lb.w_shexp_gate_inp.type), ggml_uses_q8_0(lb.w_shexp_gate_inp.type));
                        float g_raw = 0.0f;
                        kernels_.gemv_rows(lb.w_shexp_gate_inp.type, lb.w_shexp_gate_inp.ptr,
                                           x_sg, act_q8k_, act_q80_, &g_raw, 1, hp_.d_model, 0ULL, false);
                        sg = 1.0f / (1.0f + std::exp(-g_raw));
                    }
                    for (uint32_t i = 0; i < hp_.d_model; ++i) d_h[i] += sg * proj_out_[i];
                }

                const float* x_rt = prepare_act_for_weights(
                    h_norm_, hp_.d_model, lb.w_router.hadamard_fwd, false,
                    ggml_uses_q8_K(lb.w_router.type), ggml_uses_q8_0(lb.w_router.type));
                kernels_.gemv_rows(lb.w_router.type, lb.w_router.ptr, x_rt, act_q8k_, act_q80_,
                                   router_lgt_, n_router, hp_.d_model, 0ULL, false);

                SelectedExpert sel[LogicalCache::kMaxTopK];
                (void)logical_cache_.route_and_update(l, pos, gen_steps_ + step,
                                                      router_lgt_, lb.router_bias_f32, sel,
                                                      /*freeze_state=*/true, nullptr, nullptr);

                ExpertPtrs res_ptrs[LogicalCache::kMaxTopK];
                float      res_wts[LogicalCache::kMaxTopK];
                uint32_t   n_res = 0;
                float      w_tot = 0.0f, w_hit = 0.0f;
                for (uint32_t k = 0; k < hp_.n_experts_used; ++k) {
                    if (sel[k].expert_id >= hp_.n_experts || sel[k].weight == 0.0f) continue;
                    w_tot += sel[k].weight;
                    if (physical_store_.try_peek_resident_expert(l, sel[k].expert_id, &res_ptrs[n_res])) {
                        res_wts[n_res++] = sel[k].weight;
                        w_hit += sel[k].weight;
                    }
                }
                if (n_res > 0) {
                    const float renorm = (w_hit > 1e-8f && w_tot > w_hit) ? (w_tot / w_hit) : 1.0f;
                    const float* x_moe = h_norm_;
                    if (lb.ffn_exps_in_hadamard && hp_.hadamard.enabled) {
                        prism_fwht_forward(h_norm_, had_buf_, hp_.d_model, hp_.hadamard.block_size,
                                           hp_.hadamard.find_signs(hp_.d_model));
                        x_moe = had_buf_;
                    }
                    bool need_xq8k = false, need_xq80 = false;
                    for (uint32_t k = 0; k < n_res; ++k) {
                        need_xq8k |= ggml_uses_q8_K(res_ptrs[k].up_type) ||
                                     (res_ptrs[k].gate && ggml_uses_q8_K(res_ptrs[k].gate_type));
                        need_xq80 |= ggml_uses_q8_0(res_ptrs[k].up_type) ||
                                     (res_ptrs[k].gate && ggml_uses_q8_0(res_ptrs[k].gate_type));
                    }
                    if ((hp_.d_model % QK_K == 0) && need_xq8k) {
                        kernels_.quantize_q8_K(x_moe, act_q8k_, hp_.d_model, nullptr, nullptr);
                    }
                    if ((hp_.d_model % QK8_0 == 0) && need_xq80) {
                        kernels_.quantize_q8_0(x_moe, act_q80_, hp_.d_model, nullptr);
                    }
                    const uint32_t n_ff_e = hp_.n_ff_exp;
                    for (uint32_t k = 0; k < n_res; ++k) {
                        const ExpertPtrs& ep = res_ptrs[k];
                        kernels_.fused_gate_up(kernels_, ep.gate_type, ep.gate, ep.up_type, ep.up,
                                               x_moe, act_q8k_, act_q80_, hp_.act_kind,
                                               moe_ws_.exp_mid, n_ff_e, hp_.d_model, 0ULL, false);
                        if (lb.ffn_exps_down_hadamard && hp_.hadamard.enabled && moe_ws_.exp_gate) {
                            prism_fwht_forward(moe_ws_.exp_mid, moe_ws_.exp_gate, n_ff_e,
                                               hp_.hadamard.block_size, hp_.hadamard.find_signs(n_ff_e));
                            std::memcpy(moe_ws_.exp_mid, moe_ws_.exp_gate, n_ff_e * sizeof(float));
                        }
                        uint64_t ez[4] = {};
                        const bool md_q8k = ggml_uses_q8_K(ep.down_type);
                        const bool md_q80 = ggml_uses_q8_0(ep.down_type);
                        if ((n_ff_e % QK_K == 0) && md_q8k && n_ff_e <= 16384) {
                            kernels_.quantize_q8_K(moe_ws_.exp_mid, moe_ws_.exp_mid_q8k, n_ff_e, &ez[0], nullptr);
                        } else if ((n_ff_e % QK_K == 0) && md_q8k) {
                            kernels_.quantize_q8_K(moe_ws_.exp_mid, moe_ws_.exp_mid_q8k, n_ff_e, nullptr, nullptr);
                        }
                        if ((n_ff_e % QK8_0 == 0) && md_q80) {
                            kernels_.quantize_q8_0(moe_ws_.exp_mid, moe_ws_.exp_mid_q80, n_ff_e,
                                                   (!md_q8k && n_ff_e <= 16384) ? &ez[0] : nullptr);
                        }
                        TensorBinding d_tb{};
                        d_tb.ptr  = ep.down;
                        d_tb.type = ep.down_type;
                        d_tb.rows = hp_.d_model;
                        d_tb.cols = n_ff_e;
                        parallel_gemv(d_tb, moe_ws_.exp_mid, moe_ws_.exp_mid_q8k, moe_ws_.exp_mid_q80,
                                      ffn_out_, ez);
                        const float wt = res_wts[k] * renorm;
                        for (uint32_t i = 0; i < hp_.d_model; ++i) d_h[i] += wt * ffn_out_[i];
                    }
                }
            }
        }

        kv_.advance_pos(1);
        block_norm_fn()(h_norm_, d_h, bindings_.output_norm_f32, hp_.d_model, hp_.rms_eps);
        feed_tok             = draft_lm_shortlist_argmax(h_norm_);
        out_draft[drafted++] = feed_tok;
    }

    (void)kv_.rollback_to(base_pos, 1);
    return drafted;
}

uint32_t MokshaEngine::draft_tokens(int32_t cur_token, uint32_t max_k, int32_t* out_draft) noexcept {
    if (max_k == 0 || !out_draft) return 0;
    if (max_k > kMaxSpecBatch - 1) max_k = kMaxSpecBatch - 1;

    // 1a. Native Qwen 3.5 / DeepSeek V3 / GLM-5 NextN Multi-Token Prediction (MTP) Decoder Block!
    if (bindings_.nextn.enabled && kv_.seq_len() > 0) {
        uint32_t drafted = 0;
        int32_t  feed_t  = cur_token;
        for (uint32_t k = 0; k < max_k; ++k) {
            if (nextn_kv_pos_ + k >= kv_.max_seq_len()) break;
            const float* h_src = (k == 0) ? h_pre_norm_ : pf_h_prev_;
            forward_nextn_step(h_src, feed_t, nextn_kv_pos_ + k, nextn_h_, logits_buf_);
            std::memcpy(pf_h_prev_, nextn_h_, hp_.d_model * sizeof(float));
            feed_t               = sample_greedy_argmax(logits_buf_, hp_.n_vocab);
            out_draft[drafted++] = feed_t;
        }
        return drafted;
    }

    // 1b. Lightweight Linear Multi-Token Prediction (MTP) Head (preserves h_norm_!)
    if (bindings_.mtp_proj.ptr && bindings_.mtp_proj.cols == hp_.d_model &&
        bindings_.mtp_proj.rows == hp_.d_model) {
        std::memcpy(proj_out_, h_norm_, hp_.d_model * sizeof(float));
        uint32_t drafted = 0;
        for (uint32_t k = 0; k < max_k; ++k) {
            const float* x_mp = prepare_act_for_weights(
                proj_out_, hp_.d_model, bindings_.mtp_proj.hadamard_fwd, false,
                ggml_uses_q8_K(bindings_.mtp_proj.type), ggml_uses_q8_0(bindings_.mtp_proj.type));
            parallel_gemv(bindings_.mtp_proj, x_mp, act_q8k_, act_q80_, ffn_out_);
            if (bindings_.mtp_norm_f32) {
                block_norm_fn()(proj_out_, ffn_out_, bindings_.mtp_norm_f32, hp_.d_model, hp_.rms_eps);
            } else {
                std::memcpy(proj_out_, ffn_out_, hp_.d_model * sizeof(float));
            }
            const float* x_lm = prepare_act_for_weights(
                proj_out_, hp_.d_model, bindings_.output_lm_head.hadamard_fwd, false,
                ggml_uses_q8_K(bindings_.output_lm_head.type),
                ggml_uses_q8_0(bindings_.output_lm_head.type));
            parallel_gemv(bindings_.output_lm_head, x_lm, act_q8k_, act_q80_, logits_buf_);
            out_draft[drafted++] = sample_greedy_argmax(logits_buf_, hp_.n_vocab);
        }
        return drafted;
    }

    // 2. Prompt/Trajectory Suffix N-Gram Lookup, with adaptive draft depth.
    //
    // Change from naive prompt-lookup decoding, per arXiv:2411.04975: the draft depth
    // is scaled by the strength of the evidence. Naive PLD drafts max_k tokens on any
    // match, including a 1-token match (the weakest evidence and the most common
    // case), and every rejected draft costs a batched verify. Depth is therefore
    // capped by match length n AND throttled by the acceptance observed last step.
    //
    // Deliberately NOT frequency-scored: an earlier version of this patch preferred
    // the continuation that followed most often, which is what the paper does with a
    // suffix tree. Doing it with a linear history scan here is O(L^2) per step, and
    // measured slower than the naive O(L) most-recent-occurrence rule. The paper gets
    // frequency ranking cheaply from a tree; without one, it is not free.
    //
    // Measured on real checkpoints before this change: 0.70x on a diverse prompt and
    // 1.11x on a repetitive one, versus --no-spec.
    if (tok_hist_len_ >= 2) {
        const uint32_t per_n_cap[4] = {0u, 1u, 2u, 4u};  // n = 0,1,2,3
        const uint32_t throttle = (spec_ngram_last_accepted_ == 0)
                                      ? 1u
                                      : (spec_ngram_last_accepted_ + 1u);

        for (uint32_t n = 3; n >= 1; --n) {
            if (tok_hist_len_ < n) continue;
            int32_t suffix[3];
            if (n == 1) {
                suffix[0] = cur_token;
            } else if (n == 2) {
                suffix[0] = tok_hist_[tok_hist_len_ - 1];
                suffix[1] = cur_token;
            } else {
                suffix[0] = tok_hist_[tok_hist_len_ - 2];
                suffix[1] = tok_hist_[tok_hist_len_ - 1];
                suffix[2] = cur_token;
            }

            uint32_t want = per_n_cap[n];
            if (want > max_k) want = max_k;
            if (want > throttle) want = throttle;
            if (want == 0) continue;

            for (int32_t pos = static_cast<int32_t>(tok_hist_len_) - static_cast<int32_t>(n) - 1;
                 pos >= 0; --pos) {
                bool match = true;
                for (uint32_t j = 0; j < n; ++j) {
                    if (tok_hist_[pos + static_cast<int32_t>(j)] != suffix[j]) {
                        match = false;
                        break;
                    }
                }
                if (!match) continue;
                uint32_t drafted = 0;
                uint32_t src     = static_cast<uint32_t>(pos) + n;
                while (drafted < want && src < tok_hist_len_) {
                    out_draft[drafted++] = tok_hist_[src++];
                }
                if (drafted > 0) return drafted;
            }
        }
    }

    // 3. v3.1 RAM-Spine Zero-I/O Self-Speculative Drafter (Anchor + Secant Surrogate / Resident-MoE + 2-Stage LM_head)
    return draft_ram_spine_tokens(cur_token, max_k, out_draft);
}

int32_t MokshaEngine::sample(const float* logits, const moksha_sample_params_t* sp_in,
                             const int32_t* recent_tokens, uint32_t n_recent) noexcept {
    moksha_sample_params_t sp;
    if (sp_in) {
        sp = *sp_in;
    } else {
        moksha_default_sample_params(&sp);
    }
    if (!rng_seeded_ && sp.rng_seed != 0) {
        sample_rng_ = SplitMix64(sp.rng_seed);
        rng_seeded_ = true;
    }
    return sample_logits(logits, hp_.n_vocab, sp, sample_rng_, recent_tokens, n_recent, sample_cands_);
}

int32_t MokshaEngine::decode_speculative(int32_t input_token, const moksha_sample_params_t* sp_in,
                                         int32_t* out_accepted_tokens, uint32_t max_out) noexcept {
    if (!out_accepted_tokens || max_out == 0) return MOKSHA_ERR_INVALID_ARG;
    if (kv_.seq_len() >= kv_.max_seq_len()) return MOKSHA_ERR_OUT_OF_MEMORY;

    moksha_sample_params_t sp;
    if (sp_in) sp = *sp_in;
    else moksha_default_sample_params(&sp);
    if (!rng_seeded_ && sp.rng_seed != 0) {
        sample_rng_ = SplitMix64(sp.rng_seed);
        rng_seeded_ = true;
    }

    uint32_t k_cap = cfg_.max_draft_tokens ? cfg_.max_draft_tokens : 4u;
    if (k_cap + 1 > max_out) k_cap = max_out - 1;
    if (k_cap > kMaxSpecBatch - 1) k_cap = kMaxSpecBatch - 1;
    if (hp_.is_moe() && !physical_store_.is_zero_copy_resident() && k_cap > 3) {
        k_cap = 3; // SpecFit MoE paging cap
    }
    const uint32_t rem_ctx = kv_.max_seq_len() - kv_.seq_len();
    if (k_cap + 1 > rem_ctx) k_cap = rem_ctx - 1;

    const uint64_t t0        = pal::monotonic_ns();
    const uint32_t base_pos  = kv_.seq_len();
    const bool     has_nx    = bindings_.nextn.enabled && cfg_.enable_speculative;

    // Preserve h_pre_norm_ from step (base_pos - 1) across drafting + trunk verification
    // so NextN KV slots [nextn_kv_pos_ .. nextn_kv_pos_ + valid_steps - 1] commit TRUE trunk states!
    if (has_nx) {
        std::memcpy(pf_h_prev_ + hp_.d_model, h_pre_norm_, hp_.d_model * sizeof(float));
    }

    int32_t draft[kMaxSpecBatch];
    // The meter only has an opinion while weights are being streamed. On a resident
    // model there is no per-step DRAM floor to amortise, so it stays out of the way and
    // behaviour is byte-identical to before.
    const bool     streaming = dense_store_.enabled() ||
                               (hp_.is_moe() && !physical_store_.is_zero_copy_resident());
    const bool     meter_allows = !streaming || spec_meter_allow_ != 0;
    // While the meter is still gathering evidence, probe with the cheapest possible
    // batch (B=2, one draft). A full batch during warmup would risk the entire 1/B
    // loss before there is any evidence to justify it; at B=2 the worst case is the
    // 2x that a single wasted step can cost, and the evidence still arrives.
    uint32_t       k_probe = k_cap;
    if (streaming && spec_meter_steps_ < kSpecMeterWarmup && k_probe > 1u) k_probe = 1u;
    const uint32_t n_draft = (cfg_.enable_speculative && k_probe > 0 && meter_allows)
                                 ? draft_tokens(input_token, k_probe, draft)
                                 : 0u;

    stats_.spec_verify_steps++;

    if (n_draft == 0) {
        if (has_nx && base_pos > 0) {
            forward_nextn_step(pf_h_prev_ + hp_.d_model, input_token, nextn_kv_pos_++, nextn_h_, nullptr);
        }
        forward_single_token_internal(input_token, base_pos, /*policy_votes=*/true, logits_buf_);
        if (physical_store_.consume_io_error() || dense_store_.consume_io_error()) {
            std::snprintf(last_err_, sizeof(last_err_), "Disk I/O read failure during speculative decode");
            return MOKSHA_ERR_IO;
        }
        kv_.advance_pos(1);
        record_token_history(input_token);
        gen_steps_++;

        const int32_t target_tok = sample(logits_buf_, &sp, tok_hist_, tok_hist_len_);
        if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
            drafter_cap_.record_verified_step(seq_id_, base_pos, input_token, target_tok, h_norm_,
                                              logits_buf_, hp_.n_vocab, false, -1, false);
        }
        out_accepted_tokens[0] = target_tok;
        stats_.decode_tokens  += 1;
        stats_.decode_ms      += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
        return 1;
    }

    // ------------------------------------------------------------------------
    // Transactional Checkpoint + Batched (n_draft + 1) Layer-Major Verification
    // ------------------------------------------------------------------------
    (void)kv_.checkpoint_state(0);
    logical_cache_.save_snapshot();
    ard_.save_snapshot();
    const size_t saved_route_len = route_len_;

    int32_t batch_toks[kMaxSpecBatch];
    batch_toks[0] = input_token;
    for (uint32_t i = 0; i < n_draft; ++i) batch_toks[i + 1] = draft[i];
    const uint32_t B = n_draft + 1;

    // Single-pass Layer-Major verification across all B tokens (1 SSD load per expert!)
    forward_verify_batch_internal(batch_toks, B, base_pos);
    if (physical_store_.consume_io_error() || dense_store_.consume_io_error()) {
        (void)kv_.rollback_to(base_pos, 0);
        logical_cache_.restore_snapshot();
        ard_.restore_snapshot();
        route_len_ = saved_route_len;
        std::snprintf(last_err_, sizeof(last_err_), "Disk I/O read failure during speculative batch verify");
        return MOKSHA_ERR_IO;
    }

    uint32_t accepted       = 0;
    uint32_t accepted_draft = 0;
    bool     rejected_any   = false;
    int32_t  bonus_or_corr  = 0;

    for (uint32_t i = 0; i < n_draft; ++i) {
        const float* lgt_i   = spec_logits_ + static_cast<size_t>(i) * hp_.n_vocab;
        const float* hn_i    = spec_h_norm_ + static_cast<size_t>(i) * hp_.d_model;
        const int32_t cond_t = batch_toks[i];
        const int32_t d_tok  = draft[i];

        record_token_history(cond_t);

        bool accept_this = false;
        int32_t replacement_tok = d_tok;

        if (sp.temperature <= 1e-5f) {
            // Exact greedy verification
            const int32_t greedy_t = sample_greedy_argmax(lgt_i, hp_.n_vocab);
            accept_this     = (d_tok == greedy_t);
            replacement_tok = greedy_t;
        } else {
            // Exact Leviathan et al. lossless speculative rejection sampling for deterministic drafter q(x)=1[x==d_tok]:
            //   1. Accept d_tok with probability p_target(d_tok)
            //   2. On rejection, sample strictly from residual max(0, p_target(x) - q(x)) = p_target(x) * 1[x != d_tok]!
            build_target_probs(lgt_i, hp_.n_vocab, sp, &sample_rng_, tok_hist_, tok_hist_len_,
                               sample_cands_, logits_buf_);
            const float p_draft = (d_tok >= 0 && static_cast<uint32_t>(d_tok) < hp_.n_vocab)
                                      ? logits_buf_[d_tok]
                                      : 0.0f;
            const float u = sample_rng_.next_f32_01();
            if (u < p_draft) {
                accept_this     = true;
                replacement_tok = d_tok;
            } else {
                accept_this = false;
                if (d_tok >= 0 && static_cast<uint32_t>(d_tok) < hp_.n_vocab) {
                    logits_buf_[d_tok] = 0.0f;
                }
                float rem_sum = 0.0f;
                for (uint32_t v = 0; v < hp_.n_vocab; ++v) rem_sum += logits_buf_[v];
                if (rem_sum <= 1e-12f) {
                    replacement_tok = sample_greedy_argmax(lgt_i, hp_.n_vocab);
                } else {
                    float draw = sample_rng_.next_f32_01() * rem_sum;
                    replacement_tok = 0;
                    for (uint32_t v = 0; v < hp_.n_vocab; ++v) {
                        draw -= logits_buf_[v];
                        if (draw <= 0.0f) {
                            replacement_tok = static_cast<int32_t>(v);
                            break;
                        }
                    }
                }
            }
        }

        if (!accept_this) {
            if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
                drafter_cap_.record_verified_step(seq_id_, base_pos + i, cond_t, replacement_tok,
                                                  hn_i, lgt_i, hp_.n_vocab, true, d_tok, false);
            }
            out_accepted_tokens[accepted++] = replacement_tok;
            bonus_or_corr                   = replacement_tok;
            rejected_any                    = true;
            break;
        }

        if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
            drafter_cap_.record_verified_step(seq_id_, base_pos + i, cond_t, d_tok,
                                              hn_i, lgt_i, hp_.n_vocab, false, -1, false);
        }
        out_accepted_tokens[accepted++] = d_tok;
        accepted_draft++;
        stats_.spec_accepted_tokens++;
    }

    const uint32_t valid_steps = accepted_draft + 1; // Positions [base_pos .. base_pos + accepted_draft]

    if (!rejected_any) {
        // All n_draft tokens accepted! Emit bonus token from position base_pos + n_draft!
        record_token_history(batch_toks[n_draft]);
        const float* lgt_last = spec_logits_ + static_cast<size_t>(n_draft) * hp_.n_vocab;
        const float* hn_last  = spec_h_norm_ + static_cast<size_t>(n_draft) * hp_.d_model;
        std::memcpy(h_norm_, hn_last, hp_.d_model * sizeof(float));
        std::memcpy(h_pre_norm_, pf_h_ + static_cast<size_t>(n_draft) * hp_.d_model, hp_.d_model * sizeof(float));
        std::memcpy(logits_buf_, lgt_last, hp_.n_vocab * sizeof(float));
        bonus_or_corr = sample(logits_buf_, &sp, tok_hist_, tok_hist_len_);
        if (accepted < max_out) {
            if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
                drafter_cap_.record_verified_step(seq_id_, base_pos + n_draft, batch_toks[n_draft],
                                                  bonus_or_corr, hn_last, lgt_last, hp_.n_vocab,
                                                  false, -1, false);
            }
            out_accepted_tokens[accepted++] = bonus_or_corr;
        }
        kv_.advance_pos(B);
        gen_steps_ += B;
        if (has_nx) {
            for (uint32_t s = 0; s < B; ++s) {
                if (s == 0 && base_pos == 0) continue;
                const float* h_tr = (s == 0)
                                        ? (pf_h_prev_ + hp_.d_model)
                                        : (pf_h_ + static_cast<size_t>(s - 1) * hp_.d_model);
                forward_nextn_step(h_tr, batch_toks[s], nextn_kv_pos_++, nextn_h_, nullptr);
            }
        }
    } else {
        // At least one draft token was rejected: roll back rejected tail [base_pos + valid_steps .. base_pos + B - 1]!
        // All experts needed for valid_steps are ALREADY HOT in PhysicalStore RAM (0 extra SSD reads!).
        bool has_recurrent_or_stateful = false;
        for (uint32_t l = 0; l < hp_.n_layers; ++l) {
            if (hp_.layer_is_gdn(l)) has_recurrent_or_stateful = true;
        }
        if (hp_.is_moe() || ard_.mode() == MOKSHA_ARD_STATEFUL_UCB) {
            has_recurrent_or_stateful = true;
        }

        if (!has_recurrent_or_stateful) {
            // Pure Transformer KV cache: O(1) cursor rollback + restore h_norm_ of last valid step!
            (void)kv_.rollback_to(base_pos + valid_steps, -1);
            std::memcpy(h_norm_, spec_h_norm_ + static_cast<size_t>(accepted_draft) * hp_.d_model,
                        hp_.d_model * sizeof(float));
            std::memcpy(h_pre_norm_, pf_h_ + static_cast<size_t>(accepted_draft) * hp_.d_model,
                        hp_.d_model * sizeof(float));
            gen_steps_ += valid_steps;
            if (has_nx) {
                for (uint32_t s = 0; s < valid_steps; ++s) {
                    if (s == 0 && base_pos == 0) continue;
                    const float* h_tr = (s == 0)
                                            ? (pf_h_prev_ + hp_.d_model)
                                            : (pf_h_ + static_cast<size_t>(s - 1) * hp_.d_model);
                    forward_nextn_step(h_tr, batch_toks[s], nextn_kv_pos_++, nextn_h_, nullptr);
                }
            }
        } else {
            // Exact state rollback + fast in-RAM prefix replay for GDN / PSR LogicalCache L / ARD Track C
            // Guarantees 0-BYTE LOGIT & ROUTE DIFF vs non-speculative execution!
            (void)kv_.rollback_to(base_pos, 0);
            logical_cache_.restore_snapshot();
            ard_.restore_snapshot();
            route_len_ = saved_route_len;

            for (uint32_t s = 0; s < valid_steps; ++s) {
                if (has_nx && (s > 0 || base_pos > 0)) {
                    const float* h_tr = (s == 0) ? (pf_h_prev_ + hp_.d_model) : h_pre_norm_;
                    std::memcpy(pf_h_prev_, h_tr, hp_.d_model * sizeof(float));
                    forward_nextn_step(pf_h_prev_, batch_toks[s], nextn_kv_pos_++, nextn_h_, nullptr);
                }
                forward_single_token_internal(batch_toks[s], base_pos + s, /*policy_votes=*/true, nullptr);
                if (physical_store_.consume_io_error() || dense_store_.consume_io_error()) {
                    std::snprintf(last_err_, sizeof(last_err_), "Disk I/O read failure during speculative state replay");
                    return MOKSHA_ERR_IO;
                }
                kv_.advance_pos(1);
                gen_steps_++;
            }
        }
    }

    (void)bonus_or_corr;
    // Feed acceptance back to the drafter so the next step sizes its draft to
    // observed evidence (arXiv:2411.04975 adaptive speculation). Without this the
    // throttle in draft_tokens() can only ever stay at 1.
    spec_ngram_last_accepted_ = accepted_draft;

    // ----- acceptance meter -------------------------------------------------
    // Track the EWMA of tokens accepted per verification step, then ask the only
    // question that matters when every step costs one full pass over the streamed
    // weights: does a batch of B pay for itself?
    //
    //   cost   ~= 1 weight pass, independent of B (all B tokens share the load)
    //   yield  =  accepted + 1 tokens per step
    //   rate   =  yield / cost  vs  1 / 1  for no-speculation
    //
    // So drafting is worth it exactly when (accepted + 1) / B > 1, i.e. when the
    // observed acceptance clears the batch it is paying for. We predict the yield of
    // the next batch from the EWMA and turn drafting off when that prediction cannot
    // beat B = 1. The warmup window exists because a meter that reacts to its first
    // rejected draft would never gather the evidence to turn itself back on.
    if (streaming) {
        if (spec_meter_steps_ < 0xFFFFu) ++spec_meter_steps_;
        const uint32_t acc_q8 = accepted_draft > 32u ? 32u * 256u : accepted_draft * 256u;
        spec_meter_accepted_q8_ -= spec_meter_accepted_q8_ / kSpecMeterWindow;
        spec_meter_accepted_q8_ += acc_q8 / kSpecMeterWindow;

        if (spec_meter_steps_ >= kSpecMeterWarmup) {
            // Predicted yield of the next full batch, in 8.8 fixed point.
            const uint32_t pred_accepted_q8 = spec_meter_accepted_q8_;
            const uint32_t next_batch       = n_draft + 1u;  // what we would dispatch
            const uint32_t next_yield_q8    = pred_accepted_q8 + 256u;
            spec_meter_allow_ = (next_yield_q8 * 1u >= next_batch * 256u) ? 1u : 0u;
        } else {
            spec_meter_allow_ = 1u;  // still gathering evidence
        }
        spec_last_batch_ = n_draft + 1u;
        spec_last_yield_ = accepted_draft + 1u;
    }
    stats_.decode_tokens += accepted;
    stats_.decode_ms     += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
    return static_cast<int32_t>(accepted);
}

size_t MokshaEngine::route_digest(uint8_t out_digest[32]) const noexcept {
    if (!out_digest || route_len_ == 0 || !route_trace_) return 0;
    RouteDigest::hash(route_trace_, route_len_ * sizeof(uint16_t), out_digest);
    return RouteDigest::kDigestBytes;
}

size_t MokshaEngine::export_route_trace(uint8_t* out_buf, size_t cap) const noexcept {
    const size_t total_bytes = route_len_ * sizeof(uint16_t);
    if (!out_buf || cap == 0) return total_bytes;
    const size_t n_copy = (total_bytes < cap) ? total_bytes : cap;
    std::memcpy(out_buf, route_trace_, n_copy);
    return n_copy;
}

uint64_t MokshaEngine::trim_memory(uint64_t target_free_bytes) noexcept {
    return physical_store_.trim_memory(target_free_bytes) + dense_store_.trim_memory();
}

void MokshaEngine::reset_kv() noexcept {
    drafter_cap_.flush_sequence();
    kv_.reset();
    ard_.reset();
    logical_cache_.reset();
    physical_store_.reset_policy();
    // A new sequence must not inherit the previous prompt's last expert as its
    // predecessor, or the first token of every prompt is predicted from the wrong state.
    if (transition_pred_on_) transition_pred_.new_sequence();
    std::memset(secant_head_, 0, sizeof(secant_head_));
    std::memset(secant_cnt_, 0, sizeof(secant_cnt_));
    tok_hist_len_ = 0;
    nextn_kv_pos_ = 0;
    route_len_    = 0;
    gen_steps_    = 0;
    seq_id_++;
    rng_seeded_   = false;
}

void MokshaEngine::get_stats(moksha_stats_t* out_stats) const noexcept {
    if (!out_stats) return;
    *out_stats                           = stats_;
    out_stats->drafter_segments_logged   = drafter_cap_.segments_logged();
    out_stats->drafter_segments_dropped  = drafter_cap_.segments_dropped();
    out_stats->bitplane_plane0_reads     = physical_store_.plane0_reads() + dense_store_.plane0_reads();
    out_stats->bitplane_plane1_upgrades  = physical_store_.plane1_upgrades();
    const ExpertPolicy& ep               = physical_store_.policy();
    out_stats->policy_lease_reuse        = ep.stats().temporally_reused;
    out_stats->policy_substitution_hits    = ep.stats().substitution_hits;
    out_stats->policy_substitution_checked = ep.stats().substitution_checked;
    out_stats->policy_substitution_rejects = ep.stats().substitution_rejects;
    out_stats->policy_balanced_picks     = ep.stats().balanced_picks;
    out_stats->policy_admission_bypass   = ep.stats().admission_bypass;
    out_stats->policy_pinned_experts     = physical_store_.policy_pins();
    out_stats->policy_temporal_asked     = ep.stats().temporal_asked;
    out_stats->policy_balancing_asked    = ep.stats().balancing_asked;
    out_stats->policy_admission_asked    = ep.stats().admission_asked;
    out_stats->policy_admission_vetoed   = ep.stats().admission_vetoed;
    out_stats->policy_substitution_asked = ep.stats().substitution_asked;
    out_stats->policy_pins_asked         = ep.stats().pins_asked;
    out_stats->policy_victim_scan_evals  = ep.stats().victim_scan_evals;
    out_stats->policy_temporal_denied    = ep.stats().temporal_denied;
    out_stats->policy_balancing_no_victim = ep.stats().balancing_no_victim;
    out_stats->policy_forward_protected   = physical_store_.forward_victim_protected();
    out_stats->policy_forward_scanned     = physical_store_.forward_victim_scanned();
    out_stats->transition_preds           = transition_preds_;
    out_stats->transition_hits            = transition_hits_;
    out_stats->prefetch_slots_issued      = dense_store_.prefetch_slots_issued();
    out_stats->prefetch_slots_used        = dense_store_.prefetch_slots_used();
    out_stats->arena_bytes_used          = arena_.used();
    out_stats->arena_bytes_capacity      = arena_.capacity();
}

// ============================================================================
// (E) Resident substitution: expert functional signatures
// ============================================================================
//
// Signature(signature) rationale, stated once so the code below can be short:
//
// An expert computes y = W_down . act(W_up . x). The cheap question "would these two
// experts produce similar output for similar input" is answered by asking whether their
// up-projection row spaces are aligned. The column-mean of W_up, s[d] = (1/R) * sum_r
// W_up[r][d], is the projection of the expert onto the mean-row direction: it is the
// response of each input coordinate to the expert's average detector. Two experts whose
// s vectors are parallel share that detector, hence share behaviour. Two experts with
// orthogonal s vectors have no systematic behavioural relationship, which is exactly what
// we want the filter to reject.
//
// This is a first-order, gradient-free summary -- deliberately cheap. It is a *filter*,
// not a proof: it cannot certify that two experts are interchangeable, only that they
// are not obviously unrelated. The similarity floor is therefore a policy knob, not a
// correctness boundary.
bool MokshaEngine::build_expert_signatures() noexcept {
    if (!hp_.is_moe()) return false;
    const uint32_t NL = hp_.n_layers;
    const uint32_t NE = hp_.n_experts;
    const uint32_t D  = hp_.d_model;
    if (NL == 0 || NE == 0 || D == 0) return false;

    ExpertPolicy& pol = const_cast<ExpertPolicy&>(physical_store_.policy());
    if (!pol.init_similarity(D, arena_)) return false;

    float* row = arena_.alloc_array<float>(D);
    float* sig = arena_.alloc_array<float>(static_cast<size_t>(NE) * D);
    if (!row || !sig) return false;

    // Expert slices are read with pread rather than from a mapped base: under PAGED_ASYNC
    // -- the only regime where substitution can ever fire -- the GGUF is opened without
    // mmap, so mapped_base is null. Sizing one staging buffer from the largest up-slice in
    // the model keeps this to a single allocation.
    size_t stage_bytes = 0;
    for (uint32_t l = 0; l < NL; ++l) {
        for (uint32_t e = 0; e < NE; ++e) {
            const ExpertEntry& ent = expert_idx_.entry(l, e);
            const ExpertSlice& sl = ent.slices[1].byte_len ? ent.slices[1] : ent.slices[0];
            if (sl.aligned_len > stage_bytes) stage_bytes = sl.aligned_len;
        }
    }
    if (stage_bytes == 0) return false;
    uint8_t* stage = static_cast<uint8_t*>(arena_.alloc(stage_bytes, 4096));
    if (!stage) return false;

    for (uint32_t l = 0; l < NL; ++l) {
        for (uint32_t e = 0; e < NE; ++e) {
            float* dst = sig + static_cast<size_t>(e) * D;
            for (uint32_t d = 0; d < D; ++d) dst[d] = 0.0f;

            const ExpertEntry& ent = expert_idx_.entry(l, e);
            // Prefer the up projection; fall back to gate when up is absent (ReLU2 MoE
            // variants can drop the gate slice). Both are d_model -> n_ff maps, so the
            // signature stays comparable either way.
            const ExpertSlice& sl = ent.slices[1].byte_len ? ent.slices[1] : ent.slices[0];
            if (sl.byte_len == 0 || sl.aligned_len == 0 || sl.aligned_len > stage_bytes) continue;
            const uint32_t rows = sl.rows;
            const uint32_t cols = (sl.cols < D) ? sl.cols : D;
            const size_t   stride = ggml_row_bytes(sl.type, sl.cols);
            if (rows == 0 || stride == 0) continue;

            if (!pal::file_pread_sync(&gguf_.file(), stage, sl.aligned_len, sl.aligned_off, false)) {
                continue;   // one unreadable expert must not sink the whole build
            }
            const uint8_t* p = stage + sl.lead_pad;
            for (uint32_t r = 0; r < rows; ++r) {
                kernels_.dequant_row(sl.type, p, row, sl.cols);
                for (uint32_t d = 0; d < cols; ++d) dst[d] += row[d];
                p += stride;
            }
            const float inv = 1.0f / static_cast<float>(rows);
            for (uint32_t d = 0; d < cols; ++d) dst[d] *= inv;
        }
        pol.set_layer_signatures(l, sig);
    }
    return true;
}

// ============================================================================
// Adaptive KV recall budget (v1.7) -- DualBandPlanner wiring
//
// Before this, DualBandPlanner was a complete, Gate-J-tested band-mass estimator
// with no caller, and `--kv-top-m` was a constant typed by hand. The audit recorded
// it as K10/DARK. This is the loop that was missing:
//
//   calibrate: observe real attention mass over N decode steps
//   size     : ask the planner how many far positions that mass needs
//   apply    : write the answer into the KV cache's recall budget
//
// It is deliberately NOT automatic. Moving the recall budget changes which far
// positions attention sees and therefore changes logits, so it happens only inside an
// explicit window that the caller opens and that closes by itself after N steps.
// ============================================================================

moksha_status_t MokshaEngine::kv_autotune_begin(uint32_t steps) noexcept {
    if (steps == 0) return MOKSHA_ERR_INVALID_ARG;
    if (!band_planner_ready_) return MOKSHA_ERR_CONTRACT_FAIL;
    // Needs a context long enough that far recall is a decision at all: with no span
    // beyond the budget, every position is already attended and the measurement is
    // vacuous. Refuse rather than report a suggestion derived from nothing.
    if (kv_.seq_len() <= 1u) return MOKSHA_ERR_CONTRACT_FAIL;

    band_planner_.reset();
    kv_autotune_.steps_left = steps;
    kv_autotune_.suggest    = 0;
    kv_autotune_.observed   = 0;
    kv_autotune_.near_mass  = 0.0f;
    kv_autotune_.state      = MOKSHA_KV_AUTOTUNE_READY;
    return MOKSHA_OK;
}

// Arms the capture for the step that is about to run. Must be called BEFORE the
// forward pass: the capture hook lives inside the attention inner loop, so arming it
// afterwards observes nothing at all (Gate P2 catches exactly that mistake).
void MokshaEngine::kv_autotune_arm() noexcept {
    if (kv_autotune_.steps_left == 0) return;
    kv_.arm_capture(/*layer=*/0, /*head=*/0);
}

void MokshaEngine::kv_autotune_collect() noexcept {
    if (kv_autotune_.steps_left == 0) return;

    // Capture is disarmed immediately so it can never span a step boundary or observe
    // a partial row. Gate P asserts logits through a calibration window are
    // bit-identical to the same run without one.
    kv_.disarm_capture();

    float* const row = kv_autotune_scratch_;
    const uint32_t n = kv_.capture_take(row, band_planner_.kMaxPositions);

    if (n > 1) {
        // The capture buffer is indexed by distance from the newest position (0 =
        // newest), because that is how it is filled. DualBandPlanner::observe expects
        // oldest-to-newest. Reverse in place rather than making the hot path do the
        // arithmetic, since getting this backwards silently mirrors the band histogram
        // and produces a plausible but wrong suggestion.
        for (uint32_t i = 0; i < n / 2u; ++i) {
            const float t = row[i];
            row[i]        = row[n - 1u - i];
            row[n - 1u - i] = t;
        }
        band_planner_.observe(row, n);
        kv_autotune_.observed++;
    }

    if (--kv_autotune_.steps_left > 0) return;

    // Window closed: size the far budget from the measurement and apply it.
    //
    // The near window is capped at what the model actually attends locally. The far
    // budget is what retrieval must supply to keep the same share of non-local mass,
    // bounded by the recall index's own cap so the value is never silently truncated
    // deeper in the cache.
    // Size against the span actually observed, not the whole sequence: the planner's
    // histogram only knows about positions it was fed, and asking for a near window
    // larger than that would report mass that was never measured.
    const uint32_t span   = kv_.seq_len();
    const uint32_t near_w = band_planner_.suggest_near_window(0.90f, span);
    // Diagnostic: what the measurement actually saw. Without this the suggestion is an
    // unexplained small integer, and a wrong one is indistinguishable from a right one.
    std::fprintf(stderr,
                 "[kv-autotune] span=%u observed_queries=%llu near_w=%u near_mass=%.4f\n",
                 span, (unsigned long long)band_planner_.observed_queries(), near_w,
                 band_planner_.near_mass_fraction(near_w));
    const uint32_t far_n  = band_planner_.suggest_far_budget(0.95f, near_w, span);
    uint32_t suggest      = far_n;
    if (suggest > KvCache::kMaxRecall()) suggest = KvCache::kMaxRecall();
    kv_autotune_.suggest  = suggest;
    kv_autotune_.near_mass = band_planner_.near_mass_fraction(near_w);
    kv_autotune_.state     = MOKSHA_KV_AUTOTUNE_DONE;
}


// ============================================================================
// Per-head recall budgets (v1.8) -- the sweep that makes them measured
//
// The v1.7 path above calibrates ONE head (0,0) and writes ONE global number, because
// `DualBandPlanner` is fed from a single capture slot and `sparse_top_m` is a scalar.
// The planner itself has always been capable of more: `suggest_far_budget` is a pure
// function of the observed histogram. What was missing was a way to observe a head
// other than 0/0 and to keep the answer per head.
//
// Both now exist. `arm_capture_layer` records every head of a layer in one forward
// pass, and `KvCache::set_head_top_m` stores a budget per (layer, head). The sweep
// below pays the forward pass once per LAYER, not per head: for each layer it runs the
// caller's decode step with that layer armed, then derives one budget per head from
// that head's own row.
//
// The captured rows come from ONE forward pass, so the batch of decode steps is run in
// one go rather than rewound per layer. That is deliberately not a per-layer fresh
// context: rewinding the KV cache per layer would need a full checkpoint per layer,
// and the whole point of this path is that measurement stays affordable.
// ============================================================================

moksha_status_t MokshaEngine::kv_calib_head_begin(uint32_t layer, uint32_t head) noexcept {
    if (!band_planner_ready_ || !kv_autotune_scratch_) return MOKSHA_ERR_CONTRACT_FAIL;
    if (layer >= hp_.n_layers || head >= hp_.n_heads) return MOKSHA_ERR_INVALID_ARG;
    head_sweep_.layer = layer;
    head_sweep_.head  = head;
    band_planner_.reset();
    kv_.arm_capture(layer, head);
    return MOKSHA_OK;
}

// Run `steps` decode steps with the given layer armed, then size each head of that
// layer. Returns the number of heads sized. No budget is written here: the caller
// decides when to apply, because moving a recall budget changes logits.
uint32_t MokshaEngine::kv_calib_size_layer(uint32_t layer, uint32_t steps,
                                           void* user, moksha_kv_step_fn step) noexcept {
    if (!band_planner_ready_ || !kv_autotune_scratch_ || !step) return 0;
    if (layer >= hp_.n_layers || steps == 0) return 0;
    kv_.arm_capture_layer(layer);
    for (uint32_t i = 0; i < steps; ++i) {
        if (step(user, i) != MOKSHA_OK) { kv_.disarm_capture(); return 0; }
    }
    kv_.disarm_capture();
    if (kv_.capture_count() < 2) return 0;

    const uint32_t span = kv_.capture_count();
    uint32_t sized = 0;
    for (uint32_t h = 0; h < hp_.n_heads; ++h) {
        float* row = kv_autotune_scratch_;
        const uint32_t n = kv_.capture_take_head(h, row, band_planner_.kMaxPositions);
        if (n < 2) continue;
        for (uint32_t i = 0; i < n / 2u; ++i) {   // newest-first -> oldest-first
            const float t = row[i];
            row[i] = row[n - 1u - i];
            row[n - 1u - i] = t;
        }
        band_planner_.reset();
        band_planner_.observe(row, n);
        const uint32_t near_w = band_planner_.suggest_near_window(0.90f, n);
        uint32_t budget = band_planner_.suggest_far_budget(0.95f, near_w, n);
        if (budget > KvCache::kMaxRecall()) budget = KvCache::kMaxRecall();
        head_budget_[layer * hp_.n_heads + h] = budget;
        head_sweep_.budget = budget;
        head_sweep_.near_w = near_w;
        head_sweep_.near_mass = band_planner_.near_mass_fraction(near_w);
        sized++;
    }
    if (span) { /* keep span for callers that log it */ }
    head_sweep_.done += sized ? 1u : 0u;
    head_sweep_.sized += sized;
    return sized;
}

void MokshaEngine::kv_calib_end() noexcept { kv_.disarm_capture(); }

uint32_t MokshaEngine::kv_calib_apply() noexcept {
    if (!head_budget_) return 0;
    uint32_t applied = 0;
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        for (uint32_t h = 0; h < hp_.n_heads; ++h) {
            const uint32_t b = head_budget_[static_cast<size_t>(l) * hp_.n_heads + h];
            if (b == 0) continue;
            kv_.set_head_top_m(l, h, b);
            applied++;
        }
    }
    return applied;
}

// ============================================================================
// Dynamic depth / early exit (v1.8)
//
// WHAT THIS IS. A measured convergence criterion on the residual stream: after each
// layer, compare the new hidden state to the previous layer's. When the relative
// change has been below `threshold` for `patience` consecutive layers, and at least
// `min_layers` have run, stop walking layers and let the existing FINAL_LOGITS stage
// read out from what we have.
//
// WHAT THIS IS NOT. It is not LayerSkip or CALM. Those are TRAINING methods: the
// checkpoint carries early-exit heads and the layers are trained so that an
// intermediate residual is already predictive. A stock GGUF has neither. So the
// agreement rate between early-exit output and full-depth output on a real model is
// an empirical question this engine can now answer, and must not assert in advance.
//
// WHY THE CRITERION IS RELATIVE. An absolute ||dh|| threshold would be model- and
// scale-dependent; a model with large residuals would never exit and a small one would
// always exit. Dividing by ||h|| makes the test dimensionless.
// ============================================================================


void MokshaEngine::ee_apply(const moksha_early_exit_config_t& c) noexcept {
    ee_cfg_ = c;
    // Depth is `effective_layers()` worth of work; exiting below half of it would mean
    // reading the output head on a residual that has barely left the embedding.
    const uint32_t depth = effective_layers() ? effective_layers() : 1u;
    if (ee_cfg_.min_layers == 0) ee_cfg_.min_layers = depth / 2u;
    if (ee_cfg_.min_layers < 1) ee_cfg_.min_layers = 1;
    if (ee_cfg_.min_layers > depth) ee_cfg_.min_layers = depth;
    if (ee_cfg_.patience < 1) ee_cfg_.patience = 1;
    if (ee_cfg_.threshold < 0.0f) ee_cfg_.threshold = 0.0f;
    ee_enabled_ = (ee_cfg_.mode != 0);
    ee_reset_step();
}

void MokshaEngine::ee_reset_step() noexcept {
    ee_layers_ran_ = 0;
    ee_converged_  = 0;
    ee_skip_from_  = ~0u;
    // Must be cleared here too. Leaving it to accumulate made the second token start at
    // `layers_done == total_layers`, which ee_should_exit rejects outright, so the
    // criterion silently stopped being evaluated after the first token -- visible only as
    // an evaluation count that was exactly (depth - min_layers) instead of growing with
    // the token count.
    ee_layer_pos_  = 0;
}

// Start of a decode step. mmap'd weight streaming is torn down and re-mapped between
// steps, so a pointer parked in engine state across the step boundary could outlive the
// mapping. Dropping it at the start of every step and re-taking it at every use keeps it
// inside one mapping's lifetime; the old per-step `reset` happened at the *end* of the
// stack, which is not the same thing.
void MokshaEngine::begin_ee_step(bool is_decode) noexcept {
    ee_reset_step();
    ee_step_is_decode_ = is_decode;
    // Depth is only meaningful for a step the gate was allowed to act on. A prefill step
    // always runs the whole stack, so reporting the previous decode's depth there would
    // make moksha_early_exit_depth() disagree with what ran.
    if (!is_decode) return;
    if (ee_prev_h_) std::memcpy(ee_prev_h_, h_cur_, hp_.d_model * sizeof(float));
}

// Called at the LAYER_ATTN_BLOCK boundary, before layer `inst.layer_idx` runs.
// `ee_layer_pos_` layers of this token have completed (attention + FFN) at this point.
// Returns true when this layer must be skipped.
bool MokshaEngine::gate_skips_layer(const BytecodeInst& inst, uint32_t seq_pos,
                                    bool is_decode) noexcept {
    if (!ee_enabled_) return false;
    // Prefill is never shallow. Prefill and batched prefill share this walk, and a prompt
    // whose KV was built at reduced depth would differ from one built at full depth while
    // its decode was identical -- a difference the caller could neither see nor opt out of.
    if (!is_decode) {
        ++stats_.early_exit_prefill_bypasses;
        return false;
    }
    const bool gdn_layer = (inst.flags & kInstFlagGdn) != 0u;

    if (ee_skip_from_ == ~0u && ee_layer_pos_ > 0 && !gdn_layer) {
        // Layer 0 is never gated on: its "previous layer" is the embedding, whose diff
        // says nothing about whether depth has stopped helping.
        if (ee_should_exit(ee_layer_pos_, effective_layers())) {
            ee_skip_from_ = inst.layer_idx;
            // The reported depth is where the criterion first held, not where the walk
            // happened to finish: everything after this point is KV-bookkeeping only.
            ee_layers_ran_ = ee_layer_pos_;
        }
    }
    if (ee_skip_from_ == ~0u) {
        ++ee_layer_pos_;
        // moksha_early_exit_depth() means "layers that actually changed the residual on the
        // last step". Layers visited after an exit only project K/V into the cache, so
        // counting them would report full depth for a token that exited at 14 of 24.
        ee_layers_ran_ = ee_layer_pos_;
        return false;
    }
    // Skip the rest of this layer's compute, but keep its KV row. A later token's softmax
    // reads every row in [start_t, seq_pos] with no per-row validity bit, so a layer whose
    // row was never written would be attending over stale ring contents.
    if (!execute_layer_qkv_only(bindings_.layers[inst.layer_idx], seq_pos, h_cur_)) {
        // GDN: projection and recurrence cannot be separated, so this one runs in full.
        execute_layer_attention(bindings_.layers[inst.layer_idx], seq_pos, h_cur_, proj_out_);
        for (uint32_t i = 0; i < hp_.d_model; ++i) h_cur_[i] += proj_out_[i];
    }
    return true;
}

bool MokshaEngine::ee_should_exit(uint32_t layers_done, uint32_t total_layers) noexcept {
    if (!ee_enabled_ || !ee_prev_h_) return false;
    // The counter is advanced by the caller; this function only decides.
    if (layers_done < ee_cfg_.min_layers) return false;
    if (total_layers == 0 || layers_done >= total_layers) return false;

    // Relative change between consecutive residual streams. Uses the step's own scratch
    // buffer, so this costs one O(d_model) pass per layer -- two orders of magnitude below
    // the layer's own GEMM work at any real model size.
    double num = 0.0, den = 0.0;
    for (uint32_t i = 0; i < hp_.d_model; ++i) {
        const double a = static_cast<double>(h_cur_[i]);
        const double b = static_cast<double>(ee_prev_h_[i]);
        const double d = a - b;
        num += d * d;
        den += a * a;
    }
    stats_.early_exit_evaluations++;
    const double rel = (den > 0.0) ? std::sqrt(num / den) : 1.0;

    bool exit_now = false;
    if (rel < static_cast<double>(ee_cfg_.threshold)) {
        ee_converged_++;
        if (ee_converged_ >= ee_cfg_.patience) {
            stats_.early_exit_steps++;
            stats_.early_exit_layers_saved += (total_layers - layers_done);
            exit_now = true;
        }
    } else {
        ee_converged_ = 0;
    }
    std::memcpy(ee_prev_h_, h_cur_, hp_.d_model * sizeof(float));
    return exit_now;
}

} // namespace moksha

// ============================================================================
// Public C99 / C++20 Embedding ABI Implementation (include/moksha.h)
// ============================================================================
namespace {
thread_local char g_tls_last_open_err[512] = "";
} // namespace

extern "C" {

void moksha_default_config(moksha_config_t* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->ram_budget_bytes      = 0;
    cfg->max_seq_len           = 4096;
    cfg->n_compute_threads     = 0;
    cfg->n_io_threads          = 2;
    cfg->expert_slot_fraction  = 0.0f;
    cfg->n_logical_experts     = 0;
    cfg->routing_beta          = 0.0f;
    cfg->kv_mode               = MOKSHA_KV_ROTO4;
    cfg->io_regime             = MOKSHA_IO_AUTO;
    cfg->ard_mode              = MOKSHA_ARD_EXACT_ZERO;
    cfg->ard_budget_eps        = 0.015f;
    cfg->enable_speculative    = true;
    cfg->max_draft_tokens      = 4;
    cfg->n_decode_slots        = 1;   // single-sequence by default: no context is reserved
                                      // for batching unless it is asked for.
    cfg->enable_vulkan_uma     = false;
    cfg->drafter_log_dir       = nullptr;
    cfg->session_no_log        = false;
    cfg->telemetry_jsonl_path    = nullptr;
    cfg->bitplane_sidecar_path   = nullptr;
    cfg->bitplane_tail_threshold = 0.0f;
    cfg->kv_sparse_top_m         = 0;
    cfg->mlock_arena             = false;
    cfg->loop_count              = 1;
    cfg->loop_mid_layers         = 0;
    cfg->loop_renorm             = false;
    cfg->loop_start              = 0;
    cfg->loop_end                = 0;
    cfg->loop_layer_mode         = 0;
    cfg->loop_replay_kv          = 0;
    cfg->loop_reinject           = false;
    cfg->loop_reinject_alpha     = 0.5f;
    cfg->loop_last_weight        = nullptr;
    cfg->loop_mid_weight         = nullptr;
    cfg->expert_transition_pred  = 0;
    cfg->expert_transition_topk  = 4;
    cfg->expert_policy_pins      = 0;
    cfg->expert_policy_mask      = 0;
    cfg->expert_substitution_floor      = 0.0f;  // off: substitution changes logits
    cfg->expert_substitution_max_wratio = 0.15f;
}

void moksha_default_sample_params(moksha_sample_params_t* sp) {
    if (!sp) return;
    sp->temperature     = 0.0f;
    sp->top_k           = 40;
    sp->top_p           = 0.95f;
    sp->min_p           = 0.05f;
    sp->xtc_probability = 0.0f;
    sp->xtc_threshold   = 0.1f;
    sp->repeat_penalty  = 1.0f;
    sp->rng_seed        = 0x9E3779B97F4A7C15ULL;
}

// How many engine contexts this process currently holds open. Each one reserves
// its own StaticArena, so this is the number that decides whether a machine with
// modest RAM can run a comparison at all -- and the number that a tool which opens
// the candidate and the reference together gets wrong. Cheap to expose, and having
// it observable is what makes "one model at a time" a measured property rather
// than a comment.
static uint32_t g_live_contexts = 0;

uint32_t moksha_live_contexts(void) { return g_live_contexts; }

moksha_status_t moksha_open(const char* gguf_path, const moksha_config_t* cfg,
                            moksha_context_t** out_ctx) {
    if (!out_ctx) {
        std::snprintf(g_tls_last_open_err, sizeof(g_tls_last_open_err), "Null out_ctx pointer");
        return MOKSHA_ERR_INVALID_ARG;
    }
    *out_ctx = nullptr;
    void* mem = moksha::pal::vm_alloc(sizeof(moksha_context));
    if (!mem) {
        std::snprintf(g_tls_last_open_err, sizeof(g_tls_last_open_err), "Host vm_alloc failed for moksha_context");
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }
    auto* ctx = new (mem) moksha_context();
    const moksha_status_t st = ctx->impl.open(gguf_path, cfg);
    if (st != MOKSHA_OK) {
        std::snprintf(g_tls_last_open_err, sizeof(g_tls_last_open_err), "%s", ctx->impl.last_error());
        ctx->~moksha_context();
        moksha::pal::vm_free(mem, sizeof(moksha_context));
        return st;
    }
    g_tls_last_open_err[0] = '\0';
    *out_ctx = ctx;
    ++g_live_contexts;
    return MOKSHA_OK;
}

void moksha_close(moksha_context_t* ctx) {
    if (!ctx) return;
    if (g_live_contexts > 0) --g_live_contexts;
    ctx->~moksha_context();
    moksha::pal::vm_free(ctx, sizeof(moksha_context));
}

uint32_t moksha_vocab_size(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.vocab_size() : 0u;
}

int32_t moksha_bos_token(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.bos_token() : 1;
}

int32_t moksha_eos_token(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.eos_token() : 2;
}

uint32_t moksha_max_context(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.max_seq_len() : 0u;
}

uint32_t moksha_effective_layers(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.effective_layers() : 0u;
}

uint32_t moksha_kv_bytes(const moksha_context_t* ctx) {
    return ctx ? static_cast<uint32_t>(ctx->impl.kv_bytes()) : 0u;
}

// ============================================================================
// moksha_plan_memory — pre-flight StaticArena plan (no arena allocation).
// ============================================================================
moksha_status_t moksha_plan_memory(const char* gguf_path, const moksha_config_t* cfg,
                                   moksha_mem_plan_t* out_plan) {
    if (!gguf_path || !out_plan) return MOKSHA_ERR_INVALID_ARG;
    std::memset(out_plan, 0, sizeof(*out_plan));

    moksha_config_t local;
    if (cfg) {
        local = *cfg;
    } else {
        moksha_default_config(&local);
    }

    moksha::GgufReader gguf;
    const bool eager_mmap = (local.io_regime == MOKSHA_IO_RESIDENT);
    const bool try_direct = (local.io_regime != MOKSHA_IO_RESIDENT);
    if (!gguf.open(gguf_path, eager_mmap, try_direct)) return MOKSHA_ERR_BAD_GGUF;

    moksha::ModelHParams hp{};
    if (!moksha::parse_model_hparams(gguf, &hp)) {
        gguf.close();
        return MOKSHA_ERR_UNSUPPORTED_ARCH;
    }
    moksha::ArenaPlanResult plan{};
    if (!moksha::plan_arena(gguf, hp, local, &plan)) {
        gguf.close();
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }
    gguf.close();

    out_plan->ram_budget_bytes      = plan.resolved_budget;
    out_plan->weights_bytes         = plan.weights_bytes;
    out_plan->kv_cache_bytes        = plan.kv_bytes;
    out_plan->recall_index_bytes    = plan.recall_index_bytes;
    out_plan->resident_weight_bytes = plan.resident_weight_bytes;
    out_plan->streamed_weight_bytes = plan.streamed_weight_bytes;
    out_plan->arena_capacity_bytes  = plan.arena_cap;
    out_plan->peak_budget_bytes     = plan.peak_budget_bytes;
    out_plan->required_bytes        = plan.required_bytes;
    out_plan->max_seq_len           = plan.max_seq_len;
    out_plan->loop_unroll           = plan.loop_unroll;
    out_plan->paged_regime          = plan.paged ? 1u : 0u;
    out_plan->fits                  = plan.fits;
    out_plan->expert_slot_fraction_used = plan.expert_slot_fraction_used;
    out_plan->pingpong_ring_depth       = plan.pingpong_ring_depth;
    out_plan->min_required_bytes        = plan.min_req;
    out_plan->safety_margin_bytes       = plan.safety_margin_bytes;
    out_plan->scratch_bytes             = plan.scratch_bytes;
    out_plan->ring_bytes                = plan.ring_bytes;
    out_plan->slot_stride_bytes         = plan.slot_stride_bytes;
    out_plan->fit_uncertainty_bytes     = plan.fit_uncertainty_bytes;
    return MOKSHA_OK;
}

// ============================================================================
// moksha_suggest_ctx — largest context length that fits the RAM budget.
//   Binary-searches the exact planner; monotone in max_seq_len because the KV
//   cache is linear in context and everything else is context-independent.
// ============================================================================
moksha_status_t moksha_suggest_ctx(const char* gguf_path, const moksha_config_t* cfg,
                                   uint64_t ram_budget_bytes, uint32_t* out_max_seq_len) {
    if (!gguf_path || !out_max_seq_len) return MOKSHA_ERR_INVALID_ARG;
    *out_max_seq_len = 0;

    moksha_config_t local;
    if (cfg) {
        local = *cfg;
    } else {
        moksha_default_config(&local);
    }
    local.ram_budget_bytes = ram_budget_bytes;
    if (local.max_seq_len == 0) local.max_seq_len = 4096u;

    moksha::GgufReader gguf;
    const bool eager_mmap = (local.io_regime == MOKSHA_IO_RESIDENT);
    const bool try_direct = (local.io_regime != MOKSHA_IO_RESIDENT);
    if (!gguf.open(gguf_path, eager_mmap, try_direct)) return MOKSHA_ERR_BAD_GGUF;
    moksha::ModelHParams hp{};
    if (!moksha::parse_model_hparams(gguf, &hp)) {
        gguf.close();
        return MOKSHA_ERR_UNSUPPORTED_ARCH;
    }

    auto fits_at = [&](uint32_t ctx) noexcept -> bool {
        moksha_config_t probe = local;
        probe.max_seq_len = ctx;
        moksha::ArenaPlanResult p{};
        if (!moksha::plan_arena(gguf, hp, probe, &p)) return false;
        if (p.below_floor) return false;
        // `peak_budget_bytes` is derived from ram_budget_bytes, so comparing it to the budget is
        // `x <= x` and answers yes for every context. That is how this function ended up
        // recommending ctx 8444 for a budget at which the engine then refused to open at all.
        // Compare the requirement instead: the KV+scratch floor plus resident weights.
        // Use the same value `--plan` reports and that was validated against the real open path
        // (it matches the working floor to the exact MiB on a dense fixture). Note it is still
        // conservative for MoE, where the planner assumes full expert residency.
        if (ram_budget_bytes == 0) return p.fits;
        return p.required_bytes <= ram_budget_bytes;
    };

    // Smallest viable context first: if even 512 tokens cannot fit, report 0.
    if (!fits_at(512u)) {
        gguf.close();
        return MOKSHA_OK;
    }
    uint32_t lo = 512u;                       // known to fit
    uint32_t hi = local.max_seq_len;          // upper search bound
    if (hi < lo) hi = lo;
    if (fits_at(hi)) {
        *out_max_seq_len = hi;
        gguf.close();
        return MOKSHA_OK;
    }
    while (hi - lo > 256u) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        if (fits_at(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    *out_max_seq_len = lo;
    gguf.close();
    return MOKSHA_OK;
}

int32_t moksha_tokenize(const moksha_context_t* ctx, const char* text, size_t text_len,
                        bool add_bos, int32_t* out_tokens, uint32_t max_tokens) {
    if (!ctx || !text) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.tokenizer().encode(text, text_len, add_bos, out_tokens, max_tokens);
}

bool moksha_add_bos_token(const moksha_context_t* ctx) {
    if (!ctx) return true;
    return ctx->impl.hparams().add_bos_token;
}

int32_t moksha_detokenize_one(const moksha_context_t* ctx, int32_t token_id,
                              char* out_buf, size_t buf_cap) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.tokenizer().decode_one(token_id, out_buf, buf_cap);
}

void moksha_reset_kv(moksha_context_t* ctx) {
    if (ctx) ctx->impl.reset_kv();
}

// ---- multi-sequence decode batching (thin forwarders) ----------------------
bool moksha_batch_supported(const moksha_context_t* ctx) {
    return ctx && ctx->impl.batch_supported();
}
bool moksha_batch_begin(moksha_context_t* ctx, uint32_t width) {
    return ctx && ctx->impl.batch_begin(width);
}
void moksha_batch_end(moksha_context_t* ctx) {
    if (ctx) ctx->impl.batch_end();
}
uint32_t moksha_batch_width(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.batch_width() : 0u;
}
moksha_status_t moksha_batch_prefill_slot(moksha_context_t* ctx, uint32_t slot,
                                          const int32_t* tokens, uint32_t n_tokens,
                                          float* out_logits) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.batch_prefill_slot(slot, tokens, n_tokens, out_logits);
}
uint32_t moksha_batch_decode_step(moksha_context_t* ctx, const int32_t* tokens_per_slot,
                                  float* out_logits) {
    if (!ctx) return 0u;
    return ctx->impl.batch_decode_step(tokens_per_slot, out_logits);
}

moksha_status_t moksha_prefill(moksha_context_t* ctx, const int32_t* tokens, uint32_t n_tokens,
                               float* out_logits) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.prefill(tokens, n_tokens, out_logits);
}

int moksha_has_drafter(const moksha_context_t* ctx) {
    return (ctx && ctx->impl.has_drafter()) ? 1 : 0;
}

moksha_status_t moksha_decode_step(moksha_context_t* ctx, int32_t token_id, float* out_logits) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.decode_step(token_id, out_logits);
}

int32_t moksha_decode_speculative(moksha_context_t* ctx, int32_t input_token,
                                  const moksha_sample_params_t* sp,
                                  int32_t* out_accepted_tokens, uint32_t max_out) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.decode_speculative(input_token, sp, out_accepted_tokens, max_out);
}

int32_t moksha_sample(moksha_context_t* ctx, const float* logits,
                      const moksha_sample_params_t* sp,
                      const int32_t* recent_tokens, uint32_t n_recent) {
    if (!ctx || !logits) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.sample(logits, sp, recent_tokens, n_recent);
}

size_t moksha_export_route_trace(const moksha_context_t* ctx, uint8_t* out_buf, size_t cap) {
    return ctx ? ctx->impl.export_route_trace(out_buf, cap) : 0;
}

size_t moksha_route_digest(const moksha_context_t* ctx, uint8_t out_digest[32]) {
    return ctx ? ctx->impl.route_digest(out_digest) : 0;
}

uint64_t moksha_trim_memory(moksha_context_t* ctx, uint64_t target_free_bytes) {
    return ctx ? ctx->impl.trim_memory(target_free_bytes) : 0ULL;
}

void moksha_get_stats(const moksha_context_t* ctx, moksha_stats_t* out_stats) {
    if (ctx) ctx->impl.get_stats(out_stats);
}

const char* moksha_status_string(moksha_status_t st) {
    switch (st) {
        case MOKSHA_OK:                   return "OK";
        case MOKSHA_ERR_INVALID_ARG:      return "Invalid argument";
        case MOKSHA_ERR_IO:               return "I/O failure";
        case MOKSHA_ERR_BAD_GGUF:         return "Corrupt or incomplete GGUF";
        case MOKSHA_ERR_UNSUPPORTED_ARCH: return "Unsupported model architecture";
        case MOKSHA_ERR_OUT_OF_MEMORY:    return "Out of static arena memory (Gate F0)";
        case MOKSHA_ERR_CONTRACT_FAIL:    return "Contract failure";
        default:                          return "Unknown error";
    }
}

const char* moksha_last_error(const moksha_context_t* ctx) {
    if (ctx) {
        const char* s = ctx->impl.last_error();
        return s ? s : "";
    }
    return g_tls_last_open_err;
}

const char* moksha_open_warnings(const moksha_context_t* ctx) {
    if (!ctx) return "";
    const char* s = ctx->impl.open_warnings();
    return s ? s : "";
}

#define MOKSHA_STR_IMPL(x) #x
#define MOKSHA_STR(x) MOKSHA_STR_IMPL(x)

const char* moksha_version_string(void) {
    return MOKSHA_STR(MOKSHA_VERSION_MAJOR) "."
           MOKSHA_STR(MOKSHA_VERSION_MINOR) "."
           MOKSHA_STR(MOKSHA_VERSION_PATCH);
}


void moksha_early_exit_default(moksha_early_exit_config_t* out) {
    if (!out) return;
    out->mode       = 0;      // off: dynamic depth changes logits, so it is opt-in
    out->min_layers = 0;      // 0 = half the stack, resolved at open
    out->patience   = 2;
    out->threshold  = 0.05f;
}

moksha_status_t moksha_set_early_exit(moksha_context_t* ctx,
                                      const moksha_early_exit_config_t* cfg) {
    if (!ctx || !cfg) return MOKSHA_ERR_INVALID_ARG;
    if (cfg->mode > 1u) return MOKSHA_ERR_UNSUPPORTED_ARCH;
    ctx->impl.ee_apply(*cfg);
    return MOKSHA_OK;
}

uint32_t moksha_early_exit_depth(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.early_exit_depth() : 0u;
}
} // extern "C"
moksha_status_t moksha_kv_autotune_begin(moksha_context_t* ctx, uint32_t steps) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.kv_autotune_begin(steps);
}

uint32_t moksha_kv_calib_layer(moksha_context_t* ctx, uint32_t layer, uint32_t steps,
                               void* user, moksha_kv_step_fn step) {
    if (!ctx) return 0;
    return ctx->impl.kv_calib_size_layer(layer, steps, user, step);
}

uint32_t moksha_kv_calib_apply(moksha_context_t* ctx) {
    if (!ctx) return 0;
    return ctx->impl.kv_calib_apply();
}

uint32_t moksha_kv_head_top_m(const moksha_context_t* ctx, uint32_t layer, uint32_t head) {
    if (!ctx) return 0;
    const uint32_t* b = ctx->impl.kv_calib_budgets();
    if (!b) return 0;
    // Bounds come from the live cache, which already knows the model's shape.
    if (layer >= ctx->impl.kv_debug().hparams().n_layers) return 0;
    if (head >= ctx->impl.kv_debug().hparams().n_heads) return 0;
    return b[static_cast<size_t>(layer) * ctx->impl.kv_debug().hparams().n_heads + head];
}

bool moksha_kv_head_budgets_active(const moksha_context_t* ctx) {
    if (!ctx) return false;
    return ctx->impl.kv_debug().head_top_m_set();
}

moksha_status_t moksha_set_kv_top_m(moksha_context_t* ctx, uint32_t top_m) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    ctx->impl.set_kv_top_m(top_m);
    return MOKSHA_OK;
}

uint32_t moksha_kv_top_m(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.kv_top_m() : 0u;
}

uint32_t moksha_kv_autotune_suggest(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.kv_autotune_suggest() : 0u;
}

float moksha_kv_autotune_near_mass(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.kv_autotune_near_mass() : 0.0f;
}

moksha_kv_autotune_state_t moksha_kv_autotune_state(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.kv_autotune_state() : MOKSHA_KV_AUTOTUNE_OFF;
}
