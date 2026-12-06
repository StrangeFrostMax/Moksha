#ifndef MOKSHA_KV_CACHE_H
#define MOKSHA_KV_CACHE_H

#include "include/moksha.h"
#include "src/core/arena.h"
#include "src/core/threadpool.h"
#include "src/gguf/arch_registry.h"
#include "src/kernels/dispatch.h"
#include "src/kv/kv_fetch.h"
#include "src/kv/turbo_roto_kv.h"

#include <vector>

namespace moksha {

// ============================================================================
// Multi-Resolution Hybrid Context Memory (KvCache)
//   - Lossless FP16 Protected Attention Sinks [0..3] + 16-token Local Window
//     (backed by a 32-slot rollback-safe ring) + SIMD Rotated-Domain Roto4 /
//     Roto3 / Asymmetric Turbo3 (+QJL Key residual) long-range KV storage!
//   - Zero KV / Sketch allocation on Gated DeltaNet recurrent layers; exact
//     sliding-window ring sizing on hybrid SWA layers (Gemma-4, Llama-4 iRoPE)
//   - Compacted GDN S_t + causal conv1d state with transactional rollback
// ============================================================================
class KvCache {
public:
    static constexpr uint32_t kMaxSpecSnapshots = 8;
    static constexpr uint32_t kMaxHeadDim       = 1024;
    static constexpr uint32_t kExactSinkSlots   = 4;
    static constexpr uint32_t kExactLocalWindow = 16;
    static constexpr uint32_t kExactLocalRing   = 32; // >= kExactLocalWindow + kMaxSpecSnapshots -> rollback-safe!
    static constexpr uint32_t kExactSlotsPerLayer = kExactSinkSlots + kExactLocalRing;

    static size_t estimate_arena_bytes(const ModelHParams& hp, uint32_t max_seq_len,
                                       moksha_kv_mode_t mode,
                                       uint32_t exact_seq_slots = 1) noexcept;

    KvCache() noexcept = default;

    bool init(const ModelHParams& hp, uint32_t max_seq_len, moksha_kv_mode_t mode,
              StaticArena& arena, uint32_t sparse_top_m = 0,
              uint32_t exact_seq_slots = 1) noexcept;
    void reset() noexcept;
    // Clamps to KvFetchIndex::kMaxRecallM (1024): a budget above the cap would otherwise be
    // silently truncated deep inside the recall index, so it is normalised once at open time.
    void set_sparse_top_m(uint32_t top_m) noexcept {
        sparse_top_m_ = (top_m > KvFetchIndex::kMaxRecallM) ? KvFetchIndex::kMaxRecallM : top_m;
    }
    uint32_t sparse_top_m() const noexcept { return sparse_top_m_; }

    // ------------------------------------------------------------------
    // Per-head recall budgets (v1.8).
    //
    // `sparse_top_m` is one number for the whole model, but the planner that
    // produces it observes ONE head's attention rows (kv_autotune_arm captures
    // layer 0/head 0). DualBandPlanner::suggest_far_budget is deterministic, so the
    // expensive part -- a real forward pass with capture armed -- can be paid once
    // per head and the resulting budgets kept, instead of discarding everything but
    // head 0's. Heads differ by a large factor in how much non-local mass they carry,
    // so one global number is simultaneously too generous for local heads and too
    // thin for retrieval heads.
    //
    // Budget 0 means "no sparse recall for this head": the head attends densely over
    // its span. That is a deliberate, visible choice rather than a silent default --
    // `set_head_top_m` with 0 is the only way to reach it, and `head_top_m` reports it
    // back. Until any per-head budget is set, every head uses sparse_top_m_.
    // ------------------------------------------------------------------
    static constexpr uint32_t kMaxHeadBudgets = 256;   // n_layers * n_heads is far below this
    // Storage is (budget + 1) so that 0 means "never set" while a real budget of 0
    // ("this head attends densely") stays expressible. Getting this wrong makes unset
    // heads silently dense the moment any other head is sized, which is a wrong answer
    // that looks like a working feature.
    void set_head_top_m(uint32_t layer, uint32_t head, uint32_t top_m) noexcept {
        if (layer >= n_kv_layers_ || head >= hp_.n_heads) return;
        const uint32_t slot = layer * hp_.n_heads + head;
        if (slot >= kMaxHeadBudgets) return;
        const uint32_t clamped = (top_m > KvFetchIndex::kMaxRecallM) ? KvFetchIndex::kMaxRecallM : top_m;
        head_top_m_[slot] = clamped + 1u;
        head_top_m_set_ = true;
    }
    // Effective budget for one head: the per-head value when one was set, else the
    // global one. Callers that care about the difference can test head_top_m_set().
    uint32_t head_top_m(uint32_t layer, uint32_t head) const noexcept {
        if (!head_top_m_set_ || layer >= n_kv_layers_ || head >= hp_.n_heads) return sparse_top_m_;
        const uint32_t slot = layer * hp_.n_heads + head;
        if (slot >= kMaxHeadBudgets) return sparse_top_m_;
        const uint32_t v = head_top_m_[slot];
        return v ? (v - 1u) : sparse_top_m_;
    }
    bool head_top_m_set() const noexcept { return head_top_m_set_; }
    void clear_head_top_m() noexcept { head_top_m_set_ = false; }

    // ------------------------------------------------------------------
    // Attention-mass capture for the DualBandPlanner (v1.7).
    //
    // The planner needs one head's post-softmax distribution per observed query,
    // indexed oldest-to-newest. Capturing from the decode hot loop would be a
    // per-token cost paid by every run including the ones that never calibrate, so
    // the capture is a separate named entry point (`capture_next_head`), armed only
    // during an explicit calibration pass. When disarmed the hook tests one bool
    // and returns; the recomputation below is the same code the hot path already
    // executes, so no divergent arithmetic is introduced.
    //
    // **Capture perturbs.** It rewrites the current position's softmax scratch, and
    // it costs an extra pass over the key ring. Nothing may be captured while a
    // result is in flight: the engine arms it only between decode steps, and
    // Gate P asserts capture is bit-exact for the returned logits.
    // ------------------------------------------------------------------
    void arm_capture(uint32_t layer, uint32_t head) noexcept {
        cap_layer_ = layer; cap_head_ = head; cap_armed_ = true; cap_all_heads_ = false;
    }
    // Same hook, but every head of `layer` is recorded at once (cap_buf_ is
    // [n_heads][max_seq]). Per-head sizing needs one row per HEAD, and arming one head
    // at a time would either need n_heads calibration passes or would size every head
    // from a single head's distribution -- which is the thing being fixed.
    void arm_capture_layer(uint32_t layer) noexcept {
        cap_layer_ = layer; cap_head_ = 0; cap_armed_ = true; cap_all_heads_ = true;
    }
    // Row of `head` from the last layer capture, oldest-to-newest handled by the caller.
    uint32_t capture_take_head(uint32_t head, float* out, uint32_t cap) noexcept {
        if (cap_count_ == 0 || !out || head >= hp_.n_heads) return 0;
        const size_t base = static_cast<size_t>(head) * cap_cap_;
        const uint32_t n = (cap_count_ < cap) ? cap_count_ : cap;
        for (uint32_t i = 0; i < n; ++i) out[i] = cap_buf_[base + i];
        return n;
    }
    void disarm_capture() noexcept { cap_armed_ = false; }
    bool capture_armed() const noexcept { return cap_armed_; }
    uint32_t capture_count() const noexcept { return cap_count_; }
    // Post-softmax distribution of the last captured (layer, head, seq_pos).
    // Valid until the next capture. Returns 0 if nothing was captured.
    uint32_t capture_take(float* out, uint32_t cap) noexcept {
        if (cap_count_ == 0 || !out) return 0;
        const uint32_t n = (cap_count_ < cap) ? cap_count_ : cap;
        for (uint32_t i = 0; i < n; ++i) out[i] = cap_buf_[i];
        return n;
    }
    static constexpr uint32_t kMaxRecall() noexcept { return KvFetchIndex::kMaxRecallM; }

    uint32_t            seq_len() const noexcept { return cur_pos_; }
    uint32_t            max_seq_len() const noexcept { return max_seq_len_; }
    const ModelHParams& hparams() const noexcept { return hp_; }
    moksha_kv_mode_t    mode() const noexcept { return requested_mode_; }
    size_t              footprint_bytes() const noexcept { return kv_bytes_total_; }
    const KvFetchIndex& fetch_index() const noexcept { return fetch_idx_; }

    bool checkpoint_state(uint32_t slot_id) noexcept;
    bool rollback_to(uint32_t target_pos, int32_t restore_gdn_slot = -1) noexcept;

    void store_kv(uint32_t layer, uint32_t seq_pos, const float* k_heads, const float* v_heads) noexcept;

    void attention_decode(uint32_t layer, uint32_t seq_pos, const KernelTable& kernels,
                          ThreadPool& pool, const float* q_heads, float* attn_out) noexcept;

    void gdn_conv1d_silu_inplace(uint32_t layer, float* x_inout, uint32_t conv_channels,
                                 const float* conv_weight, const float* conv_bias) noexcept;

    void gdn_step_and_query(uint32_t layer, const float* q_heads, const float* k_heads,
                            const float* v_heads, const float* alpha_per_head,
                            const float* beta_per_head, float default_decay,
                            const float* z_gate, const float* ssm_norm_f32,
                            bool l2_norm_q, float* attn_out,
                            ThreadPool* pool = nullptr) noexcept;

    // The active slot's cursor must move with cur_pos_, otherwise a prefill would
    // advance the absolute position while leaving the slot cursor behind and the next
    // batched step would attend at the wrong place.
    void advance_pos(uint32_t delta = 1) noexcept {
        cur_pos_ += delta;
        if (slot_ < kMaxSeqSlots) slot_pos_[slot_] = cur_pos_;
    }

    // ========================================================================
    // Multi-sequence multiplexing (slot addressing)
    //
    // Every KV access in this class is already a pure function of (layer, seq_pos)
    // except cur_pos_, which is used in exactly three places below. A "slot" is a
    // disjoint position window inside the existing allocation, so B independent
    // sequences can share one weight pass through the streamed FFN -- which is the
    // single thing that makes dense streaming faster, because the weight read is
    // per-batch rather than per-token.
    //
    // Slot 0 owns the WHOLE original allocation, so single-sequence behaviour is
    // bit-identical to before this existed (same addresses, same ring positions).
    // Slot s > 0 owns one sub-window carved out of it, which means enabling
    // multiplexing costs capacity for slot 0 -- that trade is explicit in
    // slot_capacity() and is the reason this is opt-in rather than automatic.
    // ========================================================================
    static constexpr uint32_t kMaxSeqSlots = 8;

    uint32_t n_seq_slots() const noexcept { return n_slots_; }

    // Positions available to one slot at a given multiplex width. Width 1 returns
    // max_seq_len unchanged.
    uint32_t slot_capacity(uint32_t width) const noexcept {
        if (width == 0) width = 1;
        if (width > kMaxSeqSlots) width = kMaxSeqSlots;
        return max_seq_len_ / width;
    }

    // Re-prefix the per-layer tables so slot `slot` addresses its own window, and
    // point cur_pos_ at that slot's cursor. Note this rewrites ALL per-layer
    // offsets, so every slot must be rewritten before it is used -- the engine
    // does that in select_slot() immediately before touching attention.
    bool select_slot(uint32_t slot, uint32_t width) noexcept {
        if (width == 0) width = 1;
        if (width > kMaxSeqSlots) width = kMaxSeqSlots;
        if (slot >= width) return false;
        // Width must divide the allocation evenly. 24 layers x 4096 positions with
        // width 3 would leave position 4095 addressable by nobody and make the tail of
        // the last layer's ring unreachable, so an uneven split is refused outright.
        if (max_seq_len_ % width != 0) return false;
        const uint32_t sub = max_seq_len_ / width;
        if (sub == 0) return false;

        n_slots_ = width;
        slot_    = slot;
        const uint32_t base = slot * sub;

        // Each slot is a sub-window INSIDE every layer's original block, so the layer
        // stride must stay the NATIVE cap. Accumulating the clamped cap instead makes
        // each layer's base drift past the slot window and land in the next slot's
        // memory -- which is exactly how two batched sequences end up reading each
        // other's keys. Gate G9 diverged before this fix and is bit-exact after it.
        size_t native_off = 0;
        for (uint32_t l = 0; l < n_kv_layers_; ++l) {
            const uint32_t ncap = layer_caps_native_[l];
            if (ncap == 0) {                        // GDN layer: nothing to carve
                layer_pos_offsets_[l] = native_off;
                continue;
            }
            layer_caps_[l]        = (ncap >= max_seq_len_) ? sub : (ncap > sub ? sub : ncap);
            layer_pos_offsets_[l] = native_off + base;
            native_off           += ncap;           // native stride, never the clamped one
        }
        slot_window_end_ = base + sub;
        cur_pos_         = slot_pos_[slot];
        // GDN state is per-sequence and cannot be multiplexed: a Gated DeltaNet
        // recurrent matrix is a running summary of ONE sequence. If any layer is
        // GDN we therefore refuse the slot rather than silently mixing state.
        return n_gdn_layers_ == 0;
    }

    // This slot's own position counter, without the slot base applied.
    uint32_t slot_pos(uint32_t slot) const noexcept {
        return (slot < kMaxSeqSlots) ? slot_pos_[slot] : 0;
    }
    void set_slot_pos(uint32_t slot, uint32_t pos) noexcept {
        if (slot >= kMaxSeqSlots) return;
        slot_pos_[slot] = pos;
        if (slot == slot_) cur_pos_ = pos;
    }

    // Test/debug introspection (Gate G9 slot-isolation and layout checks).
    // One Mamba-2 scan step for a parallel-hybrid layer. Advances the persistent state and
    // writes the SSM branch output; the caller ADDS it to the attention branch output.
    //   h_t = exp(softplus(dt_b[h] + dt_t[h]) * A[h]) * h_{t-1} + dt * x_t (x) B_t
    //   y_t = <h_t, C_t> + D[h] * x_t
    // `xbc` is the fused ssm_in projection output laid out
    //   [ z(d_inner) | x(d_inner) | B(n_group*d_state) | C(n_group*d_state) | dt(n_head) ]
    // exactly as upstream splits it. Returns false if this layer is not a Mamba-2 layer.
    bool mamba2_step(uint32_t layer, const float* xbc, const float* conv_w, const float* conv_b,
                     const float* a, const float* d, const float* norm, const float* dt_bias,
                     float* out) noexcept;

    uint32_t cap_debug(uint32_t l) const noexcept { return (l < n_kv_layers_) ? layer_caps_[l] : 0u; }
    size_t   off_debug(uint32_t l) const noexcept { return (l < n_kv_layers_) ? layer_pos_offsets_[l] : 0u; }
    uint32_t active_slot_debug() const noexcept { return slot_; }
    uint32_t n_layers_debug() const noexcept { return n_kv_layers_; }
    uint32_t native_cap_debug(uint32_t l) const noexcept {
        return (l < n_kv_layers_) ? layer_caps_native_[l] : 0u;
    }


private:
    uint8_t* key_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) noexcept {
        return k_pool_ + ((layer_pos_offsets_[layer] + ring_pos) * hp_.n_kv_heads + kv_head) * k_vec_bytes_;
    }
    const uint8_t* key_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) const noexcept {
        return k_pool_ + ((layer_pos_offsets_[layer] + ring_pos) * hp_.n_kv_heads + kv_head) * k_vec_bytes_;
    }
    uint8_t* val_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) noexcept {
        return v_pool_ + ((layer_pos_offsets_[layer] + ring_pos) * hp_.n_kv_heads + kv_head) * v_vec_bytes_;
    }
    const uint8_t* val_slot_ptr(uint32_t layer, uint32_t ring_pos, uint32_t kv_head) const noexcept {
        return v_pool_ + ((layer_pos_offsets_[layer] + ring_pos) * hp_.n_kv_heads + kv_head) * v_vec_bytes_;
    }

    // Exact FP16 islands (attention sinks [0..3] + the 32-slot local ring) are the
    // region attention reads MOST, so they must be per-sequence: a shared island would
    // let two batched sequences read each other's recent tokens. The island index is
    // therefore (sequence slot, attention layer, island slot), and the allocation is
    // sized for exact_seq_slots_ of them (1 unless batching was requested at open).
    // NOTE: the sequence must be passed in, not read from slot_. store_kv() runs under
    // whatever slot is currently selected, but attention_decode() reads islands for the
    // slot it was called with -- and when slot 1 was prefilled after slot 0 had already
    // decoded, using the active slot_ on BOTH sides overwrote slot 0's islands with
    // slot 1's data. Convention: the seq slot is always an explicit argument.
    size_t exact_island_index(uint32_t seq, uint32_t attn_idx, uint32_t slot) const noexcept {
        return (static_cast<size_t>(seq) * n_attn_layers_ + attn_idx) * kExactSlotsPerLayer + slot;
    }
    // Writable accessors act on the ACTIVE sequence slot (used by store_kv).
    uint16_t* exact_k_ptr(uint32_t attn_idx, uint32_t slot, uint32_t kv_head) noexcept {
        return exact_k_fp16_ +
               (exact_island_index(slot_, attn_idx, slot) * hp_.n_kv_heads + kv_head) * hp_.head_dim;
    }
    uint16_t* exact_v_ptr(uint32_t attn_idx, uint32_t slot, uint32_t kv_head) noexcept {
        const uint32_t vd = hp_.eff_v_head_dim();
        return exact_v_fp16_ +
               (exact_island_index(slot_, attn_idx, slot) * hp_.n_kv_heads + kv_head) * vd;
    }
    // Read-only accessors take the sequence explicitly (used by attention_decode, which
    // is handed a seq_pos but must know WHOSE sequence it is).
    const uint16_t* exact_k_ptr_seq(uint32_t seq, uint32_t attn_idx, uint32_t slot,
                                    uint32_t kv_head) const noexcept {
        return exact_k_fp16_ +
               (exact_island_index(seq, attn_idx, slot) * hp_.n_kv_heads + kv_head) * hp_.head_dim;
    }
    const uint16_t* exact_v_ptr_seq(uint32_t seq, uint32_t attn_idx, uint32_t slot,
                                    uint32_t kv_head) const noexcept {
        const uint32_t vd = hp_.eff_v_head_dim();
        return exact_v_fp16_ +
               (exact_island_index(seq, attn_idx, slot) * hp_.n_kv_heads + kv_head) * vd;
    }
    /// Which sequence slot does this engine-level seq_pos belong to, and where inside it?
    /// Sequence slot that owns the sequence whose position is `seq_pos`. Positions are
    /// per-sequence and every in-flight attention call belongs to the SELECTED slot, so
    /// this is simply the active slot; it is kept as a named accessor because the island
    /// readers need to say WHOSE islands they are touching.
    uint32_t slot_base_of(uint32_t /*seq_pos*/) const noexcept { return 0u; }
    uint32_t pos_slot_of(uint32_t /*seq_pos*/) const noexcept { return slot_; }

    ModelHParams     hp_{};
    moksha_kv_mode_t requested_mode_    = MOKSHA_KV_ROTO4;
    moksha_kv_mode_t k_mode_            = MOKSHA_KV_ROTO4;
    moksha_kv_mode_t v_mode_            = MOKSHA_KV_ROTO4;
    bool             use_exact_islands_ = false;
    uint32_t         n_kv_layers_       = 0;
    uint32_t         n_m2_layers_       = 0; // layers carrying a Mamba-2 scan (parallel hybrid)
    uint32_t         n_attn_layers_     = 0;
    uint32_t         n_gdn_layers_      = 0;
    uint32_t         max_seq_len_       = 0;
    uint32_t         cur_pos_           = 0;
    // Multiplexing state. Defaults describe the single-sequence case exactly.
    uint32_t         n_slots_            = 1;
    uint32_t         exact_seq_slots_    = 1;   // islands reserved at init
    uint32_t         slot_               = 0;
    uint32_t         slot_window_end_    = 0;
    uint32_t         slot_pos_[kMaxSeqSlots]{};   // per-slot cursor, base-relative
    // Address base of the CURRENTLY SELECTED slot's window inside each layer's block.
    //
    // This is an ADDRESSING quantity and nothing else. Positions (cur_pos_, seq_pos,
    // the position handed to RoPE) are per-sequence and must never have this added:
    // doing so rotated slot 1's queries and keys by its window base (2048 radians worth
    // of RoPE phase) while its KV sat at ring index 0, so its prefill was self-consistent
    // but wrong -- slot-0 logits were bit-exact and slot-1 logits were off by ~0.9.
    uint32_t         slot_base_() const noexcept {
        if (n_slots_ <= 1) return 0;
        return slot_ * (max_seq_len_ / n_slots_);
    }
    uint32_t         sparse_top_m_      = 0;
    uint32_t         head_top_m_[kMaxHeadBudgets]{};
    bool             head_top_m_set_    = false;
    // Calibration capture (see arm_capture). Allocated once at init.
    float*           cap_buf_           = nullptr;
    uint32_t         cap_cap_           = 0;
    uint32_t         cap_row_           = 0;   // cap_buf_ stride: cap_cap_ (single) or per-head row
    uint32_t         cap_count_         = 0;
    bool             cap_armed_         = false;
    uint32_t         cap_layer_         = 0;
    uint32_t         cap_head_          = 0;
    bool             cap_all_heads_     = false;
    size_t           k_vec_bytes_       = 0;
    size_t           v_vec_bytes_       = 0;
    size_t           total_pos_slots_   = 0;
    size_t           kv_bytes_total_    = 0;

    uint32_t*        layer_caps_        = nullptr; // intrinsic cap (not slot-rebased)
    uint32_t*        layer_caps_native_ = nullptr; // immutable copy used by select_slot() // 0 for GDN, swa_win for SWA, max_seq_len for Global/NextN
    size_t*          layer_pos_offsets_ = nullptr; // Prefix sum of layer_caps_
    int32_t*         attn_layer_slot_   = nullptr; // Compacted index [0..n_attn_layers_-1] or -1
    int32_t*         gdn_layer_slot_    = nullptr; // Compacted index [0..n_gdn_layers_-1] or -1
    int32_t*         mamba2_layer_slot_ = nullptr; // Compacted index for ATTN_AND_MAMBA2 layers or -1

    // Mamba-2 selective-scan state, separate from the GDN matrices above. Layout per slot:
    //   [0, ssm_floats)                     S  = {d_state, d_inner}      row-major [i1][i]
    //   [ssm_floats, ssm_floats + conv_fl)  conv ring = {d_conv-1, conv_dim} [t][ch]
    //   [.., + x_fl)                        last xBC (post-conv, pre-silu) for the ring
    float*           mamba2_state_      = nullptr;
    size_t           mamba2_ssm_floats_ = 0; // d_state * d_inner
    size_t           mamba2_conv_floats_ = 0;
    size_t           mamba2_x_floats_   = 0;
    size_t           mamba2_tot_floats_ = 0;
    uint32_t         mamba2_conv_dim_   = 0;
    std::vector<float> scratch_m2_;         // conv output, grown on first use

    uint8_t*         k_pool_            = nullptr;
    uint8_t*         v_pool_            = nullptr;
    uint16_t*        exact_k_fp16_      = nullptr; // Exact FP16 Sinks [0..3] + Local Ring [4..35]
    uint16_t*        exact_v_fp16_      = nullptr;

    // Compacted Gated DeltaNet recurrent matrix S_t + causal conv1d ring + speculative snapshots
    float*           gdn_state_         = nullptr;
    float*           gdn_snapshots_     = nullptr;
    size_t           gdn_mat_floats_    = 0;
    size_t           gdn_conv_floats_   = 0;
    size_t           gdn_tot_floats_    = 0;
    uint32_t         conv_max_ch_       = 0;
    uint32_t         snap_pos_[kMaxSpecSnapshots]{};

    KvFetchIndex     fetch_idx_;
};

} // namespace moksha

#endif // MOKSHA_KV_CACHE_H
