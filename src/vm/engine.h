#ifndef MOKSHA_VM_ENGINE_H
#define MOKSHA_VM_ENGINE_H

#include <vector>
#include <cstdint>
#include "include/moksha.h"
#include "src/ard/ard_directory.h"
#include "src/core/arena.h"
#include "src/core/telemetry.h"
#include "src/core/threadpool.h"
#include "src/core/topology.h"
#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"
#include "src/kernels/vulkan/vk_loader.h"
#include "src/kv/dual_band.h"
#include "src/kv/kv_cache.h"
#include "src/moe/dense_pingpong_store.h"
#include "src/moe/embed_stream.h"
#include "src/moe/expert_index.h"
#include "src/moe/logical_cache.h"
#include "src/moe/moe_exec.h"
#include "src/moe/physical_store.h"
#include "src/moe/predictor.h"
#include "src/tokenizer/sampler.h"
#include "src/tokenizer/tokenizer.h"
#include "src/vm/bytecode.h"
#include "src/vm/drafter_capture.h"

namespace moksha {

class MokshaEngine {
public:
    // ----- RAM-Spine Secant slot geometry (shared with plan_arena) ---------------
    // Upper bound on depth passes; also the extent of the secant head/count tables.
    static constexpr uint32_t kMaxLoopPasses = 32;
    static constexpr uint32_t kSecantRank    = 4;
    static constexpr uint32_t kInvalidSecantSlot = 0xFFFFFFFFu;
    // Total secant slots: one kSecantRank ring per (pass, layer) that can ACTUALLY be
    // reached. plan_arena() and open() MUST use this same formula -- they previously
    // drifted, and that drift is what turned into a 120 MiB loop_count>1 overrun.
    //
    // Sizing by `passes` rather than kMaxLoopPasses matters: the overwhelming majority
    // of runs do not loop, and for those (passes == 1) this is exactly the old
    // n_layers * kSecantRank footprint. Only looped models pay for the extra depth.
    static constexpr size_t secant_slots_for(uint32_t n_layers, uint32_t passes) noexcept {
        const uint32_t p = (passes == 0u) ? 1u : (passes > kMaxLoopPasses ? kMaxLoopPasses : passes);
        return static_cast<size_t>(n_layers) * p * kSecantRank;
    }
    // True when the kSecantRank slots starting at `slot_key * kSecantRank` all fit.
    // This is the ONLY acceptable relationship between the key space and the
    // allocation, so it is expressed once and asserted by Gate H7d.
    static constexpr bool secant_ring_in_bounds(uint32_t slot_key, size_t cap_slots) noexcept {
        return slot_key != kInvalidSecantSlot &&
               (static_cast<size_t>(slot_key) + 1u) * kSecantRank <= cap_slots;
    }
    // Test hooks: Gate H7d must drive the REAL secant_slot(), not a re-derivation of
    // it -- a gate that checks the sizer while the key function is wrong passes the
    // broken build, which is exactly how the original bug survived.
    void     set_test_hparams_for_gate(const ModelHParams& hp, uint32_t) noexcept { hp_ = hp; }
    uint32_t secant_slot_for_gate(uint32_t layer, uint32_t pass) const noexcept {
        return secant_slot(layer, pass);
    }
    MokshaEngine() noexcept = default;
    ~MokshaEngine() noexcept { close(); }

    MokshaEngine(const MokshaEngine&) = delete;
    MokshaEngine& operator=(const MokshaEngine&) = delete;

    moksha_status_t open(const char* gguf_path, const moksha_config_t* cfg) noexcept;
    void            close() noexcept;

    moksha_status_t prefill(const int32_t* tokens, uint32_t n_tokens, float* out_logits) noexcept;
    moksha_status_t decode_step(int32_t token_id, float* out_logits) noexcept;

    // ========================================================================
    // Multi-sequence decode batching -- the one structural win for dense streaming.
    //
    // A streamed FFN is read once per layer per BATCH, so B independent sequences
    // riding in one pass divide the weight traffic by B. That is not speculation
    // (which only pays when a draft is accepted); the yield is B by construction.
    //
    // Requires KV slot multiplexing, which costs context: each slot gets
    // max_seq_len / B positions, because the sequences must stay disjoint inside one
    // allocation. Disabled automatically on hybrid GDN models (a recurrent state
    // summarises one sequence and cannot be multiplexed).
    // ========================================================================
    static constexpr uint32_t kMaxBatchSeqs = 4;
    static_assert(kMaxBatchSeqs <= kMoeMaxBatchSeqs,
                  "engine batch width must not exceed the MoE module's scratch ceiling");

    bool batch_supported() const noexcept;              // no GDN layers, KV multiplexable

    // True when this model carries a real drafter (NextN block or a linear MTP head),
    // i.e. when decode_speculative() can beat decode_step() rather than merely adding
    // verify overhead. The n-gram path is not counted: it is content-dependent and
    // costs nothing when it does not fire, so it never justifies disabling speculation.
    // Callers that must not pay a tax on drafter-less models should gate on this.
    bool has_drafter() const noexcept;
    bool batch_begin(uint32_t width) noexcept;          // width in [2, kMaxBatchSeqs]
    void batch_end() noexcept;                          // restore single-sequence addressing
    uint32_t batch_width() const noexcept { return batch_width_; }
    // One batched step: each slot consumes its own token at its own position, and the
    // logits land in out_logits[slot * n_vocab]. Returns the number of slots advanced.
    uint32_t batch_decode_step(const int32_t* tokens_per_slot, float* out_logits) noexcept;
    // Prefill one slot to a prompt before it joins a batch. Called with batch_begin()
    // already in effect, so the kernel sees a normal single-sequence prefill.
    moksha_status_t batch_prefill_slot(uint32_t slot, const int32_t* tokens, uint32_t n,
                                       float* out_logits) noexcept;
    uint32_t batch_slot_pos(uint32_t slot) const noexcept { return kv_.slot_pos(slot); }
    int32_t         decode_speculative(int32_t input_token, const moksha_sample_params_t* sp,
                                       int32_t* out_accepted_tokens, uint32_t max_out) noexcept;
    int32_t         sample(const float* logits, const moksha_sample_params_t* sp,
                           const int32_t* recent_tokens, uint32_t n_recent) noexcept;

    uint32_t        max_seq_len() const noexcept { return kv_.max_seq_len(); }
    uint32_t        effective_layers() const noexcept {
        return loop_unroll_ ? loop_unroll_ : (loop_count_ * loop_span_);
    }
    size_t          kv_bytes() const noexcept { return kv_.footprint_bytes(); }

    size_t          export_route_trace(uint8_t* out_buf, size_t cap) const noexcept;
    size_t          route_digest(uint8_t out_digest[32]) const noexcept;
    uint64_t        trim_memory(uint64_t target_free_bytes) noexcept;
    void            reset_kv() noexcept;
    void            get_stats(moksha_stats_t* out_stats) const noexcept;

    // Dynamic depth / early exit. See include/moksha.h for the contract.
    void             ee_apply(const moksha_early_exit_config_t& c) noexcept;
    void             ee_reset_step() noexcept;
    // Start of a token: clears the per-step state and seeds the residual diff.
    void             begin_ee_step(bool is_decode) noexcept;
    // Decides, at the LAYER_ATTN_BLOCK boundary, whether this layer is skipped. Advances the
    // per-step layer counter as a side effect, so it must be called exactly once per
    // attention block, in program order.
    bool             gate_skips_layer(const BytecodeInst& inst, uint32_t seq_pos,
                                      bool is_decode) noexcept;
    // Pure criterion: `layers_done` layers have fully completed out of `total_layers`.
    bool             ee_should_exit(uint32_t layers_done, uint32_t total_layers) noexcept;
    uint32_t         early_exit_depth() const noexcept { return ee_layers_ran_; }

    // Adaptive KV recall budget. See include/moksha.h for the contract.
    moksha_status_t kv_autotune_begin(uint32_t steps) noexcept;
    void            kv_autotune_arm() noexcept;      // before the forward pass
    void            kv_autotune_collect() noexcept;  // after it
    uint32_t        kv_autotune_suggest() const noexcept { return kv_autotune_.suggest; }
    float           kv_autotune_near_mass() const noexcept { return kv_autotune_.near_mass; }
    moksha_kv_autotune_state_t kv_autotune_state() const noexcept { return kv_autotune_.state; }
    void            set_kv_top_m(uint32_t top_m) noexcept { kv_.set_sparse_top_m(top_m); }
    uint32_t        kv_top_m() const noexcept { return kv_.sparse_top_m(); }

    // Per-head sweep (v1.8). One calibration window per (layer, head), re-running the
    // caller's decode step each time, then writing that head's own budget. This is the
    // difference between "measure one head and extrapolate" and "measure the head you
    // are about to size": the planner is a pure estimator, so paying the forward pass per
    // head is the only way to get a per-head answer that was actually observed.
    moksha_status_t kv_calib_head_begin(uint32_t layer, uint32_t head) noexcept;
    // Run `steps` decode steps with `layer` armed, size every head of that layer from
    // its own captured row, and store the results (unapplied). Returns heads sized.
    uint32_t        kv_calib_size_layer(uint32_t layer, uint32_t steps,
                                        void* user, moksha_kv_step_fn step) noexcept;
    void            kv_calib_end() noexcept;
    // Publish the measured per-head budgets into the live cache. Separate from sizing
    // on purpose: this is the call that changes logits, so it is never implicit.
    uint32_t        kv_calib_apply() noexcept;
    const uint32_t* kv_calib_budgets() const noexcept { return head_budget_; }
    uint32_t        kv_calib_heads_done() const noexcept { return head_sweep_.done; }
    uint32_t        kv_calib_heads_sized() const noexcept { return head_sweep_.sized; }
    uint32_t        preview_draft_tokens(int32_t cur_token, uint32_t max_k, int32_t* out_draft) noexcept {
        return draft_tokens(cur_token, max_k, out_draft);
    }

    uint32_t            vocab_size() const noexcept { return hp_.n_vocab; }
    int32_t             bos_token() const noexcept { return tokenizer_.bos_id(); }
    int32_t             eos_token() const noexcept { return tokenizer_.eos_id(); }
    const Tokenizer&    tokenizer() const noexcept { return tokenizer_; }
    const ModelHParams& hparams() const noexcept { return hp_; }

    // ----- PANEL TOUCH TRACE (measurement only) --------------------------------
    // A sidecar cache is only worth building if panel touches repeat across tokens.
    // Rather than guess, the engine records which 256-row FFN panels it actually ran
    // and tools/moksha_locality_probe.cpp replays that trace offline against cache
    // policies. Recording costs three stores per layer when disabled.
    // Layout: 1 byte per (token, layer, panel), value 1 = panel computed, 0 = skipped.
    void trace_begin(uint32_t tokens, uint32_t layers, uint32_t panels) noexcept {
        trace_n_ = 0;
        trace_tokens_ = tokens;
        trace_layers_ = layers;
        trace_panels_ = panels;
        trace_buf_.assign(static_cast<size_t>(tokens) * layers * panels, 0);
        trace_on_ = true;
    }
    void trace_end() noexcept { trace_on_ = false; }
    uint32_t trace_tokens() const noexcept { return trace_n_ < trace_tokens_ ? trace_n_ : trace_tokens_; }
    // Returns nullptr when tracing was never started or the token index is out of range.
    const uint8_t* trace_row(uint32_t token) const noexcept {
        if (!trace_on_ && trace_buf_.empty()) return nullptr;
        if (token >= trace_n_) return nullptr;
        return trace_buf_.data() + static_cast<size_t>(token) * trace_layers_ * trace_panels_;
    }
    void trace_record(uint32_t layer, uint32_t panel, bool computed) noexcept {
        if (!trace_on_ || layer >= trace_layers_ || panel >= trace_panels_) return;
        trace_buf_[static_cast<size_t>(trace_n_) * trace_layers_ * trace_panels_ +
                   static_cast<size_t>(layer) * trace_panels_ + panel] = computed ? 1u : 0u;
    }
    void trace_token_done() noexcept {
        if (trace_on_ && trace_n_ < trace_tokens_) ++trace_n_;
    }
    const char*         last_error() const noexcept { return last_err_; }
    const char*         open_warnings() const noexcept { return open_warn_; }

private:
    void        lookup_token_embd(const TensorBinding& emb, bool had_inv, int32_t token,
                                  float* dst) noexcept;
    const float* prepare_act_for_weights(const float* x_in, uint32_t k, bool hadamard_fwd,
                                         bool gdn_v_grouped, bool need_q8k, bool need_q80,
                                         uint64_t* out_zero_words = nullptr) noexcept;

    void parallel_gemv(const TensorBinding& w, const float* x_f32, const block_q8_K* x_q8k,
                       const block_q8_0* x_q80, float* y_out,
                       const uint64_t* exact_zero_words = nullptr) noexcept;
    void parallel_gemv_qkv(const TensorBinding& wq, float* yq,
                           const TensorBinding& wk, float* yk,
                           const TensorBinding& wv, float* yv,
                           const float* x_f32, const block_q8_K* x_q8k,
                           const block_q8_0* x_q80) noexcept;
    void parallel_fused_gate_up(const TensorBinding& w_gate, const TensorBinding& w_up,
                                ActKind act, const float* x_f32, const block_q8_K* x_q8k,
                                const block_q8_0* x_q80, float* y_mid) noexcept;

    void parallel_gemm(const TensorBinding& w, const float* X_f32, uint32_t x_stride,
                       const block_q8_K* X_q8k, const block_q8_0* X_q80,
                       float* Y_out, uint32_t y_stride, uint32_t B,
                       const uint64_t* zero_masks = nullptr) noexcept;
    void parallel_gemm_qkv(const TensorBinding& wq, float* Yq, uint32_t yq_stride,
                           const TensorBinding& wk, float* Yk, uint32_t yk_stride,
                           const TensorBinding& wv, float* Yv, uint32_t yv_stride,
                           const float* X_f32, uint32_t x_stride,
                           const block_q8_K* X_q8k, const block_q8_0* X_q80, uint32_t B) noexcept;
    void parallel_gemm_gate_up(const TensorBinding& w_gate, const TensorBinding& w_up,
                               ActKind act, const float* X_f32, uint32_t x_stride,
                               const block_q8_K* X_q8k, const block_q8_0* X_q80,
                               float* Y_gate_out, float* Y_up_tmp, uint32_t ff_stride,
                               uint32_t B) noexcept;

    void execute_layer_attention(const LayerBindings& lb, uint32_t seq_pos,
                                 const float* h_in, float* proj_out) noexcept;
    // Shared body of the attention layer, parameterised by how far it runs. `read_out ==
    // false` stops after the KV store (see execute_layer_qkv_only).
    bool execute_layer_attention_impl(const LayerBindings& lb, uint32_t seq_pos,
                                      const float* h_in, float* proj_out, bool read_out) noexcept;
    // Projection half only: computes Q/K/V and, for an attention layer, writes this token's
    // KV row -- but performs no attention read-out and no output projection. Used by the
    // dynamic-depth gate to keep the KV of skipped layers complete. Returns false for a GDN
    // layer, whose projection and recurrence cannot be separated (see the gate), in which
    // case nothing was written and the caller must run the layer in full.
    bool execute_layer_qkv_only(const LayerBindings& lb, uint32_t seq_pos,
                                const float* h_in) noexcept;

    void execute_dense_ffn(uint32_t layer, uint32_t seq_pos, bool is_prefill,
                           const LayerBindings& lb, const float* x_norm,
                           float h_mid_l2, float* ffn_out) noexcept;

    void execute_shared_expert(uint32_t layer, uint32_t seq_pos, bool is_prefill,
                               const LayerBindings& lb, const float* x_norm,
                               float h_mid_l2, float* accum_h) noexcept;

    // ------------------------------------------------------------------------
    // Batched MoE / shared-expert execution (kMaxBatchSeqs slots).
    //
    // The single-sequence MoE path exists for one token at a time and shares one
    // MoeWorkspace, which is indexed by top-k only. Running it per slot inside a batch
    // would alias that scratch whenever a slot index reaches top_k, so the batch needs
    // its own slot-indexed workspace and its own per-slot entry points.
    //
    // These are deliberately separate from the single-sequence routines: the existing
    // fast path is untouched, and a batch can only ever reach these.
    // ------------------------------------------------------------------------
    bool     batch_moe_workspace_ready(uint32_t width) noexcept;
    // Acquire every slot's experts for `layer` in one pass (so a shared expert costs
    // one read, not W), then run each slot's expert math against the shared scratch.
    void     execute_moe_ffn_batch(uint32_t layer, uint32_t width, const float* const* x_norm,
                                   float* const* y_accum) noexcept;
    void     execute_shared_expert_batch(uint32_t layer, uint32_t width,
                                         const float* const* x_norm,
                                         float* const* y_accum) noexcept;

    void forward_nextn_step(const float* h_trunk_pre_norm, int32_t next_tok,
                            uint32_t nextn_pos, float* out_h_mtp, float* out_logits) noexcept;

    void run_prefill_chunk_batched(const int32_t* chunk_tokens, uint32_t B,
                                   uint32_t base_pos) noexcept;

    // `h_cur_state` must be h_attn + shared_out: the routed gate at layer l+1 is applied to
    // that sum, so the call sites sit AFTER execute_shared_expert(), not after attention.
    void issue_fate_lookahead(uint32_t cur_layer, const float* h_cur_state,
                              bool freeze_l) noexcept;

    void forward_single_token_internal(int32_t token, uint32_t seq_pos,
                                       bool policy_votes, float* out_logits) noexcept;

    // Batched Layer-Major forward pass for (K+1)-token speculative verification:
    // amortizes MoE expert disk loads to <= 1 read per expert across all B verify tokens!
    void forward_verify_batch_internal(const int32_t* tokens, uint32_t B,
                                       uint32_t base_pos) noexcept;

    void     record_token_history(int32_t tok) noexcept;
    void     record_route_trace(const SelectedExpert* sel, uint32_t k) noexcept;
    void     update_dense_secant(uint32_t layer, uint32_t pass, const float* x_norm,
                                 const float* ffn_out) noexcept;
    void     eval_dense_secant(uint32_t layer, uint32_t pass, const float* x_norm,
                               float* out_ffn) const noexcept;
    // Secant slots are keyed on (loop pass, physical layer) so looped stacks keep a
    // distinct surrogate per depth pass. Returns kInvalidSecantSlot past the budget.
    //
    // CRITICAL: the key space is sized by the ACTUAL model depth, not by
    // kMaxLayers. Keying on kMaxLayers (256) while allocating n_layers * kSecantRank
    // slots meant pass p>0 wrote up to p*256*4*d floats past a 16 KiB array --
    // measured 120 MiB of overrun at loop_count=32, landing on live scratch because
    // StaticArena is a single mapping (so neither ASan nor the gates saw it).
    uint32_t secant_slot(uint32_t layer, uint32_t pass) const noexcept {
        const uint32_t n_layers = hp_.n_layers;
        if (n_layers == 0 || n_layers > DensePingPongStore::kMaxLayers) {
            return kInvalidSecantSlot;
        }
        if (layer >= n_layers || pass >= kMaxLoopPasses) return kInvalidSecantSlot;
        // Dense key space: consecutive per layer, so the extent is exactly
        // n_layers * passes slots with no holes to overflow into.
        return pass * n_layers + layer;
    }
    void     ensure_lm_shortlist_ready() noexcept;
    int32_t  draft_lm_shortlist_argmax(const float* x_norm) noexcept;
    uint32_t draft_ram_spine_tokens(int32_t cur_token, uint32_t max_k, int32_t* out_draft) noexcept;
    uint32_t draft_tokens(int32_t cur_token, uint32_t max_k, int32_t* out_draft) noexcept;

    // (E) Resident substitution: compute every expert's functional signature and hand
    // the per-layer tables to the expert policy. Called once from open(), before
    // freeze(). Returns false (leaving substitution disabled) if they cannot be built.
    bool build_expert_signatures() noexcept;

    moksha_config_t   cfg_{};
    CpuFeatures       cpu_{};
    KernelTable       kernels_{};

    // RMSNorm entry points for this model. See the comment above plan_arena() in
    // engine.cpp for why these are chosen explicitly rather than inferred.
    using RmsNormPtr = void (*)(float*, const float*, const float*, size_t, float) noexcept;
    RmsNormPtr block_norm_fn() const noexcept {
        return (hp_.zero_centered_rmsnorm && hp_.zcr_apply_block_norm)
                   ? (kernels_.rmsnorm_zc ? kernels_.rmsnorm_zc : kernels_.rmsnorm)
                   : kernels_.rmsnorm;
    }
    RmsNormPtr qk_norm_fn() const noexcept {
        return (hp_.zero_centered_rmsnorm && hp_.zcr_apply_qk_norm)
                   ? (kernels_.rmsnorm_zc ? kernels_.rmsnorm_zc : kernels_.rmsnorm)
                   : kernels_.rmsnorm;
    }
    GgufReader        gguf_;
    ModelHParams      hp_{};
    Tokenizer         tokenizer_;
    VulkanUmaContext  vk_ctx_{};
    TelemetryLogger   tlog_;

    StaticArena       arena_;
    ThreadPool        pool_;
    ModelBindings     bindings_{};

    ExpertIndex        expert_idx_;
    LogicalCache       logical_cache_;
    PhysicalStore      physical_store_;
    DensePingPongStore dense_store_;
    MoeWorkspace       moe_ws_{};
    // Slot-indexed MoE scratch for batch_decode_step(): [kMaxBatchSeqs * n_ff_exp] and
    // [kMaxBatchSeqs * d_model]. Allocated only when a batch actually needs it.
    struct BatchMoeWs {
        float*      mid     = nullptr; // [W * topk * n_ff_exp]  gate/up product
        float*      down    = nullptr; // [W * topk * d_model]   down projection
        block_q8_K* x_q8k   = nullptr; // [W * d_stride]         quantized input per slot
        block_q8_0* x_q80   = nullptr; // [W * d_stride]
        block_q8_K* mid_q8k = nullptr; // [W * topk * q8k_stride]
        block_q8_0* mid_q80 = nullptr; // [W * topk * q80_stride]
        uint32_t    width   = 0;       // width the pointers were sized for
        uint32_t    n_ff_exp = 0;
        uint32_t    d_model  = 0;
        uint32_t    topk     = 0;
    } batch_moe_ws_{};
    // Scalar Hadamard scratch for batched MoE input rotation: [kMaxBatchSeqs * d_model].
    float* batch_had_  = nullptr;
    // Per-slot RMSNorm output for batched MoE: [kMaxBatchSeqs * d_model]. The single-
    // sequence path has one h_norm_; a batch needs one per slot or slots overwrite
    // each other's normalized input.
    float* h_norm_batch_ = nullptr;

    KvCache           kv_;
    // Adaptive KV recall budget (v1.7). The planner is a pure offline estimator; the
    // engine owns one and runs it only inside an explicit calibration window.
    // Sequence-transition expert prediction (MoE-Infinity). Off unless
    // cfg.expert_transition_pred is set; allocated at open when it is.
    TransitionPredictor transition_pred_;
    bool                transition_pred_on_ = false;
    uint32_t            transition_topk_    = 4;
    uint64_t            transition_preds_   = 0;   // predictions issued (diagnostic)
    uint64_t            transition_hits_    = 0;   // predicted experts that were selected

    DualBandPlanner   band_planner_;
    struct KvAutotune {
        uint32_t steps_left = 0;      // decode steps still to observe; 0 = not running
        uint32_t suggest    = 0;      // last sizing decision (0 = none yet)
        uint32_t observed   = 0;      // queries fed to the planner this pass
        float    near_mass  = 0.0f;   // fraction of mass in the near band (diagnostic)
        moksha_kv_autotune_state_t state = MOKSHA_KV_AUTOTUNE_OFF;
    } kv_autotune_;
    bool              band_planner_ready_ = false;

    // Dynamic depth / early exit (v1.8). See include/moksha.h for the contract.
    moksha_early_exit_config_t ee_cfg_{};
    bool              ee_enabled_     = false;
    uint32_t          ee_layers_ran_  = 0;   // layers executed on the last step
    uint32_t          ee_converged_   = 0;   // consecutive "converged" layers so far
    float*            ee_prev_h_      = nullptr;  // previous layer's residual, for the diff
    // Index of the FIRST layer the gate skips on this token (UINT32_MAX = none). Once set,
    // the walk keeps visiting the remaining layers but runs only their KV-writing half, so
    // every (layer, pos) KV row a later token can attend over is written exactly once. See
    // the long comment at the gate in forward_single_token_internal for why that is
    // mandatory rather than an optimisation.
    uint32_t          ee_skip_from_   = ~0u;
    uint32_t          ee_layer_pos_   = 0;   // layers fully completed on this token so far
    bool              ee_step_is_decode_ = false;  // this walk is a decode, not prefill/replay
    // Scratch for draining the capture buffer. Arena-allocated at open so the
    // calibration path performs NO heap allocation after freeze() -- the engine's
    // core invariant. An earlier version used `static thread_local std::vector`, which
    // both allocated post-freeze and, being static, would have been shared by every
    // open context on that thread.
    float*            kv_autotune_scratch_ = nullptr;
    // Sweep state. `budgets` is [n_layers * n_heads]; it exists so each head is sized in
    // isolation (one fresh planner per head, not a shared accumulator that would blur
    // every head into one histogram).
    struct HeadSweep {
        uint32_t layer    = 0;
        uint32_t head     = 0;
        uint32_t done     = 0;
        uint32_t sized    = 0;
        uint32_t near_w   = 0;
        uint32_t budget   = 0;
        float    near_mass = 0.0f;
    } head_sweep_;
    uint32_t*         head_budget_ = nullptr;   // [n_layers * n_heads], from the sweep

public:
    /// Read-only view of the KV cache for tests (Gate G9 slot isolation/layout).
    const KvCache& kv_debug() const noexcept { return kv_; }
private:
    ArdController     ard_;
    std::vector<uint8_t> trace_buf_{};
    uint32_t          trace_n_ = 0, trace_tokens_ = 0, trace_layers_ = 0, trace_panels_ = 0;
    bool              trace_on_ = false;
    DrafterCapture    drafter_cap_;
    moksha_stats_t    stats_{};

    // Static arena scratch buffers (zero hot-path heap allocs!)
    float*            h_cur_        = nullptr;
    float*            h_pre_norm_   = nullptr;
    float*            h_norm_       = nullptr;
    float*            had_buf_      = nullptr;
    float*            nextn_cat_    = nullptr;
    float*            nextn_h_      = nullptr;
    float*            qg_buf_       = nullptr;
    float*            q_buf_        = nullptr;
    float*            k_buf_        = nullptr;
    float*            v_buf_        = nullptr;
    float*            z_gate_buf_   = nullptr;
    float*            mla_latent_   = nullptr;
    float*            mla_kv_up_    = nullptr;
    float*            gdn_conv_buf_ = nullptr;
    float*            attn_out_     = nullptr;
    float*            m2_buf_       = nullptr; // fused ssm_in projection + scan output
    float*            m2_out_       = nullptr; // ssm_out read-out, summed with attn_out_
    float*            proj_out_     = nullptr;
    float*            ffn_gate_     = nullptr;
    float*            ffn_up_       = nullptr;
    float*            ffn_out_      = nullptr;
    float*            router_lgt_   = nullptr;
    float*            logits_buf_   = nullptr;
    block_q8_K*       act_q8k_      = nullptr;
    block_q8_0*       act_q80_      = nullptr;
    CandToken*        sample_cands_ = nullptr;
    SplitMix64        sample_rng_{0x9E3779B97F4A7C15ULL};
    bool              rng_seeded_   = false;

    static constexpr uint32_t kPrefillChunk = 32;
    static constexpr uint32_t kMaxSpecBatch = 9; // Up to K=8 draft + 1 input token
    float*            pf_h_         = nullptr;
    float*            pf_h_prev_    = nullptr;
    float*            pf_ffn_in_    = nullptr;
    float*            pf_ffn_out_   = nullptr;
    float*            pf_q_         = nullptr;
    float*            pf_k_         = nullptr;
    float*            pf_v_         = nullptr;
    float*            pf_z_gate_    = nullptr;
    float*            pf_attn_out_  = nullptr;
    float*            pf_ffn_gate_  = nullptr;
    float*            pf_ffn_up_    = nullptr;
    block_q8_K*       pf_q8k_       = nullptr;
    block_q8_0*       pf_q80_       = nullptr;
    float*            spec_h_norm_  = nullptr; // [kMaxSpecBatch * d_model]
    float*            spec_logits_  = nullptr; // [kMaxSpecBatch * n_vocab]
    SelectedExpert*   pf_routes_    = nullptr;

    int32_t*          tok_hist_     = nullptr;
    uint32_t          tok_hist_len_ = 0;
    // Adaptive speculation (arXiv:2411.04975): how many draft tokens the last
    // verification actually accepted, per drafter. Drafting a fixed K regardless of
    // match quality is what makes prompt-lookup decoding slower than no speculation
    // on diverse text: a 1-token match is weak evidence and usually drafts 4 tokens
    // that all get rejected, and each rejection costs a full batched verify pass.
    // Acceptance meter (arXiv:2411.04975 adaptive verification, adapted to a
    // bandwidth-bound regime).
    //
    // Under cold streaming one verification step reads the ENTIRE FFN for every memory
    // page it touches, and each extra draft token adds no bytes. So batch B costs one
    // token's worth of DRAM and yields accepted+1 tokens: the achievable decode rate is
    // hard-capped at (accepted+1)/B relative to no-speculation. When nothing is ever
    // accepted that cap is 1/B, i.e. speculation is a pure 1/B slowdown, and it pays
    // only once acceptance has been observed to justify it.
    //
    // Measured before this existed (dense_large, paged, 24 tok): 6.9 / 6.8 / 6.4 tok/s
    // with speculation vs 10.2 / 9.2 / 12.8 with --no-spec, because the engine drafted
    // a full batch every step while accepting 1, 0 and 0 tokens.
    //
    // The meter is bit-identical at rest: until it has watched at least
    // kSpecMeterWarmup verifications under streaming it allows drafts, so behaviour on
    // resident (non-streamed) models is untouched and unchanged.
    static constexpr uint32_t kSpecMeterWarmup   = 6;   // verifications before acting
    static constexpr uint32_t kSpecMeterWindow   = 32;  // EWMA weight denominator
    uint32_t          spec_ngram_last_accepted_ = 0;
    uint32_t          spec_meter_steps_         = 0;  // verifications observed
    uint32_t          spec_meter_accepted_q8_   = 0;  // EWMA of accepted tokens, 8.8 fixed
    uint32_t          spec_meter_allow_         = 1;  // 0 => draft nothing this step
    // Batch actually dispatched last step (1 + drafts) and what it yielded.
    uint32_t          spec_last_batch_          = 1;
    uint32_t          spec_last_yield_          = 1;
    uint32_t          batch_width_              = 0;   // 0 = single-sequence mode
    // The width the caller ASKED for on the current batch, when it had to be fitted
    // down to a divisor of max_seq_len (see batch_begin). 0 = the request was honoured
    // exactly. Diagnostics only: nothing on the hot path reads it.
    uint32_t          batch_width_fitted_       = 0;
    // When true, a multi-sequence batch reuses weight ROWS but executes the same
    // gemv_rows kernel the single-sequence path uses, so batch results are
    // bit-identical to running each sequence alone on EVERY backend. Set while
    // batch_width_ > 1. See parallel_gemm() for why the fused batch kernel cannot
    // make that promise.
    bool              exact_batch_              = false;
    uint32_t          tok_hist_cap_ = 0;
    uint32_t          nextn_kv_pos_ = 0;

    uint16_t*         route_trace_  = nullptr;
    size_t            route_len_    = 0;
    size_t            route_cap_    = 0;

    // v3.1 RAM-Spine Self-Speculative Drafter state (zero hot-path heap allocs!)
    static constexpr uint32_t kLmClusterSize  = 64;
    // Extents are secant_slots_for(n_layers, passes) * d_model; see secant_slot(). These are
    // sized once in open() and never resized, so the index bound is the allocation.
    float*            secant_u_          = nullptr; // [secant_slots_for(n) * d_model]
    float*            secant_v_          = nullptr; // [secant_slots_for(n) * d_model]
    float*            secant_xnorm_      = nullptr; // [secant_slots_for(n)]
    size_t            secant_cap_slots_  = 0;       // == secant_slots_for(hp_.n_layers, loop_count_)
    // One Secant surrogate per (physical layer, loop pass): looped stacks build a distinct
    // linearization for each depth pass, keeping RAM-Spine drafting 0-I/O under recurrence.
    uint8_t           secant_head_[kMaxLoopPasses * DensePingPongStore::kMaxLayers]{};
    uint8_t           secant_cnt_[kMaxLoopPasses * DensePingPongStore::kMaxLayers]{};
    block_q8_0*       lm_cluster_q8_     = nullptr; // [n_lm_clusters_ * (d_model / 32)]
    float*            lm_cluster_scores_ = nullptr; // [n_lm_clusters_]
    uint32_t          n_lm_clusters_     = 0;
    bool              lm_cluster_ready_  = false;

    // ----- Looped-Transformer execution state (mirrors ModelBindings) -----
    uint32_t          loop_count_      = 1;
    uint32_t          loop_span_       = 0;
    uint32_t          loop_first_      = 0;   // inclusive window bounds of the recurrence
    uint32_t          loop_last_       = 0;
    uint32_t          loop_layer_mode_ = 0;   // 0 = block, 1 = per layer
    bool              loop_replay_kv_  = false;  // re-read the first pass's K/V
    // Scratch holding the looped layers' K/V as written on the first pass, plus the
    // row index of the layer currently being replayed. Allocated at open, never in the
    // hot path.
    float*            loop_kv_save_    = nullptr;
    uint32_t          loop_pass_       = 0;  // Current logical pass index (for modifier selection)
    uint32_t          loop_unroll_     = 0;  // loop_count_ * loop_span_ (effective depth per token)
    bool              loop_renorm_     = false;
    bool              loop_reinject_    = false;
    // Copy of the token embedding the current step started from (LOOM re-injection).
    // Sized with the scratch buffers at open; only touched when loop_reinject_ is on.
    float*            loop_emb_        = nullptr;
    uint32_t          loop_emb_cap_    = 0;
    // R1: true when the embedding rows are served by ModelBindings::emb_stream
    // rather than an arena copy of the whole table. See lookup_token_embd.
    bool              tok_embd_streamed_ = false;
    float             loop_reinject_alpha_ = 0.5f;
    const float*      loop_mid_w_      = nullptr; // [d_model] non-final loop scale or NULL
    const float*      loop_final_w_    = nullptr; // [d_model] final loop scale or NULL
    // Loop-boundary residual transform: optional [d_model] element-wise loop scale plus an
    // optional output_norm re-normalisation. `is_final` selects the last-loop scale vector.
    // LOOM input re-injection. `tok_emb` is the residual value the pass started from,
    // i.e. the token embedding straight out of EMBED_LOOKUP. Adding it back at each loop
    // boundary is the parameter-free half of LOOM's stabilisation (arXiv 2610.01153):
    // it anchors the recurrent state to the input instead of letting N passes of residual
    // updates compound. Mutable because it is written during the walk.
    void note_loop_input_embedding(const float* emb) noexcept;
    void apply_loop_boundary(float* h, bool is_final) const noexcept;
    // Loop K/V replay (see the long comment in engine.cpp). Both are no-ops unless
    // cfg.loop_replay_kv is set and `layer` is inside the recurrence window.
    bool loop_kv_load(uint32_t layer, uint32_t pass, float* k_io, float* v_io) noexcept;
    void loop_kv_store(uint32_t layer, uint32_t pass, const float* k_in, const float* v_in) noexcept;

    uint32_t          gen_steps_    = 0;
    uint64_t          seq_id_       = 1;
    char              last_err_[512]{};
    // Declarations that were TOLERATED rather than required (see
    // src/vm/binding_spec.h). Non-empty means the file opened and will run, but part
    // of its declared architecture is absent and the forward pass is using a
    // documented fallback instead. Populated during open(); read via
    // moksha_open_warnings(). Empty on a fully-specified file.
    char              open_warn_[1024]{};
};

// ----------------------------------------------------------------------------
// Prefill scratch rows used by the arena floor estimate (mirrors MokshaEngine::kPrefillChunk)
constexpr uint32_t kPrefillScratchRows = 32;

// Shared arena planner. Both moksha_plan_memory() and MokshaEngine::open() route
// through this so a pre-flight plan can never drift from what open() reserves.
// `out_arena_cap` / `out_min_req` are only written when non-null and always
// mirror the values used by open().
// ----------------------------------------------------------------------------
struct ArenaPlanResult {
    uint64_t weights_bytes          = 0;
    uint64_t kv_bytes               = 0;
    uint64_t recall_index_bytes     = 0;
    // Fraction of experts the plan expects to hold in the arena. 0 when the model is dense or
    // the plan did not reach the expert-sizing branch. When the caller sets an explicit
    // --slot-frac this echoes it; otherwise it is what the RAM budget could afford.
    float    expert_slot_fraction_used = 0.0f;
    // Ping-pong ring depth the plan chose (2..kMaxSlots). The ring is the double-buffered
    // window streamed FFN weights are read through; deeper is faster and costs one
    // slot_stride per extra level.
    uint32_t pingpong_ring_depth   = 2;
    uint64_t resident_weight_bytes  = 0;
    uint64_t streamed_weight_bytes  = 0;
    uint64_t arena_cap              = 0;
    uint64_t peak_budget_bytes      = 0;
    uint64_t required_bytes         = 0; // floor + resident + mapped weights: the real minimum
    uint64_t resolved_budget        = 0;
    uint64_t min_req                = 0;
    uint32_t max_seq_len            = 0;
    uint32_t loop_unroll            = 1;
    DensePingPongStore::Plan dplan{};
    bool     paged                  = false;
    bool     fits                   = true;
    bool     below_floor            = false; // explicit budget < KV+scratch floor (Gate F0)
    uint64_t safety_margin_bytes    = 0;
    uint64_t scratch_bytes          = 0;
    uint64_t ring_bytes             = 0;
    uint64_t slot_stride_bytes      = 0;
    uint64_t fit_uncertainty_bytes  = 0;
};

// ----------------------------------------------------------------------------
// ArenaReservation -- what a budget is spent on, in priority order.
//
// The ring depth and the expert slot fraction both want the same spare bytes, and before this
// existed each one computed its own share from the full budget, so the two could overdraw it
// together. Spending is therefore centralised here: mandatory first, then a ring floor, then
// experts, then anything left buys ring depth.
//
// The ring floor is depth 2 rather than depth 3 on purpose: a shallow ring costs I/O
// parallelism, a starved expert pool costs model quality, and quality is not a tunable.
// ----------------------------------------------------------------------------
struct ArenaReservation {
    uint64_t mandatory   = 0; // KV + scratch + backbone + safety margin: cannot be traded
    uint64_t spare       = 0; // budget - mandatory (0 when no budget was given)
    uint32_t pingpong_ring_depth = 2;

    // Depth affordable for one ring level, before any expert pool is carved out.
    void reserve_ring_floor(size_t slot_stride_bytes);
    // Depth upgrade bought with whatever the expert pool did not take.
    void spend_remainder_on_ring(size_t slot_stride_bytes);
};

bool plan_arena(const GgufReader& gguf, const ModelHParams& hp,
                const moksha_config_t& cfg, ArenaPlanResult* out_plan) noexcept;

} // namespace moksha

struct moksha_context {
    moksha::MokshaEngine impl;
};

#endif // MOKSHA_VM_ENGINE_H
