#ifndef MOKSHA_H
#define MOKSHA_H

// ============================================================================
// MOKSHA — Clean-Sheet Demoscene GGUF MoE & Dense LLM Inference Engine
// Public C99 / Orthodox C++20 Embedding ABI
// Targets: Linux, Windows, Android. Elastic RAM envelope: <16 GB laptops and
// <12 GB phones up to multi-hundred-GB workstations running 800K-1M+ token
// contexts (ram_budget_bytes = 0 auto-detects; any explicit budget is honoured).
// ============================================================================

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOKSHA_VERSION_MAJOR 1
#define MOKSHA_VERSION_MINOR 6
#define MOKSHA_VERSION_PATCH 0

typedef enum moksha_status {
    MOKSHA_OK                   = 0,
    MOKSHA_ERR_INVALID_ARG      = -1,
    MOKSHA_ERR_IO               = -2,
    MOKSHA_ERR_BAD_GGUF         = -3,
    MOKSHA_ERR_UNSUPPORTED_ARCH = -4,
    MOKSHA_ERR_OUT_OF_MEMORY    = -5,  // Gate F0 hardware/arena floor refusal
    MOKSHA_ERR_CONTRACT_FAIL    = -6
} moksha_status_t;

typedef enum moksha_kv_mode {
    MOKSHA_KV_FP16   = 0,  // Exact FP16 KV cache (1.00x)
    MOKSHA_KV_ROTO4  = 1,  // FWHT + per-32 RMS sigma + 4-bit Gaussian Lloyd-Max (3.56x)
    MOKSHA_KV_ROTO3  = 2,  // FWHT + per-32 RMS sigma + 3-bit Gaussian Lloyd-Max (4.57x)
    MOKSHA_KV_TURBO3 = 3,  // FWHT + per-head sigma + 3-bit Lloyd-Max + 1-bit QJL (4.74x-5.12x)
    MOKSHA_KV_TURBO4 = 4,  // FWHT + per-head fp16 sigma + 4-bit 16-level Lloyd-Max (3.88x-3.94x)
    // SealKV (arXiv:2612.02036) block-mean subtraction, applied ON TOP of ROTO4's layout:
    // one fp8 per-channel offset per completed block, subtracted in the rotated domain
    // before the per-32 RMS sigma and the 4-bit Lloyd-Max code. Byte width is unchanged
    // from ROTO4 (the offset costs a fixed block header, not a per-token byte), so this is
    // a codec variant rather than a format break. A rotated mean cannot be removed by the
    // rotation itself -- ||mu R||_2 = ||mu||_2 for orthogonal R -- which is exactly why the
    // offset has to be carried explicitly. Measured in docs/SEALKV_BLOCK_MEAN.md.
    MOKSHA_KV_SEAL4  = 5
} moksha_kv_mode_t;

typedef enum moksha_io_regime {
    MOKSHA_IO_AUTO        = 0,  // Auto-select Zero-Copy Mapped vs Paged DMA by RAM ratio
    MOKSHA_IO_RESIDENT    = 1,  // Regime A: Zero-copy mapped / 100% resident
    MOKSHA_IO_PAGED_ASYNC = 2   // Regime B: Explicit HOT+STAGE slot arena + async DMA
} moksha_io_regime_t;

typedef enum moksha_ard_mode {
    MOKSHA_ARD_OFF             = 0,  // Dense FFN execution (no skipping)
    MOKSHA_ARD_EXACT_ZERO      = 1,  // Track A: Lossless exact-zero 256-dim superblock skip (default)
    MOKSHA_ARD_CERT_FROBENIUS  = 2,  // Track B: Stateless cumulative norm-certificate skip
    MOKSHA_ARD_STATELESS_GATE  = 3,  // Track B: Stateless gate-magnitude screen
    MOKSHA_ARD_STATEFUL_UCB    = 4   // Track C: Persistent 8B UCB + rank-4 sketch + HT audit
} moksha_ard_mode_t;

typedef struct moksha_config {
    uint64_t           ram_budget_bytes;       // 0 = auto-detect usable RAM
    uint32_t           max_seq_len;            // Default: 4096
    uint32_t           n_compute_threads;      // 0 = auto physical P+E cores (no SMT)
    uint32_t           n_io_threads;           // Default: 2 (LPE / Efficiency cores)
    float              expert_slot_fraction;   // Fraction of experts in P-arena (0.0 = auto, 1.0 = all)
    uint32_t           n_logical_experts;      // PSR L capacity per layer (0 = default 2 * top_k)
    float              routing_beta;           // PSR cache-bias bonus (0.0 = Gate B exact!)
    moksha_kv_mode_t   kv_mode;                // Default: MOKSHA_KV_ROTO4
    moksha_io_regime_t io_regime;              // Default: MOKSHA_IO_AUTO
    moksha_ard_mode_t  ard_mode;               // Default: MOKSHA_ARD_EXACT_ZERO
    float              ard_budget_eps;         // Relative layer omission tolerance (Track B/C)
    bool               enable_speculative;     // Enable MTP / Prompt-Suffix Lookup amortization
    uint32_t           max_draft_tokens;       // Max speculative draft length K (default: 4)
    // Multi-sequence decode batching: how many independent sequences share one pass
    // over the streamed weights. 1 (default) = off. B slots divide the weight traffic
    // by B, but they also divide usable context: each sequence gets max_seq_len / B.
    // Refused on hybrid GDN models, where the recurrent state is per-sequence.
    uint32_t           n_decode_slots;
    bool               enable_vulkan_uma;      // Probe zero-copy UMA Vulkan 1.3 if available
    const char*        drafter_log_dir;        // NULL = disabled; path enables v3.1 segment capture
    bool               session_no_log;         // Privacy flag: never log this session's segments
    const char*        telemetry_jsonl_path;   // Optional self-describing JSONL telemetry path
    const char*        bitplane_sidecar_path;  // Optional .moksha.bp sidecar path
    float              bitplane_tail_threshold;// >0: stream Plane-0 MSB only when routing weight < threshold
    uint32_t           kv_sparse_top_m;        // >0: KVFetch sub-linear long-context recall budget (0 = full,
                                               // clamped to MOKSHA_KV_MAX_RECALL = 1024 positions per head)
    // ------------------------------------------------------------------------
    // Looped-Transformer execution (depth recurrence over shared physical layers)
    //   loop_count > 1 re-executes the block stack `loop_count` times over the SAME
    //   weights: identical parameter RAM and identical disk footprint, deeper network.
    //   Optional per-pass controls (all disabled by default):
    //     loop_mid_layers  : 0 = loop the whole stack; N > 0 = loop only the first N
    //                        layers (the remaining layers run once, before the loops).
    //     loop_mid_weight  : GGUF 1-D F32 [d_model] tensor multiplied element-wise into
    //                        the residual stream at every non-final loop boundary
    //                        (the "loop scale" of a Loop Scaling law model).
    //     loop_last_weight : GGUF 1-D F32 [d_model] tensor multiplied into the residual
    //                        stream after the final loop (final-loop specialization).
    //     loop_renorm      : re-apply output_norm at every non-final loop boundary to
    //                        keep the residual stream bounded across depth recurrence.
    //   Any declared modifier tensor that is missing or not [d_model] F32 is a hard
    //   MOKSHA_ERR_BAD_GGUF (never silently ignored).
    // ------------------------------------------------------------------------
    uint32_t           loop_count;             // 1 (default) = standard non-looped execution
    uint32_t           loop_mid_layers;        // 0 = whole stack; >0 = loop only first N layers
    // ------------------------------------------------------------------------
    // WHERE the recurrence goes (v1.8). `loop_mid_layers` could only ever loop a
    // PREFIX (layers 0..N-1), which is the one placement the literature says is worst:
    // the first layers read tokens into representations and the last layers write
    // representations back out to a prediction, and re-running either of those is
    // re-doing work that is already finished. The middle is the part that refines.
    //
    //   loop_start / loop_end : inclusive layer window [start, end] that is re-executed.
    //                           loop_end = 0 means "to the last layer". Both 0 = whole
    //                           stack (previous behaviour, unchanged).
    //   loop_layer_mode       : 0 block  (L_a..L_b applied K times as a unit)
    //                           1 layer  (each layer L_i applied K times before L_i+1)
    //                           Block is the default for dense models. Layer mode is what
    //                           MoE checkpoints need: in block mode every MoE layer in the
    //                           window re-routes from a perturbed hidden state each pass,
    //                           and the accumulated routing noise swamps the refinement.
    //                           Layer mode computes the gating decision once per layer and
    //                           applies that mixture K times.
    //   loop_replay_kv        : 1 = the recurrence re-reads the K/V written on its first
    //                           pass instead of overwriting the cache with recomputed
    //                           ones. Without this, looping an attention layer at a
    //                           position it has already visited rewrites that position's
    //                           key/value, so every earlier token's cache entry is
    //                           replaced by a value that was never attended over. Off by
    //                           default because it costs a snapshot of every looped
    //                           layer's K/V row; when it is off the overwrite still
    //                           happens and the result is measured, not assumed benign.
    // ------------------------------------------------------------------------
    uint32_t           loop_start;
    uint32_t           loop_end;               // inclusive; 0 = through the last layer
    uint32_t           loop_layer_mode;        // 0 = block, 1 = per-layer
    uint32_t           loop_replay_kv;
    bool               loop_renorm;
    // LOOM-style input re-injection (arXiv 2610.01153). Between loop passes, add the
    // token embedding back into the residual stream weighted by `loop_reinject_alpha`.
    // LOOM's two stabilisers are "scale residual updates" and "re-inject the input
    // embedding every loop"; the engine had a *trained-vector* form of the first
    // (loop_mid_w, which a stock GGUF does not carry) and none of the second. This one
    // needs no trained parameters, so it is the only part of the recipe a stock
    // checkpoint can use. Off by default; whether it helps is measured, not assumed.
    bool               loop_reinject;
    float              loop_reinject_alpha;   // weight of the re-injected embedding (0.5 typical)
    const char*        loop_last_weight;       // Optional GGUF tensor name (final-loop scale)
    const char*        loop_mid_weight;        // Optional GGUF tensor name (mid-loop scale)
    // ------------------------------------------------------------------------
    // Activation-aware expert policy (v1.6): rank-aware CPU/iGPU residency.
    //   Routed experts are ranked per layer by an EMA of the router mass they
    //   actually receive ("activation heat") instead of by raw read recency, so
    //   slot victims are chosen in activation space. expert_policy_pins > 0
    //   additionally pins the K highest-heat experts per MoE layer so they are
    //   never evicted -- the CPU-side half of activation-aware CPU/GPU balancing
    //   (the iGPU half needs a Vulkan device and a runtime crossover probe).
    //   Routing, arithmetic order and logits are unchanged: only residency moves.
    //   Gate B (0-byte RESIDENT vs PAGED determinism) holds with this enabled.
    //   expert_policy_mask: bit0 temporal leases, bit1 heat-ranked victims,
    //   bit2 admission veto. 0 = everything off == v1.5.0 behaviour.
    // ------------------------------------------------------------------------
    // Sequence-transition expert prediction (MoE-Infinity, arXiv:2401.14361).
    //   0 = off (default). 1 = maintain a first-order Markov table of
    //   (layer, previous expert) -> successor counts from observed routing and feed its
    //   top-k into the same prefetch/lookahead admission the spatial predictor uses.
    //   Training-free, no extra weights, ~160 KiB of counters at 64x256x8, allocated once
    //   at open. Its hit rate on a trained model is a MEASUREMENT this repository cannot
    //   make (no trained checkpoint); on a random-weight fixture the transition matrix is
    //   flat by construction, so Gate W asserts the machinery, not a hit rate.
    uint32_t           expert_transition_pred;
    uint32_t           expert_transition_topk;  // successors predicted per layer (0 = 4)
    uint32_t           expert_policy_pins;     // 0 = off; K = pinned hottest experts per MoE layer
    uint32_t           expert_policy_mask;     // 0 = off; bitmask of policy mechanisms (see above)
    // ------------------------------------------------------------------------
    // Resident substitution (v1.7): NOT bit-exact, read this before enabling.
    //   When a routed expert is missing from the cache and a functionally similar
    //   expert is already resident, compute with the resident expert's weights
    //   instead of reading the missing one. This removes I/O and therefore changes
    //   the arithmetic -- logits move. It is the only MoE feature in Moksha that
    //   does so, which is why it is opt-in, off by default, and excluded from the
    //   Gate B determinism claim.
    //   Substitution is gated on importance: only experts carrying at most
    //   expert_substitution_max_wratio of the strongest router weight in the same
    //   decision are eligible, so a substituted expert can only perturb the token's
    //   output by that fraction of one expert's contribution.
    //   expert_substitution_floor: min cosine similarity, 0 = disabled (default).
    // ------------------------------------------------------------------------
    float              expert_substitution_floor;  // 0.0f = off; e.g. 0.90f
    float              expert_substitution_max_wratio; // importance gate, e.g. 0.15f
} moksha_config_t;

// Upper bound on kv_sparse_top_m / --kv-top-m (positions recalled per KV head and token)
#define MOKSHA_KV_MAX_RECALL 1024u

typedef struct moksha_sample_params {
    float    temperature;         // 0.0f = deterministic greedy argmax
    uint32_t top_k;               // 0 = disabled
    float    top_p;               // 1.0f = disabled
    float    min_p;               // 0.0f = disabled
    float    xtc_probability;     // 0.0f = disabled
    float    xtc_threshold;       // Default 0.1f
    float    repeat_penalty;      // 1.0f = disabled
    uint64_t rng_seed;            // Deterministic SplitMix64 seed
} moksha_sample_params_t;

typedef struct moksha_stats {
    uint64_t prefill_tokens;
    uint64_t decode_tokens;
    double   prefill_ms;
    double   decode_ms;
    uint64_t logical_cache_hits;
    uint64_t logical_cache_lookups;
    uint64_t physical_slot_hits;
    uint64_t physical_slot_misses;
    uint64_t cold_bytes_read;
    double   io_stall_ms;
    uint64_t ard_panels_total;
    uint64_t ard_panels_omitted;
    uint64_t spec_verify_steps;
    uint64_t spec_accepted_tokens;
    uint64_t drafter_segments_logged;
    uint64_t drafter_segments_dropped;
    uint64_t bitplane_plane0_reads;
    uint64_t bitplane_plane1_upgrades;
    uint64_t arena_bytes_used;
    uint64_t arena_bytes_capacity;
    // v1.6 activation-aware expert policy (all zero unless --expert-policy is on)
    uint64_t policy_lease_reuse;      // expert re-selected while still inside its residency lease
    uint64_t policy_balanced_picks;   // slot victims chosen by activation heat instead of read age
    uint64_t policy_admission_bypass; // cold misses streamed transiently instead of evicting a hot slot
    uint64_t policy_pinned_experts;   // experts currently protected by --expert-pins (per MoE layer)
    // v1.7 opportunity counters: how often each rule was ASKED to decide, regardless
    // of the verdict. A rule that is enabled, was asked, and never acted is provably
    // dead; Gate O fails on exactly that. Success counters alone cannot tell that
    // apart from "enabled, but this workload never gave it an occasion".
    uint64_t policy_temporal_asked;
    uint64_t policy_balancing_asked;
    uint64_t policy_admission_asked;
    uint64_t policy_admission_vetoed;
    uint64_t policy_substitution_asked;
    uint64_t policy_pins_asked;
    uint64_t policy_victim_scan_evals;   // slot comparisons spent ordering victims
    uint64_t policy_temporal_denied;     // lease evaluations where heat was below the floor
    uint64_t policy_balancing_no_victim; // activation-ranked scans that found no evictable slot
    uint64_t policy_forward_protected;   // M5: slots skipped as victims because the router
                                         // lookahead predicted them within the horizon
    uint64_t transition_preds;           // MoE-Infinity: sequence-transition predictions issued
    uint64_t transition_hits;            // ... and how many of those experts were actually selected
    // Prefetch usefulness (dense streaming): of the slots read ahead, how many a demand read
    // then found resident. Ratio = used/issued is the signal Strata's read-ahead gate closes
    // on. Measured and published only -- nothing gates on it, see docs/STRATA_REVIEW.md.
    uint64_t prefetch_slots_issued;
    uint64_t prefetch_slots_used;
    uint64_t policy_forward_scanned;     // M5: victim-scan steps where a forward filter was active
    // v1.7 resident substitution (all zero unless --expert-substitute > 0)
    uint64_t policy_substitution_hits;    // cold misses answered by a resident similar expert
    uint64_t policy_substitution_checked; // misses that passed the importance gate and were scanned
    uint64_t policy_substitution_rejects; // scans whose best similarity was below the floor
    // FULL layer passes actually executed, counted inside the layer loop. Distinct from
    // moksha_effective_layers(), which is pure arithmetic over the configuration and
    // therefore says nothing about whether the loop bodies ran.
    //
    // A layer the dynamic-depth gate skips still projects Q/K/V to keep its KV row, and
    // that work is not counted here: it is not a layer pass. Read tok/s for the real cost.
    uint64_t layer_passes_executed;

    // ------------------------------------------------------------------
    // v1.8 dynamic depth (early exit).
    //
    // LayerSkip / CALM-style dynamic depth is TRAINED INTO a model: the checkpoint
    // carries early-exit heads and the layers are trained to be independently
    // predictive. A stock GGUF from llama.cpp/HF has neither, so "exit early" is not
    // free here -- it means re-using the final norm+lm_head on an intermediate
    // residual stream that was never trained to be read that way.
    //
    // This engine therefore implements the *mechanism* and measures the trade
    // honestly, rather than claiming the paper's win:
    //   * the exit decision is a measured hidden-state convergence criterion,
    //   * every exit is counted, and the layer passes saved are counted,
    //   * the caller is told the agreement rate against full-depth decoding so the
    //     quality cost is visible rather than assumed.
    // Off by default. When off, none of this is touched and depth is unchanged.
    // ------------------------------------------------------------------
    uint64_t early_exit_steps;        // decode steps that exited before the last layer
    uint64_t early_exit_layers_saved; // layer passes skipped by those exits
    uint64_t early_exit_evaluations;  // times the convergence criterion was evaluated
    // Prefill steps that were deliberately run at full depth even though the gate was on.
    // Prefill is never shallow: its KV would then disagree with a full-depth prompt's.
    uint64_t early_exit_prefill_bypasses;
} moksha_stats_t;

// ============================================================================
// Static memory planner (answers "will this model fit, and at what context?")
//   moksha_plan_memory() parses the GGUF header, resolves the I/O regime and the
//   StaticArena arena cap exactly the way moksha_open() would, and reports the
//   split between KV cache, recall index, resident backbone and streamed weights.
//   It never allocates the arena, so it is safe to call before moksha_open().
// ============================================================================
typedef struct moksha_mem_plan {
    uint64_t ram_budget_bytes;       // Budget actually used (0 -> auto-detected usable RAM)
    uint64_t weights_bytes;          // Byte size of the GGUF checkpoint
    uint64_t kv_cache_bytes;         // Exact KV: sinks/local islands + rotated pool + GDN state
    uint64_t recall_index_bytes;     // 64-bit sign-sketch KVFetch index (included in kv_cache_bytes)
    uint64_t resident_weight_bytes;  // Weights that must sit in RAM (backbone + pinned slots)
    uint64_t streamed_weight_bytes;  // Weights read from disk on demand (Ping-Pong / Paged DMA)
    uint64_t arena_capacity_bytes;   // StaticArena capacity that moksha_open() would reserve
    uint64_t peak_budget_bytes;      // arena + mmap/IO buffers: the real process budget
    uint64_t required_bytes;         // minimum this plan needs; `fits` compares this to the budget
    uint32_t max_seq_len;            // Context length this plan was computed for
    uint32_t loop_unroll;            // Layer passes executed per token (loop_count x stack)
    uint32_t paged_regime;           // 1 = PAGED_ASYNC resolved, 0 = RESIDENT
    bool     fits;                   // true when the plan is within ram_budget_bytes
    // Fraction of routed experts the plan holds in the arena. 0 for dense models. When the
    // caller passes --slot-frac this echoes it; otherwise it is what the budget could afford,
    // so a caller can report what it is being traded down to instead of guessing.
    float    expert_slot_fraction_used;
    // Depth of the streaming ping-pong ring (2..6). Deeper means better I/O overlap: measured
    // 1.63x on a streamed dense fixture going from 2 to 6. Chosen from the budget.
    uint32_t pingpong_ring_depth;
    // ========================================================================
    // Observability. Every field below was added because its ABSENCE cost a
    // measurement: the safety margin is the single largest independent term and
    // was invisible, so a 48 MiB overstatement had to be found by bisection;
    // `required_bytes` included the margin while `arena_capacity_bytes` excluded
    // it, so the fit verdict was wrong across a band exactly that wide and the
    // band was not printed. A plan that cannot show its own arithmetic cannot be
    // argued with, and that is how it stayed wrong.
    // ========================================================================
    uint64_t min_required_bytes;     // hard floor: KV + scratch. Gate F0 refuses below this.
    uint64_t safety_margin_bytes;    // flat reserve added to the backbone estimate
    uint64_t scratch_bytes;          // prefill scratch + logits + per-open workspace
    uint64_t ring_bytes;             // ping-pong ring: pingpong_ring_depth * slot_stride
    uint64_t slot_stride_bytes;      // bytes per ring level (one streamed FFN slot)
    // The window in which `fits` could disagree with reality. Zero once the verdict is
    // computed from the same number the allocator uses; pre-fix it was safety_margin.
    uint64_t fit_uncertainty_bytes;
} moksha_mem_plan_t;

typedef struct moksha_context moksha_context_t;

void             moksha_default_config(moksha_config_t* cfg);
void             moksha_default_sample_params(moksha_sample_params_t* sp);

moksha_status_t  moksha_open(const char* gguf_path, const moksha_config_t* cfg, moksha_context_t** out_ctx);
void             moksha_close(moksha_context_t* ctx);

// Pre-flight planner: no arena is allocated, nothing is left open.
moksha_status_t  moksha_plan_memory(const char* gguf_path, const moksha_config_t* cfg,
                                    moksha_mem_plan_t* out_plan);
// Largest --ctx that fits ram_budget_bytes for this model + KV mode (binary search on the planner).
// ram_budget_bytes == 0 -> auto-detected usable RAM. Returns MOKSHA_OK and writes out_max_seq_len.
moksha_status_t  moksha_suggest_ctx(const char* gguf_path, const moksha_config_t* cfg,
                                    uint64_t ram_budget_bytes, uint32_t* out_max_seq_len);

// ---------------------------------------------------------------------------
// Multi-sequence decode batching (cfg.n_decode_slots >= 2)
//
// B independent sequences share ONE streamed weight pass. The FFN panels are read
// once per layer per step and applied to all B sequences, so weight traffic per
// generated token falls by ~B while the output is unchanged: slot logits are
// bit-identical to the same sequence run alone (Gate G9 asserts 0.00e+00).
//
// The KV allocation is split into B disjoint windows, so each sequence gets
// max_seq_len / B positions. Requests fail rather than silently degrade:
//   * moksha_batch_begin returns false if n_decode_slots < B, if the model uses
//     Gated DeltaNet layers (recurrent state is inherently per-sequence), or if
//     the context is too small to split.
// The usual order is: batch_begin(B) -> batch_prefill_slot(s) for each s ->
// batch_decode_step() repeatedly, then batch_end().
// ---------------------------------------------------------------------------
bool             moksha_batch_supported(const moksha_context_t* ctx);
bool             moksha_batch_begin(moksha_context_t* ctx, uint32_t width);
void             moksha_batch_end(moksha_context_t* ctx);
uint32_t         moksha_batch_width(const moksha_context_t* ctx);
// Prefill one slot. Positions are per-sequence, so every slot starts at 0.
moksha_status_t  moksha_batch_prefill_slot(moksha_context_t* ctx, uint32_t slot,
                                           const int32_t* tokens, uint32_t n_tokens,
                                           float* out_logits);
// One batched decode step for every slot; out_logits holds width * n_vocab floats.
// Returns the number of slots advanced (0 on refusal).
uint32_t         moksha_batch_decode_step(moksha_context_t* ctx,
                                          const int32_t* tokens_per_slot, float* out_logits);

uint32_t         moksha_vocab_size(const moksha_context_t* ctx);
int32_t          moksha_bos_token(const moksha_context_t* ctx);
int32_t          moksha_eos_token(const moksha_context_t* ctx);
uint32_t         moksha_max_context(const moksha_context_t* ctx);   // Configured max_seq_len
// 1 when the loaded model carries a real drafter (NextN block or linear MTP head).
// 0 means decode_speculative() has nothing to draft from except the n-gram lookup,
// so enabling speculation buys no acceptance and costs verify overhead. Servers that
// must not tax drafter-less models should gate on this.
int              moksha_has_drafter(const moksha_context_t* ctx);
uint32_t         moksha_effective_layers(const moksha_context_t* ctx); // loop_count x layer stack

// ---------------------------------------------------------------------------
// Adaptive KV recall budget (v1.7, DualBandPlanner wiring)
//
// `kv_sparse_top_m` is read once at open. Before v1.7 nothing could change it
// afterwards and nothing could size it, so `--kv-top-m` was a hand-set constant and
// DualBandPlanner -- a complete, tested band-mass estimator -- had no caller at all.
//
// These three calls close that loop:
//   control : measure attention mass over the next N decode steps (a calibration
//             pass), then size the recall budget from the measurement. Off by default;
//             nothing here runs unless asked.
//   query   : read back what the planner currently recommends, so a caller can log or
//             assert it without reaching into internals.
//   setter  : apply a recall budget at any time after open.
//
// Setting the budget changes which far positions are recalled, so it changes logits.
// It is therefore never automatic: `moksha_kv_autotune_begin` is the only path that
// moves it without an explicit call, and it must be ended explicitly.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Dynamic depth / early exit (v1.8). See the stats comment for what this is and is
// not: the mechanism is real, the quality cost is real, training is required to make
// the quality cost small.
//
// `mode`:
//   0  off (default, no change to any code path)
//   1  measured   -- exit when the hidden state stops moving between layers
//
// `threshold` is expressed relative to the residual-stream scale so it is
// model-independent: exit when ||h_l - h_{l-1}|| / ||h_l|| < threshold for
// `patience` consecutive layers, and never before `min_layers`.
// ---------------------------------------------------------------------------
typedef struct moksha_early_exit_config {
    uint32_t mode;        // 0 = off, 1 = measured
    uint32_t min_layers;  // never exit before this many layers have run (default 0.5 * depth)
    uint32_t patience;    // consecutive convergent layers required (default 2)
    float    threshold;   // relative hidden-state change below which a layer is converged
} moksha_early_exit_config_t;

void moksha_early_exit_default(moksha_early_exit_config_t* out);

// Callback for one decode step during a per-head calibration sweep. `user` is the
// caller's opaque pointer, `step_index` counts from 0 within the current window.
// Returning anything other than MOKSHA_OK aborts the window with no budgets written.
typedef moksha_status_t (*moksha_kv_step_fn)(void* user, uint32_t step_index);

typedef enum moksha_kv_autotune_state {
    MOKSHA_KV_AUTOTUNE_OFF   = 0,
    MOKSHA_KV_AUTOTUNE_READY = 1,   // calibrated, suggestion available, not applied
    MOKSHA_KV_AUTOTUNE_DONE  = 2    // calibrated and applied
} moksha_kv_autotune_state_t;

// Begin a calibration pass of `steps` decode steps. Returns MOKSHA_OK, or
// MOKSHA_ERR_* if the context cannot calibrate (no KV span, or already running).
moksha_status_t  moksha_kv_autotune_begin(moksha_context_t* ctx, uint32_t steps);
// Clamp an externally chosen recall budget to what the recall index supports.
moksha_status_t  moksha_set_kv_top_m(moksha_context_t* ctx, uint32_t top_m);
uint32_t         moksha_kv_top_m(const moksha_context_t* ctx);

// Dynamic depth. Applied at open (cfg) or later (setter, returns MOKSHA_ERR_INVALID_ARG
// if the configuration is not usable on this model).
moksha_status_t  moksha_set_early_exit(moksha_context_t* ctx, const moksha_early_exit_config_t* cfg);
uint32_t         moksha_early_exit_depth(const moksha_context_t* ctx);   // layers run last step
// Suggested recall budget from the last calibration pass (0 if none has run).
uint32_t         moksha_kv_autotune_suggest(const moksha_context_t* ctx);
// Fraction of attention mass the last calibration pass measured inside the near band.
// This is the quantity the suggestion is derived from, so a caller can sanity-check
// that the planner saw a real distribution (0 = either no pass ran, or the near
// window covered everything).
float            moksha_kv_autotune_near_mass(const moksha_context_t* ctx);
moksha_kv_autotune_state_t moksha_kv_autotune_state(const moksha_context_t* ctx);
uint32_t         moksha_kv_bytes(const moksha_context_t* ctx);      // Live KV cache footprint

// ---------------------------------------------------------------------------
// Per-head recall budgets (v1.8)
//
// Why this exists: `moksha_kv_autotune_*` above calibrates ONE head and writes ONE
// number, because the planner was fed from a single capture slot. Attention heads are
// not interchangeable -- retrieval heads carry most of the non-local mass and local
// heads carry almost none -- so a single budget is simultaneously too generous for one
// and too thin for the other. These calls keep the answer per (layer, head).
//
// The sweep runs the caller's decode step once per LAYER (every head of that layer is
// captured in the same pass), sizes each head from its own row, and writes nothing
// until `moksha_kv_calib_apply`. Applying changes which far positions attention sees,
// therefore it changes logits -- same contract as the global path, and the same reason
// nothing here is automatic.
// ---------------------------------------------------------------------------
// Size every head of `layer`: runs `steps` decode steps via `step`, then stores one
// budget per head. Returns the number of heads sized (0 = nothing observed).
uint32_t         moksha_kv_calib_layer(moksha_context_t* ctx, uint32_t layer, uint32_t steps,
                                       void* user, moksha_kv_step_fn step);
// Publish the measured per-head budgets to the live cache. Returns heads applied.
uint32_t         moksha_kv_calib_apply(moksha_context_t* ctx);
// Budget measured for one head (0 if that head never went through a sweep).
uint32_t         moksha_kv_head_top_m(const moksha_context_t* ctx, uint32_t layer, uint32_t head);
// True once any per-head budget is live, i.e. attention no longer uses one global number.
bool             moksha_kv_head_budgets_active(const moksha_context_t* ctx);

// Whether this checkpoint asks for a BOS token to be prepended when encoding text
// (<tokenizer.ggml.add_bos_token>, default true). Callers that prepend unconditionally
// will corrupt prompts for files that declare false -- Bitnet-SmolLM-135M does, and its
// bos id is <|im_start|>, so the "BOS" was a chat marker.
bool             moksha_add_bos_token(const moksha_context_t* ctx);

// Tokenize UTF-8 text into out_tokens (returns token count, or negative status on error)
int32_t          moksha_tokenize(const moksha_context_t* ctx, const char* text, size_t text_len,
                                 bool add_bos, int32_t* out_tokens, uint32_t max_tokens);
// Detokenize a single token ID into UTF-8 bytes (returns byte length)
int32_t          moksha_detokenize_one(const moksha_context_t* ctx, int32_t token_id,
                                       char* out_buf, size_t buf_cap);

void             moksha_reset_kv(moksha_context_t* ctx);

// Layer-Major prefill over n_tokens; writes final-token logits (vocab_size floats) if out_logits != NULL
moksha_status_t  moksha_prefill(moksha_context_t* ctx, const int32_t* tokens, uint32_t n_tokens,
                                float* out_logits);

// Single-token decode step at current KV position; writes vocab_size floats to out_logits
moksha_status_t  moksha_decode_step(moksha_context_t* ctx, int32_t token_id, float* out_logits);

// Speculative decode step (MTP head + Prompt-Suffix Lookup + exact target verification).
// Emits 1 .. max_draft_tokens+1 accepted tokens into out_accepted_tokens and returns count >= 1.
int32_t          moksha_decode_speculative(moksha_context_t* ctx, int32_t input_token,
                                           const moksha_sample_params_t* sp,
                                           int32_t* out_accepted_tokens, uint32_t max_out);

// Sample next token from logits[vocab_size] with recent token history for repeat penalty
int32_t          moksha_sample(moksha_context_t* ctx, const float* logits,
                               const moksha_sample_params_t* sp,
                               const int32_t* recent_tokens, uint32_t n_recent);

// Export full per-layer routed expert trace (for Gate B bit-exact determinism verification)
size_t           moksha_export_route_trace(const moksha_context_t* ctx, uint8_t* out_buf, size_t cap);

// SHA-256 (FIPS 180-4) over the exported route trace -- a 32-byte reproducibility
// commitment. Verification is a plain `sha256sum` of the raw trace bytes. Returns 32
// on success, 0 when nothing has been routed yet. This is an integrity fingerprint,
// NOT a zero-knowledge or hardware-attestation proof.
size_t           moksha_route_digest(const moksha_context_t* ctx, uint8_t out_digest[32]);

// Mobile/OS memory-pressure elasticity hook (mzCache): discards up to target_free_bytes from P-arena
// without ever altering Logical Cache L or model outputs!
uint64_t         moksha_trim_memory(moksha_context_t* ctx, uint64_t target_free_bytes);

void             moksha_get_stats(const moksha_context_t* ctx, moksha_stats_t* out_stats);
const char*      moksha_status_string(moksha_status_t st);
const char*      moksha_last_error(const moksha_context_t* ctx);

// Number of contexts currently open in this process. Zero after every close().
// Diagnostic only -- no engine behaviour depends on it.
uint32_t         moksha_live_contexts(void);
// Non-fatal load diagnostics for a context that opened successfully.
//
// Returns a newline-separated list of declared-but-absent tensors that the engine
// tolerated, or "" when the file is fully specified. These are NOT errors: each one
// names a documented fallback the forward pass will take instead of the computation
// the architecture file describes. They exist because that state used to be
// observably identical to a completely healthy load -- same exit code, same output
// shape, no output on any stream -- so a user could not tell a checkpoint missing
// its GDN decay projections from one that legitimately omits them.
//
// The returned pointer is owned by the context and valid until moksha_close().
const char*      moksha_open_warnings(const moksha_context_t* ctx);
const char*      moksha_version_string(void);

#ifdef __cplusplus
}
#endif

#endif // MOKSHA_H
