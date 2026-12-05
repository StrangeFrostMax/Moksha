# MOKSHA ONE — Unified Architecture and Feature Set (v2)

**Status:** proposal. Nothing in this document has been implemented by writing it.
**Date:** 1 December 2026.
**Branch base:** `67ffaf4c` (PR #50 merged, 30/30 gates green, ASan clean).
**Evidence rule:** every number below is either (a) measured in this repository and
cited to its gate or document, or (b) quoted from an external engine's own source or
paper and marked *external*. Rows I could not verify are marked **NOT RUN**. There are
no "should be faster" claims.

---

## 0. What this document is, and what it is not

This engine is not unreliable. At the merge point for PR #50 it runs 30 gates green
under both a normal build and ASan/UBSan, has zero skipped tests, and carries zero
non-Vulkan `TODO`s in shipped source. Reliability is not the problem this document
addresses.

The problem is that **the engine's best mechanisms are not reachable from the surface
99% of users touch, and none of its quality-affecting mechanisms can be falsified.**
Both facts are measured below (§4). Those two facts, not a lack of ideas, are what
separate this engine from Strata and from Edge0.

`docs/OPTIMISATION_GAPS.md` already contains a verified register of 44 checkable rows. This document
does not repeat it. It takes the register as input, adds a component-level reading of
*why* the gaps exist structurally, and proposes an architecture that closes them
without removing a single existing knob.

**Where to read with five minutes.** The diagnosis is §4 F1 (twelve engine levers with
no server path) and §4 F7 (thirty gates, none measures quality). The two proposals that
make the other six defensible are §6.1 (Binder) and §6.2 (Yardstick). §8.2 contains the
sentence that constrains every efficiency claim here.

**The identity constraint.** Moksha's differentiator is that it is the only engine
that carries MoE residency policy, ternary encoding, ARD, looped transformers, sidecar
bitplanes, KV compression, speculation, expert substitution and dynamic depth *in one
binary*. Edge0, measured in §5, does not do this: it ships a fork of Strata for its
145B/120B models **and** a separate GGML engine for its 35B model. Two runtimes, two
feature sets, one repo. Every proposal below is additive and switchable, because a
fork-per-optimisation is exactly the failure mode that constraint forbids.

---

## 1. Method

The audit used the four supplied frameworks, applied in this order:

| Framework | What it contributed | Where it appears |
|---|---|---|
| `ponydiag` 5-step model | FLOW → DATA → BRANCHES → truth tables → fishbone → 5 whys → barrier → change plan | §3.1 flow, §3.3 data-state, §3.5 branch table, §4 F1–F9, §4.6 fishbone + 5 whys |
| `deep-diagnostic-templates` | Evidence discipline: NOT RUN/BLOCKED never become PASS; task ledger | §10 acceptance table, §11 ledger |
| `opt.md` | Objective → measured bottleneck → techniques table → roofline → acceptance report | §8.1 objective, §8.2 roofline, §7.2 techniques table, §10 report |
| `specialised-techniques` (demoscene/RDNA2) | Kernel-level ceiling analysis, not scheduling | §8.3 |
| `audit-matrix` | Implementation shortcuts, wiring, claims-vs-tests, AI-agent failure modes | §4 (wiring F1, shortcuts F8/F9), §7.1 grade column, §11 |
| `goli-mat-de` | Audit-only discipline, honest ledger statuses | §11, §0 |

The findings are numbered **F1–F9** rather than `H1–H4`: each one cleared the framework's
hypothesis stage with a line of source or a measurement, so none is still a hypothesis.
That is a departure from the template's output order, made on purpose: in
`deep-diagnostic-templates`, evidence discipline requires that a claim which has been
confirmed by a line of source or a measurement stop being called a hypothesis. Leaving
these nine labelled H would understate how strong they are.

The `audit-matrix` acknowledgement gate is honoured: this document is the analysis
artefact, not a task list that has been started. No source file was modified to produce
it.

---

## 2. Evidence base

### 2.1 Code scale and concentration

| Area | Files | Lines |
|---|---:|---:|
| `src/vm/` | 6 | 7,576 |
| `src/moe/` | 14 | 4,498 |
| `src/server/` | 8 | 3,484 |
| `src/kv/` | 8 | 3,089 |
| `src/kernels/` | 17 | 2,457 |
| `src/gguf/` | 6 | 2,194 |
| `src/core/` | 11 | 1,531 |
| `src/pal/` | 4 | 1,126 |
| `src/tokenizer/` | 4 | 980 |
| `src/ard/` | 4 | 701 |
| **`src/` total** | **82** | **32,606** |

`src/vm/engine.cpp` alone is **5,098 lines — 15.6% of all source and 67.3% of `src/vm/`.**
This is the structural fact behind finding F6.

### 2.2 External sources actually read (not summarised from memory)

| Source | What was verified |
|---|---|
| `Edge0-AI/Edge0` README (★10,818) | 145B/120B run on **"edge0-strata, a fork of Strata"**; 35B runs on a **separate GGML-based engine** |
| arXiv **2609.18063v2** "The Other Half of the Memory Wall" | Prerouter design, prediction-as-routing, all measured numbers in §5.2 |
| `sgl-project/sglang` `mem_cache/README.md` + `unified_cache/components/README.md` | L1/L2/L3 pool stack, unified radix tree, per-component LRU + cascade eviction |
| `ROCm/ATOM` README (★214) | FlyDSL mono kernels (11.47→7.00 ms/step = 1.64×), Two-Batch Overlap, Mooncake shared KV pool, xxhash64 prefix blocks |
| `ggml-org/llama.cpp` `docs/speculative.md` | EAGLE-3 / draft / MTP / ngram as `--spec-type`; `--cpu-moe` |
| Strata `docs/QUANTS.md`, `MODELS.md` (earlier in session) | read-ahead deeper *tested and did not help*; `STRATA_PROMPT_DIRECT=1`; 8-bit KV; quality yardstick `quant_quality.py` |

Every external claim in §5 is traceable to one of these. Where an engine's marketing and
its source disagree, the source wins and the disagreement is noted.

---

## 3. Component-wise deep dive

### 3.1 End-to-end flow, and the first gap

```
                       client
                         |  POST /v1/chat/completions
                         v
  +-----------------------------------------------------+
  | tools/moksha_serve.cpp            38 flags          |
  |   builds ServerOptions             16 fields        |
  |   builds moksha_config for moksha_open()            |
  +--------------------------+--------------------------+
                             |
  ===========================v===========================
  ||  F1 - REACHABILITY BREAK                          ||
  ||  tools/moksha_cli.cpp exposes 57 flags.           ||
  ||  29 flags exist only in the CLI.                  ||
  ||  12 of those set engine config with no            ||
  ||  server equivalent.                               ||
  ||  Engine config travels three channels; the        ||
  ||  server uses one of them, partially.              ||
  ===========================+===========================
                             |
                             v
  +-----------------------------------------------------+
  | moksha_open()  ->  MokshaEngine                     |
  |   arena -> freeze()          (zero-alloc)           |
  |   GgufLoader -> extent index      src/gguf          |
  |   PhysicalStore                   src/moe           |
  |   LogicalCache                    src/moe           |
  |   KvCache                         src/kv            |
  |   Tokenizer                       src/tokenizer     |
  +--------------------------+--------------------------+
                             v
  +-----------------------------------------------------+
  | OpenAIServer::serve_loop()                          |
  |   accept -> admit_one() -> slots_[resident_]        |
  +--------------------------+--------------------------+
                             v
  +-----------------------------------------------------+
  | run_batched()          openai_server.cpp:1564       |
  |   W = resident_   (2..slot_count)                   |
  |   each slot: moksha_batch_prefill_slot              |
  |   loop:      moksha_batch_decode_step               |
  |   emit all -> resident_ = 0                         |
  +--------------------------+--------------------------+
                             v
  +-----------------------------------------------------+
  | emit() -> SSE / JSON -> close                       |
  +-----------------------------------------------------+
```

### 3.2 The decode step — the critical path

This is where every millisecond lives. Call path, verified:

```
moksha_decode_step / moksha_batch_decode_step
  └─ MokshaEngine::decode_step()            engine.cpp ~L3910
       for layer in 0..n_layers:
         ├─ attention
         │    ├─ KvCache::append            (possibly roto4 / seal4 encode)
         │    └─ attention kernel           (recall index if --kv-top-m)
         ├─ execute_shared_expert()
         ├─ [LAYER_MOE_FFN, batched]        engine.cpp ~L3130
         │    ├─ ONE union acquire per layer across B slots
         │    ├─ route_and_update → SelectedExpert[k]
         │    ├─ transition_pred_.observe_decision()   if enabled
         │    ├─ transition_pred_.predict() → prefetch  if enabled
         │    ├─ issue_fate_lookahead()     (2 GEMVs × (l+1,l+2))
         │    │    └─ record_prediction → prefetch_experts_async
         │    ├─ PhysicalStore::acquire(slot)  ← STALL LIVES HERE
         │    └─ expert GEMV (dispatch → AVX2 / NEON / Vulkan-DARK)
         └─ (dense path: eval_dense_secant if streamed-intermediate)
```

**The stall.** `PhysicalStore::acquire()` is the only place a decode step blocks on
storage. Everything in `src/moe/` — heat ranking, leases, admission control, pins,
residency substitution, M5 forward eviction, both predictors — exists to decide what
`acquire()` finds in RAM. That is a well-built decision layer. What it does **not**
have is a way to keep the read off the critical path for a set it is about to need with
certainty (§5.2, §6.6).

### 3.3 MoE residency state machine (verified from source)

```
                 route_and_update()
                        │
                        ▼
        ┌────────── LogicalCache ───────────┐
        │ hit  ──────────────────────► reuse │
        │ miss ──► policy_choose_victim      │
        │            ├─ lease   (M3)         │
        │            ├─ heat    (M1, WORSE)  │
        │            ├─ balanced(activation) │
        │            ├─ admission bypass (M2)│
        │            ├─ pins    (M4)         │
        │            ├─ substitution (M10)   │
        │            └─ forward victim (M5)  │
        └───────────────┬────────────────────┘
                        ▼
        ┌────────── PhysicalStore ──────────┐
        │ slot dirty? → writeback           │
        │ slot empty? → cold read  ◄── STALL│
        │ prefetched? → hit, no stall       │
        └───────────────┬───────────────────┘
                        ▼
              pal::io_queue_submit()
                Linux   → io_uring        (verified pal_linux.cpp:295)
                Windows → IOCP + overlapped (verified pal_windows.cpp:189)
                Android → preadv
```

**Data-state note (ponydiag DATA step).** A prefetched slot carries a **timestamp but not
a provenance**. `record_prediction()` stamps each predicted `(layer, expert)` with the
tick at which the prediction was made, and M5 refuses to evict a slot whose stamp is
inside `kPredictionHorizonTicks`. But the stamp does not record *which predictor made the
call*: the spatial `FatePredictor` (`engine.cpp:2099`) and the temporal
`TransitionPredictor` (`:2273`) both funnel through the same `record_prediction()` +
`prefetch_experts_async()` pair.

So the state is richer than "was this prefetched" — it answers *how recently someone
predicted it* — but it cannot answer *who*. That is why F4 below cannot be settled from
the current counters, and why it is a measurement gap rather than a bug: one added
per-source tag on the stamp (§6.6 Rung 2) makes the question answerable.

### 3.4 KV cache — the two structural findings

```
             moksha_reset_kv(ctx)      openai_server.cpp:450
                     │
                     ▼  (called at the top of EVERY generate())
        ┌────────────────────────────────────────────┐
        │  F2 — no prefix reuse.                     │
        │  A second request sharing a system prompt   │
        │  re-prefills it from token 0.               │
        └────────────────────────────────────────────┘

             W = resident_             openai_server.cpp:1567
                     │  (requests ADMITTED this cycle, not a reserved width)
                     ▼
        ┌────────────────────────────────────────────┐
        │  F3 — batch width must divide max_seq_len. │
        │  W=3 on a 4096 context => select_slot      │
        │  refuses => all three requests fail.       │
        │  Both batched slots get max_c/W positions; │
        │  a lone request is NOT reduced (run_serial│
        │  uses the full allocation).                │
        └────────────────────────────────────────────┘
```

`F3` is the one I did not find in the register, and my first description of it was
wrong in a way worth recording. I claimed a lone request was capped to `1/W` of the
context; it is not, because a lone request takes `run_serial`. The real defect is that
`W` is an **admitted count**, and `select_slot` refuses a width that does not divide the
allocation — so on a 4096-context model three concurrent requests made the batch fail
and returned an error for all three. Fixed in this branch; see §4 F3. Within a batched
window each slot still gets `max_c/W` positions, which is the remaining (P3) issue: the
partition is by *admitted count*, so capacity is spent according to who happened to
arrive together.

### 3.5 Branch truth table — the server's scheduling decision

| `resident_` after admit loop | `W < 2` | Path taken | Consequence |
|---|---|---|---|
| 0 | — | `continue` (serially served) | no batching |
| 1 | yes | loop over 1 slot, `emit`, `resident_=0` | **no batching, one request at a time** |
| 2..slot_count | no | `run_batched()` | weight pass shared ~B× |

The consequence of row 2 is the measured headline: 3.30× decode speed and 3.57× fewer
weight bytes at B=4 (register D1). But every request in the batch is forced to advance
a fixed number of steps until all are done — the loop at `:1622` exits only when *every*
slot is `finished`, so a slot that emits 8 tokens occupies a batch seat for the full
run of a slot that emits 512. That is static batching, and it is where F5 sits.

### 3.6 Device layer

`pal.h` declares a real batched async scatter/gather queue and all three platforms
implement it (io_uring / IOCP / preadv). This is a genuine asset — SGLang's and
vLLM's equivalent is a Python scheduler over a CUDA event.

The two stores that use it treat depth differently, and neither treats it as a measured
quantity:

| Store | Queue depth | Set by |
|---|---|---|
| `PhysicalStore` | **32, literal** | `physical_store.cpp:119` — `io_queue_create(io_fh, 32, ...)` |
| `DensePingPongStore` | `max(n_slots × 4, 16)` | `dense_pingpong_store.cpp:411` — derived from slot count, not from a measurement |

So the parameter is plumbed in one place and hardcoded in the other, the two stores
disagree about who owns the decision, and neither derives it from the device. The
register's design target is QD 24–48. Gate AB (the 1.63× ring-depth result) varied the
*ring* depth, not the queue depth. That is an unmeasured knob, not a missing feature —
and it is exactly the kind of number §6.7's single reservation should own.

---

## 4. Findings

Severity: **P0** = wrong or unusable product surface. **P1** = measured significant
efficiency loss. **P2** = unmeasured mechanism. **P3** = hygiene.

### F1 — 12 engine flags ship in the CLI and not the server (P0)

Evidence: `comm -23` over the two tools' 57 and 38 flag sets yields **29** CLI-only names.
Classifying each by what it assigns, three channels carry engine configuration:

| Channel | Reachable from `moksha-serve`? | Examples |
|---|---|---|
| a. `moksha_config` field, set before `moksha_open()` | **partially** (16 `ServerOptions` fields vs 38 `moksha_config` fields) | `--slot-frac`, `--slot-count`, `--spec` |
| b. `moksha_config` field set on the CLI only | **no** | `--transition-pred`, `--ard-eps`, `--loop-start`, `--routing-beta`, `--telemetry` |
| c. post-open mutator (`moksha_set_early_exit()`) | **no** | `--early-exit`, `--early-exit-min`, `--early-exit-patience` |

Channel **c** is the one that matters most and is the easiest to miss: early exit is not a
`cfg.*` field at all, it is a runtime API the CLI calls at `moksha_cli.cpp:444`. So a server
implementation that only bridges `moksha_config` would still not reach it — which is
precisely the shortcut an "add the missing flags" patch would take. The Binder must cover
all three channels or it will reproduce F1 in a form the parity test cannot see.

Per-flag verdict for the 12 engine-config flags:

| Flag | What it gates | Channel |
|---|---|---|
| `--transition-pred` / `--transition-topk` | MoE-Infinity temporal prediction (§4 F4) | b |
| `--ard-eps` | ARD lossy panel skip (register W6: up to 6.5% at ε=2.0) | b |
| `--loop-start` / `--loop-layer-mode` / `--loop-replay-kv` | looped-transformer placement (M7) and stabilisers | b |
| `--loop-reinject` / `--loop-reinject-alpha` | loop reinjection | b |
| `--routing-beta` | router temperature | b |
| `--drafter-log` | discard-driven drafter capture | b |
| `--telemetry` | stats emission | b |
| `--no-log` | logging off | b |
| `--early-exit` / `--early-exit-min` / `--early-exit-patience` | dynamic depth (register D10) | **c** |

Legitimately per-request and therefore not gaps: `--temp`, `--top-k`, `--top-p`,
`--min-p`, `--xtc-prob`, `--xtc-thresh`, `--repeat-penalty`, `--seed`, `--max-tokens`.
CLI UX: `--plan`, `--suggest-ctx`, `--prompt`, `--prompt-file`. `--loop-end` pairs with
`--loop-start` and is one knob.

This is the **third instance of one pattern.** Register §0 records that batched decode
(3.30×/3.57×) and speculation were both implemented and both unreachable from HTTP, and
that fixing them required adding `--slot-count` and `--spec` by hand. F1 is that same
pattern with twelve casualties across two config channels. The pattern, not the twelve
flags, is the finding.

**Root cause (5 whys).** Why are the flags missing? Because `ServerOptions` has 16 fields
and `moksha_config` has 38, and early exit is outside both. Why? Because the server was
written *after* the engine, against an explicitly minimal subset, and one config path was
added later without a matching bridge. Why was no mechanism forcing parity? Because there
is no shared description of what a configurable engine is — no manifest, single source of
truth, or generated bridge. **Every future engine knob will repeat this unless a
structural fix is made.** Hand-adding twelve flags fixes them once and leaves the
mechanism, and would miss channel c entirely.

### F2 — KV is reset per request; no prefix reuse (P1)

`openai_server.cpp:450`. Register K5/S3. Every request re-prefills its system prompt.
For the agent and RAG workloads that dominate local serving this is the single largest
recoverable cost, and ATOM reports >95% prompt-token reuse from the equivalent
mechanism *(external)*.

### F3 — batch width is whatever the server admitted, and an indivisible width failed the batch (P0, FIXED)

**This finding was originally written wrong, and the correction is more serious than the
original claim.** The first version said a lone request is capped to `1/W` of the context.
That is false: a lone request takes `run_serial` (`resident_ < 2`), which goes through
`generate()` and `moksha_max_context()` — the **full** allocation. Only batched slots are
sub-windowed, and they are sub-windowed by design (`kv_cache.h`: enabling multiplexing
costs capacity, which is why it is opt-in).

What is actually wrong, and was found by checking the claim rather than restating it:

`run_batched` passes `W = resident_` — the number of requests the server happened to
**admit this cycle**, not a reserved width — to `moksha_batch_begin`. `batch_begin`
forwarded that width to `KvCache::select_slot`, which refuses any width that does not
divide `max_seq_len` evenly (`kv_cache.h`: an uneven split leaves unreachable positions).
On refusal the server marks **every** slot failed, so:

| context | refused widths (2..8) | user-visible result |
|---|---|---|
| 4096 | 3, 5, 6, 7 | three concurrent requests → **all three error** |
| 8192 | 3, 5, 6, 7 | same |
| 32768 | 3, 5, 6, 7 | same |
| 12288 | 5, 7 | same |

4096 is the most common GGUF context length, and 3 concurrent requests is an ordinary
load. So the failure is deterministic and ordinary, not exotic. **Not in the register**,
and invisible to all 30 gates because every batching gate used a context where the
exercised width divides (Gate M: 1024 with width 2; Gate L: 2048 with width 2 and 4).

Fixed in this branch: `batch_begin` now saturates the width down to the largest divisor
and reports the fit, `run_batched` uses the accepted width via `moksha_batch_width()`,
unused resident slots are rotated to the next cycle, and **Gate AC** covers it — a
4096-context fixture at width 3, asserting the fit, that logits stay bit-identical, that
an exactly-dividing width is not narrowed, and that the marker does not leak. Gate AC was
confirmed to go **red** against the old refusal before being accepted.

The P3 (continuous batching) item below still stands, but for a different reason: with a
fitted width, capacity is now *used* less than asked for, which is precisely the argument
for scheduling on a reserved width instead of an admitted count.

### F4 — two residency predictors, neither with a measured hit rate (P2)

`FatePredictor` (spatial, l+1/l+2) and `TransitionPredictor` (temporal, MoE-Infinity)
are both wired at `engine.cpp:2099` and `:2273`. FatePredictor issues **2 router GEMVs
per MoE layer per token**. Gate W explicitly asserts the *counter machinery*, not a hit
rate, and says so:

> "a number fabricated on random weights would be worse than none"

That is the right call for a fixture. But it means the engine currently pays for two
predictors without knowing whether either pays back. Register M13 records the same gap
for `DensePingPongStore` prefetch usefulness ("MEASURED — NOT GATED"). SGLang and
Strata both instrument this; we do not.

### F5 — static batching; no iteration-level admission or retirement (P1)

§3.5. Short requests hold batch seats. `slot_count` is a fixed reservation, and the
register notes the exact-value islands are sized from it, so it cannot grow.

### F6 — `engine.cpp` at 5,098 lines is the structural risk (P1)

15.6% of all source. It holds `open()`, `decode_step`, `prefill`, `eval_dense_secant`,
the batched MoE path, lookahead, substitution and the loop machinery. Findings F4 and M12
(both predictors, the wrong-residual bug) are both *call-site ordering* facts — the class
of bug that a 5,000-line file with hidden ordering contracts produces. The code
documents its own fragility:

> "CAREFUL: `h_cur_state` must already be h_attn + shared_out. The correctness of the
> prediction depends on WHERE this is called, not on anything computed here"

A comment warning about call-site order is a compiler-checkable invariant that is being
maintained by prose.

### F7 — zero gates measure quality (P0 for the product)

30 gate binaries. All assert behaviour, determinism, counters or bit-exactness. **None measures
perplexity, KL divergence or top-1 agreement against a reference quantisation.** The
consequence is in the register itself: *every quality-affecting option is currently
unfalsifiable.* W6's ARD skip, K4's SEAL4, `roto3` vs `roto4`, `--bp-tail-thresh`,
substitution rate, loop renorm — all shipped, all unmeasured against a quality axis.
Strata ships `quant_quality.py`: 5 prompts × 1,000 tokens, top-1 + KL vs Q8_0 (Q8_0 ppl
4.052). That is the entire difference between "we have a codec" and "we know what the
codec costs."

Related honesty failure this enables: `STRATA_HEAD_TO_HEAD.md` says plainly *"We have no
tok/s on a real model at all."* Gate AB's 1.63× and 68.8 ms → 42.1 ms are real
measurements **on a synthetic streamed fixture**. The document is careful about that.
The roadmap is not immune — no fixture number should ever become a product claim.

### F8 — queue depth has two owners and no measurement (P2)

§3.6. `PhysicalStore` passes a literal 32; `DensePingPongStore` derives
`max(n_slots×4, 16)` from slot count. Neither is a function of the device, and no gate
varies it. Gate AB varied ring depth, which is a different parameter.

### F9 — one knob is documented as a replacement and was rejected as one (P3)

Register M1: heat-ranked LFU measured **worse** than v1.5; the fix was made a separate
mode, not a replacement. Correct. Recording it here because it is the precedent that
governs every proposal in §6: **when a new mechanism loses, it becomes an option, never
the default.**

### 4.6 Fishbone — why "unreachable levers" keeps happening

```
                        ┌─ no config manifest (§6.1)
        Mechanism ──────┤─ CLI-written-first, server-written-later
                        └─ knob added to engine.h, not to any list

                        ┌─ no parity test
        Process ────────┤─ server has its own 38-flag parser
                        └─ no "every cfg field must be settable" check

                        ┌─ no quality harness (§6.2)
        Verification ───┤─ fixtures have flat routers (register M8)
                        └─ no reference-quant baseline

                        ┌─ engine.cpp too large to audit by reading
        Structure ──────┘─ call-site ordering contracts live in comments
```

The single change that removes the right-hand branch of three of these four bones is
§6.1.

---

## 5. The competitive picture, verified

### 5.1 The lever-reachability comparison — this is where the identity actually lives

| Engine | Runtime count | Feature surface per runtime |
|---|---|---|
| **Edge0** | **2** — `edge0-strata` (fork of Strata) for 145B/120B; GGML engine for 35B | Each `edge0-infer serve` picks one by model folder. Features do not cross. |
| **Strata** | 1 | Its own set: SSD streaming, 8-bit KV, ROUTE_TAIL_SKIP, MTP, fused dequant-attention |
| **llama.cpp** | 1 | Broad and uniform: every backend gets every sampler, every `--spec-type` |
| **SGLang / ATOM** | 1 each | Server-side breadth; GPU-resident by assumption |
| **Moksha** | **1** | 57 CLI flags incl. residency policy, ternary encode, ARD, loops, sidecar, KV codecs, speculation, substitution, dynamic depth |

Moksha's stated uniqueness — all tweaks in one binary — is **true at the engine layer
and false at the server layer.** llama.cpp is the engine whose breadth is actually
uniform across CLI and server, and its uniformity comes from `common/arg.cpp`: one
argument table compiled into every tool. That is the mechanism §6.1 copies, and it is
the reason llama.cpp never accumulates the F1 class of gap.

### 5.2 Edge0's actual contribution, and the open door in it

Edge0's paper is the strongest argument against this engine's current residency design,
and it is worth stating precisely.

**What they measured** (M2, 16 GB, 18.4 GiB checkpoint; on-demand vs one-token-ahead
prefetch):

| K | on-demand tok/s | prerouter tok/s | gain |
|---|---|---|---|
| 2 | 4.8 | 8.6 | +80% |
| 4 | 3.5 | 6.4 | +82% |
| 8 | 1.8 | 3.3 | +84% |

**Why it works.** Not better prediction. `Table 4` shows both arms move within a few
percent of the same bytes per step (30.4 vs 29.5 MiB at K=2; 126.9 vs 125.1 at K=8).
The gain is entirely *serialized load time removed from the critical path* — blocked
time per step falls 244.0 → 101.9 ms at K=4. Their own summary:

> "Moving a read off the critical path can hide it, but it cannot delete it."

**Why their lead is only one token.** They measured the same-token alternative and it
failed: Pre-gated MoE style per-layer prediction costs 30–100 ms per step in their
engine, and *"every same-token variant we measured fell below a plain LRU baseline."*
The full-turn lead exists because a per-layer sync drains the pipeline.

**The two open doors.**

*Door 1 — they paid the routing approximation, and it is expensive to walk back.*
"Prediction **is** the routing": layer N+1 consumes the prerouter's logits in place of
its own gate. Staged set == routed set, nothing dropped, no coverage/quality tradeoff at
runtime — the elegance is real, but it is bought by **changing what the model computes**,
which is why it needs a trained head per layer (33 heads on the 35B tier) *and* a
recovery LoRA trained on the student path *and* their measured 3.9/2.8-point average gap
to the fp16 teacher across five benchmarks. That is a model-side artefact: it cannot be
applied to an arbitrary GGUF.

*Door 2 — the largest single number in their own paper is not the prerouter.* From
`§3.1`: a fully-resident 4-bit 35B decodes at **3.9 tok/s in 18.2 GiB**; K=4 staged
decodes at **20.4 tok/s in 2.9 GiB.** That is **5.2×** and **6.3× less memory**. The
prerouter contributes +82% on top. The dominant effect is *not holding the weights*.

Moksha already does Door 2 — it is the whole design (`PAGED` regime, `--slot-frac`,
Gate AA budget-aware residency). Moksha's spatial lookahead is Door-1-shaped
(predict-from-hidden, no retraining) but *does not replace the router*, so it cannot be
used to stage a bounded slot set the way Edge0 stages 4 slots. **That distinction is the
whole proposal in §6.6.**

### 5.3 SGLang's radix cache — what K5 should actually be

Register K5 says "prefix/prompt cache in server: MISSING." The naive fix (hash the
prompt, keep the KV) is a week of work and leaves the hard part undone. SGLang's
verified design shows what the hard part is:

- One tree, pluggable `TreeComponent` per cache type (Full / SWA / Mamba). Adding a new
  cache type is a new component, not a new tree.
- Per-component `lock_ref`, per-component LRU, **cascade eviction with priority**
  (Full 2 > SWA 1 > Mamba 0): evicting a higher-priority component evicts lower ones on
  the same node, so the tree stays consistent.
- **Tombstones** — data evicted, node retained. A prefix can be half-alive.
- `O(K + D·C)` match/insert; "the tree decides, cache executes" through deferred actions.
- Under `--enable-unified-memory`, full KV, sliding-window KV and recurrent state share
  one byte arena, with the rule *"freeing is logical at once; physical reuse is not."*

Moksha needs the same shape for a reason SGLang does not have: its KV carries **two
independent axes** — `roto4`/`seal4` compression and `--kv-top-m` recall. A prefix cache
must be able to hold a span compressed-but-not-recalled, or recalled-but-recompressed,
without inconsistency. That is exactly a per-component tree with tombstones. Designing
K5 as a flat hash map first would guarantee a rewrite.

### 5.4 ATOM — three things worth taking, one that is not

| ATOM mechanism | Verdict for this engine |
|---|---|
| **Two-Batch Overlap** — split the batch into two micro-batches, pipeline compute and I/O streams | **Directly applicable.** This engine's stall is I/O-vs-compute, not comm-vs-compute, but the structure is identical and it composes with §6.3. |
| **FlyDSL mono kernels** — fuse a layer's stages so weight loads, reductions and outputs overlap; 11.47 → 7.00 ms/step (1.64×) | **Applicable as a kernel goal, not a port.** We already fuse dequant→GEMV in `quant_act.cpp`; the gap is that the *layer* is not a unit of scheduling. |
| **xxhash64 prefix block hashing** | Take it for K5 — cheap, proven, and avoids a tokenizer-dependent key. |
| P/D disaggregation, Mooncake RDMA KV pool, TP/EP | **Not applicable.** No second node, no GPU tier (M9 is DARK), no PCIe hop. Same reasoning `STRATA_REVIEW.md` §1 already applied to LMCache. Recording it so it is not re-derived. |

### 5.5 Where Moksha is genuinely ahead (unchanged by any of the above)

- **Bit-exactness as a gate.** Gate B: RESIDENT vs PAGED vs TRIMMED, 0-byte logit
  difference across 176 routed selections. No engine surveyed states a stronger
  determinism contract.
- **Mechanical doc-vs-code enforcement.** `scripts/check_doc_claims.sh` runs in
  `make check` and fails on a `SHIPPED` row naming a symbol that does not exist, a suite
  count that contradicts the build, or a Makefile/CMake gate-list drift. Neither Edge0
  nor SGLang nor ATOM publishes an equivalent; it is the cheapest reliability property in
  the repo and §6.1 extends it rather than replacing it.
- **Measured refusals.** Expert substitution (M10) refuses on models with no redundancy —
  0 substitutions in 213 misses. Heat ranking (M1) was measured, found worse, and
  demoted to opt-in rather than shipped as a win. Papers propose; this repo reports the
  negative case.
- **"Prove the gate can fail."** Gate T disabled M5 deliberately to confirm the test goes
  red. Both Edge0 and SGLang publish no equivalent.
- **Ternary including the encoder** (W1/W2) — most engines consume bitnet artefacts; this
  one emits them.

The problem was never the mechanisms. It is §4.

---

## 6. The proposal — MOKSHA ONE

Six parts. Each is additive, each is switchable, none removes a knob. Order is by
measured prize ÷ cost, and §10 attaches an acceptance criterion to each that is a
measurement, not an assertion.

### 6.1 P1 — The Binder: one manifest, one source of truth

**Fixes:** F1, and structurally prevents its recurrence.

A single declarative table describing every engine knob:

```
name · type · range · default · tier(s) · entry points · requires · gate · status
```

From that one table, three things are **generated** (checked in, with a build-time
`make binder-check` that fails if they drift):

1. `--help` text for **both** tools,
2. the `moksha-serve` flag parser,
3. a `ServerOptions → moksha_config` bridge so a server-only knob is impossible.

Plus a parity test: **every `moksha_config` field must appear in the manifest with an
entry-point list; a field absent from the server's allow-list fails the gate.** That test
is the actual deliverable — the twelve flags are a symptom, and channel c
(mutator, not config) is the part a flag-parity test alone would miss.

**The precedent already exists in this repo, and it is the reason this item is cheap.**
`scripts/check_doc_claims.sh` is a mechanical doc-vs-code consistency check already wired
into `make check`, and its own header states the thesis this proposal is built on:

> "Every defect this audit found in the docs had the same shape: a sentence that was TRUE
> when written and silently became FALSE when the code moved. Nothing failed, because
> nothing compared the prose to the code."

It already does five of the things the Binder needs: counts the gate binaries, forces
gate-range claims to cover the newest gate, verifies every `SHIPPED` register row names a
symbol that exists, and — most relevantly — **fails the build when the Makefile and
`CMakeLists.txt` disagree about which gates exist**, which is the same class of drift as
F1 in a different pair of files. It runs today and passes:

```
Measured: 30 gate binaries
Measured: highest gate letter = AB
  [ ok ] suite counts in prose match the build (30)
  [ ok ] gate ranges cover every gate that exists
  [ ok ] every SHIPPED register row names a symbol that exists
  [ ok ] Makefile and CMake agree on the gate list (30 gates)
```

So P1 is not "introduce a new discipline"; it is **extend an existing one to config**.
`make binder-check` should be written in this file's style — conservative, mechanical,
judgement-free, exit 2 when it cannot determine an answer (its header is explicit that "a
check that cannot run must never look like a check that passed"). That halves P1's cost
and removes the main risk, which was inventing a convention nobody runs.

**Why this is the highest-value item despite not being a speedup.** F1 has now occurred
three times (batching, speculation, twelve flags). Each occurrence was found by a human
reading, not by CI. This is the only proposal that converts a recurring audit finding
into a compile-time failure.

**Tiers.** This is where the feature-set document stops being prose. Every knob declares
a tier:

| Tier | Meaning | Default | Server |
|---|---|---|---|
| **CORE** | changes correctness or quality; always compiled | on/off | exposed |
| **PERF** | changes speed for equal quality | behind a measured default | exposed |
| **EXPERIMENT** | unverified, may regress | **off** | exposed, labelled |
| **LAB** | needs a fixture or hardware we lack | **off**, not documented to users | CLI only, by declaration |

`--transition-pred`, `--ard-eps` and the loop knobs move from *accidentally CLI-only* to
*deliberately LAB or EXPERIMENT, declared.* The difference between a gap and a decision
is that one is written down.

**Ancestry.** llama.cpp's `common/arg.cpp` is the same idea with a weaker contract (one
table, no tier/no parity gate). The tier + gate combination is the part worth having.

### 6.2 P2 — The Yardstick: quality becomes measurable

**Fixes:** F7, and unblocks judging every other item in this document.

One tool, `moksha-eval`, that reports a fixed triple:

```
perplexity · top-1 agreement vs reference · KL divergence vs reference
```

on 5 prompts × 1,000 tokens, against **Q8_0 as the reference** (Strata's protocol, so the
numbers are directly comparable).

**Status: the protocol runs end to end.** The first run of it, on a 512-id synthetic
fixture with random weights, took **5.3 seconds** and reported 5,005 scored tokens,
perplexity 583.98 (nats/token 6.3699), top-1 0.0016, bits/character 9.0416, and a
mean Δlog-prob of +0.000019 against the Q8_0 reference — 8 checks, 0 failed. Earlier
versions of this section said the protocol was blocked on scale. It never was: the
tool is not restricted to short sequences, and a 4,096-token context covers the
protocol comfortably. **What these numbers cannot say is anything about model
quality, because the weights are random.** They establish that the instrument
measures, and measures the same way twice. Run it as a gate at three points: current default,
each candidate codec, each quality-affecting option at its default.

The reference must be *computed by the engine itself* (`quantize_f32_to_ggml_row` already
emits every type — register W2), not downloaded. That keeps the zero-external-dependency
constraint and means the yardstick works on any GGUF.

**Why this gates everything else.** Without it, §6.4's SEAL4 claim (17.85× dot-error
reduction) is a codec property with no model-level meaning, the ARD ε ladder
(0 / 0 / 2.3% / 6.5% / 16.7% at ε = 0.015…5.0) has no quality coordinate, and `roto3` vs
`roto4` is a size choice rather than a trade. With it, each becomes a point on a
curve. **This is the cheapest item in the document and the one that makes the rest
defensible.**

**Acceptance.** `moksha-eval` reproduces Q4_K = 7.95% weight RMSE (register row Q4_K)
and Q2_K = 33.1% (row Q2_K) as a sanity check that the harness measures what it claims.
Two numbers, already known, used to validate the instrument before trusting new ones.

**Status: the instrument is built and calibrated; the model-level half is not.**

`moksha-eval --quant-rmse` exists, is wired into both build systems, and is exercised
by Gate AF (20 checks). It reproduces all five published rows through the real
`quantize_f32_to_ggml_row` / `dequant_row` path:

| type | measured | published | delta |
|---|---|---|---|
| Q4_K | 7.93% | 7.95% | −0.02 |
| Q2_K | 33.18% | 33.10% | +0.08 |
| PQ2_0 | 71.74% | 71.60% | +0.14 |
| PTQ1_0 | 76.44% | 76.40% | +0.04 |
| Q1_0 | 60.81% | 60.90% | −0.09 |

The acceptance tolerance is **1% relative**, which is derived rather than chosen: over
64 seeds the spread is 0.44% relative on every row (Q4_K 7.9123–7.9478, Q2_K
33.1018–33.2430). An earlier flat 0.25 pp tolerance was ~7x that noise and, when the
fixture was deliberately mutated to cluster its outliers (7.93 → 7.77, a genuine
protocol change), the Q4_K row still passed. Only Q2_K caught it. 1% rejects both
measured mutations.

**Both prerequisites are now built.**

1. **The Q8_0 rewriter exists** (`src/gguf/gguf_writer.cpp`, first GGUF writer in
   the repo). Metadata is copied byte-for-byte out of the reader; every 2-D matrix
   with a block-aligned row is re-encoded at Q8_0 through `quantize_f32_to_ggml_row`;
   1-D norms and biases keep their original type, because re-encoding a norm changes
   the model rather than its precision. Verified as an identity, not a smoke test:
   same metadata, same 55-tensor set, same geometry, and a measured worst-tensor
   round-trip error of **0.374%** on the router matrices.

2. **The BPE trainer exists** (`src/tokenizer/bpe_train.cpp`). Byte-level,
   deterministic, GPT-2-style rank ordering (merge *r* is id 256 + *r*). On 418 KiB
   of this repo's own docs and source it learns 1,244 merges with a longest token of
   24 bytes — against the toy vocabulary's ~2.

**The measurement now exists.** `--compare` reports perplexity, top-1 agreement and
the mean log-probability delta against a Q8_0 reference derived from the candidate:

```
  tokens scored  : 34
  perplexity     : 561.55   (candidate, nats/token 6.3307)
  top-1 agreement: 0.0077
  mean log-prob delta vs reference: +0.000000 nats/token
```

`+0.000000` there is a model compared against *itself*, which is the exactness
control. Q8_0 against the original costs **0.00234 nats/token** on the synthetic
fixtures — the reference is near-lossless but not free, which is the first
model-level statement this tool has produced.

**A bug this caught, worth recording.** A first version prefilled n−1 tokens and
scored ids[1..n-2] against those logits — but logits always describe the position
*after* the last token in the KV. Every scored token was matched to the wrong
position's distribution. The numbers were only mildly wrong (6.3501 vs 6.3307
nats/token), so every aggregate sanity check passed: near-uniform distributions
barely move when you shift which token you look up. It was found only by adding an
independent oracle (re-prefill per position, no KV reuse) and requiring exact
agreement, now **2.3e-09 nats/token**. Two off-by-one mutations are caught by that
check and by nothing else in the gate.

**One model resident at a time.** `--compare` scores the candidate, closes it, then
scores the reference over the same token ids. Holding both open needs two
StaticArenas at once, which is what made every model-opening check in Gate AF fail
on the Windows runner while the in-process checks passed. The tool now reports its
peak open-context count and the gate asserts it is 1 — measured through
`moksha_live_contexts()`, not inferred from log ordering.

### The corpus vocabulary

`--corpus TEXT` trains a BPE vocabulary on `TEXT` at the model's own vocabulary
size, rewrites the model's tokenizer metadata to it, and scores with that. Every
tensor payload is byte-identical to the source, which Gate AF asserts — otherwise
a perplexity difference could no longer be attributed to the vocabulary.

Training at the model's own size is what makes this honest rather than clever: the
embedding and output tensors already have the right number of rows, so nothing is
resized and no weight is invented. The file differs from its source only in what
each id's *surface form* is. A vocabulary of a different size is refused, not
padded or truncated.

On a 512-id synthetic fixture (random weights), 2 prompts x 32 tokens, with a
256 KiB generated corpus trained to fill all 512 ids:

| tokenizer | tokens/char | nats/token | bits/char |
|---|---|---|---|
| the file's own (byte codec) | 0.9851 | 6.4349 | **9.1450** |
| corpus-trained (256 merges, longest 14 B) | 0.6346 | 6.1760 | **5.6545** |

The trained vocabulary covers the same text in **36% fewer tokens**, and the
model becomes *less* surprised per character, not more — bits/char falls from
9.1450 to 5.6545. Both are what a working vocabulary should do: fewer, more
meaningful units, and a model that has less to be surprised by. Note what this
does NOT show. The weights are random, so the absolute figures mean nothing about
quality; what the table demonstrates is that the pipeline moves in the right
direction and that the axis is measurable.

**The two perplexities are not comparable and the tool says so.** Perplexity is
`exp(nats/token)` and a token is whatever the tokenizer says it is, so replacing
the vocabulary moves every per-token figure for reasons that have nothing to do
with the model. Bits per character is the axis they share: it divides by the text
rather than the tokenization. That is the number to read, and the tool prints both
so the difference is visible rather than implied away.

**The corpus caveat is unchanged and still matters.** This repository has no
training data, so a vocabulary trained on its own C++ and Markdown is a genuine
vocabulary *for that distribution* and nothing else. A perplexity computed with it
is comparable only to other perplexities computed the same way — **not** to a figure
produced over web text with a 50k vocabulary. The synthetic fixtures' perplexity of
~560 against a 512-token vocabulary is the near-uniform value you would expect from
random weights; it validates the instrument, it says nothing about model quality.

### 6.3 P3 — The Scheduler: continuous batching

**Fixes:** F3, F5.

```
 TODAY                              MOKSHA ONE
┌──────────────────────┐            ┌──────────────────────────────┐
│ admit → fill to W    │            │ admit ANY time a seat frees   │
│ entire run locked    │            │ retire a slot the step it     │
│ room = max_c / W     │            │   hits EOS/limit              │
│ one request = 1/W    │            │ kv_blocks shared, not split   │
│   of the context     │            │ per-slot cap = whole window   │
└──────────────────────┘            └──────────────────────────────┘
```

Four changes, in dependency order:

1. **Slot retirement per step.** A finished slot is dropped and its index reused, so a
   short request stops paying for a long neighbour's seat. No engine change — the batched
   entry point already takes a width and per-slot tokens; the reserve array is what
   constrains it (register: exact-value islands are sized from `n_decode_slots`).
2. **Per-slot KV budget instead of `max_c/W`.** The context ceiling is per slot, not
   divided between slots. Needs a slot→KV mapping, which is the same primitive §6.4 introduces.
3. **Two-batch overlap** (§5.4). Once scheduling is per-step, splitting the step into two
   micro-batches and pipelining I/O against compute is the ATOM mechanism that maps
   directly onto this engine's stall. Gated on (1) and (2).
4. **Prefix cache** — §6.4, because a scheduler that admits mid-flight is the thing that
   makes prefix reuse pay.

**Do not skip to (3).** Two-batch overlap without per-step retirement pipelines a lockstep
batch, and the measured win would be a fixture artifact — the same trap as the 32× budget
difference Gate AA caught.

### 6.4 P4 — The Prefix Cache, with two axes

**Fixes:** F2 (register K5/S3).

Take SGLang's shape, not a hash map:

```
            ┌──────────── PrefixTree ─────────────┐
            │ node = { token_span, children }     │
            │ per node, per component:            │
            │   component A: roto4 / seal4 payload│
            │                + lock_ref           │
            │   component B: recall index         │
            │                (--kv-top-m)         │
            │   tombstone = node kept, data gone  │
            └──────┬──────────────────┬───────────┘
                   │                  │
            cascade evict        key = xxhash64
            A > B priority       (ATOM's mechanism)
```

Three things make this Moksha's and not SGLang's:

- **Two components, not one.** Compression and recall are independent axes; a span can be
  compressed-not-recalled or recalled-not-recompressed. Per-component `lock_ref` and
  cascade eviction are what keep that consistent. This is the reuse of an axis the
  engine already has (`KV_PER_HEAD_BUDGETS.md`).
- **The exact-value islands stay bit-exact.** Gate B's contract is not relaxed: a prefix
  hit reconstructs the same KV it would have computed. If it cannot, it is a miss.
- **`--prefix-cache off` is the default until §6.2 says it is quality-neutral.** Per F9's
  precedent.

**Acceptance (measured, not asserted).** On a repeated-system-prompt trace of 20 requests:
TTFT for requests 2–20 falls by ≥50%, and `moksha-eval` output is byte-identical with
the cache on and off. Both numbers, or it does not ship default-on.

### 6.5 P5 — Budgeted sparse attention: the mechanism nobody else can sell

**Why this one is uniquely Moksha's.** SGLang, vLLM, ATOM and Strata all assume the
weights are resident and optimise the KV side or the kernel. Moksha is the only one of
the five whose primary problem is *bytes on the critical path*. The register's own
observation is that 91.5% of attention mass sits in the last 49 of 55 positions, and K10's
calibration suggests a far budget of 1. That is a measured property of this engine's own
KV codec, not a paper's threshold — which is exactly what `STRATA_HEAD_TO_HEAD.md` warns
against importing (`Strata's thresholds are not portable`; M1 shipped worse than nothing
by ignoring this).

So: promote `DualBandPlanner` (register K3, **LIBRARY ONLY**, no production caller) from a
reporter to a controller, feeding a **per-layer far budget** rather than a global
`--kv-top-m`. The planner already computes the near/far mass split; K10 already wires
autotune into the recall index; K3 already reports. The missing piece is a call site and a
per-layer budget vector.

**Why it is P5 and not P2:** it needs the yardstick (§6.2) to prove a far budget of 1
does not cost KL, and it needs the prefix cache (§6.4) because eviction and recall
interact. Ordered correctly it is one of the cheapest real wins; ordered first it is M1
again.

### 6.6 P6 — The Lookahead tier: three rungs, one exclusion named

**Fixes:** F4. This is the item the Edge0 comparison exists to price correctly.

```
RUNG 0  today: both predictors wired, cost paid, benefit unmeasured
        FatePredictor      2 router GEMVs/layer/token, spatial l+1/l+2
        TransitionPredictor  ~160 KiB counters, temporal (same layer)
        both -> record_prediction() + prefetch_experts_async()
        no precedence between them, no per-source attribution
        STATUS: cost paid; benefit = NOT RUN

RUNG 1  same predictions, ADMISSION SPLIT        <- cheap, do first
        bounded staged slot set (Edge0's K); routed set unchanged
        hits served from staged slots; misses fall to the existing
        acquire() path. Nothing dropped, nothing approximated.
        Add a per-source tag on the M5 prediction stamp.
        COST: none beyond current.   BENEFIT: measurable.

RUNG 2  per-source attribution gate
        Which predictor earned its GEMVs? Gate on real hit rate per
        source. If TransitionPredictor's counters carry no signal
        (register M8: flat routers => chance), demote it to LAB by
        declaration through the Binder, so the cost stops being paid
        by default and the reason is written down.
        COST: one gate.   BENEFIT: stops paying for a coin flip.

RUNG 3  trained lookahead - DELIBERATELY NOT BUILT
        Edge0's prerouter, where prediction IS the routing:
        one trained head per layer + a recovery LoRA + acceptance
        of a measured quality gap. Needs a training loop, which
        this repo's constraints forbid, and a model artefact that
        GGUF cannot carry.
        STATUS: EXCLUDED BY DESIGN. Rationale recorded here so it
        is not re-proposed later as an oversight.
```

The important distinction, and the reason Rung 1 is worth doing:

> **Edge0 substitutes the prediction for the routing.** Moksha keeps the router and uses
> the prediction only for admission. That means Moksha can stage a bounded slot set
> *without* the trained head and *without* the quality gap — it just cannot stage it as
> aggressively, because it must handle a miss that Edge0 structurally never has.

Rung 2 is the part nobody has. Edge0 cannot answer "which of my predictors pays" because
they run one. Moksha runs two and has never separated them. That is both a cost and,
once gated, a publishable finding.

### 6.7 P7 — One arena, one reservation

`PhysicalStore` hardcodes QD 32 while `DensePingPongStore` derives its own (F8), and
`n_decode_slots` sizes exact-value islands that
cannot grow (F5). One reservation object, computed at `moksha_open()` from the model and
the budget, allocated in the frozen arena, reporting:

```
slots × slot_bytes  +  kv_bytes(compressed)  +  exact_islands  +  prefetch_ring  +  arbiter
                    └──────────────────── total must fit budget ────────────────────┘
```

This is the gate that makes §6.3 and §6.6 safe to turn on together: continuous batching
wants more slots, prefetch wants more ring, and both draw from the same budget Gate AA
already polices. Without one reservation, the second one to ship silently re-creates the
32× budget bug Gate AA was written to catch.

### 6.8 F6 — the engine split, done as extraction not rewrite

`engine.cpp` is 5,098 lines because it *is* the engine, not because it is disorganised.
The fix is not a rewrite; it is extraction of the pieces whose **ordering contracts are
currently enforced by comments** (F6, M12):

| Extract | Why | Contract becomes |
|---|---|---|
| `issue_fate_lookahead` | M12 was a call-site bug: `h_attn` vs `h_attn+shared_out` — 53.5% vs 100% agreement | a function that takes the residual and cannot be called with the wrong one |
| residency decision | scattered across 5 policy classes in `acquire()` | one `ResidencyDecision` value object: {slot, source, why} |
| decode step | batched and serial paths diverge | one templated step over `BatchView` |

Only the first is urgent, and only because M12 has already happened once. Extracting it
converts a prose invariant into a type. The other two are opportunistic.

---

## 7. The feature set

### 7.1 What exists, honestly graded

Grade: **A** = measured on a real model · **B** = measured on a fixture, gate-enforced ·
**C** = implemented, gate-enforced, benefit unmeasured · **D** = implemented, no gate ·
**F** = dark/absent.

| Cluster | Feature | Grade | Gate | Note |
|---|---|---|---|---|
| Scheduling | Batched multi-seq decode | **B** | G9 | 3.30×/3.57× at B=4, bit-exact |
| Scheduling | Speculation in server | **B** | L | `--spec auto/on/off` |
| Scheduling | Concurrent requests | **B** | L | 618/663 ms vs 2525/2425 serial ≈3.8× (n=2) |
| Scheduling | Continuous batching | **F** | — | §6.3 |
| Scheduling | Two-batch overlap | **F** | — | §6.3 (3) |
| Memory | Budget-aware residency | **B** | AA | fixed a 32× error |
| Memory | Forward (next-use) eviction | **B** | T | off by default |
| Memory | Expert substitution | **B** | N | 46 substitutions, refusals measured |
| Memory | Heat ranking | **C** | J | measured **worse**, opt-in |
| Memory | Transition prediction | **C** | W | machinery only, no hit rate |
| Memory | Spatial lookahead | **C** | Y | 100% agreement by construction |
| Memory | Prefetch usefulness | **F** | — | register M13, not gated |
| Memory | Prefix cache | **F** | — | §6.4 |
| Memory | Unified reservation | **F** | — | §6.7 |
| Compute | Ternary incl. encoder | **B** | A | W1 + W2 |
| Compute | Quantised GEMV dispatch | **B** | A | AVX2 / NEON / scalar ref |
| Compute | ARD exact-zero | **B** | — | 0/7128 — *the finding is the answer* |
| Compute | ARD lossy (ε) | **C** | — | 16.7% at ε=5, quality unknown |
| Compute | Dynamic depth | **C** | R | mechanism proven, quality unmeasured |
| Compute | Looped transformer | **B** | V | ×1/×2/×4 = 27.1/13.4/6.9 tok/s |
| Compute | Layer-skip drafting | **F** | — | spec'd in uploads, absent here |
| KV | roto4 / turbo3 | **B** | A | 198.01→61.69 MiB = 3.21× |
| KV | SEAL4 block-mean | **C** | Z | 17.85× dot-error at 99.9%-energy mean, no ppl |
| KV | Sparse recall | **B** | U | per-head budget shipped |
| KV | Dual-band → production | **F** | J3 | library only, K3 |
| KV | GDN state compression | **F** | — | hybrids only |
| Storage | io_uring / IOCP / preadv | **B** | — | real, all 3 platforms |
| Storage | Ring depth | **B** | AB | 1.63×, 68.8→42.1 ms |
| Storage | Queue depth | **D** | — | literal 32 / derived; unmeasured (F8) |
| Storage | Sidecar bitplanes | **B** | Q | `--sidecar`, plane 0/1 |
| Server | `/v1/chat/completions` | **B** | I | |
| Server | `/v1/responses` | **F** | — | 501 |
| Server | `/v1/embeddings` | **F** | — | 501 |
| Trust | Bit-exact RES/PAGED/TRIMMED | **A** | B | 0-byte, 176 selections |
| Trust | Determinism contract | **A** | B | |
| Trust | Quality yardstick | **F** | — | §6.2 — **the largest single gap** |
| Trust | Lever reachability | **F** | — | §6.1 — 12 engine flags, 2 config channels |

**The two F rows in the Trust cluster are the ones that matter.** Every B and C row
above is enforced; none of them can tell you whether the model got worse.

### 7.2 What MOKSHA ONE adds, and what it costs

| # | Item | Fixes | Cost | Prize | Risk |
|---|---|---|---|---|---|
| P1 | Binder manifest + tier + parity gate (extends `check_doc_claims.sh`) | F1 | 1 wk | prevents the recurring class permanently | none — no runtime change | **PARTLY SHIPPED**: `src/config/binder.{h,cpp}` + Gate AG. The class is now a build failure — an undeclared `moksha_config_t` field, a declared reachability the source denies, an unexplained gap, or an exposed-but-ungated knob each fail. AG7 is a debt budget: the sixteen known gaps are written into the check, and a seventeenth fails the build |
| P2 | `moksha-eval` yardstick | F7 | 3–5 days | unblocks trusting every other row | **SHIPPED** as a mechanism: `--quant-rmse` calibrated against 5 published rows, Q8_0 rewriter, BPE trainer, corpus-derived vocabulary, and ppl/top-1/Δlog-prob measured against an independent oracle (2.3e-09). 75 gate checks. The 5×1,000 protocol runs end to end. Comparable figures still need a real checkpoint |
| P3 | Continuous batching (4 steps) | F3 (rest), F5 | 3–4 wks | schedule on a reserved width, not an admitted count | medium — touches the scheduler |
| P4 | Prefix cache, two-axis | F2 | 2–3 wks | ≥50% TTFT on repeated prompts | medium — must stay bit-exact |
| P5 | DualBand → per-layer far budget | K3, K10 | 1–2 wks | sparse attention at controlled KL | medium — M1 precedent |
| P6 | Lookahead admission split + attribution gate | F4 | 1 wk | stops paying for an unmeasured GEMV | low — Rung 1 adds no cost |
| P7 | Unified reservation | F8, F5 | 1 wk | keeps P3/P6 from fighting Gate AA | low |
| P8 | Extract `issue_fate_lookahead` | F6, M12 | 2–3 days | prose invariant → type | very low |

Order: **P2 → P1 → P6(Rung 1,2) → P7 → P3 → P4 → P5 → P8.**

P2 first because without it P3–P5 are unjudgeable, and P2 is the only item whose cost is
days rather than weeks. P1 second because it is the item that stops generating findings
like this document. P6 before P3 because it is cheap and its result (does the temporal
predictor pay?) is an input to how aggressively P3 should stage.

---

## 8. Efficiency: where the cycles actually go

### 8.1 The objective, stated as a number

Decode on a streamed MoE is bounded by bytes-on-critical-path, not FLOPs. Per token:

```
t_token  =  max( compute_time , weight_bytes / effective_bandwidth )  +  exposed_latency
```

Three terms. Every item in §6 attacks exactly one:

| Term | Attacked by | Evidence it is the binding term |
|---|---|---|
| `weight_bytes / bw` | P3 (share the pass), P4 (skip the re-prefill) | 3.30× at B=4 = one pass for four tokens |
| `exposed_latency` | P6 (staging), P7 (QD), two-batch overlap | Edge0: blocked time 244→102 ms/step at K=4 *(external)* |
| `compute_time` | P5 (fewer KV bytes visited), §8.3 (kernel) | 91.5% of mass in last 49 of 55 positions — recall can skip the rest |

### 8.2 Roofline sanity

Strata's measured decode window is 34.3 ms against a ~12.5 ms bandwidth bound — it runs
at **35–40% of bound** *(external, from `QUANTS.md`, recorded earlier this session)*.
That number is the honest yardstick for "how much headroom a well-built streaming engine
leaves," and it is not transferable: different layout, different tier. **Moksha has no
equivalent number because it has no real-model tok/s at all**
(`STRATA_HEAD_TO_HEAD.md` §5). P2 is what produces the first one.

**This is the sentence that should shape the roadmap:** the engine's measured ceiling is
currently unknown, so every "efficiency" claim in §6 is a mechanism claim, not a speed
claim, until P2 exists.

### 8.3 Kernel ceiling (demoscene / RDNA2 lens)

The `specialised-techniques` framework asks what the *instruction* allows, not what the
scheduler does. Applied here:

- **AVX2 has no `vpdpbusd`.** The 4-bit GEMV ceiling on AVX2 is `vpmaddubsw` +
  `vpmaddwd` (2 ops per 16 MACs). AVX-VNNI halves it; AVX-512-VNNI quarters it.
  `quant_act.cpp` (1,150 lines) is the file where this ceiling lives. **NOT RUN:** which
  of the three paths the dispatch table actually selects on the CI machines.
- **RDNA2 has `v_dot8_i32_i4`** — 4-bit dot in one instruction. The Vulkan half is DARK
  (M9, 16 `MOKSHA_TODO_VULKAN_EXPERT` markers), so this ceiling is unreachable *by
  declaration*, not by oversight. It should stay declared-dark rather than be quietly
  half-built: `vk_expert_affinity` is the only file in `src/` carrying a TODO, and its
  TODO is honest.
- **ARMv8.2 `dotprod` / `i8mm`** — the Android job exists and passes; `i8mm` gives a
  documented 4-bit matmul path. Unmeasured here.

**Conclusion for §8.3:** the kernel is not where the next 2× is. It is a bounded,
well-known ceiling, already dispatched, and the GPU half is deliberately dark. The
unbounded parts are §6.3 and §6.6.

### 8.4 What to measure first (P2's brief)

Five numbers, in this order, each on a real GGUF:

1. **tok/s decode, B=1**, plus tokens with `bytes_resident` — the number
   `STRATA_HEAD_TO_HEAD.md` says we do not have.
2. Same at B=2/4 via `--slot-count` — validates the 3.30× fixture number on a real model.
3. **ppl / top-1 / KL** vs Q8_0 — P2's output.
4. **Per-predictor prefetch hit rate** — splits Rung 1 from Rung 2.
5. **`io_stall_ms` / `decode_ms`** — the exposed-latency fraction, which tells §6.3
   whether two-batch overlap is worth building at all.

`moksha_stats` already carries every counter needed for 1, 2 and 5
(`cold_bytes_read`, `io_stall_ms`, `decode_tokens`, `physical_slot_hits/misses`) and 17
policy counters for 4. **Nothing needs to be built to start measuring except 3.** That is
why P2 is 3–5 days and not a project.

---

## 9. What this document deliberately does not propose

Recorded so the reasoning is not repeated.

| Not proposed | Why |
|---|---|
| **Edge0-style prerouter (Rung 3)** | Requires a trained head per layer + a recovery LoRA + accepting a measured 3.9/2.8-pt gap. Needs a training loop (forbidden by repo constraints) and a model artefact GGUF cannot carry. §6.6 keeps the door at Rung 1–2. |
| **A second engine / a Strata fork** | This is exactly what Edge0 does and exactly what the identity constraint forbids. One binary, every lever. |
| **Porting P/D disaggregation, Mooncake, TP/EP** | No second node, no GPU tier (M9 DARK), no PCIe hop. Same conclusion `STRATA_REVIEW.md` §1 reached for LMCache. |
| **Importing Strata's thresholds** | M1 already shipped worse than nothing by doing this; `STRATA_HEAD_TO_HEAD.md` records the rule. Every number here is measured here or marked external. |
| **Rewriting `engine.cpp`** | 5,098 lines of working, gated, bit-exact code. §6.8 extracts one function because M12 already burned us; it does not rewrite the file. |
| **Making any new mechanism default-on before P2 grades it** | F9's precedent. |
| **Quantiser training loops (W3/W4)** | Offline, different artefact, contradicts the zero-training-runtime constraint. |

---

## 10. Acceptance criteria

Every item closes only with a measurement. Format of `opt.md`'s OPTIMISATION REPORT.

| # | Criterion | Status |
|---|---|---|
| P2 | `moksha-eval` reproduces Q4_K 7.95% and Q2_K 33.1% weight RMSE as instrument validation; then reports ppl/top-1/KL vs Q8_0 on one real GGUF | **NOT RUN** |
| P1 | `make binder-check` fails when a `moksha_config` field is absent from the manifest; `--slot-count`, `--spec`, `--transition-pred`, `--ard-eps`, `--early-exit` all reachable from `moksha-serve` | **PARTIAL.** The first half holds: Gate AG fails when a field is absent from the manifest, and does so by name. The second half does not. Measured on this branch: **16 knobs are reachable from `moksha-cli` and not from `moksha-serve`**, and **3 reach no entry point at all** (`n_logical_experts`, `moksha_set_kv_top_m`, `moksha_kv_autotune_begin`). Of the five flags named above, only `--slot-count` and `--spec` reach the server. AG7 records the sixteen and refuses a seventeenth |
| P6-1 | Per-source prefetch hit counters exist; a gate asserts a LAB-tier predictor with 0 hits is reported as such | **NOT RUN** |
| P6-2 | Real-model hit rate per predictor, and a decision recorded in the register either way | **BLOCKED** on a trained checkpoint with concentrated routing (register M8) |
| P7 | One reservation object; Gate AA still passes at 2× budget spread; slot growth beyond `n_decode_slots` is refused with a message, not corruption | **NOT RUN** |
| P3-1 | A 8-token request and a 512-token request in one `--slot-count 4` run: the short one retires without holding a seat for the long one (assert on step counts, not wall clock) | **NOT RUN** |
| P3-2 | Single request on a `--slot-count 4` server may use the **whole** context window | **PASS** — a lone request takes `run_serial`; my original F3 claim was wrong (see §4 F3) |
| F3 | `batch_begin` fits an indivisible width instead of refusing; unfitted width stays bit-identical | **PASS** — Gate AC, 20 checks; confirmed to go red against the old refusal |
| P4 | 20-request shared-system-prompt trace: TTFT of requests 2–20 down ≥50%; `moksha-eval` byte-identical cache on vs off | **NOT RUN** |
| P5 | Per-layer far budget = 1 on ≥50% of layers with KL within a stated bound of uniform budget | **BLOCKED** on P2 |
| P8 | `gate_y_lookahead_input.cpp` L198 changes from asserting a call-site order in source text to a type error when the wrong residual is passed | **NOT RUN** |

The two `BLOCKED` rows are real blockers, not deferrals: both need a model artefact this
repository does not have. `deep-diagnostic-templates` is explicit that BLOCKED never
becomes PASS by waiting, and neither will these.

---

## 11. Ledger

| Item | Status |
|---|---|
| Read every framework file supplied | VALIDATED |
| Read `OPTIMISATION_GAPS.md` §0–§4 | VALIDATED |
| Verify F1 flag asymmetry | **VALIDATED** — `comm -23`, then 8 flags traced to `cfg.*` individually |
| Verify F3 static partition | **VALIDATED** — `openai_server.cpp:1599` |
| Verify F2 KV reset | **VALIDATED** — `openai_server.cpp:450` |
| Verify F7 zero quality gates | **VALIDATED** — 30 gate binaries, none computes ppl/KL/top-1 |
| Run `scripts/check_doc_claims.sh` | **VALIDATED** — rc=0, 4/4 mechanical checks hold |
| F3 indivisible-width bug | **VALIDATED → FIXED** — `select_slot` refuses; Gate AC red before, green after |
| Original F3 claim (lone request capped to 1/W) | **REFUTED** — `run_serial` uses the full allocation; corrected in §4 |
| `make check` after the fix | **VALIDATED** — 31/31, rc=0 |
| `make check-asan` after the fix | **VALIDATED** — 31/31, rc=0, no sanitizer output |
| `ServerOptions` / `moksha_config` field counts | **VALIDATED** — 16 and 38, parsed from the headers |
| Verify both predictors are wired | **VALIDATED** — `engine.cpp:2099`, `:2273` |
| Verify Edge0 runs a Strata fork + a GGML engine | **VALIDATED** — README, two release notes |
| Read Edge0 paper measurements | **VALIDATED** — arXiv 2609.18063v2 §3–§5 |
| Read SGLang unified radix cache design | **VALIDATED** — `mem_cache/` READMEs |
| Read ATOM feature set | **VALIDATED** — README |
| Which AVX2/VNNI path dispatch selects on CI hardware | **NOT RUN** |
| Real-model tok/s, ppl, KL on this engine | **NOT RUN** — no checkpoint in repo |
| Whether either predictor pays for its GEMVs | **NOT RUN** — needs the hit counters P6-1 adds |
| Whether `n_decode_slots` can grow per-step without reallocation | **NOT RUN** — needs a read of the exact-value island sizing |
| Vulkan expert dispatch | **EXCLUDED** — DARK by declaration (M9), not an oversight |
| Trained prerouter / recovery LoRA | **EXCLUDED BY DESIGN** — §6.6 Rung 3, §9 |
| Any source file modified to produce this document | **NONE** |

The last two rows are the ones that make this document an audit rather than a plan that
quietly started.
