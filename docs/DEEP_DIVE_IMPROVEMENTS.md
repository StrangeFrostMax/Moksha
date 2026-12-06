# Moksha Deep Dive — Ten Rounds of Adversarial Self-Review

**Date:** 2026-12-01 · **Baseline commit:** `ef3c945`
**Method:** ten rounds. Each round states a position, then the *next* round attacks it. Where a
claim could be measured, it was measured. Where it could not, it is marked unverified rather than
asserted — that is the failure mode this project has repeatedly paid for.

> **Measurement caveat, stated once and meant everywhere below.** The sandbox used here is a
> **2-vCPU Xeon with 1 physical core (2 SMT threads), no AVX-VNNI, 3.6 GiB RAM.** Every number in
> this document is indicative of a *ratio* between two binaries on identical hardware, never a
> claim about laptop or phone throughput. Anything that would need a real device is marked
> **BLOCKED**.

---

## The measured baseline

Same model, same thread count, same prompt, both binaries built here.

Model: `Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf`, 55.88 MiB, 24 layer passes/token, 91.13 M params.

| | Moksha | llama.cpp | ratio |
| :--- | ---: | ---: | ---: |
| **Decode, 1 thread** | 50.5 tok/s | 107.2 tok/s | **2.12× slower** |
| **Decode, 2 threads** | 75.6 tok/s | 156.3 tok/s | **2.07× slower** |
| **Prefill, 1 thread** | 267 tok/s | 427 tok/s | **1.60× slower** |
| **Prefill, 2 threads** | 493 tok/s | 732 tok/s | **1.48× slower** |

Thread scaling, 1→2 threads: Moksha **1.49×**, llama.cpp **1.46×**. *Threading is fine.* The
deficit is per-core compute, and it is remarkably stable at ~2.1× — which points at one dominant
cost rather than many small ones.

**Correctness on this model is still broken** (carried over, unresolved):

```
llama.cpp : The French government has been working with the French government
Moksha    : The capital of France is a capital letter 'A' and the capital of the capital
```

Reproduced today on a fresh sandbox. This outranks every performance item below.

---

## Where the time actually goes

`gprof`, `-pg` build, single thread, 202-token prompt + 64 decode steps:

| % self | routine | calls | interpretation |
| ---: | :--- | ---: | :--- |
| **24.1%** | `avx2_gemv_rows` | 193,568 | the projection GEMVs |
| **18.4%** | `attention_decode` inner lambda | **8,092,416** | ≈ 40× per (layer, head, step) |
| **8.0%** | `mamba2_step` | 2,208 | 92 calls/token = 24 layers × ~3.8 |
| 4.7% | `avx2_madd_lloyd4_block32` | 13,999,872 | ROTO4 KV multiply-add |
| 1.9% | `avx2_dot_roto4` | 6,999,936 | KV dot |
| 1.4% | `dot_rotated_q_key` | 8,092,416 | one per head per step |
| 1.4% | `avx2_madd_roto4` | 6,999,936 | KV madd |
| 0.9% | `madd_rotated_value` | 8,092,416 | one per head per step |

Two facts fall out immediately.

1. **Attention machinery is ~38% of runtime on this model** (18.4 + 4.7 + 1.9 + 1.4 + 1.4 + 0.9),
   against 24% for all the GEMVs. It is called once per head per layer per token — 8.09 M times
   for a 24-layer, 24-head, 63-step run — and it is not the GEMV code, so kernel micro-optimisation
   of `gemv_rows` alone can never recover the 2× deficit.
2. **The batching that would erase most of that traffic already exists.** `parallel_gemv_qkv`
   computes Q, K and V together; the profile shows the KV path still reaching `attention_decode`
   per head. Round 1 below is about closing that gap.

---

## Round 1 — "The problem is the GEMV kernels; port llama.cpp's quant dot products."

**Position.** 24% self time in `avx2_gemv_rows`; the obvious move is to lift ggml's
`vec_dot_q4_K` (203 KB of hand-tuned x86 in `ggml-cpu/arch/x86/quants.c`) into Moksha.

**Attack (Round 2's rebuttal).** Read Moksha's `gemv_vnni.cpp` first. The Q4_K path is already a
**4-row fused microkernel** using `_mm256_maddubs_epi16` + `_mm256_madd_epi16` with F16C scale
conversion and a single `hadd` per super-block — structurally the same algorithm as ggml's best
x86 path, and it amortises the activation load across 4 rows where ggml's classic `vec_dot` does
not. A naive port would plausibly be *slower*. **This round's position is withdrawn.**

**What survives the attack.** Two narrower claims, both checkable:

- **R8b — q8_K zero-fill is dead.** Every Q4_K *and* Q5_K super-block has `d = 0 ⟺` its 32
  `qs` bytes are all zero, and a zero quant is algebraically zero regardless of the activation.
  `gemv_rows_mask256` already carries `exact_zero_mask` for this and the kernel already tests
  `(exact_zero_mask >> b) & 1ULL`. But it is capped at the first 64 blocks (`if (b < 64 && ...)`).
  At `d_model = 768` that is 3 blocks — fine. At Qwen-235B width it silently stops skipping and
  pays full price on the cold tail. Make it a runtime-length mask. Cheap, provable, no numeric
  change (zero is zero in every accumulation order).
- **R8c — activation requantisation may be redundant.** `prepare_act_for_weights` calls
  `quantize_q8_K` once per *weight consumer*: `wq`, `wk`, `wv`, `wo`, `ffn_gate`, `ffn_up`. For a
  standard dense layer, five of the six quantise the **same `h_norm_` buffer**. If each costs
  ~0.5–1% of a token, that is ~3% for nothing. **Unverified which streams actually duplicate** —
  measure before touching it; the fused-QKV path may already share.

---

## Round 2 — "Attention traffic is the real cost; batch it."

**Position.** 8.09 M inner-lambda calls means per-head-per-token invocation. Batch the GEMVs for
Q/K/V across *layers* or at least guarantee one fused pass, and cut the call overhead plus the
repeated gather of the same activation.

**Attack (Round 3).** The call *count* is not the cost — `gprof` counts are inflated by inlining
boundaries, and the lambda is 18.4% because it does the actual QK^T and AV· softmax work over the
KV span, not because it is called 8 M times. The KV span at 63 steps is only ~63 entries. Batching
harder fixes nothing; **the cost is that attention on a parallel-hybrid layer runs a full
attention pass alongside a Mamba-2 scan for every layer**, when the hybrid design intends the two
to share one activation read and one residual write.

**What survives.** The measurable part is narrow and still worth doing:

- **R3a — the four KV helpers are called once each per head per step** (`dot_rotated_q_key`,
  `madd_rotated_value`, `axpy`-style accumulate). They share `q_buf_` and walk the same ring. A
  single fused `attention_head()` that takes the ring once would cut 3 call boundaries and one
  index recompute. Est. **3–6%**, needs measurement.
- **R12b — op-count parity is unmeasured.** llama.cpp achieves the same arithmetic in ~60% of the
  time. Until somebody counts *instructions retired* on both (none of the tools here do; `perf` is
  absent, `gprof` cannot reach that resolution), every micro-optimisation below is a guess about
  where the remaining ~40% sits. **This is the single highest-value missing instrument in the
  project** — see R10.

---

## Round 3 — "The kernels are register-bound; use AVX-512."

**Position.** Drop the 4-row fusion to 8 rows, or use wider registers.

**Attack (Round 4).** **AVX-512 is a hard project constraint** — README, `Zero-AVX512/AMX Purity
Gate` in CI, and the mobile/Android targets. Proposing it is proposing to delete a headline
guarantee. **Killed.**

**What survives — and it is the strongest single finding of this review.**

> **R8a — There is no GEMM on the attention-projection path.** The GEMV tile loop in
> `parallel_gemv` walks `tile_idx → rows`, and *every tile re-reads the whole activation vector*.
> For a 768×768 Q4_K projection that is 768 rows × 384 B = **294 KiB of weights** touched per
> call: comfortably inside L2, so the leak is tolerable *today*. But at Qwen-235B width
> (`d_model = 8192`, a 2048-row quarter-tile per thread) the weight slab per tile is **1 MiB** and
> the activation is re-read per tile from L2/L3. This is exactly the regime the project claims to
> target — *"disk-streamed MoE on <16 GB laptops"* — and there the tile-per-activation-read
> pattern converts every projection into an L3-bandwidth problem.
>
> `moksha_gemm_batch_rows` exists in the dispatch table (`avx2_gemm_batch_rows`, `FusedGateUpFn`)
> and **`parallel_gemv` does not use it.** At prefill (many tokens, same weights) the right shape
> is one weight read, N token columns. Today prefill re-reads weights per token.

**Recommendation:** route the multi-token path through the existing batch entry point before
writing one new kernel. This is the highest-ratio performance change available and requires no new
SIMD code — the primitive is already there and already gated.

---

## Round 4 — "Prefill is what users feel; make it fast first."

**Position.** A 200-token prompt at 267 tok/s = 757 ms before the first output byte. Optimise
prefill.

**Attack (Round 5).** Measured: prefill is **1.5–1.6× slower**, decode **2.1× slower**. Decode is
the worse regression and it is the one that continues for the whole generation. **Deprioritised —
correctly, but note it only wins 0.2× of the gap.**

**What survives.** Prefill and decode need *different* fixes, and the project has conflated them:
prefill is weight-read-bound and wants R8a (one weight read, N tokens); decode is
activation-latency-bound and wants the batch-1 GEMV kept narrow. A single "make the kernel faster"
backlog cannot serve both. **Split the roadmap by regime.**

---

## Round 5 — "ROTO4 KV is costing us 10%; make FP16 the default."

**Position.** ROTO4 + its helpers are ~9.7% of runtime; FP16 was 85 tok/s vs 74 for ROTO4 at the
same context (measured earlier this session). Default to FP16.

**Attack (Round 6).** 85 vs 74 was a **cold-page-cache artefact** — the first run of a file pays
disk faults. Warm, repeated runs gave FP16 514 tok/s prefill / 85.0 decode, ROTO4 484 / 80.9,
TURBO3 343 / 70.9 — a real but far smaller spread, and ROTO4's whole reason to exist is **4× less
KV RAM**, which is the binding constraint on the phones this project targets. Defaulting to FP16
to win back 5% decode while 4×'ing KV residency is a bad trade on the hardware that matters.

**What survives.**
- **R9b — the telemetry oversells.** The banner prints `Substitution: hits 0 / scanned 0 …
  (NOT bit-exact when hits > 0)` and a full `ARD v0.2 Panels` block for a 24-layer dense model
  where those subsystems cannot fire. **Every number in the summary for this model is structurally
  zero**, which trains readers to ignore the block — including the numbers that do matter.
  Suppress panels that are inapplicable, and say *why* they are zero.
- **R9a — no benchmark harness.** There is no `tools/moksha_vs_ref` that produces the table at the
  top of this document. Every ratio in this review was hand-assembled, which means **the project
  cannot detect a 2× regression**. README publishes `390.7 tok/s` figures with no committed script
  that reproduces them.

---

## Round 6 — "The architecture table's hardcoded constants are latent correctness bugs."

**Position.** `parse_model_hparams` hardcodes geometry for at least ten architecture families:

```c
llama4     : no_rope_stride = 4;   swa_window = 8192;
minimax    : gdn_layer_stride = 8;  // "M1/M2: 7 linear GDN : 1 Full Attention"
qwen2/2moe : rope_neox = true;      rope_freq_base = 1e6f;
gemma*     : act_kind = GELU;       rope_neox = true;
deepseek_v4: router_func = SIGMOID;
```

and **none of these is overridden from GGUF metadata later** — `grep` for assignment to those
fields outside the arch chain returns nothing. So a Qwen2 whose file says `rope_theta = 10000`
gets `1e6` because of its *name*.

**Attack (Round 7).** Most of those are correct for the released checkpoints and metadata keys are
inconsistent across producers (`rope_theta` vs `rope.freq_base` vs per-arch), so "read the file"
is not free. Agreed — but the asymmetry is indefensible: the code already reads
`llama.rope.freq_base` elsewhere, and `swa_window`/`gdn_layer_stride` have per-arch GGUF keys that
are simply ignored. **The rule should be: metadata wins where the key exists, the constant is the
fallback.** Today it is inverted for every family above.

**Concrete risk:** `minimax: gdn_layer_stride = 8` is a *hardcoded layer interleave*. If any
MiniMax variant ships 3:1 instead of 7:1, Moksha silently classifies the wrong layers as
recurrent — the exact "fluent but wrong" failure this codebase has already paid for twice.

**Recommendation:** a `Gate` that, for every registered family, asserts each hardcoded default
either (a) has a metadata key that overrides it, or (b) is marked `ONLY_DEFAULT` with a comment
naming the checkpoint it was verified against. Cheap, and it turns a category of silent-wrongness
into a build failure.

---

## Round 7 — "The correctness bug is a one-line NEOX error."

**Position.** Falcon-H1 `rope_neox = true` is set; everything else was fixed in the last round-
and-a-half. Corr 0.6518 with `rank(upstream argmax) == 1` means we are close. Find the one line.

**Attack (Round 8).** Ragged. Correlation 0.65 with the right argmax rank is *consistent* with a
small numeric error, but the generated text diverges after two tokens — which is what a large,
systematic error looks like once it passes through softmax twice. **The honest statement is that
the location is unknown**, and the previous round's lesson applies: do not re-assert a diagnosis
that has not been rebuilt from scratch. Two specific things are untested and should be next:

- **R1a — `attention_decode` on a parallel-hybrid layer.** `LayerAttnKind::ATTN_AND_MAMBA2` runs
  full attention *and* a Mamba-2 scan. The profile shows `attention_decode` firing on every head
  of every layer (8.09 M = 24 layers × 24 heads × ~14 per step-multiple). If the hybrid layer is
  executing attention where upstream computes only Mamba-2, or vice versa, the result is exactly
  "fluent, correlated, wrong". **Check the per-layer kind trace against the upstream graph, not
  against the logits.**
- **R1b — the 288-byte lesson applies to numerics.** Diffusion of a bug across many suspected
  sites wastes rounds. Dump *one* layer's intermediate tensors (post-norm, q, k, v, `wo`, `ssm_out`,
  residual) from both implementations for a **single token** and diff them. The first tensor that
  differs is the answer; correlation is not.

---

## Round 8 — "iOS support."

**Position.** Three platforms (Linux/Windows/Android) but not iOS, on <12 GB phones.

**Attack (Round 9).** iOS has no `mmap`-friendly cold-page story, no `.so` semantics, and Apple
kills long-running background compute. Supporting it is a new PAL plus new CI plus new
distribution, for a platform where an LLM app is foreground-only anyway. **Deferred with
prejudice** — not because it is unworthy but because it competes with a 2× performance deficit and
an open correctness bug for the same effort.

**What survives.** The *reason* to want mobile coverage is real: the whole design thesis is
"disk-streamed MoE on phones", and **there is no committed benchmark on a phone**. R9a (harness)
should include an Android device run, not just desktop.

---

## Round 9 — "Cut scope: the repo is 57 K lines of C++ with 40 design docs."

**Position.** `src/vm/engine.cpp` alone is 5,349 lines; `docs/` is 12,234 lines across 40 files;
`tests/` is 14,783. The surface is outgrowing the team. Prune.

**Attack (Round 10) — and this round largely wins.** Pruning is the wrong first move, and there is
a concrete counterexample in the tree: **`clang-21.1.7-py3-none-any.whl` is committed** — a 40 KB
Python wheel whose entire content is `clang/cindex.py` + 5 metadata files, **referenced by nothing
in the repository.** That is 40 KB of accidental artefact, and the repository has no `.gitignore`
rule that catches wheels. `.gitignore` already excludes `*.gguf`, `build/`, `*.o` — adding `*.whl`
is one line and prevents the class.

But the broader claim — "the codebase is too big" — does not survive scrutiny: 37 gates, 518
passing checks, and two real bugs caught by them (the Kimi-K2/`attn_v` regression and the
`add_bos_token` bug) *during this session*. The tests are earning their keep. **The docs are not
paying rent in the same way** — 40 files, several superseded, with no index that marks which are
historical. `docs/` needs an index and a status column, not deletion.

**Conceded:** the single-file `engine.cpp` at 5,349 lines is a genuine review hazard. Two rounds of
this review could not confidently trace one code path through it. That is a maintainability cost
that will eventually become a correctness cost.

---

## Round 10 — "The project needs fewer features and more measurement."

**Position — the closing position, which most of the above converges on.**

Every round above had to *construct* its own evidence. That is the finding. Specifically:

1. **No reference harness.** The measured 2.07×/2.12× gap at the top of this document took a
   llama.cpp clone, two builds, and manual table assembly. Nothing in the repo would have told
   anyone the gap existed.
2. **No op-count or cycle attribution.** `perf` is unavailable in this environment; `gprof` gives
   function shares but cannot distinguish "24% in GEMV because it is slow" from "24% because it is
   called 193,568 times". A `#ifdef MOKSHA_PROFILE` build with per-phase counters (GEMV bytes,
   attention head-steps, KV bytes touched, q8 quantisations) would answer in one run what took
   this entire document.
3. **No regression gate on throughput.** CI probes that `moksha-bench` *runs*, not that it is fast.
   A committed baseline with a fail threshold (e.g. >10% slower than the checked-in number, on a
   fixed synthetic model) is the only thing that stops the 2× from becoming 4×.

---

## Priorities — what to do, in order

| # | Item | Kind | Evidence | Effort | Expected |
| ---: | :--- | :--- | :--- | :--- | :--- |
| **1** | Falcon-H1 correctness: single-token per-layer tensor diff vs upstream | correctness | text diverges after 2 tokens | M | unblocks the headline claim |
| **2** | Per-phase profiling build + committed benchmark harness with baseline gate | infrastructure | this doc took hand-assembly | M | makes every item below measurable |
| **3** | Route multi-token path through `moksha_gemm_batch_rows` | performance | `parallel_gemv` re-reads activation per tile; batch primitive unused | M–L | largest prefill win, no new SIMD |
| **4** | Metadata-over-name precedence for `swa_window` / `gdn_layer_stride` / `no_rope_stride` / `rope_freq_base` | correctness | hardcoded, never overridden | S–M | removes a silent-wrong class |
| **5** | `exact_zero_mask` beyond 64 super-blocks | performance | `if (b < 64 && ...)` in `gemv_vnni.cpp` | S | large-model cold-tail only |
| **6** | Fuse the four per-head KV helpers | performance | 8.09 M calls, ~38% of runtime | M | est. 3–6%, needs measure |
| **7** | Suppress inapplicable telemetry panels; add a phase breakdown | observability | `Substitution`/`ARD` are structurally 0 on dense models | S | stops readers ignoring the block |
| **8** | Audit duplicated `quantize_q8_K` per weight consumer | performance | `prepare_act_for_weights` called per GEMV | S | est. ~3%, unverified |
| **9** | `.gitignore` `*.whl`; remove `clang-21.1.7-py3-none-any.whl`; `docs/` index with status | hygiene | 40 KB unreferenced artefact; 40 docs unindexed | S | — |
| **10** | Android device benchmark in CI | infrastructure | thesis is phones; no phone number exists | L | **BLOCKED** here |

**Effort:** S ≤ half a day, M ≤ 3 days, L = week+.

---

## What this review did *not* establish

Stated plainly, because the failure mode this project keeps hitting is confident claims from thin
evidence:

- **No op-count comparison** exists, so "the kernels are 2× slower" is *not* proven — only that
  end-to-end decode is. The cause could be kernel throughput, call overhead, or a 1.9× extra
  arithmetic count in the layer graph. R2's `ATXN` suggestion is how to settle it.
- **No laptop or phone measurement.** 2 vCPU, 1 physical core, no AVX-VNNI. The streaming and
  MoE-side claims in the README — which are the project's actual differentiator — were **not
  exercised at all**, because no MoE checkpoint small enough to fit here was available.
- **The 4-row Q4_K kernel was read, not benchmarked** in isolation. The microbenchmark compiled but
  hashed a garbage weight buffer and segfaulted; that is a harness bug, and the kernel's absolute
  GB/s remains unknown.
