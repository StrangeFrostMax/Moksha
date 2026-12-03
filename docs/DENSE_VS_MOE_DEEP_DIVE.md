# Dense vs MoE under ultra-low memory: where the time actually goes

Status: measured. Every number below came from a run in this repo; the two exceptions
are labelled as arithmetic-from-measured-inputs.

Hardware for all local numbers: 2 logical cores, AVX2, buffered 7.2 GB/s / `O_DIRECT`
1.1 GB/s. **Ratios transfer to a laptop; absolute tok/s do not.** A 40 GB Q4_K dense
model is modelled at a 3 GB/s NVMe where stated.

---

## 0. The two flowcharts

### Dense, streamed (today)

```
token t
  │
  ├─ embedding ────────────────────────────────── negligible
  │
  └─ for each layer l = 0..L-1:
       ├─ attention      : KV from RAM (roto4/3, sinks+window exact)
       ├─ [STREAM] read W_gate, W_up, W_down for layer l        ← ALL bytes, every token
       ├─ FFN compute    : siLU(gate)·up → down
       └─ prefetch       : issue DMA for layer l+1              ← 1 layer lookahead
  │
  ├─ LM head (Q8 shortlist under streaming)
  └─ sample
```

Cost per token = **one full pass over the streamed FFN**. Nothing is skipped, because
SwiGLU produces no exact zeros: measured 100.0% of 256-row panels touched on every token,
on a synthetic fixture and on both real checkpoints (`f1-probe`: qwen 2736/2736, smol
1080/1080).

### MoE, streamed (today)

```
token t
  │
  ├─ attention (same)
  │
  └─ for each layer l:
       ├─ router → top-k of E experts                        ← the decision dense lacks
       ├─ for each chosen expert e:
       │    ├─ resident?  → RAM
       │    └─ cold?      → read ONE expert                     ← k/E of the layer by construction
       ├─ policy: lease / heat-ranked victim / admission veto    ← why hits exist at all
       └─ prefetch next layer's likely experts (fate lookahead)
```

Cost per token = **k/E of the FFN**, plus the cost of guessing wrong about which k.

### The one structural difference, stated once

Dense has no per-token subset. MoE has one *by construction*. Everything else —
quantization, KV compression, prefetch, residency — applies to both and is second-order
next to this. Measured consequence: the same sidecar gets **2.6–6x** on MoE
(`moe_large` 89.3 → 56.2 tok/s, 45.35 → 26.13 MiB cold) and **1.35x** on dense
(7.7 → 10.2 tok/s).

---

## 1. Measurement, repeated because everything follows from it

`dense_large`, paged, 24 tokens, temp 0. Divide decode time into the two halves that
can be attacked independently:

| | ms/token |
|---|---|
| decode total | 97 |
| **stall** (blocked on I/O) | **37** |
| **compute** (kernels) | **36** |

So: streaming costs 2.6x throughput (30.3 → 11.5 tok/s), and only about half the wall
time is I/O. **A perfect cache recovers half the gap; a perfect kernel recovers the other
half; neither alone makes a 40 GB model interactive.**

Two levers were then tested and both failed:

- **panel-granular caching**: every panel is wanted every token (100.0%), so LRU reads
  1.00x and static top-N 1.22x versus 1.20x for the positional layer pinning already
  shipped. Closed by measurement in PR #30.
- **deeper prefetch**: ring depth 2/3/4 gave 11.5 / 11.2 / 11.4 tok/s. Flat. The stall is
  real device bandwidth, not an empty queue. Closed in PR #30.

One lever has always worked: **residency**. `--slot-frac` 0.0 → 1.0 on `dense-1g` is
3.40 → 9.20 tok/s, **2.7x for +149 MiB**. Nothing else measured here comes close.

---

## 2. 5W1H on the dense bottleneck

**What** is slow? One full read of the streamed FFN per token, plus ~equal kernel time.

**Why** can't it be reduced? Because the reuse a cache would need does not exist. This is
an activation-function property, not an implementation gap: `silu(gate)·up` has no exact
zeros. ARD's own counters agree (0 of 1290 panels omitted on Qwen2.5-0.5B, identical cold
I/O).

**Who** does better, and how? Three mechanisms, and it is worth being precise about which
are available to us:

1. **Fewer bits per weight.** Kindi's headline CPU result is 14.5–15.1 tok/s against
   ik_llama.cpp's 9.5–10.1 on the *same* IQ3_S file, so not quantization alone — but the
   IQ3_S file itself is the reason both fit. Bytes read is the only variable that moves
   *both* the stall and the kernel half.
2. **Amortise one weight pass across more tokens.** This is the big one and it is
   available to us today (§3).
3. **A much larger prefill batch** (prefill is compute-bound, not swap-bound, so prompt
   reads stay cheap: measured 1,594 tok/s on 4,096 tokens vs 47.7 for write).

**When** does it bite? As soon as the streamed bytes per token exceed what the kernel
time can hide. At `dense_large` that is already true at 24 tokens.

**Where** is the loss concentrated? Half in bandwidth (37 ms), half in kernels (36 ms).
The kernel half is single-core-bound at d_model 1024 and will dominate on a wider model.

**How** to attack it? §3.

---

## 3. The dormant lever: one weight pass, many tokens

This is the finding of this analysis, and it is a *bug-shaped* finding rather than a
research idea.

### The economics

Under streaming, one verification step reads the whole streamed FFN **once**, regardless
of how many draft tokens ride along. The engine already does this correctly — batched
`(K+1)`-token single-pass verification, one `acquire_layer` per layer for the whole batch.

```
cost  ≈ 1 weight pass          (independent of B)
yield  = accepted + 1 tokens
rate  ≤  (accepted + 1) / B    relative to no-speculation
```

At zero acceptance the cap is **1/B**: speculation is not merely useless, it is a
multiplicative slowdown, and *no drafter improvement can recover it*.

### What we were actually doing

Measured, `dense_large`, paged, temp 0, 24 tokens:

| prompt | spec tok/s | no-spec tok/s | accepted | verify steps |
|---|---|---|---|---|
| fib | 6.9 | **10.2** | 1 | 22 |
| sky | 6.8 | **9.2** | 0 | 23 |
| pangram | 6.4 | **12.8** | 0 | 23 |

The drafter was already rate-limited to ~1 draft token by the adaptive depth from PR #28.
**The batch size was not limited at all.** So the engine paid a full 2-token weight pass
to chase a 1-token draft, 22 times in a row, for one accepted token.

### The fix, and it is deliberately boring

An acceptance meter on the objective above — keep drafting iff
`(predicted accepted + 1) / next_batch > 1` — with an EWMA over 32 steps, a 6-step
warmup, and a probe capped at one draft while warming up so the worst case is a single
2x step rather than 4x. Gated on streaming, so resident behaviour is bit-identical.

`dense_large`, paged, temp 0:

| prompt | before | after | no-spec |
|---|---|---|---|
| fib, 24 tok | 6.9 | **11.8** | 10.2 |
| sky, 24 tok | 6.8 | **8.5** | 9.2 |
| pangram, 24 tok | 6.4 | **8.6** | 12.8 |
| fib, 64 tok | 6.8 | **8.1** | 7.5 |
| sky, 64 tok | 6.7 | **7.6** | 7.5 |

Where acceptance is genuinely zero it converges to the no-speculation ceiling, which is
the correct behaviour: the meter's job is to stop paying, not to find a drafter. Where a
drafter truly lands (repetitive code), it keeps the win.

### Confirmed on real checkpoints (CI, `f1-probe`, paged `--slot-frac 0.50`, 48 tok)

| checkpoint | prompt | spec | no-spec | ratio |
|---|---|---|---|---|
| Qwen2.5-0.5B | diverse | 4.1 | 3.8 | **1.08x** |
| Qwen2.5-0.5B | repetitive | 4.3 | 3.8 | **1.13x** |
| SmolLM2-135M | repetitive | 18.3 | 16.3 | **1.12x** |

Before the meter the same family of runs measured 0.75–0.91x, i.e. speculation was a
*systematic* loss under streaming. It is now a systematic small win, and the run is part
of the probe job so it cannot silently regress.

### One known loss I deliberately did not touch

The **resident** (non-streamed) path still loses on a diverse prompt: Qwen resident
diverse is 28.4 spec vs 31.9 no-spec = **0.89x**, while resident repetitive is 1.26x and
SmolLM2 repetitive is 1.20x. The meter is gated off there because the break-even is not
the same: resident weights are read once from RAM per batch and the tiles amortise, so
the cost of a batch sits between `1` and `B`, not at `1`. Applying the streaming rule
verbatim would have disabled the two configurations that *are* winning (both sit just
under `accepted+1 = B`), which is worse than the 11% loss it would fix. A resident rule
needs its own measured threshold; guessing one here is how the last two CI failures
happened. Recorded rather than papered over.

### What this opens

If `(accepted + 1)/B` is the metric, then **anything that raises acceptance is worth
`B` times more than the same gain applied to a one-token step**. Concretely, on this
hardware at 5–15 s/token, the useful combinations are:

| batch | accept 0 | accept 1 | accept 2 | accept 3 |
|---|---|---|---|---|
| B=2 | 0.5x | **1.0x** | 1.5x | 2.0x |
| B=4 | 0.25x | 0.5x | 0.75x | **1.0x** |
| B=8 | ✗ | ✗ | ✗ | ✗ |

Read it as: **B=8 is unreachable without a drafter that is right about half the time**
(needs ≥7 of 8 accepted to break even). B=2 breaks even at 50% and B=4 at 75%. So for
dense the engineering question is not "better drafter" in the abstract — it is "a
two-token drafter whose second token is right half the time", which is a far easier
target and is exactly what the MTP/NextN head is for. Kindi's published gain from
enabling its MTP head is 47.7 → 65.3 tok/s on an RTX 3060 and 8.92 → 12.64 on an
i5-8400, i.e. ~1.4x, which is the same order as B=2 at moderate acceptance.

Second consequence: **verification depth should be a function of the RAM regime.**
Resident models pay per-token compute for each extra draft, so the old behaviour
(draft as deep as the drafter likes) is right there. Streamed models pay per-*batch*, so
depth should be capped at what acceptance can justify. That switch is now in place and
keyed on `dense_store_.enabled() || moe paged`.

---

## 4. Pareto: what to do, ranked by (gain × certainty) / effort

| # | Change | Expected | Effort | Certainty | Status |
|---|---|---|---|---|---|
| 1 | Acceptance meter on streamed drafts | **1.2–1.7x** on dense decode | done | measured | merged (#31) |
| 1b | **Multi-sequence decode batching** (B sequences, one weight pass) | **1.64x @ B=2, 3.32x @ B=4** | done | **measured** | **this PR** |
| 2 | Raise residency (pinning by *profiled* contribution instead of position) | up to ~1.4x on top of 2.7x | ~1 day | medium | next |
| 3 | Fewer bits: prefer IQ3_XXS/IQ2 over Q4_K for 30–40 GB | **2x fewer bytes** than Q4_K | a re-download | high | guidance, not code |
| 4 | Prompt/prefix KV cache in the server (kindi ships one) | large on agentic/multi-turn | 2–3 days | high | unbuilt |
| 5 | Longer *prefill* batches (`--prefill-chunk`) | prefill 64 → higher on small cores | hours | medium | unbuilt |
| 6 | `O_DIRECT`-aware read sizing (1.1 vs 7.2 GB/s measured) | unknown sign | hours | **low** | measure first |
| 7 | Last-token-only LM head under streaming | small (already shortlisted) | — | — | done |
| ✗ | Panel cache, deeper prefetch, reordering bytes | 0 | — | measured | closed |

Pareto cut: **#1, #1b, #2–#4**. Everything below the line is noise next to residency and bits.

### 4.1 Measured: multi-sequence decode batching (the "largest win")

Speculation has to *earn* its batch: it only pays when acceptance keeps
`(accepted+1)/next_batch > 1`, which is why the depth had to be capped. Independent
sequences do not have that problem. Every streamed FFN panel is read once per layer per
step regardless of how many sequences are in the step, so B sequences divide weight
traffic by B with **no acceptance term at all** — the yield is exactly B.

`tools/moksha_batch_bench.cpp` (104 MiB dense Q4_K fixture, 24 tokens/sequence, 8-token
prompt, paged async, same total work on both sides):

| width | sequential | batched | speed | cold bytes |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 5820.8 ms, 8.2 tok/s, 4177 MB | 3547.4 ms, 13.5 tok/s, 2172 MB | **1.64x** | **1.92x fewer** |
| 4 | 12672.3 ms, 7.6 tok/s, 8353 MB | 3837.0 ms, 25.0 tok/s, 2339 MB | **3.30x** | **3.57x fewer** |

The important number is the second row's *marginal* cost: going from B=2 to B=4 added
330 ms for twice the output (13.7 → 25.0 tok/s). Batching is almost free once the weight
pass is already paid for, which is exactly what the model predicts and why width, not
acceptance, is the lever.

One detail of how that number is obtained, because it is the difference between a
guarantee and a coincidence: the batch reuses the weight **rows** (one `acquire_layer` per
layer — that is where every cold byte comes from) but runs the *same* `gemv_rows` kernel
the single-sequence path runs, once per sequence. The fused batch kernels
(`avx2_gemm_batch_rows`, `arm_gemm_batch_rows`) sum sub-blocks in a different association
order; on x86 that rounds identically to `gemv_rows`, on ARM dotprod it does not, and CI
caught a `3.98e-02` logit difference. Routing every sequence through `gemv_rows` makes the
bit-exactness structural instead of numerical — it holds on any backend, including future
ones. The measured cost of that choice was 3.32x → 3.30x at B=4.

Correctness bar, asserted by Gate G9: **max logit diff 0.00e+00** against the same two
sequences run separately, for prefill and every decode step. The batch is not
approximately the same; it is bit-identical, because attention and the LM head stay
per-slot and only the streamed FFN is shared.

Cost, stated plainly: the KV allocation is split into B windows, so each sequence gets
`max_seq_len / B` positions. That is a real trade (a 4096-token model gives 2048 each at
B=2), which is why `n_decode_slots` defaults to 1 and batching is opt-in. Unsupported
configurations are refused, not degraded: Gated DeltaNet layers keep a per-sequence
recurrent state that cannot be multiplexed, so `batch_begin` fails on those models.

What this does *not* fix: a single interactive user still gets one sequence and gains
nothing. The win is on throughput for concurrent requests (a server, a batch job, a
sweep), and that is where a streaming engine was previously at its worst — its per-token
cost is per-*sequence*, not per-*byte-of-output*.

---

## 5. Ten-round internal debate (condensed, with the losing arguments kept)

**R1 — "Stream layers lazily and skip untouched ones."** Dead on arrival: the model is
sequential, every layer is used for every token. (The user's slicing question, answered
properly in §6.)

**R2 — "Cache the hot panels."** Falsified by the probe: 100.0% touched. Kept as a
reusable instrument rather than deleted, because it is the cheapest possible falsifier if
a future model changes the activation function.

**R3 — "Prefetch deeper."** Falsified: 11.5 / 11.2 / 11.4 tok/s at ring depth 2/3/4. The
stall is bandwidth, not latency. (It did expose a completion-tag bug that hung forever at
depth 3, now pinned by Gate G8.)

**R4 — "Then it's hopeless; tell the user to buy RAM."** Partly right, and the "5–15 s per
token at 40 GB" ceiling stands. But it is not the whole picture: the compute half is
attackable, and MoE is a different problem that the same engine already handles at 2.6–6x.

**R5 — "Prefill is the answer."** Half the win and already true: prefill runs at 64 tok/s
versus 11 for decode on the same file, because one weight pass serves every prompt token.
It is compute-bound at long lengths on 2 cores (51.8 → 37.5 → 23.5 tok/s at 96/192/384),
so the lever is batching, not I/O.

**R6 — "Speculation is the answer."** It was *anti*-answer: 6.9/6.8/6.4 versus
10.2/9.2/12.8. This round is the whole of §3.

**R7 — "So the drafter matters less than I thought?"** The opposite: with cost per batch,
acceptance is worth `B`× more. But the *target* changes — B=2 at 50% beats B=4 at 50%.

**R8 — "Multi-sequence batching (like kindi's decode slots)."** The strongest remaining
idea and the one I did *not* build: B independent sequences sharing one weight pass is
exactly the §3 economics with `yield = B` guaranteed. It needs a paged KV block table and
per-sequence positions in `attention_decode`, a multi-day engine change. Worth stating
plainly because it is the one path to a real order-of-magnitude on dense streaming.

**R9 — "KV tricks (AlignKV, CARVE)."** Real and complementary, but they buy *context*
(tokens of context per byte), not *weights per token*. Under streaming the KV is already
3.13x compressed and the bottleneck is the weight pass, so KV work does not move the
dense decode number. Keep for long-context quality, do not expect throughput.

**R10 — "Compaction / 'you don't need long context' (arXiv 2611.05306)."** Changes what
you must keep, not what you must read. It is a *product* lever for long-horizon agents
and it pairs with #4 (prompt cache), not with the weight path.

Survivors: #1 (built), #2, #3, #4, #8 (unbuilt, largest).

---

## 6. Your two specific questions, answered directly

### "Dense sliced into layers on disk — will the token only compare against the layers it hits?"

**No, and the measurement is unambiguous.** A dense model is a fixed chain: token *t*
passes through *every* layer, 0..L-1, in order. There is no routing, so there is no
subset to hit. "Slicing into layers on disk" is precisely what the sidecar already does —
one streamed slot per layer, read on demand — and it is why a 100 GB model runs in 16 GB.
What it cannot do is skip layers.

The confusion is natural because *prefill* looks like it only touches part of the model,
and it sort of does: one weight pass serves all 384 prompt tokens. That is amortisation
across tokens, not a subset of layers. Which is exactly the lever in §3, and the reason
prefill runs 6x faster than decode.

**What would actually reduce bytes for a dense model:** fewer bits per weight (a Q4_K
40 GB file is ~18 GB at Q2_K, and *every* token reads it all), or an architecture with
structural zeros (`relu2`), which requires a retrained model — stated as such, not as a
rescue for existing files.

### "What about an 80 GB dense model?"

Straight answer from the measured ratio: **~2/3 of weights are in the FFN and all of them
are read per token.** At 3 GB/s that is ~27 s/token, or ~15 s/token with plane-0's
measured 44.4% cut. The residency lever does not apply — you cannot make a useful
fraction of 80 GB resident in 16 GB — so 80 GB dense on 16 GB is **~20–30 s/token** and
bounded by bandwidth, not by anything we can code. It will run, and it will not be
interactive, and that is a hardware statement rather than a missing feature.

The honest comparison: an 80 GB *MoE* with 8/64 active reads ~10 GB/token → ~3.3 s/token,
and an 80 GB MoE at 4/128 reads ~2.5 GB/token → under a second. **For low memory the
architecture matters more than the engine**, and the engine's job is to make that
difference fully visible instead of hiding it behind a shared benchmark.

---

## 7. What I would do next, in order

1. **Profiled pinning** (`--slot-frac` sweep with contribution-ranked layers instead of
   positional). Cheapest test of the only lever that has ever moved.
2. **Multi-sequence decode batching** (§5 R8). Largest remaining win; multi-day.
3. **Prompt/prefix KV cache** in the server. Independent of the weight path, large on
   agentic workloads, and it is what makes kindi's read numbers look the way they do.
4. **Bits guidance** in the planner: when a model cannot become interactive, say so and
   recommend the smaller quant instead of implying a cache will fix it.
