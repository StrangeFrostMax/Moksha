# Strata: two different things with one name, and the two changes worth taking

Two unrelated artefacts are called Strata and they arrived in the same message. Keeping them
apart matters, because one is a paper about KV-cache I/O and the other is a 759k-line C++
inference engine, and our own documentation cited the second while I was asked about the
first.

| | Strata (paper) | Strata (engine) |
|---|---|---|
| What | *Strata: Hierarchical Context Caching for Long Context Language Model Serving*, arXiv **2508.18572**, Xie et al., Stanford/NVIDIA, 26 Aug 2025 | `github.com/Niko1221/Strata`, C++, **50.9k stars**, release **v0.2.26** (2026-12-04) |
| Subject | KV cache across HBM→CPU→SSD tiers in a serving cluster; GPU-assisted I/O kernels; cache-aware scheduling | A local MoE inference engine for consumer hardware (CUDA / ROCm / SYCL / Metal) |
| Worth to us | one idea, **not applicable** (§1) | two ideas, **both taken** (§2, §3) |

## 1. The paper: real, and aimed at something we do not have

The paper's result is 5× lower TTFT than vLLM + LMCache and 3.75× over TensorRT-LLM on
long-context benchmarks. It gets there with two mechanisms:

1. **GPU-assisted I/O.** Instead of many small `cudaMemcpyAsync` calls on a 32-token paged
   KV layout (which reaches ~22% of PCIe 5.0 bandwidth, and ~5% on Grace-Hopper), it launches
   a CUDA kernel whose thousands of threads stream the pages, pinned to **one or two SMs** to
   avoid interfering with compute. ~50 GB/s with <5% prefill / <10% decode interference.
2. **Cache-aware scheduling.** Treat CPU↔GPU bandwidth as a first-class resource when forming
   batches, and avoid "delay hits" — several requests for the same context queued behind one
   in-flight cache miss.

**Why neither applies here.** Both mechanisms move a KV cache *between devices* over PCIe.
This engine's KV lives in host memory next to the CPU kernels that read it; there is no
device-to-host KV transfer to make efficient, and the Vulkan path is DARK (register M9) so
there is no GPU tier to schedule against. The one part that could survive translation —
"treat I/O bandwidth as a scheduling resource" — is already the premise of the dual-regime
design (`docs/MERITS_APPROACH_AND_LIMITATIONS.md` §1.2, pillars 1–2): the engine already
refuses to route differently based on what has arrived, which is a stronger version of the
same discipline.

This is recorded so the paper is not re-derived later. It is a good paper about a problem
this engine has deliberately declined to have.

## 2. The engine: the lookahead was predicting from the wrong vector

`include/strata/core/router_lookahead_v2.hpp` predicts layer L+1/L+2 routed experts from a
residual, exactly as our `FatePredictor` does. Its first helper is:

```cpp
// x_pred[i] = x_post_attn[i] + shared_scale * shared_out[i]
build_lookahead_residual_input(x_post_attn, shared_out, x_pred, ...)
```

with the comment *"Combine post-attention residual with optional shared-expert output to form
the higher-accuracy prediction activation"*.

**We were not doing that.** `issue_fate_lookahead()` was called immediately after attention
in both the decode and the prefill path, so it predicted from `h_attn` — before the shared
expert had contributed. The routed gate at layer L+1 is applied to `h_attn + shared_out`, so
the predictor was being asked about a vector the router never sees, missing a term of the
same order as the signal.

### Measured

`Gate Y` (`tests/test_gateY_lookahead_input.cpp`), 200 trials, 64 experts, top-4, agreement
of the predicted set with the router's actual choice at the same layer:

| Lookahead input | top-4 agreement |
|---|---|
| `h_attn` only (old call site) | **428/800 = 53.5%** |
| `h_attn + shared_out` (new) | **800/800 = 100.0%** |

The second row is exact *by construction* — it is the same router evaluated on the same
vector the router is given — and that is the point rather than a quality claim. What the
table says is: with the correct input the prediction is not approximate at all, and the old
input cost ~46% of the top-k.

**What this does NOT claim.** End-to-end accuracy is still not exact in the engine, because
the residual at lookahead time also lacks this layer's *routed*-expert output (which no
predictor here can know before the experts run). So this is a strict improvement measured on
the term we can isolate, not a solved problem. No ppl or tok/s number is quoted: that needs a
trained checkpoint, which this repository does not have (the same blocker as M8/M10).

### Fixed

- The decode lookahead now runs **after** `execute_shared_expert()`, inside the MoE branch.
- The prefill lookahead likewise, **and once per layer instead of once per batch element** —
  every element of a batch asks the same layer the same question, and the last write used to
  win arbitrarily. Batching widens PSR's lookahead; this only ever narrowed it.
- `Gate Y1c` reads `engine.cpp` and asserts the ordering directly. That is a source
  assertion, an admitted exception to "gates test behaviour", and it exists because
  mutation-testing made the gap concrete: moving the call back before the shared expert left
  the behavioural checks green, since they drive the predictor and never see the call site.

## 3. The engine: prefetch usefulness is now measured

`expert_source.cpp`'s `gate_capacity()` closes its read-ahead when the share of prefetched
bytes that a layer then used falls below `STRATA_IO_PF_GATE_USEFUL` (0.10):

> *"the read-ahead must pay: the share of its bytes a layer then used, over these 16 windows
> (64 MB at least read ahead to judge). Below 0.10 it closes (a RAM tier holds what it would
> read: an 18 GiB RAM tier, 0% used, -9..-15% decode)"*

with hysteresis — a closed gate still probes every 256 windows — and a minimum read volume
(128 MB in 16 windows) before closing, because too little traffic to judge is not evidence.

**We have the ingredients and no measure.** `DensePingPongStore` already marks a slot
`was_prefetched` and clears it on a demand hit; it never counted either. Now it does, and
`moksha_stats_t` publishes `prefetch_slots_issued` / `prefetch_slots_used`.

**Nothing gates on it.** Strata's threshold of 0.10 is calibrated on its models, its RAM
tiers and its interconnects; importing the number would be importing an unmeasured constant,
which is the mistake M1's heat ranking made (shipped, measured worse than doing nothing).
Gate Y2 therefore asserts the counters' *semantics* — zero when no streaming is configured,
and used never exceeding issued — and says plainly that a ratio measured on a synthetic
fixture is a property of the fixture.

The value is that the next person who asks "is the dense read-ahead paying for itself?" has a
number to read instead of an argument to have.

## 4. What was not taken

| Strata item | Why not |
|---|---|
| GPU-assisted KV I/O kernels (§1) | Moves KV between devices; our KV is already host-resident and the GPU tier is DARK |
| HiRadixTree page metadata, delay-hit-aware scheduling (§1) | Needs a multi-tenant server with a KV tier hierarchy; `moksha-serve` is single-node and `S3`/`S5`/`S6` are already the recorded product gaps |
| Folded router weights (`fold_router_weights_f32`) | Our lookahead already applies `rmsnorm` against the future layer's own norm weights; pre-folding would trade a norm pass for a weight copy, and `FatePredictor` is ~2 µs |
| `STRATA_FS_*` foresight swap slots | VRAM-side and gated on the GPU path we do not have (M9 DARK) |
| `.strata` tiers, `strata-q4-lite`, model packs | Product surfaces, not engine mechanisms |

Kraken-x overlap is recorded separately in `docs/KRAKEN_X_REVIEW.md`.
