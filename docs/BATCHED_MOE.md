# Batched MoE execution

Status: **shipped, bit-exact, but the speedup is small.** Dense batching gave 3.24×
(`docs/SERVER_BATCHING.md`); MoE batching gives **1.0–1.2×**. This document records
both the mechanism and why the gap is that large, because the gap is the interesting
result.

---

## 1. The bug this started as

`batch_decode_step()` contained:

```cpp
case OpCode::LAYER_MOE_FFN:
    // MoE FFN needs per-slot expert state and is refused rather than silently
    // mis-executed.
    return 0;
```

But `batch_supported()` only checked for Gated-DeltaNet layers — **not** MoE. So on a
MoE model the sequence was:

```
batch_supported() = 1     -> server enables batching
batch_begin(2)    = 1     -> accepted
prefill slot 0    = OK
prefill slot 1    = OK
batch_decode_step = 0     -> 0 of 2 slots advanced
```

The server maps that to "generation failed", so **every request to a MoE model with
`--slot-count >= 2` returned HTTP 400**. Dense models were unaffected, which is why
Gate L passed and the bug survived: Gate L's L5 asserted
`!batch_begin() || batch_supported()` — a tautology, since both values come from the
engine. Nothing ever checked that an *accepted* batch could actually *decode*.

L5 now asserts exactly that, on any model that accepts a batch.

## 2. What the implementation had to solve

The single-sequence MoE routine (`execute_moe_decode_token`) owns one `MoeWorkspace`
indexed by **top-k**:

```cpp
const uint32_t max_b = (kPrefillChunk > hp_.n_experts_used) ? kPrefillChunk : hp_.n_experts_used;
moe_ws_.exp_mid = arena_.alloc_array<float>(max_b * hp_.n_ff_exp);
```

Calling it once per slot inside a batch would have every slot write the same scratch —
correct for `slot < top_k`, silently wrong beyond that. Since `top_k` is typically 2 and
batch width can be 4, that aliasing would have appeared only at width 3+, i.e. as a rare
wrong answer rather than a crash. **Gate M4 is the regression test for it specifically.**

The fix is a separate `execute_moe_decode_batch()` in `src/moe/moe_exec.cpp` with:

- **slot-indexed** scratch (`[W * topk * n_ff_exp]`, `[W * dq8k]`, …) reserved in
  `open()` — the arena is frozen after open, so the decode path stays allocation-free
  (the first attempt allocated lazily and tripped
  `StaticArena::alloc called after freeze()`);
- **one expert acquisition per layer for the union of all slots' experts**, which is
  the entire point of batching (`acquire_layer_experts` dedups by id);
- per-slot routing at that slot's own position, with the logical cache frozen;
- per-slot gate/up → quantize → down → **ascending-expert FP32 accumulation**, the same
  order (INV-7) the single-sequence path uses, so results match to the last bit.

## 3. Exactness

Gate M, on a 4-layer MoE fixture (8 experts, top-2, shared expert):

| Check | Result |
|---|---|
| M1 MoE model batches | `batch_supported` and `batch_begin(2)` accept |
| **M2 batched == single-sequence, per slot** | **`0.000e+00`** both slots |
| M3 slot 0 unchanged when slot 1's prompt changes | `0.000e+00` |
| **M4 width 4 > top_k 2** | all 4 slots exact |
| M5 dense path unaffected | `0.000e+00` |

M2 is measured against `moksha_prefill` + `moksha_decode_step` on a separate
single-sequence context — the canonical path — not against another batch.

## 4. Speed: small, and here is why

Fixture: `moe-large` (210 MB, 24 layers, d_model 512, 32 experts), 2 cores, 3 GB RAM,
expert streaming forced with `--ram-mb 180 --regime paged`.

| Concurrent | serial | batched | speedup |
|---|---|---|---|
| 2 requests, 24 tokens | 1339 / 1404 / 1333 ms | 1183 / 1254 / 1175 ms | **1.14×** |
| 4 requests, 16 tokens | 2280 / 2307 ms | 2527 / 2263 ms | **~1.0× (no gain)** |

Engine-level, same fixture, 4 sequences × 16 steps: `885 ms → 743 ms` (1.19×).

Compare dense: **3.24×** at B=4.

### Why dense gets 3.24× and MoE gets 1.14×

Dense batching shares almost all of its cost. Per layer, per token:

- **dense**: gate/up/down FFN reads — one streamed weight pass, shared by all slots.
- **MoE**: router (tiny, per slot), then `top_k` experts per slot. Those experts are
  *different* per slot.

Measured directly: **batching MoE produced 645 expert acquisitions where serial produced
501** — 28 % *more* cache misses, not fewer. Independent sequences route to disjoint
experts, so the union of demands is larger than either alone and the cache thrashes
harder. The batch does not reduce the read volume; there was nothing to shrink.

What it does eliminate is fixed per-step overhead: kernel dispatch, thread-pool wakeups,
and bookkeeping paid once per step instead of once per sequence. That is real (1.19× at
the engine) but small, and it shrinks with scale because the expert reads grow faster
than the overhead falls.

**This is the same structural reason Kindi's MTP and every other "amortise the weight
pass" trick under-performs on MoE**: the thing being amortised is not where the bytes go.

## 5. A benchmark bug found on the way

`batch_decode_step()` never accumulated `stats_.decode_ms`. Every timing of the batched
path was therefore attributing decode time to whatever was measured next — in practice
`prefill_ms`. My first measurement of this feature reported "3.06× faster" from exactly
that error, and the sampled `prefill_ms`/`decode_ms` split printed

```
batched : prefill 390 ms  decode 0 ms     <- decode time hiding in prefill
```

Fixed by accumulating in `batch_decode_step`. **All numbers in §4 postdate the fix.**
Anyone who benchmarked batched decode before this change was reading the wrong window.

## 6. What this changes in the register

MoE batching moves from "unimplemented" to "implemented, small win, exact". It is worth
having — it makes `--slot-count` safe on MoE models instead of a 400-error generator,
and it gives 1.14× — but it is **not** the lever for large-MoE-under-memory-pressure,
which is what the project actually targets.

The lever there remains expert *selection*: fewer distinct experts per token
(hot-expert residency, importance-driven substitution, admission policy), not fewer
weight passes. Batching divides passes; it cannot divide a routing decision.
