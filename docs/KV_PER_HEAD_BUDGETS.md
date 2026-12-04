# Per-head KV recall budgets (v1.8)

Closes the #1 item in `docs/ARXIV_DEEP_DIVE.md` §8.

---

## 1. The defect

`KvCache::sparse_top_m` was a single `uint32_t` for the whole model: one number of far
positions every head, in every layer, was allowed to recall. The setter was
`set_sparse_top_m(uint32_t)` and the hot path used it directly:

```cpp
if (self->sparse_top_m_ > 0 && span > self->sparse_top_m_) {
    ... select_sparse_positions(..., self->sparse_top_m_, sparse_pos);
}
```

The recall index underneath was already per-`(layer, kv_head)` — `select_sparse_positions`
takes both — so the plumbing to be selective existed and the policy simply was not using
it. That is the pattern this audit keeps finding: a capable component with a scalar
policy bolted on top.

The v1.7 autotuner did not fix it. It *derived* the number from a measurement, but from
**one head's** measurement: `kv_autotune_arm()` armed `arm_capture(0, 0)`, so the
planner saw layer 0 / head 0 and nothing else, and its answer was written to the global
scalar.

Why that is wrong is not subtle: attention heads specialise. Some heads are local (their
mass is inside the near window and they need almost no far recall); others are retrieval
heads whose mass is dominated by a few distant positions. One global budget is at once
too generous for the local heads and too thin for the retrieval ones. And with a sparse
budget, "too thin" is not a graceful degradation — the head simply cannot see the
position it wants.

## 2. What was built

### 2.1 Storage — `KvCache::set_head_top_m / head_top_m`

Per `(layer, head)`, in a fixed `kMaxHeadBudgets = 256` array indexed
`layer * n_heads + head`. Two properties matter more than the mechanism:

- **Inert by default.** Until one head is set, every head reports the global budget and
  `head_top_m_set()` is false. The hot path is
  `head_top_m_set_ ? head_top_m(layer, head) : sparse_top_m_`, so a run that never
  touches the feature is the old path plus one predictable bool test.
- **0 is a real value.** The stored entry is `budget + 1` with 0 meaning "never set".
  Without that offset, sizing one head would silently make every *unset* head dense —
  a wrong answer that presents as a working feature. Gate U2c/U4b pin both halves.

Budget `0` means "this head attends densely over its span". That is a legitimate
per-head answer (a purely local head), not a broken value, and it is the only way to
reach it.

### 2.2 Capture — `arm_capture_layer`

Per-head sizing needs one attention row **per head**. The old capture recorded one
`(layer, head)` into a single `max_seq` row; arming heads one at a time would need
`n_heads` calibration passes, and reusing one head's row for all of them is the defect
being fixed.

`cap_buf_` is now `[n_heads][cap_cap]` and `arm_capture_layer(layer)` records every head
of that layer in one forward pass. Allocation is at open and sized by the **longest
attention layer's ring**, not by the requested context — otherwise a sliding-window stack
would pay for a capture buffer 250× larger than any row it can produce, and Gate H's
"SWA KV stops growing with context" property would break. The buffer is included in
`footprint_bytes()` and in `estimate_arena_bytes()`, both of which are asserted to be
tight by Gate H4.

### 2.3 Sweep — `moksha_kv_calib_layer` / `moksha_kv_calib_apply`

```
for each layer:
    run `steps` decode steps with that layer's capture armed
    for each head h of that layer:
        reverse its row (newest-first -> oldest-first)
        fresh planner -> observe(row) -> suggest_near_window(0.90) -> suggest_far_budget(0.95)
        store budget for (layer, h)
moksha_kv_calib_apply()   # separate call; this is the one that changes logits
```

Design points, each of which was a choice rather than an obvious default:

- **One forward pass per LAYER, not per head.** Every head of a layer is captured in the
  same pass. The planner is a pure estimator, so this is the cheap axis.
- **A fresh planner per head.** `DualBandPlanner` accumulates a histogram; reusing it
  across heads would blur them into one distribution and reproduce the defect in a
  subtler form.
- **Sizing and applying are separate.** Sizing touches no live budget. Applying changes
  which far positions attention sees, therefore changes logits, therefore is never
  implicit — the same contract as the global autotuner (Gate U6d).
- **The step callback is the caller's.** `moksha_kv_step_fn(void*, uint32_t)` runs their
  own decode step. The engine does not guess what a step is.

## 3. Gate U — what is asserted

| Check | Assertion |
|---|---|
| U1a–c | Inert after open; every head reports the global budget; `head_top_m_set()` false |
| U2b–d | Per-`(layer, head)`; other heads unaffected; over-large clamps to `kMaxRecallM` |
| U2e | Clearing returns every head to the global budget |
| U3b–d | A per-head budget **reaches `select_sparse_positions`** and changes the returned count; the neighbouring head does not move |
| U4b | A zero budget is stored as zero (dense, not "unset") |
| U5b | Whole-layer capture is **bit-exact** for the attention output |
| U6c–h | The engine sweep sizes heads; sizing does not apply; apply publishes exactly what was sized; out-of-range rejected |

U3 is the important one: it calls the same `select_sparse_positions` the hot path calls
and checks the count that comes back, rather than re-reading the number that was just
written. A gate that reads back its own write tests the setter, not the feature.

U5 is the contract that makes calibration safe to leave available: capture writes into
the same scratch the attention pass uses, so if whole-layer capture perturbed it, every
calibrated run would return different numbers and no other gate would notice.

## 4. What is measured, and what is not

**Measured:** the plumbing above. Not one of these gates says a per-head budget is
*better* than a global one.

**NOT measured:** the quality or bandwidth effect on a real checkpoint. A real
measurement needs (a) a model whose attention is actually sparse enough for recall
budgets to bind, and (b) a ppl harness. Neither exists in this repository's fixtures —
the synthetic models have random weights, and Gate C/J/T already established that
routing- and attention-shape measurements on random weights say nothing about quality
(the same blocker as M10 and the MoE-Infinity trace predictor).

So the honest claim is narrow and it is the one thing that was actually in the code's
power to fix:

> The engine could not express a per-head recall decision at all, because the policy was
> a scalar even though the index was per-head. It can now, the decision is measured per
> head rather than extrapolated from head 0, and nothing changes unless a caller asks.

Any claim that this improves output quality would be exactly the kind of unmeasured
assertion this audit exists to remove.
