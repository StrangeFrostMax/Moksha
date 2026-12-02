# Loop-count out-of-bounds write in the RAM-Spine Secant tables

**Status: found, reproduced, fixed, gated.** Present in v1.6.0 and every earlier release that
shipped looped execution.

---

## 1. Symptom

None. That is the problem. No crash, no ASan report, no gate failure. `make check` and
`make check-asan` were green on all 13 suites while the engine wrote up to **120 MiB past the end
of a 16 KiB allocation**.

It only manifests as subtly wrong logits on looped runs with dense-FFN streaming enabled.

---

## 2. Root cause

`secant_slot()` keys the RAM-Spine Secant surrogate on `(loop pass, physical layer)`:

```cpp
// src/vm/engine.h  (BEFORE)
return p * DensePingPongStore::kMaxLayers + layer;   // kMaxLayers == 256
```

The allocation sized for **one pass**:

```cpp
// src/vm/engine.cpp  (BEFORE)
const size_t sec_slots = hp_.n_layers * kSecantRank;      // 4 layers * 4 = 16
secant_u_ = arena_.alloc_array<float>(sec_slots * d_model, 64);
```

and the write indexed as:

```cpp
const size_t idx = static_cast<size_t>(slot_key) * kSecantRank + slot;
float* u_dst     = secant_u_ + idx * d;                   // idx up to 30719
```

For a 4-layer model at `loop_count = 32`:

| pass | slot_key | idx | capacity (slots) | overrun |
| ---: | -------: | --: | ---------------: | ------: |
| 0 | 3 | 15 | 16 | 0 (in bounds) |
| 1 | 259 | 1036 | 16 | 1020 slots |
| 30 | 7683 | 30735 | 16 | 30719 slots (120.0 MiB) |

Measured: **277 out-of-bounds writes**.

---

## 3. Why every gate missed it

Three independent reasons, and the third is the one worth remembering.

1. **`pass = 0` is in bounds.** Single-pass execution — the default, and what most gates run —
   never touches the bug. It requires `loop_count > 1`.
2. **The secant update only runs on the decode path with dense streaming active.** It is reached
   from `update_dense_secant()` behind `leased &&` in `forward_single_token_internal`, and the
   `leased` flag is only set when `dense_store_.is_streamed(l)`. `Gate H7` used
   `MOKSHA_IO_RESIDENT`, where `dense_store_` is inert, so `secant_u_` was never even allocated.
3. **`StaticArena` is a single `vm_alloc`.** ASan tracks the whole mapping, not the sub-allocations
   carved out of it. An overrun past a 16 KiB sub-block lands in *live, legal* memory as far as
   ASan is concerned. It reported nothing because, from the allocator's point of view, nothing
   illegal happened.

Point 3 is the durable lesson: **for arena-backed buffers, "ASan is clean" is not evidence of
in-bounds access.** A gate has to assert the bound explicitly.

---

## 4. What was corrupted

The secant block is allocated *after* the main scratch tensors (`h_cur_`, `h_pre_norm_`,
`had_buf_` sit at a lower address), and each ring rank is `n_layers * d_model` floats = 4 KiB.
So the overrun lands at `secant_u_ + 4 KiB .. +120 MiB`, which strides forward through
`secant_v_`, `secant_xnorm_` and then the following arena allocations — including live scratch.
That is a silent wrong-answer bug, not a crash.

---

## 5. Fix

The index space is now derived from the same quantity that sizes the arrays, so they cannot drift:

```cpp
// src/vm/engine.h
static constexpr size_t secant_slots_for(uint32_t n_layers, uint32_t passes) noexcept {
    const uint32_t p = (passes == 0u) ? 1u : (passes > kMaxLoopPasses ? kMaxLoopPasses : passes);
    return static_cast<size_t>(n_layers) * p * kSecantRank;
}

uint32_t secant_slot(uint32_t layer, uint32_t pass) const noexcept {
    const uint32_t n_layers = hp_.n_layers;
    if (n_layers == 0 || n_layers > DensePingPongStore::kMaxLayers) return kInvalidSecantSlot;
    if (layer >= n_layers || pass >= kMaxLoopPasses)   return kInvalidSecantSlot;
    return pass * n_layers + layer;      // dense: no holes to overflow into
}
```

Key properties:

* **Dense key space.** `pass * n_layers + layer` is contiguous, so the extent is exactly
  `n_layers * passes` slots — there is no gap above `n_layers` for a large `pass` to skip over.
* **Sized by the real pass count, not the maximum.** A non-looped model (`passes == 1`) gets
  exactly the old `n_layers * kSecantRank` footprint, so nothing regresses for the common case.
  Only looped models pay for extra depth (4 layers at `d=256`, `loop_count=32` → 0.5 MiB).
* **`plan_arena()` shares the formula.** The planner previously under-reported by a factor of
  ~`kMaxLayers`, so it could accept a budget the engine then overran.
* **Defence in depth.** `update_dense_secant` and `eval_dense_secant` both check
  `idx < secant_cap_slots_` and bail. Unreachable by construction now — but this class of bug is
  invisible to sanitizers, so the invariant is asserted in release builds too.

Verified after the fix on the same repro: **0 violations**, max index `493` against a cap of `512`
(previously `30719` against `16`).

---

## 6. Gate

`Gate H7d` in `tests/test_gateH_elastic_context.cpp`, plus a corrected `H7` and a stricter `H7c`.
None of it depends on a sanitizer:

1. **Geometry contract.** For `n_layers` in `{1, 2, 4, 8, 32, 61, 256}` and every reachable pass
   count, assert `secant_slots_for()` covers the highest index the execution path can produce,
   and that the highest reachable ring also fits (`max_first < slots`).
2. **End-to-end under the right conditions.** `MOKSHA_IO_PAGED_ASYNC` + `expert_slot_fraction =
   0.25` to force dense streaming, then prefill **and three decode steps** (the update is decode-
   only) at `loop_count` 1, 2, 8 and 32 — asserting finite logits and correct effective depth.
3. **Plan vs live.** `plan_arena()` must reserve at least what `open()` allocates.

Point 2 matters specifically: the previous gate used a configuration in which the buggy function
was **never called**. A gate that passes because the code is unreachable is worse than no gate.

**Point 1 was also initially wrong, and this is the second lesson.** The first version of H7d
checked `secant_slots_for()` — the *sizer* — against a re-derived expectation, while the actual
bug lived in `secant_slot()`, the *key function*. Reintroducing the original `kMaxLayers` keying
left that gate green. It only became a real gate after it was made to drive the real
`secant_slot()` for every reachable `(layer, pass)` and assert
`secant_ring_in_bounds(key, cap)`. Verified by deliberately reintroducing the bug: the gate now
fails with `secant_slot() produced a ring outside the allocation`.

**Testing a helper that mirrors the buggy function is not testing the buggy function.**

---

## 7. Corrected claims in the docs

* **"Identical RAM at 3× depth"** was asserted by comparing `arena_bytes_capacity`, which is
  derived from the *model*, not the loop count — so the check could not fail for the reason it
  named. Measured truth: the arena grows by **1,024 B at `loop_count=3`** (`64 B × 8 unrolled
  instructions`), because the compiler unrolls the loop into explicit `BytecodeInst` ops. Weights
  and KV are genuinely shared; program text is not. The claim is now "no per-pass parameter or KV
  memory", with the growth pinned to an exact constant.
* **Missing loop-scale tensor** was already a hard error — correct, unchanged. The diagnostic is
  now specific instead of `"missing or wrong shape"`: it names the tensor and distinguishes
  `not found in GGUF` from `has N elements, expected at least d_model=M`.
