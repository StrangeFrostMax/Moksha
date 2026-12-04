# Loop placement: what the literature says, and what this engine now does

Scope: **inference-time** recurrence over a frozen GGUF checkpoint. Everything here is
about *where* the loop goes and *how* the recurrence re-enters, not about training.

---

## 1. The finding that matters: the middle is the part that refines

The looped-transformer support in this engine could only express one placement. The
config spelling was `loop_mid_layers = N`, documented as "loop only the first N
layers", and the compiler implemented exactly that: layers `0..N-1` were re-executed,
then the remaining layers ran once. That is *prefix* looping.

Prefix looping is the placement the published comparisons rate worst, and the reason is
structural rather than empirical luck:

- The **first** layers read tokens into usable representations. Re-running them is
  re-doing the reading, on a hidden state that no longer looks like an embedding.
- The **last** layers write representations back out toward a prediction. Re-running
  them is re-doing the writing, on a residual that has already been projected.
- The **middle** holds the abstract representation. That is the part where a second
  pass is a *refinement* rather than a repetition.

Sources:

- **Ekbote et al., *How to Loop Your Transformer* (arXiv 2610.40325).** Dense
  decoder-only, 70M–1B parameters, up to 155B tokens, up to 32 loops. Compares
  full-stack, middle-stack (a contiguous middle band re-applied as a unit) and
  per-layer looping. Verdict: **full-stack gives the best quality at a fixed parameter
  budget, middle-stack gives the better return when training FLOPs are constrained.**
  Middle-stack and middle-layer windows are the central blocks — for B blocks, the
  first and last ⌊B/3⌋ run once. Also: "the strategy that loops attention and the MLP
  independently degrades sharply as L increases", and gains *saturate, reverse or
  become unstable* as L grows, with the reversal showing up first in 70M/100M at L=32.
- **SMELT (Sept 2026), compute-matched MoE looped transformers.** Best configuration
  loops **the middle half of the layers, twice** — not the whole stack.
- **GLM-5.4** runs layers 27–54 of 78 twice (28 middle layers). **Inkling 2 Mini**
  runs layers 7–18 of 24 three times. **Dory 1.0** runs 20 middle layers twice.
  Three production designs, three middle windows, zero prefix windows.
- **From Growing to Looping (arXiv 2602.16490).** Layer-swapping interventions: fully
  looped models are *more order-sensitive*, while mid-band looping with unique
  encoder/decoder layers recovers robustness comparable to depth-grown models. Their
  practical recommendation is the same: tie recurrence to the middle.
- The same paper reports the counter-case to naive looping: the post-loop layers are
  not trained to receive the trajectory at t=K, so naive K-fold looping degrades almost
  universally (their toy: MSE 2.88 at K=2 naive vs 0.015 baseline and 0.36 sub-stepped;
  at K=8, 335 vs 1.04). This is the mechanism behind the 58× regression measured in
  `docs/LOOP_STABILISERS.md`.
- **Training-Free Looped Transformers (arXiv 2605.23872).** Loops a contiguous
  mid-stack block of a *frozen* checkpoint and reports real gains on Qwen3-4B /
  Qwen3-30B-A3B / Moonlight-16B-A3B. Two things from it are implemented here:
  (a) it loops a **contiguous mid-block**, not a prefix; (b) for **MoE** it iterates
  in *layer* mode, not block mode, because "block-mode becomes unstable, since at
  iteration i the gating network of every MoE layer in the window sees a slightly
  perturbed hidden state and routes to a different subset of experts than at iteration
  i−1, and the accumulated routing-induced noise eventually overpowers the intended
  refinement."

That last point is the sharpest one for this engine, because this engine is MoE-first.

## 2. What was implemented

Three orthogonal pieces, all off by default, all inference-time only, none of them
touching the GGUF.

### 2.1 The window is a range, not a prefix — `loop_start` / `loop_end`

`compile_model_bytecode` now derives an explicit execution list (prefix → K passes over
the window → suffix) and stores it in `ModelBindings::layer_order`. Both the decode walk
and both batched prefill paths consume that list, so the loop geometry is defined in
exactly one place. The window is `[loop_start, loop_end)`, and the legacy prefix
spelling still works, so no existing invocation changes meaning.

Why this had to be a single list rather than three loops: the decode path and the two
prefill paths previously each open-coded `for pass { for l in 0..loop_span }`. Three
copies of the geometry is three chances for them to disagree, and a disagreement
between prefill and decode is the exact bug class Gate H was written to catch.

### 2.2 Block vs per-layer iteration — `loop_layer_mode`

- **Block** (default): `(L_a ∘ … ∘ L_b)^K` — the window is re-applied as a unit.
- **Layer**: `L_b^K ∘ … ∘ L_a^K` — each layer is iterated in place before the next.

Identical instruction count, different order. Block is what the dense results favour.
Layer is what MoE checkpoints need, for the routing-noise reason above. The engine
cannot know which a given checkpoint was trained for — a stock GGUF carries no
recurrence metadata — so this is a choice the caller makes and the gate asserts the two
are genuinely different paths (V4c), not an alias.

### 2.3 K/V replay — `loop_replay_kv`

This one is a correction, not a feature copied from a paper.

A looped attention layer visits the same position more than once per token. Unhelped, it
calls `store_kv()` on every visit, so the second visit **overwrites** the key/value the
first visit wrote — and every earlier token that was prefilled against the first version
now attends over a value it never saw. The cache stops being a record of what was
computed. GLM-5.4 handles this by having the second pass reuse the keys and values the
first pass's sparse attention selected; `loop_replay_kv` is the same idea in its
simplest form: save each looped layer's row on pass 0, restore it on later passes, so the
recurrence re-reads what it wrote.

Cost is one row per looped layer (`n_kv_heads × (head_dim + v_dim)` floats), allocated at
open. It is **off by default**, because turning it on changes what the model attends over
and that is a decision, not a fix. With it off, the overwrite still happens and that is
measured rather than assumed benign (V5b/V5c).

## 3. What is measured, and what is not

**Measured (Gate V, synthetic 12-layer fixture):** the window is honoured (16 layer
passes for a 4-layer band at K=2); the three placements produce three different outputs;
block and layer mode produce different outputs; replay is off unless enabled, changes
the output when enabled inside an attention window, and is inert when no loop is
configured; and with `loop_count == 1` the run is **bit-identical** to the pre-change
engine — verified against a hash taken from the previous build (`036ae4bc…`), because a
loop change that silently alters the non-looped path is the worst possible outcome.

**NOT measured:** whether any of this improves output quality on a real checkpoint.
Gate V tests mechanism only. That distinction is not pedantry here — the earlier LOOM
work measured a **58.6× perplexity regression** from naive ×2 looping on Tiny-Moe
(`docs/LOOP_STABILISERS.md`), and the published gains in arXiv 2605.23872 come with
*sub-stepping* (the loop treated as a finer ODE integration with damping), which this
engine does not implement. Mid-band placement plus layer mode plus K/V replay removes
three specific defects; whether what is left is better than not looping at all is an
open question that needs a real checkpoint and a ppl harness.

## 4. What the papers do that this engine still cannot

| Paper's mechanism | Why it is out of reach here |
|---|---|
| Loop-specific low-rank adapters (arXiv 2610.40325) | Requires weights that do not exist in a stock GGUF. +1.1–4.3% params, and they *beat* identical-weights looping. |
| Per-loop routers (`moe.router_per_loop` in LOOM) | `w_router` is bound per layer (`bytecode.cpp:260`). Cannot be expressed by a checkpoint that has one router per layer. This is the component that produces expert diversity across passes, and its absence is the signature we measured: 0/16 top-1 agreement between loop 1 and loop 32. |
| Sub-stepping / damped integration (arXiv 2605.23872) | The published gains depend on it. Implementing it without the trained post-loop layers is exactly the regime where the toy experiment degrades 320×. |
| Trained loop gates (GLM-5.4, Inkling) | Training-time. |
| Second pass reusing the first pass's *selected* sparse positions | Partially reachable: `loop_replay_kv` reuses the row, but the selection is recomputed from the new query. Matching GLM-5.4 exactly needs the selection set stored per position. |

## 5. Verdict

The user's instinct — "only specific layers should be looped, not all" — is what the
literature says too, and it is now a supported placement rather than an impossible one.
But placement is a *necessary* fix, not a sufficient one: every design that reports
gains also trained for the loop. The honest state of this feature is:

> The engine can now express the placement and iteration strategy that the papers
> identify as correct, and it no longer corrupts its own KV cache when the recurrence
> revisits a position. Quality on a stock checkpoint remains unmeasured and the one
> measurement that exists (×2 on Tiny-Moe) is a 58.6× regression.
