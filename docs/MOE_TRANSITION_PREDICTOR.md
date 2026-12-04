# Sequence-transition expert prediction (MoE-Infinity)

Status: **implemented, opt-in, unmeasured for quality.** Closes the last real gap
identified in `docs/ARXIV_DEEP_DIVE.md` §3.

---

## 1. What the paper does

MoE-Infinity (arXiv:2401.14361) targets batch-size-1 MoE inference, where the binding
cost is expert load latency, not arithmetic. Two observations drive it:

1. **Activation sparsity is extreme at batch size 1.** A token touches a tiny fraction of
   the experts, so almost everything is a miss unless something predicts it.
2. **Expert *activation sequences* are highly correlated across adjacent tokens.** The set
   of experts a layer activates for token *t+1* is strongly related to what it activated
   for token *t*.

So it records the observed activation trace, selects a representative trace, and drives
both replacement and prefetch from it — reporting 3.1–16.7× latency reduction over
vLLM/Ollama/DeepSpeed/BrainStorm. The step that matters is **order-aware prediction**: the
predictor is a model of the *sequence* of expert selections, not of the current hidden
state.

## 2. What was already here, and why it was not this

`FatePredictor` (`src/moe/predictor.h`) predicts **spatially**: it evaluates the current
residual against the router gates of layers *l+1* and *l+2*, costing a GEMV against a
future router. That answers "which experts will the next *layer* want".

It cannot answer "which experts will *this* layer want on the next *token*". During
autoregressive decode those are different questions, and the second one is the one that
determines whether a slot is still resident when it is asked for. This is the gap the
deep dive recorded, and it is not a bug in `FatePredictor` — it is a different signal.

## 3. What was built

`TransitionPredictor` (`src/moe/predictor.h`, `src/moe/predictor.cpp`):

| Property | Value |
|---|---|
| Model | first-order Markov counter, `(layer, prev_expert) -> counts[successor]` |
| Capacity | 8 successors per cell (`kMaxPredicted`), weakest evicted when full |
| Memory | `n_layers × n_experts × 8 × 2 B` counters + 1 B/cell bookkeeping ≈ **160 KiB** at 64×256 |
| Allocation | once at open, and only when enabled |
| Training | none; no gradients, no extra weights, no second forward pass |
| Counters | **saturating** at `0xFFFF`, so a long sequence cannot wrap them |
| Ties | broken on lower expert id, so identical data gives an identical ranking |
| Per-sequence state | `new_sequence()` clears the predecessor so a new prompt is not predicted from the last expert of the previous one |

Wiring, in the decode path beside the spatial predictor:

```
route -> observe_decision(layer, ids, k)   // learn (prev -> each selected)
      -> predict(layer, last_id, topk)     // what this layer expects next token
      -> record_prediction + prefetch_experts_async
```

Routing, arithmetic and logits are untouched. The feature changes **which experts are
resident**, and Gate W8 asserts bit-identical logits with it on and off — the same
contract Gate T3 and Gate J hold the expert policy to.

Two design decisions worth stating:

- **`observe` runs before `predict` on the same decision.** That is deliberate: the
  predictor is asked about the *next* token having just learned from this one, and it
  means the table is never asked a question it could have answered from the decision it is
  currently making.
- **`new_sequence()` had to clear per-layer state, not just a global flag.** The first
  version cleared only `has_prev_`, and Gate W6c failed: `observe_decision` consults
  `has_prev_l_[layer]`, so the first decision of a new prompt was still recording a
  transition from the *previous* prompt's last expert. That is a real correctness bug with
  a quiet symptom (a slightly-wrong table), and it is why the gate tests the reset path
  explicitly.

## 4. What is measured, and what is not — read this before quoting anything

**Measured (Gate W, synthetic 16-expert MoE fixture):**
- inert unless enabled (W1b);
- the table learns and ranks by count (W2c), ties deterministic (W3b);
- the successor set is bounded and only returns observed ids (W4b/c);
- saturating counters still order correctly after 70k observations (W5b);
- `new_sequence()` really drops the predecessor (W6c) and out-of-range indices are
  rejected (W6d);
- the engine issues predictions and every hit counted is an actual selection (W7b);
- **logits are bit-identical on vs off** (W8b).

**Measured, and meaningless as a quality number:** on the synthetic fixture one 24-token
decode produced 467 predictions of which 278 matched a selected expert. That is not a
58% hit rate in any useful sense. The fixture's routers are random, so "predicting" an
expert that the router also picks is close to predicting a coin flip that happened to
land the same way — and because `n_experts_used = 2` out of 16, the base rate for a
random guess is already ~12%.

**NOT measured:** whether this reduces cold misses on a real checkpoint. That needs
(a) a trained MoE whose routers are concentrated, and (b) a miss-counting harness. Neither
exists here: `moe-large` and `Tiny-Moe` fixtures have random weights, and Gate C/J/T have
already established that routing-shape measurements on random weights say nothing about
quality. This is the same blocker that makes M10's 0/213 misses uninterpretable.

The honest claim is therefore exactly this:

> The engine can now predict expert reuse across tokens, which it could not do before.
> The predictor is training-free, bounded, allocation-free on the hot path, and provably
> does not change the computation. Whether it pays for itself on a real model is an open
> measurement.

## 5. What it would take to answer the open question

1. A trained MoE checkpoint small enough to run (Tiny-Moe at 90 MB is the candidate; it
   could not be fetched through the available connector because it exceeds the 100 MB
   inline limit).
2. A ppl harness tokenizing real text (the one used for the LOOM measurement in
   `docs/LOOP_STABILISERS.md` is the template).
3. A cold-miss counter at 10–35% expert residency, comparing: LFU|LRU, spatial-only,
   transition-only, and both. The measurement that killed M1's headline (+4% misses) is
   the same methodology that would give this one meaning.
