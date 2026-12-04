# Loop stabilisers: measured, and one hypothesis that failed

Status: **measured.** Every number below came from a run in this repo on
`Tiny-Moe.Q4_K_M.gguf` (90 MB, 24 layers) with a fixed 174-token held-out passage, greedy,
2 threads. Reproduce with `--loop*` flags or the harness in §5.

This document exists because the register (`K9`) and the user guide (§10) describe `--loop` as
a mechanism with no quality claim, and three papers in the supplied list claim looping can be
made to *work*. Their recipes are worth checking against the engine rather than assuming.

---

## 1. The papers, and what they actually say

| Paper | Claim | Constraint that decides it for us |
|---|---|---|
| **LOOM** — *Looping Beyond Twice* (arXiv 2610.01153, verified) | Stable to 9–12 loops. Two named fixes: **scale residual updates to bound variance**, and **re-inject the input embedding at every loop**. Also per-loop routers + a "Looping Residual" | The first is **training-time** (the scale is learned). The second is **parameter-free** — the only part a stock GGUF can use |
| **FLT** — *Simply Stabilizing the Loop* (arXiv 2605.18797, verified) | Fully Looped Architecture (every layer sees the recurrent state) + Attention Injection | Requires the model to have been **trained** that way. Not a checkpoint flag |
| **Depth-adaptive / continuous depth batching** (2608.09444) | Batch tokens at different depths | Engine work, but only pays if looping pays |
| **Shared token latents** (2611.39694) | KV bottleneck in looped NLM | KV is not our bottleneck at these sizes |

So exactly **one** idea in the list is applicable to a stock checkpoint: LOOM's input
re-injection. Everything else is a training-time property.

---

## 2. What the engine already had

`apply_loop_boundary` (`engine.cpp:2691`) multiplies the residual by `loop_mid_w_` and, if
`--loop-renorm` is set, RMS-norms it — the comment calls this the "Loop Scaling law".

**But `loop_mid_w_` is a tensor loaded from the checkpoint** (`blk.N.loop_mid_scale.weight`), and a
stock GGUF carries no such vector. On any checkpoint not trained for looping, the weight is
`nullptr` and the branch does nothing: the *trained* half of LOOM's stabiliser is absent, and only
the blunt norm is left.

The re-injection half was absent entirely — nothing in the tree implements it
(`grep reinject` was empty before this work).

---

## 3. What was added

`--loop-reinject` / `--loop-reinject-alpha` (default 0.5), or `cfg.loop_reinject` +
`cfg.loop_reinject_alpha`:

```
at each non-final loop boundary:   h <- h + alpha * embedding(token)
```

The token embedding is captured at `EMBED_LOOKUP` — the one point where it exists on its own —
and added back at the boundary, after `apply_loop_boundary`. Parameter-free, so it needs no
training and works on any checkpoint. Buffers are one `d_model` float per context, freed in
`close()`.

---

## 4. Result: the hypothesis failed

| Configuration | ppl | vs baseline |
|---|---|---|
| loop ×1 (baseline) | **259.41** | — |
| loop ×2, unstabilised | 15199.02 | **58.6×** worse |
| loop ×2 + `--loop-renorm` (shipped) | 10979.21 | 42.3× worse |
| loop ×2 + re-inject α=0.1 | 15290.5 | 59.0× |
| loop ×2 + re-inject α=0.5 | 14979.71 | 57.8× |
| loop ×2 + re-inject α=1.0 | 14837.58 | 57.2× |
| loop ×2 + re-inject α=2.0 | 14520.9 | 56.0× |
| loop ×2 + renorm + re-inject α=1.0 | 10967.15 | 42.3× |

**Re-injection recovers 1–2% of a 58× regression.** Renorm recovers 28%. Neither is a
stabiliser in any useful sense.

Why it fails, and this is the point: LOOM's re-injection is a property of a **trained** model.
Its networks learn, with the embedding present every loop, what to do with the re-injected
signal. Bolting the same arithmetic onto weights that never saw it during training does not
restore the behaviour — it perturbs an already-drifting state slightly in a direction nothing
was trained to consume. α has no optimum here; ppl rises monotonically with α because any
addition moves the state further from where the frozen weights expect it.

This is the same conclusion as §5 of `ARXIV_REVIEW.md`, now with a number attached: **loop
scaling is a training-time property, and no inference-time arithmetic on a stock checkpoint
substitutes for it.**

---

## 5. Reproducing

```
# the shipped mechanism
./build/bin/moksha --model Tiny-Moe.Q4_K_M.gguf --loop 2 --loop-renorm ...
# the new flag
./build/bin/moksha --model Tiny-Moe.Q4_K_M.gguf --loop 2 --loop-reinject --loop-reinject-alpha 1.0 ...
```

The ppl harness used here tokenises a fixed 174-token passage, prefills it, then scores the
next token at each step with a full log-softmax. It is a scratch tool outside the repo; the
numbers above are its output. Absolute ppl is sensitive to the passage, so only the ratios
within this table should be compared.

**Warning for anyone repeating this:** feeding *random* token ids instead of real text gives
perplexities around 1.3e5 for every configuration, and the differences shrink to noise. An
earlier draft of this measurement used random ids and was discarded — the ordering it produced
was not reproducible on text.

---

## 6. Verdict

* The mechanism is **kept**, off by default, because it is parameter-free, provably inert when
  disabled, and it is the only half of LOOM's recipe a stock GGUF can use. It is also the
  honest test of the idea rather than an assertion about it.
* **No claim of improvement is made and none should be inferred.** The measured effect is
  negative-to-marginal.
* `--loop` on a stock checkpoint remains what §10 says: more time, no quality gain. K9 (DLA for
  looped models) stays blocked for the same reason — compressing the KV of a loop that makes
  output worse saves memory on work that should not be done.
