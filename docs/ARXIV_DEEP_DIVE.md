# Deep dive: the 70-paper list, paper by paper, against the code

Supersedes the triage in `docs/ARXIV_REVIEW.md` §2–4 where they disagree; §1 (integrity) is
unchanged and was corrected separately.

Status: **assessment.** Claims about Moksha name the file or grep. Claims about a paper come
from its abstract, fetched and read — not from its title. **Where I did not fetch a paper, this
document says so** rather than reading the title back to you.

Two things in here are new measurements, not assessment:
* **M1 heat ranking is now measured and wrong** (§7).
* **LOOM's full recipe is training-time in every component** (§6, from the released code).

---

## 0. The list is one paper short of what it claims

`research-ARXIV-docs.txt` is **byte-identical** to `ARXIV-docs.txt` (same md5
`580be89b…`). No new papers. The deep dive therefore covers the same 70.

---

## 1. What "we have this" means in this repo

Moksha is a CPU-first, memory-bounded inference engine. Three facts decide almost every row:

1. **No training loop, by standing rule.** Anything that is a *recipe for producing a model* is
   out of scope, however good.
2. **Standard GGUF in, standard logits out.** The engine cannot rely on artefacts a stock
   checkpoint does not carry (loop scale vectors, per-loop routers, draft heads).
3. **Bit-exactness is a contract** (Gate B). A mechanism that changes arithmetic must be
   opt-in and labelled; one that only changes *residency* must be provably logit-neutral.

With those, most papers sort cleanly.

---

## 2. MoE expert caching — the cluster that matters most here

| # | Paper | What it actually does | Moksha | Verdict |
|---|---|---|---|---|
| 1 | **MoE-Infinity** (2401.14361, fetched) | Traces expert activation over decode, **selects a representative trace**, and drives replacement + prefetch from it. 3.1–16.7× latency vs vLLM/Ollama | Heat EMA per expert (`expert_policy.cpp:120`) captures *how much* an expert is used, not *in what order*. No trace, no cross-layer sequence model | **GAP — and the most promising one on this list** (§3) |
| 2 | HOBBIT (2411.01433) | Mixed-precision expert offloading: load misses at lower precision | `--bp-tail-thresh` drops bitplanes on cold experts (W7) | **Equivalent idea, different axis.** Ours is bitplane-granular, theirs is format-granular |
| 3 | HybriMoE (2504.05897) | CPU/GPU scheduling + cache mgmt | Per-layer policy only (M7 MISSING) | N/A without the GPU path (M9 DARK) |
| 4 | DAOP (2501.10375) | Data-aware offloading, predictive pre-calculation | `issue_fate_lookahead` predicts **2 layers ahead** from the router (`engine.cpp:1862`) | **We have the predictive half.** Their horizon is longer |
| 5 | BuddyMoE (2511.10054) | Expert redundancy → use a similar resident expert | **M10 SHIPPED**, Gate N: 46 substitutions, bit-identical, misses 52→20 | **Ahead of the list.** Ours is gated and off by default with a measured refusal case |
| 6 | SMoE (2508.18983) | Expert substitution, task-specific | Same as above | **Ahead** |
| 7 | Not All Experts Equal (2402.14800) | Prune/skip experts by importance | No pruning | Offline + different model. N/A |
| 8 | EAC-MoE (2508.01625) | Compressor aware of expert selection; shows **quantisation changes router choices** | — | **Warning worth heeding**, not a feature: any future low-bit expert variant must re-validate *routing*, not just weights |
| 13 | SSD offload considered harmful (2508.06978) | Energy-per-token of SSD offload | `--io` modes, cold-byte counters | Measurement methodology only. Could justify a comparison; nothing to build |

**Summary of this cluster:** we are **ahead** on substitution (5, 6) and on cold-tail
precision (2); **level** on prediction (4); and **behind on exactly one thing** — trace-level
sequence prediction (1).

---

## 3. The one real gap: MoE-Infinity's trace predictor

What they do that we do not: record the *sequence* of expert activations, find a
representative trace, and use **ordering** to drive replacement and prefetch.

What we do instead, and its limit:

* `issue_fate_lookahead` predicts `cur+1..cur+2` **from the current residual** — content-based,
  2 layers deep, recomputed every step.
* `ExpertPolicy` heat is a **per-expert EMA** — it knows expert 7 is hot, not that expert 7 is
  hot *right after* expert 3.

Ordering is information we throw away. A first-order transition table — `P(expert@L+1 | expert@L)`
counted at runtime — is:

* **training-free** (it is a counter, not a model),
* **model-agnostic** (no checkpoint support needed),
* **cheap** (`n_experts² × n_layers` 16-bit counters; 24×32² = 24 KB for our fixture),
* and it **complements** the existing lookahead: the residual predicts *what fits this input*,
  transitions predict *what the previous token's routing implies*.

Measured evidence that this could pay, from `docs/M5_FORWARD_EVICTION.md`: the content-based
2-layer lookahead already cut misses **5.5%** at 20% residency. A transition predictor attacks
the same misses from a second angle.

**Honest limits before anyone builds it:** the transition signal only exists if routing is
correlated across layers, which is a property of *trained* models. On the random-weight fixtures
in this repo it will look like noise, exactly as substitution did (M10: 0 substitutions in 213
misses on random weights). The measurement that decides it needs a real MoE.

---

## 4. Quantisation cluster (15–26)

| # | Paper | Relationship to us |
|---|---|---|
| 15–18 | GPTQ, AWQ, SmoothQuant, OmniQuant | **Producers of artefacts.** W2 already ships encoders for every type incl. `PTQ1_0`; these decide *how weights are made*, not how they are run. N/A to the engine |
| 19–21 | SpQR, SqueezeLLM, QuIP | Outlier storage / non-uniform bit-width. Would need new GGUF types; no gain over existing k-quants at our sizes |
| 22 | QuIP# (Hadamard + lattice codebooks) | **We have the Hadamard half**: `arch_registry.cpp:479` reads `prism.hadamard.*` incl. `normalized-sylvester-walsh-hadamard`. Lattice decode is a new kernel family with AVX2/NEON cost — not obviously better than `TQ1_0` |
| 24, 25 | QuaRot, SpinQuant (rotation to kill outliers) | Same Hadamard machinery, already present. SpinQuant's *learned* rotation is a training step → N/A |
| 26 | Bitnet 1.58-bit | **Fully shipped** (W1/W2), including the encoder. The listed Bitnet *checkpoint* has no ternary tensors at all — see `USER_GUIDE.md` §27.5 |

**Verdict: we match this cluster for inference.** The only unimplemented item (lattice codebooks)
competes with a kernel we already have.

---

## 5. KV cache cluster (27–43)

| # | Paper | Relationship |
|---|---|---|
| 27 | PagedAttention | Register tracks prompt cache once (K5/S3). We are **not** paged; our KV is a per-layer ring with exact sink slots |
| 28, 29 | KIVI (per-channel K, per-token V), KVQuant | **Real, narrow gap.** `--kv-mode roto4/roto3` is a block-scaled rotation, not per-channel-key/per-token-value. Could improve the existing codec |
| 30 | GEAR (low-rank + sparse error) | Needs a residual term our codec lacks |
| 31 | TurboQuant | Our `MOKSHA_KV_TURBO4` exists; benchmarked against `ortho4`/`roto3` in `moksha-bench` |
| 32 | StreamingLLM (attention sinks) | **Shipped**: `kv_cache.cpp:362` "exact FP16 Protected Attention Sinks [0..3]" + 32-slot local ring |
| 33–41 | H2O, SnapKV, PyramidKV, Quest, InfiniGen, DuoAttention, RazorAttention, SparQ, KV-Compress | **The genuinely open axis: budgets are global, not per-layer or per-head.** `set_sparse_top_m` sets ONE value (`kv_cache.h:44`); `--kv-top-m` is global. Per-head/per-layer budgets are the extension with real headroom (§8) |
| 42, 43 | LongBench, RULER | Benchmarks. Adopting them means making a long-context *claim* we currently do not make. Only worth it alongside §8 |

**Verdict: level on sinks and rotation; behind on per-head budget allocation; ahead on having a
measured recall path at all** (K10 measured 91.5% of attention mass in the last 49 of 55
positions).

---

## 6. Looped transformers — LOOM, and why our experiment failed for the reason it did

Fetched `github.com/hed-ucas/LOOM` (the repo the user linked). Its README lists **six**
components. Every one is a **training-time** setting:

| LOOM component | Config key | Can inference apply it to a stock GGUF? |
|---|---|---|
| Residual scaling | `arch.cycle_residual_scale`, `cycle_scale_lambda` | No — `loop_mid_w_` reads `blk.N.loop_mid_scale.weight` from the checkpoint, which stock GGUFs lack. It has been a **silent no-op** on every untrained checkpoint |
| Embedding re-injection | `arch.embed_inject_mode=loop_start_mix_soft` | **Arithmetic yes, benefit no** — implemented and measured, see below |
| Per-loop routers | `arch.moe.router_per_loop` | No. `w_router` is bound per layer (`bytecode.cpp:260`); there is no per-loop router and no `grep router_per_loop` hit. This is the component that produces LOOM's headline effect (14 distinct experts across 9 loops vs 6) |
| Looping Residual | `arch.attn_res`, `dual_axis` | No — needs trained carry weights |
| MoE output RMSNorm | `arch.ffn_branch_rms=affine` | No — affine params are trained |
| Segmented backprop | `arch.bp_segment_len` | Training |

**This explains our own measurement.** We implemented re-injection (the only parameter-free
member of the six) and it recovered **1–2% of a 58× regression** (`docs/LOOP_STABILISERS.md`).
That result is not surprising in hindsight: re-injection is one of six coupled components, and
the one that actually diversifies computation — **per-loop routers** — cannot exist without
training. LOOM's abstract says the gain comes from "each loop contributing new computation";
without per-loop routers every loop routes to the *same* experts, so loops add FLOPs and no
diversity. Our measurements showing top-1 agreement of **0/16** between x1 and x32 passes are
the signature of exactly that.

**Verdict: LOOM is not an engine feature. It is a training recipe, fully confirmed by its own
released config.** No amount of inference-side arithmetic substitutes.

---

## 7. M1 heat ranking: measured, and it is wrong

Taken because M5's numbers hinted at it. Method: `moe-large` fixture (24 layers × 32 experts),
20% / 35% expert residency, budget 900 MiB so the slot count is the limit, **five prompt seeds**
per arm, 200 decode steps, miss counts (deterministic).

| slots resident | v1.5 LFU\|LRU | v1.6 heat-ranked | heat is |
|---|---|---|---|
| 10% | 13927 | 14103 | **+1.26% worse** |
| 20% | 10246 | 10702 | **+4.45% worse** |
| 35% | 7206 | 7622 | **+5.77% worse** |

Per-seed, at 20%: LFU|LRU `1908, 2184, 1989, 2131, 2034` vs heat `2029, 2288, 2037, 2184,
2164`. **Heat loses on every one of five seeds**, and the loss grows as residency grows.

So M1's "30% fewer cold reads, 50.3→35.3 MiB" headline does **not** reproduce on this fixture,
in sign or in magnitude. The register is corrected to `SHIPPED — but see caveat` with these
numbers. Mitigating fact: `expert_policy_mask` defaults to **0** (`engine.cpp:4337`), so no
user is getting this unless they ask for it. It is a wrong *opt-in*, not a wrong default.

The diagnosis is the bit layout: `victim_cost` packs heat into bits [56..40] (16 bits) and read
age into [31..0], so the ordering is **lexicographic by heat first** — a 0.1% difference in a
slow EMA outranks a 20-tick difference in read age. Confirmed directly by calling the function:
a hot expert read at tick 1 costs `43233346959966209`, a cold one read at tick 999 costs
`68169720923111`. Heat wins by 3 orders of magnitude.

### 7.1 The fix was tested, and it is a separate mode, not a replacement

Bit 4 (`policy_mask & 16`) selects an alternative key: read age on top, heat underneath
quantised to 8 bits as a tie-break. Measured over 10 seeds at 20% residency:

| key | total misses (10 seeds) | at 35% (5 seeds) |
|---|---|---|
| v1.5 LFU\|LRU | 20969 | 7206 |
| v1.6 heat-first (current default when enabled) | **21799 (+4.0%)** | **7622 (+5.8%)** |
| age-above-heat (bit 4) | **20777 (−0.9% vs LFU)** | **7192 (−0.2%)** |

So age-above-heat removes the harm but does **not** beat plain LFU|LRU by a margin worth a
feature. And it is not a drop-in replacement: Gate J's J2 asserts that the activation-ranked key
must prefer a *hot-but-old* expert over a *cold-recent* one — that is M1's stated design intent,
and an age-dominant key necessarily violates it. The two are therefore kept as **separate modes**
with the numbers published, rather than one silently redefining the other. Which is correct
depends on the routing distribution, which is why neither is claimed as the general answer.

---

## 8. What is actually worth building, ranked

1. **Per-head / per-layer KV budgets** (§5). `set_sparse_top_m` is one global number; the recall
   index already accepts a per-call `top_m` and a `kv_head` (§5 of `kv_fetch.h`). Wiring a
   per-layer vector is a contained change to a planner that already exists, and the two
   measurements we have (91.5% mass in the last 49 positions; K10's suggestion of a far budget
   of 1) say budgets should not be uniform. **Highest value / lowest risk.**
2. **A hybrid heat+recency victim key** (§7). We have positive evidence that the current key is
   mis-ordered. Small change, measurable, and it fixes an existing opt-in rather than adding a
   feature.
3. **MoE-Infinity-style transition prediction** (§3). New, training-free, but unmeasurable on
   this repo's fixtures — it needs a trained MoE, same blocker as every other residency result.
4. **KIVI-style per-channel K / per-token V** (§5). Improves an existing codec; needs the
   codec to carry a per-channel offset, which is the same primitive as register row K4.

Nothing in the list justifies: regenerating quantised weights, adding a training loop, porting
a GPU scheduler, or building lattice codebooks.

---

## 9. Where we are genuinely ahead

Worth stating plainly, because the framing of "what can we take from them" hides it:

* **Expert substitution** (M10) — shipped, gated, with a **measured refusal** on models with no
  redundancy (0 substitutions in 213 misses). Papers 5 and 6 propose the idea; none of the list
  reports the negative case.
* **Ternary including the encoder** (W1/W2) — most engines consume bitnet artefacts; we can emit
  them.
* **Bit-exactness as a gate** — Gate B compares RESIDENT vs PAGED vs TRIMMED at 0-byte logit
  diff across 176 routed selections. That is a stronger determinism contract than any paper in
  this list states.
* **Gate T's "prove it can fail"** discipline — we disabled M5 deliberately to confirm the gate
  goes red. Novel mechanisms here are accompanied by a demonstration that their test is not a
  no-op.
