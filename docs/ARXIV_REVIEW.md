# Review of the 70-paper arXiv list: what is usable, what is already shipped, what is a trap

Status: **triage only. Nothing in this document is a measurement.** Every claim about Moksha
was checked by reading the tree, and the file/grep used is named. No paper was downloaded and
no experiment was run for this review. Rows this document marks USABLE are proposals, not
results.

Companion reading: `docs/OPTIMISATION_GAPS.md` (the register) governs priority. This document
does not reorder it; it maps an external reading list onto it.

---

## 0. The headline

Of 70 papers and 11 "doc" one-liners, **55 map onto something already in the register** —
overwhelmingly onto rows that are already SHIPPED or already recorded as DEAD. The genuinely
new ideas that fit this engine's constraints are **four**, and only two of them are cheap.

The list is a good literature survey and a poor task list, for two structural reasons:

1. **A large fraction requires training.** Omitting, merging, or re-purposing layers and experts
   (SVD-LLM, ASVD, Dense2MoE, SMoE, pruning) is a model-preparation task. Moksha has no training
   loop and cannot gain one; entries that need one are not engine work.
2. **A large fraction is already shipped under a different name.** Hadamard outlier handling,
   expert substitution, activation-aware KV, attention sinks, early exit — all present, some for
   several versions. See §3 for the measurements.

---

## 1. Integrity check on the list itself

**FACT.** All 70 IDs parse as `YYMM.NNNNN` and the sequence numbers are in the expected
per-month range. The 2207–2511 IDs match titles I recognise.

**CORRECTION (first published in this file, retracted same day).** An earlier version of this
section claimed the fifteen `2612.*` / `26xx` entries were *future-dated* and therefore
unverifiable, because "today is 2026-12-01". **That was wrong on two counts.**

1. **The date was wrong.** The sandbox `date` reads `Fri Dec 4 2026`; in IST that is
   **4 December 2026, 14:13**. I asserted 1 December from session context instead of running
   `date`. December 2026 is four days old, not zero.
2. **The reasoning was also wrong on its own terms.** arXiv IDs are `YYMM` assigned at
   *submission*, and the sequence number counts the whole month. A paper submitted on 1 Dec is
   `2612.0xxxx` and is real on 2 Dec. "Same month as today" was never evidence of
   non-existence, so the conclusion did not follow even from the wrong date.

**What survives, demoted to unverified.** None of this can be confirmed from this sandbox:
`export.arxiv.org` returns `Empty reply from server` (checked; a known-good 2023 ID fails
identically, so it is the sandbox and not the IDs). The entries remain **unverified**, which is
the ordinary state of any citation I have not opened — not a red flag.

**One cheap consistency signal, stated with its assumptions.** If the mirror is standard arXiv
at a typical 20–24k submissions/month, then 3.55 days into December implies sequence numbers up
to roughly **2400–2900**. Six of the nine `2612` IDs fall inside that; three are above it:

```
2612.02987   2612.02990   2612.03959
```

That is suggestive and nothing more: submission volume is an estimate, and deep-learning IDs may
cluster later in the month. It is **not** grounds to disbelieve those three — only to check them
before relying on them.

**Practical consequence.** Register row **K4** (SealKV per-channel offset) is still marked
`citation unverified`, but for the honest reason — nobody here has opened the paper — rather than
because the paper is claimed not to exist. If you can reach arXiv, confirming or dropping K4 is
an hour's work.

## 2. Where the list actually matches the engine

Mapping against `OPTIMISATION_GAPS.md` register rows:

| Register row | List entries | Verdict |
| :--- | :--- | :--- |
| M5 Belady / next-use eviction | 1 MoE-Infinity, 4 DAOP, **PACER** | **USABLE.** M5 is the top-ranked MISSING MoE row (2.1× fewer copies, lossless, per its own citation). PACER adds resource-aware prefetch + hint-protected replacement on flash |
| M10 resident substitution | 5 BuddyMoE, 6 SMoE | **ALREADY SHIPPED**, off by default, Gate N. Papers are corroboration, not new work |
| M7 cross-layer pool | 3 HybriMoE | New-ish. Static cross-layer pool is MISSING |
| D10 early exit | 59 LayerSkip, 60 CALM, **52** | **ALREADY SHIPPED** (Gate R). The papers are *training* methods; the register already says so in more detail than the list does |
| K4/KV codec | 30 GEAR, 31 TurboQuant, **SealKV** | Real gap; the SealKV citation is unverified here (§1) |
| K1/K2 KV | 28 KIVI, 29 KVQuant | Already shipped in effect (`roto4` 3.21×); KIVI's per-channel-K / per-token-V is a different axis and could improve `roto4` |
| W1/W2 ternary | 26 Bitnet, 54 <1.58-bit | **ALREADY SHIPPED** (`TQ1_0`/`PTQ1_0` incl. encoder). 54 needs ternary models that exist |
| W7 sidecar | 9 QMoE, 12 LLM-in-a-flash | Already shipped; these are design precedents |
| S3/K5 prompt cache | 27 PagedAttention | Register tracks it once as K5/S3. Not new |
| D8 n-gram draft | 48 REST | Already shipped (n-gram drafter) |

Fifteen map to already-shipped rows. That is the largest single category, and it means most of
this list does not change the plan.

---

## 3. What I checked in the tree, and found already done

Each of these is a list entry that looks like new work and is not. Grep evidence given so it can
be re-run.

| Idea | Where it already is |
| :--- | :--- |
| Hadamard / rotation outlier handling (QuaRot 24, QuIP# 22, SpinQuant 25) | `arch_registry.cpp:479` reads `prism.hadamard.*` incl. `"normalized-sylvester-walsh-hadamard"`, block size, axis, tied output |
| Attention sinks (StreamingLLM 32) | `kv_cache.cpp:362` "exact FP16 Protected Attention Sinks [0..3]" + 32-slot local ring |
| Early exit on a confidence proxy (CALM 60) | `engine.cpp:4174 gate_skips_layer` / `ee_should_exit`; criterion is relative residual change per layer (O(d_model)) |
| Expert substitution (BuddyMoE 5, SMoE 6) | register M10 SHIPPED, Gate N: 46 substitutions, bit-identical logits, misses 52→20 |
| Ternary LUT kernels (26, 54) | `TQ1_0 TQ2_0 Q1_0 Q2_0 PQ1_0 PQ2_0 PTQ1_0` in `types.h`, kernels, engine, Gate A |
| Cross-request KV sharing (27) | register K5/S3 — one gap, tracked once |
| Looped-model KV (K9 / DLA) | `--loop` exists; **no** contrast-code or cross-loop mean code (`contrast_code`, `cross_loop`: zero hits) |

The honest conclusion: **the list's most impressive-sounding items are the ones this engine
already does.** Reading it as a to-do list would re-implement shipped features.

---

## 4. The genuinely new items, ranked

Only four survive the training constraint (no training loops) *and* are not already shipped.
Ranked by cost, per the register's rule.

### 4.1 CHEAPEST — DLA for looped models (list #*DLA 2612.02990*) — CONFIRMS K9, cite unverified

K9 is already in the register as MISSING, with the note "We have `--loop`, so this is available".
DLA's idea is to store cross-loop *mean* KV plus a low-dimension contrast code, with a variant
that keeps exact recent tokens. That is a storage-format change against a mechanism that exists,
which is the cheapest class of work here.

**Caveat, and it is the reason this is not simply adopted:** DLA is one of the `2612` citations.
Treat the design as plausible, not as established.

**Bigger caveat from our own data.** The loop measurements from this session (still not
committed — see §5) found that looping a stock checkpoint *degrades* the distribution badly:
Tiny-Moe held-out ppl 107.6 at ×1 → 2542 at ×2 whole-model, 145.4 best case with ×2 first-6
layers; Tiny-LLM 140.4 → 22,387. Compressing the KV of a loop that makes output worse saves
memory on work you should not be doing. **DLA is only worth building once a loop-trained
checkpoint exists** — which is the same blocker as K9 already carries.

### 4.2 USABLE — activation sparsity for quantized weights (list #53, arXiv 2511.04477)

Nothing in the tree does activation sparsity; grep for `act_spars|activation.ski|zigzag` returns
nothing. The paper's contribution is the *zigzag layout* that keeps the fast path contiguous when
activations are sparse, and it is explicitly aimed at quantized weights on personal devices —
which is this engine's exact target.

**Why it is a real fit:** it is inference-time only, it composes with the existing k-quant and
ternary kernels rather than replacing them, and the failure mode is measurable (accuracy vs
skipped fraction) exactly like the ARD lossy-skip row (W6) which is already instrumented.

**Why to be careful:** W5 already records the negative result that trained dense FFNs have **no
exact-zero sparsity** (0 / 7128 superblocks omitted). So the win here is *approximate* skipping,
which puts it in W6's territory, not W5's. Any implementation owes a W6-style monotone curve
before it is believed.

### 4.3 USABLE WITH CARE — per-head / per-layer KV budgets (list #35 PyramidKV, #41 KV-Compress, #38 DuoAttention)

The engine has `--kv-top-m` (K2) and a dual-band planner (K3/K10) but **uniform per-layer
budgets**. PyramidKV's pyramidal funnel and KV-Compress's per-head rates both attack that.
DuoAttention's retrieval-vs-streaming head split is the cleanest version: full history for
retrieval heads, small for streaming ones.

The engine already has the harder half: exact sink slots plus a local ring
(`kv_cache.cpp:362`), which is structurally DuoAttention's "streaming" side. Extending budgets
per layer is a change to an existing planner, not a new subsystem.

**Care:** #41 KV-Compress is *paged* per-head compression; Moksha's KV is not paged, so the
mechanism needs translating, not porting.

### 4.4 IGNORE — the rest of the "new" list, and why

| Entry | Why not |
| :--- | :--- |
| 55 SVD-LLM, 56 ASVD, 57 differentiable bit-widths | Model preparation. Needs the original weights and an offline decomposition pass. **Already recorded as DEAD** in `DENSE_SIDECAR_RESEARCH.md` §4 for this problem: raises quality per byte, does not reduce bytes read per token unless bit-width drops |
| 58 Dense2MoE | Upcycling *creates* a MoE by training. No training loop, and the output is a different model |
| 51 cognitive-load gating | Duplicates D10's mechanism with a different signal (entropy/surprisal instead of residual delta). Could be tested as a **second predictor for the existing gate** rather than a new feature — but it needs logits inside the layer loop, which `ee_should_exit` currently avoids |
| 45/46/47/49/50 speculative variants | D4/D5 already ship speculation, measured 0.70×–1.11×. Medusa/EAGLE need **trained draft heads**. SpecInfer's tree verification is a bigger change to a path with a mediocre measured payoff |
| 40 SparQ, 36 Quest, 37 InfiniGen, 39 RazorAttention, 33 H2O, 34 SnapKV | All KV selection/sparsity. K2 already ships bounded recall and K10 measures that 91.5% of attention mass sat in the last 49 of 55 positions. Worth reading as design background; not obviously additive |
| 15–21 quantization papers (GPTQ, AWQ, SmoothQuant, OmniQuant, SpQR, SqueezeLLM, QuIP) | These are *quantizers* producing artefacts. W2 already ships every encoder incl. `PTQ1_0`. The only actionable idea is AWQ's activation-informed channel scaling, which is a model-prep step |
| 23 additive quantization | Lattice lookup decode cost on AVX2/NEON is real, and W-rows already carry a LUT path. Would compete with `TQ1_0` rather than add |
| 13 SSD energy | Measurement methodology for the SSD tier, not a mechanism. Could justify a `--io` comparison; nothing to build |
| 42/43 LongBench, RULER | Benchmarks. Useful if we ever claim long-context quality — currently we do not, so adopting them means adopting a claim |
| 10 PowerInfer, 11 PowerInfer-2 | Hot/cold *neuron* locality. Needs activation profiling per checkpoint; different from expert-level heat which M1 already ships |
| 14 DeepSeek-V3 report | Architecture reference for models the engine registers; guidance, not a feature |
| 44 speculative decoding framework | Reference for exact sampling/verification. Already implemented; useful as a correctness oracle |
| 7/8 expert pruning / EAC-MoE | Pruning is offline; EAC-MoE's "quantization changes router choices" is a *warning* worth noting: it means any future low-bit expert variant must re-validate routing, not just weights |

**On the 11 doc one-liners:** eight of them (`2612.*` and `2611.05306`) are unverified for the
same reason as the rest — nobody here has opened them (§1). Of the rest, `AttnEx`'s per-layer head allocation
overlaps 4.3, and `You don't need long context` is an argument, not a mechanism.

---

## 5. What this list cannot fix

Two things it is worth being blunt about, because both are active misconceptions:

**It does not unblock Falcon-H1.** Nothing in the list addresses the actual blocker, which is
that the checkpoint on hand is non-conforming: the official fork refuses it for a missing
`falcon-h1.ssm.mamba_d_ssm` key, and a reconstructed copy loads then segfaults. The 90M GGUF
variants on the mirror may be better-formed, but **the mirror is unreachable from this sandbox**
(`hf.tst.eu` gives `Empty reply from server` on http and `SSL_ERROR_SYSCALL` on https — same
class of block as HuggingFace). Whitelisting it would let me check; until then this is
unverified, not disproven.

**It does not make `--loop` profitable.** K9/DLA compress the KV of looped inference. This
session's measurements (uncommitted, `USER_GUIDE.md` §10 still silent on quality) found looping a
stock checkpoint multiplies perplexity. The list offers nothing that changes that, because the
problem is that stock GGUFs were not trained with loop layers.

---

## 6. Recommended order

1. **Do nothing from this list yet.** The register's shipped/open boundary is already correct
   against it; 55 of 70 entries land on existing rows.
2. **Re-source the SealKV register row (K4).** It is described as the cheapest remaining win and
   currently rests on a citation nobody here has opened. If the per-channel-offset idea can be justified
   against the actual `kv_cache.cpp` codec, keep it; otherwise demote it. This is a doc fix and
   costs an hour.
3. **Activation sparsity (4.2)** is the only genuinely new buildable mechanism, and it wants a
   W6-style curve before any claim.
4. **Per-head KV budgets (4.3)** next, as an extension of the existing planner.
5. **Ask about the mirror.** If `hf.tst.eu` is reachable, a conforming Falcon-H1 GGUF would
   convert the Falcon work from "blocked on a bad file" to "blocked on Mamba2", which is real
   progress and the only path that unblocks anything in this list's neighbourhood.
