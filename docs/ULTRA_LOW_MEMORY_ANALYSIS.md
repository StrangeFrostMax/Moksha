# Ultra-low-memory dense vs MoE: assessment, Pareto, and the unused lever

Status: **analysis + measured anchors.** Numbers marked `[measured]` came from a run in
this repo during this analysis. Numbers marked `[arith]` are arithmetic from measured
inputs. Numbers marked `[paper]` are the source paper's own claims and are **not**
verified here. Nothing in this document is implemented; §7 is the only section that
proposes work.

Fixture for every local measurement: `moksha-genmodel dense-large` →
24 layers, `d_model=1024`, 16 heads / 8 KV heads, `n_ff=2816`, vocab 8192, 165 MiB.
Hardware: 2 logical cores, AVX2. **Ratios transfer; absolute tok/s do not.**

---

## 0. Executive answer

The user's question is *"how do I stop a token being compared against all the KV stuff,
and find something nobody has used for dense + MoE at ultra-low memory."*

Three things are true, and they reorder the whole problem:

1. **KV is not the bottleneck. Weights are.** `[measured]` the engine defaults to
   `roto4` KV, which is **3.21×** smaller than fp16 on the fixture
   (198.01 MiB → 61.69 MiB at 4096 ctx, from `--plan`). `[arith]` at 8K context the KV
   cache is **1.7 % of the bytes touched per token for an 80B Q4 and 6.5 % for an 8B**.
   The KV/weight crossover point is **116K tokens (8B) to 464K tokens (80B)**. Cutting
   KV by another 10× removes at most 1.7–6.5 % of the traffic.
2. **The 80B dense case is a quantisation problem, not a memory-hierarchy problem.**
   `[arith]` 80B at Q4_K_M is 45.2 GiB of weights and cannot stream at more than
   **0.51 tok/s** on a 25 GB/s DDR4 laptop, because every token must touch all 45.2 GiB.
   No caching, slicing, prefetching or eviction scheme changes that. At 2.6 bits
   (2-bit + scales) it is 24.2 GiB → 0.87 tok/s. **The only way to make 80B dense usable
   on ≤40 GB is to make each weight bit carry more model** — i.e. GSQ-class grid
   quantisation, whose paper explicitly supports projecting back into the GGUF K-Quant
   format `[paper 2604.18556]`.
3. **There is a lever in this repo that no surveyed paper uses, and it is the answer.**
   Streamed interior layers already draft at **zero disk I/O** through a rank-4 secant
   surrogate (`eval_dense_secant`, `src/vm/engine.cpp:3011`). Every other low-memory
   system in the literature drafts with *weights* — a smaller model, an MTP head, a
   pruned copy, an expert subset. **A drafter that costs 4 vectors per layer instead of
   a second model has never been combined with batched multi-sequence verification.**
   That combination is §7 and it is the recommended build.

The "compare the token only to the layers it hit" idea (§5) is arithmetically closed for
a dense model, but it is **exactly right for the surrogate path** — and that reframing is
what produces the novel mechanism.

---

## 1. Flowcharts: how a dense model is handled vs how an MoE is handled

### 1.1 Dense, streamed — what this engine does today

```
token t, batch width B (slot_count)
  │
  ├─ embed(t)
  │
  └─ for l = 0 .. L-1            ← EVERY layer, EVERY token. No exceptions.
       │
       ├─ attention(l)           KV[l] from RAM, roto4, sinks+window exact
       │                         cost = B · ctx · 594 B/layer   (independent of l's weights)
       │
       ├─ [I/O] acquire_layer(l) issue DMA for W_gate|W_up|W_down of layer l
       │        └─ the ONLY source of cold bytes: L × 3·d·d_ff bytes, read whole
       │
       ├─ ffn(l) = W_down · act(W_gate·x ⊙ W_up·x)
       │        └─ ARD may skip 256-dim superblocks ONLY if exactly zero  [measured: 0/7128]
       │
       ├─ [draft] if l is streamed and secant_cnt_[l] > 0:
       │        └─ eval_dense_secant() replaces the FFN for DRAFT tokens, 0 bytes read
       │           rank-4 U/V, recycled x, cos² weighted, ε-gated  ← the unused lever
       │
       └─ prefetch(l+1)          1 layer lookahead
  │
  ├─ LM head  (Q8 cluster shortlist under streaming)
  └─ sample → next token

bytes per token  =  all weights  +  B·KV(ctx)         ← weights always dominate at ≤8K
serialisable?      yes: B sequences share one acquire_layer()  [measured 3.30× at B=4]
```

**The invariant that matters:** in a dense model the *set* of layers a token touches is
always all of them, and the *set* of weights is always all of them. There is no routing
to exploit. The only quantities available to reduce are (a) how many bits each weight
occupies, (b) how many sequences share one pass over those bits, (c) how many tokens one
pass produces (speculation), (d) whether a cheaper function can stand in for the read
(draft, with exact verification).

### 1.2 MoE, streamed

```
token t, batch width B
  │
  ├─ embed(t)
  │
  └─ for l = 0 .. L-1
       │
       ├─ attention(l) + GDN(l)      same as dense; KV/GDN state from RAM
       │
       ├─ router(l) = softmax(W_r · x)          ← tiny, always resident, always read
       │     │
       │     ├─ top-k experts chosen            ← the SET varies per token
       │     │
       │     ├─ HOT  (in HBM/RAM pool)  → 0 cold bytes
       │     ├─ COLD (on NVMe/sidecar)  → acquire only k experts, not the whole layer
       │     │                            cost = k · 3·d·d_ff  (k/n_experts of dense)
       │     └─ MISS policy: Belady (farthest-next-use), not LRU   [paper 2.1× fewer copies]
       │
       ├─ experts = Σ_k  g_k · E_k(x)
       │
       └─ prefetch(l+1) driven by router preds / previous-step routing

bytes per token  =  backbone  +  Σ_l (k/n · layer_bytes if all cold)
                   +  B·KV(ctx)  +  PCIe/NVMe copies on miss
serialisable?      partly: the SET differs per sequence, so sharing needs a union
```

**Three structural differences that decide every design choice:**

| | Dense | MoE |
|---|---|---|
| Layer set per token | always all L | always all L (attention) |
| FFN weight set per token | always all | k/n of each layer, token-dependent |
| Can a miss be avoided by reordering? | no | **yes, but only with future demand** |
| Cold bytes, B=1, 8B model | 4.5 GiB Q4 | backbone + k/n·experts |
| Effect of B on cold bytes | ÷B (perfect) | ÷B only if routing sets are unionable |
| Effect of speculation | strong (amortises the whole model) | strong, but hidden-state drift lowers acceptance `[paper RIVET 1.55×]` |
| Quality cost of dropping capacity | unacceptable | a real, tunable dial |

**Consequence for the "novel way" question:** dense has no recovery path. MoE has one
(the router is a cheap predictor of *which* bytes matter, and every paper shows routing
is highly predictable one step ahead — `[paper 2611.36634]` reports Jaccard 0.94–0.97
between consecutive steps; `[paper 2611.15842]` reports 96 % of Belady's benefit from
16 tokens of lookahead). Dense has no such oracle. **So the novel mechanism has to
manufacture a dense analogue of the router — and that is precisely what the secant
surrogate is.**

---

## 2. Assessment table — every document supplied

Transferability is scored against *this* engine: does the mechanism reduce bytes read
per accepted token, raise acceptance, or reduce KV bytes, and can it be built here?

### 2.1 Decode-path / drafter / speculation

| arXiv | Short name | Core claim and the number | Transfer | Cost | Verdict |
|---|---|---|---|---|---|
| 2610.40325 | Loop Your Transformer | Full-stack looping best at fixed params; gains saturate then reverse; middle-block better under compute limits; PLT needs current-token embedding preserved and separately normalised | **Already built** (`--loop`, `--loop-layers`) `[measured 27.1→13.4→6.9 tok/s at ×1/×2/×4]` | zero | **Document + measure; do not port** |
| 2611.28550 | CCAMoE | Cache-only drafting: reuse *resident* experts as the drafter, no draft weights; draft-guided expert prefetch; cost-aware draft length; up to 2.33× | High for MoE | Medium | **Adopt for MoE path** |
| 2612.01990 | RIVET | Training-free MoE self-speculation by skipping low-impact FFN layers; up to 1.55×; degrades less with batch. Skipping a whole FFN perturbs hidden state and *changes the top-k set* → lower acceptance | High | Low | **Adopt; the failure mode is the design constraint** |
| 2611.35534 | SpecZip | Drafter trained on PCA + reverse-water-filling compressed hidden states. Uniform bits destroy acceptance at 16×: TurboQuant 80.57 %, OPQ 94.68 %, PQ 94.63 % → variance-allocated KVTC 99.36 %, PCA-RWF **99.65 %**. 1.95–3.25× faster than online training | Medium (needs a drafter to train) | High | **Ignore until a drafter exists** |
| 2612.02987 | PACER | HBF expert prefetch/cache; hint-protected replacement; copy-preserving reads; write throttling; 1.46× over FLINT, 3.56× over H3; flash lifetime 3.54× | Low (needs HBF) | High | Ignore |
| 2611.36634 | Temporal expert caching (DLM) | Exploits *diffusion* step locality: hidden-state cosine 0.97, routing Jaccard 0.94–0.97; per-expert output caching + prefetch + CPU SwiGLU fallback; 9× at 12 GB | **Mechanism no, insight yes** | Low | **Take the fallback insight**: 32 KB of activations to host ≪ 6.3 MB of weights over PCIe |
| 2611.31869 | RankServe | Value GPU residency by *savings per byte* under per-expert rank and token load; variable-rank grouped GEMM; 1.69–2.29× TTFT, 1.71–2.48× TPOT | Low (needs low-rank MoE ckpt) | High | Ignore |

### 2.2 Expert residency / scheduling

| arXiv | Short name | Core claim and the number | Transfer | Cost | Verdict |
|---|---|---|---|---|---|
| 2611.15842 | Belady expert eviction | Evict the expert whose next use is farthest → **2.1× fewer copies than LRU at zero quality loss**, within 3.5 % of optimum. Next **16 tokens** of demand recovers **96 %**; past-count rules only 27 %. Every fixed-expert-set policy that beats LRU costs ≥0.067 nats | **High** | Low | **Top MoE pick** |
| 2611.11533 | Ostinato | One static cross-layer GPU expert pool reused every pass; resident routes on GPU, cold on CPU with no PCIe copy for short turns; 2.5–6.6× lower tool-turn wait; DeepSeek-V4.1-Flash 335 GB at 1.81–2.19× over llama.cpp | Medium | Medium | Adopt after Belady |
| 2611.40668 | HeteroMoE | Per-call CPU/GPU partition from live activation + roofline; 1.45–4.40× (R1) / 1.51–3.70× (K2); KTransformers falls 35 %→11 % of theoretical best as batch grows | Medium | Medium | Adopt for CPU+GPU boxen |
| 2611.20119 | CECAR | Cache *and* reuse-distance co-aware routing; margin-bounded logit perturbation inside the top-ranked set to keep routing stable; ML eviction policy; Qwen3-30B-A3B 12.5 tok/s on 16 GB, 4.5× | High for on-device | Medium | **Adopt: the margin-bound is the correctness guard** |
| 2612.02987 | PACER | see above | Low | High | Ignore |

### 2.3 KV / context

| arXiv | Short name | Core claim and the number | Transfer | Cost | Verdict |
|---|---|---|---|---|---|
| 2612.02036 | SealKV | Trellis-coded KV; "sealed blocks" expose a **subtractable per-channel offset** shared by neighbours that rotation cannot remove; lifts three existing quantisers by **up to 32 points** on GPT-OSS-120B retrieval; lossless at 3+ bits; 2-bit 6.6× shrink; 2.81×/3.44× decode at 64K | **Highest single-point gain** | Low–Medium | **Do first** |
| 2612.01782 | AlignKV | Block (not token) granularity fixes "retention fragmentation"; 75,778-param learned block scorer; 8B B=512 @32K: **90.6 % exact span recovery vs 14.8 % heuristic, 9.4 % SnapKV** | Medium | Medium | Adopt if eviction is enabled |
| 2612.01288 | CARVE | Chunk-pair repair for stitched RAG KV; position-aware rescaling of reused VALUEs; F1 +4.1 over CacheBlend, 8.71–62.31× TTFT; 28.7 % of residual errors are distractor leakage | Medium | Medium | Only if prefix reuse ships |
| 2612.01823 | Dual-Band Attention | Training-free block-sparse *prefill*; 2.07× vs FA2, 1.82× vs FA3 at 128K, −0.5 RULER; density 18.2–23.8 % at 97 % mass | Medium (prefill only) | Medium | Adopt for long prefill |
| 2612.01233 | AttnEx | Per-layer indexer head allocation by attention coverage; ~15 heads vs 64/32; 1.52× TTFT, 1.76× at 1M | Low (needs sparse-attn model) | High | Ignore |
| 2612.01902 | PickPack | Training-free context extension: map every q–k pair into the trained window; skip key blocks by pre-softmax logits; +1.0–11.0 pts, 1.2× faster 128K→1M | Low | Medium | Ignore |
| 2612.02990 | DLA | For *looped* models: full-dim cross-loop mean + low-dim contrast codes; 23.5 % less resident memory, +2.29 pts over 12 comparisons; exact KV in a recent window | **High (we have loops)** | Medium | **Adopt with `--loop`** |
| 2612.01267 | Recurrent/attention division | GDN carries, attention matches+copies; **bilateral Ruiz scaling cuts recurrent state 48.0→12.4 MiB at 98.78 %/98.80 % top-1 agreement**; joint state+KV payload 3.7–5.0× smaller | **High (GDN exists)** | Low | **Adopt: pure scaling, no retrain** |
| 2612.02307 | GDN state compression | Shared calibrated value basis across layers+requests + per-request residual; rank-1 writes; INT8 coefficients **9.17× at batch 8**, RULER −0.09/−0.26 | High | Medium | Adopt after Ruiz |

### 2.4 Quantisation / weights

| arXiv | Short name | Core claim and the number | Transfer | Cost | Verdict |
|---|---|---|---|---|---|
| 2604.18556 | GSQ | Gumbel-Softmax learned grid assignment, group scales, scalar/symmetric → **compatible with existing GGUF K-Quant kernels**; closes most of the 2–3 bit gap to QTIP; **improves existing checkpoints and projects back to the same format**; scales to trillion-param MoE | **Highest leverage on the 80B case** | High (offline tool) | **Do first for >40 GB** |
| 2512.13886 | OPTIMA | One-shot pruning as per-column QPs sharing one Hessian; rAPDHG solver with per-column certificate; +0.61/0.56/1.01 pts at 50 %/2:4/60 %, up to +3.97; 8B in 40 h / 60 GB | Low (pruned models are a different artefact) | High | Ignore |
| 2611.37471 | Memory–sparsity scaling laws | Choose architecture by regime: PKM when capacity ≫ compute, MoE intermediate, dense when compute ≫ capacity; roofline **7.6× PKM over MoE** on mobile | Low (architectural) | — | Cite in the design note only |
| 2611.31154 | ALF | Every sublayer attends to deeper layers at the *previous position*; −0.022/−0.024 nats at 1.1 % decode FLOPs; MoE-4.0B 45.1→47.0 % over 17 tasks; intermediate/deep layers dominate | **Requires a retrained model** | — | Note only |
| 2611.24379 | MoE-Context | Block-level context switching in one KV with reversible notes + masking; lookup 93→119/120. **Its own learned decide-pass fails: linear probe 80→110/120, doesn't transfer, keyword search beats it** | Medium | Low | Adopt the notes+mask primitive, not the decide-pass |
| 2612.01288 | CARVE | see above | Medium | Medium | — |

### 2.5 Off-topic — stated plainly so the table is complete

| arXiv | Short name | What it actually is | Verdict |
|---|---|---|---|
| 2602.02016 | DASH | **Training** optimiser: batched block preconditioners + Newton-DB/Chebyshev inverse-root solvers; 4.83× faster Shampoo steps | Out of scope — training-time only |
| 2601.17979 | Batch SVD | GPU batched one-sided Jacobi SVD kernel | Out of scope — no inference mechanism |
| 2512.09642 | Inexact GS / AMG | Forward Gauss–Seidel for Gram systems in s-step CG and AMG coarse solves on MI GPUs | Out of scope — HPC PDE solvers |
| 2602.03096 | PRISM | **Optimiser**: innovation-augmented polar decomposition for Muon | Out of scope — training-time only |

These four are worth zero lines of inference work. Naming them as such is the point of
the table: a paper list is not a roadmap, and 4 of the 26 documents have no mechanism
that survives contact with a decode loop.

---

## 3. 5W1H

### 3.1 On the goal as stated

| | Answer |
|---|---|
| **What** is actually being minimised? | Not "KV comparisons" — **DRAM bytes per accepted token**. Every token must read all weights (dense) or the routed subset (MoE); KV is 1.7–6.5 % of that at 8K. |
| **Why** does it look like a KV problem? | Because attention is the part with a `ctx` term, so it is the only term that grows. It starts *small* and grows to parity only at 116K–464K tokens. Optimising it early is optimising the wrong axis. |
| **Who** is constrained? | Single-box, ≤40 GB, 12–16 GB VRAM plus system RAM, one user. There is no batch of 512 to amortise against, which is why every datacentre paper's headline (AlignKV B=512, SpecZip 16× cache) needs its own scoping. |
| **Where** does the time go? | NVMe/DRAM bandwidth on the weight stream. Compute is idle. `[measured]` the fixture runs at 27 tok/s resident where the theoretical DRAM ceiling is ~40 tok/s — i.e. **~68 % of the roof with no streaming at all**. |
| **When** does KV matter? | >116K context for an 8B, >464K for an 80B. Almost never for chat; always for long-document/RAG. |
| **How** do we win? | (1) fewer bits per weight [GSQ], (2) more sequences per pass [done: 3.30×], (3) more tokens per pass [secant draft + B-wide verification], (4) fewer KV bytes [SealKV/Ruiz], (5) never read a byte whose function can be predicted and exactly verified [§7]. |

### 3.2 On the user's layer-slicing proposal

| | Answer |
|---|---|
| **What** was proposed | Keep layers on disk, and have a token "compare only to the layers it hit". |
| **Why** it feels right | MoE genuinely does this — routing means a token touches k of n experts. Dense has no router, so there is no analogous subset. |
| **Where** it breaks | Dense decode touches **every layer once per token**. Slicing into per-layer files changes *granularity and locality* of the same bytes, not their count. |
| **Who** benefits | Only under RAM pressure, where layer-granular pinning/eviction beats file-granular; and only for prefetch accuracy. |
| **When** it becomes a real win | When the *header* of a sliced layer (norm weights + a rank-r correction) is resident and the body is only read when the surrogate's residual fails the gate — i.e. it becomes the surrogate path, not a slicing path. |
| **How** to do it correctly | Store per-layer `U (r×d)`, `V (r×d)`, recycling weights alongside the body. Rank 64 = **5.50 %** of the layer's FFN bytes; rank 16 = **1.37 %** `[arith]`. That is the price of never reading 95 % of the layer for draft tokens. |

---

## 4. Pareto: ranked by bytes-per-accepted-token removed per unit of work

`[arith]` traffic per accepted token, 8K context, roto4 KV, 25 GB/s DDR4 ceiling:

| Model | B=1 plain | B=1 +1.5 accepted | B=2 +1.5 | B=4 plain | B=4 +1.5 |
|---|---|---|---|---|---|
| 8B Q4 | 4.83 GiB (4.82 tok/s) | 1.93 (12.06) | 1.03 (22.65) | 1.44 (16.16) | **0.58 (40.40)** |
| 27B Q4 | 15.69 (1.48) | 6.28 (3.71) | 3.23 (7.21) | 4.26 (5.47) | **1.70 (13.67)** |
| 40B Q4 | 23.07 (1.01) | 9.23 (2.52) | 4.71 (4.94) | 6.13 (3.80) | **2.45 (9.49)** |
| 80B Q4 | 45.95 (0.51) | 18.38 (1.27) | 9.35 (2.49) | 12.07 (1.93) | **4.83 (4.82)** |
| 80B @2.6 bit | 24.6 (0.87) | 9.8 (2.05) | 5.0 (4.0) | 6.5 (3.1) | **2.6 (7.7)** |

Ranked by leverage (*multiplicative* effect on the metric that matters):

| # | Lever | Gain | Cost | Status |
|---|---|---|---|---|
| **P1** | **2 bits saved per weight (GSQ-class)** | 1.87× on every model, dense *and* MoE, no kernel change | offline tool, weeks | **not started — the only lever that fixes 80B** |
| **P2** | **Batched multi-sequence decode** | `[measured]` **3.30×** speed / 3.57× bytes at B=4 | **done** (PR #32) | shipped |
| **P3** | **Speculative draft that costs no weights** | 1.6×→4× depending on acceptance | medium | **the novel slot — §7** |
| **P4** | **SealKV per-channel offset on existing KV codecs** | paper claims **up to 32 pts** on 2-bit retrieval; byte win 1.0–1.5× | days | **highest ratio of gain to effort** |
| **P5** | **Belady expert eviction, 16-token lookahead** | **2.1×** fewer copies at zero quality loss | days–weeks | MoE only |
| **P6** | **GDN bilateral Ruiz scaling** | state **48.0→12.4 MiB** at 98.8 % agreement | days | hybrid models only |
| **P7** | AlignKV block granularity | 90.6 % vs 14.8 % span recall — an *accuracy* lever, not a byte lever | weeks | only if eviction ships |
| **P8** | CECAR margin-bounded cache-aware routing | 4.5× on-device; also a stability guard | weeks | MoE, on-device |
| **P9** | Ostinato / HeteroMoE placement | 1.4–2.2× over llama.cpp-class | weeks | MoE + mixed hardware |
| **P10** | Layer slicing as locality | sub-file prefetch accuracy; enabling RAM-pressure eviction | days | *not a byte reduction* |

**DLA / GDN-compression / Dual-Band / CARVE / AttnEx / PickPack / OPTIMA / PACER /
SpecZip / RankServe / ALF / the four off-topic papers: below the Pareto frontier for a
single-user ≤40 GB box.** They are not wrong; they optimise axes that are not the
binding constraint here.

---

## 5. The layer-slicing question, closed with arithmetic

> "If I slice a dense model into layers and keep them on disk, will token generation
> compare the token only to the layers it hit — does that cut the GB the token is
> compared against?"

**No — and the reason is structural, not an implementation detail.**

Dense decode is a fixed pipeline: `t → layer 0 → layer 1 → … → layer L-1 → logits`. A
token does not "hit" a subset of layers; it traverses all of them, and each traversal
needs that layer's full FFN weight matrix. Therefore:

```
bytes per token  =  Σ_{l=0}^{L-1} bytes(W_l)   +   B · KV(ctx)
```

Splitting `W` into L files, or L mmap regions, or L sidecars, changes **none** of the
terms. Slicing is a question about *where the bytes live and in what order they arrive*,
not about *which bytes are needed*. Concretely it buys:

* better prefetch resolution (one layer per DMA instead of one file region),
* layer-granular pin/evict under RAM pressure,
* the ability to keep the *small* parts of a layer (norm weights) resident while the
  *large* parts (FFN matrices) stay cold.

That third point is the only one that turns into a byte reduction, and it does so only if
something can *stand in* for the cold part. Which is the next section.

What slicing cannot do: reduce what a token is compared against, unless the model has a
router (MoE) or an oracle that proves a layer's contribution is small (speculation +
exact verification). Dense has neither by construction.

**Where the real "only compare to what it hit" win lives — and does not.** `[measured]`
on the fixture, the certificate track is monotone in its tolerance and nothing else is:

| Mode / tolerance | Superblocks omitted | Share |
|---|---|---|
| `--ard exact` (default, lossless) | 0 / 7128 | 0 % |
| `--ard cert --ard-eps 0.015` (default) | 0 / 7128 | 0 % |
| `--ard cert --ard-eps 0.5` | 0 / 7128 | 0 % |
| `--ard cert --ard-eps 1.0` | 172 / 7392 | 2.3 % |
| `--ard cert --ard-eps 2.0` | 484 / 7392 | 6.5 % |
| `--ard cert --ard-eps 5.0` | 1192 / 7128 | 16.7 % |

Two conclusions, one of them uncomfortable:

1. **Exact-zero skipping finds nothing.** At 256-dim superblock granularity a trained
   dense FFN has no exactly-zero output panels. The lossless path is byte-neutral: it
   costs a fraction of compute and returns 0 % of the traffic.
2. **Even a tolerance of 5.0 skips only 16.7 %**, and every point above 0.5 is an
   *output-space* omission — it changes the answer. There is no free lunch hiding in
   structural sparsity of dense FFNs.

Therefore **resource-based skipping is a dead end and prediction-based skipping is the
only remaining door** — which is the entire justification for §7, and the reason the
existing `eval_dense_secant` path is the most interesting code in the repo.

> Minor reporting artifact, logged not fixed: the denominator alternates between 7128
> and 7392 superblocks for the same model and prompt. 7392 − 7128 = 264 = 24 layers × 11,
> so the extra panels are counted, not omitted, on some runs. It does not affect the
> omission *ratio* materially but it makes cross-run comparison sloppy and should be
> pinned down before ARD numbers are quoted externally.

---

## 6. Ten-iteration internal debate

**Iteration 1 — "Attack KV."**
*For:* the user's framing; attention is the only `O(ctx)` term; SealKV's +32 pts is real.
*Against:* `[arith]` KV is 1.7–6.5 % of per-token bytes at 8K. A 10× KV win is a 1.5–6 %
win. **Killed as a primary lever; retained as P4 (cheap, do it anyway).**

**Iteration 2 — "Attack quantisation."**
*For:* 80B Q4 = 45.2 GiB → 0.51 tok/s, unusable. 2.6 bits → 24.2 GiB → 0.87 tok/s.
Still slow, but it is the difference between "impossible" and "reads slowly".
*Against:* needs an offline tool and a quality story. GSQ is the only surveyed method
that lands in the **existing GGUF K-Quant kernels** and can *improve* current
checkpoints, so the risk is contained.
**Survives as P1.**

**Iteration 3 — "Attack batching harder."**
*For:* `[measured]` 3.30×; more slots would be more.
*Against:* width is capped at 4 by the GDN refusal and `max_seq_len % width`; and the win
requires *concurrent demand*. For a single user typing one prompt there is no second
sequence. **Batching is a server lever, not a latency lever.** Survives as P2 (shipped),
demoted for single-user.

**Iteration 4 — "So for one user, only speculation helps."**
*For:* `[arith]` B=1 with 1.5 extra accepted tokens = 2.5× fewer bytes per token
(4.83 → 1.93 GiB on 8B). Same order as batching, with no concurrency requirement.
*Against:* `[measured]` on the fixture, speculation produced **0 accepted tokens over 23
verify steps** — because there is no MTP head in the fixture. A drafter is not free.
**Speculation is the right axis and the drafter is the open problem.**

**Iteration 5 — "Buy a drafter."**
*For:* SpecZip shows a compressed-hidden-state drafter retains 99.65 % acceptance.
*Against:* that drafter must be *trained*, and the 16× cache is 2.2–3.4 TB. For a
single-box engine this is a second model on disk, second memory footprint, second
quantisation to maintain. **Rejected for v1; it is a product decision, not an engine
optimisation.**

**Iteration 6 — "Borrow the model's own head (MTP / prompt-suffix)."**
*For:* free — already in the engine (`--draft-k`, `--no-spec`).
*Against:* `[measured]` 0 accepted on a model without an MTP head, and prompt-suffix only
fires on repeat text. Real but narrow.
**Survives as the baseline; insufficient alone.**

**Iteration 7 — "Skip layers like RIVET."**
*For:* training-free, 1.55×, and it degrades *less* with batch — which composes with P2.
*Against:* RIVET's own finding is that skipping an entire FFN perturbs the hidden state
enough to change the top-k expert set, collapsing acceptance. For a **dense** model the
damage is worse: there is no router to absorb the perturbation, and `[measured]` ARD
proves exact-zero skipping finds nothing. **The granularity is wrong: whole-FFN is too
coarse, exact-zero is too strict.**

**Iteration 8 — "So use a *learned* cheap stand-in for the FFN, with exact verification."**
*For:* this is the only point on the axis between "too coarse" and "too strict". And the
repo already contains one: `eval_dense_secant` — rank-4 `U`/`V` per layer, accumulated
from real `(x̂, ffn_out)` pairs, cosine²-weighted, ε-gated, **zero disk I/O**
(`src/vm/engine.cpp:3011`, `kSecantRank = 4`).
*Against:* `[arith]` a rank-4 surrogate costs 160 KiB/layer = 0.34 % of that layer's FFN
bytes, so the *storage* is free — but that is the *draft* path. The **verify** path still
has to read the real weights, so the win depends entirely on acceptance rate.
**Survives, and is the first mechanism in this analysis that nothing in the literature
duplicates.**

**Iteration 9 — "Then compose the two things we have and nobody else has together."**
*For:* The repo has (a) a zero-I/O weight-free drafter and (b) a batched decode path that
runs B sequences through one weight pass with structural bit-exactness. Every paper
surveyed drafts **per sequence** and then verifies **per sequence** — CCAMoE, RIVET,
SpecZip, DSpark, MTP all do. **Nobody drafts B sequences from surrogates and then
verifies all B·(k+1) positions in a single weight pass.** That is the unused composition:
the drafter's cost is already zero, so widening the batch costs only verification, and
verification is exactly what the batch path already amortises 3.30×.
*Against:* B=4 × (k+1=5) = 20 positions per pass; `[measured]` B=4 costs 3837 ms for 4
slots vs 12672 ms sequential. Position count is not the binding cost — *weight bytes per
pass* is, and that is fixed by B, not by k. **The arithmetic holds.**

**Iteration 10 — "What kills it?"**
Three things, stated as falsifiable gates rather than hopes:
1. **Acceptance.** `[measured]` the fixture accepts nothing from the MTP path, so the
   secant path's acceptance is **unmeasured today**. If rank-4 cos² gating gives <1 extra
   accepted token at B=1, the whole mechanism is worth <1.6× and should be abandoned in
   favour of P1.
2. **Rank.** Acceptance will scale with rank, and rank 64 costs 5.50 % of the layer's
   bytes — at which point the drafter is no longer free. The useful window is rank ≤32
   (2.75 %) and it must be *measured*, not assumed.
3. **Drift.** A surrogate trained on *resident* layers may not transfer to *streamed*
   interior layers where `x̂` has already accumulated surrogate error. Iteration 9's
   premise — that error does not compound across the streamed block — is untested and is
   the single most likely source of failure.

**Debate conclusion.** P1 (bits per weight) and the §7 mechanism are the only two levers
that change the answer for a single user on ≤40 GB. They are independent and compose:
GSQ decides whether an 80B fits, and the surrogate+wide-verify mechanism decides whether
it runs fast once it fits. Everything else in the 26 documents is P2 or below.

---

## 7. The unused lever, precisely

**Name:** cross-sequence surrogate drafting with batched exact verification
(**CSDV**). Nothing in the surveyed set does it; the two halves each exist separately.

```
                        one weight pass over layer l  (bytes: 3·d·d_ff)
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        │                            │                            │
   seq 0 draft from Σ r·d bytes   seq 1 draft                 seq B-1 draft
   rank-r secant, 0 cold bytes    same                       same
        │                            │                            │
        └──────────── k+1 candidate tokens each, B·(k+1) total ────┘
                                     │
                    VERIFY: one batched forward pass
                    (B·(k+1) positions share ONE acquire_layer)
                                     │
              accepted prefix per sequence → next pass
```

Why it is not just "speculation with extra steps":

* **The drafter is free and shared.** A per-sequence drafter costs B× memory and B×
  compute to produce B×k candidates. A per-**layer** surrogate costs `2·r·d` floats
  regardless of B, so widening B from 1 to 4 costs **zero** additional drafter bytes.
  This is the composition the literature misses, because the literature's drafters are
  models and models do not scale to zero.
* **The verify pass is the only cost, and it is already amortised.** `[measured]` B=4 =
  3.30× speed and 3.57× bytes. Adding `k` positions per slot adds *positions*, not
  *weight bytes*.
* **It manufactures a router for dense models.** The router is the reason MoE tolerates
  aggressive skipping: it predicts which bytes matter. `eval_dense_secant` is a
  rank-r prediction of an FFN's output from its input; a cosine gate against the current
  `x̂` is exactly a router score. Dense gets a router for the first time.

**Where "compare only to the layers it hit" becomes true.** The surrogate's residual is
the hit/miss signal. A draft token whose residual stays inside the gate never reads the
layer body; only verify positions do. So the sliced layout the user proposed becomes
correct *by construction*: the resident header (norms + `U`/`V`) is what the token is
compared against, and the body is read only by the small number of verify positions.

**Falsification plan (this is the work, and the acceptance bar is stated up front):**

| Gate | Measurement | Pass | Abandon |
|---|---|---|---|
| C1 | extra accepted tokens per pass at B=1, rank 4/8/16/32, on a model with **trained** weights (not the fixture) | ≥1.0 at rank ≤16 | <1.0 → stop, ship P1 only |
| C2 | cost of rank 16 | ≤1.37 % of layer FFN bytes | >5 % → cap rank |
| C3 | acceptance at B=1 vs B=4 | degrades <15 % | worse → the batch path does not compose |
| C4 | surrogate error across a streamed block vs a single layer | no compounding (ρ ≥ 0.9) | worse → re-anchor every `m` layers |
| C5 | end-to-end vs `--no-spec`, non-fixture | ≥1.6× | <1.3× → not worth the complexity |

**Explicit non-claims.** CSDV does not reduce weight bytes for *accepted* tokens — a
final accepted token always required one exact pass. It reduces bytes *per accepted
token* by producing more than one accepted token per exact pass. That is the only honest
accounting, and it is why P1 (fewer bits) remains the prerequisite: CSDV multiplies a
number that P1 must first make small.

---

## 8. What is already built (so it is not rebuilt)

| Capability | Flag / symbol | `[measured]` evidence |
|---|---|---|
| Looped transformer (user's 2610.40325 ask) | `--loop`, `--loop-layers`, `--loop-renorm`, `--loop-mid`, `--loop-last` | 27.1 / 13.4 / 6.9 tok/s at ×1/×2/×4; `loop_unroll` = 24/48/96 layer passes |
| Batched multi-sequence decode | `--slot-count`, `batch_begin/decode_step` | 3.30× speed, 3.57× bytes at B=4 |
| Compressed KV, default on | `--kv roto4` | 198.01 → 61.69 MiB (3.21×) at 4096 ctx; `roto3` 49.69 |
| Weight-free drafter | `eval_dense_secant`, `kSecantRank=4` | live at `engine.cpp:3011`; **acceptance unmeasured** |
| Exact-zero FFN skipping | `--ard exact` | **0 / 7128 superblocks** — the negative result |
| Lossy panel skipping | `--ard cert --ard-eps 1.0 / 2.0 / 5.0` | 2.3 % / 6.5 % / 16.7 % — all quality-changing |

---

## 9. Recommendation order

1. **P1 — GSQ-class 2-bit projection into GGUF K-Quant.** Without it an 80B dense is not
   a model you can run; with it, 80B Q4-class becomes 24.2 GiB and the ceiling moves from
   0.51 to 0.87 tok/s at B=1 and 4.83 to 7.7 tok/s at B=4 + drafting.
2. **P4 — SealKV per-channel offset** on the existing `roto4` codec. Days of work, and
   the only paper claim (+32 pts) that improves a codec we already ship.
3. **§7 C1 gate** — measure secant acceptance on a trained model before building anything
   else. This is the cheapest decisive experiment in the document: if it fails, the
   analysis collapses cleanly to P1 + P2 and no further design is justified.
4. **P5 — Belady eviction with 16-token lookahead**, MoE only, 2.1× at zero quality loss.
5. **P6 — GDN Ruiz scaling**, 48.0 → 12.4 MiB, no retraining.

Everything else waits.
