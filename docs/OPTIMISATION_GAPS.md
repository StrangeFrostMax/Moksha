# Optimisation gap register — what is actually left unbuilt

Status: **audited from source, not from docs.** Every row says how it was verified.
Fixture: `moksha-genmodel dense-large` (24 layers, d=1024, 16/8 heads, 165 MiB),
2 logical cores AVX2. Ratios transfer; absolute tok/s do not.

This complements `docs/USER_GUIDE.md` §22, which maps *research papers* to subsystems.
This document maps *measured bottlenecks* to missing code, and it corrects three entries
in §22 that are stale.

---

## 0. The headline

**Both shipped performance levers are unreachable from the HTTP server.**

| Lever | Measured | CLI | `moksha-serve` |
|---|---|---|---|
| Batched multi-sequence decode | **3.30× speed, 3.57× bytes** at B=4 | `--slot-count` works | **no flag, unused** |
| Speculative decoding | `[measured]` 0 on fixture (no MTP head), 0.70×–1.11× on real checkpoints | `decode_speculative` used | **wired in this branch** (`--spec`) |

Verified at `src/server/openai_server.cpp:412`: the server calls
`moksha_decode_step(ctx, cur, logits)`. That function
(`src/vm/engine.cpp:3910`) does **one** token per call and never touches `draft_tokens`
— it only advances NextN MTP state so the *drafter* would be ready if anything asked.
Nothing does. `decode_speculative` is declared in `include/moksha.h:257`, implemented,
and used only by `tools/moksha_cli.cpp`.

> **Status update:** speculation is now wired (`--spec auto|on|off`, auto-gated on
> `moksha_has_drafter()`), and the A/B against `--no-spec` is token-identical. Batching
> and prefix reuse are still missing, so the paragraph below still describes the default
> for those two. See §2 rank 1.

So a user who runs the OpenAI-compatible server **was** getting the slowest of the three
configurations this engine can produce: no batching, no speculation, and (line 356)
`moksha_reset_kv(ctx)` before every prefill, so **no cross-request prefix reuse either**.
`docs/SERVER.md` is honest about this ("single-request-at-a-time"), but it is not a
limitation of the engine — it is missing wiring.

**This is the largest unbuilt optimisation in the repo, and it is not a research problem.**

---

## 1. Verified inventory

Legend: **SHIPPED** = works, gated, measured · **PARTIAL** = one half exists ·
**MISSING** = no code · **DARK** = code exists but nothing calls it.

### 1.1 Decode-path levers

| # | Optimisation | State | Evidence | What is missing |
|---|---|---|---|---|
| D1 | Batched decode (dense) | **SHIPPED** | 3.30× / 3.57× at B=4; Gate G9 `0.00e+00` | — |
| D2 | Batched decode (**MoE**) | **SHIPPED** | `engine.cpp:3130` `LAYER_MOE_FFN` handles a batch: per-slot routing plus ONE union acquire per layer; Gate M `M2` is bit-identical to the serial path, `M4` proves the workspace is slot-indexed. Measured gain only **1.14× at B=2** (`docs/BATCHED_MOE.md`) | — |
| D3 | Batched decode (**GDN/hybrid**) | **MISSING** | `batch_supported()` returns false if any `layer_is_gdn` | Recurrent state is per-sequence; needs B recurrent states, not B KV slots |
| D4 | Speculative decode in CLI | **SHIPPED** | `decode_speculative`; 0.70×–1.11× on real checkpoints | — |
| D5 | Speculation in the server | **SHIPPED** | `--spec auto|on|off`, `moksha_has_drafter()`; A/B on the fixture is token-identical | — |
| D6 | **Cross-sequence surrogate drafting (CSDV)** | **MISSING** | no call site combines draft + batch | The §7 mechanism from `docs/ULTRA_LOW_MEMORY_ANALYSIS.md`. Gate C1 is unrun. |
| D7 | Weight-free secant drafter | **SHIPPED (narrow)** | `eval_dense_secant` at `engine.cpp:3011`, `kSecantRank=4` | Fires only on *streamed interior* layers; **acceptance never measured on a trained model** |
| D8 | MTP / n-gram drafters | **SHIPPED** | `draft_tokens` steps 1a/1b/2 | — |
| D9 | **Drafter trained on compressed states (SpecZip)** | **MISSING** | — | Needs a training loop. Not an engine change. |
| D10 | Dynamic depth / early exit (LayerSkip / CALM) | **SHIPPED (mechanism)** | `--early-exit`; Gate R 6 checks; `engine.cpp` `gate_skips_layer`. Measured on `dense-large` (24L): thr 0.3 runs 60.0% of layer passes and keeps **57.8%** top-1 agreement vs full depth; paired speedup **1.30×** median (1.13–1.36×). Thr 0.2 keeps 98.4% agreement but saves 5 of 1584 passes | **The win itself.** Both papers are *training* methods (early-exit heads + intermediate predictiveness); a stock GGUF has neither, so the layers being skipped were doing work. This entry is the mechanism plus an honest cost table, **not** a reproduction. A skipped layer still pays its Q/K-V projection to keep the KV row (see `execute_layer_qkv_only`); a "skip" that omits that write is measurably worse (top-1 91.0% → 87.5% at thr 0.22) and latently corrupt, see `USER_GUIDE.md` §25.3 |

### 1.2 Weight-byte levers

| # | Optimisation | State | Evidence | What is missing |
|---|---|---|---|---|
| W1 | 1–2 bit ternary kernels | **SHIPPED** | `TQ1_0 TQ2_0 Q1_0 Q2_0 PQ1_0 PQ2_0 PTQ1_0` all in `GgmlType`, `ggml_row_bytes`, engine, and `test_gateA_kernels` | **Nothing.** This is the Kindi-class 1-bit path and it is fully plumbed. |
| W2 | ~~A quantiser that emits those types~~ | **CORRECTED — SHIPPED** | `quantize_f32_to_ggml_row` in `src/kernels/quant_act.cpp` has a full `PTQ1_0` encoder (base-3 trits, one FP16 scale per 128) plus cases for every other type; exercised by `test_gateA_kernels` | **Nothing.** The earlier "MISSING" entry in this table was wrong: it inferred from `moksha-pack --help` (which only advertises Q4 bitplanes) that no encoder existed. Encoders always existed; `moksha-pack` is simply a re-layout tool and never exposed them. |
| W3 | GSQ (learned grid, projects back to K-Quant) | **MISSING** | — | Offline training loop. Contradicts the zero-training-runtime constraint. |
| W4 | OPTIMA one-shot pruning | **MISSING** | — | Offline; different artefact |
| W5 | ARD exact-zero FFN skip | **SHIPPED but void** | `[measured]` **0 / 7128** superblocks omitted | Nothing to fix — the sparsity is not in trained dense FFNs. Documented as a negative result. |
| W6 | ARD lossy skip (cert) | **SHIPPED** | monotone: 0 / 0 / 2.3% / 6.5% / 16.7% at eps 0.015/0.5/1.0/2.0/5.0 | Usable only where a quality change is acceptable |
| W7 | Sidecar bitplane streaming | **SHIPPED** | `--sidecar`, `--bp-tail-thresh`, Plane-0/1 | — |

### 1.3 KV / context levers

| # | Optimisation | State | Evidence | Missing |
|---|---|---|---|---|
| K1 | Compressed KV, default on | **SHIPPED** | `roto4` 198.01→61.69 MiB (**3.21×**); `roto3` 49.69 | — |
| K2 | Sparse KV recall (`--kv-top-m`) | **SHIPPED** | `kv_cache.cpp:517` bounded recall index | — |
| K3 | Dual-band planner | **LIBRARY ONLY** | `DualBandPlanner` reports the near/far mass split and `Gate J3` exercises it directly, but it has **no production caller** — it does not size K2. See K10 | Learned bands need training |
| K4 | **SealKV per-channel offset** | **MEASURED — CODE SHIPPED, OFF BY DEFAULT** | Citation **verified**: arXiv **2612.02036**, Yang/Dao/Netravali/Saha/Balın, submitted 1 Dec 2026 — all the abstract's figures (6.6x memory at 2 bits, 3.44x throughput at 64K, +32 pts on GPT-OSS-120B retrieval) are real and as stated. Mechanism built as `MOKSHA_KV_SEAL4`: per-channel block mean in int8 + one fp32 scale per block, subtracted **before** coding (`encode_rotated_kv_seal`), added back analytically at read time (`dot_rotated_q_key_seal`, 2 extra `madd` per 32 dims); **byte width identical to ROTO4**. Gate Z, 128-dim head / 256-token blocks / real encoder + real kernel: dot-product error **17.85x better at a 99.9%-energy mean**, 2.31x at 81%, 1.36x at 46%, **1.03x at 4%**. Default stays ROTO4 | **The operating point is UNKNOWN**: fixtures are synthetic (mean + i.i.d. content) and a real KV block is not mean-dominated; there are no trained weights here to locate it on that curve. Trellis coding and the BF16 sink (the parts behind the paper's 2-bit result) are NOT implemented. Re-open with a trained checkpoint + a retrieval task. See `docs/SEALKV_BLOCK_MEAN.md` |
| K5 | **Prefix/prompt cache in server** | **MISSING — NOT STARTED** | Re-checked this branch: `--slot-count` exists and batching works, but each request still resets its own KV, so the same 30-token prompt reports `prompt_tokens: 30` on the second call. No radix tree, no prefix hash, no slot→prefix map anywhere in `src/server/`. | Needs: a prefix hash over the token ids, a per-slot map from that hash to (slot, kv_len), a validity rule for eviction, and a generation counter so a stale hit cannot serve another request's KV. The common-prefix trim is the easy part; getting invalidation right is the part that breaks silently. |
| K6 | AlignKV block-granular eviction | **MISSING** | no block scorer | Only matters once eviction ships |
| K7 | GDN Ruiz scaling (48.0→12.4 MiB) | **MISSING** | — | Hybrid models only; no retraining needed |
| K8 | GDN state compression (9.17×) | **MISSING** | USER_GUIDE §22 confirms uncompressed | Hybrid only |
| K9 | DLA for looped models | **MISSING — and now deliberately blocked** | We have `--loop`. Measured on held-out text: loop x2 takes Tiny-Moe from ppl **259 to 15199 (58x worse)**; `--loop-renorm` only gets to 10979. LOOM-style input re-injection recovers 1-2% (`docs/LOOP_STABILISERS.md`) | Compressing the KV of a loop that degrades output by 58x saves memory on work that should not be done. Needs a loop-trained checkpoint first |
| K10 | DualBandPlanner → `--kv-top-m` wiring | **SHIPPED** (API) | `moksha_kv_autotune_begin()` runs a bounded calibration window that feeds real attention rows to the planner; `moksha_set_kv_top_m()` is the post-open setter that did not exist. **Measured**: 91.5% of attention mass sat in the last 49 of 55 positions, so the planner suggested a far budget of **1** — a correct answer, and one the hand-set default would never have produced | Nothing applies the suggestion automatically, deliberately: moving the recall budget changes logits. `--kv-autotune` CLI flag is not wired yet (see below) |

### 1.4 MoE levers

| # | Optimisation | State | Evidence | Missing |
|---|---|---|---|---|
| M8 | Sequence-transition expert prediction (MoE-Infinity) | **SHIPPED — machinery only** | `FatePredictor` predicted spatially (current residual vs. the router of layer l+1/l+2). It structurally cannot answer "what will THIS layer want on the next token", which is the question an autoregressive decode loop asks. `TransitionPredictor` adds a training-free first-order Markov counter `(layer, prev expert) -> successor counts`, saturating at 8 successors per cell, allocated once at open (~160 KiB at 64x256x8), feeding the existing prefetch/admission path. Gate W asserts the machinery and that logits are **bit-identical** with it on | **No hit rate is claimed.** On a random-weight fixture every router is near-uniform so the transition matrix is flat by construction; a hit rate measured here would describe the fixture's noise. Needs a trained checkpoint with concentrated routing. Measured on the synthetic MoE fixture: 467 predictions over one 24-token decode, 278 of which were experts actually selected -- a number that says the wiring works and says nothing about quality |
| M9 | KIVI per-channel K / per-token V | **MEASURED — NOT APPLICABLE (subsumed)** | KIVI's axis asymmetry exploits anisotropy in the *unrotated* KV cache. Every compressed mode here applies an FWHT rotation before quantising, and a rotation is exactly what removes that anisotropy. Gate X measures it: on a fixture with 24.5x/10x outlier channels, unrotated Keys per-channel beats per-token by 34% (0.41693 vs 0.63459) — KIVI's finding reproduces — but **after the rotation the two axes agree to 0.5%** (0.09563 vs 0.09610), and the shipped ROTo4 encoder is better than a hand-rolled per-channel quantiser at the same width (0.09553). On the V side per-token is 0.2% *worse* (0.09010 vs 0.09027). Implementing the axis split would cost a second K layout and a second V layout to recover ~0.5% of dot-product error that the rotation already removed | Re-evaluate only if the rotation is ever removed for a mode, or if a mode is added that quantises in the unrotated domain. Measured at 2/3/4-bit; the gap closes further at lower widths |
| M6 | Per-head / per-layer KV recall budgets | **SHIPPED** | `sparse_top_m` was one scalar for the whole model, derived from ONE head (the capture hook recorded layer 0 / head 0). Heads are not interchangeable: retrieval heads carry most of the non-local mass, local heads almost none. Now `set_head_top_m(layer, head, m)` stores a budget per head (0 = dense for that head) and `moksha_kv_calib_layer` sweeps a layer, sizes every head from its OWN captured row, and applies only on `moksha_kv_calib_apply`. Gate U. **Not measured for quality**: what a per-head budget buys in ppl on a real checkpoint is unmeasured, and the mechanism is opt-in and inert until applied | Measured-budget plumbing only. Whether the measured per-head answer beats a hand-tuned global one is an open question and must be measured before any claim |
| M7 | Mid-band recurrence window (loop placement) | **SHIPPED** | The looped path could only loop a PREFIX (layers 0..N-1) -- the placement the published comparisons rate worst. `loop_start`/`loop_end` now place the window anywhere, `loop_layer_mode` selects block (default) or per-layer iteration (what MoE checkpoints need: block mode re-routes every MoE layer from a perturbed hidden state each pass), and `loop_replay_kv` makes the recurrence re-read the K/V it wrote instead of overwriting the cache entry every earlier token was prefilled against. Gate V asserts the three placements differ, the modes differ, and replay is wired and off by default. **No quality claim**: Gate V measures mechanism only, and the earlier LOOM measurement (58x ppl regression at x2) stands -- recurrence on a stock checkpoint is still not rescued by placement | Quality effect of placement/mode/replay on a real model is unmeasured. Gate V deliberately tests only that the paths are distinct and reachable |
| M1 | Heat-ranked LFU-with-aging residency | **SHIPPED — measured WORSE than v1.5** | The 30% / 50.3→35.3 MiB headline did **not** reproduce: on `moe-large` over 5–10 seeds, heat-first lost to plain LFU\|LRU at 10% (+1.3%), 20% (+4.0%) and 35% (+5.8%) residency, losing on every seed. Cause confirmed by direct call: heat sits in bits [56..40], so ordering is lexicographic by the EMA and outranks read age by 3 orders of magnitude | Mitigated only by `expert_policy_mask` defaulting to **0** — nobody gets this unless they ask. **M1b** (bit 4) is a measured alternative key (age above heat): −0.9% vs LFU at 20%, −0.2% at 35%, i.e. removes the harm without earning a feature. Kept as a separate mode because Gate J J2 asserts the opposite intent. See `docs/ARXIV_DEEP_DIVE.md` §7 |
| M2 | Admission control | **SHIPPED** | cold miss streamed transiently instead of evicting | — |
| M3 | Temporal lease | **SHIPPED** | `--expert-policy lease`, Gate J lease-reuse | — |
| M4 | `--expert-pins K` | **SHIPPED** | `cfg.expert_policy_pins` | — |
| M5 | **Forward / next-use eviction** | **SHIPPED, OFF BY DEFAULT** | Gate T (7 checks): inert when off, both counters move when on, **logits bit-identical**. Lookahead predictions now vote on eviction (`physical_store.cpp` `alloc_victim_slot`). Measured misses: **−5.5% at 20% residency**, −2.7% at 10%, **+1.7% (worse) at 35%**; synthetic fixture −32.8%. Not uniformly positive, and the paper's 2.1× is **not** reproduced -- that needs a trained MoE whose working set exceeds RAM | Nothing to build; needs the right checkpoint. See `docs/M5_FORWARD_EVICTION.md` |
| M6 | Cache-*aware* replacement (CECAR margin-bound) | **MISSING** | USER_GUIDE §22: "cache-aware replacement beyond heat-ranked LFU-with-aging is still absent" | Margin-bounded logit perturbation inside the top-k set |
| M7 | Ostinato static cross-layer pool | **MISSING** | per-layer policy only | Cross-layer pool |
| M8 | HeteroMoE live CPU/GPU partition | **MISSING** | — | Needs the GPU path (V1) |
| M9 | **Vulkan expert affinity (GPU half)** | **DARK** | `device_ready()` false; `MOKSHA_TODO_VULKAN_EXPERT` ×16; 20 open checkboxes | §3.2 descriptor, §3.3 dispatch, §3.4 validation, §3.5 CLI. Mirror half **is** wired. |
| M12 | **Lookahead fed the wrong residual** | **FIXED** | `issue_fate_lookahead()` was called straight after attention, so it predicted layer L+1's routed gate from `h_attn` — before the shared expert had been added. The gate at L+1 is applied to `h_attn + shared_out`, so the predictor was asked about a vector the router never sees. Found by reading Strata's `router_lookahead_v2.hpp`, which makes the same addition explicitly. Measured (Gate Y, 200 trials, top-4): **53.5% agreement from `h_attn` vs 100% from `h_attn + shared_out`** — the second is exact by construction, and the first is what it cost. Both call sites moved after `execute_shared_expert()`; prefill now issues once per layer rather than once per batch element. `Gate Y1c` asserts the ordering in the source, because the behavioural checks cannot see a call site | No end-to-end ppl claim: the residual still lacks this layer's routed-expert output, and there is no trained checkpoint |
| M13 | **Prefetch usefulness (Strata's read-ahead gate)** | **MEASURED — NOT GATED** | `DensePingPongStore` marked slots `was_prefetched` and never counted them. Now `prefetch_slots_issued` / `prefetch_slots_used` are published through `moksha_stats_t`. Strata closes its read-ahead below a 0.10 useful-bytes ratio (with hysteresis and a 128 MB minimum sample); **that number is calibrated on its hardware and is not imported here** — a gate needs a measured crossover, and Gate Y2 asserts only the counters' semantics | Deliberately not wired to a decision. This is the M1 lesson: shipping a threshold on someone else's measurement is how heat-ranking shipped worse than doing nothing |
| M11 | **TQ1_0 ternary dot kernel** | **SHIPPED** | `TQ1_0` had a type, a 54 B block, `ggml_row_bytes`, `quant_act` and a `ref_scalar` path — and **no vector dot**. Every TQ1_0 GEMV dequantised 256 weights to f32 and multiplied. Found by reading Kraken-x's `TERNARY-KERNELS.md`, which describes the identical hole in that engine. Now an AVX2/AVX-VNNI SIMD base-3 unpack + `maddubs` kernel (the `-1` applied as one `sum(x)` subtraction, so `x = -128` stays exact), measured **0.45 → 0.16 ms per 256x4096 GEMV, 2.8x**, cosine 1.0000000 vs the scalar oracle. Three mutants (drop `-1`, wrong `qs` lane, zero `qh`) all caught by Gate A. **x86 only**: the NEON port was written, failed Gate A on the ARM64 runner, and was removed rather than shipped unverified — there is no aarch64 toolchain here to debug it and the base fallback keeps ARM correct (cost is speed, not correctness). See `docs/KRAKEN_X_REVIEW.md` §4 |
| M10 | **Resident substitution** (BuddyMoE / SMoE class) | **SHIPPED, OFF BY DEFAULT** | Gate N: twin fixture **46 substitutions, logits bit-identical, physical misses 52→20 (−61.5%)**; random-weight fixture: **0 substitutions in 213 misses** (correct refusal) | Needs a model with real expert redundancy AND an accuracy budget. **Not bit-exact in general** — see `docs/EXPERT_SUBSTITUTION.md`. |

### 1.5 Server / API

| # | Item | State | Evidence |
|---|---|---|---|
| S1 | `--slot-count` in `moksha-serve` | **SHIPPED** | `--slot-count <N>` present in `moksha-serve --help`; sets `n_decode_slots` and `opts.slot_count` |
| S2 | Speculation in server | **SHIPPED** | D5; `--spec` |
| S3 | Prompt cache / KV reuse | **MISSING** | duplicate of K5 — one gap, tracked once |
| S4 | Concurrent requests | **SHIPPED** | Measured on `moe_large`, `--slot-count 4`: 4 concurrent requests 618/663 ms vs 4 sequential 2525/2425 ms (**≈3.8×**, n=2 after warm-up) |
| S5 | `/v1/responses` | **MISSING** | `route_not_implemented` (501) |
| S6 | `/v1/embeddings` | **MISSING** | `route_not_implemented` |
| S7 | Model downloader / tokenizer fetch | **MISSING** | by design |

---

## 2. Ranked by what it costs, not by how interesting it is

| Rank | Gap | Why it is here | Effort | Payoff |
|---|---|---|---|---|
| **1** | **S1 + K5: wire batching and prefix reuse into `moksha-serve`** (D5 done) | Speculation is now wired (`--spec`). Batching still has no server flag and KV is still reset per request, so a server user is at `B=1` with cold KV every turn. **Still the largest unbuilt win in this file** -- untouched this branch. | ~1 week | **3.3×** on the surface that matters |
| **2** | **Quality yardstick: ppl / KL / top-1 agreement on a fixed set** | **Nothing exists** -- no ppl tool, no KL tool, no reference set (`grep` for ppl across `tools/` finds only unrelated words). Strata publishes KL + top-1 + ppl per quantisation per backend, which is why they can retire a knob that costs accuracy. Every quality-affecting option we have (SEAL4, sidecar p0-only, route tail skip) is currently unfalsifiable. See `docs/STRATA_HEAD_TO_HEAD.md` | ~3 days + a checkpoint | Turns every other claim into a measurable one |
| **2** | **D2: batched decode for MoE** | `return 0` on `LAYER_MOE_FFN`. MoE is the architecture everyone wants at low memory, and it is the one that cannot batch. | 3–4 weeks | 2–4×, same mechanism already proven for dense |
| **3** | **K4: SealKV per-channel offset** | Cheapest real byte win; improves the codec we already ship; no format break | days | paper claims up to +32 pts; ≥1.0× bytes |
| **4** | **W2 (corrected): calibration pass, not a quantiser** | Encoders for every type already exist. What is missing is the gradient-free scale/shift fitting that makes a 2-bit round-trip usable — measured 33% weight RMSE for naive Q2_K vs 8% for Q4_K. No backprop, no Python. | 2–3 weeks | turns 2–3× byte savings from unusable into usable |
| **5** | **M5: Belady next-use eviction** | Only MoE; 2.1× at zero quality loss; `reuse_dist` is already the right signal, just pointing backwards | 1–2 weeks | 2.1× fewer copies |
| **6** | **D6 + D7: measure, then build CSDV** | The only *novel* item. Gate C1 (≥1.0 extra accepted token at rank ≤16, trained model) is unrun and decides whether it exists at all | 1 week to test, 4–6 to build | 1.6–4×; zero-risk to abandon |
| **7** | **K7/K8: GDN state compression** | Hybrid models only; Ruiz scaling needs no retraining | 1–2 weeks | 48.0→12.4 MiB |
| **8** | D3: batched decode for GDN | Requires B recurrent states | 3–4 weeks | unlocks hybrids at B>1 |
| **9** | M9: Vulkan expert dispatch | 20 checkboxes, unvalidated on any device, needs hardware | weeks + HW | unknown until measured |
| **10** | S4/S5/S6 | Product surface, not speed | — | — |

---

## 3. The three stale entries in `USER_GUIDE.md` §22

The table below §22 says these are unimplemented. They are not — or the entry is
duplicated. Correct them whenever §22 is next touched:

1. **"PickPack — … its own packing … is still not implemented"** — correct, but the row
   is listed twice for GSQ/DASH/SVD/PRISM/OPTIMA/GSQ with slight rewordings, so the
   table reads as if there are more open items than there are. `grep -c` confirms
   **each of GSQ and PRISM appears exactly twice**.
2. **CCAMoE / CECAR / MoE-Context / expert eviction / Ostinato / RIVET** are collapsed
   into one row about *admission control*. That conflates six papers; M5 (Belady) and
   M6 (cache-aware replacement) are genuinely absent and deserve their own rows.
3. **"Temporal expert caching — implemented for autoregressive MoE, not diffusion"** is
   accurate, and worth keeping exactly as written.

---

## 4. What is *not* a gap, despite looking like one

Recording these because each one costs a week if someone re-derives it:

* **Looped transformer** — `--loop/--loop-layers/--loop-renorm/--loop-mid/--loop-last`
  are all implemented. `[measured]` ×1/×2/×4 → 27.1/13.4/6.9 tok/s, 24/48/96 passes.
  It is *slower* per token by construction; the reason to use it is quality at fixed
  parameters, which is a model-side decision.
* **Ternary / 1-bit weights** — fully plumbed and tested (W1). Not a gap.
* **Exact-zero ARD** — implemented and *correct*; it finds nothing because trained dense
  FFNs have no exact-zero panels at 256-dim granularity. The finding is the answer, not
  the code.
* **`--kv-top-m`** — wired and used by the recall index. Not dead.
* **`--expert-pins`** — wired; the field is `expert_policy_pins`, which is why a
  grep for the flag name returns zero and makes it look dead. It is not.

---

## 4a. Gates that could not fail (test integrity)

A gate that cannot fail for the reason it claims is worse than a missing gate: it converts "we
never checked" into "this is checked and green". Three were found during the v1.7 audit, all by
asking of each assertion *"what code change would turn this red?"* and then making that change.

| # | Gate | The assertion | Why it could not fail | Fix |
|---|---|---|---|---|
| T1 | N6b *(added)* | prefill consults the importance gate | The gate was only ever exercised on the decode path. Prefill passed its own per-expert max as the reference, so `w > ratio*w` held for every weight and the gate rejected 100% of prefill misses — silently, while decode substituted normally. Nothing measured prefill, so nothing failed | `N6b` runs prefill **only**; fails on revert with `the reference weight is self-referential` |
| T2 | H7 | `loop x3 must cost more compute than loop x1` | Compared wall clock. On Windows both prefills landed inside one tick, printing `0.00`/`0.00` ms, so the check was `0.00 > 0.00`. On a slow machine it would pass on noise | Counted instead of timed: `layer_passes_executed` incremented in the loop body; H7 asserts exactly `3x`. Verified to fail via a dead increment |
| T3 | H7 | `loop=1 must execute 4 layer passes` | `moksha_effective_layers()` is `loop_count_ * loop_span_` (`engine.h:115`) — pure configuration arithmetic. It returns 12 whether or not a layer body ever runs. The message describes work the assertion never observes | Same counter as T2; the config check is kept but relabelled as what it is |

The common failure mode: **an assertion whose message names a behaviour while its expression
tests a proxy for that behaviour.** `grep` for `CHECK(..._ms ...)` now finds no wall-clock
assertions in the suites; the remaining ratio assertions (Gate J cold-traffic bounds, Gate H KV
linearity) compare deterministic byte and miss counters, not time.

### T4 — dead *policy rules*, now detected mechanically (Gate O)

The T1–T3 fixes above were each found by a human asking "what would make this red?". The same
question applied to the residency policy found that **success counters cannot distinguish a dead
rule from an idle one**: both read zero.

Each rule now also counts being *asked*:

| Rule | opportunity counter | acts when |
|---|---|---|
| temporal lease | `temporal_asked` | `policy_lease_reuse > 0` |
| activation-ranked victims | `balancing_asked` | `policy_balanced_picks > 0` |
| admission veto | `admission_asked` | `admission_vetoed + admission_bypass > 0` |
| substitution | `substitution_asked` | `policy_substitution_hits > 0` |
| pins | `pins_asked` | pin actually applied |

`Gate O` asserts, for each: **disabled ⇒ never asked** (a rule firing while off is equally a bug),
and **enabled ⇒ asked ≥ 1 and acted ≥ 1**. Verified against both historical bug shapes by
re-introducing them: making the admission veto unreachable fails with
`DEAD RULE -- this is the exact shape of the policy_votes bug`, and making the lease rule
unreachable fails with `O1 temporal leases ... never asked`. Both were previously invisible.

**A cap that looks like a bug, and is not.** Gate O's first run reported pins `asked=0 pinned=0`
with `expert_policy_pins=4`. That is the deliberate `n_hot_slots_/8` safety cap (pins under
pressure *raised* misses 411 → 534), which clamps pins to zero below ~256 hot slots. The gate now
asserts both directions: pins must NOT fire in a pool too small to afford them, and MUST fire once
the pool can pay — which needs both a large pool *and* eviction pressure, since a fully resident
pool never runs victim selection at all.

---

## 4b. What post-training quantisation can actually reach (measured)

`quantize_f32_to_ggml_row` can emit every low-bit type, so the question is no longer
"can we make one" but "is it good enough". Measured round-trip on synthetic weights with
a trained-FFN scale (N(0, 0.02) plus 64 outliers at 0.25), K=256, 2048 rows, processed
through `dequant_row` — i.e. encode then decode through the real kernels:

| Type | bits/weight | rel. weight RMSE | note |
|---|---|---|---|
| Q4_K | 4.50 | **7.95%** | current default; the quality reference |
| Q2_K | 2.62 | 33.1% | degraded but plausible |
| PQ2_0 | 2.12 | 71.6% | unusable without model-specific tuning |
| **PTQ1_0** | **1.75** | **76.4%** | **ternary; unusable without model-specific tuning** |
| Q1_0 | 1.12 | 60.9% | unusable |

**Reading this correctly.** Weight-space RMSE is a *proxy*: errors partially cancel across
a matmul's width, so a 33% weight RMSE does not mean 33% output error, and the absolute
numbers should not be read as perplexity. What the ordering does establish is that
**naive round-to-nearest ternary on arbitrary weights destroys them** (76%), which is
exactly why the models that ship at 1.75 b/w — Prism's Bonsai family — are *native*
ternary checkpoints, not Q4 models re-rounded.

So the answer to "does the sidecar need training?" is: **it needs calibration, not
training.** Gradient-free, backprop-free per-tensor/per-channel scale and shift fitting
over a few hundred calibration samples (GPTQ/AWQ-style, minutes on CPU, zero Python) is
what converts a 33%-error Q2 into a usable 2-bit model. That is a different thing from
GSQ's Gumbel-Softmax learned grid, which does need a real optimiser. The former is
reachable under the no-training constraint; the latter is not.

This is why W3/GSQ stays out of scope while a calibration pass does not.

---

### K10 follow-up — what is wired and what is not

`DualBandPlanner` now has a production caller, which is what the audit asked for. Be precise about
how far it goes:

* **Wired:** calibration (`moksha_kv_autotune_begin`) → measurement → sizing → a readable
  suggestion, plus a post-open budget setter (`moksha_set_kv_top_m`). `Gate P` holds all of it.
* **Not wired:** no CLI flag invokes an autotune window, and nothing applies the suggestion
  automatically. That second part is a deliberate design choice, not an omission: changing the
  recall budget changes which far positions attention sees, so it moves logits. It must be an
  explicit act by the caller, exactly like substitution.
* **Why the suggestion is small here:** the measurement is real (91.5% of mass in 49 of 55
  positions), and the planner correctly concludes almost nothing needs recalling. On a synthetic
  fixture that is expected — the honest test of the sizing logic is the fabricated-profile case in
  `Gate P4`, which returns far budget **3** for a concentrated profile and **8** for a spread one.
  A real checkpoint is where the number becomes interesting, and that remains **BLOCKED** on model
  transport.

---

## 4b-bis. Checkpoint contracts (finding T6)

**REFUSED, not run.** Two real Drive checkpoints exposed one failure mode from both sides.

`falcon-h1` was not in the architecture registry and fell through to the MIXTRAL default. Every
layer therefore reported `layer_is_gdn() == false`, its 168 `ssm_*` tensors were bound and never
executed, and its `ssm_out` was used as the attention output projection. Measured proof: zeroing
all 168 SSM payloads produced **byte-identical output** (`md5` equal, two prompts). Fluent, fast,
and missing every layer's sequence mixing.

`Bitnet-SmolLM-135M-Q3_K_M` has 8 tensors per block against llama's 9 — no `attn_norm` at all.
The string occurs zero times in the file, and the payload is contiguous with no unexplained
gaps, so the data is not present under another name. **Unrecoverable from this artefact**; it
needs re-exporting. Attention over an un-normalised residual is a different function, not a
degraded one.

Fixed: unknown architectures are refused (`arch_registry.cpp`), with `mixtral` named explicitly so
the fallthrough removal does not break it; a structural contract table refuses a half-populated
block on any architecture and names the missing tensor; `blk.N.ffn_norm` is accepted as a synonym
for `.weight` (bit-identical, `max |Δlogit| = 0.0`). Gate S covers all of it.

**Correction (v1.10):** the claim above that "`ssm_out` was used as the attention output
projection" is **wrong**. The file has a proper `blk.N.attn_output.weight` `[512,512]` on all 24
layers, distinct from `ssm_out.weight` `[768,512]`; the fallback exists but was not triggered.
What was lost is the SSM branch only. See USER_GUIDE §27.1.

Also measured against the reference implementation (`tiiuae/llama.cpp-Falcon-H1`, built here):
**the official fork refuses this file too** — `key not found: falcon-h1.ssm.mamba_d_ssm`. The
converter writes 29 `falcon-h1.*` keys; the file has 9. Restoring all 20 missing keys plus the
`ffn_pre_norm` rename makes it *load* and then **segfault** on decode, so it yields no ground
truth for a port. This is a non-conforming artefact, not solely an engine limitation.

Not fixed: Falcon-H1 is still not runnable. Its SSM has a `D` skip term (`ssm_d`) that
`gdn_step_and_query` does not implement, so registering the name would have produced a different
wrong answer. Marked **BLOCKED: architecture unsupported**, not "in progress".

---

## 4c. Keeping this document honest (finding T5)

Every stale entry this audit fixed had the same biography: it was true when written, the code
moved, and nothing compared the two. Prose cannot be trusted to stay correct on its own, so the
mechanically checkable parts are now checked, in `scripts/check_doc_claims.sh`, wired into
`make check`:

| Check | What it catches |
|---|---|
| suite counts | prose says `16/16` while the build produces 18 (this happened to README **during this very audit**, one commit after it was corrected) |
| gate ranges | prose says `Gate 0..K` while Gate P exists |
| SHIPPED rows | a row claims a feature is shipped and names no symbol that exists in `src/` or `include/` |

Each was verified to fail when the claim is deliberately broken: planting `16/16` in the README
yields `README.md:129 claims 16/16 suites; the build produces 18`, and marking a MISSING row
SHIPPED with an invented symbol yields `K6 marked SHIPPED but none of its named symbols exist`.

Two rules make the script worth keeping rather than worth deleting:

* **It fails closed.** A check that cannot determine an answer exits 2 and fails the build. A check
  that silently cannot run is the same defect as a gate that cannot fail.
* **It is deliberately narrow.** Only claims with one mechanical answer are checked. Being lenient
  in the hard cases is fine; being *wrong* is not, because a false positive teaches people to
  ignore the output. Two false positives were found and fixed while writing it — a `file.ext:line`
  citation wrongly treated as a symbol, and a line carrying two different populations
  (`18/18 suites ... real-model matrix 21/21`).

**What it does not cover:** whether a claim is *true*, only whether it is *consistent* with the
code's shape. "SHIPPED" here means "the named symbol exists", not "the feature works" — that is
what the gates are for. A row could name a real function and still describe it wrongly. This
narrows the window for rot; it does not close it.

---

## 5. One-line answer

Missing, in order of what it costs you today: **the server does not batch, does not
speculate, and does not reuse prefixes** — all three already exist in the engine;
**MoE cannot batch at all**; **nothing can emit the 1-bit weights the engine already
supports**; and **eviction is heat-ranked backwards-looking, not next-use**. Everything
else is either a research bet with an unrun gate (CSDV, Belady, SealKV) or blocked on
hardware (Vulkan).
