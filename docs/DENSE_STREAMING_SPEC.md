# MOKSHA — Unified Information-Proportional MoE & Dense Execution Spec (`DENSE_STREAMING_SPEC.md`)

**Version:** 3.1 (Unified MoE + Dense Synthesis, Hardened via Multi-Agent Adversarial Audit)  
**Target Stack:** Orthodox C++20 (`-fno-exceptions -fno-rtti`, zero hot-path heap allocations, zero third-party runtime dependencies)  
**Target Hardware:** `<16 GB` Laptops (Intel Core Ultra 135H / 235U, `AVX2 + FMA3 + F16C + AVX-VNNI`, UMA Vulkan 1.3) & `<12 GB` Mobile Phones (`ARMv8.2+` `dotprod` / `i8mm`, UFS 3.1 / 4.0)  
**Companion Specs:** `ARCHITECTURE_PLAN.md`, `ARD_V0_2_SPEC.md`, `DRAFTER_REFRESH_SPEC.md`

---

## 1. Core Thesis: Information-Proportional Inference (MoE $\equiv$ Dense)

Mainstream local engines pay a flat, worst-case byte tax on every token: streaming `12+ GB` of cold Dense FFN weights to emit `" "` or `"return 0;"`, blowing up cold expert unions during MoE speculation, and scanning `152K–262K` `LM_head` vocabulary rows 15 times per burst only to find `99.9%` of tokens at `p < 10^-15`.

Under Moksha v3.1, **Dense/Hybrid models and Mixture-of-Experts (MoE) models share one unified abstraction** where compute and NVMe/LPDDR5 bytes scale strictly with **token surprise**:

| Unified Dimension | Dense / Hybrid Model (`Qwen 27B/32B`, `Gemma 27B`) | Routed MoE Model (`Qwen3/3.5/3.8`, `DeepSeek V4`, `GLM-5`, `FLINT`) |
| :--- | :--- | :--- |
| **Resident RAM Spine** | Embeddings, Norms, all $L$ Attention/`GDN` layers, `LM_head` + (`Plane-0` all layers **or** Anchor FFNs + `Panel-0`) | Embeddings, Norms, all $L$ Attention/`GDN` layers, Routers, Shared Experts + `LogicalCache L`-prioritized `HOT` slots |
| **Paged Atomic Unit** | Coupled `256`-neuron FFN Panel (`~2.11 MiB` `Q4_K`: `1.17 MiB` P0 + `0.94 MiB` P1) | Single Routed Expert (`gate + up + down`, `.moksha.bp` P0 + P1) |
| **Zero-I/O `RAM-Spine` Drafter** | Runs all $L$ Attn/`GDN` + `Plane-0` FFNs (16 GB) **or** Anchor FFNs + **Damped `(Q_l, P_l)` Secant Surrogate** (8–12 GB) | Runs all $L$ Attn/`GDN` + Shared Expert + **`LogicalCache L`-Restricted Routing** (`INV-1`/`INV-2` exact, `0` NVMe reads!) |
| **Optimal Verify Geometry** | **Wide `B = 12..16` Compute-Bubble Token Tree** (`1.00×` NVMe cost independent of $B$!) | **Narrow `SpecFit` Cost-Gated Chain/Micro-Fork (`B = 1..6`)** (minimizes `cold_dma_bytes / accepted_tok` EWMA) |
| **Session Specialization** | Soft-aged (`>> 1` / 32 steps) post-prefill `HOT` panel warming + `(Q_l, P_l)` subspace calibration | Soft-aged (`>> 1` / 32 steps) post-prefill `PhysicalStore P` `HOT` warming (`L` untouched $\implies$ `INV-2` safe) |
| **Two-Stage `LM_head`** | `4,096`-token Hybrid Shortlist in draft (`q=0` outside, Leviathan-exact) + L1-tiled batched GEMM / $\ell_1$ `P0` prune in verify | Identical unified `LM_head` pipeline |
| **Cross-Step NVMe Keep-Busy** | Immediately prefetches `stream_schedule_[0]` after `stream_schedule_[last]` (`100%` deterministic hit across `LM_head` + draft) | Fires Layer `0..1` cold expert DMA as soon as committed `t_next` clears Layer-0 router (`0` uncancelable mispredictions) |

---

## 2. Exact Memory, Alignment & Roofline Math (27B Dense & 30B-A3B MoE)

### 2.1 Dense Coupled Panel & Plane Geometry (`d_model = 5,120`, `n_ff = 17,408`, `M = 68`, `Q4_K`)

- **Blocks per Coupled 256-Neuron Panel (`gate_p` + `up_p` + `down_T_p`):**
  $3 \times 5,120 = 15,360$ `Q4_K` superblocks (`144 B` full | `80 B` Plane-0 | `64 B` Plane-1).
- **Exact Byte Sizes (`0.00%` `4096 B` Page-Alignment Waste):**
  - **Full `Q4_K` Panel:** `2,211,840 B` (`2.109 MiB` = `540 × 4096 B` pages).
  - **Plane-0 (`80 B` = scales + 2-bit MSB):** `1,228,800 B` (`1.172 MiB` = `300 × 4096 B` pages).
  - **Plane-1 (`64 B` = 2-bit LSB):** `983,040 B` (`0.938 MiB` = `240 × 4096 B` pages).
- **64-Layer FFN Totals:** `8.96 GiB` pure `Q4_K` (`~11.2 GiB` in mixed `Q4_K_M`), whereas **all 64 layers of `Plane-0` total `4.98–6.2 GiB`** — fitting **100% resident in RAM** alongside the `3.8 GB` backbone on a `<16 GB` laptop!

### 2.2 Hardware Residency & Throughput Matrix (`3.5 GB/s` NVMe / UFS 4.0)

| Workload & Tier | Usable Budget | Static RAM Spine | Verify NVMe Traffic | Throughput Ceiling |
| :--- | :--- | :--- | :--- | :--- |
| **27B Dense — Naive Batch-1** | `6.2 GB` | Backbone (`3.8 GB`) + 2-slot ping-pong | `11.2 GB / tok` | `~0.30 tok/s` (`Gate B` exact) |
| **27B Dense — 16 GB Laptop** | `11.2 GB` | Backbone (`3.8 GB`) + **100% `Plane-0` (`6.2 GB`)** + `Plane-1` ping-pong (`0.4 GB`) | **Only `Plane-1` (`4.8 GB`)** ÷ `~9.5` tree-accepted tok = **`0.50 GB/tok`** (`0.25 GB/tok` w/ ARD) | **`7.0 tok/s` (`0-byte` exact)** / **`13+ tok/s` (ARD)** |
| **27B Dense — 8–12 GB Phone** | `6.2 GB` | Backbone (`3.8 GB`) + **12 Anchor FFNs + 64 `Panel-0`s (`1.9 GB`)** + **Damped `(Q_l, P_l)` (`16 MB`)** | `52` FFNs (`9.1 GB` raw / `3.8 GB` `.moksha.bp`+ARD) ÷ `~6.5` tree tok | **`2.5–3.2 tok/s` (`0-byte` exact)** / **`6–8 tok/s` (ARD/Adaptive)** |
| **30B-A3B MoE — 8–12 GB Phone** | `5.5 GB` | Backbone + Shared Exp + **`L`-Pinned `HOT` Experts (`35%` slots)** | `SpecFit` `B=4` chain (`~2.1` cold misses/layer amortized across `~3.8` accepted tok) | **`18–28 tok/s` (`0-byte` exact)** / **`35+ tok/s` (95%-mass adaptive)** |

---

## 3. Normative Subsystem Architecture

### 3.1 `DensePingPongStore` (`src/moe/dense_pingpong_store.{h,cpp}`)

1. **Mixed-Quant & Gate-less FFN Safety:** Stores `GgmlType types[3]` (`gate`, `up`, `down`) and `bool has_tensor[3]` per layer so `Q4_K_M` (`Q4_K` gate/up + `Q6_K` down) and 2-matrix `ReLU²` / `GELU` layers (`has_tensor[0] == false`) never alias types or read offset `0`.
2. **Unaligned Raw `.gguf` `O_DIRECT` Envelope:** Pads arbitrary `32 B`-aligned GGUF tensor offsets outward (`aligned_file_off = raw_off & ~4095ULL`, `head_pad_bytes`, `aligned_read_len = align_up(head_pad + raw_len, 4096)`), resolving compute pointers to `slot_base + slot_sub_off + head_pad_bytes`.
3. **Hybrid-Safe Stream-Ordinal Indexing:** Indexes `slot_buf_[2]` by monotonic `stream_ord & 1u` over `stream_schedule_[0 .. n_streamed - 1]` (never `layer_id & 1u`, which causes DMA-vs-compute collisions when dense FFNs appear only at even layers).
4. **Compute Overlap + Cross-Step Keep-Busy + Page-Cache Guard:**
   - Within a pass: executes `Attention/GDN[l]` *before* `acquire_layer(l)`, hiding DMA behind `FFN[l-1] + Attention[l]`.
   - Across passes: as soon as `stream_schedule_[n_streamed - 1]` completes, immediately enqueues `stream_schedule_[0]` into the opposite slot — **100% deterministic hit rate** overlapped across `FFN[L-4..L-1]`, `LM_head`, sampling, and `RAM-Spine` drafting.
   - Buffered fallback guard: when `!direct_io_active` (`tmpfs`, FBE, WSL2), issues `POSIX_FADV_DONTNEED` on the trailing streamed layer so OS page cache never bloats past `~300 MB`.

---

### 3.2 Unified `RAM-Spine` Self-Speculative Engine (`MOKSHA_LAYER_SPINE_SPEC`)

#### A. Dense/Hybrid Spine Modes
1. **Split-Plane Residency Mode (`16 GB` tier with `.moksha.bp`):** Pins `80 B` `Plane-0` for all $L$ layers in `StaticArena`. Drafting evaluates all $L$ layers in pure RAM via the unbiased `4·msb + 1.5` `VPDPBUSD`/`MADDUBS`/`VDOTQ` kernel; verification streams only `64 B` `Plane-1` slabs.
2. **Block-Influence Anchor + Damped Secant Subspace Mode (`8–12 GB` tier, works on raw `.gguf`):**
   - Pins early lifting layers `{0, 1, 2}`, final `LM_head`-alignment layers `{L-4 .. L-1}`, evenly strided interior anchors, and `Panel-0` super-weights.
   - **Tikhonov-Damped Online Secant Subspace `(Q_l, P_l)` (`r = 16`, `~320 KB/layer`, `0` Matrix Inversions):**
     Calibrated for free on exact `(x, y = FFN_l(x))` pairs already computed during prefill and verified sweeps. Given centered $(\delta x = x - \bar{x}_\ell,\; \delta y = y - \bar{y}_\ell)$ and current orthonormal $Q_\ell \in \mathbb{R}^{d \times r}$, compute $c = Q_\ell^\top \delta x$ and $u_\perp = \delta x - Q_\ell c$:
     - **Near-Collinear Guard (`||u_perp||_2 < 0.25 ||δx||_2`):** Prevents `R^{-1}` noise amplification on repeated tokens! Skip basis insertion and apply a contractive **Normalized Good-Broyden blend**:
       $$P_\ell \leftarrow P_\ell + \eta \frac{(\delta y - P_\ell c)\, c^\top}{\|c\|_2^2 + \lambda}$$
     - **Novel Direction Admission (`||u_perp||_2 >= 0.25 ||δx||_2`):** Replace ring slot $s$ with unit $q_s = u_\perp / \|u_\perp\|_2$ and ridge-damped response ($\gamma = \|u_\perp\|_2^2 / (\|\delta x\|_2^2 + \lambda)$):
       $$p_s = \gamma \cdot \frac{\delta y - P_\ell c}{\|u_\perp\|_2}$$
     - **Pythagorean Residual Norm Preservation:** Evaluates $\hat{y} = \bar{y}_\ell + P_\ell(Q_\ell^\top(x - \bar{x}_\ell))$ and rescales $h_{\text{mid}} + \hat{y}$ by $\sqrt{1 + \sigma_{\perp,\ell}^2 / (\|h_{\text{mid}} + \hat{y}\|_2^2 + \epsilon)}$ so Pre-Norm `RMSNorm` denominators never deflate across skipped layers.

#### B. MoE `INV-2`-Compliant `RAM-Spine` Drafter (`0` NVMe Reads, `0-Byte` `Gate B` Exact!)
- **Hard Invariant Rule (`INV-1` & `INV-2`):** The MoE drafter **MUST NEVER** inspect `PhysicalStore P` (`is_slot_hot_in_P`) — doing so makes draft distribution $q(y)$ depend on RAM budget and breaks `Gate B` under stochastic Leviathan verification (`T > 0`)!
- **Exact Construction:** When `NextN`/`MTP` weights are absent and Suffix N-Gram misses, the MoE `RAM-Spine` drafter masks router logits to **`LogicalCache L`'s deterministic resident set `res_ids_[layer]` (`n_logical`)** + the resident **Shared Expert**, while `PhysicalStore P` pins `L`'s `n_logical` experts in `HOT` slots at priority 0.
  - Result: **`0` NVMe reads** during drafting on typical budgets, **bit-identical** draft proposals and PRNG consumption across `RESIDENT` and `PAGED_ASYNC` (`Gate B` preserved at both `T = 0` and `T > 0`), and `200+ tok/s` pure-RAM draft generation on any GGUF MoE!

#### C. Scaling-Law-Bifurcated Verification Geometry (`Dense Tree` vs `MoE SpecFit Chain`)
Because NVMe I/O scales differently with batch size $B$ on Dense vs MoE, Moksha bifurcates verification geometry automatically:
1. **Dense / Hybrid (`Bytes_NVMe(B) == const`):** Expands a **width-2, `B <= 16` dynamic token tree** (`uint16_t tree_anc_mask[16]`) inside the CPU idle bubble, committing `6–10+` bit-exact tokens per single NVMe sweep via multi-branch Leviathan tree verification (`Sequoia` / `SpecInfer`).
   - **Bit-Exact CPU Prefix Checkpoint-Resume:** Because `MokshaEngine::parallel_gemm` invokes the exact same `gemv_rows` microkernel per token as `batch = 1` decode (when `!enable_vulkan_uma`), cached `h[l_first_unpinned]` states from exact pinned prefix layers `0 .. l_first_unpinned - 1` have **`0`-ULP (`0.0f`) difference** and never need re-evaluation during CPU verification.
2. **Paged MoE (`Bytes_NVMe(B)` grows with expert union):** Runs an online **`SpecFit` EWMA controller** (`B_moe ∈ [1 .. 6]`, linear chain or single micro-fork) that steps `B_moe` up/down to minimize measured `cold_dma_bytes / accepted_tokens`, preventing rejected sibling branches from polluting cold expert union reads.

---

### 3.3 Unified Two-Stage `LM_head` & Soft-Aged Session Specialization

1. **Two-Stage `LM_head` (Eliminating the `152K–262K` Vocab Bandwidth Tax — Without Broken Ball-Trees):**
   - *Rejected Mechanism:* High-dimensional $\ell_2$ Cauchy-Schwarz ball bounds ($\langle c_k, h \rangle + R_k \|h\|_2$) fail in `d = 4,096` because worst-case cluster radius $R_k \|h\|_2$ exceeds `max_logit` by `~3×` (`0%` skip rate).
   - **Stage 1 (Drafting — Deterministic `4,096`-Token Hybrid Shortlist $S_t$):**
     $S_t = \text{Top-2048 Static Frequent/Code IDs} \cup \text{Unique Context Token IDs} \cup \text{Top-8 Centroid Clusters}$. Setting $q(v) = 0$ for $v \notin S_t$ cuts draft `LM_head` DRAM traffic by **`35×–60×`** and is **100% mathematically lossless under Leviathan verification** (if target $p$ selects $v \notin S_t$, $\min(1, p/q)$ rejects cleanly and samples $v$ from $\max(0, p - q)/Z$).
   - **Stage 2 (Verification — L1-Tiled Batched `LM_head` GEMM + Optional $\ell_1$ `Plane-0` Interval Prune):**
     Evaluating all `B` verification states in one L1-tiled `parallel_gemm` amortizes `LM_head` DRAM reads by `B`. When `LM_head` uses `.moksha.bp` `Plane-0`/`Plane-1` under greedy (`T = 0`), elementwise $\ell_1$ interval bounds ($|\Delta_{\text{P1}}(v)| \le 1.5 \sum_{sb} \text{eff\_d}_{v,sb} \|x_{sb}\|_1$) prune **`>99%` of `Plane-1` vocab rows with `0` false negatives**.
2. **Soft-Aged Post-Prefill Session Specialization (`INV-2` Safe, Shift-Resilient):**
   - During prefill, record per-expert (MoE) and per-panel (Dense) activation hit counts.
   - Before decode token #1, seed **`PhysicalStore P`** (`HOT` slot LFU counters — **never** mutating `LogicalCache L` out-of-band!) with `prefill_hits`, aged via `hits >>= 1` every `32` decode steps. Adapts immediately to the prompt's language/domain while smoothly rotating within 32 tokens if the user switches tasks mid-turn.

---

### 3.4 Opt-In Fast Regime (`MOKSHA_LAYER_ADAPTIVE_SKIP`) for Dense & MoE

Guarded behind explicit `--layer-mode adaptive` (`kStatisticalApprox` + Safe Execution Zones `seq_pos < 64`, `gen_step < 8`, chat-template spans, and low logit-margin steps forced exact):
- **Dense / Hybrid:** When normalized residual velocity $\|\Delta_{\text{attn}}^{(\ell)}\|_2 / \|h_\ell\|_2 < \tau_{\text{freeze}}$ for 2 consecutive deep layers (`l >= L/2`), skip cold FFN DMA (`Panel-0 + (Q_l, P_l)` surrogate) **while still running every RAM-resident Attention/GDN layer** so KV and GDN recurrent states remain 100% populated.
- **Paged MoE (Router-Mass Cold-Tail Cutoff):** When selected routed experts sorted by weight satisfy $\sum_{j \le m} w_j \ge 0.95$ and a remaining tail expert $e$ (`w_e < 0.02`) is **cold on NVMe**, omit the SSD read for $e$ and renormalize kept weights (`INV-7` ascending `expert_id` reduction preserved), cutting cold MoE SSD traffic by `35%–50%`.

---

### 3.5 Coalesced `.moksha.bp` Sidecar, Super-Weight Quarantine & INT8 Bitplane Kernels

1. **Unified `.moksha.bp` Format (`src/gguf/bitplane_pack.*`):** Preserves `model_hash`, `quant_hash`, and `4096 B` overlap checks; stores segregated `[Layer l: P0[0..M-1]]` then `[Layer l: P1[0..M-1]]` extents (with 1-panel `<= 1.2 MiB` DMA gap bridging) plus pre-baked **FWHT-256 `u8` ARD sketches (`~14 MB`)** for `< 5 ms` `moksha_open()`.
2. **Lossless vs Permuted Dense Packing:**
   - `--dense-panels` (default): Lossless `block_q4_K` gather/transpose of `W_down[:, p]` without FP32 re-quantization (**`0-byte` diff** vs raw `.gguf`).
   - `--dense-panels --permute-ffn` (opt-in): Quarantines top-256 coupled-norm ($s_i = \|W_{\text{down}}[:, i]\|_2 \|W_{\text{gate}}[i, :]\|_2$) super-weight neurons into pinned **Panel 0**, clusters `1 .. M - 1` via round-robin balanced spherical $k$-means (`< 0.5 s`/layer), and encodes `W_down_T` with post-FP16-rounded `d`/`dmin`.
3. **Two-Stage Cross-Layer Lookahead ARD Screen:** Prefetches Layer `l` panels at the end of Layer `l - 1` using `RMSNorm_l(h[l-1])`, then runs an L1 post-`Attention[l]` exact UCB delta check (`0–2` delta panels).
4. **Algebraic `block_q8_K::bsums` Midpoint Kernel & Register-Resident `h_panel`:**
   - Evaluates `80 B` `Plane-0` with unbiased `+1.5` LSB expectation folded into `bsums` via `VPDPBUSD` (`AVX-VNNI`), overflow-free `_mm256_maddubs_epi16` (`12,192 < 32,767` on pure `AVX2`), and `vdotq_s32`/`SMMLA` (`ARM64`).
   - Holds quantized `h_panel[256]` (`1 × block_q8_K`) in 8 vector registers across `64`-row L1D `d_model` tiles in canonical ascending panel order (`INV-7` exact).
   - **UMA Co-Execution Option:** When `enable_vulkan_uma` is active and `B >= 8`, dispatches freshly DMA'd `STAGE` FFN/Expert GEMMs on the shared `VK_EXT_external_memory_host` arena while CPU cores overlap `Attention/GDN` + `KVFetch`.

---

## 4. Multi-Agent Design Audit Log (v3.0 $\rightarrow$ v3.1 Resolutions)

| # | Proposal Under Review | Adversarial Finding | Normative v3.1 Resolution |
| :--- | :--- | :--- | :--- |
| **1** | MoE `RAM-Spine` routing over `PhysicalStore P` `HOT` slots | Violates `INV-2`: `P` depends on RAM budget, so draft $q(y)$ & PRNG draws diverge between `RESIDENT` and `PAGED_ASYNC` at `T > 0`! | Route drafts strictly over `LogicalCache L` (`res_ids_`), while `P` pins `L` in `HOT` RAM (`0-byte` `Gate B` preserved at all $T \ge 0$). |
| **2** | Cauchy-Schwarz ball-tree `LM_head` skip ($\langle c_k, h \rangle + R_k \|h\|_2$) | Curse of dimensionality in `d = 4,096`: $R_k \|h\|_2 \approx 3 \times \text{max\_logit}$ $\implies$ **`0.0%` skip rate**! | Dropped ball-tree; replaced with `4,096`-token Shortlist $S_t$ in draft (`q=0` outside, Leviathan-exact) + L1-tiled GEMM & $\ell_1$ `Plane-0` interval bound in verify. |
| **3** | Unregularized `P_l = Y R^{-1}` Online Secant Surrogate | Repeated/similar tokens make $R_{k,k} \to 0$, amplifying `SwiGLU` nonlinearity/quant noise by `1000×`! | Replaced `R^{-1}` with `0.25 \|\|\delta x\|\|_2` novelty gate + contractive Good-Broyden blend + Tikhonov ridge shrinkage (`0` inversions, strictly Lipschitz-bounded). |
| **4** | Uniform `B = 16` verification tree for both Dense & Paged MoE | Dense NVMe bytes are constant in $B$, but Paged MoE expert union grows with $B$, wasting SSD reads on dead tree branches! | Bifurcated: `B <= 16` tree for Dense (`1.00×` I/O) vs `SpecFit` `bytes_per_accepted_token` EWMA chain (`B = 1..6`) for Paged MoE. |
| **5** | Hard post-prefill expert/panel pinning & blind pre-`LM_head` MoE prefetch | Hard pins starve topic/language switches (e.g. English prompt $\to$ Japanese reply); uncancelable `O_DIRECT` MoE guesses clog NVMe! | Soft-aged (`>> 1` per 32 steps) LFU seeding in `P` only; Dense prefetches deterministic `stream_schedule_[0]`, MoE waits `0.4 ms` for committed Layer-0 router. |

---

## 5. Verification Gates (`test_gateG_dense_streaming.cpp`)

1. **`Gate G1` (Raw `.gguf` Mixed-Quant `PAGED_ASYNC` + Cross-Step Keep-Busy Parity):** Dense + Hybrid `Q4_K_M` (`Q4_K` gate/up + `Q6_K` down + gate-less `ReLU²` layer) produces **0-byte logit diff** between `RESIDENT` and `PAGED_ASYNC` across unaligned 32B GGUF offsets.
2. **`Gate G2` (Split-Plane Residency & INT8 `+1.5`-Midpoint Kernel):** `moksha-pack --dense-panels` produces `4096 B`-aligned segregated slabs, validates `model_hash`/`quant_hash`, yields **0-byte diff** on `Plane-0 + Plane-1`, and achieves `cos > 0.992` on `Plane-0` alone + exact $\ell_1$ `Plane-0` `LM_head` top-1 parity.
3. **`Gate G3` (Super-Weight Quarantine + Round-Robin Spherical $k$-Means):** Verifies `perm` bijection over `[0 .. n_ff)`, confirms Panel-0 isolates top coupled-norm neurons, and proves `0-byte` diff between `RESIDENT + sidecar` and `PAGED_ASYNC + sidecar`.
4. **`Gate G4` (Unified `RAM-Spine` Speculation — Dense `B=16` Tree & MoE `INV-2` `L`-Spine):**
   - Dense: Damped `(Q_l, P_l)` Secant Surrogate stays bounded on repeated-token stress inputs and commits multi-token tree bursts with **0-byte greedy diff** & exact Leviathan stochastic parity while cutting cold DMA bytes by `>= 3.5×`.
   - MoE: `LogicalCache L`-restricted `RAM-Spine` drafting produces **0-byte logit & token diff** between `RESIDENT` and `PAGED_ASYNC` at **both `T = 0` and `T = 0.7`** with `0` draft-phase cold SSD reads.
5. **`Gate G5` (`MOKSHA_LAYER_ADAPTIVE_SKIP`, Soft-Aged Specialization & ASan/UBSan):** Verifies complete KV/GDN state population under adaptive FFN bypass, LFU recovery across synthetic topic shift, `0` `AVX-512`/`AMX` instructions, and `0` ASan/UBSan findings.
6. **`Gate G6`–`G8`:** Prefix-logit determinism, dense residency accounting, and the prefetch-ring depth clamp (per-layer ring `[2,6]`, tag codec and lookahead aliasing verified at every depth).
7. **`Gate G9` (Multi-Sequence Decode Batching):** Two independent sequences, 8-token prompts, 8 decode steps, one shared streamed weight pass. Requires **max logit diff `0.00e+00`** against the same two sequences run one after the other, and a cold-byte ratio at or below 65% (measured **55.6%**, i.e. `23887872 B -> 13271040 B`). Also asserts the slot layout directly: every layer's per-slot window must be `<= max_seq_len / B` and must end inside its native block, so slots cannot alias even if the logits happened to agree.

   Bit-exactness is structural, not numerical: a multi-sequence decode step reuses the weight rows acquired once per layer but runs `gemv_rows` (the single-sequence kernel) per sequence. The fused batch kernels associate their FP summation differently and, while that happens to round identically on x86, it does not on ARM dotprod — CI measured a `3.98e-02` logit difference. A gate that passes on one ISA and fails on another is asserting a property of the compiler rather than of the batching design.

   Why this gate matters beyond the number: three separate defects were only visible through it. (a) RoPE was being handed the *absolute* slot-base-offset position while that sequence's KV sat at ring index 0, so slot 1 was self-consistent but wrong by ~0.9 logits while slot 0 was bit-exact — the fix was to make positions per-sequence and keep the slot base purely an addressing offset. (b) The KVFetch sketch directory was sized from native per-layer caps, so a slot-relative position past one window's capacity wrote outside the allocation (a hard SEGV, found by ASan). (c) The sliding-window/ring start position was computed from the absolute position, which made the second sequence believe it had already consumed a full window of history and evict its own prompt. Each of these is invisible to single-sequence tests.
