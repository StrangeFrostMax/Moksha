# MOKSHA — Dense & Hybrid Sub-RAM Execution Specification (`DENSE_STREAMING_SPEC.md`)

**Version:** 2.0 (Post-Audit Synthesis & Deep Rethink)  
**Target Stack:** Orthodox C++20 (`-fno-exceptions -fno-rtti`, zero hot-path heap allocations, zero third-party runtime dependencies)  
**Target Hardware:** `<16 GB` Laptops (Intel Core Ultra 135H / 235U, `AVX2 + FMA3 + F16C + AVX-VNNI`, UMA Vulkan 1.3) & `<12 GB` Mobile Phones (`ARMv8.2+` `dotprod` / `i8mm`, UFS 3.1 / 4.0)  
**Companion Specs:** `ARCHITECTURE_PLAN.md`, `ARD_V0_2_SPEC.md`, `DRAFTER_REFRESH_SPEC.md`

---

## 1. Problem Statement & First-Principles Physics

Moksha v1.2 (`PAGED_ASYNC`) solves sub-RAM execution for **routed Mixture-of-Experts (MoE)** models by pinning the attention/router backbone and paging cold `*_exps.*` tensors through `PhysicalStore`. However, on **27B–34B Dense and Hybrid GDN/Attention models** (e.g., Qwen 3.5-27B/32B Dense, Gemma 3/4 27B, Nemotron-H), `non_expert_bytes == file_size` (`~15.5–18.5 GB` at `Q4_K_M`):

1. **Parameter Concentration:** `68%–75%` of total bytes (`~11.5–13.5 GB`) reside in dense Feed-Forward Network matrices (`ffn_gate`, `ffn_up`, `ffn_down`), while **100% of Embeddings, Norms, Attention / Gated DeltaNet (`GDN`) projections, KV/GDN state, and `LM_head` fit comfortably in `3.5–4.2 GB` of RAM**.
2. **The Naive Streaming Wall:** Streaming `12 GB` of cold FFN weights for every single generated token ("rubbing 1 token against all 64 layers over and over") caps a `3.0 GB/s` NVMe / UFS 4.0 drive at **`~0.25 tok/s`** while leaving CPU vector units **>97% idle** (computing `batch=1` GEMV on `12 GB` takes `< 80 ms` across 10 cores vs `4,000 ms` of I/O).
3. **Why Naive Fixes Fail:**
   - **Blind Early-Exit Drafting (`[0 .. K_pin - 1] -> LM_head`):** Without dedicated *LayerSkip* pretraining, layer 15's hidden state is unaligned with `LM_head` (`α < 0.10`), wasting compute for ~1.05 accepted tokens.
   - **Unpermuted 256-Neuron SwiGLU Panel Skipping:** By the Central Limit Theorem (CLT), arbitrary contiguous 256-neuron slices of SwiGLU/GeGLU layers each contain ~128 active channels; panel L2 norms concentrate around the mean, forcing sound UCB/Frobenius certificates to skip **~0%** of panels.
   - **Post-Attention Pre-DMA Screening Paradox:** Running `ARD Mode S` *after* layer `l`'s Attention finishes leaves `0 µs` of compute before layer `l`'s FFN needs its weights, destroying async DMA overlap.

---

## 2. Core Architectural Synthesis (4 Orthogonal Pillars)

Moksha solves sub-RAM dense/hybrid inference without external draft models, Python, or `mmap` page-fault thrashing by combining four mechanisms that compound multiplicatively:

1. **`DensePingPongStore` (`PAGED_ASYNC` Double-Buffered Layer/Plane Engine):** Zero-alloc `4096B`-aligned `O_DIRECT` / `io_uring` / Win32 `IoRing` engine supporting **Split-Plane Residency** (pinning `Plane-0` MSBs in RAM when budget permits so NVMe only streams `Plane-1` LSBs), mixed-quant `GgmlType types[3]` (`Q4_K_M` safe), and monotonic stream-ordinal ping-ponging overlapped across `FFN[l-1] + Attention[l]`.
2. **`RAM-Spine` Self-Speculative Tree Engine (`MOKSHA_LAYER_SPINE_SPEC`):** Drafts a **12–16 node dynamic token tree** in pure RAM (`0` NVMe bytes) by running **all $L$ Attention/GDN layers** paired with **Split-Plane `Plane-0` FFNs** (on 16 GB laptops) or **Block-Influence Anchor FFNs + Online Secant Subspace Surrogates `(Q_l, P_l)`** (on 8–12 GB phones), then verifies the entire tree in **one single Layer-Major NVMe sweep** inside the NVMe compute bubble (`0-byte` `Gate B` exact via tree Leviathan rejection).
3. **Coalesced `.moksha.bp` Dense Panel Layout + Super-Weight Quarantine + Spherical $k$-Means (`moksha-pack --dense-panels [--permute-ffn]`):** Quarantines top-256 massive-activation ("super-weight") neurons into permanently pinned **Panel 0**, clusters remaining SwiGLU neurons into co-activating 256-wide panels via round-robin balanced spherical $k$-means, transposes `W_down[:, p]` into panel-major blocks, and segregates `[All Plane-0 Slabs]` from `[All Plane-1 Slabs]` for contiguous burst DMA.
4. **Attention-Preserving Adaptive FFN Bypass (`MOKSHA_LAYER_ADAPTIVE_SKIP`, Opt-In Fast Mode):** On converged boilerplate tokens (`||Δh_l||_2 / ||h_l||_2 < ε` in deep layers), skips cold FFN DMA while **still executing every RAM-resident Attention/GDN layer** so KV caches and recurrent states remain 100% valid for future reasoning tokens.

---

## 3. Exact Memory, Alignment & Roofline Math (27B Model, `Q4_K_M`)

Consider a 64-layer 27B dense/hybrid model (`d_model = 5,120`, `n_ff = 17,408` $\implies M = 68$ panels of width `256`):

### 3.1 Corrected Panel & Plane Geometry (`Q4_K` = `144 B` per 256 weights)

- **Blocks per Coupled 256-Neuron Panel (`gate_p` + `up_p` + `down_T_p`):**
  - `gate_p`: $256 \text{ rows} \times (5,120 / 256) = 5,120$ blocks (`737,280 B` full | `409,600 B` Plane-0 | `327,680 B` Plane-1).
  - `up_p`: $5,120$ blocks (`737,280 B` full | `409,600 B` Plane-0 | `327,680 B` Plane-1).
  - `down_T_p`: $5,120 \text{ rows} \times 1 \text{ panel block} = 5,120$ blocks (`737,280 B` full | `409,600 B` Plane-0 | `327,680 B` Plane-1).
- **Total Coupled Panel Footprint:**
  - **Full `Q4_K` Panel:** $15,360 \times 144\text{ B} = \mathbf{2,211,840\text{ B}}$ (**`2.109 MiB`**, exact multiple of `540 × 4096 B` pages — **`0.00%` page-alignment waste**).
  - **Plane-0 (`80 B` = scales + 2-bit MSB):** $15,360 \times 80\text{ B} = \mathbf{1,228,800\text{ B}}$ (**`1.172 MiB`**, exact `300 × 4096 B` pages).
  - **Plane-1 (`64 B` = 2-bit LSB):** $15,360 \times 64\text{ B} = \mathbf{983,040\text{ B}}$ (**`0.938 MiB`**, exact `240 × 4096 B` pages).
- **64-Layer FFN Totals (`68 panels/layer`):**
  - **Full `Q4_K` FFN:** `143.4 MiB/layer` $\implies$ **`8.96 GiB`** (`~11.5 GiB` when `ffn_down` uses `Q6_K` in `Q4_K_M`).
  - **All 64 Layers `Plane-0` Only:** **`4.98 GiB`** (`~6.2 GiB` in `Q4_K_M`)!

### 3.2 Two Hardware Residency Sweet Spots

| Target Tier | Usable Arena Budget | Optimal Static Residency Split | Bytes Streamed per Verify Sweep | Expected Throughput (`3.5 GB/s` NVMe / UFS 4.0) |
| :--- | :--- | :--- | :--- | :--- |
| **16 GB Laptop** (`Core Ultra 135H/235U`) | `~11.2 GB` | Backbone (`3.8 GB`) + **100% of `Plane-0` across all 64 layers (`6.2 GB`)** + Ping-Pong `Plane-1` Slots (`0.4 GB`) | **Only `Plane-1` (`4.8 GB`)** across `B=16` tree verify (`~9.5` accepted tok) $\implies$ **`0.50 GB/tok`** (`0.25 GB/tok` w/ ARD) | **`7.0 tok/s` (`0-byte` Gate B exact)** / **`13+ tok/s` (ARD)** |
| **8–12 GB Phone** (`ARMv8.2+/v9`) | `~6.2 GB` | Backbone (`3.8 GB`) + **12 Anchor FFNs + All 64 `Panel-0`s (`1.9 GB`)** + **Online `(Q_l, P_l)` Subspace Cache (`16 MB`)** + Ping-Pong Slots (`0.4 GB`) | Unpinned 52 FFNs (`~9.4 GB` raw / `~3.8 GB` w/ `.moksha.bp` + ARD) across `B=12` tree verify (`~6.5` accepted tok) | **`2.5–3.2 tok/s` (`0-byte` Gate B exact)** / **`6–8 tok/s` (ARD / Adaptive)** |

---

## 4. Detailed Subsystem Specifications

### 4.1 `DensePingPongStore` (`src/moe/dense_pingpong_store.{h,cpp}`)

Extends `PAGED_ASYNC` to dense and hybrid FFN layers while preserving every `Gate F0` / `Gate B` invariant:

1. **Per-Tensor Mixed Quantization & Gate-less FFN Support:**
   - Each `DenseLayerDescriptor` stores `GgmlType types[3]` (`gate`, `up`, `down`) and `bool has_tensor[3]` (`has_tensor[0] == false` for 2-matrix `ReLU²` / `GELU` architectures), ensuring `Q4_K_M` (`Q4_K` gate/up + `Q6_K` down) executes without type aliasing.
2. **Unaligned Raw `.gguf` `O_DIRECT` Envelope:**
   - Standard GGUF tensors are `32 B`-aligned, not `4096 B`-aligned. Each `DenseDmaExtent` computes:
     ```cpp
     aligned_file_off = raw_off & ~4095ULL;
     head_pad_bytes   = static_cast<uint32_t>(raw_off - aligned_file_off);
     aligned_read_len = align_up(head_pad_bytes + raw_len, 4096ULL);
     ```
   - Raw `.gguf` files stream cleanly via `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` with zero sidecar required; compute views resolve to `slot_base + slot_sub_off + head_pad_bytes`.
3. **Monotonic Stream-Ordinal Ping-Ponging (Hybrid-Safe):**
   - Never index ping-pong slots by `layer_id & 1u` (which collides on hybrid models where dense FFNs sit only at even layers `0, 2, 4...`). Instead, maintain an ordered list `stream_schedule_[0 .. n_streamed - 1]` and assign slot `ord & 1u`, advancing prefetch to `stream_schedule_[ord + 1]`.
4. **Attention/GDN Overlap Ordering & Page-Cache Guard:**
   - `begin_pass()` prefetches `stream_schedule_[0]` before Layer 0 starts.
   - Inside layer `l`, `run_attention_or_gdn(l)` executes **before** `acquire_layer(l)`, overlapping cold FFN DMA with both `FFN[l-1]` and `Attention/GDN[l]`.
   - When `O_DIRECT` falls back to buffered `preadv` (`!direct_io_active` on `tmpfs`/FBE/WSL2), `acquire_layer` issues `POSIX_FADV_DONTNEED` behind a 1-layer window to prevent OS page-cache bloat and Android `lmkd` kills.

---

### 4.2 Deep Rethink Breakthrough: `MOKSHA_LAYER_SPINE_SPEC` (`RAM-Spine` + Online Secant Subspace + Compute-Bubble Tree)

To eliminate single-token full-model streaming while maintaining **100% `0-byte` `Gate B` exactness**:

#### A. Tier-Adaptive RAM Spine Construction (`moksha_open()`)
- **Case 1 — Split-Plane Residency (`avail_ram >= backbone + all_plane0 + 2*slot`):**
  Pin `Plane-0` (`80 B` scales + 2-bit MSBs) for **all $L$ layers** in `StaticArena`. The drafter evaluates every layer in RAM using the unbiased `+1.5` midpoint `VPDPBUSD`/`VDOTQ` kernel (`0` NVMe reads, `>90%` per-step acceptance).
- **Case 2 — Block-Influence Anchor Pinning + `Panel-0` (`avail_ram < all_plane0`):**
  Instead of contiguous `[0 .. K_pin - 1]`, pin:
  1. **Input-Lifting Prefix:** Layers `{0, 1, 2}`
  2. **Final Basis-Alignment Suffix:** Layers `{L - 4, L - 3, L - 2, L - 1}` (rotates hidden state into exact `LM_head` coordinates)
  3. **Uniformly Strided Interior Anchors:** Remaining budget distributed evenly across `[3 .. L - 5]`
  4. **Outlier `Panel-0` Super-Weights:** Panel 0 of every layer (when `.moksha.bp` is mounted).

#### B. Zero-Training Online Secant Subspace Surrogate `(Q_l, P_l)` + Variance Rescaling
For any unpinned FFN layer $\ell$ without resident `Plane-0`:
- **Free Calibration During Prefill & Verify:** During prompt prefill (and every subsequent batched NVMe verification sweep), Moksha *already* computes exact pairs $(x_{t,\ell}, y_{t,\ell})$ where $y_{t,\ell} = \text{FFN}_\ell(x_{t,\ell})$.
- **Compact Rank-$r$ (`r = 16`) Orthonormal Secant Cache (`~320 KB/layer`, `~15 MB` total):**
  Maintain mean $(\bar{x}_\ell, \bar{y}_\ell)$, scalar orthogonal residual variance $\sigma_{\perp,\ell}^2$, and $r = 16$ Modified-Gram-Schmidt orthonormalized input directions $Q_\ell \in \mathbb{R}^{d \times r}$ (`FP16`) paired with their exact linear responses $P_\ell \in \mathbb{R}^{d \times r}$ (`FP16`), updated ring-style after each verified NVMe sweep:
  $$\widehat{\text{FFN}}_\ell(x) = \bar{y}_\ell + P_\ell \left(Q_\ell^\top (x - \bar{x}_\ell)\right)$$
  $$h_{\text{post}} = \left(h_{\text{mid}} + \widehat{\text{FFN}}_\ell(x)\right) \cdot \sqrt{1 + \frac{\sigma_{\perp,\ell}^2}{\|h_{\text{mid}} + \widehat{\text{FFN}}_\ell(x)\|_2^2 + \epsilon}}$$
- **Why This Wins:** Costs `0` disk I/O, `< 1.5 µs`/layer in AVX2/NEON, requires **zero offline training or sidecar**, adapts online to the exact domain/codebase of the active prompt, and prevents Pre-Norm residual norm deflation across 40+ skipped FFN layers.

#### C. Compute-Bubble Token-Tree Verification (`B <= 16` Nodes at `1.00×` NVMe Cost)
- **Key Roofline Insight:** Because NVMe transfer time (`~50–150 ms`/sweep) dominates CPU GEMM (`~4 ms` for `B = 16` tokens), verifying **16 tree nodes costs the exact same NVMe bytes (`1.00×`) as verifying 1 token**.
- **Execution Order:**
  1. **Zero-Cost Suffix N-Gram Probe First:** If prompt/history suffix lookup yields a high-confidence match, seed the primary branch immediately (`0 ms`).
  2. **RAM-Spine Tree Expansion:** Expand up to `B = 12..16` nodes in RAM, branching width-2 whenever `0.40 <= p_top1 <= 0.82` and `p_top2 >= 0.12`, gated by a confidence brake (`p_path < 0.10`). Roll back draft scratch KV/GDN state before verification.
  3. **Single Layer-Major Verification Sweep:** Evaluate all `B` tree nodes simultaneously using a bitmask ancestor causal mask (`uint16_t tree_anc_mask[16]` — 16 bits fits in one scalar register!) and run exact multi-branch Leviathan rejection sampling (`Sequoia` / `SpecInfer`) to commit `6–10+` **bit-exact** tokens per NVMe pass, updating `(Q_l, P_l)` from the accepted exact FFN outputs.
- **Causal Prefix Skip Note:** For layers `0 .. l_first_unpinned - 1`, inputs depend strictly on `[0 .. l_first_unpinned - 1]` for the fixed draft token IDs; however, because those prefix layers are already 100% RAM-resident, re-evaluating them in batched GEMM takes `< 0.3 ms` with `0` disk I/O and guarantees identical SIMD reduction grouping against `RESIDENT` (`0-byte` diff).

---

### 4.3 `MOKSHA_LAYER_ADAPTIVE_SKIP` (Opt-In Attention-Preserving FFN Bypass)

When the user explicitly opts into `--layer-mode adaptive` (`kStatisticalApprox` regime):
- Never skip Attention or GDN layers (preserving 100% complete KV cache and recurrent states at all positions `t` and all layers `0 .. L - 1` so future hard tokens never attend to holes).
- In Safe Execution Zones (`seq_pos < 64`, `gen_step < 8`, chat-template delimiters, or previous step logit margin `p_1 - p_2 < 0.35`), force full execution.
- Otherwise, for unpinned suffix layers `l >= L / 2`, compute normalized residual velocity $v_\ell = \|\Delta_{\text{attn}}^{(\ell)}\|_2 / (\|h_\ell\|_2 + \epsilon)$. When $v_\ell < \tau_{\text{freeze}}$ for 2 consecutive layers, bypass the cold NVMe FFN read and substitute the `0-byte`-I/O Online Surrogate (`Panel-0 + (Q_l, P_l)`).

---

### 4.4 Coalesced `.moksha.bp` Dense Sidecar & Two-Stage Cross-Layer ARD (`src/gguf/bitplane_pack.*`)

1. **Unified `.moksha.bp` Security Header:** Extends `src/gguf/bitplane_pack.{h,cpp}` directly (retaining `[F-004]`/`[F-005]` `model_hash`, `quant_hash`, and non-overlapping `4096 B` extent validation).
2. **Lossless Unpermuted Mode (`moksha-pack --dense-panels`):**
   - Copies `W_gate[p]` and `W_up[p]` superblocks and gathers `W_down[r, p]` `block_q4_K` superblocks **without FP32 re-quantization**, guaranteeing **true `0-byte` diff** against raw `.gguf`.
3. **Co-Activation Clustered Mode (`moksha-pack --dense-panels --permute-ffn`):**
   - **Step A (Super-Weight Quarantine):** Computes coupled neuron score $s_i = \|W_{\text{down}}[:, i]\|_2 \cdot \|W_{\text{gate}}[i, :]\|_2$ and isolates the top 256 neurons into **Panel 0** (pinned in RAM), shrinking `||W_down[:, p]||_F` on specialist panels `1 .. M - 1` by `3–8×`.
   - **Step B (Round-Robin Balanced Spherical $k$-Means):** Deduplicates initial centroids and assigns neurons **round-robin by slot (`slot = 0..255` outer, `p = 1..M-1` inner)** over pre-sorted cosine lists (`< 0.5 s`/layer, zero last-panel degradation), then sorts panels `1 .. M - 1` by descending norm.
   - **Step C (FP16-Consistent `Q4_K` Encoding):** Quantizes `W_down[:, π(p)]` using `fp16_to_fp32(d_h)` / `fp16_to_fp32(dmin_h)` post-rounding scales.
4. **Segregated Plane Disk Layout + 1-Gap Bridge Coalescing:**
   - Stores `[Layer l: P0[0 .. M-1]]` contiguously, followed by `[Layer l: P1[0 .. M-1]]` (never interleaved `[P0_0 | P1_0 | P0_1 | ...]`), plus pre-baked **FWHT-256 `u8` ARD sketches (`~14 MB` across 64 layers)** for instant `< 5 ms` `moksha_open()`.
   - Run-length coalesces adjacent active bits in `ArdPanelMask` (bridging single-panel `0`-gaps when `bridge_bytes <= 1.2 MiB`) to cut `io_uring` / `IoRing` SQEs by `10×`.
5. **Two-Stage Cross-Layer Lookahead Screening (Solving the Timing Paradox):**
   - **Stage 1 (End of Layer `l - 1`):** Screen Layer `l`'s FWHT-256 sketch on `RMSNorm_l(h[l-1])` and submit speculative panel DMA *before* `Attention[l]` begins.
   - **Stage 2 (Post-`Attention[l]`):** Re-verify UCB certificate on exact `x_norm[l]`; submit `0–2` delta panels only if Attention shifted `x_norm` outside the prefetched set.

---

### 4.5 INT8 `VPDPBUSD` / `MADDUBS` / `VDOTQ` Bitplane & Register-Resident `W_down_T` Kernels

1. **Algebraic `block_q8_K::bsums` Midpoint Folding (`80 B` Plane-0):**
   For 2-bit MSB $m_k \in \{0,1,2,3\}$ with unbiased LSB expectation $+1.5$:
   $$\sum_{k=0}^{31} \left(\text{eff\_d}_{sb}(4 m_k + 1.5) - \text{eff\_m}_{sb}\right) x_k = 4\, d_x\,\text{eff\_d}_{sb} \sum_{k=0}^{31} m_k q_{x,k} + \left(1.5\,\text{eff\_d}_{sb} - \text{eff\_m}_{sb}\right) d_x (\text{bsums}_{2sb} + \text{bsums}_{2sb+1})$$
   - Evaluates via `VPDPBUSD` (`AVX-VNNI`), overflow-free `_mm256_maddubs_epi16` (`3 × 32 × 127 = 12,192 < 32,767` on pure `AVX2`), and `vdotq_s32` / `SMMLA` (`ARM64`).
2. **Register-Resident `h_panel` for Transposed `W_down[:, p]` (`INV-7` Compliant):**
   - Each panel intermediate `h_panel[256]` quantizes into **one single 292-byte `block_q8_K`** held in 8 `YMM` / `NEON` registers while streaming `down_T_p`.
   - Worker threads partition `d_model` into 64-row L1D tiles and iterate active panels `p` in canonical ascending order (`0` atomics, `0` thread-local `d_model` buffers, `0-byte` `INV-7` determinism).

---

## 5. Verification Gates (`test_gateG_dense_streaming.cpp`)

1. **`Gate G1` (Raw `.gguf` Mixed-Quant `PAGED_ASYNC` Parity):** Dense + Hybrid `Q4_K_M` (`Q4_K` gate/up + `Q6_K` down + gate-less `ReLU²` layer) produces **0-byte logit diff** between `RESIDENT` and `PAGED_ASYNC` (`k_pin < n_layers`, unaligned 32B GGUF offsets).
2. **`Gate G2` (Split-Plane & Coalesced `.moksha.bp` Exactness):** `moksha-pack --dense-panels` (unpermuted) produces `4096 B`-aligned segregated slabs, validates `model_hash`/`quant_hash`, and yields **0-byte logit diff** when `Plane-0 + Plane-1` reconstruct `Q4_K`, while `Plane-0` `+1.5`-midpoint kernel achieves `cos > 0.992` at `55.6%` weight bytes.
3. **`Gate G3` (Super-Weight Quarantine + Round-Robin Spherical $k$-Means):** Verifies `perm` bijection over `[0 .. n_ff)`, confirms Panel-0 captures top coupled-norm neurons, and verifies full-panel SwiGLU parity (`cos > 0.9995`) + `0-byte` diff between `RESIDENT + sidecar` and `PAGED_ASYNC + sidecar`.
4. **`Gate G4` (`MOKSHA_LAYER_SPINE_SPEC` Lossless Tree Verification):** Verifies that `RAM-Spine` + Online `(Q_l, P_l)` Secant Surrogate + `B`-node tree verification accepts multiple tokens per single NVMe sweep with **100% exact target token parity** (greedy `0-byte` trajectory match & Leviathan stochastic invariance) while reducing cold DMA bytes by `>= 3.5×`.
5. **`Gate G5` (`MOKSHA_LAYER_ADAPTIVE_SKIP` KV/GDN Integrity & Sanitizer Cleanliness):** Confirms Attention-preserving FFN bypass populates valid KV and GDN states at all layers without NaNs/drift, and passes 100% cleanly under `-fsanitize=address,undefined` with `0` `AVX-512`/`AMX` instructions.
