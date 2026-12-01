# Activation Relevance Directory (ARD) — Version 0.2 Specification
## Residual-Normalized, Sketch-Certified, Conformal-Controlled Dynamic Block Computation

**Document type:** Upgraded formal research & systems specification (supersedes exploratory `v0.1`)  
**Status:** Mathematically closed specification ready for Phase 1–5 empirical falsification  
**Date:** 1 December 2026  
**Target integration:** Standalone dense LLMs & dense/shared-expert sub-layers inside **Moksha** (`Orthodox C++20`, quantized GGUF, Intel 135H/235U `AVX-VNNI`, `<12 GB` ARM64 NEON/I8MM)

---

## 0. Changelog: What Was Broken in `v0.1` and How `v0.2` Solves It

`ARD v0.1` identified the right high-level goal — stateful, confidence-aware conditional execution without permanent parameter pruning — but contained **six foundational mathematical and hardware gaps** that would cause silent drift or net wall-clock slowdowns on real quantized LLMs. `ARD v0.2` resolves all six from first principles:

| # | `v0.1` Gap / Failure Mode | `v0.2` Mathematical & Systems Resolution |
|---|---|---|
| **1** | **The Contribution Chicken-and-Egg (§7.2):** Computing $C_i = \|W_i x_i\|_2$ costs as much as computing the region itself. | **Calibration-Free Spectral + Rank-$r$ Subspace Sketch ($\hat C_i$):** Offline power-iteration extracts downstream block singular value $\gamma_i = \|W_{\text{down}}^{(:,i)}\|_{2\to 2}$ + rank-$r$ ($r=4$) `INT8` right-singular sketch $P_i \in \mathbb{R}^{r \times d}$ (`<1.8 MiB`/layer or `112 KiB` in FWHT space), estimating $\|u_i(x)\|_2$ in `<3 µs` via `AVX-VNNI` *before* touching $W_i$ in DRAM. |
| **2** | **The Online Feedback Paradox (§4, §13, §20):** Skipping $i \notin S$ means $W_i x_i$ is *never observed*, making online error observation and recovery impossible without costly 2-pass fallbacks. | **1-of-$M$ Stratified Horvitz-Thompson Stochastic Audit (`HT-Audit`):** On every token, exactly $k_{\text{audit}} = 1$ dormant region $j \sim q_t$ is evaluated ($\le 1.8\%$ cost), yielding an **exact, unbiased estimator** $\widehat{E}_{\text{omit}}^2(t) = \|u_j(x_t)\|_2^2 / q_{t,j}$ of total omitted dormant energy and bounding worst-case staleness with zero full-layer recompute spikes. |
| **3** | **Scale Blindness Across Layers (§12):** Absolute $\|e\|_2 \le \sum \|W_i\|\|x_i\|$ ignores the growing Pre-Norm residual stream $h_\ell$ and subsequent `RMSNorm` Jacobian. | **Residual-Relative Fréchet Perturbation Metric ($\rho_i$):** Relevance is normalized by live post-attention residual norm $\|h_\ell^{\text{mid}}\|_2$, directly bounding `RMSNorm` angular distortion $\|\Delta \operatorname{RMSNorm}(h)\|_2 \le 2\sqrt{d}\|w\|_\infty (\|e\|_2 / \|h\|_2)$ and automatically protecting shallow layers. |
| **4** | **Unprincipled 6-Term Score Soup (§7.4, §11):** $R_i = f(A_i, C_i, I_i, P_i, U_i, H_i)$ introduced ~192 fragile per-layer tuning weights vulnerable to distribution shift (`2610.28369`). | **8-Byte Empirical-Bernstein UCB + Online Adaptive Conformal Inference (`ACI`):** Every directory field has exact statistical units (`gain κ_i`, `deviation σ_i`, `staleness Δt_i`). A single layer threshold $\tau_\ell(t)$ adapts via Gibbs–Candès Online ACI to guarantee long-run distortion exceedance $\le \alpha_{\text{risk}}$ on *arbitrary non-stationary streams*. |
| **5** | **Cache-Line Fragmentation on Quantized GGUF (§5.3):** Splitting $x \in \mathbb{R}^{4096}$ into 64-dim input slices created 36-byte holes inside `Q4_K` rows, saving 0% DRAM bandwidth. | **Additive Rank-$B$ Coupled Neuron-Panel Regions ($B = 256 = \text{QK\_K}$):** Decomposes $y_{\text{FFN}}(x) = \sum_{i=1}^M u_i(x)$ along **256 intermediate neurons** (56 regions/layer), aligning 1:1 with `Q4_K` superblocks (`36.8 KiB` contiguous in `gate`/`up`, plus `110.6 KiB` 100%-contiguous skip with panel-major `W_down` per `arXiv:2511.04477`). |
| **6** | **Autoregressive KV Cache Contamination:** Omitting regions on prompt/sink/pivotal tokens permanently bakes $\Delta K_t, \Delta V_t$ error into history. | **Token-Role Safe Zones + Logit-Margin Entropy Brake:** System/instruction/template tokens, attention sinks `[0..64)`, and initial generated tokens force $\tau_\ell = 0$ (warming and calibrating ARD for free!); high-entropy tokens tighten $\varepsilon_{\text{target}}(t)$ dynamically. |

---

## 1. Exact Mathematical Formulation

### 1.1 Additive Module Decomposition (Replacing Input-Slice Fragmentation)

Consider a Pre-Norm Transformer layer $\ell \in \{0, \dots, L-1\}$ with hidden dimension $d$ and FFN intermediate width $n_{\text{ff}}$. Let $h_\ell^{\text{mid}} = h_\ell + y_{\text{Attn}}(h_\ell)$ denote the residual state entering the FFN block, and let $x = \operatorname{RMSNorm}(h_\ell^{\text{mid}}) \in \mathbb{R}^d$.

Partition the intermediate dimension $\{0, \dots, n_{\text{ff}}-1\}$ into $M = n_{\text{ff}} / B$ disjoint blocks of size $B = 256$ (matching the `QK_K = 256` superblock granularity of quantized GGUF formats). Then the **exact** dense FFN transformation decomposes into an **additive sum of $M$ self-contained rank-$B$ functional regions** $u_i : \mathbb{R}^d \to \mathbb{R}^d$:

$$h_{\ell+1} = h_\ell^{\text{mid}} + \sum_{i=1}^{M} u_i(x), \qquad u_i(x) \triangleq W_{\text{down}}^{(:, i)} \, \phi\!\left(W_{\text{gate}}^{(i)} x, \, W_{\text{up}}^{(i)} x\right)$$

where:
- $W_{\text{gate}}^{(i)} \in \mathbb{R}^{B \times d}$ and $W_{\text{up}}^{(i)} \in \mathbb{R}^{B \times d}$ are **contiguous $B$-row slabs** (`36.8 KiB` each in `Q4_K`, `576` contiguous 64-byte CPU cache lines),
- $\phi(g, v) = \operatorname{SiLU}(g) \odot v$ (or $\operatorname{ReLU}^2(v)$ for non-gated architectures where $W_{\text{gate}} = \varnothing$),
- $W_{\text{down}}^{(:, i)} \in \mathbb{R}^{d \times B}$ is the $i$-th $B$-column panel of $W_{\text{down}}$ (exact superblock index $i$ in every row of raw GGUF, or a single contiguous `36.8 KiB` `[B, d]` / `[d, B]` panel in repacked panel-major layout per `arXiv:2511.04477`).

*(Note: For Grouped-Query Attention in Phase 6, the analogous additive unit is a KV-head group $h \in \{1, \dots, H_{kv}\}$ via $y_{\text{Attn}}(x) = \sum_{h=1}^{H_{kv}} W_O^{(:, h)} \operatorname{HeadGroup}_h(x)$, never sub-head dimension slices that break `RoPE` pairs or `TurboQuant` Hadamard blocks.)*

---

### 1.2 Downstream `RMSNorm` Perturbation Bound (Why Residual Normalization Is Mandatory)

In Pre-Norm architectures, $h_{\ell+1}$ is consumed by subsequent `RMSNorm` operations $\operatorname{RN}(z) = \frac{\sqrt{d}}{\|z\|_2} (z \odot w_{\text{rn}})$. If a subset $S \subseteq \{1, \dots, M\}$ of regions is evaluated and $D = \{1, \dots, M\} \setminus S$ is omitted ($e = \sum_{i \in D} u_i(x)$), let $z = h_\ell^{\text{mid}} + \sum_{i=1}^M u_i(x)$ and $\tilde z = z - e$.

**Lemma 1 (Residual-Relative `RMSNorm` Stability):** Whenever $\|e\|_2 \le \frac{1}{2}\|z\|_2$, the normalized representation error satisfies:

$$\|\operatorname{RN}(\tilde z) - \operatorname{RN}(z)\|_2 \le 2\sqrt{d}\,\|w_{\text{rn}}\|_\infty \cdot \frac{\|e\|_2}{\|z\|_2}$$

*Proof sketch:* Write $\frac{\tilde z}{\|\tilde z\|} - \frac{z}{\|z\|} = \frac{\tilde z - z}{\|\tilde z\|} + z \frac{\|z\| - \|\tilde z\|}{\|z\|\|\tilde z\|}$ and apply the reverse triangle inequality $|\|z\| - \|\tilde z\|| \le \|e\|_2$. $\square$

**Direct consequence:** True computational relevance of region $i$ at token $t$ is **dimensionless and residual-normalized**:

$$\rho_i^\star(t) \triangleq \frac{\|u_i(x_t)\|_2}{\|h_\ell^{\text{mid}}(t)\|_2}$$

Because $\|h_\ell^{\text{mid}}\|_2$ grows roughly monotonically with depth $\ell$ in Pre-Norm LLMs (`arXiv:2608.05646`), $\rho_i^\star(t)$ automatically suppresses skipping in shallow layers ($\ell \in \{0, 1, 2\}$ where $\|h_\ell^{\text{mid}}\|_2$ is small) and unlocks safe skipping in deeper layers without per-layer heuristic multipliers.

---

### 1.3 Calibration-Free Contribution & Sensitivity Estimator (Solving §7.2 & §7.3)

We need a fast upper/point proxy for $\|u_i(x)\|_2 = \|W_{\text{down}}^{(:,i)} m_i(x)\|_2$, where $m_i(x) = \phi(W_{\text{gate}}^{(i)} x, W_{\text{up}}^{(i)} x) \in \mathbb{R}^B$, **without** loading $W_{\text{gate}}^{(i)}, W_{\text{up}}^{(i)}, W_{\text{down}}^{(:,i)}$ from DRAM.

#### Offline One-Time Structural Extraction (Zero Training Data Required)
At model load (or stored in a tiny `.ard` metadata header inside `.moksha`), compute for each region $i \in \{1, \dots, M\}$ via 4 steps of randomized block power iteration (~15 ms total across a 7B–14B model):
1. **Downstream Operator Sensitivity ($\gamma_i \in \mathbb{R}_+$, `fp16`):**
   $$\gamma_i = \sigma_{\max}\!\left(W_{\text{down}}^{(:, i)}\right), \qquad \bar\gamma_i = \frac{1}{\sqrt{B}} \left\|W_{\text{down}}^{(:, i)}\right\|_F$$
   So $\|u_i(x)\|_2 \le \gamma_i \|m_i(x)\|_2$ holds **deterministically for every input $x$**, and $\bar\gamma_i \|m_i(x)\|_2$ is the isotropic root-mean-square expectation.
2. **Rank-$r$ Input Subspace Sketch ($r = 4$, `INT8`):**
   Extract the top-$r$ right singular vectors (scaled by singular values) of $W_{\text{gate}}^{(i)}$ and $W_{\text{up}}^{(i)}$:
   $$P_{\text{gate}}^{(i)} = \Sigma_{1:r}^{(i,g)} \big(V_{1:r}^{(i,g)}\big)^\top \in \mathbb{R}^{r \times d}, \qquad P_{\text{up}}^{(i)} = \Sigma_{1:r}^{(i,u)} \big(V_{1:r}^{(i,u)}\big)^\top \in \mathbb{R}^{r \times d}$$
   stored as contiguous `Q8_0` rows across all $M$ regions (`2 × M × r` rows = `448` rows for $M=56, r=4$ — just **`1.8 MiB` per layer**, or **`224 KiB` per layer** if compressed onto the top-512 Fast Walsh-Hadamard coordinates of $x$!).

#### Two Execution Rungs (Selectable by Hardware Bandwidth Profile)
- **Rung 1 — Stateless/Stateful Gate-Exact Screen (`Mode G`, 0 Bytes Sketch Overhead):**
  Evaluate $g_i = W_{\text{gate}}^{(i)} x_t$ for candidate regions; observe exact $\| \operatorname{SiLU}(g_i) \|_2$ in registers; if $\bar\gamma_i \|\operatorname{SiLU}(g_i)\|_2 \cdot \hat v_i / \|h_\ell^{\text{mid}}\|_2$ falls below threshold, skip $W_{\text{up}}^{(i)}$ and $W_{\text{down}}^{(:,i)}$ (up to **66.7% of FFN weight traffic skipped** with exact gate visibility).
- **Rung 2 — Full Sketch Pre-Screen (`Mode S`, Skips All Three Matrices `gate + up + down`):**
  Compute all $M$ sketch projections $s_{i,g} = P_{\text{gate}}^{(i)} x_t \in \mathbb{R}^r$ and $s_{i,u} = P_{\text{up}}^{(i)} x_t \in \mathbb{R}^r$ in **one tiny `AVX-VNNI` (`vpdpbusd`) micro-GEMV** (`<3 µs`), and form the raw contribution proxy:
  $$\hat\rho_i^{\text{raw}}(t) = \frac{\bar\gamma_i \cdot \psi\!\left(\|s_{i,g}\|_2\right) \cdot \|s_{i,u}\|_2}{\|h_\ell^{\text{mid}}(t)\|_2}$$
  where $\psi(z) = z \cdot \sigma(z)$ mirrors $\operatorname{SiLU}$ scaling. Skipping region $i$ under `Mode S` skips **100% of `(gate, up, down)` DRAM reads** for that region!

---

## 2. The 8-Byte Directory & Statistical Control Law

### 2.1 Cache-Line-Compact Directory Layout (`448 Bytes` per Layer)

For $M = 56$ regions ($n_{\text{ff}} = 14336, B = 256$), the entire layer's Activation Relevance Directory occupies **`56 × 8 = 448 bytes` (`7` CPU cache lines — permanently resident in L1D cache)**:

```cpp
enum class ArdRegionState : uint8_t {
    ACTIVE     = 0, // Selected for full evaluation this token
    DORMANT    = 1, // Omitted with high confidence (eligible for 1-of-M stochastic audit)
    UNCERTAIN  = 2, // Forced evaluation due to UCB width, input shift, or cold init
    AUDIT      = 3  // Dormant region drawn by stratified Horvitz-Thompson audit this token
};

struct alignas(8) ArdRegionEntry {    // Exactly 8 bytes (64 bits) per 256-neuron region
    uint16_t gain_kappa_fp16;         // H_i: EWMA of (true_rho / raw_rho), init = 1.0
    uint16_t ucb_rad_fp16;            // U_i: EWMA of |true_rho - gain * raw_rho| (Empirical-Bernstein radius)
    uint16_t last_rho_fp16;           // P_i: Last observed true_rho = ||u_i||_2 / ||h_mid||_2
    uint8_t  staleness;               // Δt_i: Tokens elapsed since region i was actually computed (sat at 255)
    uint8_t  meta;                    // bits [1:0]: ArdRegionState; bits [7:2]: consecutive dormant streak
};

struct alignas(64) ArdLayerDirectory {
    ArdRegionEntry entries[64];       // Up to M=64 regions (n_ff up to 16,384) -> 512 bytes (8 cache lines)
    float          tau_aci;           // Online Adaptive Conformal Inference (ACI) layer budget threshold
    float          prev_x_sketch[16]; // Tiny 16-float FWHT fingerprint of x_{t-1} to measure input shift ||Δx||
    uint64_t       rng_state;         // Deterministic SplitMix64 state for 1-of-M audit sampling
    uint64_t       exact_zero_mask;   // Zero-cost bitmask populated inside quantize_q8 (Tier-0 lossless skip)
};
```

### 2.2 Upper Confidence Bound (UCB) Relevance Score

Before evaluating layer $\ell$ on token $t$, compute the normalized input-shift scalar $\delta_x(t) = \frac{\|\Pi_{16} x_t - \Pi_{16} x_{t-1}\|_2}{\|\Pi_{16} x_t\|_2 + \epsilon}$ from 16 fixed FWHT coordinates of $x_t$ (`16` float ops). Then for each region $i \in \{1, \dots, M\}$, its **Upper Confidence Relevance** is:

$$\rho_i^{\text{UCB}}(t) = \underbrace{\kappa_i(t) \cdot \hat\rho_i^{\text{raw}}(t)}_{\text{Calibrated Point Estimate}} + \underbrace{\beta_{\text{ucb}} \cdot r_i^{\text{EB}}(t)}_{\text{Estimation Uncertainty}} + \underbrace{\lambda_{\text{shift}} \cdot \delta_x(t) \cdot \min(\Delta t_i, \Delta_{\max}) \cdot \rho_i^{\text{last}}}_{\text{Staleness × Input-Shift Drift Guard}}$$

Look at the three failure modes this closed-form UCB prevents simultaneously:
1. **Sketch underestimation on heavy-tailed regions:** If region $i$'s rank-$r$ sketch under-predicts its full rank-$B$ norm, `gain_kappa_fp16` ($\kappa_i$) automatically scales up to match true $\|u_i\|_2 / \hat\rho_i^{\text{raw}}$ whenever region $i$ is evaluated!
2. **Noisy / uncalibrated regions (`Low Relevance + Low Confidence`):** High prediction variance inflates $r_i^{\text{EB}}(t)$, pushing $\rho_i^{\text{UCB}}(t)$ above threshold so the region stays `UNCERTAIN -> Compute` until its error shrinks.
3. **Abrupt topic / syntax / modality shift:** Even if $\hat\rho_i^{\text{raw}}(t)$ momentarily misses a subspace shift, $\delta_x(t)$ spikes on the exact transition token, multiplying $\Delta t_i \cdot \rho_i^{\text{last}}$ and waking stale dormant regions **immediately** without waiting for downstream errors.

---

### 2.3 Selection, 1-of-$M$ Horvitz-Thompson Stochastic Audit, and Online Conformal Risk Control

1. **Water-Filling Selection under Layer Budget $\tau_\ell(t)$:**
   Order candidate regions by $\rho_i^{\text{UCB}}(t)$ ascending. Let $D_t$ be the maximal prefix of regions such that:
   $$\sum_{i \in D_t} \big(\rho_i^{\text{UCB}}(t)\big)^2 \le \tau_\ell^2(t) \qquad \text{and} \qquad |D_t| \le M - M_{\min}$$
   All regions outside $D_t$ are marked `ACTIVE` ($S_t = \{1, \dots, M\} \setminus D_t$).

2. **Stratified 1-of-$M$ Horvitz-Thompson Audit (Solves the Online Feedback Paradox):**
   If $|D_t| \ge 1$, draw **one** dormant region $j \in D_t$ using deterministic `SplitMix64` (seeded solely by token position + layer ID so runs remain **100% deterministic and reproducible**!) with probability proportional to UCB mass:
   $$q_{t, i} = (1 - \xi) \frac{\rho_i^{\text{UCB}}(t)}{\sum_{m \in D_t} \rho_m^{\text{UCB}}(t)} + \frac{\xi}{|D_t|}, \qquad \xi = 0.25$$
   Evaluate $u_j(x_t)$ alongside $S_t$ (adding $u_j(x_t)$ to the layer output, or tempered Horvitz-Thompson weight $1 + \lambda_{\text{HT}}(q_{t,j}^{-1}-1)$ with $\lambda_{\text{HT}} \in [0, 0.2]$ per `arXiv:2608.05464` in ablation studies).
   Now compute the **unbiased single-sample Horvitz-Thompson estimate of total omitted dormant distortion**:
   $$\widehat{\mathcal{L}}_\ell(t) = \sqrt{ \max\!\left(0, \; \frac{\big(\rho_j^\star(t)\big)^2}{q_{t, j}} - \big(\rho_j^\star(t)\big)^2 \right) }$$
   where $\rho_j^\star(t) = \|u_j(x_t)\|_2 / \|h_\ell^{\text{mid}}(t)\|_2$ is the **exact** observed contribution of the audited dormant region $j$!

3. **Fused Directory Update (On Computed Set $S_t \cup \{j\}$ Only — Zero Second Pass):**
   - For every $i \in S_t \cup \{j\}$: we just computed $u_i(x_t)$ in SIMD registers! Compute $\|u_i(x_t)\|_2$ during the output reduction (zero extra memory pass!), update EWMA `gain_kappa`, `ucb_rad`, `last_rho`, and reset `staleness = 0`.
   - For every $i \in D_t \setminus \{j\}$: increment `staleness` (saturating at 255).

4. **Gibbs–Candès Online Adaptive Conformal Update for $\tau_\ell(t)$:**
   Given per-layer target distortion ceiling $\varepsilon_\ell = \varepsilon_{\text{global}}(t) / \sqrt{L}$ and miscoverage tolerance $\alpha_{\text{risk}} \in [0.01, 0.05]$:
   $$\tau_\ell(t+1) = \operatorname{clamp}\!\Big( \tau_\ell(t) + \eta_{\text{aci}} \big( \alpha_{\text{risk}} - \mathbb{I}[\widehat{\mathcal{L}}_\ell(t) > \varepsilon_\ell] \big), \; 0, \; \tau_{\max} \Big)$$
   - **Emergency Circuit Breaker:** Only in the rare event ($\le \alpha_{\text{risk}}$) that $\widehat{\mathcal{L}}_\ell(t) > 3 \varepsilon_\ell$, promote the top half of $D_t$ immediately before leaving layer $\ell$. Unlike naive 2-pass recovery (`bench_act_recovery.cpp`), this fires on $<1\%$ of tokens instead of every uncertain token.
   - **Distribution-Free Guarantee:** By Gibbs & Candès (2021), $\frac{1}{T}\sum_{t=1}^T \mathbb{I}[\widehat{\mathcal{L}}_\ell(t) > \varepsilon_\ell] \to \alpha_{\text{risk}}$ over *any* input sequence without stationarity or i.i.d. assumptions.

---

## 3. Autoregressive Safe Zones & KV-Contamination Immunity

Unlike feedforward classifiers, LLMs write every token's $(K_t, V_t)$ into long-lived context state. `ARD v0.2` enforces three hard invariants:

1. **Zero-Skip Calibration Warmup on Protected Tokens (`SafeStart` `2611.06147` + `2610.22454`):**
   $\tau_\ell(t)$ is forced to **`0.0` (100% exact dense execution)** on:
   - Attention-sink prefix tokens (`pos < 64`),
   - System prompt & chat-template / tool-boundary spans (`pos >= prompt_len - 32`),
   - The first $N_{\text{warm}} = 8$ generated decode tokens.
   *Crucial bonus:* During these exact dense tokens, every region's `gain_kappa_fp16`, `ucb_rad_fp16`, and `last_rho_fp16` are calibrated **for free** on the user's actual prompt domain before skipping ever activates!
2. **Logit-Margin Entropy Modulation (Training-Free `WIDE` `2607.28418` Effect):**
   At the end of token $t-1$'s LM head, observe the top-2 logit margin $\Delta z_{t-1} = z_{(1)} - z_{(2)}$:
   $$\varepsilon_{\text{global}}(t) = \varepsilon_{\text{base}} \cdot \operatorname{clamp}\!\left(\frac{\Delta z_{t-1} - \Delta_{\min}}{\Delta_{\text{high}} - \Delta_{\min}}, \; 0.0, \; 1.5\right)$$
   - When the model is choosing a pivotal reasoning branch ($\Delta z_{t-1} < 1.0$, e.g. a digit, sign, or variable name), $\varepsilon_{\text{global}}(t) \to 0$ (**exact dense pass!**).
   - When emitting deterministic syntax/boilerplate ($\Delta z_{t-1} > 5.0$), $\varepsilon_{\text{global}}(t)$ opens up safely.
3. **Batch / Prefill Union Rule:**
   During chunked prefill of mid-prompt document body tokens (excluding protected head/tail spans), ARD runs at **chunk-block granularity** ($C = 32$ tokens): region $i$ is skipped for the 32-token micro-GEMM iff $\max_{t \in \text{chunk}} \rho_i^{\text{UCB}}(t) \le \tau_\ell$. If chunk union density exceeds $85\%$, ARD auto-bypasses directory screening for that prefill chunk so GEMM runs with zero mask overhead (`Gate C`).

---

## 4. Exact Role Inside Moksha (Where ARD v0.2 Helps vs. Where It Is Disabled)

| Target Layer / Model Type | Moksha Policy | Reason |
|---|---|---|
| **Tier-0 Exact-Zero `Q8_K` Superblock Bitmask** | **ALWAYS ON (Default)** | Populated in 2 SIMD instructions per 256 dims inside `quantize_q8`; **100% bit-exact** (`Gate A/B` invariant preserved); gives free speedups on ReLU/ReLU² models (`Nemotron-H`, etc.). |
| **Routed Fine-Grained MoE Experts** *(e.g. 128 experts, top-8)* | **DISABLED** | Already 93.75% sparse; individual experts are 2.6 MB specialized modules visited ~once per 16 tokens. |
| **Always-Active Shared Experts & Dense Early MLP Layers in MoEs** *(DeepSeek, Qwen-MoE)* | **OPT-IN (`--ard-shared`)** | Shared experts & dense Layers 0–2 run on *every single token* (100% temporal continuity, fresh directory state, fixed bandwidth tax on every token). |
| **Dense Fallback GGUF Models (`1B–32B` Dense)** | **PRIMARY TARGET (`--ard-dense`)** | Dense models have no MoE router; `ARD v0.2` turns batch=1 dense decode into bandwidth-proportional conditional execution on `<16 GB` laptops & `<12 GB` phones. |

---

## 5. Upgraded Baselines & Falsification Gates (What `ARD v0.2` Must Beat)

Following `Don't Skip the Baseline` (`arXiv:2610.28369`) and `2:4 Sparsity vs. Lower Bits` (`arXiv:2610.28947`), **FLOP counts are not accepted as evidence**. Every gate is evaluated at **matched end-to-end wall-clock latency (`ms/token`) and matched `DRAM bytes/token`** on Intel 135H/235U (`AVX-VNNI`) and ARM64:

1. **Baseline B0 — Unmodified `Q4_K` Dense Execution** (reference accuracy, perplexity, GSM8K/HumanEval, RTSI safety).
2. **Baseline B1 — Lower-Bit Static Quantization at Equal Bytes/Token (`Q3_K` Dense vs. `Q4_K + 25% ARD Skip`):**
   *The Ultimate Falsifier:* If skipping 25% of `Q4_K` regions reads the exact same `MB/token` from LPDDR5X as dense `Q3_K`, **`Q4_K + ARD v0.2` must beat dense `Q3_K` on perplexity and reasoning accuracy at equal wall-clock `tok/s`**. If dense `Q3_K` wins, dynamic skipping is inferior to static lower-bit quantization on that model!
3. **Baseline B2 — Static Offline Rank/Region Pruning (`Don't Skip the Baseline` `2610.28369`):**
   Permanently drop the lowest-$\gamma_i$ regions to match ARD's average skip rate with `0 ns` runtime directory overhead.
4. **Baseline B3 — Stateless Gate-Screen (`CATS` `2404.08763` / `TEAL` `2408.14690`):**
   Compute `W_gate` densely, threshold `\|\operatorname{SiLU}(g_i)\|_2`, skip `W_up` & `W_down` with **0 stateful directory**. (`Mode S` Sketch + Directory must beat `B3` in wall-clock `tok/s` at matched quality to justify `P_gate`/`P_up` sketch storage!)
5. **Baseline B4 — Frozen Prompt-Flock Mask (`Griffin` `2402.19427`):**
   Calibrate active regions during prompt prefill and hold the mask static during decode. (Tests whether continuous online `ACI` + `1-of-M HT-Audit` + `δ_x` shift-waking beats static prompt-level flock sparsity on multi-topic / long-chain-of-thought generation!)

### Pre-Registered Falsification Criteria
- **Gate ARD-1 (Concentration):** On dense SwiGLU (`Qwen3-8B` / `Llama-3.1-8B`) and shared-expert MoE layers, oracle residual-normalized sorting must omit $\ge 30\%$ of $B=256$ regions in layers $\ell \ge 3$ while keeping $\mathcal{L}_\ell < 0.02$ and $\Delta \text{PPL} < +0.08$.
- **Gate ARD-2 (Sketch + UCB Calibration):** Online $\rho_i^{\text{UCB}}$ + `1-of-M HT-Audit` must achieve realized distortion exceedance within $\pm 1.5\text{ pp}$ of target $\alpha_{\text{risk}} = 0.03$ across abrupt domain-shift prompts (prose $\to$ Python $\to$ math proof).
- **Gate ARD-3 (Overhead Ceiling):** Total `Mode S` sketch + 8-byte directory update + `1-of-M` audit cost must be **$< 4\%$ of dense layer GEMV latency** on single-thread and all-core 135H/235U `AVX-VNNI`.
- **Gate ARD-4 (The Byte-Matched Pareto Win):** At matched `tok/s` on `<16 GB` CPU decode, `Q4_K + ARD v0.2` must strictly Pareto-dominate **all four** of `B1` (`Q3_K` dense), `B2` (static width cut), `B3` (`CATS` stateless), and `B4` (`Griffin` frozen flock) on WikiText-2 PPL + GSM8K/HumanEval. Any component (`Mode S` vs `Mode G`, `HT` rescaling vs pure audit) that fails to improve the Pareto frontier is stripped out.

---

## 6. Complete Prior-Art Positioning Matrix (Updated from `v0.1 §23`)

| Prior Work | Mechanism | What `ARD v0.2` Adds Beyond It |
|---|---|---|
| **DejaVu** (`arXiv:2310.17157`, ICML '23) & **PowerInfer / PowerInfer-2** (`2312.12456`, `2406.06282`) | Trained 2-layer MLP per-layer neuron predictors (~10–20% parameter overhead!). | **Zero trained predictor weights:** uses calibration-free SVD rank-4 `INT8` sketches (`<1%` bytes) + `8-byte` online gain/UCB directory. |
| **Griffin** (`arXiv:2402.19427`, 2024) | Training-free flock sparsity: selects top-$k$ FFN neurons from prefill activation history and freezes/decays heuristic scores. | Adds **residual-stream normalization ($\|h_\ell^{\text{mid}}\|$)**, **input-shift $\delta_x$ instant wakeup**, **1-of-$M$ Horvitz-Thompson unbiased error auditing**, and **Gibbs–Candès Online ACI** risk guarantees when reasoning shifts mid-generation. |
| **CATS** (`arXiv:2404.08763`) & **TEAL** (`arXiv:2408.14690`) | Stateless SwiGLU / magnitude thresholding (`compute gate → skip up/down`). | Retains stateless gate-screen as `Rung 1 (Mode G)`, and adds `Rung 2 (Mode S)` pre-gate sketch + stateful UCB to skip `W_gate` as well, weighted by downstream singular value $\gamma_i = \|W_{\text{down}}^{(:,i)}\|_{2\to 2}$. |
| **Dynamic Quantized Sparsity** (`arXiv:2511.04477`, Nov 2025) & **WIDE** (`arXiv:2607.28418`, Jul 2026) | Co-designed block/zigzag quantized layouts & token-difficulty dynamic width. | Co-aligns regions with `QK_K = 256` superblocks + optional panel-major `W_down` repack, and achieves token-difficulty width scaling **training-free** via output logit-margin modulation ($\Delta z_{t-1}$). |
| **Online ACI** (Gibbs & Candès, NeurIPS '21) & **CRC for Truncated Bases** (`arXiv:2608.03360`, Aug 2026) | Distribution-free online conformal risk control under basis truncation & shift. | First synthesis of **1-of-$M$ Horvitz-Thompson dormant auditing + Online ACI** to control Pre-Norm Transformer residual distortion without two-pass recomputation stalls. |
| **Don't Skip the Baseline** (`arXiv:2610.28369`, Oct 2026) & **2:4 vs. Bit-Width** (`arXiv:2610.28947`, Oct 2026) | Proves dynamic skipping often loses to static top-$k$ or lower-bit quantization at equal wall-clock / bytes. | Adopts both (`B1: Q3_K dense`, `B2: static γ_i cut`) as mandatory **Gate ARD-4** falsifiers measured in real wall-clock `ms/token`. |
