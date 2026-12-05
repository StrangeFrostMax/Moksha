# MOKSHA — Engineering Approach, Merits, Roofline Math & Honest Limitations

This document provides a candid, physics-grounded analysis of **how Moksha works**, **why each architectural decision was chosen** (including the C++20 vs. Rust decision), **exact memory/bandwidth merits** on `<16 GB` Intel 135H/235U laptops and `<12 GB` phones, and **the hard physical and algorithmic limitations** no software can hand-wave away.

---

## 1. The Engineering Approach

### 1.1 Language & Systems Stack Decision: Why "Orthodox C++20" Beats Rust (and Modern Bloated C++) Here

We evaluated **C++20** vs. **Rust** strictly against Moksha's constraints (zero Python, zero external engine dependencies, demoscene-grade SIMD + DMA control, Windows + Linux + Android cross-compilation, Intel 135H/235U AVX-VNNI + ARM64 NEON/I8MM):

| Criterion | Orthodox C++20 (`-fno-exceptions -fno-rtti`) | Rust (`edition 2021`, `no_std`-style core) | Verdict |
|---|---|---|---|
| **AVX-VNNI (`vpdpbusd`) & ARM `i8mm`/`vtbl` Intrinsics** | First-class, stable for years in GCC, Clang, MSVC, and Android NDK (`<immintrin.h>`, `<arm_neon.h>`). | `avxvnni` target-feature intrinsics and ARM `i8mm` required nightly/recent stabilization workarounds; verbose `unsafe` blocks per lane op. | **C++20 wins** |
| **`constexpr` Microkernel Specialization** | `template <QuantType Q, int Rows, bool StreamNTA, bool HasVNNI>` generates exact, branch-free unrolled register blocks with zero macro soup. | Const generics exist, but trait specialization over SIMD vector widths + inline asm is significantly clumsier. | **C++20 wins** |
| **Raw DMA Arena + Lock-Free Slot Ring + Vulkan Host Import** | Direct pointer arithmetic over `4096B`-aligned `mmap` / `VirtualAlloc2` / `io_uring` SQE/CQE rings with C++20 `std::atomic_ref`. | 90%+ of `ec_store`, `io_uring` ring buffers, GGUF zero-copy views, and Vulkan host pointers must be wrapped in `unsafe` raw-pointer blocks anyway, fighting Strict Provenance rules without gaining safe-Rust guarantees on the hot path. | **C++20 wins** |
| **Zero-Dependency Cross-Build (Win / Linux / Android)** | Compiles with any stock `g++` / `clang++` / `cl.exe` / Android NDK in <3 seconds; zero Cargo crate graph; stripped binary **<400 KB**. | Pulls `libc`/`windows-sys`/`ash`/`io-uring` crates unless hand-rolling FFI from scratch; heavier toolchain bootstrap on minimal sandboxes. | **C++20 wins** |
| **Memory & Thread Safety Guardrails** | Enforced via zero post-init heap allocation **in the engine** (`malloc` banned in `src/` after `moksha_open`; `src/server/` is exempt and disclosed in `SERVER.md` §1), `-fsanitize=address,undefined,thread` CI gates, and runtime `-DMOKSHA_DEBUG` invariant checks (`INV-1..INV-10`). | Compile-time borrow checking for high-level control code. | **Rust better for high-level glue; C++20 equal once arena-only rule is enforced** |

**Decision:** **Orthodox C++20** (C-style flat data structures + `constexpr` templates + `std::atomic` + SIMD intrinsics, compiled with `-fno-exceptions -fno-rtti -Wall -Wextra -Werror`, zero third-party libraries, and a clean pure-C public header `include/moksha.h` for trivial Android JNI / Win32 / CLI integration).

---

### 1.2 Five Core Pillars of the Approach

1. **Dual-Regime Zero-Double-Buffering Expert Streaming ("Compute Where the Bytes Live"):**
   Copying a `2.6 MiB` expert into a user-space `WARM` slot to multiply an `8 KiB` vector burns 2×–3× DRAM bandwidth, and pairing `mmap` with a user-space cache duplicates pages in RAM. Moksha dynamically picks between:
   - **Regime A (Zero-Copy Mapped + `STRATA_IO_PREFETCH` Lookahead-2, when `expert_pool <= 1.35 * free_ram`):** Zero user-space copy pool; 100% of free RAM holds unique experts; quantized `AVX-VNNI`/`NEON` kernels compute directly in-place on mapped pages warmed by 8 async `MADV_WILLNEED` threads.
   - **Regime B (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING` + `QD=24–48` Batched `io_uring`/`IoRing` into `HOT+STAGE` `P`-Arena, when `expert_pool > 1.35 * free_ram`):** Zero OS page-cache footprint; coalesces scattered `(gate, up, down)` reads across 2 lookahead layers at high queue depth (`2.5–4.5 GB/s` vs `~590 MiB/s` at `QD=1`), governed by LFU-with-aging (`Kraken-x`) and frozen prefill voting.
2. **Decouple Routing Mathematics (`L`) from Storage Timing (`P`):**
   Most "fast MoE offload" prototypes cheat accidentally or deliberately by skipping experts that haven't arrived from SSD yet — making output quality degrade unpredictably whenever background disk activity occurs. Moksha enforces **Prefetch-Steered Routing (`PSR`, 2610.34721)**: `L` is 100% deterministic and I/O-blind; `P` only controls *when* bytes arrive. A run with 25% RAM budget produces **bit-for-bit identical tokens and logits** to a run with 100% RAM budget (`Gate B`).
3. **Split Prefill and Decode + Amortize Expert Reads with `MTP` & Suffix Lookup (`Strata` + `PDScope`):**
   - **Prefill = Layer-Major Expert Sweep:** Group all prompt tokens by expert at Layer $\ell$, load each active expert from SSD *at most once for the whole prompt*, and execute batched AVX-VNNI / UMA Vulkan GEMMs.
   - **Decode = Flat `(expert, 64-row_tile)` SIMD Dispatch + `MTP` / Prompt-Lookup Amortization:** Flatten all `top_k` expert row blocks into one lock-free work queue across all physical P+E cores (eliminating per-expert stragglers and `unordered_map` locks via a 12 KiB L1-resident `uint16_t` slot array), bypass L3 cache on cold misses (`_mm256_stream_load_si256`), and verify 3–5 draft tokens per pass (`MTP` head + context suffix lookup) for a **1.6×–2.2× tok/s multiplier**.
4. **Compute Directly on Compressed Nibble/Bit Representations Without AVX-512:**
   Exploit **256-bit AVX-VNNI (`vpdpbusd`)** + **`vpshufb` register LUTs** on Intel 135H/235U and **NEON `sdot`/`udot` + `i8mm` (`smmla`) + `vtbl` LUTs** on ARM64. Weights stay compressed all the way into SIMD registers; `gate` + `up` + `SwiGLU` fuse into one L1D-resident pass.
5. **SIMD-Vectorized `TurboQuant` (`turbo3`) + `Roto4` (`roto4` / `roto3`) KV Compression (Evolved from `Kraken-x`):**
   Applies deterministic seeded sign-flips + orthogonal Fast Walsh-Hadamard rotation (`<q, k> = <Rq, Rk>`, zero key/value unrotation during attention!) with **Gaussian $N(0,1)$ Lloyd-Max codebooks and block-RMS $\sigma$ scaling** (`3.56×` at 4-bit `roto4`, `4.57×` at 3-bit `roto3`, `5.12×` at `turbo3`), decoded in **1 `vpshufb` + 1 `vpdpbusd` cycle per 32 dims** — freeing **2.5–5.0 GB of RAM** at 16K–64K context straight into resident MoE expert slots!

---

## 2. Concrete Merits & Hardware Roofline Math

### 2.1 Usable Memory Envelopes & The `TurboQuant` / `Roto4` Expert-Residency Dividend
- **16 GB Laptop (Intel 135H / 235U, Windows 11 or Linux):** ~11.8 GB usable arena; LPDDR5/5X ~85–110 GB/s; PCIe Gen4 NVMe ~3.5–5.0 GB/s sequential, ~2.5–4.2 GB/s at `QD=32` coalesced reads (or `4.5+ GB/s` with `moksha repack`).
  - *32K Context KV Savings (`Qwen3-30B-A3B`):* `FP16` KV = **3.15 GB** → `roto4` (`3.56×`) = **0.88 GB** / `turbo3` (`5.12×`) = **0.61 GB** → **frees +2.54 GB of RAM (~980 extra resident experts!!)**.
- **12 GB Android Phone:** ~6.8 GB usable arena; LPDDR5/5X ~50–75 GB/s; UFS 4.0 ~2.8–4.0 GB/s sequential, ~1.5–2.6 GB/s at `QD=16–32`.
- **8 GB Android Phone ("<12 GB" lower bound):** ~3.3 GB usable arena.

### 2.2 Model-by-Model Roofline & Expected Throughput (Dual-Regime + `Turbo3/Roto4` KV; `[+MTP / Lookup]` in Brackets)

| Model Class | Total / Active Params | Q4 (Q3) File / Backbone / Expert Pool | **16 GB Laptop** (135H / 235U, ~11.8 GB free) | **12 GB Phone** (UFS 4.0, ~6.8 GB free) | **8 GB Phone** (UFS 3.1/4.0, ~3.3 GB free) |
|---|---|---|---|---|---|
| **OLMoE-1B-7B** *(64 exp, top-8)* | 7B / 1.3B | 4.2 GB / 0.65 GB / 3.55 GB *(~3.5 MB/exp)* | **100% Zero-Copy** → **105–145 tok/s** `[170–220 w/ Lookup]` | **100% Zero-Copy** → **65–95 tok/s** `[105–145]` | **72% Residency** → **28–42 tok/s** `[45–65]` |
| **Mellum2.1-12B / Moonlight-16B** *(64 exp, top-8)* | 12–16B / 2.5–3B | 7.4–9.2 GB / 1.2 GB / 6.2–8.0 GB *(~3.4 MB/exp)* | **100% Zero-Copy** → **65–90 tok/s** `[105–150 w/ MTP/Lookup]` | **80–92% Residency** (`turbo3` KV) → **28–45 tok/s** `[45–70]` | **30–42% Residency** (Q3) → **12–22 tok/s** |
| **Qwen3-30B-A3B** *(128 exp, top-8)* | 30.5B / 3.3B | 17.5 GB Q4 (12.8 GB Q3) / 1.6 GB / 15.9 GB *(~2.6 MB/exp)* | **Regime A Zero-Copy Q3 (92% res): 45–68 tok/s** `[75–110 w/ MTP]`; **Q4 (62% res, QD32): 30–48 tok/s** `[50–80]` | **Q3 (52% res, QD32): 16–26 tok/s** `[26–42]`; **Q4: 11–19 tok/s** | **Q2/Q3 (`QD=16`)** → **5–10 tok/s** |
| **Qwen3-Next / Strata-Class Hybrid** *(3:1 GDN + Sparse Attn, 3B active)* | 35–80B / 3B | 18–38 GB Q3/Q4 *(KV ~3.5 KB/tok w/ `roto4`!)* | **35B Zero-Copy/Warm: 55–80 tok/s** `[95–135 w/ MTP]`; **80B Paged QD32: 18–30 tok/s** `[30–50]` | **35B Q3: 18–30 tok/s** `[30–48]`; **80B Q2/Q3: 7–13 tok/s** | **35B Q2/Q3** → **6–12 tok/s** |
| **Qwen 3.5-27B / Gemma 3-27B Dense** *(64L, `n_ff=17408`)* | 27B / 27B | 15.3 GB Q4_K / 3.8 GB Backbone / 11.5 GB FFN *(6.2 GB `Plane-0`)* | **Split-Plane (`100% P0` in RAM + `B=16` Tree P1 Verify): 6.5–7.5 tok/s `Gate B` exact** `[11–14 tok/s w/ ARD]` | **Anchor + Damped `(Q_l,P_l)` Secant + `B=12` Tree: 2.5–3.2 tok/s exact** `[6–8 tok/s w/ ARD/Adaptive]` | **Q3/P0 Anchor + Tree** → **1.6–2.4 tok/s** `[4–5 tok/s Adaptive]` |
| **Mixtral-8x7B** *(Legacy Coarse: 8 exp, top-2)* | 46.7B / 12.9B | 26.4 GB Q4 / 1.8 GB / 24.6 GB *(~96 MB/exp!)* | **Q3/Q4 QD32 Striped DMA** → **10–18 tok/s** `[16–28]` | **18% Residency** → **3–6 tok/s** | **Use fine-grained 16B–35B MoE instead** |

### 2.3 Summary of Key Merits Over Existing Engines
1. **Runs 30B-Parameter MoE Smoothly on <16 GB Laptops & 12 GB Phones** where `mmap`-based engines trigger OS swap storms, `lmkd` process kills, or multi-second stalls.
2. **Eliminates the Multi-Turn Agent Prefill Cliff (`Ostinato` bug):** Layer-Major Expert Sweep guarantees every needed expert is read from disk **at most once per prompt** regardless of whether the prompt is 64 tokens or 16,384 tokens — speeding up disk-offloaded prefill TTFT by **4×–12×**.
3. **Zero Silent Quality Corruption:** Because `L` and `P` are strictly separated (`PSR`) and expert reductions follow canonical ascending `expert_id` order (`2607.28097`), disk pressure **never** silently alters reasoning quality or causes non-reproducible bugs.
4. **Full Exploitation of Non-AVX-512 Consumer Silicon:** Unlocks 256-bit `AVX-VNNI` (`vpdpbusd`) across **both P-cores and Skymont/Crestmont E-cores** on Intel 135H/235U, paired with `vpshufb` LUT shuffles, NTA cache-bypass streaming, and zero-copy UMA Vulkan — squeezing near-roofline bandwidth without server-class AVX-512 or AMX.
5. **Zero Bloat, Instant Startup, Mobile Flash Safety:** Sub-400 KB native C++20 binary, zero Python/framework overhead, sequential bulk-read startup in <400 ms (`Strata`), and zero SSD/UFS write-wear during inference.

---

## 3. Honest Physical, Microarchitectural & Algorithmic Limitations

Per `ENGINE_MASTER_SPEC.md` (`D1–D11`), every engineering claim must state its exact failure boundaries and negative results from the literature:

1. **The Cold-Miss Storage Bandwidth Wall (Hard Physics):**
   When RAM holds <20% of a massive model's expert pool and routing exhibits high entropy (e.g., rapid topic switching or multilingual code-mixing), physical misses exceed what compute latency can hide. If a model requires reading $B_{\text{miss}} = 500\text{ MB}$ of uncached experts per token from a 2.5 GB/s SSD, **no CPU kernel optimization on earth can exceed $2500 / 500 = 5.0\text{ tok/s}$** (`MoE-Lens` 2504.09345). Giant active-parameter models like DeepSeek-V3 (671B total / **37B active** ≈ 11+ GB active per token even at Q2) are physically capped below ~0.4 tok/s on a 16 GB laptop and cannot fit their pinned dense/MLA backbone on a <12 GB phone.
2. **NVMe & Mobile UFS Thermal Throttling Under Sustained Streaming:**
   Consumer M.2 Gen4 DRAM-less QLC/TLC SSDs in thin 135H/235U ultrabooks and UFS 3.1/4.0 chips inside fanless phones thermally throttle after 45–120 seconds of continuous multi-GB/s reads, dropping throughput by 40–70%.
   - *Mitigation:* Maximize `HOT` slot residency, avoid redundant reads via `STAGE` deduplication (`PF-3`), and support optional `.moksha.bp` 2-bit MSB emergency cold reads (`PagedMoE` / `DuoRate`) to halve SSD read volume during thermal throttling.
3. **Battery & Energy Cost of Flash Streaming (`2508.06978`):**
   *SSD Offloading Considered Harmful in Energy Efficiency* (`2508.06978`) proves that reading a bit from NAND flash consumes **10×–50× more picojoules** than reading from LPDDR5X. SSD streaming is strictly a **capacity enabler**, not a battery saver. On battery-powered phones/laptops, a 100%-RAM-resident 12B–16B MoE uses dramatically less battery per token than a disk-streamed 30B MoE. Moksha logs `ssd_bytes_per_token` in every run so this trade-off is transparent.
4. **No AVX-512 / No Intel AMX Throughput Ceiling on Compute-Bound Prefill:**
   Because Intel 135H and 235U lack 512-bit ZMM registers and AMX tile matrices, pure CPU prefill GEMM throughput is ~2.2×–4× lower than an AVX-512 Zen 4/5 desktop or Xeon AMX server.
   - *Decode impact:* **Near zero** (~0–8%), because batch=1 decode is bottlenecked by LPDDR5X (~90 GB/s) and NVMe bandwidth, which 256-bit `AVX-VNNI` (`vpdpbusd`)across P+E cores already saturates!
   - *Prefill impact:* Noticeable on long prompts (>2K tokens) in CPU-only mode. *Mitigation:* Offload Layer-Major Prefill GEMMs zero-copy to the integrated **Intel Arc Xe-LPG / Xe-LPG+ GPU via Vulkan 1.3**.
5. **Batch > 1 Expert Densification (`Lynx`, `2411.08982`):**
   In an MoE with 64 experts and top-8 routing, 1 token activates 12.5% of experts; a concurrent batch of 16 independent user requests activates $1 - (1 - 0.125)^{16} \approx \mathbf{88\%}$ of **all experts in the model**, completely destroying MoE sparsity and disk-caching! Moksha is unapologetically engineered for **single-user local inference (decode batch = 1, single-session prefill)**, not multi-tenant cloud serving.
6. **Shallow-Layer Router Prediction Limits (`Fate` / `SPICE`):**
   Adjacent-layer gate reuse (`Fate` 2502.12224) achieves >92% hit rate on middle/deep layers, **but Layer 0 has no previous layer**, and Layers 1–2 exhibit larger residual rotations.
   - *Mitigation:* Pin **100% of Layer 0 (and Layer 1 when RAM permits) experts permanently in `HOT` RAM**! For a 64-expert fine-grained MoE like Qwen3-30B-A3B or Mellum2.1, pinning *all* experts of Layer 0 costs only `64 × 3 MB ≈ 192 MB` (<2% of laptop RAM!), eliminating the Layer-0 cold-start stall completely!
7. **Routing Bias (`beta > 0`) vs. Model Fidelity & Safety (`SafeStart`, `RTSI`):**
   Setting `beta > 0` in `PSR` steers borderline router choices toward `L`-cached experts, boosting physical hit rate by +8–15 pp, **but** excessive `beta` degrades perplexity and can weaken safety refusal behavior (`SafeStart` 2611.06147, `RTSI` 2606.10154).
   - *Mitigation:* Default `beta = 0.0f` (100% exact unmodified model fidelity). Non-zero `beta` requires passing Gate C perplexity bounds and Gate S refusal stability, and is automatically forced to `0.0f` on instruction/chat-template boundary tokens and the first 8 generated tokens.
8. **Coarse-Expert Models (e.g., Mixtral-8x7B) vs. Fine-Grained MoEs:**
   Models with huge monolithic experts (~96 MB/expert, 25% active per layer) leave very little compute time per byte read to hide a cold miss. Moksha supports both, but delivers its largest speedups (3×–6×) on modern **fine-grained MoEs** (Qwen3-MoE, DeepSeek-MoE, OLMoE, Mellum2.1, Moonlight, Granite-MoE, Dots.llm1).
9. **Android `lmkd` Background Eviction & OS File-Cache Double Buffering:**
   On <12 GB phones, if buffered file reads are used, the Linux kernel caches those pages in OS page cache *in addition* to Moksha's `P`-arena — doubling RAM usage and triggering Android's Low Memory Killer (`lmkd`).
   - *Mitigation:* Use `O_DIRECT` (where filesystem alignment permits, e.g., ext4/f2fs 4096B aligned extents) or immediate `posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)` after DMA completion into `P` so OS page-cache footprint stays ~0 MB, plus `mzCache` (`2609.01338`) dynamic `P`-arena shrinking under memory pressure.
10. **Windows WDDM / File I/O Quirks:**
    Windows `FILE_FLAG_NO_BUFFERING` requires file offsets, read lengths, and buffer addresses to be exact multiples of the physical disk sector size (4096 bytes), and Windows `CreateIoRing` requires Windows 11 22H2+.
    - *Mitigation:* `ec_index` pads/aligns all physical read extents to 4096B sector boundaries (stripping sub-page header offsets in zero-copy region views), and the Windows PAL automatically falls back from `IoRing` to Overlapped IOCP (`ReadFileScatter`) on Windows 10.
11. **Divergent Speculative Scaling Laws Between Dense and Disk-Paged MoE (`2610.34440`, `SpecFit`, `DENSE_STREAMING_SPEC.md` §3.2):**
    On **Dense** models, NVMe FFN bytes are independent of verification batch size (`Bytes_NVMe(16) == Bytes_NVMe(1)`), so expanding a `B = 16` token tree inside the CPU compute bubble is a free `6–10×` throughput multiplier. On **Paged MoE**, dead sibling branches expand the union of distinct cold experts per layer and *increase* NVMe traffic.
    - *Mitigation:* Moksha v3.1 bifurcates verification geometry (`B <= 16` tree for Dense vs `SpecFit` `cold_dma_bytes / accepted_tokens` EWMA chain `B = 1..6` for Paged MoE) and routes MoE `RAM-Spine` drafts strictly over `LogicalCache L` (`INV-2` compliant, `0` draft SSD reads, `0-byte` `Gate B` parity at all $T \ge 0$).
12. **Sub-2-Bit / Extreme Quantization Reasoning Cliff (`2607.12856`, `2610.17522`):**
    While 4-bit (`Q4_K_M`) is near-lossless and 3-bit (`Q3_K`) is usable for chat, pushing MoE experts below ~2.2 bits/weight without QAT causes steep drops on multi-step math/coding benchmarks despite deceptively flat perplexity (unless explicitly trained for low-bit Hadamard rotation such as **PrismML Bonsai `Q1_0`/`PQ2_0`/`PTQ1_0`**, supported natively in Gate E). Moksha prioritizes **keeping Q4_K / Q3_K fidelity via Split-Plane (`Plane-0` resident + `Plane-1` verified) and fast async SSD streaming** over crushing non-QAT weights into static 1.5-bit mush.
13. **High-Dimensional `LM_head` Ball-Tree Bounds & Unregularized Secant Surrogates (Negative Results Logged in `DENSE_STREAMING_SPEC.md` §4):**
    - Spherical $\ell_2$ Cauchy-Schwarz cluster bounds ($\langle c_k, h \rangle + R_k \|h\|_2$) fail to prune `LM_head` rows in `d = 4,096` (`R_k ||h||_2 ≈ 3 × max_logit` $\implies$ `0%` skip rate); Moksha instead uses a `4,096`-token deterministic shortlist $S_t$ during drafting ($q=0$ outside $S_t$, Leviathan-lossless) and exact elementwise $\ell_1$ `Plane-0` interval bounds during greedy verification.
    - Unregularized `Y R^{-1}` secant interpolation explodes on near-duplicate adjacent tokens ($R_{k,k} \to 0$); Moksha enforces a `0.25 ||δx||_2` novelty gate with contractive Good-Broyden blending and Tikhonov ridge shrinkage.
