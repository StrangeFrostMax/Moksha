# MOKSHA

**A clean-room, demoscene-grade Mixture-of-Experts (MoE) GGUF inference engine engineered from scratch for `<16 GB` RAM laptops and `<12 GB` RAM phones across Linux, Windows, and Android.**

Zero Python. Zero `ggml` / `llama.cpp` / PyTorch / ONNX Runtime code. Zero AVX-512 or server AMX dependencies. Zero post-init heap allocations.

---

## Target Hardware & Platform Envelope

| Target Tier | Baseline Silicon & Instruction Set | Usable RAM Budget | Storage & GPU Path |
|---|---|---|---|
| **<16 GB Laptops** *(Windows 11 / Linux)* | **Intel Core Ultra 5 135H** (Meteor Lake) & **235U** (Arrow Lake): Hybrid P + E + LPE cores, **AVX2 + FMA3 + F16C + 256-bit AVX-VNNI (`vpdpbusd`) + BMI2** *(strictly NO AVX-512, NO AMX)* | ~11.5–12.0 GB *(on 16 GB system)* | PCIe Gen4 NVMe (`io_uring` / Win32 `IoRing`) + UMA Zero-Copy **Intel Arc Xe-LPG / Xe-LPG+** (Vulkan 1.3) |
| **<12 GB Phones** *(Android / Linux ARM64)* | **ARMv8.2-A** NEON + `dotprod` (`sdot`/`udot`) + `fp16` + `vtbl` LUT baseline; runtime dispatch to **ARMv8.6/v9 `i8mm`** (`smmla`/`ummla`) | ~6.5–7.0 GB *(12 GB phone)* / ~3.0–3.5 GB *(8 GB phone)* | UFS 3.1 / 4.0 (`preadv` / `io_uring` + `POSIX_FADV_DONTNEED`) + UMA **Adreno / Immortalis / Mali** (Vulkan 1.3) |

---

## Core Architectural Breakthroughs (Synthesized from `arxiv-ML-Techs`)

1. **Dual-Regime Zero-Double-Buffering Expert Streaming (`Strata` + `SSD-LLaMA` + `Kraken-x` lessons):**
   - **Regime A (Zero-Copy Mapped + `STRATA_IO_PREFETCH` Lookahead-2):** When the expert pool fits within ~1.35× free RAM, executes quantized `AVX-VNNI`/`NEON` kernels directly in-place over mapped GGUF pages warmed by 8 async `MADV_WILLNEED` threads — **zero `WARM` copy buffer, zero `memcpy`, 100% of free RAM holds unique experts**.
   - **Regime B (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING` + `QD=24–48` Batched `io_uring`/`IoRing` DMA):** When models far exceed RAM, bypasses OS page cache (`0 B` duplicate cache) and coalesces scattered `(gate, up, down)` extents at high queue depth (`2.5–4.5 GB/s` vs `~590 MiB/s` at `QD=1`), backed by a 12 KiB L1-resident `uint16_t` slot table, LFU-with-aging, and frozen prefill voting.
2. **Bit-Identical Deterministic Routing & Paging (`PSR` `2610.34721`, `2607.28097`):**
   Splits the MoE cache into a pure mathematical **Logical Cache `L`** (driven by `Fate` adjacent-gate lookahead and `Pre-Attention` predictors) and a timing-only **Physical Store `P`**, paired with canonical ascending-`expert_id` FP32 reductions. Paged runs at 25% RAM produce **0-byte logit difference** vs. 100% RAM-resident runs (**Gate B**).
3. **Phase-Bifurcated Execution + `MTP` / Suffix-Lookup Amortization (`PDScope`, `MoE-CORE`, `Strata`):**
   - **Prefill (`N > 1`):** **Layer-Major Expert Sweep** buckets all prompt tokens by expert per layer — loading each active expert from flash **at most once for the entire prompt** and executing tiled AVX-VNNI / UMA Vulkan GEMMs.
   - **Decode (`N = 1..4`):** Flattens all `top_k` expert row blocks into one lock-free `(expert, 64-row)` work queue across all physical P+E cores, streams cold misses via `PREFETCHNTA`, and verifies 3–5 draft tokens per pass (**MTP head + context suffix lookup**) for a **1.6×–2.2× tok/s boost**.
4. **Demoscene In-Register SIMD Microkernels (`Vec-LUT`, `T-MAC`, `PolyQ`, `BITCOS`):**
   Quantizes input activations once per sub-layer (`Q8_K` + pre-summed zero-point offsets) and evaluates compressed GGUF weights directly in registers via **256-bit `vpdpbusd` (AVX-VNNI)** + **`vpshufb` 32-way nibble LUTs** on x86 and **`sdot`/`smmla` + `vqtbl1q` LUTs** on ARM64, with single-pass fused `Gate + Up + SwiGLU`.
5. **SIMD-Vectorized `TurboQuant` (`turbo3`) + `Roto4` (`roto4` / `roto3`) KV Compression (Evolved from `Kraken-x`):**
   Seeded sign-flip + in-register Fast Walsh-Hadamard rotation (`<q, k> = <Rq, Rk>`, zero key/value unrotation during attention!) paired with **Gaussian $N(0,1)$ Lloyd-Max codebooks and block-RMS $\sigma$ scaling** (`3.56×` at `roto4`, `4.57×` at `roto3`, `5.12×` at `turbo3`), decoded in **1 `vpshufb` + 1 `vpdpbusd` cycle per 32 dims** — freeing **2.5–5.0 GB of RAM** directly into resident MoE expert slots!

---

## Planning & Specification Documents

- **[`docs/ARCHITECTURE_PLAN.md`](docs/ARCHITECTURE_PLAN.md)** — Complete clean-sheet architecture, `arxiv-ML-Techs` paper-by-paper synthesis (adoptions, adaptations, and explicit rejections), 135H/235U & ARM64 microarchitecture design, subsystem specs, and Gates `F0 / 0 / M0 / A / B / C / S`.
- **[`docs/MERITS_APPROACH_AND_LIMITATIONS.md`](docs/MERITS_APPROACH_AND_LIMITATIONS.md)** — Orthodox C++20 vs. Rust rationale, exact memory/roofline throughput math across 8 GB phone, 12 GB phone, and 16 GB 135H/235U laptop tiers, and 12 candid physical/algorithmic limitations.
- **[`docs/ARD_V0_2_SPEC.md`](docs/ARD_V0_2_SPEC.md)** — Upgraded formal **Activation Relevance Directory (ARD v0.2)** specification: coupled $B=256$ superblock panels, rank-$r$ subspace sketch + residual-normalized Fréchet bounds, 8-byte Empirical-Bernstein UCB directory, 1-of-$M$ Horvitz-Thompson dormant auditing, and Gibbs–Candès Online Adaptive Conformal Inference (`ACI`) for dense fallback models & always-on shared experts.
- **[`docs/BUILD_ROADMAP.md`](docs/BUILD_ROADMAP.md)** — Clean-room source tree layout, cross-platform zero-dependency build structure, and Phase 1–5 implementation sequence.

---

## Status

- [x] **Stage 1: Research Digestion & Master Architecture Plan** *(current commit)*
- [ ] **Stage 2: Core Arena, Cross-Platform Async PAL (`io_uring` / `IoRing` / Android), & GGUF Parser**
- [ ] **Stage 3: Deterministic `L` + `P` MoE Engine & Gate B Bit-Exact Proof**
- [ ] **Stage 4: Demoscene `AVX-VNNI` / `vpshufb` & ARM `DotProd` / `I8MM` Kernels + Gate A**
- [ ] **Stage 5: Static Bytecode VM, Layer-Major Prefill, Hybrid `MRR` KV Cache, CLI & UMA Vulkan**
