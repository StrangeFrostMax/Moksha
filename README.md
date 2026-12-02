# Moksha

**Moksha** is a clean-sheet, demoscene-optimized **Orthodox C++20 (`-fno-exceptions -fno-rtti`)** GGUF inference engine built from scratch for disk-streamed Mixture-of-Experts (MoE) and dense/hybrid LLMs on **<16 GB RAM laptops** and **<12 GB RAM mobile phones** across **Linux, Windows, and Android** — with **zero Python** and **zero third-party runtime dependencies**.

## Target Hardware Baseline

- **Laptop x86-64 Floor:** Intel Core Ultra 5 **235U** (Arrow Lake-U) and **135H** (Meteor Lake-H) — `AVX2`, `FMA3`, `F16C`, `BMI2`, and **256-bit VEX `AVX-VNNI` (`VPDPBUSD`)** with runtime CPUID fallback to pure `AVX2 + FMA3` (**strictly zero `AVX-512` and zero `AMX` assumptions**).
- **Mobile ARM64 Floor:** `ARMv8.2-A` / `ARMv9` (`NEON`, `DotProd`, `I8MM`) + Android NDK / `mzCache` memory-pressure elasticity.
- **Zero-Copy UMA iGPU Path:** Dynamic runtime Vulkan 1.3 loader (`VK_EXT_external_memory_host`, zero build-time SDK dependency) + pre-assembled SPIR-V 1.3 subgroup compute shader (`vk_spirv_gemm.h`, zero `glslang`/`shaderc` dependency) + COPE crossover scheduler.

## Core Subsystems Implemented

1. **Static `4096B`-Aligned Virtual Arena (`src/core/arena.*`):** Single upfront reservation; `arena.freeze()` at the end of `moksha_open()` guarantees **zero heap allocations on the inference hot path**.
2. **Asymmetric Hybrid Thread Pool (`src/core/topology.*`, `src/core/threadpool.*`):** P/E/LP-E core discovery, physical-core pinning (SMT excluded), spin-then-futex barrier, and lock-free atomic `fetch_add` micro-tile dispenser.
3. **Cross-Platform OS PAL (`src/pal/`):** Linux (`io_uring` raw syscall ring + `preadv` fallback), Windows (`IoRing` / Overlapped IOCP + `MEM_RESET`), and Android (`MADV_DONTNEED` + thermal/trim hooks).
4. **Zero-Copy GGUF v2/v3 Parser & `.moksha.bp` Sidecar (`src/gguf/`):** Bounds-checked GGUF reader (up to `512 MiB` headers; zero `mmap` in `PAGED_ASYNC`), first-class modern MoE architecture registry (**Qwen 3.8 Flash** 3:1 `Gated DeltaNet` + `conv1d` + projected $\alpha_t, \beta_t$ + QK-norm + gated shared expert, **DeepSeek V4 / V4.1 / V3 / R1** `MLA` + Aux-Loss-Free `exp_probs_b.bias` + group-limited top-$K$ + `MTP`, **FLINT MoE** adaptive variable-$K$ + null experts, **Llama-4** `iRoPE` + sigmoid MoE, **Kimi-K2**, **GLM-4.5 / GLM-5**, **MiniMax-M1 / M2**, **GPT-OSS**, **Step-3.5-Flash**, **Dots.llm1**, **Qwen3 / Qwen3.5 MoE**, **Nemotron-H**, **Gemma 3 / 4**, **Mixtral**, **OLMoE**), and `4096B`-aligned 1-extent Plane-0 MSB / Plane-1 LSB `.moksha.bp` sidecar streaming (`--sidecar`).
5. **Quantized SIMD Microkernels (`src/kernels/`):** Full support across all **22** quantized formats (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `TQ1_0`, `TQ2_0`, and PrismML Bonsai `Q1_0`, `PQ1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`), PrismML Hadamard v2 online block-FWHT rotation (`hadamard_block_size`, `tied_output`, `gdn_v_grouped`), fused `quantize_q8_K` + `ArdPanelMask` exact-zero screening, native 256-bit VEX `AVX-VNNI` (`VPDPBUSD`) & ARMv8.6-A `+i8mm` (`SMMLA`/`USMMLA`) INT8 dot products, `VPSHUFB` in-register non-linear LUT decode, L1D-resident 16-row `fused_gate_up` tile, `RMSNorm`, full/partial/YaRN `RoPE` (normal & NeoX up to `head_dim=1024`), `SwiGLU` / `SwiGLU-OAI` / `ReLU²` / `GELU`, and `fp64` reference oracle.
6. **Dual-Regime `L`+`P` MoE Engine (`src/moe/`):**
   - **Logical Cache `L` (`INV-1`):** Pure deterministic Prefetch-Steered Routing (`PSR`) state with `SafeStart` warmup and `Fate` adjacent-layer (`l+1, l+2`) lookahead.
   - **Physical Store `P` (`INV-2`, `INV-3`):** Auto-switches between zero-copy `RESIDENT` and `PAGED_ASYNC` (`HOT + STAGE` 1-expert-per-slot arena, LFU-with-aging, prefill vote-freeze, `QD=32` async DMA, adaptive two-phase `.moksha.bp` Plane-0 MSB cold-tail streaming + on-demand Plane-1 LSB upgrade via `--bp-tail-thresh`, and `mzCache` page discard) while preserving **0-byte logit & route diff (`Gate B`)** via canonical ascending `expert_id` reduction (`INV-7`).
   - **Layer-Major Prefill Sweep:** Loads each active expert at most once per layer across prompt chunks.
7. **SIMD `TurboQuant` (`turbo3`) + `Roto4` / `Roto3` Context Memory (`src/kv/`):** Multi-resolution exact-FP16 attention sinks (`kv_exact_sink_tokens`) + recent local window (`kv_exact_local_tokens`) with transparent compressed archival demotion, seeded diagonal sign-flip + orthogonal block-FWHT ($R = \frac{1}{\sqrt{c}} H S$, exact non-commuting inverse $R^{-1} = S \frac{1}{\sqrt{c}} H$), Gaussian $N(0,1)$ Lloyd-Max codebooks (`vpshufb` rotated-domain Flash-Decode), 1-bit `QJL` inner-product residual correction, SWA circular ring, Gated DeltaNet (`GDN`) linear recurrent state with speculative checkpoint/rollback, and sub-linear 64-bit POPCNT `KVFetch` sparse long-context recall (`--kv-top-m`).
8. **Activation Relevance Directory `ARD v0.2` (`src/ard/`):**
   - **512-Panel Bitset (`ArdPanelMask`, up to 131,072 FFN hidden dims):** Zero-truncation superblock screening across ultra-wide dense & shared-expert FFNs.
   - **Track A (`MOKSHA_ARD_EXACT_ZERO`, default):** Lossless 256-dim superblock skip (`0.0f` error) across both decode GEMV and batched prefill GEMM.
   - **Track B (`MOKSHA_ARD_CERT_FROBENIUS` / `STATELESS_GATE`):** Shared cumulative Frobenius upper-bound certificate ($\sum_{i \in D} \|W_i\|_F \|a_i\|_2 \le \epsilon_\ell$) and stateless gate screening.
   - **Track C (`MOKSHA_ARD_STATEFUL_UCB`):** 8-byte UCB directory + rank-4 `Q8_0` input sketch + deterministic `SplitMix64` squared-space Horvitz-Thompson dormant audit.
9. **Batched Speculative Verification & Drafter Refresh v3.1 (`src/vm/`):** Single-pass $(K+1)$-token Layer-Major verification (amortizing MoE SSD loads across draft tokens) with transactional KV / `GDN` / `conv1d` / `PSR` state rollback, exact Leviathan et al. lossless stochastic rejection sampling (including `top-k` / `top-p` / `min-p` / `XTC`), native `MTP` / `NextN` decoder block + zero-weight Suffix N-Gram drafter, and non-blocking `W = 64` verified segment capture (`mlock` per-shard ephemeral DEKs, 256 MiB shard rotation, `.idx` index, `0600` **RFC 8439 ChaCha20-Poly1305 AEAD** shards + volatile crypto-shredding).
10. **Unified Information-Proportional MoE & Dense Execution Roadmap (`docs/DENSE_STREAMING_SPEC.md` v3.1):** Extends sub-RAM `PAGED_ASYNC` to 27B–34B Dense & Hybrid models and unifies MoE/Dense acceleration via `DensePingPongStore`, `16 GB` Split-Plane `Plane-0` Residency, Zero-I/O `RAM-Spine` drafting (Dense Damped `(Q_l, P_l)` Secant Subspace + `B<=16` Compute-Bubble Token Tree; MoE `INV-2` `LogicalCache L`-Spine + `SpecFit` `B=1..6` EWMA), Two-Stage `LM_head` (`4,096`-token shortlist + $\ell_1$ `Plane-0` interval bound), Soft-Aged Session Specialization, and `.moksha.bp --dense-panels [--permute-ffn]` Super-Weight Quarantine + Spherical $k$-Means slabs.

## Build & Run Verification Gates

### GNU Make (Linux / macOS)
```bash
make -j$(nproc)
make check
make check-asan
./build/bin/moksha-bench --synthetic
./scripts/run_real_gguf_gates.sh --selftest
```

### CMake (Linux / Windows MSVC / Android NDK)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Architecture & Specification Documents

1. **[`docs/ARCHITECTURE_PLAN.md`](docs/ARCHITECTURE_PLAN.md)** — Complete system architecture, Layer 1–5 design & Gate F0–G/S contracts.
2. **[`docs/MERITS_APPROACH_AND_LIMITATIONS.md`](docs/MERITS_APPROACH_AND_LIMITATIONS.md)** — Roofline bandwidth math, MoE & 27B Dense regime comparisons, and honest physical/algorithmic guardrails.
3. **[`docs/ARD_V0_2_SPEC.md`](docs/ARD_V0_2_SPEC.md)** — Activation Relevance Directory (ARD v0.2) Track A/B/C specification & v3.1 panel/sketch addendum.
4. **[`docs/DRAFTER_REFRESH_SPEC.md`](docs/DRAFTER_REFRESH_SPEC.md)** — Discard-Driven Offline Drafter Refresh (v3.1, RFC 8439 ChaCha20-Poly1305 AEAD) specification.
5. **[`docs/DENSE_STREAMING_SPEC.md`](docs/DENSE_STREAMING_SPEC.md)** — Unified Information-Proportional MoE & Dense Execution v3.1 (`DensePingPongStore`, Split-Plane Residency, `RAM-Spine` Damped Secant & `L`-Spine Speculation, Two-Stage `LM_head` & Coalesced `.moksha.bp` Slabs).
6. **[`docs/BUILD_ROADMAP.md`](docs/BUILD_ROADMAP.md)** — Phased engineering & verification gate roadmap (Phases 1–7).
