# Moksha

**Moksha** is a clean-sheet, demoscene-optimized **Orthodox C++20 (`-fno-exceptions -fno-rtti`)** GGUF inference engine built from scratch for disk-streamed Mixture-of-Experts (MoE) and dense/hybrid LLMs on **<16 GB RAM laptops** and **<12 GB RAM mobile phones** across **Linux, Windows, and Android** — with **zero Python** and **zero third-party runtime dependencies**.

## Target Hardware Baseline

- **Laptop x86-64 Floor:** Intel Core Ultra 5 **235U** (Arrow Lake-U) and **135H** (Meteor Lake-H) — `AVX2`, `FMA3`, `F16C`, `BMI2`, and **256-bit VEX `AVX-VNNI` (`VPDPBUSD`)** with runtime CPUID fallback to pure `AVX2 + FMA3` (**strictly zero `AVX-512` and zero `AMX` assumptions**).
- **Mobile ARM64 Floor:** `ARMv8.2-A` / `ARMv9` (`NEON`, `DotProd`, `I8MM`) + Android NDK / `mzCache` memory-pressure elasticity.
- **Zero-Copy UMA iGPU Path:** Dynamic runtime Vulkan 1.3 loader (`VK_EXT_external_memory_host`, zero build-time SDK dependency) + COPE crossover scheduler.

## Core Subsystems Implemented

1. **Static `4096B`-Aligned Virtual Arena (`src/core/arena.*`):** Single upfront reservation; `arena.freeze()` at the end of `moksha_open()` guarantees **zero heap allocations on the inference hot path**.
2. **Asymmetric Hybrid Thread Pool (`src/core/topology.*`, `src/core/threadpool.*`):** P/E/LP-E core discovery, physical-core pinning (SMT excluded), spin-then-futex barrier, and lock-free atomic `fetch_add` micro-tile dispenser.
3. **Cross-Platform OS PAL (`src/pal/`):** Linux (`io_uring` raw syscall ring + `preadv` fallback), Windows (`IoRing` / Overlapped IOCP + `MEM_RESET`), and Android (`MADV_DONTNEED` + thermal/trim hooks).
4. **Zero-Copy GGUF v2/v3 Parser & `.moksha.bp` Sidecar (`src/gguf/`):** Bounds-checked zero-copy GGUF reader, architecture registry (Qwen3-MoE, DeepSeek, Mixtral, OLMoE, Nemotron-H/GDN, Gemma2/SWA, Llama), and `4096B`-aligned Plane-0 MSB / Plane-1 LSB `.moksha.bp` prefix-bitplane packer.
5. **Quantized SIMD Microkernels (`src/kernels/`):** Full support for `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, fused `quantize_q8_K` + `exact_zero_mask`, `AVX-VNNI` INT8 dot products, `VPSHUFB` in-register non-linear LUT decode, `RMSNorm`, `RoPE` (normal & NeoX), `SwiGLU` / `ReLU²` / `GELU`, and `fp64` reference oracle.
6. **Dual-Regime `L`+`P` MoE Engine (`src/moe/`):**
   - **Logical Cache `L` (`INV-1`):** Pure deterministic Prefetch-Steered Routing (`PSR`) state with `SafeStart` warmup and `Fate` adjacent-layer (`l+1, l+2`) lookahead.
   - **Physical Store `P` (`INV-2`, `INV-3`):** Auto-switches between zero-copy `RESIDENT` and `PAGED_ASYNC` (`HOT + STAGE` 1-expert-per-slot arena, LFU-with-aging, prefill vote-freeze, `QD=32` async DMA, and `mzCache` page discard) while preserving **0-byte logit & route diff (`Gate B`)** via canonical ascending `expert_id` reduction (`INV-7`).
   - **Layer-Major Prefill Sweep:** Loads each active expert at most once per layer across prompt chunks.
7. **SIMD `TurboQuant` (`turbo3`) + `Roto4` / `Roto3` Context Memory (`src/kv/`):** Seeded diagonal sign-flip + orthogonal block-FWHT ($R = \frac{1}{\sqrt{c}} H S$, exact non-commuting inverse $R^{-1} = S \frac{1}{\sqrt{c}} H$), Gaussian $N(0,1)$ Lloyd-Max codebooks (`vpshufb` rotated-domain Flash-Decode), 1-bit `QJL` inner-product residual correction, SWA circular ring, Gated DeltaNet (`GDN`) linear recurrent state with speculative checkpoint/rollback, and `KVFetch` 16-bit positional recall sketch.
8. **Activation Relevance Directory `ARD v0.2` (`src/ard/`):**
   - **Track A (`MOKSHA_ARD_EXACT_ZERO`, default):** Lossless 256-dim superblock skip (`0.0f` error).
   - **Track B (`MOKSHA_ARD_CERT_FROBENIUS` / `STATELESS_GATE`):** Shared cumulative Frobenius upper-bound certificate ($\sum_{i \in D} \|W_i\|_F \|a_i\|_2 \le \epsilon_\ell$) and stateless gate screening.
   - **Track C (`MOKSHA_ARD_STATEFUL_UCB`):** 8-byte UCB directory + rank-4 `Q8_0` input sketch + deterministic `SplitMix64` squared-space Horvitz-Thompson dormant audit.
9. **Speculative Verification & Drafter Refresh v3.1 (`src/vm/`):** Native `MTP` head + zero-weight Prompt/Trajectory Suffix N-Gram drafter with `SpecFit` MoE gating, plus non-blocking `W = 64` verified segment capture (`tokens[len+1]`, `log_z`, `reject_mask`, per-shard ephemeral ChaCha20 DEK + `0600` crypto-shredding).

## Build & Run Verification Gates

### GNU Make (Linux / macOS)
```bash
make -j$(nproc)
make check
./build/bin/moksha-bench --synthetic
```

### CMake (Linux / Windows MSVC / Android NDK)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Architecture & Specification Documents

1. **[`docs/ARCHITECTURE_PLAN.md`](docs/ARCHITECTURE_PLAN.md)** — Complete system architecture & mathematical contracts (v1.1).
2. **[`docs/MERITS_APPROACH_AND_LIMITATIONS.md`](docs/MERITS_APPROACH_AND_LIMITATIONS.md)** — Roofline bandwidth math, regime comparisons, and empirical design guardrails.
3. **[`docs/ARD_V0_2_SPEC.md`](docs/ARD_V0_2_SPEC.md)** — Activation Relevance Directory (ARD v0.2) Track A/B/C specification.
4. **[`docs/DRAFTER_REFRESH_SPEC.md`](docs/DRAFTER_REFRESH_SPEC.md)** — Discard-Driven Offline Drafter Refresh (v3.1) specification.
5. **[`docs/BUILD_ROADMAP.md`](docs/BUILD_ROADMAP.md)** — Phased engineering & verification gate roadmap.
