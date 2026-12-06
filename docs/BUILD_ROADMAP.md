# MOKSHA — Full-Engine Implementation Roadmap & Module Plan

This roadmap defines the exact clean-room repository structure, module boundaries, cross-platform build system, and phased milestones for building the complete **Moksha** engine from scratch in Orthodox C++20.

---

## 1. Clean-Room Source Tree Layout

```
Moksha/
├── CMakeLists.txt                   # Zero-dependency build (Linux, Windows MSVC/Clang, Android NDK)
├── Makefile                         # Direct single-command fast demoscene build (g++ / clang++)
├── include/
│   └── moksha.h                     # Pure C99/C++20 public embedding ABI (CLI, Win32, Android JNI)
├── src/
│   ├── core/
│   │   ├── types.h                  # Fixed-width types, quant block structs, alignas(64) macros
│   │   ├── arena.h / arena.cpp      # Static bump/region virtual arena (zero malloc post-init)
│   │   ├── topology.h / topology.cpp# Hybrid CPU detector (135H/235U P/E/LPE, ARM Prime/Perf/Eff)
│   │   ├── threadpool.h / .cpp      # Asymmetric spin-then-futex persistent pool + atomic tile ring
│   │   └── telemetry.h / .cpp       # Gate F0/M0/B/C JSONL trace & roofline bandwidth logger
│   ├── pal/                         # Thin OS Platform Abstraction Layer (~500 LOC/OS, zero external libs)
│   │   ├── pal.h                    # Unified async extent I/O, aligned VM, futex, mem-pressure API
│   │   ├── pal_linux.cpp            # Raw io_uring syscall ring + preadv fallback + O_DIRECT/fadvise
│   │   ├── pal_windows.cpp          # Win32 IoRing (Win11) + Overlapped IOCP (Win10) + VirtualAlloc2
│   │   └── pal_android.cpp          # Android NDK io_uring/preadv + MemAvailable / onTrimMemory hook
│   ├── gguf/
│   │   ├── gguf_reader.h / .cpp     # Zero-copy GGUF v2/v3 header, KV metadata & tensor table parser
│   │   ├── arch_registry.h / .cpp   # Model arch mapper (Qwen2/3-MoE, DeepSeek-MoE, Mixtral, OLMoE, Mellum2)
│   │   └── bitplane_pack.h / .cpp   # Optional .moksha.bp 4096B prefix-bitplane transcoder (PagedMoE/DuoRate)
│   ├── tokenizer/
│   │   ├── tokenizer.h / .cpp       # Exact GGUF BPE / SentencePiece / byte-fallback tokenizer + detokenizer
│   │   └── sampler.h / .cpp         # Deterministic greedy, top-k, top-p, min-p, XTC, grammar/seed RNG
│   ├── kernels/
│   │   ├── dispatch.h / .cpp        # Runtime CPUID / HWCAP2 kernel table binder (zero branch in loop)
│   │   ├── ref_scalar.cpp           # Auditable portable F32/quantized oracle kernels (Gate A/B baseline)
│   │   ├── quant_act.cpp            # One-shot FP32 -> Q8_K / Q8_0 + register-LUT builder
│   │   ├── x86_avx2_vnni/           # Intel 135H & 235U target kernels (STRICTLY NO AVX-512 / NO AMX)
│   │   │   ├── gemv_vnni.cpp        # 256-bit vpdpbusd Q4_0, Q4_K, Q5_K, Q6_K, Q8_0 + NTA cold stream
│   │   │   ├── gemv_lut_pshufb.cpp  # AVX2 vpshufb in-register LUT for Q2_K, Q3_K, IQ, Ternary
│   │   │   ├── swiglu_fused.cpp     # Single-pass fused Gate+Up+SiLU+Q8 re-quantization
│   │   │   └── attn_avx2.cpp        # FMA3 + F16C online-softmax GQA / SWA / RoPE flash-decode & prefill
│   │   ├── arm_neon/                # <12 GB Phone ARM64 target kernels
│   │   │   ├── gemv_dotprod.cpp     # ARMv8.2 sdot/udot + vqtbl1q_u8 LUT kernels
│   │   │   ├── gemv_i8mm.cpp        # ARMv8.6/v9 smmla/usmmla 2x8x2 matrix-accumulate kernels
│   │   │   └── attn_neon.cpp        # FP16/FP32 NEON flash-decode, SWA & RoPE
│   │   └── vulkan/                  # Optional dynamic-loaded UMA Vulkan 1.3 backend (Xe-LPG, Adreno, Mali)
│   │       ├── vk_loader.h / .cpp   # Zero-SDK dlopen/LoadLibrary Vulkan symbol loader
│   │       ├── vk_uma_ctx.cpp       # VK_EXT_external_memory_host zero-copy P-arena binding
│   │       └── shaders/             # Pre-compiled SPIR-V subgroup GEMM / Layer-Major Prefill shaders
│   ├── moe/
│   │   ├── expert_index.h / .cpp    # 4096B sector-aligned extent map + Layer-0 pin + repack index
│   │   ├── logical_cache.h / .cpp   # Normative PSR Logical Cache L (INV-1, INV-2, INV-9, INV-10)
│   │   ├── predictor.h / .cpp       # Fate adjacent-gate scorer + Pre-Attention / SPICE hook
│   │   ├── physical_store.h / .cpp  # Dual-Regime P: Zero-Copy Mapped + O_DIRECT QD=32 DMA + L1 u16 table
│   │   ├── dense_pingpong_store.*   # Anchor-pinned 2-slot Dense FFN DMA + 1-extent .moksha.bp unpack
│   │   └── moe_exec.h / .cpp        # Flat (expert, 64-row) SIMD dispatch + Layer-Major Prefill + MTP
│   ├── kv/
│   │   ├── kv_cache.h / .cpp        # Refcounted CoW KV pages + SWA circular ring + GDN linear state
│   │   ├── turbo_roto_kv.h / .cpp   # SIMD FWHT + Gaussian Lloyd-Max Turbo3 (5.12x) & Roto4/Roto3 (3.56x-4.57x)
│   │   └── kv_fetch.h / .cpp        # 4-bit positional recall index + MoEZip router-Fisher scoring
│   ├── ard/                         # ARD v0.2 (Tier-0 exact bitmask default; Mode G/S opt-in dense/shared)
│   │   ├── ard_directory.h / .cpp   # 8-byte UCB directory, 1-of-M Horvitz-Thompson audit & Online ACI
│   │   └── ard_sketch.h / .cpp      # Offline power-iteration γ_i + rank-4 INT8 subspace sketch
│   └── vm/
│       ├── bytecode.h / .cpp        # Static micro-op compiler & 2-4 fused region planner
│       └── engine.h / .cpp          # Top-level moksha_context, MTP + Prompt-Lookup verifier, SpecFit gate
├── tools/
│   ├── moksha_cli.cpp               # Interactive chat, single-shot completion, & benchmark CLI
│   ├── moksha_bench.cpp             # Gate M0 hardware roofline & I/O probe + tok/s profiler
│   └── moksha_pack.cpp              # Optional GGUF -> .moksha.bp prefix-bitplane sidecar utility
└── tests/
    ├── synthetic_gguf.h             # Deterministic miniature MoE GGUF generator for instant CI testing
    ├── test_gate0_tokenizer.cpp     # Tokenizer round-trip & edge-case suite
    ├── test_gateA_kernels.cpp       # Scalar vs AVX-VNNI / AVX2-LUT / NEON numerical parity
    ├── test_gateB_determinism.cpp   # Paged (25% / 50% slots, async I/O) vs Resident bit-exact logit test
    ├── test_gateC_modern_moes.cpp   # Modern MoE families (Qwen 3.8 Flash GDN, DeepSeek V4 MLA, FLINT, Llama-4)
    ├── test_gateD_phase2_tasks.cpp  # SPIR-V 1.3 UMA, Adaptive Bitplane P0/P1, Sub-Linear KVFetch & CI Gates
    ├── test_gateE_prism_qwen35.cpp  # PrismML Bonsai 1-bit/2-bit/ternary, Hadamard v2, Qwen 3.5 & NextN MTP
    ├── test_gateF_hardening.cpp     # Security, RFC 8439 AEAD, >64-panel ARD, odd-dim KV & adversarial gates
    ├── test_gateG_dense_streaming.cpp # Unified Dense Ping-Pong, Split-Plane, RAM-Spine & L-Spine gates (v3.1)
    └── test_kv_mrr.cpp              # SWA ring + MRR INT4 demotion + KVFetch verbatim recall test
```

---

## 2. Phased Development Sequence (Post-Plan Execution)

### Phase 1 — Core Runtime, PAL, GGUF Parser & Synthetic MoE Fixture
- Implement `src/core/` (static `4096B`-aligned arena, hybrid CPU topology detector for 135H/235U P/E/LPE & ARM big.LITTLE, spin-then-futex asymmetric tile worker pool, JSONL telemetry).
- Implement `src/pal/` for **Linux** (`io_uring` raw syscall ring + `preadv` fallback + `POSIX_FADV_DONTNEED`), **Windows** (`IoRing` + Overlapped IOCP `FILE_FLAG_NO_BUFFERING`), and **Android** (`preadv`/`io_uring` + `MemAvailable` pressure monitor).
- Implement `src/gguf/` zero-copy GGUF v2/v3 parser, model architecture mapper (`qwen2moe`, `qwen3moe`, `deepseek2`, `mixtral`, `olmoe`, `mellum`), and `tests/synthetic_gguf.h` (builds valid quantized MoE GGUF models on the fly for deterministic tests).

### Phase 2 — Normative `L` + `P` Expert Cache & Gate B Proof
- Implement `src/moe/` strictly following `EXPERT_CACHE_V0_1.md`:
  - `ec_index` (4096B sector-aligned extents, packed-3D and split-2D GGUF expert layouts, Layer-0 hot pinning).
  - `ec_logical` (`L` pure mathematical cache + `Fate` adjacent-gate lookahead + tie-broken `top_k`).
  - `ec_store` (`P` physical `HOT` + `STAGE` slot arena, lock-free slot table, LPE-core async DMA ring, `mzCache` elastic shrink).
- Pass **`test_gateB_determinism`**: prove **0-byte diff** on `route.bin` and `logits.bin` between `resident` and `paged` (`25%` & `50%` slot residency, multi-thread async I/O).

### Phase 3 — Demoscene Quantized Microkernels (135H/235U AVX-VNNI + AVX2 LUT & ARM64 NEON/I8MM)
- Implement portable scalar reference kernels (`ref_scalar.cpp`) for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, `Q3_K`, and `IQ4_NL`.
- Implement **x86_64 135H/235U kernels** (`-mavx2 -mfma -mf16c -mavxvnni -mbmi2`, zero AVX-512!):
  - `gemv_vnni.cpp` (`_mm256_dpbusd_avx_epi32` + pre-summed activation zero-point cancellation + `_mm256_stream_load_si256` NTA cold-expert bypass).
  - `gemv_lut_pshufb.cpp` (`_mm256_shuffle_epi8` register LUT for Q2_K / Q3_K / IQ4_NL / Ternary).
  - `swiglu_fused.cpp` (single-pass L1D-resident `gate + up + SiLU + Q8` fusion) and `attn_avx2.cpp` (online-softmax flash-decode + RoPE).
- Implement **ARM64 `<12 GB` phone kernels** (`dotprod` `vdotq_s32` + `vqtbl1q_u8` LUT + `i8mm` `vmmlaq_s32`).
- Pass **`test_gateA_kernels`**: strict numerical error bounds against scalar FP32 oracle across all quant formats.

### Phase 4 — Static Bytecode VM, Layer-Major Prefill, Hybrid MRR KV Cache & Tokenizer
- Implement `src/kv/` (GQA + SWA fixed ring buffer + Walsh-Hadamard INT4/INT2 `MRR` demotion + `KVFetch` positional recall).
- Implement `src/vm/` static compiled micro-op tape with **Phase-Bifurcated Execution**:
  - **Layer-Major Expert Sweep** for prefill (1 SSD load per active expert across the entire prompt + task-interface token `top_k` protection).
  - **Token-Pipeline Async Overlap** for batch=1 decode + canonical ascending-`expert_id` reduction (`INV-7`).
- Implement `src/tokenizer/` (GGUF BPE / SentencePiece / byte-fallback + deterministic sampler) and `tools/moksha_cli.cpp` + `tools/moksha_bench.cpp`.

### Phase 5 — UMA Zero-Copy Vulkan 1.3 Backend, Adaptive Prefix-Bitplane Streaming & CI Matrix
- Implement `src/kernels/vulkan/` dynamic loader (`dlopen`/`LoadLibrary`, zero build-time Vulkan SDK requirement) + pre-assembled SPIR-V 1.3 subgroup compute GEMM (`vk_spirv_gemm.h`) + `VK_EXT_external_memory_host` zero-copy binding over `StaticArena` + empirical `COPE` CPU-vs-iGPU crossover calibration.
- _(v3, F5 fix)_ `.moksha.bp` carries a SHA-256 over its payload region and is verified at attach;
  a corrupted data region is refused instead of decoding silently into garbage. v2 files are
  rejected, not trusted, since they carry no commitment over their contents.
- Implement `tools/moksha_pack.cpp` `.moksha.bp` 2-bit MSB + 2-bit LSB sidecar transcoder (supporting both 3-matrix SwiGLU and 2-matrix gate-less `ReLU²` MoEs) + adaptive cold-tail Plane-0 streaming and on-demand Plane-1 LSB upgrade (`bitplane_tail_threshold`).
- Implement sub-linear 64-bit POPCNT `KVFetch` sparse long-context recall (`kv_sparse_top_m`), multi-platform GitHub Actions CI matrix (`.github/workflows/ci.yml`), and `scripts/run_real_gguf_gates.sh`.

### Phase 6 — PrismML Bonsai Ultra-Low-Bit, Qwen 3.5 / `NextN` & Security Hardening (`Gates E & F` — Completed)
- Implement all 5 PrismML Bonsai formats (`Q1_0`, `PQ1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`), online block-FWHT Hadamard v2 (`tied_output`, `gdn_v_grouped`), Qwen 3.5 MoE + `NextN` MTP verification (`test_gateE_prism_qwen35`).
- Harden GGUF / `.moksha.bp` bounds & weight-sensitive `quant_hash`, upgrade Drafter Refresh v3.1 to **RFC 8439 ChaCha20-Poly1305 AEAD** with `mlock` per-shard ephemeral DEKs + volatile crypto-shredding, expand `ArdPanelMask` beyond 64 panels (`kMaxArdPanels = 320`), add multi-resolution exact-FP16 sink/local KV tiers, and pass full `-fsanitize=address,undefined` CI (`test_gateF_hardening`).

### Phase 7 — Unified Information-Proportional Dense & MoE Execution (`Gate G` — Completed)
- Implemented `DensePingPongStore` (`4096B` `O_DIRECT` / Win32 IOCP unaligned GGUF envelope, anchor-layer pinning, Cross-Step Keep-Busy prefetching, and coalesced 1-extent `.moksha.bp` Dense FFN sidecar DMA + Plane-0/Plane-1 unpack).
- Eliminated Plane-0 `-0.5 * scale` DC bias via unbiased `+1.5` checker-midpoint LSB reconstruction (`((b + j) & 1u) ? 0x69u : 0x96u`) while preserving 100% bit-exact in-place `upgrade_q4_{0,K}_with_plane1`.
- Implemented Zero-I/O `RAM-Spine` Self-Speculative Drafter (`INV-2`: `0` cold bytes read during drafting): Resident Attention + Pinned Anchor FFNs + Online Rank-4 Cosine-Weighted Secant Surrogates `(U_l, V_l)` on streamed Dense layers, `PhysicalStore::try_peek_resident_expert` + frozen `LogicalCache` on paged MoE layers, and lazy 64-row `Q8_0` `LM_head` cluster shortlisting (`n_vocab >= 4096`), paired with single-pass batched streamed Dense FFN verification and `+16` SWA speculative ring slack.
- Hardened PAL async I/O alignment & error propagation, parallelized AVX2/NEON Gated DeltaNet (`gdn_step` / `gdn_step_batch`) & ARD panel GEMVs, added AVX2 `BF16` GEMV/GEMM, ARM64 NEON/SDOT `Q8_K`/`Q8_0`/`Q5_K`/`Q6_K` & batched GEMM, direct AVX2/NEON `roto4`/`turbo4` KV dot/V-madd microkernels, and verified **`test_gateG_dense_streaming`** across all 5 CI platforms + ASan/UBSan.

### Phase 8 — Elastic Context, Looped Transformer & 800K–1M Token KV (`Gate H` — Completed)
- Decoupled KV sizing from the parameter arena: `KvCache::estimate_arena_bytes` plus per-layer caps
  (`compute_layer_kv_cap`) keep GDN/DeltaNet layers at **0 B** and clamp sliding-window layers to
  `window + 16` speculative-ring slots, so KV grows linearly in context for full-attention layers
  and not at all for recurrent/SWA ones.
- Added `moksha_suggest_ctx` (monotone in available RAM) and `moksha_plan_memory`, so callers can
  size a context before allocating; `--plan` and `--suggest-ctx` surface both.
- Shipped **Looped Transformer** execution: `--loop`, `--loop-layers`, `--loop-renorm`,
  `--loop-mid`, `--loop-last`. The tape is compiled once into unrolled `BytecodeInst` ops, so extra
  depth costs program text (`512 B` per pass) and one RAM-Spine Secant surrogate per
  `(layer, pass)` — never extra weights or KV.
- Verified a **live `1,048,576`-token context**: real open, full KV allocation, and a 4 K-token
  prefill, reported as `ctx=1,048,576` / `152.02 MiB KV` (`test_gateH_elastic_context`).

### Phase 9 — OpenAI-Compatible Server & Core Hardening (`Gate I` — Completed)
- Hand-written HTTP/1.1 server and RFC 8259 JSON parser (no dependencies): `/v1/chat/completions`
  (streaming and non-streaming), `/v1/completions`, `/v1/models`, `/health`, with the full OpenAI
  status-code contract and SSE `[DONE]` framing.
- Five chat templates applied at request time, per-request KV isolation, and `tools/moksha_serve.cpp`
  as the reference entry point (`docs/SERVER.md`).
- Deliberately **not** claimed: no authentication, no rate limiting, no TLS. It is a single-binary
  local server, and the docs say so rather than implying production readiness.

### Phase 10 — Activation-Aware Residency, Route Digests & GPU Expert Placement (`Gates J & K`)
- **CPU half (`Gate J`, measured):** per-layer activation-heat EMA drives slot victim ordering
  (`--expert-policy victims`), bounded pinning (`--expert-pins`), temporal leases and cache-aware
  admission. Measured **477 → 335 cold misses (70.2% of baseline cold I/O)** at 20% slot residency
  on a 32-expert/top-4 model, with **0-byte** logit and route-trace diffs.
- **Route digest:** streaming SHA-256 over the exported route trace (`moksha_route_digest`),
  externally checkable against `sha256sum`. Scope is stated honestly: integrity and
  reproducibility, **not** zero-knowledge or TEE attestation.
- **Dual-band attention planner** (`src/kv/dual_band.*`): near/far budget split recovered from the
  query distribution. Shipped as a planner only; the training objective is out of scope.
- **GPU half (`Gate K`, written but unexecuted):** `VulkanExpertAffinity` selects a device-side hot
  set from the same heat signal, with promote/demote hysteresis and a COPE batch crossover. The
  dispatch itself is tagged `MOKSHA_TODO_VULKAN_EXPERT` and **has never run on a Vulkan device** —
  this project's CI has no ICD. What is gated is everything that does not need hardware: mirror
  budget math, refusal of approximate arithmetic without explicit opt-in, clean disable on arena
  exhaustion, and a CPU reference oracle matching an independent naive implementation to `1.3e-11`.
  Handoff: `docs/VULKAN_EXPERT_AFFINITY_TODO.md`.

### Phase 11 — Correctness Audit of the Looped Path (in progress)
- Found and fixed an **out-of-bounds write** in the RAM-Spine Secant tables: `secant_slot()` keyed
  on `pass * kMaxLayers + layer` while the allocation held `n_layers * kSecantRank` slots, giving
  **120 MiB of overrun past a 16 KiB array** at `loop_count=32`. It was invisible to ASan because
  `StaticArena` is a single `vm_alloc`. Full write-up: `docs/BUG_LOOP_SECANT_OVERFLOW.md`.
- The durable lesson, now applied elsewhere: for arena-backed buffers, *"the sanitizer is clean" is
  not evidence of in-bounds access*. Bounds must be asserted against the allocation explicitly.
- Remaining: the GPU expert dispatch (Phase 10) still needs real hardware; `RankServe` is not
  implemented; 8 further papers remain scoped out (see `USER_GUIDE.md` §22).

---

## 3. Gate Index

The roadmap above uses "Gate" names as phase markers; the authoritative list of executable suites is
the CI matrix. Current state: **42/42 suites passing**. They are **executed** on four targets (Linux x86-64 AVX2, Linux x86-64 CMake/Ninja AVX-VNNI, Linux ARM64 native, Windows x64 MSVC). The fifth, **Android arm64-v8a**, is a **cross-compile only** -- the NDK job builds the static engine and asserts `file` reports `ARM aarch64`; it runs no test, because no arm64 emulator is in the matrix. Counting it as verified would be the same mistake as calling a build a passing suite.

| Gate | Suite | Covers |
| :--- | :--- | :--- |
| F0 / 0 / M0 | `test_gate0_tokenizer` | Tokenizer parity, sampler, GGUF refusal, `.moksha.bp` round-trip |
| A | `test_gateA_kernels` | 22 quant formats vs FP64 oracle, norms/RoPE/FWHT/activations, ARD v0.2 |
| B | `test_gateB_determinism` | `RESIDENT` vs `PAGED_ASYNC` vs `TRIMMED` 0-byte parity, speculative verify, crypto-shred |
| C | `test_gateC_modern_moes` | Modern MoE families, MLA, iRoPE, `NextN`, `.moksha.bp` extents |
| D | `test_gateD_phase2_tasks` | Pre-assembled SPIR-V UMA GEMM, bitplane upgrade, 64-bit POPCNT `KVFetch` |
| E | `test_gateE_prism_qwen35` | PrismML bands, Hadamard v2, Qwen 3.5 MoE, MTP, 260-panel ARD |
| KV | `test_kv_mrr` | FWHT orthogonality, needle MRR across 5 KV modes, Dense Ping-Pong 0-byte parity |
| F | `test_gateF_hardening` | GGUF/extent hardening, ChaCha20-Poly1305 AEAD tamper refusal, odd-dim KV |
| G | `test_gateG_dense_streaming` | Dense Ping-Pong 0-ULP parity, RAM-Spine `INV-2`, SWA/GDN rollback, BF16, **G6 raw-copy sidecar**, **G7 sidecar payload integrity** |
| H | `test_gateH_elastic_context` | KV linearity to 1M, looped transformer, **secant bounds (H7d)**, **spec losslessness at depth (H7f)** |
| I | `test_gateI_openai_server` | JSON parser, chat templates, HTTP routes, SSE framing, per-request KV isolation |
| J | `test_gateJ_adaptive_policy` | SHA-256 vectors, expert policy, dual-band planner, 0-byte policy parity, 70% cold-read win |
| K | `test_gateK_vulkan_expert_affinity` | GPU expert placement decision layer; **device dispatch unexecuted**; K9 mirror dequant parity, K10 expert FFN geometry contract |
| L | `test_gateL_server_batching` | Server-side request batching, per-request KV isolation |
| M | `test_gateM_batched_moe` | Batched MoE prefill: one weight load per active expert across a batch |
| N | `test_gateN_expert_substitution` | Resident expert substitution: reported, not asserted; 0-byte parity when twins |
| O | `test_gateO_policy_liveness` | Expert policy is live: leases, heat victims, admission bypass, pins |
| P | `test_gateP_dualband_wiring` | Dual-band KV planner: calibration, clamping, 0 heap allocs across a window |
| Q | `test_gateQ_sidecar_planes` | `.moksha.bp` Plane-0/Plane-1 demand upgrade; p0-only is lossy |
| R | `test_gateR_dynamic_depth` | Dynamic depth: off is bit-identical, the gate is reachable, a skip still writes KV, prefill never exits |
| S | `test_gateS_checkpoint_contract` | No checkpoint is silently half-run: unknown architectures and half-populated blocks are refused, and the refusal names the tensor. **S7**: sparse-attention `deepseek32`/`deepseek41` refused by name rather than run as full attention |
| T | `test_gateT_forward_eviction` | Forward (next-use) expert eviction: inert by default, wired to the router lookahead, and residency-only (logits bit-identical) |
| AF | `test_gateAF_yardstick` | The quality instrument is valid and **seen to fail**: reproduces the published weight-RMSE ladder through the real kernels, and is checked by construction against a mutated fixture |
| AG | `test_gateAG_binder` | Finding F1 is closed as a *class*: every `moksha_config_t` field must appear in the Binder manifest, every declared reachability is checked against `tools/moksha_cli.cpp` and `tools/moksha_serve.cpp`, and no gap may be left unexplained. A new knob that ships without declaring itself fails the build |
| AL | `test_gateAL_qwen_family` | Sixteen Qwen arch strings loaded, planned and opened; behaviour pinned to FLAGS, not to the `ArchFamily` label. **AL4/AL5**: Qwen v1's fused `[q\|k\|v]` projection is bit-identical to the split layout and its split point is checked, not assumed |
| AN | `test_gateAN_tensor_accounting` | A file that loads is not a file that was fully read: every tensor no code asked for is named, so a checkpoint this engine half-reads says so instead of answering anyway. Read from the loader's own behaviour, not a second name list |

## 4. Real-Checkpoint Validation

All Gate 0..AN suites run against synthetic fixtures generated by `tests/synthetic_gguf.h`.
That proves internal consistency and catches regressions, but it cannot prove the reader
accepts checkpoints produced by real quantizers. The harness below closes that gap:

| Layer | Where | What it proves |
| :--- | :--- | :--- |
| Harness | `scripts/run_real_gguf_gates.sh --models-dir <dir>` | 4 gates (RESIDENT==PAGED_ASYNC parity, POPCNT KVFetch, `.moksha.bp` cold-tail, dual-regime roofline) on whatever real GGUFs are on hand |

The harness can also fetch checkpoints itself with `--download smollm2`,
`--download qwen2.5-0.5b`, or `--download phi-mini-moe` (a routed-expert
`arch=phimoe` checkpoint).

**No always-on CI job for real checkpoints yet, deliberately.** An earlier
attempt (`.github/workflows/real-gguf.yml`) was removed rather than shipped
chronically red and unobservable. See 4.1.

### 4.1 Open: crash on a downloaded checkpoint (unresolved)

The removed CI job downloaded SmolLM2-135M and Qwen2.5-0.5B and then died inside
the harness with **exit 139 (SIGSEGV)**, reproducibly, on all three attempts.

What is established:

- `moksha --plan` succeeds on every downloaded checkpoint, so **parsing is fine**.
- The crash is in the harness step, which runs `--regime resident` and
  `--regime paged --slot-frac 0.50` greedy decodes.
- **Not reproducible locally**: none of those invocations crash on the 12 real
  checkpoints in this workspace, and `build-asan/bin/moksha` runs the same
  commands on the real routed-expert MoE with zero sanitizer findings.
- The failing command could not be isolated because the raw job log is served
  from a storage host unreadable from the development environment.

So this is either a genuine engine bug that only triggers on those specific
checkpoints or that specific runner, or a harness bug. **It is not fixed and no
workaround is claimed.** The next step is to reproduce it in an environment that
can read the job log, or to land a minimal single-command CI probe that
annotates each invocation separately.

### 4.2 Measured on real checkpoints

Twelve real GGUF files (11 `Tiny-LLM.*` quantization variants, one 15M TinyLlama, one
`Tiny-Moe` routed-expert MoE) were run through the real-checkpoint harness:
**12/12 models x 4 gates passed**, and between them they exercise ten distinct on-disk
`GgmlType`s:

| Format | Seen in | Decoded + parity |
| :--- | :--- | :--- |
| `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` | Tiny-LLM K-quant variants, Tiny-Moe | yes |
| `Q5_0`, `Q5_1`, `Q8_0` | Tiny-LLM variants, TinyLlama | yes |
| `IQ4_NL`, `IQ4_XS` | Tiny-LLM IQ/Q2/IQ4 variants | yes |

Real routed-expert MoE evidence (`Tiny-Moe`, 12 layers x 2 experts, `d_model=768`,
`n_ff_exp=2048`): 12 layer passes/token, L-cache 814/816, route digest
`4a04de338380ea6604108095706f0a33fe65b6cb03a2029f02db1f6bebc963af`, and **bit-identical
digest before and after** the Gate K10 geometry contract was introduced.

On-disk expert geometry was confirmed against real metadata: `ffn_gate_exps`/`ffn_up_exps`
are `ne=[768, 2048, 2]` and `ffn_down_exps` is `ne=[2048, 768, 2]`, i.e. exactly the
`[n_ff][d_model]` / `[d_model][n_ff]` convention the dequantizer and mirror assume.

**Not covered here:** `PTQ1_0` (ternary), `TQ1_0`/`TQ2_0`, and `Q1_0`/`Q2_0` are decoded by
Gates A and E against the FP64 oracle but have **not** yet been exercised on a real
checkpoint. No real-model throughput number is claimed: sandbox wall-clock timing is
unreliable (~40-50% noise), so only correctness/parity is reported from this environment.

### 4.3 Functional matrix on real checkpoints

`scripts/real_model_matrix.sh` drives every real checkpoint in the workspace and
compares output **byte-for-byte** between configurations, so "works" means
identical text or an identical route digest -- not a zero exit code.

Result, re-measured on four real checkpoints (`main` @ `d09d9ff`): **19 passed, 0 failed,
0 skipped, 0 missing, 7 unverified**, exit 0. The earlier `21/21` was withdrawn because the harness
reported `PASS` on checkpoints it never opened (five passes against a single file of random bytes);
it is replaced by a run whose inputs are pinned by size and SHA-256 in
`TEST_PLAN_AND_STATUS.md` §5.

The seven `unverified` are checks that ran but could not be exercised — chiefly the dense sidecar,
which never crossed the cold tail at any threshold on any of the three dense checkpoints
(`TEST_PLAN_AND_STATUS.md` §1.H3). They are not passes.

Dense (Q4_K_M, Q6_K, Q3_K_M TinyLlama):

| Check | Result |
| :--- | :--- |
| `RESIDENT` == `PAGED_ASYNC` | byte-identical text, all 3 |
| raw-copy `.moksha.bp` sidecar attached | byte-identical text, and **live**: a 1-byte-corrupted copy is refused at open. `Plane-0 reads` stays 0 in exact mode by design (§1.H3) |
| `.moksha.bp` cold tail, `--bp-tail-thresh 1.0` | exercised on `dense-large`: **253 plane-0 reads**, output differs as documented (lossy) |

MoE (`Tiny-Moe`, 12 layers x 2 experts):

| Check | Result |
| :--- | :--- |
| `RESIDENT` == `PAGED_ASYNC` | byte-identical text |
| `--kv fp16/roto4/roto3/turbo4/turbo3` | route digest unchanged in all 5 |
| `--ard off/exact/cert/gate/ucb` | route digest unchanged in all 5 |
| `--kv turbo3 --kv-top-m 16` | route digest unchanged |
| `--expert-policy lease,victims,admission` | route digest unchanged; cold I/O **1077.68 -> 793.34 MiB**, misses **401 -> 296** |
| `.moksha.bp`, exact mode | byte-identical text, `Plane-0 reads 0` |
| `.moksha.bp`, cold tail | exercised: 32/200/387 plane reads at thresh 0.25/0.5/0.9; output **differs**, which is the documented lossy behaviour (Gate Q) |

That last row is the first confirmation of Gate J's adaptive-residency claim on
**real** weights rather than a synthetic fixture: a ~27% cold-read reduction with
bit-identical routing.

`moksha-bench` dual-regime roofline, `--pp 32 --tg 32`, on this 2-core sandbox
host. Recorded as relative evidence only -- see the caveat below.

| Checkpoint | layers/token | RESIDENT pp32 / tg32 | PAGED_ASYNC pp32 / tg32 | ColdRead (paged) |
| :--- | ---: | ---: | ---: | ---: |
| Tiny-LLM.Q4_K_M | 1 | 5644.4 / 1766.5 tok/s | 3991.2 / 1739.4 tok/s | 421.5 KB |
| Tiny-LLM.Q6_K | 1 | 9044.0 / 2169.7 tok/s | 10086.7 / 2256.5 tok/s | 565.5 KB |
| tinyllama-15M-Q3_K_M | 6 | 928.2 / 544.0 tok/s | 568.6 / 396.8 tok/s | 48114.0 KB |
| Tiny-Moe.Q4_K_M | 12 | 111.3 / 57.9 tok/s | 94.7 / 6.8 tok/s | 1919844.0 KB |

Reading these honestly:

- The `Tiny-LLM.*` files are **single-layer** toys (1,024-wide FFN, `d_model=192`),
  so four-digit tok/s is a measure of thread and call overhead, not of a useful
  model. They are useful for parity and format coverage, not for throughput.
- The one-megabyte-scale result worth noting is `Tiny-Moe` in `PAGED_ASYNC` at a
  10% slot fraction: decode falls 57.9 -> 6.8 tok/s because the cold tail has to
  be streamed every token (1.87 GiB of cold reads for 32 tokens). That is the
  regime the adaptive expert policy exists to fix, and 4.3 shows it recovering
  ~27% of the cold traffic.
- Q4_K GEMV single-thread bandwidth on this host is 5.9 - 10.1 GB/s across runs,
  which is itself a ~40% spread -- the reason no absolute throughput claim is
  made anywhere in this repository.

**Timing caveat:** wall-clock on a shared 2-core sandbox swings enough that
run-to-run decode varied between 5.4 and 7.3 tok/s for the *same* command. Only
direction and byte-identity are treated as findings.

### 4.4 Fixed: raw-copy dense sidecar produced garbage silently

Found by the matrix above, on real checkpoints; **not** found by any existing gate.

Symptom: attaching a `.moksha.bp` sidecar to a dense checkpoint whose FFN tensors
are not `Q4_0`/`Q4_K` turned coherent output into fluent-looking garbage
(`"...by the bank.alousoneorsoryories incessopoundingley..."`). `RESIDENT` +
sidecar was correct; only `PAGED_ASYNC` + sidecar was wrong.

Cause: the sidecar stores non-`Q4_0`/`Q4_K` tensors as a raw contiguous copy
(`entry_flags == 0`). `DensePingPongStore` sized its sidecar read buffer
(`max_bp_unpack_bytes`) **only from two-plane entries**, so for a raw-copy sidecar
that buffer was never allocated. `dispatch_ord` then returned early on
`!sw.bp_raw`, so the FFN weights were never loaded at all -- and nothing reported
an error.

Why the gates missed it: Gate G2 exercises the dense sidecar using `Q4_K`, which
always takes the two-plane split path. No gate packed a raw-copy sidecar, so the
branch was never executed. Reverting the one-line fix makes both G2 and the new
**Gate G6** fail (`max_err` 2.59 / 2.35), confirming the gate has teeth.

Note the empty-sidecar case is also covered now: for a checkpoint with no
`Q4_0`/`Q4_K` tensors the sidecar is still a valid raw-copy file, and attaching it
must remain a no-op rather than corrupting output.
