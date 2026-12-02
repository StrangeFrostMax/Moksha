# MOKSHA — Clean-Sheet Demoscene MoE Inference Engine
## Master Architectural & Systems Specification (v1.0 Plan)

> **Target Hardware Baseline:**
> - **Laptops (<16 GB RAM):** Intel Core Ultra 5 **135H** (Meteor Lake: Redwood Cove P + Crestmont E + LPE + Arc Xe-LPG iGPU) & **235U** (Arrow Lake: Lion Cove P + Skymont E + LPE + Xe-LPG+ iGPU). **Strict x86_64 ISA ceiling: AVX2 + FMA3 + F16C + AVX-VNNI (`vpdpbusd` 256-bit) + BMI2. Zero AVX-512. Zero AMX.**
> - **Phones (<12 GB RAM, down to 8 GB):** ARM64 (`ARMv8.2-A` NEON + `dotprod` `sdot`/`udot` + `fp16` + `vtbl` baseline; runtime dispatch to `ARMv8.6/v9` `i8mm` `smmla`/`ummla`) + Mobile Vulkan 1.3 UMA (Adreno / Immortalis / Mali).
> - **Operating Systems:** Windows (Win32 `IoRing` / Overlapped IOCP), Linux (`io_uring` / `preadv`), Android (NDK `io_uring` / `preadv` + `lmkd` memory-pressure elasticity).
> - **Stack:** **Orthodox C++20** (`-fno-exceptions -fno-rtti`, zero STL hot-path allocations, zero Python, zero `ggml`/`llama.cpp`/PyTorch/ONNX dependencies).

---

## 1. Why Existing LLM Engines Fail on <16 GB Laptops & <12 GB Phones

Every mainstream local LLM engine (`llama.cpp`, `Ollama`, `vLLM`, `SGLang`, `MLX`) inherits at least three architectural assumptions that break down when running 12B–35B+ Mixture-of-Experts (MoE) GGUF models on memory-constrained consumer hardware:

1. **The `mmap()` Page-Fault Illusion:**
   Current local engines `mmap()` a 10–25 GB `.gguf` file and let the OS virtual memory subsystem fault pages in on demand.
   - Compute threads stall synchronously inside kernel page-fault handlers mid-matmul.
   - OS read-ahead heuristics assume sequential file scans, pulling unused adjacent experts while thrashing the OS page cache and evicting hot KV/attention pages.
   - Even `llama.cpp`'s recent MoE expert cache disables itself on forward passes >32 tokens (`Ostinato`, arXiv:2611.11533), causing 2.1–2.8 s stalls after every multi-turn/tool prompt.
2. **Discrete-GPU Copy Mentality on Unified Memory (UMA) Hardware:**
   Laptops with 135H/235U iGPUs and Android phones share **one physical LPDDR5/5X DRAM pool** between CPU and GPU. Treating "host RAM" and "device VRAM" as separate pools wastes up to 50% of usable memory in staging buffers and burns half of LPDDR bandwidth on redundant `memcpy` / H2D transfers (`EdgeAgent` 2610.03394, `Rimuru` 2610.40305, `Challenging GPU Dominance` 2505.06461).
3. **Eager Graph Interpretation & Dequantize-to-Float Bloat:**
   Rebuilding a 1,000+ node operator graph per token, dispatching generic OpenMP/pthread barriers across asymmetric P+E+LPE cores (causing P-cores to spin-wait on slow LPE cores), and expanding sub-4-bit weights into temporary FP16/FP32 buffers wastes instruction cache, L2/L3 cache capacity, and DRAM bandwidth.

### The Demoscene Mandate

In classic 64K/demoscene engineering, every cycle, cache line, page boundary, and bus transaction is accounted for at load time:
- **Zero dynamic heap allocation (`malloc` / `new`) after `moksha_open()`**: One pre-planned virtual/physical memory map with static offsets (`SubTernary` 2610.28671 attributes +35% CPU throughput to static arena + persistent thread-pool design alone).
- **Static Compiled Micro-Op Tape**: GGUF metadata compiles once at load into a flat, 64-byte-aligned instruction tape grouped into 2–4 fused execution regions (`One Megakernel is Not Enough` 2610.35336).
- **Compute Directly on Compressed Bits in SIMD Registers**: Quantize the tiny activation vector $x \in \mathbb{R}^d$ once per sub-layer; evaluate weights directly via **256-bit AVX-VNNI (`vpdpbusd`)** + **in-register LUT shuffles (`vpshufb` / NEON `vqtbl1q_u8`)** (`Vec-LUT` 2512.06443, `T-MAC` 2407.00088, `PolyQ` 2607.14618, `Multi-Scale Dequant` 2605.13915).
- **Cache-Bypass Streaming (`PREFETCHNTA` / `_mm_stream_load_si256`) for Cold Experts**: One-shot cold experts streamed for a single decode token bypass L3 LLC retention so hot router gates, norms, shared experts, and active KV never get evicted.

---

## 2. Corpus Synthesis (`arxiv-ML-Techs`) — Adopt, Adapt, Override

Every component in Moksha traces directly to mechanisms validated across the 3,000+ paper corpus in `arxiv-ML-Techs` (`ML-NEW-TECH.md` §§1–53, `ENGINE_MASTER_SPEC.md` §§1–20, `EXPERT_CACHE_V0_1.md`), filtered through our strict hardware and from-scratch constraints:

| Mechanism / Paper | Corpus Ref | Moksha Engineering Verdict |
|---|---|---|
| **Prefetch-Steered Routing (PSR)** (`L` + `P` split) | `2610.34721`, `EXPERT_CACHE_V0_1.md` | **ADOPT NORMATIVELY.** Routing reads deterministic Logical Cache `L` only; Physical Store `P` handles async I/O, eviction, and RAM sizing. Guarantees bit-identical logits regardless of RAM budget or SSD timing (Gate B). |
| **Canonical Expert Reduction Order** | `2607.28097` | **ADOPT NORMATIVELY.** Sort selected `top_k` experts ascending by `expert_id` before weighted FP32 reduction; zero float atomics (`INV-7`). |
| **Phase-Bifurcated Offload Policy** (`PDScope` + `MoE-CORE` + `Layered Prefill`) | `2610.39216`, `2610.01950`, `2510.08055` | **ADOPT & IMPROVE.** Prefill runs **Layer-Major Expert Sweep** (load each needed expert once per layer across all prompt tokens); Decode runs **Token-Pipeline Async Overlap**. |
| **Hot-Expert Predictor Hierarchy** (`Fate` + `Pre-Attention` + `SPICE`) | `2502.12224`, `2511.10676`, `2608.21240` | **ADOPT LAYERED.** v0.1 ships parameter-free Adjacent-Layer Gate scoring (`Fate`); v0.2 adds low-rank Pre-Attention / `SPICE` surrogates where early-layer drift warrants it. |
| **HOT+STAGE Slot Ring & Forecast Eviction** (`Mira` + `SeqMoE` + `When Fancy Eviction Fails`) | `2609.38090`, `2609.12978`, `2609.28870` | **ADAPT.** Inside `P`, partition slots into `HOT` (compute-touched LRU/frequency) and `STAGE` (double-buffered prefetch ring) so speculative prefetches never evict proven hot experts (`PF-1..PF-5`). |
| **Prefix-Bitplane / Two-Rate Expert Storage** (`PagedMoE` + `DuoRate` + `StrataFlux` + `NestQuant`) | `2611.03173`, `2610.13328`, `2506.17870` | **ADOPT (v0.2 Transcode Sidecar).** Optional lossless/bitplane repack splits 4-bit experts into 2-bit MSB + 2-bit LSB extents: cold SSD misses can stream 50% fewer bytes under tight deadlines, while hot RAM slots hold full 4-bit precision. |
| **In-Register SIMD LUT + Integer Dot Kernels** (`Vec-LUT` + `T-MAC` + `PolyQ` + `BITCOS`) | `2512.06443`, `2407.00088`, `2607.14618`, `2609.16338` | **ADOPT & CUSTOMIZE FOR 135H/235U + ARM64.** Replace Xeon AMX (`HiNa-MoE` 2610.05123) and AVX-512 with 256-bit **AVX-VNNI (`vpdpbusd`)** for Q4–Q8 and **`vpshufb` / `vtbl` LUT** for Q2/Q3/IQ/Ternary. |
| **Multi-Resolution KV Retention + Positional Recall** (`MRR` + `KVFetch` + `ReadKV` + `DeferKV` + `MoEZip` + `KV4-RL`) | `2610.22863`, `2610.08811`, `2610.11245`, `2610.06286`, `2610.30206`, `2610.14448` | **ADOPT.** Keep attention sinks + sliding recent window in exact FP16/INT8; demote older KV **in RAM** to Hadamard-rotated INT4/INT2 progressive planes (`MRR`), retaining `KVFetch` positional recall for verbatim copying and `MoEZip` router-Fisher protection. Zero flash KV swap by default (`Gandalf` 2610.30791). |
| **Linear / Hybrid Attention & SWA Native State** (`KVBuffer` + `GateSight`) | `2605.19049`, `2610.14754` | **ADOPT.** First-class ring buffers for Sliding Window Attention (Mellum2.1 / Gemma) and recurrent state buffers for Gated DeltaNet hybrids (Qwen3-Next). |
| **Adaptive CPU + UMA iGPU Split Execution** (`Adaptive Expert Assignment` + `EdgeAgent` + `TraceDSE`) | `2610.23006`, `2610.03394`, `2610.07191` | **ADOPT FOR UMA.** Zero-copy shared host/device arena (`VK_EXT_external_memory_host`). Prefill dispatches heavy GEMMs/attention to Xe/Adreno/Mali Vulkan; decode uses CPU AVX-VNNI/NEON or split execution without H2D copies. |
| **Mobile OS Memory-Pressure Elasticity** (`mzCache` + `TierKV`) | `2609.01338`, `2609.21172` | **ADOPT.** Dynamic `P`-arena shrink/grow via `madvise(MADV_DONTNEED)` / `VirtualAlloc` discard on Android `onTrimMemory` / Linux `MemAvailable` pressure — never touching `L`! |
| **Task-Interface Protection & Safety Gate** (`Where Prefill Hurts` + `SafeStart` + `RTSI`) | `2610.22454`, `2611.06147`, `2606.10154` | **ADOPT AS GATE.** Never reduce active experts on instruction head, chat-template boundary, or first 8 generated tokens; track RTSI safety stability across quant tiers. |
| **Expert-Byte-Gated Speculation** (`SpecFit` + `MoE SD Staircase` + `SP-MoE`) | `2610.15417`, `2610.34440`, `2510.10302` | **GATE AS EXPERIMENT.** Disabled in v0.1; enabled in v0.3 *only* when predicted `bytes_per_accepted_token` beats single-token decode. |
| **Substrate Reuse (`ggml` / `llama.cpp`)** | `IMPLEMENTATION_RECOMMENDATION.md` §1 | **EXPLICIT OVERRIDE -> REJECTED.** Moksha is 100% clean-room from scratch. `llama.cpp` is used strictly as an external black-box validation oracle for Gates 0, A, and C. |
| **Intel AVX-512 / Xeon AMX Kernels** (`HiNa-MoE`, Strata Q2 pack) | `2610.05123`, `ENGINE_MASTER_SPEC.md` §1.8 | **EXPLICIT OVERRIDE -> REJECTED.** Hard-banned by target baseline (Intel 135H / 235U lack AVX-512 and AMX). |
| **2:4 Structured Sparsity & Dynamic `k` Skipping** | `2610.28947`, `2610.28369` | **REJECTED (per corpus negative results).** Lower bit-width beats 2:4 sparsity at equal bits (`2610.28947`); static `k` beats complex dynamic skipping (`2610.28369`). |
| **MCU / ESP32 Execution** | `ENGINE_MASTER_SPEC.md` §20 (`D9`) | **EXCLUDED PERMANENTLY.** Arithmetic floor: minimum target is ≥4 GB RAM (`Gate F0`). |

---

## 3. Target Hardware Microarchitecture & Hybrid Threading Design

### 3.1 Intel Core Ultra 5 135H (Meteor Lake) & 235U (Arrow Lake)
Both processors represent modern power-efficient Intel laptop silicon without AVX-512 or AMX:

| Feature | Core Ultra 5 135H (Meteor Lake-H) | Core Ultra 5 235U (Arrow Lake-U) | Moksha Exploitation Strategy |
|---|---|---|---|
| **Core Topology** | 4 P (Redwood Cove) + 8 E (Crestmont) + 2 LPE (14C / 18T) | 2 P (Lion Cove) + 8 E (Skymont) + 2 LPE (12C / 14T) | **Asymmetric Split Pool:** P + E cores run compute micro-tiles; 2 LPE cores run dedicated async NVMe I/O + prefetch + bitplane staging. |
| **Vector Width** | 256-bit YMM (16 architectural YMM0–YMM15 registers) | 256-bit YMM (Skymont E-cores have **2×** 256-bit throughput vs Crestmont!) | Register-blocked **4×2 or 6×2 YMM accumulators** (`12` YMM accumulators + `2` activation regs + `2` weight/LUT regs = exactly **16 YMM registers**, zero register spills!). |
| **Integer AI ISA** | **AVX-VNNI** (`{vex} vpdpbusd`, `vpdpwssd`) + **AVX2** (`vpshufb`) | **AVX-VNNI** (`{vex} vpdpbusd`, `vpdpwssd`) + **AVX2** (`vpshufb`) | `vpdpbusd ymm_acc, ymm_u8_w, ymm_s8_x`: **32 INT8 MACs/instruction** on all P & E cores! Paired with `vpshufb` 32-byte parallel nibble LUT for Q2/Q3/IQ/Ternary. |
| **Float / Half ISA** | `FMA3` (`vfmadd231ps`), `F16C` (`vcvtph2ps`) | `FMA3`, `F16C` | Fast hardware FP16 scale unpack (`vcvtph2ps`) once per 32/256-element superblock; attention softmax/RoPE in FMA3. |
| **Bit Manipulation** | `BMI1`, `BMI2` (`pext`, `pdep`), `POPCNT`, `LZCNT` | `BMI1`, `BMI2`, `POPCNT`, `LZCNT` | Branchless bitplane unpacking, ternary sign/zero masks (`BITCOS`), and block-sparse KV bitmaps. |
| **Cache Hierarchy** | P: 48KB L1D / 2MB L2; E: 32KB L1D / 4MB shared L2; **18 MB LLC** | P: 48KB L1D / 2.5MB L2; E: 32KB L1D / 4MB shared L2; **12 MB LLC** | Tile sizes fit `32 KB` E-core L1D; active router/norm/KV window fits `12 MB` LLC; cold experts loaded with `_mm_prefetch(..., _MM_HINT_NTA)` / `_mm_stream_load_si256` to prevent LLC thrashing. |
| **iGPU (UMA)** | Intel Arc Graphics (7 Xe-LPG cores, shared LPDDR5/5X) | Intel Graphics (4 Xe-LPG+ cores, shared LPDDR5X) | Vulkan 1.3 `VK_EXT_external_memory_host` zero-copy over `P`-arena for Layer-Major Prefill GEMMs. |

#### Why SMT Hyperthreads Are Ignored on P-Cores
On 135H (Redwood Cove has 2-way SMT; 235U Lion Cove removed SMT entirely), running two AVX-VNNI threads on the same physical P-core contends for the same 256-bit execution ports and halves effective L1D capacity (`24 KB/thread`), causing L1D thrashing on quantized superblocks. Moksha queries `CPUID` leaf `0x1F` / OS topology at boot and pins **strictly 1 compute worker per physical P-core and E-core**, never binding compute to SMT siblings or LPE cores.

#### Zero-Straggler Work Distribution Across Asymmetric P + E Cores
Static loop partitioning (`rows / num_threads`) fails catastrophically on 235U/135H because a Lion Cove P-core retires tiles ~1.7–2.4× faster than an E-core. Instead, Moksha uses an **Atomic Fine-Tile Dispenser**:
```cpp
// Every matvec / expert FFN work item is partitioned into 64-row cache-aligned micro-tiles.
// Fast P-cores naturally pull more tiles than E-cores with a single relaxed atomic increment.
uint32_t tile;
while ((tile = work_cursor.fetch_add(1, std::memory_order_relaxed)) < total_tiles) {
    exec_tile(tile);
}
```
Workers synchronize between fused regions via a **two-phase spin-then-futex sense-reversing barrier** (~400 cycles spin for sub-microsecond layer transitions during active decode; immediate `futex` / `WaitOnAddress` sleep when idle between user prompts so laptop/phone idle battery draw is 0 W).

### 3.2 Mobile ARM64 (<12 GB Android / Linux Phones)
- **Baseline Kernel Set (`armv8.2-a+dotprod+fp16`):**
  - Uses `vdotq_s32` / `vudotq_u32` (16 INT8 MACs per instruction across four 32-bit lanes; unrolled 4× across `v0..v15` using 24 of the 32 architectural 128-bit NEON registers `v0..v31` — **double the register count of x86 AVX2!**).
  - Uses `vqtbl1q_u8` / `vqtbl2q_u8` for 4-bit/2-bit LUT quantization lookup without dequantizing to float.
- **Enhanced Runtime Dispatch (`armv8.6-a+i8mm+bf16` / ARMv9):**
  - Detected via `getauxval(AT_HWCAP2) & HWCAP2_I8MM` on Linux/Android.
  - Uses `vmmlaq_s32` / `vusmmlaq_s32` (2×8 × 8×2 INT8 matrix-multiply-accumulate per instruction — **32 INT8 MACs/instruction**, matching x86 `vpdpbusd`!).
- **Prime + Performance Core Affinity:**
  - Queries `/sys/devices/system/cpu/cpu*/cpu_capacity` and `cpufreq/cpuinfo_max_freq` at init: binds compute workers to **Prime + Performance** cores (e.g., Cortex-X4 + A720) and pins the async I/O + decompression worker to **Efficiency** cores (e.g., Cortex-A520), avoiding thermal throttling and big.LITTLE scheduler migration penalties.

---

## 4. Deep Subsystem Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         MOKSHA STATIC RUNTIME ARENA                          │
│  (Zero heap allocations after init; 4096B page-aligned; UMA Vulkan-mapped)   │
├──────────────────────┬───────────────────────────┬───────────────────────────┤
│ 1. PINNED BACKBONE   │ 2. DETERMINISTIC EXPERT   │ 3. MULTI-RESOLUTION       │
│    (Always Resident) │    SYSTEM (L + P Split)   │    CONTEXT MEMORY (KV)    │
│ • Token Embeddings   │ • L: Pure Logical Cache   │ • Exact Sink + Recent Win │
│ • All Router Gates   │   (Pre-Attn + Fate Gate)  │ • SWA Fixed Ring Buffers  │
│ • Attention Weights  │ • P: HOT + STAGE Slots    │ • GDN Recurrent State     │
│ • Shared Experts     │   (4096B aligned DMA)     │ • MRR INT4/INT2 Demoted   │
│ • RMSNorm + LM Head  │ • Async I/O Ring (LPE/E)  │ • KVFetch 4b Pos Recall   │
└──────────┬───────────┴─────────────┬─────────────┴─────────────┬─────────────┘
           │                         │                           │
           ▼                         ▼                           ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│            STATIC COMPILED MICRO-OP TAPE (2–4 Fused Regions/Layer)           │
├──────────────────────────┬──────────────────────────┬────────────────────────┤
│ x86_64 Demoscene Kernels │ ARM64 Demoscene Kernels  │ UMA Vulkan 1.3 Shaders │
│ • AVX-VNNI (vpdpbusd)    │ • NEON udot/sdot + i8mm  │ • Zero-copy Host Ptr   │
│ • AVX2 vpshufb Reg-LUT   │ • NEON vqtbl1q Reg-LUT   │ • Subgroup DP4A/CoopMat│
│ • NTA Cache-Bypass Loads │ • Prefetch-L2 Streaming  │ • Layer-Major Prefill  │
└──────────────────────────┴──────────────────────────┴────────────────────────┘
           ▲                         ▲                           ▲
           └─────────────────────────┼───────────────────────────┘
                                     │
┌────────────────────────────────────┴─────────────────────────────────────────┐
│                THIN ZERO-DEP PLATFORM ABSTRACTION LAYER (PAL)                │
│ • Linux: Raw io_uring (IORING_OP_READV) + preadv fallback + futex + madvise  │
│ • Windows: Win32 IoRing / Overlapped IOCP + VirtualAlloc2 + WaitOnAddress    │
│ • Android: NDK io_uring / preadv + /proc/meminfo & onTrimMemory elasticity   │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 4.1 Layer 0 — Zero-Copy GGUF Loader, Extent Index & Optional Bitplane Sidecar

1. **Direct GGUF v2/v3 Parser (`src/gguf/`):**
   - Reads only the header and tensor metadata section via buffered sequential read at startup (~1–4 MB).
   - Builds an immutable hash table of tensor descriptors (`name_hash`, `ggml_type`, `dims[4]`, `file_offset`, `byte_len`).
   - **Zero `mmap()` on the expert data section during compute:** Pinned backbone tensors (embeddings, norms, attention projections, shared experts, and **all layer router gates**) are bulk-loaded once into the Pinned Backbone Arena using 128 KiB sequential read-ahead (`posix_fadvise(POSIX_FADV_WILLNEED)` / sequential `IoRing`), achieving full NVMe/UFS bandwidth (3–5 GB/s, per Strata startup optimization in `ENGINE_MASTER_SPEC.md` §1.7).
2. **Unified Expert Extent Index (`ec_index`):**
   - Supports both **packed 3D expert tensors** (`blk.<l>.ffn_{gate,up,down}_exps.weight` of shape `[n_experts, ne0, ne1]`) and **per-expert 2D tensors** (`blk.<l>.ffn_gate.<e>.weight`).
   - Precomputes exact 64-byte-aligned sub-region offsets (`slot_region_off[3]`) and 4096-byte-aligned `slot_bytes` identically for `paged` and `resident` modes (`INV-3` in `EXPERT_CACHE_V0_1.md`).
   - Distinguishes **Fine-Grained MoE** (e.g., 64–256 experts/layer, 1.5–4 MB/expert → coalesced multi-iovec async reads at QD=8–32) from **Coarse MoE** (e.g., 8 experts/layer, 50–100 MB/expert → striped 512 KiB sub-chunk pipelined DMA so compute on `gate+up` starts before `down` finishes reading!).
3. **Optional `.moksha.bp` Prefix-Bitplane Sidecar / Transcoder (`v0.2`):**
   - Standard GGUF Q4_K / Q4_0 interleaves low and high bits inside 32/256-weight blocks, forcing the engine to read 100% of an expert's bytes even on a cold SSD miss.
   - Moksha includes an optional offline one-pass `moksha pack` subcommand (inspired by `PagedMoE` 2611.03173, `DuoRate` 2610.13328, `NestQuant` 2506.17870, and `Tied Trit-Planes` 2608.08910) that reorganizes expert weights into **4096B-aligned Contiguous Expert Records** split into:
     - **Plane 0 (Scales + Top 2 Bits / Trit Base):** ~52% of bytes — sufficient for emergency zero-stall cold execution under extreme I/O pressure (explicitly flagged as non-Gate-B *turbo mode*).
     - **Plane 1 (Refinement 2 Bits):** ~48% of bytes — streamed asynchronously to upgrade cached `HOT` experts to exact 4-bit fidelity.
   - Standard unmodified `.gguf` files always run directly out-of-the-box without repacking!

---

### 4.2 Layer 1 — Demoscene Quantized Compute Microkernels (`src/kernels/`)

Moksha never materializes FP16/FP32 weight matrices in memory. Instead, it exploits an asymmetric fact of batch=1/small-batch LLM inference: **an activation vector $x$ has $O(d)$ elements (e.g., 2,048–4,096 floats), whereas expert weights have $O(d \cdot d_{\text{ff}})$ elements (millions of parameters)**.

#### Step 1: One-Shot Activation Quantization + Register LUT Construction
Before entering any projections or routed expert FFNs at a sub-layer, $x$ is transformed **once** in <2 µs into:
1. **`x_q8` (`Q8_K` / `Q8_0` aligned superblocks):** `int8_t qs[256]`, `float scale`, and `int16_t bsums[16]` (pre-summed 16-element groups to cancel asymmetric quantization zero-points in $O(1)$ without touching weights!).
2. **`x_lut` (For Ultra-Low-Bit / LUT Kernels):** Pairwise or 4-way partial-sum tables quantized to `int8_t`/`int16_t` fitting directly inside 128-bit/256-bit SIMD registers (`Vec-LUT` 2512.06443).

#### Step 2A: 135H / 235U `AVX-VNNI` Kernel (`vpdpbusd` 256-bit) for Q4_0 / Q4_K / Q5_K / Q6_K / Q8_0
Because `vpdpbusd ymm_d, ymm_u8, ymm_s8` computes 8 lanes of 4-way unsigned-int8 × signed-int8 dot-products into `int32` in **1 cycle**, Moksha unpacks 4-bit/6-bit GGUF nibbles in-register via `vpsrlw` + `vpand` (zero lookup overhead) and feeds `vpdpbusd` directly:

```cpp
// Sketch: 64 Q4 weights × 64 Q8 activations -> 8 lanes of int32 partial sums in 2 instructions
const __m256i low_mask = _mm256_set1_epi8(0x0F);
__m256i packed_q4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptr)); // or _mm256_stream_load_si256 for cold expert!
__m256i w_lo = _mm256_and_si256(packed_q4, low_mask);                            // 32 unsigned u4 weights [0..15]
__m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(packed_q4, 4), low_mask);      // 32 unsigned u4 weights [0..15]

// AVX-VNNI (VEX-encoded 256-bit, native on Intel 135H & 235U, NO AVX-512!):
acc0 = _mm256_dpbusd_avx_epi32(acc0, w_lo, x_s8_lo); // 32 MACs in 1 instruction!
acc1 = _mm256_dpbusd_avx_epi32(acc1, w_hi, x_s8_hi); // 32 MACs in 1 instruction!
```
Notice why `w_lo` stays **unsigned `[0..15]`** without subtracting `8`: `vpdpbusd` natively expects **unsigned** first source (`u8`) and **signed** second source (`s8`)! Because `x_q8` already precomputed `bsums = sum(x_s8)`, the zero-point offset `8 * sum(x_s8)` (or Q4_K's `min * sum(x_s8)`) is subtracted **once per superblock** at scale accumulation time — saving an entire vector `vpsubb` instruction on every single weight load!

#### Step 2B: `AVX2 vpshufb` / `NEON vqtbl1q` In-Register LUT Kernel for Q2_K / Q3_K / IQ / 1.58-bit Ternary
For non-uniform codebooks (`IQ2_XXS`, `IQ3_XXS`, `IQ4_XS`) and ternary/2-bit packs (`BITCOS` 2609.16338, `T-MAC` 2407.00088):
- `vpshufb ymm_out, ymm_table, ymm_idx` performs **32 simultaneous 4-bit-indexed byte lookups in a single clock cycle** across two 128-bit lanes!
- Codebook dequantization (`IQ4_NL` non-linear 16-value table or 4-trit packed ternary groups of $3^4 = 81 \le 128$ entries) turns into **1 `vpshufb` instruction** followed immediately by `vpdpbusd` (x86) or `vdotq_s32` / `vmmlaq_s32` (ARM64).

#### Step 3: Fused `Gate + Up + SwiGLU` Single-Pass Expert Kernel & NTA Streaming
Standard engines execute an expert FFN as three separate kernel passes:
1. `gate_buf = W_gate * x`
2. `up_buf = W_up * x`
3. `mid = silu(gate_buf) * up_buf`
4. `out = W_down * mid`

In Moksha, passes (1), (2), and (3) are **fused row-by-row**: for each 4-row tile $i$, a worker computes `dot(W_gate[i], x)` and `dot(W_up[i], x)` simultaneously while `x_q8` sits hot in L1D, applies fast vectorized rational/LUT `SiLU` + multiply in registers, quantizes `mid[i..i+32]` straight into `mid_q8` in L1D, and never writes `gate_buf` or `up_buf` to DRAM!
Furthermore, when `slot->is_cold_transient` is true, weight loads switch via template tag to `_mm256_stream_load_si256` + `_mm_prefetch(..., _MM_HINT_NTA)`, streaming cold expert bytes straight past L3 LLC.

---

### 4.3 Layer 2 — High-Throughput Dual-Regime MoE Streaming (`L` + `P`) & Why It Matches/Beats Strata and `llama.cpp`

Why do naive "expert-cache" engines fall behind `Strata` and `llama.cpp` on tokens/sec? Inspection of production traces (including `Kraken-x`'s `expert_cache.cpp` / `expert_cpu.cpp` and `Strata` measurements) isolates **five exact throughput killers** — and Moksha eliminates all five:

1. **Zero-Double-Buffering Dual I/O Regime ("Compute Where the Bytes Live"):**
   - *The Trap:* Allocating a 6 GB user-space `WARM`/`P` cache on top of a buffered/`mmap` GGUF file on a 16 GB laptop duplicates pages in OS page cache + user space (cutting effective expert residency in half!), and copying a `2.6 MiB` expert into a slot just to multiply an `8 KiB` activation burns **2×–3× LPDDR5 bandwidth**.
   - *Moksha Regime A — Zero-Copy In-Place Mapped Mode (`expert_pool <= 1.35 * usable_ram`):* Maps GGUF read-only, bulk-warms top profile-ranked experts at startup in 128 KiB steps (`3.2+ GB/s` per `Strata`), runs 8-thread lookahead-2 `madvise(MADV_WILLNEED)` (`STRATA_IO_PREFETCH`) on LPE/Efficiency cores, and executes quantized `AVX-VNNI` / `NEON` / UMA-Vulkan kernels **directly in-place on the mapped bytes** — **zero `WARM` allocation, zero `memcpy`, 100% of free RAM holds unique experts**.
   - *Moksha Regime B — Unbuffered `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` Coalesced DMA (`expert_pool > 1.35 * usable_ram`):* Bypasses OS page cache completely (`0 B` duplicate cache!) and submits all `3 × top_k` extents for Layer $\ell+1$ and $\ell+2$ in **one batched `io_uring` / `IoRing` call at `QD = 24–48`** (lifting NVMe throughput from `~590 MiB/s` at `QD=1` to **`2.5–4.5 GB/s`**!).
2. **Flat `(selected_expert, 64-row_tile)` Unified SIMD Dispatch (No Per-Expert Stragglers, No `f32` Row Dequant):**
   - Dispatching 1 job per expert (`top_k = 4..8`) leaves half of a 14-core 135H idle and stalls on slow E-cores, while scalar `dequant_row -> f32` wastes 4× bandwidth (`Kraken-x` `expert_cpu.cpp` bottleneck).
   - Moksha quantizes `x -> x_q8` once, flattens all `top_k × ceil(n_ff / 64)` tiles (~192–256 tiles/layer) into one lock-free atomic cursor across all physical P+E cores, and runs `vpdpbusd` / `vpshufb` / `sdot` directly on compressed weights.
3. **L1-Resident `uint16_t` Direct Slot Table + LFU-with-Aging & Prefill-Vote Freeze (`Kraken-x` & `Edge0` lessons):**
   - Replaces `std::unordered_map` + mutex leases (hundreds of locks/token) with a flat `uint16_t slot_table[n_layers * n_experts]` (**12 KiB total — permanently L1-resident!**) and incremental sticky dispatch descriptors (`Edge0` `2609.18063`).
   - Adopts `Kraken-x`'s **LFU-with-periodic-decay** (`count` aging + bounded pin cap so over-pinning never churns unpinned slots) and **freezes cache voting during prefill (`policy_votes = false`)** so single-pass prompt sweeps never evict sticky decode experts.
4. **Deterministic `L` + `P` Contract (`PSR` `2610.34721`, `EXPERT_CACHE_V0_1.md`):**
   - `L` remains a pure mathematical function of `(weights, token_ids, n_logical, beta)` driven by `Pre-Attention` (`2511.10676`) + `Fate` (`2502.12224`) adjacent-gate lookahead, with Layer-0 experts pinned in RAM.
   - Selected experts reduce in canonical ascending `expert_id` order (`INV-7`, `2607.28097`).
   - Optional lossless `moksha repack` coalesces GGUF's 3 scattered slices (`gate_exps`, `up_exps`, `down_exps`, normally 100+ MB apart) into one contiguous 4096B-aligned `(gate|up|down)` record per expert sorted by activation rank (`24` seeks/layer → `8` contiguous reads).
5. **First-Class `MTP` + Prompt/Suffix Lookup Amortization (`Strata` `1.6×–2.2×` Multiplier):**
   - Supports built-in **Multi-Token Prediction (MTP)** heads (~70–180 MiB, proposing up to 3 tokens) and zero-weight **Prompt/Suffix Lookup drafting** (up to 5 tokens on code/agent turns, gated by `SwitchSD` `2609.20186` + `DLoop` `2610.07659`).
   - Verifying 3–4 draft tokens in a single forward pass turns `1×d` expert GEMVs into `4×d` mini-GEMMs at near-zero extra memory traffic, yielding **2.4–3.2 accepted tokens per expert-streaming pass** when residency ≥40%.

---

### 4.4 Layer 3 — SIMD-Vectorized `TurboQuant` (`turbo3`) + `Roto4` (`roto4`) Context Memory (`src/kv/`)

Every gigabyte saved in KV cache converts **1:1 into additional resident MoE experts in RAM** (`Strata` measured `50.9 -> 62.6 tok/s` at 262K solely from KV residency freeing expert slots!). Moksha adopts and SIMD-accelerates the **`TurboQuant` + `Roto4` (`rot4`)** architecture proven in `Kraken-x` (`arXiv:2504.19874`, Zandieh et al.):

1. **Orthogonal Seeded Sign-Flip + Block-Diagonal Fast Walsh-Hadamard Rotation (`turbo_rotate`):**
   - Each `(layer, kv_head)` has a deterministic 64-bit splitmix seed defining diagonal random signs $S = \text{diag}(\pm 1)$, followed by power-of-two chunk-normalized orthogonal FWHT $R = \frac{1}{\sqrt{c}} H S$ (handles non-power-of-two head dims like $d=96$ or $d=576$ without buffer overrun).
   - **Zero Unrotate on Keys or Values During Attention:** Because $R$ is orthogonal, $\langle q, k \rangle = \langle Rq, Rk \rangle$! Query $q$ rotates **once per head** (`q_rot = R q`), dots directly against compressed rotated keys, accumulates $\sum_t p_t v_{\text{rot}, t}$ **in the rotated basis**, and runs inverse $R^{-1} = S \frac{1}{\sqrt{c}} H$ (*Hadamard first, then sign flips!*) **once per head output**.
2. **Gaussian Lloyd-Max Codebooks + Block-RMS Scaling (`roto4` / `rot3` / `turbo3`):**
   - Preserves `Kraken-x`'s critical empirical discovery: uniform `Q4_0` (`step = max / 7`) on rotated KV *collapses generation at token 2* despite low MSE because `E[max|N(0,1)|]/sigma ≈ 2.35` inflates the scale and starves the dense Gaussian core around zero.
   - Instead, Moksha normalizes by **RMS standard deviation** ($\sigma = \sqrt{\frac{1}{B}\sum r_i^2}$) and quantizes onto **unit-variance Gaussian $N(0,1)$ Lloyd-Max centroids**:
     - **`roto4` (4-bit 16-level Lloyd-Max + per-32 `f16` RMS $\sigma$):** `2 + 16 = 18 B` per 32 dims → **`3.56×` smaller than FP16** (highest-fidelity rotated KV, resilient to heavy-tailed sub-blocks).
     - **`roto3` (`Kraken-x` `rot4` layout: 3-bit 8-level Lloyd-Max + per-32 `f16` RMS $\sigma$):** `2 + 12 = 14 B` per 32 dims → **`4.57×` smaller than FP16**.
     - **`turbo3` (3-bit 8-level Lloyd-Max + per-head `f32` $\sigma$):** **`5.12×` smaller than FP16** (`100 B` vs `512 B` at $d=256$), plus optional 1-bit QJL inner-product residual (`TurboQuant_ip`) for zero-bias long-context retrieval.
3. **Demoscene AVX2 / AVX-VNNI / NEON Acceleration over `Kraken-x`'s Scalar Loops:**
   - **In-Register Butterfly FWHT:** A full $d=128$ head (`128` floats) fits **100% inside the 16 YMM registers** of Intel 135H/235U — all 7 FWHT butterfly stages complete in ~35 cycles (<15 ns) with zero L1 cache traffic.
   - **1-Cycle `vpshufb` / `vqtbl1q_u8` Centroid LUT + `vpdpbusd` (`AVX-VNNI`):** Quantizing the 8 or 16 symmetric Lloyd-Max centroids into signed `int8` inside a single SIMD register lets `roto4` / `roto3` / `turbo3` decode **32 compressed KV coordinates in 1 `vpshufb` instruction** and dot them against `q_rot_q8` in **1 `vpdpbusd` (`AVX-VNNI`) / `vdotq_s32` instruction** — making compressed KV attention **faster than uncompressed FP16 attention**!
4. **Hybrid SWA + Linear State + Paged CoW:**
   - Fixed-size circular rings for Sliding Window Attention (SWA), fixed recurrent matrices for Gated DeltaNet layers (`Qwen3-Next` / `Strata` 3:1 hybrid), and fixed-size refcounted KV pages (`PagedAttention` + `Flide` `2610.42148` exact branch forking) with `KVFetch` (`2610.08811`) cold recall.

---

### 4.5 Layer 4 — UMA Vulkan 1.3 Co-Processor (`src/kernels/vulkan/`)

On both Intel 135H/235U (Arc Xe-LPG / Xe-LPG+) and Android phones (Adreno / Mali / Immortalis), Moksha loads `libvulkan.so` / `vulkan-1.dll` dynamically at runtime (zero compile-time SDK dependency; graceful CPU-only operation if absent):
- Imports the `4096B`-aligned `P`-arena and Backbone Arena directly via `VK_EXT_external_memory_host` (or allocates `HOST_VISIBLE | HOST_CACHED | DEVICE_LOCAL` UMA memory mapped into CPU address space) — **zero H2D/D2H copy commands ever recorded**.
- Pre-records reusable command buffers (2–4 fused dispatch regions per `2610.35336`, using `MonoMoE` `2609.04244` fused expert-major workgroups to avoid tile-padding waste).
- **Empirical Auto-Calibrated Crossover (`COPE` `2610.33404` + `2505.06461`):** At model open, a 5 ms micro-benchmark measures CPU AVX-VNNI/NEON matvec vs Vulkan subgroup matvec at $N=1, 4, 16, 64$. On devices where Vulkan queue submission latency (~15–40 µs) exceeds CPU matvec latency at $N=1$ (common on phones per `2505.06461` and Windows WDDM iGPUs), $N=1$ decode stays 100% on CPU while $N \ge N^*$ prefill dispatches to Vulkan!

---

### 4.6 Layer 5 — Unified Information-Proportional MoE & Dense Execution (`docs/DENSE_STREAMING_SPEC.md` v3.1)

To run **27B–34B Dense & Hybrid (`GDN`/Attention) models** inside `<12–16 GB` RAM without `0.25 tok/s` batch-1 NVMe thrashing — while eliminating speculative expert-union blowups and `200K`-vocab `LM_head` bandwidth bottlenecks on **MoE** models — Moksha unifies Dense `256`-neuron panels and MoE experts under five mechanisms (see [`docs/DENSE_STREAMING_SPEC.md`](DENSE_STREAMING_SPEC.md)):

1. **`DensePingPongStore` + Split-Plane `Plane-0` Residency:** Double-buffered `4096B` `O_DIRECT` / `io_uring` / `IoRing` engine supporting unaligned 32B GGUF envelopes, mixed-quant `GgmlType types[3]` (`Q4_K_M` safe), hybrid-safe stream ordinals, Cross-Step Keep-Busy prefetching, and **Split-Plane Residency** (pinning `80 B` `Plane-0` MSBs for *all* 64 layers in `~6.2 GB` on 16 GB laptops so verification only streams `64 B` `Plane-1` LSBs).
2. **Unified Zero-I/O `RAM-Spine` Drafter (`INV-1`/`INV-2` Exact):**
   - **Dense / Hybrid:** Drafts in pure RAM using Split-Plane `Plane-0` (`4·msb + 1.5` folded into `block_q8_K::bsums`) on 16 GB laptops, or Block-Influence Anchor FFNs (`{0..2}`, strided interior, `{L-4..L-1}`, `Panel-0`) + a **Tikhonov-Damped Online Secant Subspace `(Q_l, P_l)` (`r=16`, Good-Broyden collinear guard + Pythagorean norm rescaling)** calibrated live from prefill and verified sweeps on 8–12 GB phones.
   - **Paged MoE:** Masks draft routing strictly to **`LogicalCache L`'s deterministic resident set** + Shared Expert (`PhysicalStore P` never inspected $\implies$ `0-byte` `Gate B` parity preserved at all $T \ge 0$ with `0` draft SSD reads).
3. **Scaling-Law-Bifurcated Verification (`Dense B<=16 Tree` vs `MoE SpecFit B=1..6`):** Exploits constant-I/O scaling on Dense (`Bytes_NVMe(16) == Bytes_NVMe(1)`) via a width-2 / `16`-node token tree (`uint16_t tree_anc_mask[16]`), while governing Paged MoE batch depth via an online `SpecFit` `cold_dma_bytes / accepted_tokens` EWMA controller.
4. **Two-Stage `LM_head` & Soft-Aged Session Specialization:** Cuts draft `LM_head` DRAM traffic `40×` via a deterministic `4,096`-token shortlist $S_t$ ($q(v)=0$ outside $S_t$, 100% Leviathan-lossless), pairs L1-tiled batched `LM_head` verification with exact elementwise $\ell_1$ `Plane-0` interval pruning, and seeds `PhysicalStore P` LFU counters (`>> 1` per 32 steps) from prefill hit histograms.
5. **Coalesced `.moksha.bp` Slabs + Super-Weight Quarantine (`moksha-pack --dense-panels [--permute-ffn]`):** Segregates `[All P0]` / `[All P1]` extents, isolates top-256 coupled-norm super-weights into pinned **Panel 0**, clusters SwiGLU neurons via round-robin balanced spherical $k$-means, and screens panels via Two-Stage Cross-Layer (`l-1 -> l`) FWHT-256 sketches.

---

## 5. Verification Gates & Non-Negotiable Determinism Contract

Following `FRESH_LLM_ENGINE_GAPS.md` and `ENGINE_MASTER_SPEC.md` §19.4 (`D1–D11`), no optimization ships without passing its pre-registered gate:

| Gate | Requirement | Pass Criterion |
|---|---|---|
| **Gate F0 (Device Contract)** | Enforce minimum hardware floor & self-describing telemetry | Refuse `<2 GB` free address space cleanly; emit `device_class`, ISA flags, RAM budget, `(n_logical, beta, slot_frac)` in every run JSON. |
| **Gate 0 (Tokenizer Parity)** | Exact BPE / SentencePiece / Byte-fallback parity | **100% bit-exact token ID match** against `llama.cpp` across multilingual, code, LaTeX, special-token, and edge-case UTF-8 corpus (`2610.21679`). |
| **Gate M0 (Roofline & I/O Bound)** | Hardware ceiling measurement before predictors (`D5`) | Measure raw NVMe/UFS QD1 & QD8 bandwidth, DRAM triad bandwidth, and compute `MoE-Lens` (`2504.09345`) theoretical max tok/s for the model+device. |
| **Gate A (Oracle Numerics)** | Resident forward accuracy (`beta = 0`) | All 22 quantized formats (`F32`..`Q6_K`, `TQ1_0`/`TQ2_0`, PrismML Bonsai `Q1_0`..`PTQ1_0`) match `fp64` reference oracle (`cos >= 0.999999`). |
| **Gate B (Determinism Contract)** | **Paged vs Resident on same backend** | **ZERO byte difference (`memcmp == 0`) on `route.bin` and `logits.bin`** across 100%, 50%, and 25% `P`-arena residency and 1 vs $N$ I/O threads (`EXPERT_CACHE_V0_1.md` §9). |
| **Gate C–E (Modern MoEs, UMA & PrismML)** | Architecture, SPIR-V UMA, Bitplane, `KVFetch` & Bonsai parity | Qwen 3.5/3.8 GDN, DeepSeek V4 MLA/`NextN`, FLINT, Llama-4, Kimi-K2, GLM-5, SPIR-V 1.3 UMA, `.moksha.bp` P0/P1, POPCNT `KVFetch`, and Hadamard v2 exactness. |
| **Gate F (Security & Sanitizer Hardening)** | Adversarial GGUF/sidecar bounds, RFC 8439 AEAD & `>64`-panel ARD | Truncated/tampered GGUF & `.moksha.bp` rejection, ChaCha20-Poly1305 AEAD + crypto-shredding, `320`-panel `ArdPanelMask`, odd-dim `RotoKV`, and `0` ASan/UBSan errors. |
| **Gate G (Unified Dense & `RAM-Spine` Streaming)** | Sub-RAM Dense/Hybrid `PAGED_ASYNC`, Split-Plane & `L`-Spine parity | **0-byte logit diff** on mixed-quant `Q4_K_M` Dense/Hybrid `PAGED_ASYNC`, `.moksha.bp` coalesced slabs, Damped `(Q_l, P_l)` `B=16` tree verify, and MoE `L`-Spine at $T \ge 0$. |
| **Gate S (Quant & Routing Safety)** | Safety stability under low-bit / biased / adaptive routing | Measure RTSI refusal template stability (`2606.10154`) and task-interface protection (`SafeStart` `2611.06147`) whenever `beta > 0`, `ARD Track B/C`, or `ADAPTIVE_SKIP` is active. |
