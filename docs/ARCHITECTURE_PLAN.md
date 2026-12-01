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

### 4.3 Layer 2 — Dual-Structure MoE Engine (`L` + `P`) & Phase-Bifurcated Scheduler

Moksha implements `EXPERT_CACHE_V0_1.md` (`INV-1` through `INV-10`) verbatim, extended with phase-aware prefill/decode execution (`PDScope` 2610.39216, `MoE-CORE` 2610.01950):

1. **Deterministic Logical Cache `L` (`src/moe/logical_cache.h`):**
   - Pure function of `(model_weights, token_ids, n_logical, bias_beta)`.
   - Zero clocks, zero hit/miss counters, zero thread IDs, zero residency flags may enter `L`.
   - Predictor stack:
     - **Tier 0 (Zero-param default, `Fate` 2502.12224):** Scores Layer $\ell+1$'s always-resident router gate matrix against Layer $\ell$'s post-attention hidden state $h_\ell$ *before* Layer $\ell$'s FFN runs, giving the I/O subsystem the entire Layer $\ell$ FFN compute window to fetch Layer $\ell+1$ misses!
     - **Tier 1 (Optional `Pre-Attention` 2511.10676 / `SPICE` 2608.21240):** Uses pre-attention residual state on shallow layers ($\ell \in \{0, 1\}$) where cross-layer drift is highest, giving +15 pp accuracy over adjacent-layer prediction.
   - Selection: `score'[e] = router_logit[e] + (in_L(l, e) ? beta : 0.0f)`, `top_k` with strict descending score, ties broken by lower `expert_id` (`INV-2`). With `beta = 0.0f`, routing is 100% exact unmodified GGUF model routing.
2. **Timing-Only Physical Store `P` (`src/moe/physical_store.h`):**
   - Single `4096B`-aligned UMA memory arena (`arena_bytes`) divided into `n_slots = arena_bytes / slot_bytes`.
   - Divided logically into **`HOT` slots** (~85–90% of `n_slots`, managed by compute-access `use_clock` + frequency-weighted LRU, seeded at startup by offline/online activation profile rank) and **`STAGE` slots** (~10–15% ring buffer for non-blocking `ec_prefetch` DMA completions, per `Mira` 2609.38090).
   - Promotion from `STAGE -> HOT` happens in $O(1)$ pointer/index swap **only when compute actually touches the slot** (`PF-2`), preventing mispredicted prefetches from polluting `HOT`.
3. **Phase-Bifurcated Execution (`PDScope` + `MoE-CORE`):**
   - **Mode 1 — Layer-Major Expert Sweep (Prefill, $N_{\text{tok}} > 1$):**
     At Layer $\ell$, compute router selections for all $N_{\text{tok}}$ prompt tokens at once, invert the token→expert map into an **expert→token bucket list**, and iterate over *distinct active experts*:
     - Each needed expert for Layer $\ell$ is read from SSD **at most once** across the entire 4K–32K prompt (eliminating $O(N_{\text{tok}})$ redundant disk thrashing!).
     - If an expert serves $\ge 8$ tokens, execution upgrades automatically from CPU matvec to tiled **AVX-VNNI GEMM / UMA Vulkan Cooperative Matrix GEMM**!
     - Task-interface tokens (system/instruction head + final 32 chat-template tokens) always run exact full `top_k` (`2610.22454`, `SafeStart` 2611.06147).
   - **Mode 2 — Token-Pipeline Decode ($N_{\text{tok}} = 1$):**
     Follows `EXPERT_CACHE_V0_1.md` §7 call order: Attention($\ell$) → Advance `L[l+1]` → Async `ec_prefetch(P, L, l+1)` on LPE I/O ring → Router($\ell$) → `ec_select` → Ascending `expert_id` FFN compute + canonical FP32 reduction.

---

### 4.4 Layer 3 — Multi-Resolution Context Memory (`src/kv/`)

Because MoE sparsifies FFN compute while **KV cache stays dense** (`PiKV` 2508.06526) and competes directly with `P` for the same <16 GB / <12 GB RAM budget (`Rimuru` 2610.40305), Moksha replaces naive FP16 linear buffers with a 3-zone **Multi-Resolution Context Store**:

1. **Architecture-Exact Storage Primitives:**
   - **Sliding Window Attention (SWA) Layers** (e.g., 21 of 28 layers in Mellum2.1 with $W=1024$): Allocated as fixed-size circular ring buffers of length $W$ — **zero growth beyond 1,024 tokens!**
   - **Linear / Recurrent Hybrid Layers** (e.g., 36 of 48 Gated DeltaNet layers in Qwen3-Next): Fixed-size recurrent state matrix $S \in \mathbb{R}^{H \times d_k \times d_v}$ with batched chunk updates (`KVBuffer` 2605.19049).
   - **Full-Attention GQA / MLA Layers:** Managed by the 3-zone MRR hierarchy below.
2. **Three-Zone In-RAM MRR Hierarchy (`2610.22863` + `KV4-RL` `2610.14448` + `KVFetch` `2610.08811`):**
   - **Zone 0 — Pinned Sinks (`[0 .. 64)`):** Stored in exact FP16/Q8_0 (protects attention sinks).
   - **Zone 1 — Active Sliding Tail (`[pos - W_exact .. pos)`):** Stored in exact FP16/Q8_0 (default $W_{\text{exact}} = 1024$).
   - **Zone 2 — Compressed Historical Spans (`[64 .. pos - W_exact)`):**
     Instead of irreversible token eviction (which destroys verbatim code/text copying) or SSD KV swapping (which wears out mobile UFS flash per `Gandalf` 2610.30791 and spikes p99 latency per `2610.21500`), blocks aging out of Zone 1 undergo fast **in-place Hadamard-rotated INT4 quantization** (`MRR` 2610.22863: cut recompute from 63% to 13.6%!) with optional 2-bit MSB / 2-bit LSB progressive bitplane layout (`ReadKV` 2610.11245: attention score reads 2-bit MSBs first and fetches 2-bit LSBs only for high-weight spans!).
   - If extreme context (>64K on an 8 GB phone) still exceeds Zone 2's RAM cap, `DeferKV` (`2610.06286`) + `MoEZip` (`2610.30206` router-Fisher-weighted scoring) demote lowest-utility blocks while keeping a tiny 4-bit **`KVFetch` positional-successor index** (`2610.08811`) to preserve verbatim copying.

---

### 4.5 Layer 4 — UMA Vulkan 1.3 Co-Processor (`src/kernels/vulkan/`)

On both Intel 135H/235U (Arc Xe-LPG / Xe-LPG+) and Android phones (Adreno / Mali / Immortalis), Moksha loads `libvulkan.so` / `vulkan-1.dll` dynamically at runtime (zero compile-time SDK dependency; graceful CPU-only operation if absent):
- Imports the `4096B`-aligned `P`-arena and Backbone Arena directly via `VK_EXT_external_memory_host` (or allocates `HOST_VISIBLE | HOST_CACHED | DEVICE_LOCAL` UMA memory mapped into CPU address space) — **zero H2D/D2H copy commands ever recorded**.
- Pre-records reusable command buffers (2–4 fused dispatch regions per `2610.35336`, using `MonoMoE` `2609.04244` fused expert-major workgroups to avoid tile-padding waste).
- **Empirical Auto-Calibrated Crossover (`COPE` `2610.33404` + `2505.06461`):** At model open, a 5 ms micro-benchmark measures CPU AVX-VNNI/NEON matvec vs Vulkan subgroup matvec at $N=1, 4, 16, 64$. On devices where Vulkan queue submission latency (~15–40 µs) exceeds CPU matvec latency at $N=1$ (common on phones per `2505.06461` and Windows WDDM iGPUs), $N=1$ decode stays 100% on CPU while $N \ge N^*$ prefill dispatches to Vulkan!

---

## 5. Verification Gates & Non-Negotiable Determinism Contract

Following `FRESH_LLM_ENGINE_GAPS.md` and `ENGINE_MASTER_SPEC.md` §19.4 (`D1–D11`), no optimization ships without passing its pre-registered gate:

| Gate | Requirement | Pass Criterion |
|---|---|---|
| **Gate F0 (Device Contract)** | Enforce minimum hardware floor & self-describing telemetry | Refuse `<2 GB` free address space cleanly; emit `device_class`, ISA flags, RAM budget, `(n_logical, beta, slot_frac)` in every run JSON. |
| **Gate 0 (Tokenizer Parity)** | Exact BPE / SentencePiece / Byte-fallback parity | **100% bit-exact token ID match** against `llama.cpp` across multilingual, code, LaTeX, special-token, and edge-case UTF-8 corpus (`2610.21679`). |
| **Gate M0 (Roofline & I/O Bound)** | Hardware ceiling measurement before predictors (`D5`) | Measure raw NVMe/UFS QD1 & QD8 bandwidth, DRAM triad bandwidth, and compute `MoE-Lens` (`2504.09345`) theoretical max tok/s for the model+device. |
| **Gate A (Oracle Numerics)** | Resident forward accuracy (`beta = 0`) | F32 CPU reference & quantized kernels within pre-declared max-abs logit tolerance vs reference; greedy longest-common-prefix match across fixed prompt suite. |
| **Gate B (Determinism Contract)** | **Paged vs Resident on same backend** | **ZERO byte difference (`memcmp == 0`) on `route.bin` and `logits.bin`** across 100%, 50%, and 25% `P`-arena residency and 1 vs $N$ I/O threads (`EXPERT_CACHE_V0_1.md` §9). |
| **Gate C (End-to-End Paged)** | Constrained-budget MoE generation (`beta = 0`) | Greedy prefix parity vs `llama.cpp` under `<16 GB` laptop and `<12 GB` phone memory caps, reporting `(logical_agree, physical_hit, bytes_per_token, stall_ms)` separately (`D1`). |
| **Gate S (Quant & Routing Safety)** | Safety stability under low-bit / biased routing | Measure RTSI refusal template stability (`2606.10154`) and task-interface protection (`SafeStart` `2611.06147`) whenever `beta > 0` or sub-4-bit quant is active. |
