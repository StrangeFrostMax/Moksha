# Moksha (`v1.6.0`)

**Moksha** is a clean-sheet, demoscene-optimized **Orthodox C++20 (`-fno-exceptions -fno-rtti`)** GGUF inference engine built from scratch for disk-streamed Mixture-of-Experts (MoE) and Dense/Hybrid LLMs on **<16 GB RAM laptops** and **<12 GB RAM mobile phones** across **Linux, Windows, and Android** — with **zero Python**, **zero third-party runtime dependencies**, and **strictly zero `AVX-512` / `AMX` instructions**. The **engine** performs **zero heap allocations after `moksha_open()`**; the HTTP server is a heap-using *caller* of that engine and allocates per request (disclosed in [`docs/SERVER.md` §1](docs/SERVER.md#1-what-is-guaranteed)).

### 📖 New here? Read the **[User Guide (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md)**

**`v1.6.0` — activation-aware expert residency (closes four "partially aligned" papers).**
Three mechanisms from the MoE-offload literature are now measured code instead of a footnote, and
all three are **provably free**: they move *where an expert lives*, never *what is computed*, so
logits and the expert route trace stay **0-byte identical** (`Gate J`).

```bash
./build/bin/moksha --model 30b-a3b-q4k.gguf --slot-frac 0.2 \
  --expert-policy lease,victims,admission --expert-pins 2
```

* `victims` — slot eviction is ordered by an EMA of the router mass each expert actually receives,
  not by read age. **Measured 30% fewer cold reads (477 → 335) and 50.3 → 35.3 MiB less cold I/O**
  at 20% slot residency.
* `lease` — temporal reuse: an expert re-selected inside its residency lease is renewed, not
  re-read.
* `admission` — a cold miss worth less than the slot it would evict is streamed transiently; no
  eviction, no pollution.
* `--expert-pins K` — the K hottest experts per layer become non-evictable (bounded: ≤ 1/8 of the
  HOT region, so it can never starve the evictable pool).
* `moksha_route_digest()` — hand-written **SHA-256** over the exported route trace: a 32-byte
  reproducibility commitment any third party checks with `sha256sum`. Integrity, not attestation
  (stated plainly — see [§24.3](docs/USER_GUIDE.md#243-verifiable-route-digest-moksha_route_digest)).
* `DualBandPlanner` — measures where attention mass actually lives (near-window fraction, far
  budget, block sparsity, span) and now **feeds the recall index**: `moksha_kv_autotune_begin()`
  opens a bounded calibration window, `moksha_kv_autotune_suggest()` reports the sized far budget,
  and `moksha_set_kv_top_m()` applies it after open. **Nothing applies it automatically** — moving
  the budget changes logits, so it stays an explicit act like `--expert-substitute`. There is no
  CLI flag for it yet, so from a user's point of view `--kv-top-m` is still hand-set; `Gate P`
  holds the API contract.

New gate: **`Gate J`**. Details: [§24 of the guide](docs/USER_GUIDE.md#24-activation-aware-expert-residency-dual-band-planning--route-digests-v16).

**`v1.5.0` — OpenAI-compatible remote LLM server.** `moksha-serve` turns any GGUF checkpoint into
an OpenAI API endpoint that any SDK, LangChain, or editor plugin can use unmodified:

```bash
./build/bin/moksha-serve --model qwen3-8b-q4km.gguf --host 0.0.0.0 --port 8080 --api-key sk-local
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://your-host:8080/v1", api_key="sk-local")
print(client.chat.completions.create(model="qwen3-8b-q4km",
      messages=[{"role": "user", "content": "Hi"}]).choices[0].message.content)
```

`GET /health` · `GET /v1/models` · `POST /v1/completions` · `POST /v1/chat/completions` — with SSE
streaming (`data: [DONE]`), bearer auth, CORS, OpenAI-shaped errors, and **language-native chat
templating** (ChatML / Llama-3 / Llama-2 / Gemma / Phi-3) so chat completions actually work.
Still **zero dependencies**: hand-written HTTP/1.1, a hand-written RFC 8259 JSON parser, no TLS
library, no Python. Plain HTTP by design — terminate TLS in front (recipes included).
Full reference: **[`docs/SERVER.md`](docs/SERVER.md)**.

**`v1.4.0` additions (all implemented, gated, and documented):**

- **Elastic RAM up to any budget.** `ram_budget_bytes` is an unbounded `uint64_t`: `--ram-gb 192` is
  honoured exactly, and `--regime auto` flips to full zero-copy residency as soon as the model plus
  KV fits. There is no "small machine" ceiling in the planner.
- **800K–1M token contexts on small models.** `--ctx` is a `uint32_t` with **no artificial cap**;
  the only limits are host RAM and the checkpoint's own training window. A 7B model reaches a
  **1,048,576-token context in 15.3 GiB of `turbo4` KV** (10.9 GiB in `turbo3`), verified by
  `Gate H1–H5`, and a live 1M-token context opens and serves a 4K-token prefill (`Gate H8`).
  See [§7 of the guide](docs/USER_GUIDE.md#7-ultra-long-context-800k1m-tokens).
- **Pre-flight memory planning.** `--plan` / `moksha_plan_memory()` and `--suggest-ctx` /
  `moksha_suggest_ctx()` run the *same* planner `moksha_open()` uses, so a plan can never drift
  from what actually gets reserved (`Gate H4`, within one 4 KiB page).
- **Looped Transformer as an engine option.** `--loop N`, `--loop-layers N`, `--loop-renorm`,
  `--loop-mid`, `--loop-last` re-execute the block stack `N` times per token with **identical RAM,
  identical disk footprint, and per-pass drafter surrogates**; trailing layers run once
  (`Gate H7`).
- **`--prompt-file`** for prompts far beyond OS `ARG_MAX` (a 1M-token prompt is not an `argv`).

---

## Target Hardware Baseline

- **Laptop x86-64 Floor:** Intel Core Ultra 5 **235U** (Arrow Lake-U) and **135H** (Meteor Lake-H) — `AVX2`, `FMA3`, `F16C`, `BMI2`, and **256-bit VEX `AVX-VNNI` (`VPDPBUSD`)** with runtime CPUID fallback to pure `AVX2 + FMA3` (**0 `zmm` / `AVX-512` / `AMX` instructions verified via `objdump` CI gate**).
- **Mobile ARM64 Floor:** `ARMv8.2-A` / `ARMv9` (`NEON`, `DotProd` `SDOT`/`UDOT`, `I8MM` `SMMLA`/`USMMLA`) + Android NDK Bionic (`arm64-v8a`) + `mzCache` memory-pressure elasticity (`moksha_trim_memory`).
- **Zero-Copy UMA iGPU Co-Processor:** Dynamic runtime Vulkan 1.3 loader (`VK_EXT_external_memory_host`, zero build-time Vulkan SDK dependency) + pre-assembled SPIR-V 1.3 subgroup compute shader (`vk_spirv_gemm.h`, zero `glslang`/`shaderc` dependency) + empirical `COPE` CPU-vs-iGPU crossover scheduler.

---

## Core Architecture & Subsystems

1. **Static `4096B`-Aligned Virtual Arena (`src/core/arena.*`):** Single upfront reservation; `arena.freeze()` at the end of `moksha_open()` guarantees **zero heap allocations on the inference hot path** and enforces hard `Gate F0` RAM budgets.
2. **Asymmetric Hybrid Thread Pool (`src/core/topology.*`, `src/core/threadpool.*`):** P/E/LP-E core discovery, physical-core pinning (SMT excluded), spin-then-futex barrier, and lock-free atomic `fetch_add` micro-tile dispenser across GEMV, GEMM, ARD panel sweeps, and Gated DeltaNet heads.
3. **Hardened Cross-Platform OS PAL (`src/pal/`):**
   - **Linux & Android Bionic:** Raw `io_uring` syscall ring + worker-pool `pread` fallback + `O_DIRECT` / `POSIX_FADV_DONTNEED`.
   - **Windows x64:** Native Overlapped IOCP (`FILE_SKIP_COMPLETION_PORT_ON_SUCCESS` + `FILE_FLAG_NO_BUFFERING`) + `WaitOnAddress` + `MEM_RESET`.
   - **Strict DMA Safety:** Validates `4096B` sector alignment (`dst`, `offset`, `len`, and `offset + len <= file_size`) before direct I/O with automatic buffered tail fallback, exact `in_flight` tracking, and short/corrupt read propagation (`MOKSHA_ERR_IO`).
4. **Bounds-Verified GGUF v2/v3 Reader & Coalesced `.moksha.bp` Sidecars (`src/gguf/`, `tools/moksha_pack.cpp`):**
   - Zero-copy (`RESIDENT`) or zero-`mmap` (`PAGED_ASYNC`) GGUF parser with header-overlap and file-truncation guards plus weight-sensitive `quant_hash` binding.
   - First-class architecture support for **18+ modern MoE, Dense & Hybrid families**: **Qwen 3.8 Flash** (3:1 `Gated DeltaNet` + `conv1d` + projected $\alpha_t, \beta_t$ + QK-norm + gated shared expert), **DeepSeek V4 / V4.1 / V3 / R1** (`MLA` up to `head_dim=576` + Aux-Loss-Free `exp_probs_b.bias` + group-limited top-$K$ + `MTP`), **FLINT MoE** (adaptive variable-$K$ + null experts + `ReLU²`), **Llama-4** (`iRoPE` chunked SWA/NoPE + sigmoid MoE), **Qwen 3 / 3.5** (`NextN` MTP + PrismML Hadamard v2), **Kimi-K2**, **GLM-4.5 / GLM-5**, **MiniMax-M1 / M2**, **GPT-OSS**, **Step-3.5-Flash**, **Dots.llm1**, **Nemotron-H**, **Gemma 3 / 4**, **Llama-3**, **Mixtral**, and **OLMoE**.
   - **Unified MoE & Dense `.moksha.bp` Sidecar (`--sidecar`):** Packs MoE experts or Dense `Q4_0`/`Q4_K` FFN layers (`kBpFlagDenseFfn`) into `4096B`-aligned 1-extent Plane-0 (scales + 2-bit MSBs) + Plane-1 (2-bit LSBs) slabs with **unbiased `+1.5` checker-midpoint** Plane-0 reconstruction (`0.0` DC bias) and **100% bit-exact** in-place Plane-1 upgrade.
5. **22-Format Quantized SIMD Microkernels (`src/kernels/`):**
   - Full support across **`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `TQ1_0`, `TQ2_0`**, and **PrismML Bonsai `Q1_0`, `PQ1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`** + online Sylvester Walsh-Hadamard rotations (`hadamard_block_size`, `tied_output`, `gdn_v_grouped`).
   - Native x86 `AVX2` / VEX256 `AVX-VNNI` (`VPDPBUSD`, `VPSHUFB` LUTs, `BF16` GEMV/GEMM, NTA cold-stream loads) and ARM64 `NEON` / `SDOT` / `I8MM` (`Q8_K`/`Q8_0` SIMD quantizers, `Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` `SDOT` + `SMMLA`/`USMMLA` GEMV & batched GEMM).
   - Multi-word 256-panel exact-zero superblock skipping (`gemv_rows_mask256`, up to `k = 65,536`), L1D-resident 16-row `fused_gate_up` tiles, and `SwiGLU` / `SwiGLU-OAI` / `ReLU²` / gated & non-gated `GELU`.
6. **Dual-Regime `L`+`P` MoE Store & `DensePingPongStore` (`src/moe/`):**
   - **MoE `LogicalCache L` + `PhysicalStore P` (`INV-1..INV-10`):** Pure deterministic Prefetch-Steered Routing (`PSR`) + `Fate` (`l+1, l+2`) lookahead decoupled from `HOT + STAGE` physical DMA slots, adaptive cold-tail Plane-0 streaming (`--bp-tail-thresh`), and canonical ascending `expert_id` reduction — guaranteeing **0-byte logit & route diff (`Gate B`)** across `RESIDENT`, `PAGED_ASYNC`, and `TRIMMED`.
   - **Dense Ping-Pong Streaming (`DensePingPongStore`):** Pins prefix/strided/final alignment anchor FFNs in RAM while streaming interior Dense FFNs across two `4096B`-aligned Ping-Pong DMA buffers with **Cross-Step Keep-Busy** overlap across `LM_head`, sampling, and drafting — preserving **0-ULP parity (`Gate G1`)** even on unaligned `32B` GGUFs.
7. **Multi-Resolution SIMD `TurboQuant` (`turbo4` / `turbo3`) & `Roto4` / `Roto3` KV Cache (`src/kv/`):**
   - Exact-FP16 attention sinks + recent local window with transparent archival demotion into seeded sign-flip + orthogonal block-FWHT ($R = \frac{1}{\sqrt{c}} H S$, $R^{-1} = S \frac{1}{\sqrt{c}} H$) Gaussian Lloyd-Max codebooks (`roto4`, `turbo4`, `roto3`, `turbo3` w/ 1-bit `QJL` key residual).
   - Direct in-register AVX2 (`_mm256_permutevar8x32_ps` + `vpshufb`) and ARM64 NEON (`vqtbl1q_s8`) rotated-domain Q·K dot and V-madd Flash-Decode microkernels (zero scalar decode scratch on `roto4`/`turbo4`).
   - SWA circular ring with `+16` speculative slack (`Gate G4`), multi-threaded AVX2/NEON **Gated DeltaNet (`GDN`)** recurrence with exact speculative checkpoint/rollback, and sub-linear 64-bit POPCNT `KVFetch` (`--kv-top-m`).
8. **Activation Relevance Directory `ARD v0.2` (`src/ard/`):**
   - **`320`-Panel Bitset (`ArdPanelMask`, up to `81,920` FFN dims)**, zero-read cold startup on streamed layers, 1-pass Frobenius panel norms, parallel active-panel `w_down` GEMVs.
   - Three tracks with **different guarantees**, and they must not be described as one feature:
     **A** (`EXACT_ZERO`) is lossless (`0.0f` diff) and is what the gates measure; **B**
     (`CERT_FROBENIUS` / `STATELESS_GATE`) and **C** (`STATEFUL_UCB` + Horvitz-Thompson audit) are
     statistical screens and **change the output by design** (`ARD_V0_2_SPEC.md` §10).
     Measured: `off`/`exact`/`cert` produce identical greedy text; `gate`/`ucb` do not, and the
     route digest changes with them. On dense models ARD omits **zero** panels and cold I/O is
     unchanged, so ARD is **not** a low-RAM or I/O-reduction mechanism. See
     `docs/TEST_PLAN_AND_STATUS.md` §1.F6.
9. **Zero-I/O `RAM-Spine` Self-Speculative Drafter, Batched Verify & Drafter Refresh v3.1 (`src/vm/`):**
   - **4-Tier Drafter Hierarchy:** (1a) `NextN` full decoder block -> (1b) shared `MTP` head -> (2) zero-weight Prompt/Context Suffix N-Gram lookup -> (3) **`RAM-Spine` Zero-I/O Self-Speculative Drafter (`INV-2`: strictly `0 B` cold storage read during drafting)** combining resident Attention, pinned Anchor FFNs, online **Rank-4 Cosine-Weighted Secant Surrogates `(U_l, V_l)`** on streamed Dense layers, `try_peek_resident_expert` + frozen `LogicalCache` on paged MoE layers, and a **Lazy 64-Row `Q8_0` `LM_head` Cluster Shortlist** (`n_vocab >= 4096`).
   - **Single-Pass Batched $(K+1)$ Verification:** Unpacks each active MoE expert and each streamed Dense FFN layer **at most once** across all verify tokens (`parallel_gemm_gate_up` + `parallel_gemm` + `output_lm_head` GEMM) with Leviathan et al. lossless rejection sampling.
   - **Discard-Driven Drafter Refresh v3.1:** Non-blocking `W = 64` verified segment logger with `mlock` per-shard ephemeral DEKs, `.idx` index, `0600` **RFC 8439 ChaCha20-Poly1305 AEAD** encryption, and volatile crypto-shredding.

---

## Verification & Empirical Benchmark Scorecard (`v1.4.0`)

### 1. Multi-Platform CI & Verification Gate Matrix (`40/40` Suites Passing)

| Gate Suite | Binary | Core Invariants Verified | Status |
| :--- | :--- | :--- | :---: |
| **Gate F0 / 0 / M0** | `test_gate0_tokenizer` | Corrupt/truncated GGUF refusal, sub-floor RAM OOM guard, GPT-2 BPE UTF-8 exact round-trip, SplitMix64 `top-k`/`top-p`/`min-p`/`XTC`, `.moksha.bp` Q4_0 round-trip | **PASS** |
| **Gate A** | `test_gateA_kernels` | All **22** quant formats vs `FP64` scalar oracle (`cos = 1.0000000`), `RMSNorm`, Full/Partial/Scaled `RoPE`, `FWHT`, `SwiGLU`/`OAI`/`ReLU²`/`GELU`, `ARD v0.2` Tracks A & B | **PASS** |
| **Gate B** | `test_gateB_determinism` | `RESIDENT` vs `PAGED_ASYNC` vs `TRIMMED` (`0-byte` logit & route diff across 176 selections), lossless speculative verify, ChaCha20 `0600` crypto-shred | **PASS** |
| **Gate C** | `test_gateC_modern_moes` | Qwen 3.8 Flash `GDN`, DeepSeek V4 `MLA` (`d=576`), FLINT null-expert MoE, Llama-4 `iRoPE`, Kimi-K2, GLM-5, MiniMax-M2, GPT-OSS, Step-3.5, Dots1, `.moksha.bp` 1-extent `0-byte` diff | **PASS** |
| **Gate D** | `test_gateD_phase2_tasks` | Pre-assembled SPIR-V 1.3 UMA GEMM (`cos = 1.0000000`), adaptive cold-tail Plane-0/Plane-1 upgrade (`cos = 0.99787`), 64-bit POPCNT `KVFetch` (`16x` scan reduction, `cos > 0.9995`) | **PASS** |
| **Gate E** | `test_gateE_prism_qwen35` | PrismML Bonsai `Q1_0`/`PQ1_0`/`Q2_0`/`PQ2_0`/`PTQ1_0`, Hadamard v2 (`cos = 1.0000000`, `err = 1.03e-5`), Qwen 3.5 MoE `0-byte` diff, `NextN` MTP verify, 260-panel ARD | **PASS** |
| **KV Fidelity** | `test_kv_mrr` | FWHT $R / R^{-1}$ orthogonality (`d ∈ {64..256}`), Needle-in-a-Haystack `MRR = 1.0000` across `FP16`/`ROTO4`/`TURBO4`/`ROTO3`/`TURBO3`, 32B-unaligned Dense Ping-Pong `0-byte` diff | **PASS** |
| **Gate F** | `test_gateF_hardening` | GGUF header/extent hardening, weight-sensitive `quant_hash`, RFC 8439 ChaCha20-Poly1305 AEAD tamper refusal, odd-dim (`d=80`) KV safety, 80-panel ARD UCB certificate | **PASS** |
| **Gate G** | `test_gateG_dense_streaming` | 8L Dense Ping-Pong `0-ULP` parity, Dense `.moksha.bp` `0-ULP` full + unbiased `+1.5` Plane-0 (`55.6%` I/O) + tamper refusal, `RAM-Spine` **`INV-2` (`0 B` cold read)**, SWA (`win=8`) + GDN wrap rollback, `BF16` GEMM & 256-panel mask | **PASS** |
| **Gate H** | `test_gateH_elastic_context` | KV bytes linear in context to `1M` tokens (`8K→1M` within `0.8%` of `128x`), context-independent GDN/SWA KV, `plan_arena` == live arena within one `4 KiB` page, `moksha_suggest_ctx` monotone in RAM, `--kv-top-m` clamp at `1024`, **Looped Transformer** (`x1` vs `x3` at identical arena, with the arena delta pinned to unrolled program text rather than weights) + named missing-loop-tensor refusal, **Secant geometry covers every `(pass, layer)` key for `n=1..256`**, streamed looped decode is finite at `loops=1,2,8,32`, and **speculative verification is token-for-token lossless vs exact greedy at `loops=1,2,8,32`**, **live `1,048,576`-token context** open + KV allocation + 4 K-token prefill | **PASS** |
| **Gate I** | `test_gateI_openai_server` | Hand-written RFC 8259 JSON parser (escapes, surrogate pairs, 7 malformed bodies, depth bombs), five chat templates, real-socket HTTP parsing, every OpenAI route + status code, SSE chunk framing with JSON-valid payloads and `[DONE]`, **KV isolation across sequential requests** | **PASS** |
| **Gate J** | `test_gateJ_adaptive_policy` | SHA-256 vs 5 NIST vectors + chunk-boundary invariant, expert-policy heat/lease/admission/pin semantics, dual-band planner recovering a planted band structure, **0-byte logits and 0-byte route-trace diff across policy off/on/pins/25%-slots**, `moksha_route_digest` == `sha256sum` of the exported trace, and the measured **70% cold-read** win under slot pressure | **PASS** |
| **Gate K** | `test_gateK_vulkan_expert_affinity` | GPU half of activation-aware expert balancing: mirror budget math, **refusal to run approximate arithmetic without explicit opt-in**, clean disable on arena exhaustion, heat-ranked promotion with hysteresis, COPE batch crossover, CPU reference oracle vs independent naive implementation (`1.3e-11`), **expert-mirror dequantize verified bit-identical to the GGUF's own values (`K9`)**, **expert FFN geometry validated against real `ne[]` metadata (`K10`)**, forced fallback for unmirrored experts, and `--vulkan-uma on/off` **0-byte logit & route diff** with no ICD present. The device dispatch itself is tagged `MOKSHA_TODO_VULKAN_EXPERT` and **has never executed** | **PASS** |
| **Gate L** | `test_gateL_server_batching` | Multi-request server batching: 4 concurrent requests byte-identical to serial, join-window bypass for streaming, error paths, refusal on non-multiplexable models | **PASS** |
| **Gate M** | `test_gateM_batched_moe` | Batched MoE decode: logits bit-identical to the single-sequence path for every slot (`0.000e+00`), slot independence, width > top-k (slot-indexed workspace), dense path unaffected | **PASS** |
| **Gate N** | `test_gateN_expert_substitution` | Resident expert substitution: exactness on byte-identical twins (`0.000e+00`), both gates proven live by counter delta, prefill path gated, no lease leak, negative result on non-redundant experts | **PASS** |

- **CI Targets (`5/5` build; `4/5` execute the suites):** `Linux x86-64 (AVX2 + ASan/UBSan + Zero-AVX512/AMX)`, `Linux x86-64 (CMake + Ninja + VEX256 AVX-VNNI)`, `Linux ARM64 (NEON + SDOT + I8MM)`, `Windows x64 (MSVC C++20 + Overlapped IOCP)` — all four **run** the 35 suites. `Android NDK (arm64-v8a Bionic)` is a **cross-compile only**: it builds and asserts the binary is `ARM aarch64`, and executes nothing.

---

### 2. SIMD Microkernel Precision Scores (`Gate A` vs `FP64` Oracle)

| Formats | SIMD Backend vs `FP64` Cosine | Worst-Case `max_abs_err` |
| :--- | :---: | :---: |
| **`TQ1_0`** | **`1.0000000`** | **`0.000e+00`** |
| **`Q6_K`** | **`1.0000000`** | **`2.384e-07`** |
| **`Q4_0`, `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `TQ2_0`, `Q1_0`, `Q2_0`** | **`1.0000000`** | **`4.768e-07`** |
| **`Q5_0`, `PTQ1_0`** | **`1.0000000`** | **`7.153e-07`** |
| **`F32`, `F16`, `BF16`, `Q4_1`, `Q5_1`, `Q8_0`, `IQ4_NL`, `PQ1_0`, `PQ2_0`** | **`1.0000000`** | **`9.537e-07`** |

---

### 3. KV Cache Compression & Needle-in-a-Haystack Recall Scores (`test_kv_mrr`)

*(Includes exact-FP16 attention sinks + local window + compressed archival tier; live measured bytes and long-context Needle MRR)*

| KV Mode | Live KV Footprint | Effective Compression | Needle Recall (`MRR`) | Logit Cosine vs `FP16` |
| :--- | ---: | :---: | :---: | :---: |
| **`FP16`** | `532,480 B` | `1.00x` | **`1.0000`** | `1.000000` |
| **`ROTO4`** | `192,512 B` | **`2.77x`** (`3.56x` raw) | **`1.0000`** | **`0.995531`** |
| **`TURBO4`** | `180,224 B` | **`2.95x`** (`3.76x` raw) | **`1.0000`** | **`0.995410`** |
| **`TURBO3`** | `169,984 B` | **`3.13x`** (`4.57x` K / `5.12x` V raw) | **`1.0000`** | **`0.983033`** |
| **`ROTO3`** | `159,744 B` | **`3.33x`** (`4.57x` raw) | **`1.0000`** | **`0.983709`** |

---

### 4. Live Empirical Dense & Sparse MoE Scorecard (`moksha-bench --eval-matrix`)

*(Measured on 2-vCPU x86-64 `AVX2 + FMA3 + F16C` sandbox @ `ctx = 16,384`; `MaxErr` compares streamed Ping-Pong / Paged Async against 100% Resident at the same KV mode — confirming **exact `0.00e+00` streaming parity** across every configuration)*

#### A. Live 12-Layer Qwen3 Dense Model (`d=512`, `d_head=128`, `Q4_K`, `ctx=16,384`)

| Weight Loading Mode | KV Mode | Arena Used | Cold Read | Hit / Miss | `MaxErr` vs Resident | Cosine vs `FP16` | Decode (`2 vCPU`) |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | ---: |
| **Regular (`100%` Resident)** | `FP16` | `216.87 MB` | `0.00 MB` | `0/0` | **`0.00e+00`** | `1.000000` | `390.7 tok/s` |
| **Regular (`100%` Resident)** | `ROTO4` | `79.29 MB` | `0.00 MB` | `0/0` | **`0.00e+00`** | `0.982244` | `385.2 tok/s` |
| **Regular (`100%` Resident)** | `TURBO4` | `74.79 MB` | `0.00 MB` | `0/0` | **`0.00e+00`** | `0.985543` | `405.6 tok/s` |
| **Regular (`100%` Resident)** | `TURBO3` | `71.04 MB` | `0.00 MB` | `0/0` | **`0.00e+00`** | `0.944848` | `426.1 tok/s` |
| **Ping-Pong (`50%` Pinned)** | `TURBO4` | `69.92 MB` | `68.34 MB` | `100/8` | **`0.00e+00`** | `0.985543` | `333.4 tok/s` |
| **Ping-Pong (`25%` Pinned)** | `FP16` | `208.20 MB` | `102.52 MB` | `76/32` | **`0.00e+00`** | `1.000000` | `291.1 tok/s` |
| **Ping-Pong (`25%` Pinned)** | `TURBO4` | **`66.12 MB`** | `102.52 MB` | `72/36` | **`0.00e+00`** | `0.985543` | `286.1 tok/s` |
| **Ping-Pong (`0%` Pure 2-Slot)** | `ROTO4` | **`66.82 MB`** | `136.69 MB` | `84/24` | **`0.00e+00`** | `0.982244` | `245.1 tok/s` |

- **Dense `.moksha.bp` Full (`Plane-0 + Plane-1`):** `MaxErr vs Resident = 0.00e+00` (`Cos = 1.000000`, 1-extent `4096B` DMA).
- **Dense `.moksha.bp` Plane-0 MSB Mode:** Cuts cold I/O from `102.52 MB` -> **`56.95 MB` (`55.6%` I/O — `44.4%` bandwidth saved)**.
- **`RAM-Spine` Self-Speculative Drafter (`K = 3`):** **`0 B` cold bytes read during drafting (`INV-2`)**; Cross-Step Keep-Busy + batched verify yielded **`0` stall misses** across `4` verified tokens.

#### B. Live 8-Layer × 16-Expert Sparse MoE Model (`Top-2`, `d=512`, `ctx=16,384`)

| MoE Residency Mode | KV Mode | Arena Used | Cold Read | `MaxErr` vs Resident | Cosine vs `FP16` | Decode (`2 vCPU`) | Tight-RAM Max Context (`152 MiB` Cap) |
| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: |
| **Regular (`100%` Experts)** | `FP16` | `223.77 MB` | `62.65 MB` | **`0.00e+00`** | `1.000000` | `136.8 tok/s` | `4,096` tokens |
| **Regular (`100%` Experts)** | `TURBO4` | `129.05 MB` | `60.12 MB` | **`0.00e+00`** | **`0.990991`** | `153.9 tok/s` | — |
| **Paged (`25%` Experts)** | `FP16` | `163.02 MB` | `76.57 MB` | **`0.00e+00`** | `1.000000` | `131.6 tok/s` | `8,192` tokens (`2x`) |
| **Paged (`25%` Experts)** | `TURBO4` | **`68.30 MB`** | `72.77 MB` | **`0.00e+00`** | **`0.990991`** | **`139.4 tok/s`** | **`32,768` tokens (`8x`)** |

#### C. Production-Scale Memory & Max-Context Capabilities (`KvCache::estimate_arena_bytes`)

| Production Checkpoint | Baseline (`100% Resident + FP16 KV`) | Moksha (`25% Pinned/Paged + TURBO4 KV`) | Moksha Pure 2-Slot (`0% Pin + TURBO4`) | Max Context Unlocked |
| :--- | :--- | :--- | :--- | :--- |
| **8B Dense `Q4_K_M`** (`4.83 GiB`, `6 GB` cap) | `5.46 GiB` @ `4K` / `9.01 GiB` @ `32K` (`8K` max) | **`2.93 GiB`** @ `4K` / **`4.98 GiB`** @ `64K` | **`2.14 GiB`** @ `4K` / **`4.19 GiB`** @ `64K` | **`8K` → `64K` (`8x`)** |
| **14B Dense `Q4_K_M`** (`8.60 GiB`, `8 GB` cap) | `9.38 GiB` @ `4K` (**OOM**) | **`4.62 GiB`** @ `4K` / **`7.18 GiB`** @ `64K` | **`3.08 GiB`** @ `4K` / **`5.65 GiB`** @ `64K` | **`OOM` → `64K`** |
| **27B Dense `Q4_K_M`** (`15.30 GiB`, `12 GB` cap) | `16.57 GiB` @ `4K` (**OOM**) | **`7.57 GiB`** @ `4K` / **`11.67 GiB`** @ `64K` | **`4.69 GiB`** @ `4K` / **`8.79 GiB`** @ `64K` | **`OOM` → `64K`** |
| **30B-A3B MoE `Q4_K`** (`16.80 GiB`, `10 GB` cap) | `17.38 GiB` @ `4K` (**OOM**) | **`5.63 GiB`** @ `4K` / **`8.81 GiB`** @ `128K` | — | **`OOM` → `128K`** |

---

## Build, Benchmark & CLI Usage

### 1. Build & Run All Verification Suites

```bash
# GNU Make (Linux / macOS)
make -j$(nproc)
make check
make check-asan
./build/bin/moksha-bench --synthetic --pp 16 --tg 16
./build/bin/moksha-bench --eval-matrix
./scripts/run_real_gguf_gates.sh --selftest

# CMake (Linux / Windows MSVC / Android NDK)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 2. Pack Coalesced `4096B` `.moksha.bp` Sidecars (MoE or Dense `Q4_0` / `Q4_K`)

```bash
# Transcodes MoE experts or Dense FFN matrices into 1-extent Plane-0 + Plane-1 slabs
./build/bin/moksha-pack --in model.gguf --out model.moksha.bp
```

### 3. Run Sub-RAM Inference (`moksha`)

```bash
# Paged MoE or Ping-Pong Dense with Turbo4 KV, .moksha.bp sidecar & RAM-Spine speculation
./build/bin/moksha \
  --model model.gguf \
  --sidecar model.moksha.bp \
  --regime paged \
  --slot-frac 0.25 \
  --kv turbo4 \
  --kv-top-m 64 \
  --prompt "Explain flash-decoded Hadamard KV caches:" \
  --max-tokens 256
```

### 4. Plan Before You Allocate (`--plan` / `--suggest-ctx`)

```bash
# Exact peak footprint for a given context and budget (same planner moksha_open() uses)
./build/bin/moksha --model model.gguf --plan --ctx 1048576 --kv turbo4 --ram-gb 24

# Largest context this checkpoint + KV mode fits in the budget (stdout = one integer)
./build/bin/moksha --model model.gguf --suggest-ctx --kv turbo4 --ram-gb 24
```

### 5. Scale RAM Up: 800K–1M Token Context

`--ctx` is a `uint32_t` and `ram_budget_bytes` is an unbounded `uint64_t`; nothing in the planner
caps either. Only the KV cache grows with context.

| Checkpoint | `turbo4` KV per token | 800K tokens | 1M tokens |
| :--- | ---: | ---: | ---: |
| **8B Dense** (32L, 8 KV heads × 128) | `35.0 KiB` | `26.7 GiB` | `35.0 GiB` |
| **7B Dense** (28L, 4 KV heads × 128) | `15.3 KiB` | `11.7 GiB` | `15.3 GiB` |
| **7B Dense** (`turbo3`) | `14.2 KiB` | `10.9 GiB` | `14.2 GiB` |
| **Hybrid GDN stack** | `0` | `0` | `0` |

```bash
# 7B checkpoint, 1M-token context, 24 GiB budget, sparse recall, long prompt from file
./build/bin/moksha --model 7b-q4km.gguf --prompt-file corpus.txt \
  --ctx 1048576 --ram-gb 24 --kv turbo4 --kv-top-m 256 --regime resident
```

`Gate H1–H8` assert this envelope: KV bytes are linear in context (no cliffs or caps), pure
GDN/SWA stacks are context-independent, the planner's answer equals the arena `open()` actually
reserves, and a **live 1,048,576-token context opens, allocates its KV, and runs a 4K-token
prefill** — a real context, not planner arithmetic.

**`--kv-top-m` is how long contexts stay fast.** Measured on a 17 K-token prompt: `--kv-top-m 64`
gives `820 tok/s` prefill / `467 tok/s` decode, while `--kv-top-m 0` (dense attention over the
whole history) gives `125 tok/s` / `63 tok/s` — a `6.6x`/`7.5x` penalty. Use `64`–`512` past
~8 K tokens. Quality beyond a checkpoint's training window is a model property, not an
engine cap — the guide says so explicitly.

### 6. Serve It as an OpenAI API (`moksha-serve`)

```bash
# Any OpenAI SDK / LangChain / editor plugin can now talk to this
./build/bin/moksha-serve --model model.gguf --host 0.0.0.0 --port 8080 --api-key sk-local

curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-local" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

`GET /health` (no auth) · `GET /v1/models` · `GET /v1/models/{id}` · `POST /v1/completions` ·
`POST /v1/chat/completions`. Real SSE streaming, bearer auth, CORS, OpenAI-shaped errors, and
per-family chat templating (ChatML / Llama-3 / Llama-2 / Gemma / Phi-3). `POST /v1/embeddings`
returns an honest `501` — the engine has no embedding head.

Zero new dependencies: hand-written HTTP/1.1 + RFC 8259 JSON, no TLS library, no Python. The
server is plain HTTP, so terminate TLS in front (Caddy/nginx recipes and the full endpoint
reference are in [`docs/SERVER.md`](docs/SERVER.md)). Every engine flag works under it —
`--ram-gb`, `--kv-top-m`, `--sidecar`, `--loop`, 1M-token contexts.

### 7. Looped Transformer Mode (`--loop`)

Re-execute the same block stack `N` times per token — deeper effective depth with **identical RAM
and identical disk footprint**:

```bash
# 4-layer checkpoint executed 8x per token
./build/bin/moksha --model tiny-4l.gguf --loop 8 --max-tokens 128

# Loop Scaling: first 6 layers recurred 4x, trailing layers run once, learned phase scales
./build/bin/moksha --model looped.gguf --loop 4 --loop-layers 6 \
  --loop-mid loop_mid_scale.weight --loop-last loop_final_scale.weight --loop-renorm
```

`--loop`, `--loop-layers`, `--loop-renorm`, `--loop-mid`, `--loop-last` are also available as
`moksha_config_t` fields (`loop_count`, `loop_mid_layers`, `loop_renorm`, `loop_mid_weight`,
`loop_last_weight`); `moksha_effective_layers()` and the `--plan` "Loop unroll" field report the
effective passes per token.

---

## Architecture & Specification Documents

1. **[`docs/TEST_PLAN_AND_STATUS.md`](docs/TEST_PLAN_AND_STATUS.md)** — **Known failures, unverified claims, and a tiered test methodology you can run on a laptop in ~15 minutes.** Read this before trusting any status claim.
2. **[`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)** — **Start here.** Build, pack, run, every file extension, every CLI/ABI option, ultra-long context (800K–1M), elastic RAM, looped transformer, telemetry, troubleshooting.
3. **[`docs/SERVER.md`](docs/SERVER.md)** — OpenAI-compatible server: endpoint matrix, request fields, chat templating, SDK/curl examples, TLS-proxy recipes, concurrency model, and the not-implemented matrix.
4. **[`docs/ARCHITECTURE_PLAN.md`](docs/ARCHITECTURE_PLAN.md)** — Complete system architecture, Layer 1–5 design & Gate F0–I contracts.
5. **[`docs/MERITS_APPROACH_AND_LIMITATIONS.md`](docs/MERITS_APPROACH_AND_LIMITATIONS.md)** — Roofline bandwidth math, MoE & 27B Dense regime comparisons, and physical/algorithmic guardrails.
6. **[`docs/ARD_V0_2_SPEC.md`](docs/ARD_V0_2_SPEC.md)** — Activation Relevance Directory (`ARD v0.2`) Track A/B/C specification.
7. **[`docs/DRAFTER_REFRESH_SPEC.md`](docs/DRAFTER_REFRESH_SPEC.md)** — Discard-Driven Offline Drafter Refresh (`v3.1`, RFC 8439 ChaCha20-Poly1305 AEAD).
8. **[`docs/DENSE_STREAMING_SPEC.md`](docs/DENSE_STREAMING_SPEC.md)** — Unified Information-Proportional MoE & Dense Execution (`DensePingPongStore`, Split-Plane Bitplanes & `RAM-Spine`).
9. **[`docs/LARGE_MODEL_FEASIBILITY.md`](docs/LARGE_MODEL_FEASIBILITY.md)** — **Can a 100 GB dense or 400 GB MoE run on a 16 GB laptop?** Measured bandwidth, the arithmetic that answers it, and what actually binds (spoiler: bytes read per token, not RAM).
10. **[`docs/BUILD_ROADMAP.md`](docs/BUILD_ROADMAP.md)** — Clean-room source tree layout & completed Phase 1–7 engineering milestones.
11. **[`docs/LOOP_PLACEMENT.md`](docs/LOOP_PLACEMENT.md)** — Where the recurrence goes: why a mid-band window is the placement the literature supports, block vs per-layer iteration for MoE, and K/V replay. Includes what is measured and what is not.
12. **[`docs/KV_PER_HEAD_BUDGETS.md`](docs/KV_PER_HEAD_BUDGETS.md)** — Per-head KV recall budgets: why one scalar for the whole model was wrong, and what the sweep measures.
13. **[`docs/MOE_TRANSITION_PREDICTOR.md`](docs/MOE_TRANSITION_PREDICTOR.md)** — MoE-Infinity-style sequence-transition expert prediction: training-free, bounded, bit-exact — and exactly what is and is not measured.
14. **[`docs/KV_QUANTISATION_AXIS.md`](docs/KV_QUANTISATION_AXIS.md)** — Why KIVI's per-channel-K / per-token-V split is already subsumed by the FWHT rotation, with the measurements.
15. **[`docs/HARDWARE_TARGETS.md`](docs/HARDWARE_TARGETS.md)** — Exactly which machines this engine runs on, what AVX-512/AMX refusal costs, and why 8088/RV32/32-bit are architecturally out of reach rather than merely unoptimised.
16. **[`docs/STRATA_REVIEW.md`](docs/STRATA_REVIEW.md)** — The two unrelated things called Strata: a KV-cache I/O paper that does not apply here, and the C++ engine whose code exposed a real defect — our lookahead was predicting each layer from a residual its router never sees.
17. **[`docs/KRAKEN_X_REVIEW.md`](docs/KRAKEN_X_REVIEW.md)** — What Kraken-x's "RISC-V CPU thingy" actually is (an interpreter, not a target), why `expert_cpu` is already our Regime A, and the TQ1_0 ternary kernel it exposed here: 2.8×, bit-faithful, mutant-tested.
18. **[`docs/UPLOAD_TRIAGE.md`](docs/UPLOAD_TRIAGE.md)** — Triage of eleven uploaded drafts: all superseded, none applied, and why the dense-slab sketches were not dropped into `src/`.
