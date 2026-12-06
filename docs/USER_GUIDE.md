# Moksha User Guide (`v1.5.0`)

Everything you need to **build**, **pack**, **run**, **scale**, and **embed** Moksha — a clean-sheet
Orthodox C++20 GGUF inference engine for disk-streamed MoE, Dense, and Hybrid (Gated DeltaNet /
MLA / SWA) LLMs.

> **Reading order.** [1. Quickstart](#1-quickstart-in-five-minutes) gets a model talking.
> [4. File formats](#4-file-formats-and-extensions) tells you what every extension means.
> [7. Ultra-long context](#7-ultra-long-context-800k1m-tokens) is the 800K–1M-context playbook.
> [11. CLI reference](#11-cli-reference) is the complete flag list.
> [23. OpenAI-compatible server](#23-openai-compatible-server-moksha-serve) turns any checkpoint
> into a remote LLM endpoint (full reference in [`docs/SERVER.md`](SERVER.md)).

---

## Table of contents

1. [Quickstart in five minutes](#1-quickstart-in-five-minutes)
2. [Building](#2-building-linux-macos-windows-android)
3. [Hardware floors and what they mean](#3-hardware-floors-and-what-they-mean)
4. [File formats and extensions](#4-file-formats-and-extensions)
5. [The `.moksha.bp` sidecar workflow](#5-the-mokshabp-sidecar-workflow)
6. [Running models across regimes](#6-running-models-across-regimes-and-flags)
7. [Ultra-long context: 800K–1M tokens](#7-ultra-long-context-800k1m-tokens)
8. [Elastic RAM: scaling *down* and scaling *up*](#8-elastic-ram-scaling-down-and-scaling-up)
9. [Memory planning (`--plan`, `--suggest-ctx`)](#9-memory-planning---plan---suggest-ctx)
10. [Looped Transformer mode](#10-looped-transformer-mode)
11. [CLI reference](#11-cli-reference)
12. [KV cache modes](#12-kv-cache-modes)
13. [Speculative decoding & the RAM-Spine drafter](#13-speculative-decoding--the-ram-spine-drafter)
14. [ARD v0.2 activation skipping](#14-ard-v02-activation-skipping)
15. [Drafter Refresh v3.1 logs](#15-drafter-refresh-v31-logs)
16. [JSONL telemetry](#16-jsonl-telemetry)
17. [Vulkan UMA iGPU](#17-vulkan-uma-igpu)
18. [Embedding Moksha (C ABI)](#18-embedding-moksha-c-abi)
19. [Benchmarking](#19-benchmarking)
20. [Troubleshooting](#20-troubleshooting)
21. [Known limits and honest caveats](#21-known-limits-and-honest-caveats)
22. [Research backlog mapped to Moksha subsystems](#22-research-backlog-mapped-to-moksha-subsystems)
23. [OpenAI-compatible server (`moksha-serve`)](#23-openai-compatible-server-moksha-serve)
24. [Activation-aware residency, dual-band planning & route digests (v1.6)](#24-activation-aware-expert-residency-dual-band-planning--route-digests-v16)
25. [Dynamic depth / early exit (v1.8)](#25-dynamic-depth--early-exit-v18)
26. [Checkpoint contracts: refused or executed (v1.9)](#26-checkpoint-contracts-refused-or-executed--never-silently-half-run-v19)
27. [Falcon-H1 and Bitnet vs the reference implementation (v1.10)](#27-falcon-h1-and-bitnet-re-examined-against-the-reference-implementation-v110)

---

## 1. Quickstart in five minutes

```bash
git clone https://github.com/StrangeFrostMax/Moksha && cd Moksha
make -j"$(nproc)"                     # builds engine, CLI, packer, bench, and all gates
make check                            # 42/42 verification suites (Gate 0 .. Gate AN)

# 1) Run a GGUF checkpoint that fits in RAM
./build/bin/moksha --model qwen3-8b-q4km.gguf --prompt "Explain Hadamard KV caches:" --max-tokens 128

# 2) Ask what this model needs, before you run it
./build/bin/moksha --model qwen3-8b-q4km.gguf --plan --ctx 32768
./build/bin/moksha --model qwen3-8b-q4km.gguf --suggest-ctx --ram-gb 8

# 3) Build a coalesced / bitplane sidecar, then stream from it
./build/bin/moksha-pack --in qwen3-8b-q4km.gguf --out qwen3-8b-q4km.moksha.bp
./build/bin/moksha --model qwen3-8b-q4km.gguf --sidecar qwen3-8b-q4km.moksha.bp \
                   --regime paged --slot-frac 0.25 --kv turbo4 --max-tokens 128

# 4) A long-document prompt (bypasses the OS argv limit)
./build/bin/moksha --model qwen3-8b-q4km.gguf --prompt-file book.txt --ctx 262144 --kv turbo4
```

Three binaries are produced in `build/bin/`:

| Binary | Purpose |
| :--- | :--- |
| `moksha` | Run a model: prompt in, tokens out, memory plan, telemetry. |
| `moksha-pack` | Convert a GGUF into a `.moksha.bp` sidecar (coalesced or 2-plane bitplane). |
| `moksha-bench` | Roofline probe, synthetic/sidecar scorecards, and production memory projections. |
| `moksha-serve` | OpenAI-compatible HTTP server (§23). Linux/Android only. |

---

## 2. Building (Linux, macOS, Windows, Android)

### 2.1 Requirements

* A C++20 compiler (`g++ >= 11`, `clang++ >= 14`, or MSVC 2022).
* No Python, no CMake required, no third-party libraries, no package manager.
* `CMake >= 3.20` + Ninja only if you prefer the CMake flow (also required for Android NDK).

### 2.2 GNU Make (Linux / macOS / MSYS2)

```bash
make -j"$(nproc)"        # engine + tools + tests
make check               # run the gate suites
make check-asan          # ASan + UBSan variant of the same suites
```

Makefile knobs: `CXX=clang++`, `OPT_FLAGS="-O2"`, `BUILD_DIR=build-clang`, `EXTRA_CXXFLAGS=...`.

### 2.3 CMake + Ninja (Linux / Windows / Android)

```bash
# Linux / macOS
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# Windows x64 (MSVC, zero exceptions, zero RTTI)
cmake -B build-win64 -A x64
cmake --build build-win64 --config Release -j 4
ctest --test-dir build-win64 -C Release --output-on-failure

# Android arm64-v8a (NDK r26+)
cmake -B build-android \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DCMAKE_BUILD_TYPE=Release
cmake --build build-android -j"$(nproc)"
adb push build-android/bin/moksha /data/local/tmp/ && adb shell /data/local/tmp/moksha --help
```

### 2.4 Architectural guarantees enforced by CI

* **Zero `AVX-512` / `AMX`**: `objdump -d` must find no `zmm`, `tdpbssd`, `tileloadd`, `tilestored`.
* **Zero exceptions / RTTI**: `-fno-exceptions -fno-rtti` (MSVC: `/EHs-c- /GR-`).
* **Zero hot-path heap**: the `StaticArena` is frozen at the end of `moksha_open()`.
* **16 gate suites** (`Gate 0` … `Gate N`) on 5 CI targets: Linux x86-64 AVX2, Linux x86-64
  AVX-VNNI (CMake/Ninja), Linux ARM64 NEON/I8MM, Windows MSVC, Android NDK.

---

## 3. Hardware floors and what they mean

Moksha's RAM envelope is **elastic**, not capped. The floor is the *target* for sub-RAM
operation; the ceiling is whatever RAM you have.

| Tier | Example hardware | What it is for |
| :--- | :--- | :--- |
| Phone | `ARMv8.2-A`/`ARMv9`, `< 12 GB` | Paged MoE, `turbo3` KV, `mzCache` pressure trimming |
| Laptop | Intel 135H / 235U (`AVX2`+`AVX-VNNI`), `< 16 GB` | Sub-RAM 27B Dense / 30B-A3B MoE streaming |
| Desktop / workstation | 32–256 GB, any AVX2 or NEON CPU | Resident models, 800K–1M token contexts |
| iGPU co-processor | Vulkan 1.3 UMA (`Xe-LPG`, Adreno, Mali) | Optional offload via `--vulkan-uma` |

The engine never asks "is this a small machine?" — it asks "what budget do I have?".
`--ram-mb 0` (the default) auto-detects usable RAM; any positive value is honoured exactly,
including budgets above 100 GB.

---

## 4. File formats and extensions

Moksha reads two binary formats and writes four kinds of files. There are no hidden caches and
no derived artefacts you cannot regenerate.

| Extension | Direction | What it is | Produced by | Consumed by |
| :--- | :--- | :--- | :--- | :--- |
| `.gguf` | in | GGUF v2/v3 checkpoint: metadata KV + tensor table + quantized weights. | `llama.cpp` / HF converters (external) | `moksha`, `moksha-pack`, `moksha-bench` |
| `.moksha.bp` | in/out | Moksha sidecar: `4096B`-aligned coalesced expert/Dense-FFN records, optionally split into 2 bitplanes. Built from one `.gguf`. | `moksha-pack` | `moksha --sidecar` |
| `shard_%06u.enc` | out | Drafter Refresh v3.1 encrypted verified-segment shard (ChaCha20-Poly1305, 256 MiB rotation). | `moksha --drafter-log <dir>` | offline trainer / verifier reader |
| `shard_%06u.idx` | out | Fixed-record index for a `.enc` shard (`seg_id`, `seq_id`, `start_pos`, `len`, `byte_offset`, `record_bytes`). | `moksha --drafter-log <dir>` | offline trainer / verifier reader |
| `shard_%06u.dek` | out | Per-shard KEK-wrapped ephemeral data key, mode `0600`. Deleting it crypto-shreds the shard. | `moksha --drafter-log <dir>` | `read_and_decrypt_segment()` |
| `.jsonl` | out | Self-describing telemetry: one JSON object per line, `schema_version` `"1.2"`. | `moksha --telemetry <file>` | any JSON-lines tool |

**There is no `.moksha.kv` cache file and no session state on disk.** KV cache, recall index,
secant surrogates, and expert slots live in the frozen `StaticArena` for the lifetime of a
`moksha_context_t` and vanish with it.

### 4.1 `.gguf`

Anything `llama.cpp` can quantize, Moksha can stream. Supported tensor formats (22):
`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `Q2_K`, `Q3_K`,
`Q4_K`, `Q5_K`, `Q6_K`, `TQ1_0`, `TQ2_0`, and PrismML Bonsai `Q1_0`, `PQ1_0`, `Q2_0`, `PQ2_0`,
`PTQ1_0`. Architectures: Qwen 2/3/3-MoE/3.5/3.5-MoE/3.8-Flash/Next, DeepSeek V2/V3/V4/V4.1/R1,
Kimi-K2, GLM-4.5/5, MiniMax-M1/M2, GPT-OSS, Step-3.5-Flash, Dots.llm1, Nemotron-H, Llama-3/4,
Gemma 2/3/4, FLINT MoE, Mixtral, OLMoE, and hybrid GDN/SWA variants of the above.

### 4.2 `.moksha.bp`

A byte-exact re-layout of one GGUF, not a requantization. Header (`BitplaneFileHeader`) is
`magic "MOKSHABP"`, version `2`, flags, `model_hash`, `quant_hash`, layer/expert counts, and
`4096B`-aligned `slot_bytes` / `plane0_bytes` / `data_offset`. Per-entry descriptors follow,
then `4096B`-aligned records.

* **MoE models** — one record per `(layer, expert)` coalescing the `(gate, up, down)` slice triple.
* **Dense models** — one record per layer coalescing the `Q4_0`/`Q4_K` FFN triple
  (flag `kBpFlagDenseFfn`).
* **Two-plane mode** — each record splits into **Plane 0** (scales + top 2 MSB bits, ~53 % of
  bytes) and **Plane 1** (2 LSB bits, ~47 %). Plane 0 alone reconstructs an unbiased 2-bit value
  using the `+1.5` checker-midpoint rule (zero DC bias); Plane 1 upgrades to 100 % bit-exact
  4-bit in place, without re-reading Plane 0.

The sidecar is bound to the checkpoint by `model_hash` + `quant_hash`. Using a sidecar built
from a different file fails `moksha_open()` with `MOKSHA_ERR_IO` and a explicit error string —
it is never silently ignored.

---

## 5. The `.moksha.bp` sidecar workflow

### 5.1 When you want one

| Situation | Recommendation |
| :--- | :--- |
| Model streams from NVMe (Regime B) | **Build it.** Coalescing turns 3 scattered reads per expert into 1 aligned extent. |
| You want free I/O savings on cold tails | **Build it, then `--bp-tail-thresh`** (Plane-0 MSB streaming). |
| Model is fully resident in mapped RAM | Optional; adds nothing for zero-copy execution. |
| Disk has spare space < model size | Two-plane mode writes ~1.0x the raw expert bytes; coalesce-only is the same total. |

### 5.2 Build it

```bash
# Two-plane bitplane sidecar (default): Plane 0 MSB + Plane 1 LSB
./build/bin/moksha-pack --in model.gguf --out model.moksha.bp

# Coalesce only: 4096B-aligned contiguous records, no plane split
./build/bin/moksha-pack --in model.gguf --out model.coalesced.moksha.bp --coalesce-only
```

`moksha-pack` auto-detects the layout: MoE `*_exps.*` / per-expert `ffn_{gate,up,down}.<e>.*`
tensors, or Dense `Q4_0`/`Q4_K` FFN triples. Output reports which mode was written:

```
[moksha-pack] Successfully wrote 'model.moksha.bp' (mode: 2-plane MSB+LSB)
```

Only 4-bit block formats carry meaningful bitplanes (`Q4_0`, `Q4_K`). Other formats are
coalesced into aligned contiguity without a plane split.

### 5.3 Use it

```bash
# Full 4-bit precision, streamed from the sidecar
./build/bin/moksha --model model.gguf --sidecar model.moksha.bp \
                   --regime paged --slot-frac 0.25 --kv turbo4

# Adaptive cold tail: read only Plane-0 MSB when the routing weight is below the threshold
./build/bin/moksha --model model.gguf --sidecar model.moksha.bp \
                   --regime paged --slot-frac 0.25 --kv turbo4 --bp-tail-thresh 0.35
```

`--bp-tail-thresh <f>` (`0` = disabled, full 4-bit) routes low-weight experts through the
Plane-0-only path. Measured on the dense reference model: cold I/O drops from `102.52 MB` to
`56.95 MB` (`55.6 %` of the bytes, cosine `0.99787` against full precision). Full 4-bit
(Plane 0 + Plane 1) is byte-identical to the original GGUF (`MaxErr = 0.00e+00`).

### 5.4 Verify the sidecar before trusting it

```bash
./build/bin/moksha-bench --eval-matrix | sed -n '/LIVE v3.1 DENSE/,/RAM-Spine/p'
```

This builds a sidecar from a synthetic model, replays it through the engine, and prints the
`MaxErr` / cosine / cold-read numbers for full and Plane-0-only modes.

---

## 6. Running models across regimes and flags

Moksha has exactly two execution regimes, and `--regime auto` picks one for you.

| Regime | `--regime` | Memory model | Best for |
| :--- | :--- | :--- | :--- |
| **A — Resident** | `resident` | Zero-copy `mmap` of the GGUF; arena only holds KV + scratch. | Model fits comfortably in RAM; maximum tok/s. |
| **B — Paged async** | `paged` | `4096B`-aligned `O_DIRECT`/IOCP DMA slots; unpinned weights stay on NVMe. | Model larger than RAM; sub-16 GB laptops and phones. |
| **Auto** | `auto` (default) | Resident if `file + KV + scratch <= 75 %` of usable RAM (or the explicit budget), else paged. | You do not want to think about it. |

### 6.1 The three knobs that matter

```bash
./build/bin/moksha --model model.gguf \
  --regime paged \        # force streaming
  --slot-frac 0.25 \      # pin 25 % of experts / Dense FFN layers in RAM, stream the rest
  --kv turbo4             # KV compression mode
```

* `--slot-frac` `0.0` = auto, `0.005` = pure 2-slot Ping-Pong (minimum RAM), `1.0` = pin everything.
  It works on **dense** models as well as MoE: a partial dense residency is bit-exact against a full
  arena (0-byte logit diff) while using less, which is what Gate KV-MRR asserts.
  **Note the regime interaction, which surprises people:** any value strictly between 0 and 1 forces
  `PAGED_ASYNC`, and the streaming plan reserves *more* than full residency does (measured on the
  90M fixture: `--plan` reports 112.26 MiB resident vs 128.93 MiB paged). So on a machine with RAM
  to spare, a partial fraction makes the arena **bigger** — it buys you streaming, not a smaller
  reservation. Use it when the checkpoint does not fit, not when it does. `--plan` shows which
  regime a given fraction will select before you commit to it.
* `--kv` trades KV fidelity for context: see [§12](#12-kv-cache-modes).
* `--kv-top-m N` makes long-context attention sub-linear (see [§7](#7-ultra-long-context-800k1m-tokens)).

### 6.2 MoE versus Dense

**MoE** (`--slot-frac` = fraction of the expert pool): 1-expert-per-slot HOT + STAGE arena, LFU
with aging, prefetch-steered routing lookahead. Logit and route traces are **byte-identical**
across `resident`, `paged`, and post-`moksha_trim_memory()` runs (`Gate B`).

**Dense** (`--slot-frac` = fraction of FFN layers pinned): prefix/strided/final FFN anchors stay
resident, interior layers stream through two Ping-Pong slots with cross-step keep-busy overlap.
Output is `0-ULP` identical to fully resident (`Gate G1`).

### 6.3 Typical invocations

```bash
# Sub-RAM 30B-A3B MoE on a 10 GB laptop
./build/bin/moksha --model 30b-a3b-q4k.gguf --sidecar 30b-a3b-q4k.moksha.bp \
  --regime paged --slot-frac 0.25 --kv turbo4 --ctx 131072 --max-tokens 256

# Phone-class run (ARM64): smallest pinned footprint, ternary KV
./build/bin/moksha --model 8b-q4km.gguf --regime paged --slot-frac 0.005 --kv turbo3 \
  --threads 4 --io-threads 1 --ctx 32768

# Workstation: everything resident, huge context, sparse recall
./build/bin/moksha --model 8b-q4km.gguf --regime resident --ram-gb 64 --ctx 1048576 \
  --kv turbo4 --kv-top-m 256 --prompt-file document.txt
```

---

## 7. Ultra-long context: 800K–1M tokens

There is **no artificial context cap**. `--ctx` accepts any value up to `2^32 - 1`; the only limits
are (a) host RAM for the KV cache, and (b) the model's own training/rope characteristics.
A small model plus enough RAM reaches 800K or 1M tokens.

### 7.1 What actually costs RAM at 1M tokens

Only the KV cache grows with context. Weights do not. For `L` layers, `H_kv` KV heads,
`D` head dims:

```
FP16 KV   = 2 * L * H_kv * D * 2 bytes  per token   (K and V)
compressed = per-token K/V stride from §12    (2.7x .. 5.1x smaller)
recall index = L * H_kv * 8 bytes per token          (only when --kv-top-m > 0)
```

Measured with `KvCache::estimate_arena_bytes` on production geometries:

| Model | KV mode | Per-token KV | 800K tokens | 1M tokens |
| :--- | :--- | ---: | ---: | ---: |
| **8B Dense** (32L, 8 KV heads × 128) | `fp16` | `130.0 KiB` | `99.2 GiB` | `130.0 GiB` |
| **8B Dense** | `roto4` | `38.0 KiB` | `29.0 GiB` | `38.0 GiB` |
| **8B Dense** | `turbo4` | `35.0 KiB` | `26.7 GiB` | `35.0 GiB` |
| **8B Dense** | `turbo3` | `32.5 KiB` | `24.8 GiB` | `32.5 GiB` |
| **8B Dense** | `roto3` | `30.0 KiB` | `22.9 GiB` | `30.0 GiB` |
| **7B Dense** (28L, 4 KV heads × 128) | `fp16` | `56.9 KiB` | `43.4 GiB` | `56.9 GiB` |
| **7B Dense** | `turbo4` | `15.3 KiB` | `11.7 GiB` | `15.3 GiB` |
| **7B Dense** | `turbo3` | `14.2 KiB` | `10.9 GiB` | `14.2 GiB` |
| **7B Dense** | `roto3` | `13.1 KiB` | `10.0 GiB` | `13.1 GiB` |
| **Hybrid GDN** (every attention layer is GDN) | any | `0` | `0` | `0` |

Rule of thumb: **`turbo4` costs ≈ 27 % of FP16 KV, `turbo3` ≈ 25 %**. A 7B model needs about
**15.3 GiB of KV** for a 1M-token context in `turbo4` (10.9 GiB in `turbo3`), plus its weights. If your machine has that
RAM, `--ctx 1048576` works — see [§8.2](#82-scaling-up-ram_budget_bytes).

> **Sparse recall changes the story — and it is not optional past ~8 K tokens.** With
> `--kv-top-m N`, attention touches only `N` positions per head per token instead of the whole
> history, so per-token cost stays bounded as the context grows. The KV **storage** is still
> allocated for the whole context (it is the cache, not a window); `--kv-top-m` buys bounded
> attention cost and is clamped to `MOKSHA_KV_MAX_RECALL` (`1024`) positions per head.
>
> Measured on a 4-layer `d=256` synthetic model, `turbo4` KV, 2 threads, growing prompt:
>
> | Prompt tokens | `--kv-top-m 64` prefill | `--kv-top-m 0` (dense) prefill | Dense-attention penalty |
> | ---: | ---: | ---: | ---: |
> | `3,944` | `1,328 tok/s` | — | — |
> | `8,487` | `1,179 tok/s` | — | — |
> | `17,040` | `820 tok/s` | `125 tok/s` | **`6.6x` slower** |
>
> Decode shows the same shape: `467 tok/s` with recall vs `63 tok/s` dense at 17 K positions
> (`7.5x`). Every attention head at every layer scans the full history when `--kv-top-m 0`, so
> dense attention is `O(ctx)` per token per head. **Use `--kv-top-m 64`–`512` for anything past
> roughly 8 K tokens**; leave it at `0` only for short prompts where exact dense attention is
> wanted.

### 7.2 The 800K / 1M recipe on a small model

```bash
# 7B Q4_K_M, 1M-token context, 24 GiB budget, sparse recall
./build/bin/moksha \
  --model qwen2.5-7b-q4km.gguf \
  --ctx 1048576 \
  --ram-gb 24 \
  --kv turbo4 \
  --kv-top-m 256 \
  --regime resident \
  --threads 8 \
  --prompt-file haystack.txt \
  --max-tokens 512
```

Steps:

1. **Ask the planner first.** `--suggest-ctx --ram-gb 24` prints the largest context that fits
   your budget for this exact checkpoint and KV mode. If it returns `1048576`, you are done sizing.
2. **Run `--plan`** to see the exact split (KV, recall index, resident weights, arena, peak).
3. **Pick the KV mode.** `turbo4` is the default and costs ~27 % of FP16; use `turbo3` for another
   ~20 % off, `fp16` only when you need exactness.
4. **Add `--kv-top-m`** for long contexts: `64`–`512` keeps per-token attention cost flat.
5. **Use `--prompt-file`.** A 1M-token prompt is far beyond OS `argv` limits (~2 MiB); the CLI
   reads files (or `-` for stdin) and tokenizes from a single buffer.
6. If RAM is short of full residency, drop `--regime resident` and add `--slot-frac 0.25`; the
   weights then stream while the KV stays fully allocated.

> **Prompt longer than the model's training window?** Two separate effects. The **memory** side is
> solved by Moksha (it will allocate and serve 1M positions). The **quality** side depends on the
> checkpoint: models trained below the target length degrade beyond their training window unless
> the GGUF carries a rope scaling factor (Moksha honours `rope.scaling.factor` / `rope.freq_scale`
> from the metadata, but never invents one). For genuinely long inputs, prefer a long-context
> checkpoint, and let `--kv-top-m` do the retrieval work.

### 7.3 Verified envelope (`Gate H`)

`tests/test_gateH_elastic_context.cpp` asserts, on production geometries:

* KV bytes are **linear** in context (`1M / 8K` ratio within 0.8 % of 128x) — no caps, no cliffs.
* Pure GDN stacks and SWA models have **context-independent** KV (flat at any `--ctx`).
* `moksha_plan_memory()` equals the arena `moksha_open()` actually reserves, within one 4 KiB page.
* `moksha_suggest_ctx()` is monotone in budget: `192 MiB` buys ~31 K tokens, `8 GiB` buys more.
* `--kv-top-m` above `1024` is clamped instead of overrunning the recall scratch buffers.
* A live `1,048,576`-token context **opens, allocates its KV, and runs a 4 K-token prefill**
  (Gate H8: `ctx=1,048,576 | KV=152.02 MiB | 4096-token prefill OK in 2.2 s`). This is a real
  context, not planner arithmetic.

---

## 8. Elastic RAM: scaling down *and* scaling up

`moksha_config_t.ram_budget_bytes` is a `uint64_t` with **no upper bound**. Three equivalent ways
to set it:

```bash
--ram-mb 8192          # MiB
--ram-gb 8             # GiB (integer or fractional: 8.5, 48.5, 192)
--ram-mb 0             # auto-detect usable RAM (this is the default)
```

In the C ABI: `cfg.ram_budget_bytes = 8ull * 1024 * 1024 * 1024;`.

### 8.1 Scaling down (the sub-RAM story)

| Budget pressure | Lever | Effect |
| :--- | :--- | :--- |
| Model does not fit | `--regime paged` | Only KV + scratch + slots in RAM; weights stream. |
| Still too big | `--slot-frac 0.25` → `0.005` | Fewer pinned experts/FFN layers; more streaming. |
| KV too large for the context | `--kv turbo4` → `turbo3` | ~27 % → ~22 % of FP16 KV. |
| OS memory pressure (Android) | `moksha_trim_memory(ctx, bytes)` | Discards P-arena pages; **logits are byte-identical**. |
| Long context, bounded attention | `--kv-top-m 64` | Sparse recall keeps per-token cost flat. |

A budget below the KV + scratch floor is refused up front by `Gate F0` with
`MOKSHA_ERR_OUT_OF_MEMORY` and a message naming both numbers — it never half-opens.

### 8.2 Scaling up (`ram_budget_bytes`)

Give Moksha more RAM and it does more, in this order:

1. **RV1 — full residency.** `--regime auto` flips to Regime A (zero-copy `mmap`) as soon as
   `file + KV + scratch` fits in 75 % of the budget.
2. **RV2 — pin everything, stream nothing.** `--slot-frac 1.0` keeps every expert/FFN layer hot.
3. **RV3 — grow the context.** `--ctx` is a `uint32_t`; the KV cache grows linearly until the
   budget stops it. This is how 800K and 1M are reached ([§7](#7-ultra-long-context-800k1m-tokens)).
4. **RV4 — bigger recall budget.** `--kv-top-m` up to `1024` positions per head for long-context
   retrieval quality.

```bash
# 27B Dense Q4_K_M, 1M context on a 192 GiB workstation
./build/bin/moksha --model 27b-q4km.gguf --ram-gb 192 --ctx 1048576 \
                   --regime resident --kv turbo4 --kv-top-m 512 --prompt-file corpus.txt
```

`--plan` prints the resulting peak budget (arena + mapped weights) so you never guess.

---

## 9. Memory planning (`--plan`, `--suggest-ctx`)

Both are **pre-flight**: they parse the GGUF header, run the same planner `moksha_open()` uses,
and exit without allocating the arena.

```bash
./build/bin/moksha --model m.gguf --plan --ctx 1048576 --kv turbo4 --ram-gb 32
```

```
--- Moksha Memory Plan (m.gguf) ---
  Context          : 1048576 tokens
  Loop unroll      : 32 layer passes per token
  Regime           : RESIDENT (zero-copy mapped)
  Weights (GGUF)   :  4830.00 MiB
  KV cache         : 35840.00 MiB  (includes 256.00 MiB recall index)
  Resident weights :   128.00 MiB
  Streamed weights :     0.00 MiB
  StaticArena      : 32768.00 MiB
  Peak budget      : 32768.00 MiB (32.00 GiB)
  Budget           : 32768.00 MiB (32.00 GiB) -> FITS
```

```bash
./build/bin/moksha --model m.gguf --suggest-ctx --kv turbo4 --ram-gb 32
# stdout: 1048576        stderr: largest context that fits the given RAM budget: 1048576 tokens
```

`--suggest-ctx` binary-searches the planner and prints a single number on stdout (script-friendly).
It searches up to `--ctx` if you passed one, otherwise up to 1M tokens.

**Field mapping (C ABI)** — `moksha_mem_plan_t`:

| Field | Meaning |
| :--- | :--- |
| `weights_bytes` | GGUF file size. |
| `kv_cache_bytes` | Exact KV: FP16 sink/local islands + rotated pool + GDN state. |
| `recall_index_bytes` | 64-bit sign-sketch index (subset of `kv_cache_bytes`). |
| `resident_weight_bytes` | Weights that must live in RAM (backbone + pinned slots). |
| `streamed_weight_bytes` | Weights read on demand from disk. |
| `arena_capacity_bytes` | `StaticArena` capacity `moksha_open()` will reserve. |
| `peak_budget_bytes` | Arena + mmap: the real process footprint. |
| `loop_unroll` | Effective layer passes per token (`loop_count × stack + trailing`). |
| `paged_regime` | `1` = paged async, `0` = resident. |
| `fits` | `false` when the plan exceeds the explicit budget. |

---

## 10. Looped Transformer mode

A **Looped Transformer** re-executes the same block stack several times per token instead of
adding parameters. Moksha implements this as a first-class engine option: **no extra parameters,
no extra KV, deeper effective network per token**.

Precisely: weights, expert slots and KV are fully shared across passes, so the dominant cost is
untouched. What *does* grow is bookkeeping — the unrolled bytecode program (`512 B` per extra
pass, §10.3) and one RAM-Spine Secant surrogate per `(layer, pass)` (§10.2). That is why `--plan`
reports a slightly larger arena at higher `--loop`: 125.51 MiB at `--loop 1`, 126.48 MiB at
`--loop 32` on a 4-layer test model. Earlier revisions of this guide claimed "identical RAM and
identical disk footprint"; that was wrong, and `--plan` under-reported it until the secant sizing
bug in §10.4 was fixed.

### 10.1 Flags

```bash
--loop <N>            # run the stack N times per token (default 1 = standard)
--loop-layers <N>     # loop only the first N layers; layers N..end run once afterwards
--loop-renorm         # re-apply output_norm at each non-final loop boundary
--loop-mid <tensor>   # GGUF [d_model] F32 scale vector applied at non-final boundaries
--loop-last <tensor>  # GGUF [d_model] F32 scale vector applied after the final loop
```

```bash
# Depth recurrence: 4-layer checkpoint executed 8 times per token
./build/bin/moksha --model tiny-4l.gguf --loop 8 --ctx 8192

# Loop Scaling law: early layers recurred, later layers applied once, with per-phase scales
./build/bin/moksha --model looped.gguf --loop 4 --loop-layers 6 \
  --loop-mid loop_mid_scale.weight --loop-last loop_final_scale.weight --loop-renorm
```

### 10.2 Semantics (precise)

For `n_layers = L`, `loop_count = N`, `loop_layers = S` (0 → `S = L`):

```
for pass in 0 .. N-1:
    for l in 0 .. S-1:
        h = h + Attn_l(h) ; h = h + FFN_l(h)
    if pass < N-1:  boundary(h, mid)      # mid scale, then optional renorm
boundary(h, final)                        # final scale, then optional renorm
for l in S .. L-1:                        # trailing layers, exactly once
    h = h + Attn_l(h) ; h = h + FFN_l(h)
logits = LM_head(output_norm(h))
```

* Effective depth per token = `N × S + (L − S)`; reported by `moksha_effective_layers()` and
  `--plan`'s `Loop unroll` field, plus the CLI telemetry header (`layer passes/token`).
* The tape is compiled once at `open()`. Looping costs **no extra weights and no extra I/O
  planning**; the arena grows only by the unrolled program (§10.3) and one Secant ring per
  `(layer, pass)` — reported correctly by `--plan` since the §10.4 fix.
* Each `(physical layer, loop pass)` pair keeps its **own** RAM-Spine secant surrogate, so
  speculative drafting stays 0-byte-I/O under recurrence.
* A declared `--loop-mid` / `--loop-last` tensor that is missing or not a `[d_model]` F32 vector is
  a hard `MOKSHA_ERR_BAD_GGUF`; scales are never silently ignored.
* Attention sees the **same position** on every pass (this is depth recurrence, not a longer
  sequence), so KV usage is unchanged by `--loop`.

### 10.3 Cost model

Compute scales ~linearly with `N × S`. **Weights do not scale at all**, but the arena is not
strictly identical, and the guide used to overstate this. The compiler *unrolls* the loop into
explicit `BytecodeInst` ops (64 B each, 2 per layer per pass), so each extra pass adds a fixed
`8 × 64 = 512 B` of **program text** — independent of model size. `Gate H7` now asserts that exact
constant instead of comparing two model-derived capacity numbers:

```
[H7] arena: loop x1 = 100.52 MiB cap / 1,130,368 B used
           loop x3 = 100.52 MiB cap / 1,131,392 B used   (delta = 1,024 B = 2 passes x 512 B)
```

`loop x1 = 2.2 ms` vs `loop x3 = 8.5 ms` prefill on the same model. The claim that survives is
"**no per-pass parameter or KV memory**", not "byte-identical arena".

A loop-scale tensor you name explicitly and that is not in the GGUF is a **hard `open()` error**,
never a silent no-op — running `N` passes with unmodified residuals while you believe loop scaling
is on would be a wrong answer, not a degraded one. The diagnostic names the tensor and the reason:

```
Loop final modifier tensor 'does_not_exist.weight' not found in GGUF
Loop mid modifier tensor 'x.weight' has 64 elements, expected at least d_model=256
```

If you want *trained* loop parameters (`loop_last_w`, `loop_mid_w`, per-pass norms), export them as
ordinary `[d_model]` F32 tensors in the GGUF and point `--loop-mid` / `--loop-last` at their names.

### 10.4 Fixed: loop-count out-of-bounds write

v1.6.0 and earlier wrote up to **120 MiB past a 16 KiB array** on looped runs when dense-FFN
streaming was active. It never crashed and never appeared under ASan, because `StaticArena` is a
single mapping — an overrun past a sub-allocation lands in legal memory as far as ASan is
concerned. The write corrupted live scratch tensors, so the symptom was subtly wrong logits at
`--loop > 1`.

Fixed by deriving the secant index space from the same quantity that sizes it, and gated by
`Gate H7d`, which asserts the geometry contract directly rather than relying on a sanitizer.
Full write-up: [`docs/BUG_LOOP_SECANT_OVERFLOW.md`](BUG_LOOP_SECANT_OVERFLOW.md).

---

## 11. CLI reference

`moksha --help` prints this; the table below adds semantics and defaults.

### 11.1 Model & prompt

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--model <path>` | — | GGUF checkpoint (required). |
| `--prompt <text>` | `Hello, Moksha!` | Prompt string. |
| `--prompt-file <path>` | — | Read the prompt from a file; `-` = stdin. Use for prompts above OS `ARG_MAX` (~2 MiB). |
| `--max-tokens <N>` | `64` | Tokens to generate. |
| `--ctx <N>` | `4096` | Maximum sequence length (`800000`, `1048576`, … all valid). |

### 11.2 RAM & planning

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--ram-mb <MB>` | `0` | Explicit arena budget in MiB (`0` = auto-detect). |
| `--ram-gb <GB>` | — | Explicit arena budget in GiB, fractional allowed. |
| `--plan` | off | Print the memory plan and exit. |
| `--suggest-ctx` | off | Print the largest `--ctx` that fits and exit. |

### 11.3 Execution

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--threads <N>` | `0` | Compute threads (`0` = physical P+E cores, SMT excluded). |
| `--io-threads <N>` | `2` | Async DMA worker threads. |
| `--kv <mode>` | `roto4` | `fp16`, `roto4`, `turbo4`, `roto3`, `turbo3`. |
| `--regime <mode>` | `auto` | `auto`, `resident`, `paged`. |
| `--slot-frac <f>` | `0` | Fraction of experts/FFN layers pinned (`0` = auto, `0.005` = 2-slot min, `1.0` = all). |
| `--routing-beta <f>` | `0` | PSR logical-cache bias (`0` = exact routing). |
| `--ard <mode>` | `exact` | `off`, `exact`, `cert`, `gate`, `ucb`. |
| `--ard-eps <f>` | `0.015` | ARD omission tolerance. |
| `--kv-top-m <N>` | `0` | Sparse recall budget per head (`0` = dense); clamped to `1024`. |
| `--expert-policy <m>` | off | v1.6 adaptive residency: csv of `lease`, `victims`, `admission` (§24.1). |
| `--expert-pins <K>` | `0` | Pin the K hottest experts per MoE layer (bounded, see §24.1). |
| `--vulkan-uma` | off | Probe zero-copy Vulkan 1.3 UMA co-processor. |
| `--early-exit <f>` | off | Dynamic depth: exit decode once the residual converges (§25). |
| `--early-exit-min <n>` | half | Never exit before `n` layers. |
| `--early-exit-patience <n>` | `2` | Consecutive converged layers required. |

### 11.4 Speculative decoding

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--no-spec` | off | Disable MTP / suffix / RAM-Spine drafting. |
| `--draft-k <N>` | `4` | Max draft tokens `K` (capped at `3` for paged MoE). |

### 11.4a Multi-sequence decode batching (`--slot-count`)

| Flag | Default | Meaning | 
| :--- | :--- | :--- |
| `--slot-count <N>` | `1` | Reserve `N` independent sequence slots that share one streamed weight pass. |

Streaming engines are normally penalised on throughput: each generated token costs a full
pass over the weights, so serving three users costs three passes. With `--slot-count N` the
FFN panels for a layer are read **once** and applied to all `N` sequences, so weight traffic
per generated token falls by roughly `N` while every sequence's logits stay **bit-identical**
to running it alone (Gate G9 asserts `0.00e+00`).

Measured on a 104 MiB dense Q4_K fixture, 24 tokens per sequence, paged async
(`moksha-batch-bench`, included in the build):

| width | sequential | batched | speed | cold bytes |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 8.2 tok/s | 13.5 tok/s | **1.64x** | 1.92x fewer |
| 4 | 7.6 tok/s | 25.0 tok/s | **3.30x** | 3.57x fewer |

Costs and refusals, stated plainly:

* The KV allocation is **split** into `N` windows, so each sequence gets
  `max_seq_len / N` positions. A 4096-token context at `--slot-count 4` gives 1024 each.
  That is why the default is `1`: batching trades context for throughput and should be
  chosen, not inherited.
* Models with **Gated DeltaNet** layers are refused. A recurrent state matrix summarises
  exactly one sequence and cannot be multiplexed; the engine fails `batch_begin` rather
  than silently mixing state.
* `max_seq_len` must divide evenly by `N`.
* A single interactive user gains nothing — there is only one sequence to run. The win is
  concurrent throughput (a server, a sweep, a batch job).

### 11.5 Looped Transformer

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--loop <N>` | `1` | Passes over the block stack per token. |
| `--loop-layers <N>` | `0` | Legacy prefix spelling: loop only the first `N` layers (`0` = whole stack). |
| `--transition-pred <0\|1>` | `0` | Sequence-transition expert prediction (MoE-Infinity): a training-free Markov table of `(layer, prev expert) -> successor`. Feeds the existing prefetch path. Changes residency only — logits are bit-identical. See `docs/MOE_TRANSITION_PREDICTOR.md`. |
| `--transition-topk <N>` | `4` | Successors predicted per layer (capped at 8). |
| `--loop-start <L>` | `0` | First layer of the recurrence window (mid-band looping). |
| `--loop-end <L>` | last | Last layer of the window, inclusive. `--loop-start 12 --loop-end 23` loops layers 12..23. See `docs/LOOP_PLACEMENT.md` for why a middle window is the placement the literature supports. |
| `--loop-layer-mode` | off | Iterate each window layer in place (`L_b^K ∘ … ∘ L_a^K`) instead of the window as a unit. Required for MoE checkpoints: block mode re-routes every MoE layer from a perturbed hidden state each pass. |
| `--loop-replay-kv` | off | The recurrence re-reads the K/V written on its first pass instead of overwriting the cache row. Off by default because it changes what the model attends over. |
| `--loop-renorm` | off | `output_norm` at non-final loop boundaries. |
| `--loop-reinject` | off | Add the token embedding back at each loop boundary (LOOM-style). **Measured: does not help** — see `docs/LOOP_STABILISERS.md`. |
| `--loop-reinject-alpha` | 0.5 | Weight of the re-injected embedding. |
| `--loop-mid <tensor>` | — | GGUF `[d_model]` F32 scale for non-final boundaries. |
| `--loop-last <tensor>` | — | GGUF `[d_model]` F32 scale after the final loop. |

### 11.6 Sampling

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--temp <f>` | `0.0` | `0` = greedy. |
| `--top-k <N>` | `40` | Top-K (`0` = disabled). |
| `--top-p <f>` | `0.95` | Nucleus (`1.0` = disabled). |
| `--min-p <f>` | `0.05` | Min-P (`0` = disabled). |
| `--repeat-penalty <f>` | `1.0` | `1.0` = disabled. |
| `--xtc-prob <f>` / `--xtc-thresh <f>` | `0.0` / `0.1` | XTC anti-slop. |
| `--seed <u64>` | `0` | SplitMix64 seed (deterministic sampling). |

### 11.7 Files & logging

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--sidecar <file.bp>` | — | Stream experts / Dense FFN from a `.moksha.bp` sidecar. |
| `--bp-tail-thresh <f>` | `0` | Plane-0 MSB cold-tail routing threshold (`0` = full 4-bit). |
| `--drafter-log <dir>` | — | Enable Drafter Refresh v3.1 capture into `<dir>`. |
| `--no-log` | off | Privacy override: never capture segments. |
| `--telemetry <file>` | — | Append JSONL telemetry. |
| `--help` / `--version` | — | Usage / version. |

`moksha-pack` flags: `--in <gguf>`, `--out <bp>`, `--coalesce-only`.
`moksha-bench` flags: `--model <gguf>`, `--synthetic`, `--eval-matrix`, `--emit-synthetic <gguf>`,
`--pp <N>`, `--tg <N>`.

---

## 12. KV cache modes

| `--kv` | Layout | Compression vs FP16 | Needle MRR | Logit cosine vs FP16 |
| :--- | :--- | :--- | :---: | :---: |
| `fp16` | Exact FP16 K and V | `1.00x` | `1.0000` | `1.000000` |
| `roto4` (default) | FWHT rotation + per-32 RMS + 4-bit Lloyd-Max | `3.56x` raw (`2.77x` live) | `1.0000` | `0.995531` |
| `turbo4` | FWHT + per-head FP16 sigma + 4-bit Lloyd-Max | `3.88x` raw (`2.95x` live) | `1.0000` | `0.995410` |
| `roto3` | FWHT + per-32 RMS + 3-bit Lloyd-Max | `4.57x` raw (`3.33x` live) | `1.0000` | `0.983709` |
| `turbo3` | FWHT + per-head sigma + 3-bit Lloyd-Max + 1-bit QJL | `4.57x` K / `5.12x` V | `1.0000` | `0.983033` |

Measured per-token KV on a 7B/28L/4-KV-head geometry: `fp16` 56.9 KiB, `roto4` 16.6 KiB,
`turbo4` 15.3 KiB, `turbo3` 14.2 KiB, `roto3` 13.1 KiB.

All non-FP16 modes keep **exact FP16 attention sinks** (first 4 tokens) plus an **exact FP16 local
window** (last 16 tokens), and require `head_dim % 32 == 0` (other dims automatically fall back to
FP16 for safety). "Live" includes those exact islands, which is why it is lower than the raw ratio.

Guidance: `turbo4` is the default sweet spot; `turbo3` when KV RAM dominates; `fp16` for reference
runs and Gate comparisons.

---

## 13. Speculative decoding & the RAM-Spine drafter

Enabled by default. On each step the engine drafts up to `--draft-k` tokens from a 4-tier hierarchy
and verifies them in a single batched pass (Leviathan et al., lossless):

1. **NextN / MTP block** (when the checkpoint has one).
2. **Prompt/context suffix n-gram lookup** (free).
3. **RAM-Spine zero-I/O drafter** for streamed models: resident attention + pinned anchor FFNs +
   online rank-4 secant surrogates for streamed layers + resident-expert peeks + a lazy 64-row
   `Q8_0` LM-head shortlist. Drafting reads **0 bytes from disk** (`INV-2`).
4. Batched `(K+1)` verification, unpacking each streamed expert/layer **at most once**.

Turn it off with `--no-spec` when you want to measure raw single-token cost. With paged MoE the
draft length is capped at `3` (`SpecFit`), because a wider verify batch would force re-reads.

---

## 14. ARD v0.2 activation skipping

`--ard` selects the Activation Relevance Directory mode:

| Mode | What it does | Lossless? |
| :--- | :--- | :--- |
| `exact` (default) | Skips FFN superblocks whose activation is exactly zero. | **Yes**, bit-exact. |
| `cert` | Stateless cumulative Frobenius-norm certificate. | Approximate, bounded. |
| `gate` | Stateless gate-magnitude screen. | Approximate. |
| `ucb` | Persistent 8-byte UCB bandit + Horvitz-Thompson audit. | Approximate, with certificate. |
| `off` | Dense FFN execution. | Reference. |

`--ard-eps` sets the relative omission tolerance for the bounded modes. The CLI prints
`ARD v0.2 Panels : omitted / total` so you can see how much work was skipped.

---

## 15. Drafter Refresh v3.1 logs

`--drafter-log <dir>` captures **verified** decode segments for offline drafter training:

* Fixed `W = 64` windows, non-overlapping, with explicit `+1` causal alignment.
* Raw pre-sampler top-32 logits (fp16) + exact `log_z` (fp32 logsumexp).
* Lock-free single-producer ring buffer: decode is never blocked; full ring drops are counted
  (`drafter_segments_dropped`).
* Files per shard, all mode `0600`:
  `shard_%06u.enc` (ChaCha20-Poly1305 AEAD, 256 MiB rotation), `shard_%06u.idx` (index records),
  `shard_%06u.dek` (KEK-wrapped ephemeral key).
* `--no-log` is a hard privacy override: nothing is captured for that session.
* Deleting the `.dek` **crypto-shreds** the shard (key zeroized, then data unlinkable).

```bash
./build/bin/moksha --model m.gguf --prompt-file logs.txt --drafter-log ./capture --max-tokens 512
ls ./capture          # shard_000000.enc / .idx / .dek
```

Use `--no-log` for sensitive prompts, `--telemetry` (which contains no token text) for aggregate
metrics.

---

## 16. JSONL telemetry

`--telemetry <file>` appends two self-describing records (`schema_version "1.2"`):

```json
{"schema_version":"1.2","event":"moksha_open","arch":"x86_64_avx_vnni","avx2":true,...,
 "ram_budget":0,"arena_cap":136314880,"slot_frac":0.2500,"kv_mode":4,"kv_sparse_top_m":256,
 "bp_tail_thresh":0.0000,"ard_mode":1,"kernel_io_ring":true,"loop_count":1,"loop_renorm":0,
 "loop_mid_layers":0,"model":"m.gguf"}
{"schema_version":"1.2","event":"moksha_summary","prefill_tok":1024,"decode_tok":256,
 "prefill_ms":812.4,"decode_ms":3910.2,"logical_agree":1.0000,"physical_hit":0.9712,
 "cold_bytes_per_tok":1841.3,"io_stall_ms":42.1,"ard_omitted":918273,
 "bp_plane0_reads":512,"bp_plane1_upgrades":0,"spec_steps":210,"spec_accepted":612}
```

No prompt text, no token text, no file paths beyond the model path. Safe to aggregate.

---

## 17. Vulkan UMA iGPU

`--vulkan-uma` probes a zero-copy Vulkan 1.3 UMA device at runtime (no build-time Vulkan SDK, no
`glslang`/`shaderc` — a pre-assembled SPIR-V 1.3 subgroup compute shader is embedded):

* `VK_EXT_external_memory_host` binds the `StaticArena` for zero-copy GEMM offload.
* An empirical `COPE` crossover scheduler keeps small GEMMs on the CPU.
* If no suitable device is present, the flag is a no-op — execution continues on the CPU.

---

## 18. Embedding Moksha (C ABI)

`include/moksha.h` is plain C99-compatible (`extern "C"`), with no C++ types in the ABI.

```c
#include "moksha.h"

moksha_config_t cfg;
moksha_default_config(&cfg);
cfg.ram_budget_bytes = 0;                 /* auto */
cfg.max_seq_len      = 1048576;           /* 1M context */
cfg.kv_mode          = MOKSHA_KV_TURBO4;
cfg.kv_sparse_top_m  = 256;
cfg.loop_count       = 1;

/* Pre-flight: does it fit? */
moksha_mem_plan_t plan;
if (moksha_plan_memory("model.gguf", &cfg, &plan) == MOKSHA_OK) {
    printf("peak %.2f GiB, kv %.2f GiB, fits=%d\n",
           (double)plan.peak_budget_bytes / (1u << 30),
           (double)plan.kv_cache_bytes   / (1u << 30), (int)plan.fits);
}

moksha_context_t* ctx = NULL;
if (moksha_open("model.gguf", &cfg, &ctx) != MOKSHA_OK) {
    fprintf(stderr, "open failed: %s\n", moksha_last_error(NULL));
    return 1;
}

int32_t ids[4096];
const int32_t n = moksha_tokenize(ctx, text, strlen(text), true, ids, 4096);
float* logits = malloc((size_t)moksha_vocab_size(ctx) * sizeof(float));
moksha_prefill(ctx, ids, (uint32_t)n, logits);

moksha_sample_params_t sp;
moksha_default_sample_params(&sp);
sp.temperature = 0.7f;

int32_t accepted[16];
int32_t cur = moksha_sample(ctx, logits, &sp, ids, (uint32_t)n);
for (int i = 0; i < 128; ++i) {
    const int32_t k = moksha_decode_speculative(ctx, cur, &sp, accepted, 16);
    if (k <= 0) break;
    fwrite_token(ctx, accepted[k - 1]);   /* your sink */
    cur = accepted[k - 1];
}

/* Under OS memory pressure (Android onTrimMemory): */
moksha_trim_memory(ctx, 256ull << 20);     /* logits stay byte-identical */

moksha_close(ctx);
free(logits);
```

Key entry points:

| Function | Notes |
| :--- | :--- |
| `moksha_default_config` / `moksha_default_sample_params` | Zero everything, then set defaults. |
| `moksha_plan_memory` | Pre-flight plan; **does not** allocate the arena. |
| `moksha_suggest_ctx` | Largest context that fits a budget. |
| `moksha_open` / `moksha_close` | Lifetime; arena is frozen after `open`. |
| `moksha_max_context` / `moksha_effective_layers` / `moksha_kv_bytes` | Live configuration introspection. |
| `moksha_prefill` / `moksha_decode_step` / `moksha_decode_speculative` | Execution. |
| `moksha_tokenize` / `moksha_detokenize_one` | Exact BPE/SPM round-trip. |
| `moksha_sample` | Greedy / top-k / top-p / min-p / XTC / repeat penalty. |
| `moksha_trim_memory` | `mzCache` elasticity; never changes outputs. |
| `moksha_export_route_trace` | Deterministic routed-expert trace for verification. |
| `moksha_get_stats` / `moksha_status_string` / `moksha_last_error` | Observability. |

**Hot-path rule:** no heap allocation is permitted after `moksha_open()`. Callers allocate their
own logits/token buffers (`moksha_vocab_size(ctx)` floats) before the first token.

---

## 19. Benchmarking

```bash
# Hardware roofline + dual-regime synthetic run
./build/bin/moksha-bench --synthetic --pp 16 --tg 16

# Full empirical scorecard: live Dense/MoE matrices, tight-RAM max-context probes,
# production memory projections, and the .moksha.bp / RAM-Spine scorecard
./build/bin/moksha-bench --eval-matrix

# Emit a tiny synthetic GGUF for CLI experimentation
./build/bin/moksha-bench --emit-synthetic /tmp/tiny.gguf
./build/bin/moksha --model /tmp/tiny.gguf --plan --ctx 1048576
```

Real-model regression harness:

```bash
./scripts/run_real_gguf_gates.sh --selftest
./scripts/run_real_gguf_gates.sh --models-dir /path/to/ggufs
```

---

## 20. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `Gate F0 refusal: ram_budget_bytes (...) below minimum KV+scratch floor` | Explicit budget below KV + scratch. | Raise `--ram-mb/--ram-gb`, lower `--ctx`, or switch to `--kv turbo3`. |
| `StaticArena allocation failed` | Arena `mmap` refused (overcommit / container limit). | Lower the budget; check `ulimit -v`, cgroup limits. |
| `Invalid or mismatched .moksha.bp sidecar` | Sidecar built from a different GGUF (`model_hash`/`quant_hash`). | Rebuild with `moksha-pack --in <same gguf>`. |
| `Tokenization failed or prompt (N tokens) exceeds --ctx M` | Prompt longer than context. | Raise `--ctx` (memory permitting) or shorten the prompt. |
| `Unrecognized or incomplete option` | Typo / missing value. | `moksha --help`. |
| Very slow first token at huge `--ctx` | KV `madvise`/faulting of a multi-GiB arena on first touch. | Expect it; keep the process alive to reuse the arena. |
| `--kv-top-m 4096` warns "clamped" | Max recall is 1024 positions/head. | Use `≤ 1024`. |
| `Cannot open GGUF` on Windows | Path with non-ASCII, or file locked. | Use an ASCII path; close other handles. |
| Logits differ between `resident` and `paged` | Should never happen. | This is a bug: capture `moksha_export_route_trace` + stats and report it (`Gate B` invariant). |

Diagnostic one-liner:

```bash
./build/bin/moksha --model m.gguf --plan --ctx 1048576 --kv turbo4 --ram-gb 32
```

---

## 21. Known limits and honest caveats

* **`--ctx` is a `uint32_t`** (max ~4.29e9). RAM, not the type, is the practical limit.
* **KV storage is allocated for the full context** even with `--kv-top-m`. Sparse recall bounds
  attention *compute*, not cache *size*.
* **Long-context quality depends on the checkpoint.** Moksha honours rope factors present in the
  GGUF and never invents scaling; a model trained at 32K will degrade at 1M tokens regardless of
  how much RAM you give it.
* **`head_dim` must be a multiple of 32** for compressed KV modes; otherwise that layer silently
  uses exact FP16 (safe, larger).
* **Looped mode is a runtime depth recurrence.** Weights trained without loop scales still run,
  but coherence follows the checkpoint's own training, not the flag.
* **Paged MoE caps speculative draft length at 3** to avoid re-reads.
* **The OpenAI-compatible server is a separate binary** (`moksha-serve`, §23) and is **Linux/Android
  only** — it links POSIX sockets. Windows users should embed `libmoksha.a` (§18) or run the server
  in WSL/container. It is also **plain HTTP**: terminate TLS in front for public exposure.
* **`moksha-serve` is single-request-at-a-time.** One KV cache means concurrent clients are
  serialized (correct, not parallel). Scale by running several instances behind a proxy.
* **No tokenizer/model downloader.** Bring your own GGUF.

---

## 22. Research backlog mapped to Moksha subsystems

Moksha tracks the low-precision / MoE-offload literature, but only ships what is implemented,
gated, and benchmarked. Nothing below is claimed as a feature. Entries marked **Implemented** were
resolved in v1.6 (`Gate J`) and now carry measured numbers instead of "partially aligned".

| Paper | Where it would live | Status |
| :--- | :--- | :--- |
| **GSQ** — Gumbel-Softmax scalar quantization | Offline quantizer (`moksha-pack` pipeline) | Not implemented. Needs a training loop, which contradicts the zero-Python/zero-training-runtime constraint. |
| **DASH** — batched block-preconditioned Shampoo | Offline optimizer only | Out of scope (inference engine, no training). |
| **Batched GPU SVD solver** | Offline ARD sketch / LM-head clustering | Out of scope (no GPU compute backend beyond optional UMA GEMM). |
| **PRISM** — anisotropic spectral shaping | Offline weight preprocessing | Candidate for a future `.moksha.bp` v3 pre-conditioning step; not implemented. |
| **OPTIMA** — one-shot QP pruning | Offline pruning stage | Not implemented; `moksha-pack` is lossless re-layout, not pruning. |
| **Inexact Gauss-Seidel AMG / s-step CG** | Nothing | Out of scope (would only matter for the training/optimizer path). |
| **PickPack** — millions of tokens via sparse attention | `src/kv/dual_band.*` + `kv_fetch.*` | **Implemented as a measured planner.** `DualBandPlanner` (§24) observes a calibration pass and reports the near/far mass split, the near window that captures a target fraction, the far-position budget, block sparsity and the mass *span*. `--kv-top-m` consumes the far budget as a bounded recall index (≤1024 positions/head). PickPack's own *packing* of millions of tokens into a single training-free index is still not implemented. |
| **Activation-aware CPU/GPU expert balancing** | `src/moe/expert_policy.*` + `src/kernels/vulkan/vk_expert_affinity.*` | **CPU half measured (`Gate J`); GPU half written but unexecuted (`Gate K`).** Experts are ranked per layer by an EMA of the router mass they actually receive; slot victims are ordered in activation space (`--expert-policy victims`), and `--expert-pins K` protects the K hottest per layer. Measured **30% fewer cold reads and 50.3 → 35.3 MiB less cold I/O at 20% slot residency**, logits bit-identical. The GPU half (`--vulkan-experts` / `--vulkan-experts-approx`) selects its device hot set from the *same* heat signal, with hysteresis and a COPE crossover — but the dispatch itself is tagged `MOKSHA_TODO_VULKAN_EXPERT` and has **never run on a Vulkan device**. See §24.5. |
| **Temporal expert caching (diffusion MoE)** | `src/moe/expert_policy.*` | **Implemented for autoregressive MoE, not diffusion.** Per-layer temporal reuse distance plus a residency lease (`--expert-policy lease`): re-selecting an expert inside its lease renews residency instead of re-reading it. Verified by `Gate J` lease-reuse accounting. Diffusion LM scheduling is out of scope. |
| **CCAMoE / CECAR / MoE-Context / expert eviction / Ostinato / RIVET** | `src/moe/expert_policy.*` + `physical_store.*` | **Admission control implemented.** A cold miss whose observed activation mass is below the cheapest evictable resident is streamed transiently instead of evicting it (`--expert-policy admission`), never populating a slot. Measured to remove reads where it fires and never to add any. Cache-*aware* replacement beyond heat-ranked LFU-with-aging is still absent. |
| **FlashProve-Next** — verifiable inference | `moksha_route_digest()` + `moksha_export_route_trace()` | **Commitment implemented, proof not.** `moksha_route_digest()` returns SHA-256 (FIPS 180-4, hand-written) over the exported route trace, so any third party can re-derive it with `sha256sum`; the CLI prints it in telemetry. This is reproducibility/integrity, **not** a ZK or TEE attestation proof. |
| **Dual-Band Attention** | `src/kv/dual_band.*` | **Band planner implemented.** Measures how much attention mass the near window and the sparse far band actually carry, and sizes `--kv-top-m` from data instead of a guess. The *training* objective (learning the two bands inside the model) is not implemented and cannot be, in an inference-only engine. |
| **RankServe** — rank-aware CPU/GPU MoE scheduling | `src/moe/expert_policy.*` | Adjacent: per-layer activation rank now drives residency and pinning. Rank-aware *device* placement is not implemented (no GPU path to schedule on). |
| **GSQ** — Gumbel-Softmax scalar quantization | Offline quantizer (`moksha-pack` pipeline) | Not implemented. Needs a training loop, which contradicts the zero-Python/zero-training-runtime constraint. |
| **DASH** — batched block-preconditioned Shampoo | Offline optimizer only | Out of scope (inference engine, no training). |
| **Batched GPU SVD solver** | Offline ARD sketch / LM-head clustering | Out of scope (no GPU compute backend beyond optional UMA GEMM). |
| **PRISM** — anisotropic spectral shaping | Offline weight preprocessing | Candidate for a future `.moksha.bp` v3 pre-conditioning step; not implemented. |
| **OPTIMA** — one-shot QP pruning | Offline pruning stage | Not implemented; `moksha-pack` is lossless re-layout, not pruning. |
| **Inexact Gauss-Seidel AMG / s-step CG** | Nothing | Out of scope (would only matter for the training/optimizer path). |
| **Attention Latent Feedback** | `src/kv/` | Not implemented. |
| **Compressing GDN states (shared value basis + residual)** | `src/kv/kv_cache.*` GDN state | Not implemented; GDN state is compact (`S_t` + conv ring) but uncompressed. |
| **Scaling laws for LLM memory sparsity** | Docs/roadmap | Analysis-only. |
| **Looped Transformer (loop scaling/specialization)** | `src/vm/bytecode.*`, `src/vm/engine.*` | **Implemented** — `--loop`, `--loop-layers`, `--loop-start`, `--loop-end`, `--loop-layer-mode`, `--loop-replay-kv`, `--loop-renorm`, `--loop-mid`, `--loop-last`. Placement/mode/replay verified by `Gate V`; the 58x ppl measurement is in `docs/LOOP_STABILISERS.md`. |

### 22.1 OpenAI-compatible endpoint — shipped in `v1.5.0`

The endpoint is no longer planned; it exists. See **[`docs/SERVER.md`](SERVER.md)** for the full
reference and §23 below for the short version.

---

---

## 23. OpenAI-compatible server (`moksha-serve`)

A fourth binary turns any checkpoint into an **OpenAI-compatible remote LLM server**. Any OpenAI
SDK — Python, Node, Go, Rust — plus LangChain, LlamaIndex, Continue, Cline, and Roo can talk to it
unmodified.

```bash
./build/bin/moksha-serve --model qwen3-8b-q4km.gguf --host 0.0.0.0 --port 8080 --api-key sk-local
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://your-host:8080/v1", api_key="sk-local")
print(client.chat.completions.create(
    model="qwen3-8b-q4km",
    messages=[{"role": "user", "content": "Explain Hadamard KV caches."}],
    max_tokens=256,
).choices[0].message.content)
```

### 23.1 Endpoints

| Method | Path | Result |
| :--- | :--- | :--- |
| `GET` | `/health`, `/healthz` | `200` — liveness, **no auth** |
| `GET` | `/v1/models` | `200` — model list with `context_length` |
| `GET` | `/v1/models/{id}` | `200` / `404` |
| `POST` | `/v1/completions` | `200` — legacy completion, SSE + `n>1` |
| `POST` | `/v1/chat/completions` | `200` — chat, template-rendered per family |
| `POST` | `/v1/embeddings` | `501` — no embedding head exists |
| `POST` | `/v1/responses` | `501` — not implemented |
| `OPTIONS` | any | `204` — CORS preflight |

`501` is deliberate. The engine produces next-token logits and has no trained embedding head, so a
fake `200` would be a lie no client could detect. `logprobs` is emitted as `null` for the same
reason — a truthful gap beats plausible garbage.

### 23.2 Key flags

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--host <addr>` | `127.0.0.1` | `0.0.0.0` exposes all interfaces |
| `--port <N>` | `8080` | `0` = ephemeral (printed on startup) |
| `--api-key <key>` | *none* | Require `Authorization: Bearer <key>` |
| `--model-id <id>` | GGUF basename | The id clients must send in `model` |
| `--system <text>` | *none* | Force a system prompt on every chat request |
| `--max-tokens-cap <N>` | `16384` | Per-request output ceiling |
| `--default-max-tokens <N>` | `256` | Used when the request omits `max_tokens` |

Every engine flag from §11 works here unchanged: `--ctx`, `--ram-gb`, `--kv`, `--kv-top-m`,
`--regime`, `--slot-frac`, `--sidecar`, `--loop*`, and the rest. **A streamed, 1M-context, looped
model is servable over HTTP with no extra machinery.**

### 23.3 Chat templating

Chat requests are rendered with the checkpoint's own convention — ChatML (Qwen, DeepSeek, Kimi,
GLM, MiniMax, Step, …), Llama-3 `<|start_header_id|>`, Llama-2 `[INST]`, Gemma
`<start_of_turn>`, or Phi-3 `<|user|>` — selected from `general.architecture`, overridable with the
`chat_template` request field. Every style ends on the assistant prefix so the model continues as
the assistant. `--system` overrides whatever system message the client sent.

This is conventions, not Jinja. A model with a bespoke template needs `chat_template` or literal
framing in the prompt; the engine does not ship a template interpreter (attack surface for no gain
in a zero-dependency binary).

### 23.4 Exposing it remotely

The server speaks **plain HTTP and links no TLS stack**. Put a terminator in front:

```caddyfile
# Caddy — automatic TLS + unbuffered SSE
llm.example.com {
    reverse_proxy 127.0.0.1:8080 { flush_interval -1 }
}
```

```nginx
# nginx equivalent
location /v1/ {
    proxy_pass http://127.0.0.1:8080;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_buffering off;          # without this, SSE arrives all at once at the end
    proxy_read_timeout 3600s;
}
```

For a one-off remote session, `ssh -L 8080:127.0.0.1:8080 user@host` is enough and needs no proxy
configuration.

### 23.5 Concurrency

The engine owns **one** KV cache in a frozen `StaticArena`, so the accept loop is single-threaded:
one request runs to completion, then the KV cache resets. Concurrent clients are **serialized, not
interleaved** — correct, never corrupting each other's cache, but not parallel. On a single-machine
server that is the right trade (two generations at half speed is not faster in aggregate). Scale
horizontally by running one `moksha-serve` per port and load-balancing in front.

### 23.6 Verified

`Gate I` (`tests/test_gateI_openai_server.cpp`) covers the JSON parser and writer, five chat
templates, real-socket request parsing, every route and status code, SSE frame validity, and KV
isolation across sequential requests. Locally, the unmodified `openai` Python SDK 3.x drives
`models.list()`, `completions.create()`, `chat.completions.create()`, both streaming variants,
`n=2`, `stop`, and the 400/401/404 paths successfully.

Full reference, client examples (curl / Python / Node / editors), proxy recipes, and the
not-implemented matrix: **[`docs/SERVER.md`](SERVER.md)**.

---

## 24. Activation-aware expert residency, dual-band planning & route digests (v1.6)

Three ideas from the low-precision / MoE-offload literature were previously listed as
"partially aligned". v1.6 turns them into measured code, and adds one that closes a
reproducibility gap. All of it is **optional and off by default**; with every flag absent the
engine behaves exactly as v1.5.0.

The binding rule for this entire section: **residency may move, arithmetic may not.** Routing,
reduction order and logits are untouched. `Gate J` proves that by running the same greedy
trajectory with the policy at four settings and asserting a **0-byte diff** on logits and on the
exported route trace.

### 24.1 Expert policy (`--expert-policy`)

```bash
--expert-policy lease,victims,admission   # any subset; "none" or "off" disables
--expert-pins <K>                         # pin the K hottest experts per MoE layer
```

| Selector | Mechanism | What it changes |
| :--- | :--- | :--- |
| `lease` | Temporal reuse | An expert re-selected inside its residency lease has the lease renewed instead of being re-fetched on the next turn. |
| `victims` | Activation-ranked replacement | Slot victims are ordered by an EMA of the router mass each expert receives, not by raw read age. A slot that is old but still hot outlives one that is recent and activation-dead. |
| `admission` | Cache-aware admission | A cold miss that carries less activation mass than the cheapest evictable resident is streamed transiently into a scratch buffer. No slot is allocated, nothing is evicted, nothing is cached. |
| `--expert-pins K` | Activation affinity | The K highest-heat experts of each MoE layer become non-evictable. Bounded: total pins never exceed 1/8 of the HOT region and `2 × top_k` per layer. |

All three state fields live in a 16-byte `ExpertPolicyState` per `(layer, expert)` — a 1024-expert
layer is 16 KiB, sized to stay next to the `uint16_t` slot table in L2. No allocation after
`moksha_open()`.

**Measured** (`Gate J`, 32 experts / top-4, ramp-shaped synthetic routing, 20% slot residency,
same model, same greedy seed):

| Setting | Cold reads | Cold I/O | Relative |
| :--- | ---: | ---: | ---: |
| baseline (policy off) | 477 | 50.3 MiB | 100% |
| `--expert-policy victims` | 335 | 35.3 MiB | **70%** |
| `victims,lease,admission` | 335 | 35.3 MiB | **70%** |
| `--expert-policy admission` alone | 477 | 50.3 MiB | 100% |

CLI end-to-end, identical prompt and seed (`--slot-frac 0.2`): `252 → 184` P-cache misses,
`26.58 → 19.41 MiB` cold I/O, **same bytes of generated text**.

Two honest caveats, both found by measurement rather than assumed:

* **Pins are a RAM-abundant optimisation, not a pressure one.** Pinning consumes evictable slots;
  an early unbounded version *raised* misses from 411 to 534 at 15% residency. The shipped cap
  (≤ 1/8 of HOT, ≤ `2 × top_k` per layer) keeps pins neutral under pressure and useful when RAM
  is plentiful.
* **Leases are a tie-break inside a heat rank, not an override.** Giving a lease its own high key
  made it dominate heat and measurably regressed eviction quality (411 → 443 misses). Heat already
  encodes reuse frequency; the lease only separates experts that heat cannot.

`moksha_stats_t` exposes `policy_lease_reuse`, `policy_balanced_picks`,
`policy_admission_bypass` and `policy_pinned_experts`, and the CLI prints them:

```
Expert Policy   : leases reused 623 | heat-ranked victims 82 | admission bypass 9 | pins 0
```

### 24.2 Dual-band attention planning (`src/kv/dual_band.*`)

`DualBandPlanner` consumes an attention-score calibration pass and answers the questions that
`--kv-top-m` otherwise leaves to guesswork: how much mass the near window actually carries, how
many far positions are needed to keep a target fraction, and whether sparse recall pays for its
index bytes at all.

> **Status: library-only, not wired to the engine.** Nothing calls `observe()` during normal
> execution, and no call site passes `suggest_far_budget()` into `--kv-top-m`. The class is
> complete and unit-tested (`Gate J3` recovers a planted band structure), but using it today
> means writing the calibration loop yourself. `KvCache::set_sparse_top_m()` has no caller after
> `init()`, so a post-open setter is the missing link. Do not read §24 as "the engine sizes its
> own recall budget" — it does not.

```cpp
DualBandPlanner p; p.init(arena);
p.observe(scores, n_positions);              // scores oldest -> newest, one call per query
float   near = p.near_mass_fraction(8);      // fraction of mass in the newest 8 positions
uint32_t w   = p.suggest_near_window(0.70f, 64);   // exact: 8 for a 70%-in-8 histogram
uint32_t far = p.suggest_far_budget(0.90f, 8, 512); // far positions outside the near window
float   sp   = p.far_block_sparsity(32, 1.0f);
uint32_t sp2 = p.mass_span(0.90f);           // how deep you must read, not how many
```

Everything is **per query**: an earlier version aggregated across a whole calibration pass and
over-stated the budget by the number of queries observed. `mass_span` is deliberately a span and
not a count — a model with a near window plus sparse far spikes needs a *large span* but only a
few *positions*, and conflating the two produces a budget that is wrong in the expensive
direction. This is the measurement half of Dual-Band Attention; the training objective is out of
reach for an inference-only engine and is not claimed.

### 24.3 Verifiable route digest (`moksha_route_digest`)

```c
uint8_t digest[32];
size_t  n = moksha_route_digest(ctx, digest);   // 32, or 0 if nothing was routed yet
```

SHA-256 (FIPS 180-4, hand-written, no dependency) over the raw little-endian `uint16_t` bytes that
`moksha_export_route_trace()` produces. Because the route trace is already canonical (INV-1 /
INV-7), the digest is identical across runs, thread counts, I/O regimes and RAM budgets — so a
192-token run reduces to 32 bytes you can put in a response header or a telemetry line.

It is independent-verifiable by construction:

```
Route Digest    : 650fd36e21f41d0467550132825dc67a0cd8efe747be72743a2910c527aefc5c
$ sha256sum route_trace.bin
650fd36e21f41d0467550132825dc67a0cd8efe747be72743a2910c527aefc5c  route_trace.bin
```

**Honest scope:** this proves *"this run routed exactly these experts on these tokens"*. It is not
a zero-knowledge proof and not a hardware attestation — that needs a TEE or a committee, and no
single-binary engine can manufacture one. FlashProve-Next's verifiability goal is therefore
**partially** met: the commitment is real, the proof is not.

### 24.4 Verified

`Gate J` (`tests/test_gateJ_adaptive_policy.cpp`) checks:

1. SHA-256 against five NIST vectors (empty, `abc`, the 2-block message, 128 × `a`, 1,000,000 × `a`)
   plus a chunk-boundary invariant at 1/7/63/64/65-byte feeds.
2. Expert-policy heat convergence, victim ordering, lease reuse accounting, admission verdicts and
   pin selection (including the documented tie behaviour).
3. `DualBandPlanner` recovering a planted band structure: 70% in the newest 8 positions, 16 sparse
   far spikes, block sparsity 0.938.
4. **0-byte logits and 0-byte route-trace diff** across policy off / on / with pins / at 25% slots.
5. `moksha_route_digest()` equal to SHA-256 of the exported trace bytes.
6. The measured 70% cold-read result, and that admission never adds reads. The admission bound is
   proportional rather than exact, and deliberately so: on the gate workload the bypass rule fires
   **3 times per 477 misses** (0.63%), because a never-seen expert is streamed once and then becomes
   resident. Its correctness is pinned by the J2 unit check and its byte-identity by J4; J7 only
   proves that enabling it never *raises* traffic, so a single extra data-dependent cold read is not
   a defect. Pins use the same proportional bound: their absolute byte counts move between runs on
   the same machine (37,048,320 / 36,937,728 / 36,827,136 B for one configuration) because which
   layer a pinned slot lands in depends on slot-assignment order. An ARM64 CI runner caught this as
   a hard failure of a strict `<=` — the assertion was stricter than the property it was guarding.

### 24.5 GPU half of expert balancing — written, not yet executed

`src/kernels/vulkan/vk_expert_affinity.{h,cpp}` contains the device side of the same idea: the
hot set selected by §24.1's activation heat is what becomes eligible for UMA offload, with
promote/demote hysteresis and a COPE-style batch crossover instead of a static split.

**Status: `Gate K` (11 checks) passes on a machine with no Vulkan ICD. It proves the decision
layer, not the arithmetic.** Specifically verified: mirror budget math, refusal to run
approximate arithmetic without explicit opt-in, clean disable on arena exhaustion, heat-ranked
promotion with hysteresis holding against a tying challenger, COPE gating (B=1 and B=7 stay on
CPU), the CPU reference oracle matching an independent naive implementation to `1.3e-11`, forced
CPU fallback for unmirrored experts, and that `--vulkan-uma on` still produces a **0-byte logit
and route diff** on a device-less host.

Two honest constraints shaped the design, and both are load-bearing:

* `VK_EXT_external_memory_host` imports **one** contiguous range (the `StaticArena`). Quantized
  GGUF expert weights are not in it, so a GPU-routed expert must be **dequantized into an
  arena-resident F32 mirror** first. That costs real memory, which is why the budget is explicit
  and `--vulkan-experts 0` is the default.
* The only shader in the tree computes **F32 × F32**. A F32 mirror is *not* bit-identical to the
  quantized integer path, so the feature is gated behind `--vulkan-experts-approx` and
  `init()` **returns false without it**. The 0-byte guarantee that Gates B and J enforce is
  never weakened by a flag.

The **dequantize step is implemented and verified** (`Gate K9`): a hot expert's gate/up/down are
copied into an arena-resident F32 mirror through the production `dequant_row` path, laid out with
256-byte-aligned offsets, and the mirror is compared **bit-for-bit** against an independent
dequantize of the same GGUF. It hooks `PhysicalStore::release_layer_leases()`, where the weights
are still resident, so it needs no second disk read. That is the step that moves expert weights
into the only memory region the Vulkan path can address.

The geometry that step assumes is now **enforced, not just documented** (`Gate K10`). Gate/up are
`[n_ff][d_model]` and down is `[d_model][n_ff]`; `ExpertIndex` records `rows`/`cols` from the real
GGUF `ne[]` metadata and refuses a checkpoint whose expert tensors are transposed or whose byte
length disagrees with that geometry. Previously a transposing arch would have produced garbage
silently. On a real routed-expert checkpoint the metadata is exactly this convention
(`ffn_gate_exps`/`ffn_up_exps` = `ne=[768,2048,2]`, `ffn_down_exps` = `ne=[2048,768,2]`).

Not done, and tagged in-source as `MOKSHA_TODO_VULKAN_EXPERT`: binding the mirror to a descriptor
set, the `vkCmdDispatch` call itself, and any accuracy or throughput number. **No performance
claim about this path appears anywhere in this repository**, because none has been measured.
`docs/VULKAN_EXPERT_AFFINITY_TODO.md` is the step-by-step handoff: what to wire, in what order,
the five traps already discovered, and a definition of done.

---

## 25. Dynamic depth / early exit (v1.8)

**What this is, and what it is not.** LayerSkip and CALM report large savings by letting
"easy" tokens leave the stack early — but both are *training* methods. The checkpoint is
optimised so an intermediate residual is already predictive, and early-exit heads are trained
to read it. Moksha runs **stock GGUF checkpoints**, which carry neither. There is no training
loop in this engine and there will not be one.

So this ships the **mechanism** and measures the cost. It does **not** reproduce the paper's
win, and nothing below should be read as a claim that it does. What is shipped is: a
measurable convergence criterion, a correct skip that keeps the KV cache consistent, and
honest numbers for what depth buys and costs on a real-shaped model.

### 25.1 Flags

| Flag | Meaning |
| :--- | :--- |
| `--early-exit <f>` | Enable. Exit when the residual stops moving, `f` = relative threshold. Off when unset. |
| `--early-exit-min <n>` | Never exit before `n` layers (default: half the stack). |
| `--early-exit-patience <n>` | Consecutive converged layers required before exiting (default 2). |

```bash
./build/bin/moksha --model model.gguf --prompt "..." --early-exit 0.25 --ctx 512
```

C ABI: `moksha_early_exit_default()`, `moksha_set_early_exit()`, `moksha_early_exit_depth()`.
Telemetry line: `Dynamic Depth : N exits / M steps | K layer passes saved | E evals | depth now D`.

### 25.2 The criterion

A layer is "converged" when the residual it produced barely changed relative to its own scale:

```
rel_l = ||h_l - h_{l-1}|| / ||h_l||      exit when rel_l < threshold for `patience` layers
```

The ratio is dimensionless on purpose. An absolute threshold would be model- and
scale-dependent: a stack with large residuals could never exit, a small one would always exit.
Depth is never allowed below `min_layers`, and layer 0 is never gated on — its "previous
layer" is the embedding, whose diff says nothing about depth.

### 25.3 A skip still writes KV — and that is not an optimisation

This is the part that is easy to get wrong, and it *was* wrong here first.

A decode token writes one KV row per `(layer, position)`. A later token's softmax reads every
row in `[start_t, seq_pos]`, and `KvCache` has **no per-row validity bit**. So a layer that
simply does not run leaves that position holding whatever the ring slot contained before, and
the next token attends over it. "Skip" therefore has to mean **no attention read-out and no
output projection** — not "do not touch the cache".

The shipped gate does exactly that: a skipped layer still runs its Q/K/V projection and stores
its KV row (`execute_layer_qkv_only`), and only then falls through to skip the FFN. The
residual stops changing, which is what the criterion tests for, but the cache stays complete.

Measured on `dense-large` (24 layers, 1024 d_model), 150 decode steps at 22× context, holding
the same token feed and with exit depth varying run to run:

| Threshold | Attention agreement vs full depth | Top-1 agreement |
| --- | --- | --- |
| 0.22 | 0.99042 | 91.0 % |
| 0.22, **KV not written on skip** | 0.99044 | **87.5 %** |
| 0.25 | 0.96851 | 73.6 % |
| 0.25, **KV not written on skip** | 0.96851 | **71.5 %** |

Writing KV on a skip buys **+3.5 and +2.1 percentage points** of top-1 agreement. The cosine
barely moves, which is exactly why top-1 agreement is the readout that matters: the damage is
concentrated on the decision, not smeared across the distribution. The hazard is *latent* —
it is only visible when exit depth varies between tokens, because a constant depth means no
token ever reads a row that a shallower token skipped. A naive implementation looks perfectly
correct on a run where every token exits at the same layer.

**Gated models (GDN).** A GDN layer's projection and recurrence are not separable —
`gdn_step_and_query` both advances the persistent SSM state and produces the read-out. There is
no "write the KV row and stop" form, so on a hybrid stack the gate still refuses to *decide* on
a GDN layer, and once it has fired a GDN layer runs in full. That is a weaker skip, not a
correctness hole.

**Prefill is never shallow.** Prefill shares the single-token walk, and a prompt whose KV was
built at reduced depth would silently disagree with a full-depth prompt while the decode that
followed looked normal. The gate is decode-only; prefill bypasses are counted in
`early_exit_prefill_bypasses`.

### 25.4 Measured cost on a stock checkpoint

`dense-large` (24 layers, 1024 d_model, 8192 vocab), fp16 KV, 64 decode steps, greedy, both
runs fed the **same** token sequence so the comparison is per-step and not confounded by
divergence. `moksha-ee-probe` reports the reference first:

```
== reference (full depth) ==
  decode 1279.5 ms / 64 tok = 50.02 tok/s | layer passes 1584

thr    exits  mean|dL|  max|dL|  cos_min  cos_mean  top1_agr  depth/tok  layer passes
0.2        4   0.0363   0.6561  0.99608  0.99986     98.4%      23.92   1579 (99.7%)
0.25      64   1.3192   2.0288  0.96851  0.98393     73.4%      17.58   1173 (74.1%)
0.3       64   1.8328   2.4379  0.96115  0.97019     57.8%      14.11    951 (60.0%)
0.5       64   1.8490   2.4379  0.96115  0.97019     56.2%      14.00    944 (59.6%)
```

`cos_mean` is reported next to `cos_min` on purpose: 0.984 vs 0.969 at threshold 0.25 says the
degradation is spread across steps rather than concentrated in a few, which neither number shows
alone. The tok/s column is omitted here because it is single-shot and noisy; §25.4 point 3 has the
paired measurement, which is the one to trust.

Read this as three separate results, because they say different things:

1. **A threshold that fires on almost nothing is safe and useless.** At 0.2 the criterion fires
   on 4 of 64 steps, moves no logit by more than 0.66, and keeps 98.4 % top-1 agreement — while
   saving 5 layer passes out of 1584. There is no operating point on this model where shallow
   exit is *cheap* and *also* meaningfully deep-free.
2. **A threshold that meaningfully reduces depth is not safe on a stock checkpoint.** At 0.3 the
   run executes 60 % of the layer passes and keeps 57.8 % top-1 agreement. That is the honest
   answer to "can a stock GGUF exit early for free": no. The layers it skips were doing work.
3. **The wall clock does improve, and only mildly.** Paired runs (identical work vs exiting),
   6 repetitions each, 256 steps: median **1.30×**, range **1.13–1.36×**. It is not more,
   because a skipped layer still pays its Q/K-V projection to keep the KV row, so the saving is
   the attention read-out plus the FFN — not the whole layer.

An earlier single-shot reading of this same configuration suggested *no* speedup at all; the
paired measurement above refuted it, because this host drifts ~20 % run to run on identical work.
**Use paired measurements for any speed claim about this feature.** The same caution applies to
`layer_passes_executed`: it counts *full* layer passes and deliberately does not count the
Q/K-V work a skipped layer still does, so it understates the cost of a shallow token.

### 25.5 Verified

`Gate R` (`tests/test_gateR_dynamic_depth.cpp`), 6 checks:

* **R0** the default path never evaluates the criterion at all;
* **R1** `mode = 0` is **bit-identical** — same tokens, `max |Δlogit| = 0.0` — so dynamic depth
  cannot be enabled by accident;
* **R2** the gate is **reachable**: exits and layer passes saved are both non-zero. This is the
  assertion that was unsatisfiable while the gate sat after a `continue` and was dead code;
* **R3** shallow logits stay finite and non-degenerate, and genuinely differ from full depth
  (so "early exit" is not a no-op that reports savings);
* **R4** a measured reduction in layer passes actually executed, counted inside the loop;
* **R5** exits never outnumber decode steps — prefill never exits.

`make check` 42/42 and `make check-asan` 42/42 pass with this gate in the matrix.

**What is NOT run.** No real 7B-class checkpoint (only generated fixtures of 4 and 24 layers); no
long-context behaviour; the criterion has not been validated against a *trained* early-exit head,
which is the only configuration where the papers' result would be meaningful.

---

## 26. Checkpoint contracts: refused, or executed — never silently half-run (v1.9)

Two checkpoints from a real model collection exposed a failure mode this engine could not
previously see: **a file that loads, runs at full speed, produces fluent output, and does not
use a large fraction of its own weights.**

### 26.1 The case that prompted this

`Falcon-H1-Tiny-Coder-90M` is a *parallel hybrid*: every block runs Mamba2/SSM state mixing
**and** attention, adds them, then the FFN. Its GGUF is keyed `general.architecture = falcon-h1`.

That string was not in the architecture registry. It fell through to the final `else`, which
set `ArchFamily::MIXTRAL`. Consequences, all silent:

* `layer_is_gdn()` was false on all 24 layers, so the GDN binder block never ran and the
  `ssm_*` tensors were backed into the arena and never executed;
* ~~the file has no `attn_output`, so `ssm_out` was bound as the attention output~~
  **CORRECTION (v1.10): this was wrong.** The file *does* contain `blk.N.attn_output.weight`
  `[512, 512]` as a proper attention output projection, distinct from `blk.N.ssm_out.weight`
  `[768, 512]`. The `attn_output` -> `ssm_out` fallback is real code, but it was **not
  triggered by this file**. See §27 for the corrected account.

Measured proof, not inference: **zeroing the payload of all 168 `ssm_*` tensors produced
byte-identical output** on two different prompts (`md5` identical). The model was answering
with every layer's sequence mixing removed.

The engine also cannot host this architecture even in principle yet: Falcon-H1's SSM carries a
`D` skip term (`ssm_d`, shape `[1, 24]`) and Moksha's `gdn_step_and_query` has no such term
(`grep ssm_d` finds only `ssm_dt`/`ssm_d_state`). Registering the name alone would have produced
a *different* wrong answer.

### 26.2 What was changed

| Change | Where | Why |
| :--- | :--- | :--- |
| Unknown architecture **refused** instead of defaulting to Mixtral | `arch_registry.cpp` | A refused load is recoverable; a confident wrong answer is not |
| `mixtral` named explicitly | `arch_registry.cpp` | It was previously reached only through the fallthrough, so removing the fallthrough would have broken it |
| Structural contract check | `arch_registry.cpp` `kLayerContracts` | Architecture-independent: *attention present without `attn_norm`* and *recurrent block present but incomplete* are refused on every layer |
| Refusal names the tensor | `ModelHParams::contract_error` → engine `last_err_` | A diagnosis, not just a failure |
| `blk.N.ffn_norm` accepted | `bytecode.cpp` | Falcon-H1 GGUFs use the bare spelling while every sibling tensor carries `.weight` |

Refusals now read:

```
Unsupported model architecture (layer 0: attention present without attn_norm.weight
  (missing blk.0.attn_norm.weight))
Unsupported model architecture (layer 0: recurrent block present but incomplete
  (missing blk.0.ssm_conv1d.weight))
```

### 26.3 The `ffn_norm` alias is bit-identical

`blk.N.ffn_norm` is accepted as a synonym for `blk.N.ffn_norm.weight`. Verified by renaming the
tensor in a real checkpoint and comparing: **max |Δlogit| = 0.0**. Same bytes, same arithmetic.

### 26.4 What could NOT be fixed

`Bitnet-SmolLM-135M-Q3_K_M.gguf` is **unrecoverable**, and the refusal is permanent by design.

It has 8 tensors per block — `attn_q/k/v/output`, `ffn_gate/up/down`, `ffn_norm` — where a llama
block needs 9. `attn_norm` (the pre-attention norm) is absent. This is not a naming variant:

* the string `attn_norm` occurs **zero times anywhere in the file**, including inside the
  tokenizer vocabulary blob, as does `post_attention_norm`, `ln_1` and `input_layernorm`;
* the payload is **contiguous with no unexplained gaps** — each tensor offset follows exactly
  from the previous tensor's size — so the data is not present under another name;
* the omission is uniform across all 6 layers, the signature of a converter template bug rather
  than a damaged block.

Attention over an un-normalised residual is not a degraded answer, it is a different function.
No correct running of this file exists from this artefact; it needs re-exporting from the
original weights. If Moksha "made it work", it would be inventing the missing norm.

### 26.5 Verified

`Gate S` (`tests/test_gateS_checkpoint_contract.cpp`), 10 checks:

* **S1** an unregistered architecture is refused, not defaulted;
* **S2** attention presenting without `attn_norm` is refused;
* **S3** an incomplete recurrent group is refused;
* **S4** the refusal names the offending tensor;
* **S5** the bare `ffn_norm` spelling is accepted and is **bit-identical** (`max |Δlogit| = 0.0`);
* **S6** a complete, registered checkpoint still loads — no over-rejection;
* **S7** the two architectures whose attention is *sparse by construction* —
  `deepseek32` (V3.2-Exp) and `deepseek41` (V4.1) — are **refused**, and the refusal names
  the lightning indexer. Both used to match the `deepseek2` prefix and run as ordinary MLA
  with full attention over a checkpoint trained to run top-k attention: every
  `blk.N.indexer_*` tensor loaded and read by nothing. A different function, not a slower
  one. Verified per tag by breaking one branch at a time.

Two bugs were found in the gate itself while writing it, both of which would have made it pass
for the wrong reason: a GGUF string rename that changed the byte length (silently corrupting the
header, so the file was refused as *unparseable* rather than by the contract), and a kv walker
that dropped the 4-byte value-type tag. A test that asserts "was refused" must also assert *why*,
or a malformed fixture reads as a pass.

`make check` 42/42 and `make check-asan` 42/42.

### 26.6 The half-read file: tensors nothing asked for (v1.11)

§26 refuses a file whose *structure* the engine cannot honour. It says nothing about a file
the engine can honour and does not: every tensor it wants is present and correctly shaped, and
some tensors in the file are read by nothing at all.

The case in this tree was `deepseek32`, which matched the DeepSeek V2/V3 family by prefix. Its
sparse-attention indexer tensors were bound into the arena and never read. The run was fluent,
fast, and a different model — with no warning on any stream.

**What happens now.** After the expert index is built, `audit_tensor_consumption()`
(`src/vm/tensor_accounting.cpp`) reports every tensor in the file that no code asked for by
name, through the existing `moksha_open_warnings()` channel:

```
unread tensor blk.12.attn_indexer.weight (4.0 MiB)
1 tensor(s), 4.0 MiB, are in the file and nothing asked for them by name, so the
forward pass never reads them. If this checkpoint is a newer revision of the architecture
than this engine implements, the prediction is missing whatever they carry.
```

It does **not** refuse. An unread tensor is not proof of a broken checkpoint — this engine
deliberately does not implement everything, and a file may carry a head a given run does not
enable. Naming it turns *silently wrong* into *loudly partial*.

The mechanism deliberately carries **no list of tensor names**. A list is a second parser: it
drifts from the binder the moment a spelling changes, and it has to be extended per
architecture — the same maintenance that produced the silent case. Instead the GGUF index
records, per tensor, that its name was asked for (`GgufReader::find_tensor`), and the audit
reports the ones nobody asked about. The answer comes from the loader's own behaviour.

Two things it reports specially, because naming fifteen tensors would bury the finding: a
whole block past the decoder stack is one line, and a NextN/MTP head that was not loaded is
one line.

**What it cannot tell you** is whether the unread tensor *matters*. An extra norm and a
sparse-attention indexer produce the same line.

`Gate AN` (`tests/test_gateAN_tensor_accounting.cpp`), 24 checks, including both controls: a
complete dense file and a complete MoE file each report **nothing**.

### 26.7 Still open

* **Falcon-H1 is not runnable.** It is now refused with a clear message instead of being run
  incorrectly. Supporting it needs the parallel SSM+attention block and the `D` skip term, and
  cannot be validated without a reference implementation.
* The contract table covers the two shapes seen so far. A novel hybrid (e.g. one whose recurrent
  part is not triggered by `ssm_in.weight`) would still slip through; the general defence is
  refusing unknown architectures, which is now in place.
* **Sparse-attention models are refused, not run.** `deepseek32` and `deepseek41` need a
  lightning indexer to choose top-k KV per token; this engine has no indexer and computes
  full attention. Implementing it is the only way to run those checkpoints, and it is
  beyond a loader change.

---

## 27. Falcon-H1 and Bitnet, re-examined against the reference implementation (v1.10)

§26 said the Falcon-H1 file could not be supported without a reference implementation to
validate against. tiiuae publishes one: `github.com/tiiuae/llama.cpp-Falcon-H1`. It was cloned
and built here (cmake+ninja, `libllama.so`, no GPU). Three findings, one of which corrects §26.

### 27.1 CORRECTION: the `ssm_out` claim in §26 was wrong

§26 stated the file "has no `attn_output` (its output projection is `ssm_out`), and the binder
falls back from `attn_output` to `ssm_out` *unconditionally* — so the SSM output projection was
used as the attention output matrix." **That is false.** The file contains, on every one of 24
layers:

```
blk.0.attn_output.weight   [512, 512]   Q4_K
blk.0.ssm_out.weight       [768, 512]   Q4_K
```

`attn_output.weight` is present and correctly dimensioned. The `attn_output` -> `ssm_out`
fallback is real code in `bytecode.cpp`, but **it was not triggered by this file**. The
consequence of the misclassification was narrower than §26 claimed: attention ran normally; the
SSM branch did not run at all.

What remains true: `layer_is_gdn()` was false on all 24 layers, the 168 `ssm_*` tensors were
mapped and never executed, and the output was therefore attention-only. The zeroed-payload
experiment that showed byte-identical output is still the evidence for that, and is unaffected.

### 27.2 The file is non-conforming: the official fork refuses it too

`convert_hf_to_gguf.py`'s `FalconH1Model.set_gguf_parameters()` writes **29** `falcon-h1.*`
keys. This file has **9**. The 20 missing:

```
falcon-h1.ssm.head_dim              falcon-h1.ssm.mamba_d_ssm
falcon-h1.attention.head_dim        falcon-h1.ssm.mamba_chunk_size
falcon-h1.num_attention_heads       falcon-h1.num_key_value_heads
falcon-h1.key_multiplier            falcon-h1.lm_head_multiplier
falcon-h1.embedding_multiplier      falcon-h1.attention_in_multiplier
falcon-h1.attention_out_multiplier  falcon-h1.ssm_in_multiplier
falcon-h1.ssm_out_multiplier        falcon-h1.mlp_gate_multiplier
falcon-h1.mlp_down_multiplier       falcon-h1.ssm.has_mup
falcon-h1.mamba_use_mlp             falcon-h1.mamba_norm_before_gate
falcon-h1.mamba_rms_norm            falcon-h1.rope_theta
```

The official fork fails on the first of these:

```
error loading model hyperparameters: key not found in model: falcon-h1.ssm.mamba_d_ssm
```

So this is **not** a Moksha limitation. A file this engine cannot run is a file the reference
implementation cannot run either. The `mradermacher.quantize_*` metadata confirms it was
re-quantized from an HF source by a tool that dropped most of the architecture keys.

### 27.3 Reconstructing the metadata is not enough

The structural values are recoverable from tensor shapes, so a test copy was built with the 20
keys restored (derived: `d_inner=768` from `ssm.inner_size`, `ssm.head_dim = 768/24 = 32`,
`attn.head_dim = 128/2 = 64`; multipliers left at 1.0; chunk size 256). That copy then failed
on a **naming** incompatibility:

```
missing tensor 'blk.0.ffn_pre_norm'
```

The fork calls the pre-FFN norm `blk.N.ffn_pre_norm`; this file calls it `blk.N.ffn_norm`.
After renaming that as well the model **loaded** — 386 tensors, KV cache allocated, hybrid
layout accepted — and then **segfaulted** on the first decode.

That is the end of the road. The reconstruction reached the point where the reference
implementation was willing to try, and the result is a crash, not a number. A reconstructed
file that crashes the reference gives **no ground truth**, which is the one thing a port needs.
An earlier hand-compiled build of the fork was first shown to be faulty (it segfaults on plain
Tiny-LLM), so this result was only accepted after rebuilding with cmake and re-running the
Tiny-LLM control, which passes: `VOCAB 32000`, `ARGMAX 278 '▁the'`.

### 27.4 Why the architecture is still a real job

From the fork's `LLM_ARCH_FALCON_H1` tensor table, each block is genuinely parallel:

| Path | Tensors | Shapes (this model) |
| :--- | :--- | :--- |
| attention | `attn_norm`, `attn_q/k/v/output`, `attn_output` | q `[512,512]`, k/v `[512,128]` -> 2 KV heads x 64 |
| SSM | `ssm_in`, `ssm_conv1d(.bias)`, `ssm_dt.bias`, `ssm_a`, `ssm_d`, `ssm_norm`, `ssm_out` | `ssm_in` `[512,1688]`, `ssm_out` `[768,512]` |
| FFN | `ffn_norm`(=pre_norm), `ffn_gate/up/down` | 768 |

The two paths are **added**, not alternated, and their head dimensions differ (64 vs 32). The
SSM needs Mamba2 chunked selective scan, a causal conv1d, `ssm_d` as a skip term, a gated RMS
norm, and per-path scalar multipliers. Moksha has a Gated DeltaNet recurrence, which is a
different recurrence with a different state update. Porting this is building Mamba2, not
registering a name.

`ssm_a` and `ssm_d` are `[1, 24]` — one scalar per SSM head, not matrices, exactly as the fork
declares them. §26's note that the `D` term was "missing from the kernel" stands; it is still
missing, and it is now confirmed against a reference rather than inferred from a grep.

### 27.5 Bitnet-SmolLM: the handbook does not change the verdict

A widely-shared four-point Bitnet implementation guide (register as LLaMA, swap in BitLinear,
unpack 1.58-bit ternary + absmax-INT8 activations, use LUT kernels) is correct **for a Bitnet
checkpoint**. It does not apply to this file, for two independent reasons:

1. **There are no norms in the file to apply it to.** §26 still holds: 8 tensors per block,
   `attn_norm` absent, zero occurrences of the string in the file, payload contiguous. Step 1
   of the guide — "register as a standard LLaMA decoder with RMSNorm" — is exactly the part
   that cannot be done, because the RMSNorm vectors are not in the artefact. The guide tells you
   how to *compute* a Bitnet model; it cannot supply data the converter dropped.
2. **This file is not 1.58-bit.** Its tensors are `Q3_K` (24), `Q4_K` (16), `Q5_K` (2), `Q6_K`
   (1) — ordinary k-quants, 5.04 bit/weight overall. `TQ1_0`/`PTQ1_0` occur **zero** times.
   Ternary unpacking has nothing to unpack. The filename says "Bitnet"; the payload is a
   k-quantized SmolLM.

On the guide's point 4: Moksha **already has** ternary LUT kernels — `TQ1_0` and `PTQ1_0` are
handled in `ref_scalar.cpp`, `quant_act.cpp`, `gemv_lut_pshufb.cpp` and the AVX2/VNNI dispatch.
What it lacks is a genuine ternary checkpoint to run them on. That is a data gap, not a code gap.

**Verdicts unchanged: Bitnet unrecoverable from this artefact; Falcon-H1 blocked on a
non-conforming file and on Mamba2.** Both refusals remain correct. The difference from §26 is
that §27 rests on the reference implementation rather than on inference alone.

### 27.6 What would unblock Falcon-H1

In order of size:

1. **A conforming checkpoint.** `tiiuae/Falcon-H1-Tiny-Coder-90M` converted with the official
   `convert_hf_to_gguf.py` from the fork — not a third-party re-quant. This alone would not
   make it run, but it would make a port *testable*, which is the blocker.
2. Then Mamba2: chunked scan, conv1d, `ssm_d` skip, gated RMS norm, per-path multipliers.
3. Then logit-level comparison against the reference on a fixed token sequence.

Step 1 is the gate. Without it step 2 produces unverifiable code.
