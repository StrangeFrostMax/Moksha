# Hardware targets: what runs, what almost runs, and what cannot

Written to close the open hardware question. It is graded: a row is **SUPPORTED** only if
there is a kernel path in the tree *and* a CI target that builds it; anything weaker is
labelled weaker.

---

## 1. The four machines asked about

| Target | Verdict | Why |
|---|---|---|
| **Intel 8088** (1979, 4.77 MHz, 8/16-bit) | **NO** | Not a performance question — a feasibility one. Requires x86-64 with SSE2 as the floor: the engine is C++20 with 64-bit pointers, arena `mmap`, `std::atomic`, and `__m256i`/`__m128i` intrinsics in every kernel. `sizeof(void*) == 2` breaks the ABI; there is no 64-bit address space to mmap a 90 MB GGUF into; and no compiler targeting it supports C++20. The arithmetic is also not closable: a single Q4_K dot product is ~256 multiply-accumulates, an 8 MHz-class part with no FPU performs those in software, so one token would take longer than the age of the hardware. |
| **Intel 555** | **NO — and the part is not identified** | No Intel part is named "555". The plausible readings are the 8086-era 8085 (8-bit, same verdict as the 8088) or a typo. **Nothing in this document should be read as an assessment of a specific part** — if this is a real machine, name the CPU model and the question becomes answerable. |
| **RV32** (32-bit RISC-V, e.g. RV32IMAC) | **NO as a target; RV64 partly** | Same ABI problem: 32-bit pointers, `size_t` is 32-bit, and the KV arena planner addresses >4 GiB of virtual space on a 1M-token context. There is also no RV vector-extension kernel path in the tree at all — `src/kernels/` has `x86_avx2_vnni`, `arm_neon`, `vulkan`, `ref_scalar`. A 32-bit RISC-V build would fall back to `ref_scalar` and, before that, fail to compile the pointer widths. **RV64 with the V extension** is the only RISC-V shape worth revisiting, and it would be a new kernel backend, not a port. |
| **741** (the op-amp, presumably) | **NO — category error** | An analogue operational amplifier cannot execute a transformer. If the question was about a machine numbered 741, it is unidentified and cannot be assessed. |

Statement of scope: the engine's floor is **x86-64 with SSE2** or **ARMv8-A (AArch64)**
with `dotprod`, or **any** of the above plus a Vulkan device for the expert path. Below
that the answer is architectural, not an optimisation.

> **Correction, after reading Kraken-x.** Its `rv32/` component is an **RV32I+M
> interpreter** (64 KiB of bounded memory, a bit-deterministic trace) used as a software
> oracle for a tensor pipeline — *not* a RISC-V build target, and it explicitly "never runs
> inside a transformer forward pass". So it does not contradict the table above: that
> project does not run models on RV32 either. The reusable idea is the *shape* — a fixed
> ISA as a drift-proof correctness oracle, versus our `ref_scalar`, which is only as stable
> as the compiler that built it. Recorded as a proposal in `docs/KRAKEN_X_REVIEW.md` §1,
> not adopted.

## 2. What is actually supported

The supported set is exactly the CI matrix, which is the only definition that cannot rot:

| Target | Requirement | Kernel path | CI |
|---|---|---|---|
| **Linux x86-64** | AVX2 (AVX-VNNI used when present) | `src/kernels/x86_avx2_vnni` | ✅ `Linux x86-64 (AVX2 + Zero-AVX512/AMX Purity Gate)` |
| **Linux x86-64 (VEX256)** | AVX-VNNI via 256-bit VEX | same, `-mavxvnni` dispatch | ✅ `CMake + Ninja + VEX256 AVX-VNNI Dispatch` |
| **Linux ARM64** | ARMv8-A `dotprod`; `i8mm`/`smmla` used when present | `src/kernels/arm_neon` | ✅ `Linux ARM64 (NEON + SDOT + ARMv8.6 I8MM SMMLA/USMMLA)` |
| **Android arm64-v8a** | NDK, Bionic, `dotprod` | `arm_neon` | ✅ `Android NDK Cross-Compile` |
| **Windows x64** | MSVC C++20, Overlapped IOCP, `WaitOnAddress` | `x86_avx2_vnni` | ✅ `Windows x64 (MSVC C++20 ...)` |
| **Vulkan device (optional)** | UMA-capable, for expert affinity | `src/kernels/vulkan` | builds; device-gated tests skip without a GPU |

**One hard constraint worth stating plainly:** AVX-512 and AMX are **deliberately
refused**, and there is a CI gate that fails the build if they appear. The reason is in
`docs/MERITS_APPROACH_AND_LIMITATIONS.md` §1.2 — downclocking on the target laptop class
plus the intent to compute on compressed representations in 256-bit registers. A machine
whose *only* fast path is AVX-512 will run the AVX2 path.

## 3. What a 32-bit or 8-bit port would actually require

Recorded so the answer is not "it's just a recompile":

1. **Pointer width.** The whole engine assumes 64-bit pointers and `size_t`. Arenas, the
   KV planner (`estimate_arena_bytes` returns uint64), GGUF mmap offsets and the GGUF
   tensor table all exceed 32-bit addressing for any real model.
2. **A new kernel backend.** Neither `ref_scalar` nor any SIMD path exists for RV32/8088.
   `ref_scalar` alone is a correctness reference, not a runner (it exists so the SIMD
   kernels have an oracle — see Gate A).
3. **A different storage strategy.** The two regimes in `DensePingPongStore` /
   `PhysicalStore` assume `mmap` + `madvise` + async DMA. None of that exists on 8088;
   some exists on RV32 Linux.
4. **Model size.** The smallest fixture in the tree is a 90 MB Q4_K_M checkpoint. The
   smallest interesting model is a few hundred MB. A 32-bit address space can hold the
   weights only with an entirely different streaming design.

Point 4 is the honest headline: even with unlimited engineering, the memory wall moves the
problem to "which model can fit", and the answer for these machines is "none that this
engine targets".

## 4. If the question was about something else

The four identifiers came without model numbers. If the intent was, for example, a
specific SBC or a specific old workstation, the useful reply needs the CPU model, the RAM,
and the storage; with those, §2 answers it immediately (the machine either exposes SSE2 /
AArch64 `dotprod` or it does not).
