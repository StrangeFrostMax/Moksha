# Kraken-x: what its RISC-V component actually is, and what was taken from it

Reviewed `github.com/riteshnair/Kraken-x` at the user's request, specifically the
"RISC-V CPU thingy". This records what it is, what it is not, and the one thing in the
repo that was a genuine gap **here**.

---

## 1. The RISC-V component is an interpreter, not a build target

`include/krk/rv32.hpp` + `src/rv32.cpp` (420 lines) plus `tools/rv32_cli.cpp` and
`tools/ta_rv32.cpp` implement an **RV32I + M** instruction interpreter:

- 64 KiB of bounded byte memory (`kDefaultMemoryBytes`), 32 registers, `misa = 0x40001100`
- full opcode coverage: LUI, AUIPC, JAL, JALR, branches, loads, stores, immediate ALU,
  register ALU with M and Zba (`sh1add`), custom-0 tensor ops
- an architectural trace with a FNV-1a `trace_hash()`, and a `state_hash()` over memory
  and tensor codes
- custom `0x0b` tensor instructions (`WB`, `VDOT`, `SMAQA`) operating on ternary weight
  codes held in a separate, store-protected memory

### It is not about running the engine on RISC-V

Its own header is explicit: *"It never runs implicitly inside a transformer forward pass
and never changes routing, sampling or expert residency."* It exists so that a 15-bit
weight-PC tensor pipeline (Qwenputer) has a bit-deterministic execution model to test
against. `docs/HARDWARE.md` lists the actual fleet as CPU backend → RX 6700 XT (RDNA2) →
RX 9070 XT (RDNA4); **there is no RISC-V deployment target anywhere in Kraken-x.**

This matters because it is the opposite of our `docs/HARDWARE_TARGETS.md` finding. That
document went looking for a machine to run the engine on and concluded RV32 is
architecturally out (32-bit pointers, no kernel backend, cannot map a real checkpoint).
**Kraken-x does not contradict that** — it does not run models on RV32 either. It runs
*arithmetic* on an RV32 model, in software, on a host.

### The honest use for such a thing

The genuinely reusable idea is the *shape*: a tiny, fully specified integer machine as a
**deterministic oracle**. Our Gate A compares SIMD against `ref_scalar`, which is C++
compiled by the host compiler — a different compiler version or `-O` level can in
principle change it. An ISA-level oracle cannot drift, because the ISA is fixed. Adopting
one is real work (an RV32 core plus an assembler for the kernels) and is recorded as a
proposal, not a result. It also has to be weighed against the fact that Gate A already
holds every format to a 1e-3 absolute bound against an FP64 oracle, and has caught every
mutant we have thrown at it.

## 2. The `expert_cpu` component — already our design

`src/expert_cpu.cpp` (423 lines) computes a routed expert on the CPU **in place on the
mmap** rather than promoting it to VRAM, on the argument that an 8 KiB activation does not
justify moving a ~1.95 MiB weight. Its header notes the CPU result is "a close
approximation of the GPU one, not a bit-identical replacement", which is why it is behind
a switch and off in gates.

**This is our Regime A.** `docs/MERITS_APPROACH_AND_LIMITATIONS.md` §1.2 pillar 1, and
`PhysicalStore::prefetch_experts_async` (`physical_store.cpp:504`) implement exactly this:
when `zero_copy_`, experts are `madvise(WILLNEED)`-warmed in the mapping and computed
there, with no user-space copy. Nothing to import.

## 3. What was actually taken: the TQ1_0 ternary dot kernel

Kraken-x's `docs/TERNARY-KERNELS.md` opens with a sentence that turned out to be true here
as well:

> The engine could *read* every ternary format and none of them had a dot kernel, so both
> Ternary-Bonsai files and BitNet expanded each weight to f32 before multiplying.

That was true of Moksha. `GgmlType::TQ1_0 = 34` existed in `src/core/types.h`, with
`block_tq1_0` (54 B), `ggml_row_bytes` support, `quant_act` support and a full
`ref_scalar` implementation — and **zero vector kernels**. Every `TQ1_0` dot fell through
to `ref_scalar`, which dequantises all 256 weights to f32 and multiplies. That is the
anti-pattern `gemv_lut_pshufb.cpp` exists to delete, on the one format whose dot is the
cheapest in the engine: one f16 scale, no bias term, no auxiliary `sum(x)` sidecar, and no
multiply in the inner loop.

### Implemented

- **x86 AVX2/AVX-VNNI** (`gemv_lut_pshufb.cpp`, dispatched from `gemv_vnni.cpp`):
  SIMD base-3 unpack (the same two-step the `PTQ1_0` path already used) into a 256-byte
  trit buffer, then eight `maddubs`+`madd` chunks. The `-1` of `xi = magnitude - 1` is
  applied once per block as a subtraction of `sum(x)`, because `maddubs` takes an
  **unsigned** first operand — so the 0..2 magnitude rides there and `x` is never negated,
  which keeps `x = -128` exact.
- **ARM64 NEON — written, failed CI, and removed.** The port was implemented with
  `vmulq_u8` / `vmull_u8`+`vshrn_n_u16` / `vdotq_s32` and is **not in the tree**. See §4: it
  failed Gate A on the ARM64 runner and there is no aarch64 toolchain here to debug it, so
  shipping it would have meant shipping a kernel nobody could execute. ARM keeps the base
  fallback, which is correct.

The decode is the reference expression, not a second algorithm: the trit of digit `n` of
byte `b` is `((uint16_t)(uint8_t)(b * 3^n) * 3u) >> 8`, evaluated identically. A kernel
that agrees to 7 decimal places but differs by one trit in one weight is a wrong answer no
benchmark would notice.

### Measured

`TQ1_0`, 256 rows × 4096 columns, activation quantised to Q8_K once per call, best-of-3:

| | time / call |
|---|---|
| `ref_scalar` (dequantise to f32) | 0.45 ms |
| new AVX-VNNI kernel | **0.16 ms** |
| **speedup** | **2.8×** |

Cosine similarity against the scalar oracle: **1.0000000**, max abs error 4.768e-07 (the
f32 accumulation order, as expected).

### Verified to have teeth

Gate A already iterated `TQ1_0` in its format list, which meant the new kernel was tested
the moment it was wired — but "the suite is green" is exactly the claim that misled us in
Gate J7c, so three things were checked explicitly:

1. **It is actually reached.** A temporary `fprintf` in the kernel printed once per gate
   run; without it, a green Gate A could have meant the old fallback still ran.
2. **Mutant 1 — drop the `-1` term**: cosine 0.4295, `[FAIL] SIMD GEMV diverged`.
3. **Mutant 2 — wrong `qs` lane (24 replaced by 16)**: cosine 0.8713, `[FAIL]`.
4. **Mutant 3 — zero the 16 `qh` trits**: cosine 0.9517, `[FAIL]`.

All three mutants were caught, and all three were re-run after the SIMD-unpack rewrite
(which initially introduced a real bug — see §4).

## 4. Two bugs worth recording, and one thing not shipped

**Bug 1 — the x86 SIMD unpack (caught locally).** The first version wrote 16 trits where 32
were needed, because `_mm_cvtepu8_epi16` widens **eight** bytes to eight i16 lanes, not
sixteen. Gate A caught it immediately (cosine **−0.016**, i.e. output unrelated to input).
Fixed by four 8-byte loads packed into two 32-byte stores.

**Bug 2 — the NEON port (caught by CI, not fixed).** The port was written from the same
template and **failed Gate A on the ARM64 runner**:

```
[FAIL] tests/test_gateA_kernels.cpp:96: SIMD GEMV diverged from FP64 reference oracle!
```

Getting that far took more work than the bug itself:

- The CI step prints only the `[FAIL]` line, not the per-format table, and the job-log
  endpoint (Azure blob) is unreachable from this environment, so the failing *format* was
  not visible. A temporary step was added to re-emit the table as `::error::` annotations,
  which are readable through the check-runs API.
- The first read of that output said `IQ4_NL` failed — an **existing** branch, not the new
  one. That was a misreading: annotations are returned newest-first, and the table is
  **reverse-chronological**, so the last row shown (`Q8_0`) is not where it stopped. The
  genuine signal was an **isolation test**: with the NEON TQ1_0 branch removed, the ARM64
  job goes green (`41s`, all six targets pass). Re-running with only comment changes
  restored the failure, so it is deterministic and attributable to this port.
- The NEON algorithm was also modelled portably (aarch64 intrinsics reproduced in scalar
  C++) against `ref_scalar`'s row expander: **0 mismatches**. So the *algorithm* is right
  and something about the intrinsic codegen on that runner is not. Without an aarch64
  toolchain here that is where it has to stop.

**Therefore the port was removed.** A kernel that cannot be compiled or run on the machine
that writes it, and that fails CI, is not shippable — and ARM correctness is unaffected,
because an unhandled type in `arm_dotprod_gemv_rows` already falls through to
`neon_base_gemv_rows` (line 415). The cost is speed on ARM, not correctness.

**What to do next, if ARM throughput for TQ1_0 matters:** reproduce locally with
`docker run --platform linux/arm64` + qemu, or take the PTQ1_0 branch (line 279) as a
template and diff the generated assembly. The two branches are one line of `qd`/`qh`
indexing apart in intent and should not behave differently, which is what makes this
worth one more attempt rather than a rewrite.

## 5. What was not taken, and why

| Kraken-x item | Why not |
|---|---|
| `Rv32` interpreter as a GRPO/RL environment, `/v1/tools/rv32` HTTP surface | Product surface with no workload here; and `S5`/`S6` are already the register's product-endpoint gaps |
| HIP/RDNA2/RDNA4 GPU path (`v_dot2_f32_f16`, WMMA) | We refuse that class of dependency by design (Vulkan host-import is our GPU path); and `M9` Vulkan affinity is still DARK |
| Q2_K/Q3_K int8 dot kernels | Already shipped here — `avx2_lut_gemv_rows` handles both, dispatched at `gemv_vnni.cpp:92` |
| `expert_cpu` in-place expert compute | Already our Regime A (§2) |
| I2_S, Q2_0, Q2_0_64 | Already handled in our LUT path |

Kraken-x is a broader engine with more quantised formats wired and a much larger test
corpus (8231 checks). The overlap with us is large; the single real hole it exposed was
TQ1_0, and that is now closed on x86 with a measured 2.8×.
