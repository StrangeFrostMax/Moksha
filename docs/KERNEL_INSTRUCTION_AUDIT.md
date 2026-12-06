# Instruction audit: what is missing, and what it would buy

An instructional catalogue was proposed for this tree: integer dot, BMI2 bit
manipulation, FP approximations, shuffle/permute, streaming memory, and a
four-stage CPU "translation box" (profilers → lower → schedule → emit) that would
own kernel selection behind a tile IR, with JIT emission.

This note records what is already present, what is genuinely absent, and what the
measured ceiling says the absent parts could be worth. Every claim is grep- or
bench-marked against this tree; nothing here is a plan, and no number is a target.

## Already present

Confirmed by reading the source, not by trusting a summary:

| Claimed | Status here | Where |
| --- | --- | --- |
| `vpmaddubsw` + `vpmaddwd` int8 dot | present, core primitive | `gemv_vnni.cpp` (`avx2_dpbusd_u6_s8`), `arm_neon/gemv_dotprod.cpp` |
| `vpdpbusd` AVX-VNNI | present, selected at runtime | `fill_avx_vnni_kernels`, `dispatch.cpp` |
| `vpshufb` 16-byte LUT dequant | present for **14** types | `gemv_lut_pshufb.cpp` (IQ4_NL, IQ4_XS, Q4_1, Q5_0, Q5_1, TQ1_0, TQ2_0, Q2_K, Q3_K, Q1_0, PQ1_0, Q2_0, PQ2_0, PTQ1_0) |
| F16C (`vcvtph2ps`) | present | throughout the Q4_K/Q8_0 kernels |
| `vzeroupper` | **not needed** — the whole tree is compiled baseline AVX2 with no SSE/AVX boundary to cross | — |
| `prefetcht0/nta` | present, **one site** | `load256_maybe_stream`, `gemv_vnni.cpp:48` |
| `popcnt` | present | `kv_fetch.cpp:11` (`popcnt64_fast`) |
| CPUID-driven ISA selection | present | `topology.cpp` + `dispatch.cpp` |

So the integer-dot core, the LUT path, and the ISA dispatch are not gaps. The
catalogue reads as a description of what this tree already does.

## Genuinely absent

| Absent | Evidence | Consequence |
| --- | --- | --- |
| `pdep`/`pext` | zero hits in `src/`, `include/`; `bitplane_pack.cpp` uses plain shifts | unfelt at inference time: bit-plane packing is a one-time file transformation, not a decode-path op |
| Non-temporal **store** (`movntdq`/`movntps`) | **zero** `_mm_stream*` in the tree | possibly relevant, see below |
| `clzero` / `clwb` / `clflushopt` | zero hits | no use case in a preallocated-arena design that never frees |
| Tile IR / lowering layer | no JIT, no `mmap(PROT_EXEC)`, dispatch is a per-function-pointer table | see "the box" below |

## The measurement that matters

`moksha-bench` now measures the DRAM triad ceiling next to the GEMV kernel, because
without it the "effective weight BW" line invites the wrong conclusion. On this
host (1 physical core):

```
Q4_K GEMV (1 thread, best of 7): 10.23 GB/s effective weight BW | 36.36 GFLOP/s
DRAM stream (1 thread, best of 5): 13.46 GB/s read+write | 8.97 GB/s read
Q4_K GEMV above streams 0.56 MiB of weights -- L2-RESIDENT
GEMV as a fraction of the read ceiling: 114%
```

**The GEMV microbenchmark exceeds the machine's measured read ceiling, which is
proof that it is not reaching DRAM at all.** Its fixture (512 × 2048 Q4_K, 0.56
MiB) is L2-resident, so that 10.2 GB/s is a cache throughput. It has been the
headline number in this bench and it cannot answer "how fast are we streaming
model weights", because it never streams any.

That is the most useful thing an audit of this kind has produced: not an
instruction, but the discovery that the yardstick was measuring the wrong thing.
The benchmark now says so in its own output rather than leaving the reader to
notice that 114% of a ceiling is impossible.

One-sample numbers were the other problem: three identical runs of the GEMV loop
reported 9.31, 4.76 and 8.55 GB/s. Both figures are now best-of-N (7 and 5), which
is stable to ~2% across runs (10.01 / 10.18 / 10.10).

## What the ceiling says about instruction work

For a model whose weights do not fit in L3 — which is every model anyone cares
about here — decode throughput is bounded by the 9 GB/s read line, not by the
instruction mix. The integer dot pipeline is already fast enough that weight
delivery is the binding constraint: the GEMV hits 36 GFLOP/s while starving for
bytes.

Therefore, ranked by expected effect on a real model:

1. **Prefetch/cache policy** — the one that moves the second number. There is
   exactly one prefetch site in the tree, and it is gated on
   `is_cold_stream` (`gemv_vnni.cpp:48`), a flag that **no call site in
   `src/vm/` or `src/moe/` sets to true**. Every `gemv_rows` call in the engine
   passes `false`. The NTA path is written, is correct, and is unreachable.
2. **Batched attention** — the measured prefill plateau (`PREFILL_DIAGNOSIS.md`).
   Prefill is 2.1x decode resident (72.7 vs 34.4 tok/s) and 3.1x paged (73.2 vs
   23.8); a fully batched engine gets an order of magnitude more, and the obstacle
   is a per-token attention walk, not an instruction.
3. **Non-temporal stores for logits/KV writes** — worth **measuring**, not
   assumed. The write stream competes with the weight-read stream for L3 and for
   DRAM bandwidth; bypassing cache for write-once data is the textbook fix, but
   the KV write is read back on every subsequent token, so a naive NT store could
   be a pessimisation. This one needs a benchmark before a claim.
4. **New instructions** — last. The tree already uses the ones that matter for
   quantised dot products on x86 and ARM.

## On the "translation box"

The design is coherent and there is prior art: XNNPACK's microkernel selection,
and ggml's own per-type dispatch, both do "pick a lowering for this shape and this
ISA". It is not what this tree is missing, for three reasons:

- **Dispatch already exists and is per-function, not per-graph.** `dispatch.cpp`
  fills a `KernelTable` of function pointers by CPUID. A tile IR would replace a
  working 40-line selector with a compiler. The win a JIT offers is fusing across
  operators, which this engine already does by hand at exactly the points where it
  pays (`fused_gate_up`, `act_fused`, packed QKV in one pass) — and which the
  measurements above show is not the constraint.
- **A JIT makes the bit-exactness gates unprovable.** This tree's central
  correctness property is that every quantised path is bit-identical to the scalar
  oracle, and `parallel_gemm` documents at length that a change of summation order
  is exactly what broke Gate G9 on ARM and not on x86. Generated code that varies
  with the cost model makes "identical on every backend" a claim about the
  generator, not about the kernels. That is the same reason the memory note
  records the Vulkan shader being F32-only: the cheap win is available and gets
  refused to keep an invariant.
- **No measured bottleneck points at it.** Every number above points at memory.
  Building the box first would optimise the part that is already fast.

If this tree ever gains a second code generator — a GPU backend with real tile
semantics, say — the IR becomes worth having as the thing both backends lower
from. As a CPU-only replacement for a function-pointer table, it is a large
surface for no measured gain.

## What is not claimed

Nothing here was measured on Zen3. This host is a Xeon VM with one physical core
and no AVX-VNNI; Zen3 specifics (`clzero`, `rdpru`, SSE4A `extrq`/`insertq`) are
untested and unused, and the AVX-VNNI kernel did not run in any measurement above.
The DRAM ceiling of ~9 GB/s is this sandbox's, not a desktop's, and a Zen3 machine
with dual-channel DDR4 will move far more. The ordering above would survive that
change — it is an ordering of *which constraint binds*, and it does not depend on
the constant.
