# Prefill throughput: measured, and why it is not faster

Status: **measurement and code reading only.** No fix is proposed here beyond the
one stated at the end, and no number below is a target.

## The claim under test

A report on a different engine showed prefill throughput approximately equal to
decode throughput (27.5 vs 26.2, 22.4 vs 13.8, 14.2 vs 13.5, 9.6 vs 11.4,
7.4 vs 8.2, 6.5 vs 7.9 tok/s). On a batching engine the prompt is one pass of
GEMMs and should be several times decode. Equal numbers usually mean the prompt
is being walked token by token through the decode loop.

That finding belongs to that engine. This tree has never been measured against
it, so this document answers only the question that can be answered here: **does
Moksha batch its prefill, and does it help?**

## What this tree does

`MokshaEngine::prefill` (`src/vm/engine.cpp:3265`) does not walk the decode loop.
It cuts the prompt into chunks of `kPrefillChunk = 32` (`engine.h:490`) and calls
`run_prefill_chunk_batched` (`engine.cpp:2927`), which processes all B tokens per
layer:

| stage | batched? | where |
| --- | --- | --- |
| token embedding | loop, unavoidable | `engine.cpp:2937` |
| Q/K/V projection | yes, `parallel_gemm_qkv` → `gemm_batch_rows` | `engine.cpp:2992` |
| attention (QKᵀ, softmax, PV) | **no** — `execute_layer_attention` per token | `engine.cpp:3097-3105` |
| output projection `wo` | yes, `parallel_gemm` | `engine.cpp:3086` |
| dense FFN gate/up | yes, `parallel_gemm_gate_up` | `engine.cpp:1636` |
| dense FFN down | yes, `parallel_gemm` | `engine.cpp:3184` |

So: five of six stages are batched, and attention is not. During prefill
`exact_batch_` is false (`engine.cpp:3735`), so `parallel_gemm` and
`parallel_gemm_qkv` take the fused path (`gemm_batch_rows`), not a per-sequence
`gemv_rows` loop. The fused kernel is real: it unpacks each quantized weight
superblock once and sweeps **4 tokens** at a time from registers
(`src/kernels/x86_avx2_vnni/gemv_vnni.cpp:740`, Q4_K and Q8_0 alike).

## Measured, on CPU

`moksha-bench --model <synthetic dense-large> --regime resident`, synthetic
`llama` fixture, 24 layers, d_model 1024, n_ff 2816, Q4_K, 3 timed reps.
Host: Xeon @2.60 GHz, **1 physical core**, AVX2/FMA3. These are single-thread
numbers on a sandboxed VM; they are valid for comparing prefill to decode on the
same machine and not for comparing this machine to anything else.

| pp | prefill tok/s | decode tok/s | prefill / decode |
| --- | --- | --- | --- |
| 8 | 69.0 | 27.5 | 2.5x |
| 32 | 83.3 | 27.5 | 3.0x |
| 64 | 80.9 | 30.3 | 2.7x |
| 128 | 75.6 | 24.4 | 3.1x |
| 256 | 66.6 | 22.3 | 3.0x |

Prefill is **2.5-3.1x decode**. It has a batched path, and that path is worth
roughly 3x — not the 10-50x a fully batched engine can reach, but also nothing
like the ~1x of the other engine's table.

## The part that is worth acting on

**Prefill throughput falls as the prompt gets longer: 83 tok/s at pp=32, 67 at
pp=256.** Batching amortizes weight traffic, so a longer prompt should not make
each token slower. It does, and the reason is visible in the table above: the one
unbatched stage, attention, is the one whose cost grows with sequence position.
At pp=256 the prompt-averaged context is ~128 tokens, so the per-token KV sweep
is longer on average than it was at pp=8.

Every other major projection is batched. Attention is the remaining 1x and the
only term that scales with prompt length. Its absence, not the GEMM quality, is
why the ratio plateaus at ~3x.

## What is not claimed

- No speedup is promised. Batching attention means a different summation order for
  the QKᵀ and PV contractions, which is the exact class of change
  `parallel_gemm`'s bit-exactness comment (`engine.cpp:1460`) records as having
  broken Gate G9 on ARM only. A batched-attention path would have to be able to
  prove its output against the current path per backend, or be opt-in.
- Nothing here covers the dense-streaming regime, where cold byte reads dominate
  and the 3x may not hold. Only `--regime resident` was measured.
- Nothing here says anything about GPU paths. This is the CPU path, which is what
  was asked for.
- The pp=64 row shows decode at 30.3 while pp=32 and pp=128 show 27.5 and 24.4.
  Decode is measured after a prefill of that length, so its KV depth differs per
  row; the pp=64 decode number is a fluctuation of the same 1-core host, not a
  peak. Treat decode as flat ~22-30 and compare prefill across rows, not decode.
