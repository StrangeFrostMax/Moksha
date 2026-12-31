# Moksha TODO (living)

## P0 - Correctness / Portability
- [x] Windows: full CTest pass on `build-win` (CPU variant, znver3). 43/43 PASS (fixed binder `mlock_arena` serve-reach mismatch; Gate AG now passes).
- [x] Windows server: WinSock `http_win32.cpp` added, CMake wired, openai_server POSIX calls ported, `moksha-serve.exe` builds on Windows. Smoke: GET /health -> 200 {"status":"ok"...}.
- [x] Fix CMake version drift (`CMakeLists.txt` 1.5.0 vs `include/moksha.h`/README 1.6.0) — CMake now 1.6.0.
- [x] Confirm GGUF direct-IO alignment path on Windows (`pal_windows.cpp`): NO_BUFFERING+OVERLAPPED handle used; direct reads require 4KB-aligned dst/offset/len (checked), falls back otherwise; sync read path present. (code evidence; gateB/gateG pass on Windows).

## P0 - Quant coverage (all quants models have)
Models seen locally: IQ2_XXS, IQ3_S, IQ4_XS, Q4_K, Q8_0, PTQ1_0 etc.
- [~] Add missing GGUF IQ types to `src/core/types.h` + dispatch/ref_scalar/harness: IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M, IQ3_XXS, IQ3_S, IQ3_M, IQ1_S, IQ1_M. DONE: IQ2_XXS,IQ2_XS,IQ2_S,IQ3_XXS,IQ3_S,IQ1_S,IQ1_M (GGML refs: betelgeuse ggml-common/quants; IQ3_S quantize ref llama.cpp ggml-quants.c) — type defs+wiring, dequant, q8_K-dot gemv, quantize, roundtrip tests, harness. PENDING: IQ2_M/IQ3_M (blocked: no verified GGML layout/ref in local betelgeuse/llama.cpp/Strata).
- [x] Add correctness tests (dequant/gemv) for each new IQ type (scalar reference first). `tests/test_iq_kernels.cpp` (CTest) — scalar dequant+dot == scalar gemv == opt for all 7. PASS.
- [x] Add quantize paths + roundtrip correctness for implemented IQ types. `src/kernels/iq_quantize.cpp` wired in `quantize_f32_to_ggml_row`; roundtrip `max|gemv-dequantdot|=0` for IQ2_XXS/XS/S/3_XXS/3_S/1_S/1_M (rel_rmse 0.342/0.350/0.334/0.371/0.660/0.868/0.915). PASS.
- [ ] Add AVX2/NEON fast paths after correctness. (IQ3_S AVX2 attempt regressed 0.77x vs scalar q8k-dot and was reverted; needs proper SIMD design.)
- [~] Extend `tools/moksha_kernel_harness.cpp` to cover all supported types (including IQ/K/PQ/PTQ/TQ). Covers Q4_0/1/5_0/1/8_0, Q2_K/3_K/4_K/5_K/6_K, Q1_0/2_0, IQ4_NL/IQ4_XS, TQ1_0/2_0, PQ1_0/2_0, PTQ1_0, IQ2_XXS/XS/S/3_XXS/3_S/1_S/1_M. Selfcheck compares opt-vs-scalar.
- [~] Ensure `gguf_reader/arch_registry` accept/load models using these quants end-to-end. Supported-arch end-to-end decode runs: PTQ1_0 `E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf` (13.0 tok/s 4T), IQ1_M `E:\Qwen2-1.5B-Instruct.IQ1_M.gguf` qwen2 (5.5 tok/s 4T), IQ3_S `E:\s1-mini-IQ3_S.gguf` (13.0 tok/s 4T). Unsupported-arch (not quant failures): phi3, DeepSeek-V4/V4.1, Inkling/Muse-Glimmer/Laguna/Qwen3.8-Flash-Next.

## P1 - Performance (sherlock-proven gaps)
Baseline (5600X, znver3, Llama-3.2-1B Q8_0, RESIDENT, 4T): prefill 34.5/decode 28.3 tok/s; 6T 41.2/28.0 tok/s; DRAM peak 39.8 GB/s (4T). Decode BW-bound.
- [x] Add threadpool wait/barrier counter (sync trap) and per-layer norm timer (close remaining 0.5%). TP dispatches/futex waits printed in SHERLOCK trace (e.g. 20 steps: dispatches=1717 futex_waits=198). Norm timer added (decode-path): 20 steps, 661 calls, 0.47ms total (~0.18%) on 1B Q8_0/4T.
- [x] Add in-repo multi-thread DRAM read microbench (1/2/4/6T) to settle real ceiling. (harness --bw: 1T 30.1, 2T 34.6, 4T 39.8, 6T 36.1 GB/s on 5600X)
- [ ] Reduce GEMV barrier count/token if sync wait is measurable.
- [ ] Improve weak kernels (harness, single-thread, 256x4096): Q1_0 1.76, PQ1_0 1.88, TQ1_0 2.09, PQ2_0 2.37, Q2_0 2.46, Q4_1 4.23, Q5_1 4.34, Q2_K 4.50, Q3_K 4.59 (2026-06 baseline, znver3). New IQ q8_K-dot scalar paths (2026-06, no AVX2): IQ2_XXS 0.50, IQ2_XS 0.60, IQ2_S 0.62, IQ3_XXS 0.73, IQ3_S 0.75, IQ1_S 0.50, IQ1_M 0.42 GB/s (was 0.08-0.17 dequant-fallback).
- [ ] Keep Q8_0/Q4_K/Q6_K fast paths; re-bench after any change (gateA + harness + model decode).

## P1 - Instrumentation / Observability
- [x] Keep `[SHERLOCK]` trace behind a flag/env (`MOKSHA_TRACE=1`). Gated in `engine.cpp`; silent by default, prints with `MOKSHA_TRACE=1`.
- [x] Add bytes/read, rows*cols, and calls per component to trace. Evidence (1B Q8_0, 4T, 20 decode steps, MOKSHA_TRACE=1): gemv total 1621 calls/14429 MiB (attn 1280/3400 MiB, ffn+other 341/11029 MiB), logits 20 calls/5323 MiB rows=128256 cols=2048, norm 0.43ms/661 calls, tp dispatches=1717 futex_waits=198.
- [x] Add logits GEMV size/bytes in trace. SHERLOCK shows logits rows/cols/calls/bytes+time (e.g. 1B Q8_0 4T: 128256x2048, 20 calls, 5323 MiB/20 steps, ~7.75ms/step).

## P2 - Veltra-inspired (only if measured/useful)
- [x] Evaluate C API surface parity: Moksha has richer C ABI (open/plan/prefill/decode/sample/spec/batch/kv-autotune/early-exit/route-digest/trim/stats). Veltra has simpler C API (open/chat_tokens/generate-callback/reset + kernel selftest). Gap: Moksha lacks streaming callback convenience wrapper; Veltra lacks batch/plan/autotune controls. No code change now.
- [x] Evaluate converter/pack tooling gaps: Moksha is GGUF-native (`moksha-pack` makes `.moksha.bp` sidecar; no HF->GGUF converter). Veltra uses HF/GGUF->VLT/LBT converters (`veltra convert`, python export scripts) and ships conversion UX. Gap: no in-repo HF conversion; users rely on external GGUF.
- [x] Evaluate backend abstraction: Moksha uses KernelTable+dispatch (AVX2/VNNI/NEON) and experimental Vulkan UMA; Veltra uses ComputeBackend (CPU/CUDA seam). Current evidence shows CPU BW-bound; backend abstraction refactor not justified until a real second backend is ready.

## Done (this session)
- [x] Windows CPU variant builds (MinGW g++, Ninja, CMake).
- [x] Zen3 global tuning (`MOKSHA_CPU_ARCH` -> -march=znver3 -mtune=znver3).
- [x] Dense/MoE smoke runs on Windows (Llama-3.2-1B, Ornith-35B-A3B).
- [x] Full sherlock trace + FFN/logits instrumentation.
- [x] Kernel harness (`tools/moksha_kernel_harness.cpp`) with scalar vs opt results.
- [x] Veltra flow chart + comparison.
- [x] 3-iteration 3-way adversarial debate recorded.










