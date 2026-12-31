# Moksha Master Harness Spec

> **Revision 1.0 (final).** Merges Rev 0.2 and Rev 0.3 into one coherent document. Adds case-authoring guide, concurrency/sanitizer/fuzz modes, cross-adapter equivalence, content-addressed intermediate cache, hardware-aware case pruning, harness self-observability, checkpoint/resume, config-interaction testing, effect-size-aware sampling, baseline portability, and all remaining review clarifications. **RFC 2119 keywords (MUST, SHOULD, MAY, EXAMPLE) apply throughout.** Only MUST is enforceable by `harness validate`. Numbers labelled illustrative or hypothetical are not measurements.

---

## 1. Purpose

A single master harness that tests the whole inference pipeline piece by piece. It is **backend-agnostic**: any implementation (CPU SIMD variant, GPU API, accelerator, reference, external runtime) is a "piece" that plugs into the same stage contract. At every stage we can load/swap a piece, run it with existing upstream/downstream pieces, and measure correctness + performance.

Goal: know exactly which piece is slow/broken before moving on, how far it is from its achievable ceiling, and whether replacing it actually improves the engine.

## 2. Subsystems

The harness comprises five logical subsystems:

| Subsystem | Responsibility | Where |
|---|---|---|
| LINE TESTER | isolate and test each component | Component Inventory, Case model |
| ORACLE | independent correctness | Sections 8, 9 |
| SHERLOCK | bottlenecks, critical path, memory accounting | Sections 15–19 |
| LAB | experimental candidates, replay | Sections 22, 23 |
| GATEKEEPER | promotion to production dispatch | Sections 23, 28 |

## 3. Design (pluggable line tester, agnostic)

Pipeline (A → B → C → D → E):

- **A. Load/plan/bind** — GGUF open, metadata, arch registry, tensor bind, arena plan, weight mapping.
- **B. Quant/pack/dequant** — per-quant dequant, quantize, pack/unpack, activation quant (Q8_K/Q8_0), layout transforms.
- **C. Compute kernels** — rmsnorm, rope, gemv/gemm, attention, ffn/moe, kv ops, sampler primitives.
- **D. Runtime/engine** — threadpool, arena, kv cache, prefill/decode loop, dispatch.
- **E. End-to-end model** — real model prefill/decode/token loop.

Stages A–E are **classification labels, not the execution model** (see Section 15, Dependency-aware execution).

Each stage has:
- **Input contract** (what it consumes)
- **Output contract** (what it produces)
- **Reference implementation** (known-correct baseline for that stage)
- **Candidate implementations** (any backend/impl; not limited to any one)
- **Harness case** (fixed inputs/seeds/model slice)
- **JTAG/probe points** (named measurement points, backend-agnostic)

## 4. Piece interface

```text
harness run --case C.gemv.q4_k.m256n1k4096 --impl scalar --threads 4
```

Rules:
- MUST: same input → compare output to reference/baseline.
- MUST: same input → measure perf.
- MUST: any backend can be plugged in as `impl=<name>`; no pipeline rewrite.
- MUST: candidate runs with existing upstream/downstream pieces: `A(existing) → B(existing) → C(new) → D(existing)`.
- MUST: per component, baseline impl → candidate impl(s) → keep the Pareto-best correct candidate that also passes the end-to-end gate → next component.

## 5. Piece contract (required)

Every piece implements the canonical adapter ABI (Section 30): `describe`, `supports`, `prepare`, `run`, `measure`, `cleanup`. Pieces MUST NOT implement verify. The harness compares output to the reference and owns the verdict.

MUST: perf numbers are invalid unless verify passes.

## 6. Observability (ideology)

Three execution modes select instrumentation (Section 7). The observability ideology:

- **Very light tracing**: tracing MUST be gated/off by default; enabled only when requested (e.g. `MOKSHA_TRACE=1`). Boundary checksums are gated by the same flag.
- **Nice telemetry block** (always-available summary, human-readable, backend-agnostic): context/KV/layer passes, prefill tok/s+ms, decode tok/s+ms, TTFT, ITL p50/p95, memory/arena used/cap, cache hits/misses/cold IO, speculation accepted, policy counters, route digest. Field list in Section 29.
- **Deep trace on demand**: per-op/per-stage JTAG counters (bytes, calls, us, %) only when tracing enabled.

Example telemetry shape:

```text
--- Telemetry ---
  Context         : 4096 tokens (KV 46.45 MiB) | layer passes/token: 12 | loop x1
  Prefill         : 130 tok in 1396.01 ms (93.1 tok/s)
  Decode          : 31 tok in 785.31 ms (39.5 tok/s)
  TTFT            : 1396.01 ms
  ITL p50/p95     : 25.34 / 42.10 ms
  Memory          : 49.94 MiB used / 200.30 MiB cap
  Cache           : L hits 1006/1008 | P hits 792, misses 0 | Cold I/O 0.00 MiB
  Speculation     : 23 verify steps | 8 accepted tokens (accept_rate 0.348)
  Route Digest    : ...
```

## 7. Execution modes

`--exec verify|benchmark|diagnose` is orthogonal to `--mode quick|full|nightly|ci`. `--exec` selects instrumentation. `--mode` selects matrix size and time budget.

| exec | Allowed instrumentation | Produces |
|---|---|---|
| verify | full tensor checks, checksums, verify_diff | correctness verdicts |
| benchmark | start/stop timing only | performance verdicts |
| diagnose | full JTAG, counters, event graph | diagnoses, traces |

Rules:
- MUST: the same fixture replays in all three exec modes with the same `case_id` and `input_hash`.
- MUST: benchmark mode does no tensor hashing, no per-op logging, no debug allocations, and no per-op host synchronisation. It waits for device completion at the timing boundary only.
- MUST: performance claims come only from benchmark mode. Verify and diagnose numbers are never performance evidence.
- MUST: an instrumentation-overhead test exists. It measures trace-on vs trace-off cost per JTAG point and records the result. Target: under 2 percent for an enabled J-GEMV probe.
- MUST: trace buffers are bounded. Default policy is drop-oldest, with `dropped_count` in the jtag footer. No synchronous log writes inside kernels.

### Mode budgets (defaults, configurable)

| Mode | Wall budget | Notes |
|---|---|---|
| quick | 5 min | ≤ 10 cases, ≤ 5 runs each, warm cache |
| full | 2 h | all quants/shapes/threads per Minimum matrix |
| nightly | 12 h | full + all models + external refs + sustained |
| ci | 20 min | deterministic subset (Section 40), regression gate active |

Exceeding a budget is TIMEOUT.

## 8. Metrics (required every run)

**Correctness:**
- max abs diff / cosine / exact-match / token match / logit gate
- PASS/FAIL + tolerance mode
- full verify block (Section 9): max_abs, mean_abs, rmse, p99_abs, max_rel, worst element index, per-block worst error for quant paths

**Performance:**
- wall time ns/us/ms (median, MAD, min, p95, mean, stddev, CV%, bootstrap 95% CI, n, warmup excluded)
- throughput (GB/s, elems/s, tok/s)
- bytes read/written (labelled `source: measured | logical | estimated`)
- calls/dispatches/tiles/streams/transfers
- threads / affinity
- prefill tok/s, decode tok/s, ms/token, TTFT, ITL p50/p95 (model runs)

**Resources:**
- arena/RSS bytes
- transfer bytes (host↔device)
- device/queue/dispatch counts (GPU/accelerator)
- GPU timing: device timestamp `kernel_ns` and host `submit_sync_ns` reported separately. MUST NOT use CPU wall time alone for GPU components.
- harness overhead % (harness management time vs total wall, Section 33)

## 9. Oracle levels and verdict authority

Reference hierarchy for correctness:

| Level | Reference | Purpose |
|---|---|---|
| O0 | independent math: float64 dequant then matmul, written separately from O1 | mathematical truth |
| O1 | scalar implementation | kernel transform check |
| O2 | external runtime (llama.cpp and similar) | model execution semantics |
| O3 | golden outputs | historical regression |

Rules:
- MUST: a PASS on a quant kernel requires agreement with O0. If O0 is unavailable, the verdict is `UNVERIFIED_REFERENCE`.
- MUST: a candidate never produces its own verdict. The harness compares outputs.
- MUST: O2 equivalence is defined per run.
  - Greedy: identical token sequence over N tokens, or per-step logit difference within tolerance with top-k agreement at declared k.
  - Stochastic: distributional test (chi-square over a fixed-distribution fixture, significance level declared in the case).
- MUST: O2 failures are reported separately from kernel failures.
- MUST: the scalar reference (O1) is not assumed correct. Matching only the scalar kernel does not prove correctness against O0.

## 10. Tolerance model (canonical)

Canonical JSON modes:

- `{"mode":"exact"}`: bit-identical after canonical NaN and -0.0 normalisation. Normalisation is flagged in the report.
- `{"mode":"abs","max":e}`: `|a-b| <= e`.
- `{"mode":"rel","max":e,"floor":f}`: `|a-b| <= e * max(|ref|, f)`.
- `{"mode":"ulp","max":n}`: ULP distance on the ordered-integer mapping of the dtype. F16, BF16 and F32 each use their own bit width. NaN is never within ULP. Subnormals are handled per-dtype. `-0.0 == 0.0` for ULP comparison.
- `{"mode":"quant_step","k":k}`: `|a-b| <= k * block_scale`, where `block_scale` is the quant step of the containing block.
- `{"mode":"cosine","min":c}`: if `||ref|| = 0`, PASS iff `||cand|| = 0` (within an abs floor declared in the case).
- `{"mode":"token_equal"}`.
- `{"mode":"logit","max_abs":e,"topk":k}`: for stochastic samplers.
- `{"mode":"multi","fields":{name:mode_obj,...}}`: per-field tolerance for cases with heterogeneous outputs (e.g., logits loose, expert indices exact). Each field name maps to its own tolerance mode object.

CLI shorthand (`exact | abs:e | ulp:n | cosine:c | token_equal`) parses to the JSON form. The JSON form is canonical.

**Special values:**
- MUST: NaN in candidate output is FAIL unless the case declares `nan_propagation: allowed` and NaN positions match the reference.
- MUST: Inf must match in sign and position.
- MUST: denormals: flush-to-zero is allowed only if the case declares `ftz: true`. The FP flags are then recorded and the tolerance must account for flushing.

**Per-quant tolerance table (`tolerance_table.json`):**
- Derived from calibration: O0 vs O1 at f32, and O0 vs O0 at f64.
- The derivation method and value are recorded in the case.
- MUST: changing any entry requires `baseline approve` (Section 28) and a spec-change record.

**Report metrics (MUST, all of them):** max_abs, mean_abs, rmse, p99_abs, max_rel, worst element index, log-binned error histogram, per-block worst error for quant paths.

**verify_diff artifact (MUST on any FAIL):** failing indices, reference and candidate values, histogram, worst-K list, replay command.

**Idempotence (SHOULD for quantizers):** quantise, dequantise, quantise, dequantise. Drift is reported. A well-behaved quantiser stays within one quant step.

## 11. Input generation and shape semantics

**Matrix semantics (MUST, applies everywhere):**

`y = W * X`, where W is M × K and X is K × N.
- M = output rows (weights), K = reduction dimension, N = activation columns.
- Decode: N = 1 per sequence. Batched decode: N = B sequences.
- Prefill: N = prompt-chunk tokens.
- The notation "M=1 for decode" is retired.

**PRNG (MUST):**
- splitmix64 expands seeds. xoshiro256** generates streams.
- Stream seed = `splitmix64(master_seed XOR fnv1a64(case_id) XOR fnv1a64(tensor_name))`. Streams are domain-separated per case and per tensor so two tensors in one case do not share a stream.
- RNG algorithm and version recorded in case.json (`rng: {algo, version}`).

**Byte layout (MUST):**
- Little-endian, row-major. Block structs follow types.h. Padding bytes are zeroed.
- MUST: same seed produces byte-identical inputs on all platforms. Generator golden tests MUST exist.

**Required distributions per kernel family (MUST):** uniform, normal, all-zero, all-max (saturation), alternating ±max, denormal, sparse (one non-zero in N), NaN and Inf injection (negative tests), integer-accumulator worst case that drives the accumulator to its maximum representable magnitude.

**Required odd shapes in the full matrix (MUST):** M=0, N=1, K<32, prime K, K=4097, tail lanes (K mod vector width is nonzero), stride ≠ width, base pointer offset 1–63 bytes, alignments at 32, 64 and 4096 bytes.

## 12. Floating-point mode, hashes and checksums

- Each case declares `fp: {contract: on|off, ftz, daz, rounding}`. Recorded in env.json together with compiler flags.
- `case_hash` = sha256 of the canonical resolved case. `input_hash` = sha256 of generated input bytes. Baselines store both.
- MUST: mismatch on either hash → `STALE_BASELINE` (exit 12). Tolerance changes change case_hash.
- Canonical checksum serialiser (harness-provided): little-endian, row-major, declared dtype. NaN canonicalised to one quiet-NaN pattern. -0.0 canonicalised to +0.0 for checksums only. Verification still uses Section 10 rules.
- MUST: checksums are fingerprints. They are never the correctness verdict.
- MUST: every exact-mode case runs at least two identical executions. Any bit difference is `NONDETERMINISTIC` with a diff.
- MUST: input boundary checksums use the same canonical serializer as output checksums.

## 13. Workload case vs run request

Separation of concerns:

**Workload case (case.json):** stage, component, quant or model, shape, seed, tolerance, reference, runs, fp, reduction, source. No impl.

**Run request:** impl, threads, affinity, device, cache_mode, exec, build identity. Produces `run.json`, referencing `case_id` and `case_hash`.

- Execution ID = `case_id + impl + build_commit + run index set`.
- Comparable group = `case_id + machine_id + case_hash + threads + cache_mode`.
- MUST: duplicate case IDs are a hard error at load time.
- MUST: every impl runs every applicable case. A case with no applicable impl is `UNSUPPORTED`, not skipped.
- `source` values: `generator`, `file`, `model_slice`, `derived`.
- `requires: [case_ids]` shares a prepared session. Prepare cost is amortised and reported as `J-PREPARE`.

**Precedence (MUST):** case.json sets defaults → CLI overrides → report records **effective** values. CLI `--threads`, `--cache`, `--runs` override case.json defaults. The case ID does NOT change on override; the report records the effective values and the baseline lookup uses the comparable group (which includes threads and cache_mode).

## 14. Case ID convention (normative)

```text
<stage>.<component>.<quant_or_model>.<shape>
```

Threads and cache_mode are NOT part of the case ID. They are run-request parameters with case.json defaults.

Shape tokens:
- gemv/gemm: `m{M}n{N}k{K}` (example `m256n1k4096`)
- model runs: `p{prompt}g{gen}` (example `p130g31`)
- anything else: `default`

`quant_or_model` is the quant token for micro cases and the model slug from the models manifest for model cases.

Example: `C.gemv.q4_k.m256n1k4096`

MUST: case IDs are stable, unique, and used for baselines and reports. The effective threads and cache_mode are recorded in `report.json` and `run.json`, and the baseline lookup uses the comparable group.

## 15. Dependency-aware execution

Stages A–E are classification labels, not the execution model. Actual inference is a dependency graph.

Every component declares:
- **Dependencies** (which components it needs)
- **Input and output contracts** (format, dtype/quant, layout, alignment, ownership)
- **Stateful or stateless** behaviour
- **Resource requirements** (bytes, threads, device)
- **Execution dependencies** (what must complete before this runs)
- **Parallel execution eligibility** (may run concurrently with what)
- **Synchronisation requirements** (barriers, fences, waits)
- **Side effects** (KV writes, cache mutations, global state)
- **Replacement compatibility** (what can replace it)
- **Failure propagation** (how failures propagate downstream)

- MUST: each execution emits `execution_graph.json`.
- MUST: the harness tests subgraphs, including fused operations that span stage boundaries.
- MUST: boundary contracts are validated before run. If a swapped component's output contract does not match the downstream component's input contract, the harness inserts a `J-CONVERT` stage or rejects the composition.

## 16. Hardware calibration and performance ceilings

**Calibration suite (MUST, measured per machine, stored in `calibration.json`, referenced from env.json):**

| Resource | Measurements |
|---|---|
| CPU L1, L2, L3 | bandwidth, latency |
| System RAM | single and multi-thread bandwidth |
| GPU VRAM | sequential and random bandwidth |
| CPU SIMD | FP32, FP16 conversion, INT8, INT4 throughput |
| GPU SIMD | FP32, FP16, INT8, INT4 throughput |
| Matrix units | native or software-emulated throughput |
| PCIe | H2D, D2H, bidirectional |
| Storage | sequential, random, mapped and streaming reads |
| Threadpool | dispatch, wake-up, barrier latency |
| GPU runtime | launch, queue, sync latency |

**Formulas:**
- Arithmetic intensity: `AI = FLOPs / physical_bytes_moved` (state which bytes).
- Memory ceiling: `T_min_mem = bytes_required / effective_bw`.
- Compute ceiling: `T_min_compute = FLOPs / effective_flops(dtype)`.
- Attainable (roofline): `min(peak_flops, AI × effective_bw)`.
- Efficiency = `achieved / ceiling`. Headroom = `ceiling / achieved`.

**Rules:**
- MUST: every measured component reports ceiling, bound class (memory or compute), efficiency and headroom.
- MUST: ceilings come from calibration on the machine, never from device names.
- MUST: components below their efficiency target are flagged `LOW_EFFICIENCY`. Default target is 40 percent, configurable per component contract.
- MUST: a 5 percent gain on a component at 10 percent efficiency is not done. The change must clear the ceiling, budget, correctness and end-to-end gates together.

Illustrative only: a model reading 1 GiB of weights per token at 375 GB/s effective bandwidth has a memory-bound ceiling of about 349 tok/s. Hypothetical candidates are not measurements.

**Byte accounting (MUST, per component).** For GEMV:
- `bytes_in` = `M*K*bytes_per_weight` (weights) + `K*N*act_bytes` (activations)
- `bytes_out` = `M*N*out_bytes`
- MUST: every byte figure is labelled `source: measured | logical | estimated`. Logical tensor bytes, physical packed bytes and estimated traffic are never summed or compared as if equal.

## 17. Memory hierarchy accounting

**Tiers:** CPU caches, system RAM (pinned and pageable), GPU VRAM, and each storage device. The hardware profile describes the physical paths between them.

**Residency record per allocation:** id, tier history, alloc and free event IDs, bytes required, allocated, resident and scratch, migrations, evictions, page faults where readable, duplicate-copy flag.

**Metrics (MUST):** required, allocated and resident bytes; peak; scratch; logical vs physical packed bytes; pinned host bytes; evictions; migrations; duplicate weight copies; fragmentation; allocation lifetime; transfer frequency; page faults; unnecessary copies.

**Amplification:**
- `A_mem = actual_resident_bytes / minimum_required_bytes`
- `A_traffic = actual_traffic / minimum_required_traffic`
- MUST: each amplification value carries its source label.

## 18. Critical path and attribution

**Event fields (MUST, added to every trace record):** `event_id`, `parent_event_id`, `dependency_ids`, `queue_id`, `stream_id`, `thread_id`, `device_id`, `clock_domain`, `enqueue_ts`, `exec_start`, `exec_end`, `completion_ts`, `run_index`, `phase` (warmup|measure).

**Computed by the harness:** critical path, exclusive and inclusive time, overlap, queue wait, idle gaps, scheduling gaps, sync delay, unattributed time.

**Rules:**
- MUST: the sum of operation times is not elapsed time.
- MUST: `sum(exclusive) + gaps ≈ elapsed` within 2 percent. A violation is `ATTRIBUTION_ERROR`, a diagnostic, not a correctness failure.
- MUST: host and device clock domains are converted with a documented method, and drift is measured.

## 19. Bottleneck classification (SHERLOCK)

**Classes:** `MEMORY_BW_BOUND`, `MEMORY_LATENCY_BOUND`, `COMPUTE_BOUND`, `DISPATCH_BOUND`, `SYNC_BOUND`, `TRANSFER_BOUND`, `IO_BOUND`, `CACHE_THRASHING`, `PACKING_BOUND`, `ALLOCATION_BOUND`, `LAYOUT_BOUND`, `THREAD_IMBALANCE`, `REGISTER_PRESSURE`, `OCCUPANCY_LIMITED`, `FALLBACK_BOUND`, `SERIALISATION_BOUND`.

**Diagnosis record:**

```json
{
  "classification": "DISPATCH_BOUND",
  "confidence": "high",
  "observations": {"dispatches_per_token": 486, "dispatch_overhead_us": 5.2, "useful_compute_ms": 1.8, "decode_ms": 5.6, "overlapped": false},
  "next_experiment": "batch_adjacent_dispatches",
  "verification_case": "D.decode.dispatch_fusion"
}
```

**Rules:**
- MUST: high confidence needs at least two independent evidence signals.
- MUST: launch overhead alone is not a bottleneck if it overlaps other work. The critical path must show it on the path.
- MUST: each diagnosis names a next experiment and a verification case.
- MUST: diagnoses are advisory. They are never verdicts.

## 20. First-divergence detection

Procedure when a token or output is wrong:

1. Compare at every checkpoint in layer order: RMSNorm, Q, K, V, RoPE, KV store, attention, O projection, FFN, logits.
2. Use the same tolerance model at each checkpoint.
3. The first FAIL is the divergence. Downstream operations are marked `DOWNSTREAM_INVALID`, not FAIL.
4. Capture the failing op's inputs. Generate a standalone reproducer.
5. Report the first divergent coordinate as `(tensor, index)`.
6. Save the failing case and emit a replay command.

**Progressive layer accumulation (SHOULD):** for large models, run layer 0 alone (verify), then layers 0–1 (verify), … up to the first failing layer. This is faster than binary search over layers and gives a clear "first bad layer" verdict. Recorded via `J-ACCUM` probe.

MUST: checksums are fingerprints only, as in Section 12.

## 21. Replay capsules and capture

```text
replay_capsule/
  manifest.json
  environment.json
  case.json
  execution_graph.json
  tensor_descriptors.json
  inputs/
  initial_state/      # KV state, RNG state
  reference_outputs/  # O0 or O1
  candidate_outputs/
  trace.jsonl
  resolved_config.json
  reproduce.cmd
  reproduce.sh
```

Capsules capture: exact input buffers, shapes and strides, quant metadata, model sha256, initial KV state, RNG state, adapter version, resolved config, kernel parameters.

Commands:
- `moksha-harness capture --model <path> --token 43 --layer 17 --component attention`
- `moksha-harness replay --capsule <dir> --impl avx2 --reference oracle`

MUST: a replay reproduces the original verdict under the same tolerance, and bit-for-bit under exact mode.

## 22. Prefill and decode laboratories

Separate policies. Prefill and decode are NOT variations of one case.

| Characteristic | Prefill | Decode |
|---|---|---|
| Typical op | GEMM | GEMV or small GEMM |
| Weight reuse | high | often limited |
| Primary objective | prompt throughput, TTFT | inter-token latency |
| Scheduling | chunk or batch | token |

**Prefill matrix (N tokens):** 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192. Also: chunked prefill, existing KV context, multiple simultaneous prompts.

**Decode matrix:** batch B in 1, 2, 4, 8, 16, 32. Context length in 128, 512, 2048, 4096, 8192, 16384, 32768, plus model-supported maxima where applicable.

- MUST: metrics include prefill tok/s and TTFT, and decode tok/s and ITL p50 and p95.
- MUST: a kernel tuned for N=64 is not selected for N=1 unless its own decode case passes.

## 23. Model and expert streaming lab

**Components:** stream.reader, stream.scheduler, stream.prefetch, stream.eviction, stream.residency, stream.transfer, stream.decompress, stream.expert_predictor, stream.overlap, stream.recovery.

**Workload matrix:**
- entire model resident in VRAM (best case)
- model exceeds VRAM by 10%, 50%, 200%
- expert cache fully warm, and empty (cold-start penalty)
- stable vs highly variable routing
- slow storage (worst-case stalls)
- concurrent storage and compute (measured overlap)

MUST: storage devices are calibrated separately, identified by device ID, and reported separately from inference performance.

**Metrics (MUST):** expert cache hit ratio, misses per token, bytes loaded per expert, wasted prefetch bytes, prefetch precision and recall, transfer overlap, compute starvation, time waiting for weights, eviction and reload frequency, cold-to-warm transition time, useful bytes per storage request.

MUST: every streaming run reports time spent waiting for weights. A fast expert kernel that waits on weights is not a kernel win.

## 24. Speculative decoding gates

**Enablement table (speculation is enabled only by the rule that matches):**

| Acceptance | Sampling semantics | End-to-end speedup | Decision |
|---|---|---|---|
| ≥ 98% | correct | statistically confirmed | enable |
| ≥ 98% | correct | none | disable |
| < 98% | correct | positive | disable |
| any | incorrect | any | reject |

**Measurements:** draft cost, target verification cost, accepted and rejected draft tokens, acceptance rate (`accepted / drafted`), rollback cost, KV rollback correctness, tokens generated per verification step, draft-model memory cost, end-to-end speedup.

**Tests:**
- MUST: rejection at every draft position is tested.
- MUST: rollback restores KV state, RNG state and token positions exactly.
- Greedy: token-exact comparison against the target.
- Stochastic: the output distribution equals the target distribution. Tested with a chi-square test over a fixed-distribution fixture, significance level declared in the case.

The 98 percent acceptance floor is an enabling precondition, not proof of speedup. Speedup is measured end-to-end.

## 25. Policy-driven selection (GATEKEEPER)

- MUST NOT: an implementation is "optimised" because it beats its predecessor. It must pass the ceiling, budget, correctness and end-to-end gates.
- Selection is a Pareto frontier over: end-to-end latency, throughput, memory, conversion cost, accuracy error, dispatch count, energy where measurable.
- Eligibility key = capability signature (from discovery probes, not device names) + workload shape bucket.
- MUST: the dispatch table is generated from measured results and includes conversion cost.

Candidate families (generic; ranking comes from measurement only): x86 AVX2/FMA/F16C, AVX-VNNI where present, ARM NEON and dot-product where present, GPU dot-product paths (HIP or Vulkan), native GPU matrix units where present, legacy GPU vector paths.

Worked example (illustrative): candidate B wins a 65 µs kernel but adds 60 µs conversion. Total 125 µs vs 90 µs for candidate C. C is selected.

## 26. Promotion pipeline and candidate lab

Commands: `harness experiment create | build | verify | benchmark | compare | promote | reject`.

**Gates in order:**
1. Independent correctness (O0, O1).
2. Microbenchmark, reported against its ceiling.
3. Composition with neighbouring components.
4. Model-level end-to-end.
5. Resource and stability (memory, long run).
6. Production registry entry.

**Promotion policy (from component manifest):** `require_correctness: true`, `require_confirmed_speedup: true`, `allow_silent_conversion: false`.

MUST: rejected candidates are kept with results and reasons. The registry is queried before new work starts, so failed approaches are not repeated.

## 27. Fault injection and mutation testing

**Injected failures and expected behaviour:**

| Injected failure | Expected |
|---|---|
| insufficient VRAM | controlled fallback or explicit OOM |
| GPU device loss | safe termination or recovery |
| interrupted file read | controlled retry or failure |
| corrupt GGUF metadata | reject before allocation |
| invalid tensor offset | reject safely |
| truncated quant block | reject safely |
| slow storage | no corruption; starvation reported |
| failed expert load | invalid expert data never used |
| thread cancellation | no deadlock |
| adapter timeout | terminate and clean up |
| incorrect SIMD feature detection | unsupported instruction never executed |
| incorrect KV position | first divergence detected |
| corrupted cached expert | invalidated and reloaded |
| failed layout conversion | affected execution stops |

**Mutation testing of the harness itself (MUST):**
Mandatory mutants: wrong accumulator, incorrect stride, swapped dimensions, off-by-one tail, dropped bias, wrong dtype cast, skipped cleanup. The harness MUST fail every mutant. Kill rate is reported. A surviving mutant is a harness defect.

## 28. Baseline governance, flakiness and retention

- `baseline approve --in <run> --by <who> --reason <why>`. Reason is mandatory and stored in the baseline record.
- MUST: tolerance or case_hash change needs approval and a spec-change record. A tolerance widening is a spec change, not a silent `--threshold-pct` bump.
- **Flaky cases:** repeated `NONDETERMINISTIC` or `INCONCLUSIVE_NOISE` results are quarantined with `runs_seen` and a diff distribution. Quarantine blocks gating, not reporting. MUST NOT delete cases.
- **Persistent NOISY on P0:** if a P0 case is persistently NOISY (CV > 10% after auto-extend), it escalates to a `noisy_case` ticket. CI gates on a fixed threshold with a warning, so noise does not become a permanent blind spot.
- `harness bisect --case <id> --good <ref> --bad <ref> --axis commit|impl|knob`.
- **Knob catalog schema:** `{name, type, range, default, scope, effect, since}`. Every run records its knob values.
- **Budget profiles (MUST, normative, gate CI):** `budgets.json` per target with `ms/token`, `GB/s`, `max_rss_mb`. A case that is `WITHIN_NOISE` but misses its budget is not PASS.
- **Retention defaults (configurable):** last 20 runs per case, all baselines kept, failing runs kept 30 days, per-machine disk budget.
- `harness gc` command for cleanup.
- MUST: external runtime license and version recorded in every report that uses it (`external_ref: {name, version, license}`).
- Schema versioning: readers reject unknown major versions and accept unknown minor fields.
- MUST: rewrite markers need an `evidence` field. Markers without evidence are invalid.

## 29. Telemetry contract

**Normative fields (name, type, unit, presence rule):**

| Field | Type | Unit | Presence |
|---|---|---|---|
| context_tokens | int | tokens | always |
| kv_bytes | bytes | bytes | always |
| layer_passes_per_token | int | passes | always |
| prefill_tokens | int | tokens | model-only |
| prefill_ms | float | ms | model-only |
| prefill_tok_s | float | tok/s | model-only |
| decode_tokens | int | tokens | model-only |
| decode_ms | float | ms | model-only |
| decode_tok_s | float | tok/s | model-only |
| ttft_ms | float | ms | model-only |
| itl_p50_ms | float | ms | model-only |
| itl_p95_ms | float | ms | model-only |
| mem_used_bytes | bytes | bytes | always |
| mem_cap_bytes | bytes | bytes | always |
| cache_hits | int | count | always |
| cache_misses | int | count | always |
| cold_io_bytes | bytes | bytes | always |
| spec_verify_steps | int | count | model-only |
| spec_accepted_tokens | int | count | model-only |
| spec_drafted_tokens | int | count | model-only |
| accept_rate | float | ratio | model-only (accepted / drafted) |
| route_digest | string | sha256 | model-only |
| policy_counters | object | — | always |

**Route digest (MUST):** sha256 over canonical little-endian uint32 of `(layer, token_pos, sorted expert ids)`. Two impls' digests are compared canonically and stably.

**Sampler rules (MUST):**
- Ties broken by lowest index (stable sort).
- Same seed, same logits, same RNG algorithm: identical tokens.
- Different RNG algorithm: the case uses a logit gate, not token equality, and the algorithm is recorded.
- temperature=0: short-circuit to greedy.

**next_actions[] schema (MUST):** `{action: string, reason: string, case: string, priority: P0|P1|P2}`.

**failure schema (optional in report.json, MUST when present):** `{taxonomy: string, stage: string, component: string, detail: string, jtag_record_index: int}`.

## 30. Adapter ABI (canonical)

This is the only adapter signature set. Other sections refer here.

```text
describe() -> {name, version, kind: cpu|gpu|accelerator|external, stage, component, impl, supports[], limits, schema_version}
supports(stage, component, quant, layout, op?) -> {ok: bool, reason?: string}
prepare(case) -> {ctx, error: {code, message}?}        # setup cost recorded as J-PREPARE
run(ctx, inputs) -> {outputs, error: {code, message}?}  # named buffers in and out; no hidden layout conversion
measure(ctx) -> [jtag_records]                         # buffered per-run, flushed at end
cleanup(ctx) -> {freed_bytes}                          # MUST be safe after any failure
```

**Rules:**
- MUST: verification is harness-owned. The harness runs the reference adapter on the same inputs and calls `compare(outputs, reference, tolerance) -> {verdict, max_abs, mean_abs, rmse, p99_abs, max_rel, cosine, token_match, mismatch_count, total_elements}`. No adapter grades itself.
- MUST: `supports()` is checked before `prepare()`. A false return records `UNSUPPORTED` with reason, and the selection is logged in env.json. `supports()` may be queried per-operation (dequant vs gemv) via the `op` parameter; a rejection records which op was rejected.
- MUST: external adapters implement the same ABI over the subprocess protocol (Section 31).
- Kinds: cpu, gpu, accelerator, external.
- MUST: `prepare` and `cleanup` are paired, including on failure, timeout and cancellation. `cleanup` reports freed bytes, checked against allocated bytes.
- MUST: no global state carries between cases. An adapter MUST NOT keep harness-owned buffers after `cleanup`.
- MUST: per-phase timeouts (`prepare_timeout_s`, `run_timeout_s`) for all adapters, internal and external. Partial results are discarded. Timeout is `TIMEOUT`.
- MUST: `result.json` error contract for external adapters: `{status, error_code, detail}`, where `error_code` is one of `UNSUPPORTED, BUILD_FAIL, LOAD_FAIL, CRASH, OOM, TIMEOUT`. `CRASH` is not `UNSUPPORTED`.
- MUST: `supports()` returning ok but `run()` failing with UNSUPPORTED records the discrepancy.
- Thread safety declared per adapter: `serialized` (default) or `thread_safe`.

## 31. External adapter protocol (normative)

- Adapter manifest: `adapters/<name>/adapter.json` (`name, version, kind, command, supports, env, limits, network, schema_version`).
- Harness invokes command with `--case case.json --input <dir> --output <dir>`.
- Adapter writes `outputs/*` + `jtag.jsonl` + `result.json`.
- `result.json` schema: `{status: ok|unsupported|error|timeout, error_code?, detail?, checksums: {...}, stats: {...}}`.
- `jtag.jsonl` from external adapters uses the same schema as internal (Section 34), including the header line.
- MUST: harness owns correctness comparison when reference output exists.
- MUST: timeout/exit code mapped to failure taxonomy.
- MUST: adapter manifest validation at registration: schema, name collision (hard error), harness version compatibility, declared `supports[]` cross-checked against actual behaviour.
- MUST: conformance suite before registration: `harness adapter conformance <name>` runs trivial cases (one tiny GEMV, one dequant, one empty `run`). An adapter must pass before it can be registered.
- MUST: execution-based feature validation: a CPU or GPU feature is enabled only after a probe kernel runs successfully in a guarded child process. Crash, SIGILL or exception leaves the feature off, and the reason is logged.

## 32. Sandbox policy (external adapters)

A subprocess is NOT a sandbox by itself. Policy:

- Environment allowlist only (manifest `env`).
- Working directory is the case work dir.
- Inputs read-only. Writes only to the adapter output dir.
- Network off unless the manifest declares `network: true`.
- CPU, memory and time limits. Process tree killed on timeout.
- stdout and stderr captured.
- Enforcement level recorded as `full`, `partial` or `none`.
- MUST: runs with `partial` or `none` cannot produce PASS for release gates.
- If enforcement is unavailable, report `sandbox: none`.

## 33. Harness self-observability

The harness itself MUST be measured, not just the engine.

- **Harness overhead %:** time spent in harness management (case loading, adapter dispatch, JTAG recording, report writing) vs total wall time per case. Reported in `report.json` as `harness_overhead_pct`. If this exceeds 10 percent, the harness is the bottleneck and the run is flagged.
- **Harness memory footprint:** RSS bytes for the harness process itself, distinct from the engine's arena.
- **JTAG emission cost:** ns per JTAG record emitted, so the cost of observability is quantified.
- **Mutation kill rate:** reported in every `--mode ci` run. A drop below the stored baseline is a harness regression.

## 34. JTAG / probe points (global)

| JTAG | Where | What to capture |
|---|---|---|
| J-LOAD | GGUF open/parse/map | file bytes, parse ms, tensor count, mmap/open mode |
| J-PLAN | plan/bind/arena | arena bytes, kv bytes, scratch bytes, regime, bind ms |
| J-PREPARE | adapter prepare | prepare ns, compiled artifacts |
| J-QUANT | quantize/dequant/pack | type, rows, cols, bytes in/out, us, GB/s, max_diff |
| J-GEMV | gemv/gemm dispatch | type, M/N/K, bytes, calls, us, GB/s, threads, tile size, impl selected (J-DISPATCH) |
| J-ATTN | attention kernel | heads, head_dim, seq, kv_len, bytes, us, tok/s eq |
| J-FFN | dense/MoE ffn | layer, expert count, active experts, bytes, us, dispatches |
| J-KV | kv store/fetch | layer, seq pos, bytes, us, hit/miss |
| J-NORM | rmsnorm/layernorm | d, bytes, us, GB/s |
| J-ROPE | rope | heads, dim, pos, us |
| J-ACT | activation/quant_act | n, type, us, GB/s |
| J-SAMPLE | tokenizer/sampler | tokens/s, us/token, determinism |
| J-TP | threadpool | dispatch count, wait/futex, barrier us, idle us, histogram |
| J-STEP | decode/prefill step | prefill tok/s, decode tok/s, ms/token, TTFT, ITL, per-stage % |
| J-MEM | alloc/copy/transfer | bytes, us, src/dst kind, allocation count |
| J-DEVICE | GPU/accelerator | init, device, pipeline, dispatch, bytes, us, correctness vs CPU; backend fields optional |
| J-CONVERT | layout/quant conversion | bytes in/out, us, reason |
| J-HW | hardware discovery | requirements, inventory, capabilities, missing deps, probe time |
| J-SYNC | synchronization | barrier/fence/wait ns, count, per-thread idle |
| J-CACHE | cache residency | tier, hit/miss, eviction, bytes |
| J-PREFETCH | prefetch | bytes, us, usefulness |
| J-STREAM | streaming | stalls, bytes, us, device id |
| J-IO | storage | latency, throughput, device id |
| J-RESIDENCY | weight location | layer, expert, from/to tier, bytes |
| J-FUSE | fused execution | fused vs unfused, ns saved |
| J-SPEC | speculative decoding | drafted, accepted, rejected, rollback cost |
| J-ORACLE | correctness comparison | max_abs, rmse, mismatch_count, verdict |
| J-DIVERGE | first divergence | tensor, index, layer, checksum |
| J-FAULT | injected failure | fault type, detected, recovered |
| J-POWER | power/thermal | watts, temp, freq, throttle flags |
| J-GAP | unattributed time | gap ns, between events |
| J-ACCUM | progressive layer accumulation | layer, verdict, ns |
| J-INTERACT | knob interaction | knob values, combined effect, deviation |

**Probe record schema (MUST):** `{name, stage, component, impl, case, run_index, phase, bytes_in, bytes_out, calls, ns, checksum, aux}` plus the event fields in Section 18.

**JTAG record ordering (MUST):** per-run blocks, ordered by `run_index` (ascending), then phase (warmup before measure), then JTAG name. Records within a run are emitted in execution order.

## 35. Measurement protocol (benchmark mode)

**Sampling:**
- MUST: each timed sample lasts at least 50 ms by default. Tiny kernels use auto-batched repetitions that preserve documented cache and dependency conditions.
- MUST: warmup runs at least one full `run()` after `prepare()`. `prepare()` may compile. Warmup is excluded from statistics and reported as `J-WARMUP`. `warmup_ns` is recorded in `perf`.
- MUST: minimum runs 10, extended up to `max_runs` (default 30) while CV exceeds 10 percent.
- **Effect-size-aware sampling (SHOULD):** `measure = max(10, ceil(k / (expected_delta² × cv²)))` where `expected_delta` is the smallest improvement worth detecting and `cv` is the measured coefficient of variation. Cases that claim an improvement must have sufficient statistical power to detect it at the claimed magnitude.
- **Adaptive stopping (SHOULD):** after each run, compute the current CI of the mean. If the CI already excludes the threshold, stop early.

**Statistics reported per run (MUST):** median, MAD, min, p95, mean, stddev, CV, bootstrap 95% CI of the median, outliers (beyond 3× MAD).

**Comparison:**
- MUST: `compare` interleaves A, B, A, B and reports paired differences. This is the default.
- Decision uses paired bootstrap CI of the delta, or Mann-Whitney U when pairing is unavailable.
- Noise floor: baseline vs baseline, repeated, recorded per comparable group.
- `IMPROVEMENT_CONFIRMED`: CI excludes 0 and effect exceeds threshold (default 5 percent).
- `PERF_REGRESSION`: CI excludes 0 and slowdown exceeds threshold.
- Otherwise `INCONCLUSIVE_NOISE`.

**Environment sampling (MUST):** before, during and after each run: temperature, clock frequencies (`cpu_freq_mhz` at start and end), GPU power limit, OS power policy, background utilisation, throttle flags. Sustained mode (`--sustained <duration>`) records start and end frequency and temperature, and flags throttling. `--mode nightly` includes at least one sustained case per model.

**Cache coldness (MUST, each level is separate):**
- `cold_cpu_cache`: flush the working range with clflush or a large separate touch. Verified by a sentinel timing.
- `cold_page_cache`: `posix_fadvise(POSIX_FADV_DONTNEED)` on Linux, equivalent eviction on Windows. Verified by read timing.
- `cold_vram`: explicit buffer eviction or fresh allocation. Verified by upload timing.
- `cold_storage`: page cache plus device-level eviction where measurable.
- MUST: eviction is outside the timed region and must be verified. Unverified eviction is recorded as `cold_best_effort` and the verdict is `WITHIN_NOISE`, not a cold number.

**GPU timing:**
- MUST: `kernel_ns` from device timestamp queries. Submit and sync from host.
- MUST: upload and download are reported separately, never folded into kernel time.
- MUST: stream/queue count is recorded.
- MUST: `sync_policy` (when the sync barrier is placed: before/after each kernel, per stream) is recorded in `env.json`.

**Threads and affinity:**
- `--threads N` means N workers. Oversubscription is allowed and flagged `oversubscribed: true`. `threads_requested` and `threads_effective` are both recorded.
- Affinity format: comma list with ranges, e.g. `0-3,6,8`. Unavailable cores are an error unless `--affinity-soft` is set.
- MUST: affinity applies to all threads unless the case declares worker-only.

## 36. Environment and machine identity

**machine_id identity fields (MUST, enumerated):** CPU model, core topology class, GPU model, driver version, OS major build, ISA flags, memory type and channel count. Total RAM size is not an identity field. Driver changes are.

**Run-environment fields (recorded, not identity):** frequency, temperature, thread count, affinity, power plan or governor, background load, NUMA node of allocations.

**Models:** `models/manifest.json` with `{slug, sha256, path_hint, arch, quant, size_bytes, source}`. `path_hint` is env-only, `slug` is what appears in case IDs. Baseline keys use the sha256, never the path.

**env.json embedding (MUST):** either embed the env block in `report.json` or store `env_sha256` in report and require `env.json` to be present in the run dir (fail load if missing). Path references alone can go stale.

## 37. Component contract verification

**Contract compatibility (MUST):** when swapping a component in pipeline mode, the harness verifies that the swapped component's output contract matches the downstream component's input contract (dtype, quant, layout, alignment). If not, the harness inserts a `J-CONVERT` stage or rejects the composition.

**Per-layer swap (MUST):** `--swap layer[0-11]=cpu.avx2,layer[12-]=gpu.dev0`. The split is recorded in `report.json`.

**Device selection (MUST):** `--device <id>`. `device_id` is recorded on every dispatch. Multi-device policy: one device per pipeline stage unless the case declares explicit per-case assignment.

**Buffer naming convention (MUST):** per-component naming table defines buffer names. Example: gemv uses `weights`, `x`, `y`. The table is part of the component contract manifest.

## 38. Coverage

**Dimensions (each reported separately):**

| Dimension | Measures |
|---|---|
| Component | registered components tested |
| Quantisation | quant operations tested |
| Architecture | model execution paths tested |
| Backend | registered implementation coverage |
| Shape | required dimension classes tested |
| Contract | input and output conditions validated |
| Branch | executable decision paths tested |
| Fault | defined failure scenarios tested |
| Integration | required component combinations tested |
| Workload | relevant real workloads tested |

**Formula per dimension:** `passed_required_applicable_cases / total_required_applicable_cases × 100`.

**Accounting (MUST):** `PASS`, `FAIL`, `UNSUPPORTED`, `UNIMPLEMENTED`, `SKIPPED` and `UNVERIFIED` are counted separately. A missing implementation stays in the denominator.

**Test design:** mandatory boundary cases, pairwise combinations, risk-based selection, model-derived cases, randomised property tests, exhaustive only where feasible.

MUST: critical correctness contracts require 100 percent of their mandatory cases, regardless of the aggregate target.

**Command:** `harness coverage [--missing] [--json] [--tier P0|P1|P2]`.

**P0 gate (MUST):** `harness coverage --tier P0` must report 100% before `harness coverage` overall is allowed to report ≥ 99%. The gate is per-tier, not global.

**Descoped abuse prevention (MUST):** `descoped: {reason, by, date}` required. A `descoped` P0 cell requires explicit approval (not self-serve). All descoped cells are listed in every report.

## 39. Case taxonomy and matrix

### Case taxonomy (MUST cover all)
- **Micro:** one op, one shape, fixed seed.
- **Slice:** layer-slice / pipeline-slice (A→B, B→C, C→D).
- **Model:** real GGUF prefill/decode.
- **System:** server/streaming/batching/concurrency.
- **Reference:** external runtime comparison as adapter.
- **Stress:** extreme shapes, degenerate inputs (all-zero, all-max, NaN/Inf), boundary alignments.
- **Long:** sustained decode (1000+ tokens) for leaks, drift, thermal.

### Matrix dimensions
- Quant: all GGUF quants (Q*, K-quants, IQ*, TQ*, PQ*, F16/F32/BF16).
- Shape: decode (N=1) + prefill (N>1); small/medium/large M, K, N.
- Threads: 1/2/4/6/12/N; pinned/unpinned.
- Cache state: cold (per-level) + warm.
- Layout: contiguous/strided/packed; alignment variants.
- Backend impl: any registered adapter.
- Model: tiny/small/medium/large; dense/MoE; supported archs.

### Model slice definition (MUST)
A model slice declares: layer range, which tensors are real vs synthetic, how the slice file is produced, its hash, and its `case.json` representation. Slice cases share a prepared model session via `requires`.

### Reference equivalence criteria (MUST)
llama.cpp comparisons require: defined logit tolerance, fixed prompt format, fixed tokenization, and whether token sequence must be identical (greedy) or top-1 agreement within tolerance (stochastic). Without this, comparisons are anecdotal.

### Boundary contracts
- MUST: every stage declares input/output tensor format, dtype/quant, layout, alignment, ownership.
- MUST: harness validates contract before run.
- Optional checksum/hash at each JTAG boundary (MUST when boundary checksums are on).
- MUST: layout conversion allowed only as explicit measured stage (`J-CONVERT`).

### Regression store
- Baseline JSON per case (correctness + perf + env).
- MUST: compare against baseline; flag regression > threshold.
- MUST: store machine/profile metadata (CPU/GPU, driver, threads, build flags).

### Failure taxonomy
`BUILD_FAIL`, `LOAD_FAIL`, `VERIFY_FAIL` (verdict FAIL), `PERF_REGRESSION`, `TIMEOUT`, `OOM`, `UNSUPPORTED`, `NONDETERMINISTIC`, `UNVERIFIED_REFERENCE`, `ENVIRONMENT_MISMATCH`, `STALE_BASELINE`, `ATTRIBUTION_ERROR` (diagnostic), `SANITIZER_FAIL`.

### Report artifacts
- `report.json` (machine-readable)
- `report.md` (summary table)
- raw JTAG logs
- before/after diff

## 40. Mode subsets and CI gate

**`--mode quick`:** ≤ 10 cases, ≤ 5 runs each, warm cache, threads=4. Smoke only.

**`--mode ci` (MUST, deterministic subset):** all P0 cases, warm cache, threads=4, runs=5, plus every case in `baselines/` that has a stored baseline. CI gate runs `baseline check --against` for all of them. Includes a mutation-testing smoke (harness self-test). Wall budget: 20 min.

**`--mode full`:** the Minimum matrix (Section 41). Wall budget: 2 h.

**`--mode nightly`:** full + all models + external refs + sustained cases + fault injection. Wall budget: 12 h.

**Sanitizer modes (MUST, first-class):** `--mode asan|ubsan|tsan` run the same CI case set with the respective sanitizer. ASAN crash maps to `BUILD_FAIL`; a new `SANITIZER_FAIL` (exit 3) maps to sanitizer-detected issues that are not crashes (e.g., UBSAN undefined behaviour, TSAN data races).

**Fuzz mode (MUST):** `--mode fuzz` mutates inputs (shape, alignment, quant block bytes) and checks for crash/hang/NaN. Bound by wall time and seed. Failures feed back as cases with `source: derived`.

## 41. Minimum matrix for 99% coverage

| Area | Minimum required |
|---|---|
| Quants | every supported quant × dequant + quantize(if any) + gemv + gemm/prefill |
| Shapes | N=1 decode + N=16/64 prefill; small/medium/large M, K |
| Threads | 1, 4, 6, 12 (or machine max) |
| Cache | cold (per-level) + warm |
| Components | every in-scope component in the Component Inventory has at least 1 micro case (or `descoped`) |
| Slices | token embed→logits slice; load→first token; layer slice |
| Models | every supported local model smoke; selected models full perf |
| Backends | every registered impl × supported cases |
| External refs | at least one reference adapter path (llama.cpp) for logits/perf sanity |
| Regression | baseline stored; CI gate compares |
| Edge shapes | M=0, N=1, K<32, prime K, K=4097, stride≠width, misaligned base, alignment boundaries |
| Stress | all-zero, all-max, alternating±max, denormal, sparse, NaN/Inf injection |
| Concurrency | multi-request, threadpool contention, concurrent decodes, concurrent KV |

## 42. Coverage metric and scope tiers

Coverage is defined per dimension in Section 38; the aggregate below is the minimum across mandatory dimensions.

| Tier | Scope | Gate |
|---|---|---|
| P0 | gemv per quant, attn decode, threadpool, kv store/fetch, sampler, decode loop | 100% before any 99% claim |
| P1 | MoE/FFN, Vulkan quant path, tokenizer, GGUF open/plan | 95% |
| P2 | server, ARD, bpe_train, eval_corpus, gguf_writer, dual_band | 80%, or explicitly descoped |

Out-of-scope items are marked `descoped: <reason>` in the inventory. Descoped cells leave the denominator and are listed in every report.

## 43. Checklist (definition of 99%)

- [ ] All stages A–E have cases (and all stages have a dependency-graph node).
- [ ] All in-scope components in the Component Inventory have cases (or `descoped`).
- [ ] All quants have correctness + perf cases.
- [ ] All registered impls run the same cases.
- [ ] Swap/composition mode works (with contract compatibility check).
- [ ] Boundary checksums enabled.
- [ ] Baseline/regression store works (with case_hash).
- [ ] JSON+MD reports emitted.
- [ ] External reference adapter works.
- [ ] End-to-end model matrix runs.
- [ ] Cross-adapter equivalence matrix runs.
- [ ] Harness mutation kill rate ≥ stored baseline.

## 44. Case schema (example)

```json
{
  "schema_version": "1.0",
  "id": "C.gemv.q4_k.m256n1k4096",
  "stage": "C",
  "component": "gemv",
  "quant": "q4_k",
  "shape": {"m":256, "n":1, "k":4096},
  "threads": 4,
  "seed": 12345,
  "cache_mode": "warm",
  "layout": "contiguous",
  "reference": "scalar",
  "tolerance": {"mode":"abs", "max":1e-3},
  "runs": {"warmup":2, "measure":10},
  "fp": {"contract": "on", "ftz": false, "daz": false, "rounding": "nearest"},
  "rng": {"algo": "xoshiro256**", "version": "1"}
}
```

## 45. JTAG record (example)

```json
{"schema_version":"1.0","name":"J-GEMV","stage":"C","component":"gemv","impl":"avx2","case":"C.gemv.q4_k.m256n1k4096","run_index":0,"phase":"measure","bytes_in":2097152,"bytes_out":1024,"calls":1,"ns":84231,"checksum":"sha256:...","aux":{"quant":"q4_k","m":256,"k":4096,"threads":4,"event_id":42,"parent_event_id":41}}
```

## 46. File formats (normative)

Every JSON file carries `schema_version` (current: `1.0`). Readers reject unknown major versions and accept unknown minor fields.

### case.json
Required: `schema_version, id, stage, component, threads, seed, cache_mode, layout, reference, tolerance, runs, fp, rng`. No `impl` here: implementation choice lives in the run request. Plus `quant` or `model_sha256` as applicable, and `shape` for micro cases. Optional: `reduction, affinity, env, notes, source, requires, nan_propagation, ftz, token_gate, tolerance_table_entry`.

### jtag.jsonl
First line is a header: `{"schema_version":"1.0","type":"header"}`. Each following line is one record (Section 45). Required: `name, stage, component, impl, case, run_index, phase, bytes_in, bytes_out, calls, ns`. `checksum` required when boundary checksums are on.

### report.json
Required: `schema_version, case_id, impl, verify{pass, max_abs, mean_abs, rmse, p99_abs, max_rel, mismatch_count, total_elements, cosine, token_match, tolerance, reference:{impl, version, oracle}}, perf{median_ns, min_ns, p95_ns, mean_ns, stddev_ns, cv_pct, runs, warmup, warmup_ns, throughput, bytes, calls, streams, tiles, dispatches, transfers, threads, threads_requested, threads_effective, oversubscribed, cache_mode}, verdict, machine_id, case_hash, input_hash, env_sha256, jtag_file, next_actions[], timestamp, harness_overhead_pct`. Optional: `baseline, failure, trace_overhead_pct`.

### baseline.json
Same as report.json plus `baseline_name, machine_id, build_commit, impl_version, case_hash, env_sha256, approved_by, reason, approved_at`.

## 47. Artifact layout

```text
harness_runs/<timestamp>_<case_id>/
  case.json
  run.json
  jtag.jsonl
  report.json
  report.md
  verify_diff.bin        # on FAIL
  stdout.log
  stderr.log
  env.json               # or env_sha256 reference
```

## 48. Boundary checksums / goldens

- MUST: checksums (sha256 of canonical output bytes, see Section 12) at stage boundaries are gated. Emitted only when `MOKSHA_TRACE=1` or the harness runs in verify/ci mode. Off on the hot path by default.
- Goldens stored only when explicitly saved: `goldens/<case_id>/<impl>.bin` + metadata.
- MUST: layout changes require a measured conversion stage. No silent reinterpretation.

## 49. Ownership/lifetime

- MUST: harness owns input/output buffers and frees after run.
- Adapter may allocate internal buffers; MUST report bytes and free in `cleanup`.
- Shared buffers are read-only unless case declares in-place.
- MUST: `cleanup(ctx)` is called even if `run()` fails or times out. `prepare` failure ⇒ `ctx` is null and `cleanup` is a no-op.

## 50. Known limits (must be reported, not hidden)

- If no reference exists: mark `UNVERIFIED_REFERENCE` (not PASS).
- If backend unsupported for case: `UNSUPPORTED`.
- If non-deterministic output: `NONDETERMINISTIC` with diff.
- If model/arch unsupported: report explicit reason.
- If no reference exists for a P0 case: the case is `UNVERIFIED_REFERENCE`, which blocks the P0 100% gate.

## 51. Component-wise sections (what to test)

### 1. PAL / platform
Components: `pal.h`, `pal_windows.cpp`, `pal_linux.cpp`, `pal_android.cpp`
- JTAG: J-LOAD, J-TP, J-MEM.
- Test: monotonic_ns resolution/overhead; aligned alloc/free; file open/map/read/close; futex wait/wake latency; thread yield/sleep accuracy.
- Inputs: buffer sizes 4KB..256MB, thread counts 1..12.
- Pass: correct alignment, no leaks, monotonic clock, stable latency numbers.

### 2. Core types/topology/threadpool/arena
Components: `types.h`, `topology.cpp`, `threadpool.cpp`, `arena.cpp`, `telemetry.cpp`, `route_digest.cpp`
- JTAG: J-TP, J-PLAN, J-MEM.
- Test: fp16/bf16 roundtrip; ggml_row_bytes for all types; CPU feature detect; threadpool empty-task dispatch, barrier, scaling; arena alloc/reset/freeze/peak.
- Metrics: ns/op, us/dispatch, waits/token, bytes/arena.
- Pass: exact type sizes, correct CPU flags, no deadlock, expected scaling.

### 3. Config/binding
Component: `binder.cpp`
- JTAG: J-PLAN.
- Test: config parse/bind, invalid values, defaults.
- Pass: correct config, no hot-path cost.

### 4. GGUF/model load
Components: `gguf_reader.cpp`, `arch_registry.cpp`, `gguf_writer.cpp`, `bitplane_pack.cpp`, `tokenizer_retarget.cpp`
- JTAG: J-LOAD, J-PLAN.
- Test: parse GGUF header/metadata/tensors; arch detection; tensor contract; bitplane pack/unpack; writer roundtrip.
- Inputs: all local models (supported + unsupported matrix).
- Metrics: parse ms, bytes read, tensors, unsupported reason.
- Pass: supported models load/plan; unsupported give clear reason.

### 5. Tokenizer / sampler / decoder
Components: `tokenizer.cpp` (encode+decode), `sampler.cpp`, `bpe_train.cpp`, `eval_corpus.cpp`
- JTAG: J-SAMPLE.
- Test: tokenizer encode, tokenizer decode, roundtrip, long prompt, special tokens; sampler greedy/topk/topp/temp/minp/repeat penalty; deterministic seed.
- Metrics: tokens/s, us/token, bytes/s, allocs.
- Pass: deterministic for fixed seed; encode/decode roundtrip exact on canonically normalised text (normalisation defined per tokenizer in its reference spec).

### 6. Kernels (CPU) — per quant
Components: `ref_scalar.cpp`, `quant_act.cpp`, `iq_quantize.cpp`, `gemv_vnni.cpp`, `gemv_lut_pshufb.cpp`, `attn_avx2.cpp`, `swiglu_fused.cpp`, `dispatch.cpp`
- JTAG: J-QUANT, J-GEMV, J-ATTN, J-ACT, J-NORM, J-ROPE, J-DISPATCH.
- Test all quants: Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,Q8_K,IQ2_XXS,IQ2_XS,IQ2_S,IQ3_XXS,IQ3_S,IQ1_S,IQ1_M,IQ4_NL,IQ4_XS,TQ1_0,TQ2_0,IQ2_M,IQ3_M (when ref available), F16/F32/BF16 paths used.
- Per quant tests: dequant correctness, quantize roundtrip, gemv correctness scalar vs candidate vs O0, gemv throughput GB/s vs ceiling, prefill dot/gemm path.
- Per component tests: rmsnorm, rope, attn decode, swiglu/act fused.
- Pass: max_diff within tolerance, no regression.

### 7. Vulkan/GPU/accelerator — per same component
Components: `vk_loader.cpp`, `vk_uma_ctx.cpp`, `vk_spirv_gemm.h`, `vk_expert_affinity.cpp` (and future backends)
- JTAG: J-DEVICE plus same J-QUANT/J-GEMV/J-ATTN as CPU.
- Test: probe/init; buffer/upload; quantized GEMV/GEMM per quant; correctness vs CPU scalar and O0; dispatch overhead.
- Metrics: device us, GB/s, dispatch count, transfer bytes.
- Pass: matches reference; measured speedup or explained fallback.

### 8. KV cache
Components: `kv_cache.cpp`, `kv_fetch.cpp`, `turbo_roto_kv.cpp`, `dual_band.cpp`
- JTAG: J-KV, J-CACHE.
- Test: append/readback, long context, layout, fetch block, roto/turbo transform correctness, cache eviction.
- Metrics: bytes/token/layer, us/op, hit/miss rate.

### 9. MoE / dense FFN
Components: `moe_exec.cpp`, `expert_index.cpp`, `expert_policy.cpp`, `logical_cache.cpp`, `physical_store.cpp`, `dense_pingpong_store.cpp`, `predictor.cpp`, `embed_stream.h`
- JTAG: J-FFN, J-TP, J-RESIDENCY, J-ROUTE.
- Test: router logits, top-k/select, expert load/cache, expert gemm up/down, activation, reduce, shared expert, dense FFN, cache hit/miss, ping-pong overlap, streaming wait time.
- Metrics: active experts, bytes, us, dispatches, overlap %, tokens/s impact, time waiting for weights.

### 10. VM/engine
Components: `engine.cpp`, `binding_spec.cpp`, `bytecode.cpp`, `tensor_accounting.cpp`, `drafter_capture.cpp`, `layer_trace.cpp`
- JTAG: J-STEP + all upstream JTAGs.
- Test: open/plan/bind, prefill, decode, speculative decoding, trace overhead on/off, function-by-function (embed, norm, qkv, rope, kv, attn, out, ffn/moe, final norm, logits, sample).
- Metrics: ms/stage, tok/s, per-op %, dispatches/token, TTFT, ITL.

### 11. ARD
Components: `ard_directory.cpp`, `ard_sketch.cpp`
- JTAG: J-FFN/J-STEP.
- Test: update/query cost, memory, correctness, independent audit sampling (periodically evaluate skipped activations with full reference path against error budget).

### 12. Server
Components: `http.cpp/http_win32.cpp`, `openai_server.cpp`, `chat_template.cpp`, `json.cpp`
- JTAG: J-STEP/network.
- Test: parse/render, request latency, streaming, concurrency, multi-request.

### 13. End-to-end matrix
- All supported models: prefill/decode tok/s, memory, correctness smoke.
- Unsupported archs: explicit report.
- Reference compare: llama.cpp where available (with defined equivalence criteria).

## 52. CLI (normative)

```text
harness list [--stage <A|B|C|D|E>] [--component <name>] [--impl <name>] [--format json|table] [--kind case|adapter|all]
harness show --case <case_id>
harness run --case <case_id> --impl <name> [--threads N] [--affinity <list>] [--cache cold|warm|cold_cpu_cache|cold_page_cache|cold_vram|cold_storage] [--runs N] [--warmup N] [--out <dir>] [--exec verify|benchmark|diagnose] [--mode quick|full|nightly|ci] [--sustained <sec>] [--device <id>]
harness compare --case <case_id> --baseline <impl> --candidate <impl> [--threads N] [--runs N] [--warmup N] [--out <dir>] [--interleave|--no-interleave] [--gate heuristic|bootstrap] [--require-improvement]
harness pipeline --model <path|id> --swap <stage.component=impl>[,...] --baseline <impl|default> [--threads N] [--from-stage <A|B|C|D|E>] [--until-stage <A|B|C|D|E>] [--out <dir>]
harness report --in <run_dir|report.json> [--md <file>]
harness baseline save --in <run_dir> --name <baseline_name>
harness baseline check --in <run_dir> --against <baseline_name> [--threshold-pct N] [--allow-env-mismatch]
harness baseline approve --in <run> --by <who> --reason <why>
harness bisect --case <id> --good <ref> --bad <ref> --axis commit|impl|knob
harness coverage [--missing] [--json] [--tier P0|P1|P2]
harness adapter conformance <name>
harness experiment create|build|verify|benchmark|compare|promote|reject --name <name>
harness capture --model <path> --token <n> --layer <n> --component <name>
harness replay --capsule <dir> --impl <name> --reference oracle
harness validate                # dry-run of manifests and matrix
harness gc                      # retention cleanup
harness index --query <...>     # search runs
```

**Defaults (normative):** `--threads=1` (unless case sets), `--warmup=2`, `--runs=10`, `--cache=warm`, `--out=./harness_runs/<timestamp>_<case_id>/`, `--threshold-pct=5`, `--format=table`, `--interleave` (for compare).

**CLI clarifications (MUST):**
- `harness report --in`: if run_dir, read `report.json` inside it; if both run_dir and report.json given, run_dir wins.
- `--threshold-pct` overrides the default 5 inside the noise band formula. It does NOT add a second independent threshold.
- `harness list`: `--kind` selects what to list (cases, adapters, or both). `--format` selects output format.
- `--require-improvement`: perf PR gates fail (exit 2) when verdict is `INCONCLUSIVE_NOISE`.

## 53. Feature integration workflow (external or internal)

1. **Map**: flow chart + component map to stage contract (A–E) and dependency graph.
2. **Research queue**: record feature/ref/benefit/risk.
3. **Harness first**: add case, baseline, candidate; verify correctness + measure perf/bytes/latency against ceiling.
4. **Integrate**: wire into engine only after harness/gate pass. Every integrated feature ships with a config flag (default documented) for rollback.
5. **Expose config**: add CLI flag/env/config with default and scope.
6. **Docs**: update `docs/USER_GUIDE.md` with "switch does X, default Y, use when Z" + example command.
7. **Re-measure**: end-to-end before/after; promote only through the gates in Section 26.

## 54. No band-aids (rewrite markers)

When a case shows structural overhead/wrong design, mark it. Markers expire: each MUST be cleared by a before/after measurement in the same milestone, or escalated to the owner.

Marker format:

```text
BANDAID WONT BE OK. REWRITE THIS BIT.
reason: <measured evidence>
scope: <component/stage>
replacement: <what the rewrite must provide>
evidence: <JTAG case IDs + report paths; required, marker is invalid without it>
```

Known rewrite candidates (evidence required before/after):
- Tiny-Moe decode path: 7x overhead-dominated vs bytes/BW ceiling (dispatch/call/barrier overhead) — rewrite dispatch/exec path, not micro-tweaks.
- IQ AVX2 kernels: prior attempt regressed (0.77x) — rewrite SIMD design, not buffer/hsum patch.
- Vulkan quant path: F32-only/probe today — rewrite/add quantized kernel path, not glue.
- Harness: currently scripts, not master line tester — build the harness as specified.

## 55. Rule

No component is "done" without: baseline harness + candidate harness + correctness + before/after numbers + ceiling comparison.

## 56. Research queue (per component)

For each component, keep a research section. Do NOT mix research notes into implementation; the section stays until the item is tested/landed or rejected with evidence.

Template:

```text
Component: <name>
Question: <what we need to improve/fix/add>
Sources:
  - arxiv/paper: <title/link/notes>
  - reference impl: <llama.cpp/veltra/vLLM/SGLang/other>
  - online note: <RDNA2/Vulkan/backend caveat>
Findings:
  - <method/approach> -> <expected benefit> -> <risk>
Candidates to add:
  - [ ] <impl/feature> (adapter: <name>) - test case: <id>
Decision:
  - keep/reject/defer + before/after evidence
```

Rules:
- Every "found item" becomes a candidate with a case ID.
- No candidate is "done" until harness correctness + perf numbers exist.
- External refs (llama.cpp, veltra, vLLM, SGLang, basalt, magnitude, strata, etc.) are compared through the same contract.

## 57. Engine completeness map

All engine-building items MUST map to a stage/case: hardware/runtime/SDK discovery, model ingest/load, tokenizer/prompt, numerics/kernels, execution (embed/KV/attn/FFN/MoE/logits/decode), speculative decoding, runtime/scheduling/memory, backends/transfers/fallbacks, server/API, correctness/observability, perf/regression, build/packaging.

No engine item exists outside the harness; if it exists, it has a case.

## 58. Additional subsystems (planned inventory)

Each row is a planned inventory item. A row without a case is a gap.

| Subsystem | Required tests |
|---|---|
| Radix or prefix cache | sharing, lookup, eviction, isolation |
| Continuous batching | throughput, fairness, starvation |
| Paged KV allocation | fragmentation, page reuse, block mapping |
| Chunked prefill | scheduling and boundary correctness |
| Attention variants (MHA, GQA, MQA, sliding window, MLA) | per-variant correctness and throughput |
| Recurrent or hybrid models | state update, reset, checkpoint, replay |
| Graph fusion | equivalence and measured latency benefit |
| GPU command graph reuse | recording overhead, safe reuse |
| Dynamic shape dispatch | correct candidate selection across dimensions |
| Quantisation conversion | accuracy, storage and execution trade-offs |
| Hybrid CPU/GPU scheduler | partitioning and migration overhead |
| Adapter/LoRA handling | correctness, loading, switching |
| Concurrency | thread safety and state isolation |
| Long-running stability | leaks, growing latency, corruption |
| Checkpoint and restart | restoring inference state where supported |
| Cancellation | resource cleanup and scheduling |
| Build and packaging | ABI compatibility, missing dependencies |
| ARD and activation skipping | false negatives, accuracy loss, speedup |

ARD requirement: independent audit sampling. Periodically evaluate skipped activations with the full reference path and check against an error budget. Approximate methods need output-quality gates in addition to microbenchmarks.

## 59. Cross-adapter equivalence matrix

Beyond comparing a candidate to a reference, the harness MUST check that all registered impls for the same component produce outputs within tolerance of each other.

- `harness equivalence --case <id> --impls a,b,c` runs all impls and reports a pairwise equivalence matrix with `max_diff` between each pair.
- This catches: two optimized paths drifting apart over time, an adapter that passes against the oracle but disagrees with a peer, platform-specific numerical drift.
- MUST: the equivalence matrix is part of the `--mode full` and `--mode nightly` runs for all P0 components.

## 60. Content-addressed intermediate cache

The coverage matrix runs hundreds of cases, many sharing upstream computations (e.g., a Q4_K gemv case and a Q4_K attn case both need the same dequantized weights).

- MUST: the harness maintains a content-addressed cache of intermediate tensors keyed by `(case_id, impl, upstream_checksum)`.
- MUST: cache entries are invalidated by `case_hash` and `input_hash`, so the cache is safe against case changes.
- MUST: slice cases' inputs are cached and reused by downstream cases.
- SHOULD: cache hit/miss is reported per run as `cache_intermediate_hits` / `cache_intermediate_misses`.

## 61. Config-space interaction testing

Engine knobs (e.g., `--kv-top-m`, `--expert-policy`, `--regime`, `--ard`) interact. A high `kv-top-m` with a conservative `expert-policy` may differ from either knob alone.

- MUST: pairwise interaction sweep: for each pair of knobs, test a 3×3 grid (low/default/high for each) on representative model cases.
- MUST: `J-INTERACT` records which knob values were active and flags cases where the combined effect deviates from the sum of individual effects by more than the noise band.
- This is the cheapest way to catch interaction regressions without testing the full Cartesian product.

## 62. Hardware-aware case pruning

The capability report (J-HW) discovers what the hardware supports. The harness MUST use it to prune the case matrix before execution.

- MUST: cases whose `requires` (ISA, API, device class) the hardware does not satisfy are pruned automatically.
- MUST: pruned cases are listed in the report as `PRUNED_HW` (distinct from `UNSUPPORTED` — pruned means the hardware can't do it, unsupported means the adapter doesn't implement it).
- SHOULD: pruning reduces mode-full runtime by 20–40% on mismatched hardware.

## 63. Checkpoint and resume for long runs

Nightly mode can run for hours. If the machine reboots, the run is lost.

- MUST: after each case completes, write a `checkpoint.json` with the run index, completed case IDs, and partial results.
- MUST: `harness run --resume <checkpoint.json>` skips completed cases and continues.
- MUST: checkpoint/resume is available in `--mode full` and `--mode nightly`.

## 64. Baseline portability

Baselines are machine-specific (`machine_id`). The harness MUST quantify how portable a baseline is.

- MUST: compute a portability index: `achieved_bw / ceiling_bw` from the capability report. If this is consistent across machines, the impl is portable; if it varies, the impl is hardware-sensitive.
- MUST: report the portability index alongside the raw throughput in every report, so regressions can be classified as hardware-intrinsic vs implementation-intrinsic.

## 65. Agent interface

Every query command supports `--json` with `schema_version`.

```text
moksha-harness inspect --component compute.gemv
moksha-harness coverage --missing
moksha-harness diagnose --case C.gemv.q4_k.m256n1k4096
moksha-harness ceiling --component compute.gemv
moksha-harness compare --last-two
moksha-harness next --priority P0
moksha-harness validate            # dry-run of manifests and matrix
```

**Component manifest (`component.schema.json`, example):**

```json
{
  "schema_version": "1.0",
  "component": "compute.gemv",
  "contract_version": 1,
  "stage": "C",
  "required_inputs": ["weights", "activation"],
  "required_outputs": ["result"],
  "stateful": false,
  "side_effects": [],
  "fallback_allowed": false,
  "reference_required": true,
  "mandatory_gates": ["abi_validation", "numerical_correctness", "memory_safety", "microbenchmark", "composition", "end_to_end"],
  "promotion_policy": {"require_correctness": true, "require_confirmed_speedup": true, "allow_silent_conversion": false},
  "applicable_dims": ["quant", "shape", "threads", "cache", "layout"],
  "buffer_names": {"input": ["weights", "x"], "output": ["y"]}
}
```

## 66. Decode budget calculator

Each component receives a share of the total token latency budget. Shares MUST sum to at most the total. A component over budget is automatically prioritised for investigation.

Illustrative only (100 tok/s target, 10.00 ms/token):

| Budget line | ms/token |
|---|---|
| weight access and matrix ops | 6.000 |
| attention and KV | 1.500 |
| FFN elementwise | 0.800 |
| dispatch and sync | 0.700 |
| quantisation and conversion | 0.500 |
| sampling and other | 0.500 |

MUST: actual budgets are calibrated per model, backend, memory regime and critical path. `budgets.json` is normative and gates CI.

## 67. Exit codes

| Code | Meaning |
|---|---|
| 0 | PASS, IMPROVEMENT_CONFIRMED, INCONCLUSIVE_NOISE (warning) |
| 1 | FAIL (verify) |
| 2 | PERF_REGRESSION |
| 3 | BUILD_FAIL |
| 4 | LOAD_FAIL |
| 5 | UNSUPPORTED |
| 6 | TIMEOUT |
| 7 | NONDETERMINISTIC |
| 8 | OOM |
| 9 | UNVERIFIED_REFERENCE |
| 10 | ENVIRONMENT_MISMATCH |
| 11 | UNVERIFIED_COVERAGE (only with `--require-coverage`) |
| 12 | STALE_BASELINE |
| 13 | SANITIZER_FAIL |

**Precedence when several conditions hold (highest first):** `FAIL > NONDETERMINISTIC > STALE_BASELINE > SANITIZER_FAIL > ENVIRONMENT_MISMATCH > PERF_REGRESSION > TIMEOUT > OOM > LOAD_FAIL > BUILD_FAIL > UNSUPPORTED > UNVERIFIED_REFERENCE > UNVERIFIED_COVERAGE > warnings (INCONCLUSIVE_NOISE) > PASS`.

**Env mismatch (MUST):** without `--allow-env-mismatch`, compare is refused (exit 10). With `--allow-env-mismatch`, compare exits 0 with `verdict: ENVIRONMENT_MISMATCH`, never PASS.

## 68. Verdicts

- `PASS`: verify ok, no perf claim made or no regression beyond noise, within budget.
- `FAIL`: verify failed. See failure taxonomy.
- `IMPROVEMENT_CONFIRMED`: verify ok and paired CI excludes 0 with effect above threshold.
- `PERF_REGRESSION`: verify ok and paired CI excludes 0 with slowdown above threshold.
- `INCONCLUSIVE_NOISE`: verify ok, perf delta not statistically resolved. Not a win, not a regression.
- `ENVIRONMENT_MISMATCH`: baseline and run are not in the same comparable group. No perf verdict.
- `UNVERIFIED_REFERENCE`: no O0/O1/O2 reference available. Never PASS.
- `UNVERIFIED_COVERAGE`: case ran but its coverage dimension is not declared complete.
- `NOISY`: CV still above limit after auto-extend. Reported, never gates.
- `PRUNED_HW`: case pruned because hardware does not satisfy requirements.
- `WITHIN_NOISE`: verify ok, delta inside noise band but budget not met.

## 69. Spec layout (applied)

The spec is organised as a single file for ease of review. A modular split is planned for a future revision:

```
docs/harness/
├── MASTER_SPEC.md          (this file)
├── ARCHITECTURE.md         (Sections 2, 3, 15)
├── COMPONENT_CONTRACTS.md  (Section 51, Component Inventory)
├── ADAPTER_ABI.md          (Sections 30–32)
├── validation/
│   ├── ORACLE_SPEC.md      (Sections 9, 10)
│   ├── NUMERICAL_GATES.md  (Sections 11, 12)
│   ├── FIRST_DIVERGENCE.md (Section 20)
│   └── FAULT_INJECTION.md  (Section 27)
├── performance/
│   ├── HARDWARE_CALIBRATION.md  (Section 16)
│   ├── PERFORMANCE_CEILINGS.md  (Section 16)
│   ├── BENCHMARK_PROTOCOL.md    (Section 35)
│   ├── CRITICAL_PATH.md         (Section 18)
│   ├── PREFILL.md               (Section 22)
│   └── DECODE.md                (Section 22)
├── runtime/
│   ├── MEMORY_HIERARCHY.md  (Section 17)
│   ├── MODEL_STREAMING.md   (Section 23)
│   ├── SPECULATION.md       (Section 24)
│   └── SCHEDULING.md        (Section 15)
├── diagnostics/
│   ├── JTAG_SCHEMA.md       (Section 34)
│   ├── BOTTLENECK_ENGINE.md (Section 19)
│   └── REWRITE_POLICY.md    (Section 54)
├── optimisation/
│   ├── CANDIDATE_LAB.md     (Section 26)
│   ├── PROMOTION_GATES.md   (Sections 25, 26)
│   └── IMPLEMENTATION_POLICY.md (Section 25)
└── schemas/
    ├── case.schema.json
    ├── component.schema.json
    ├── adapter.schema.json
    ├── report.schema.json
    └── evidence.schema.json
```

## 70. Appendix: How to add a case

A minimal workflow for a new contributor (human or agent):

**1. Write the case.json:**

```json
{
  "schema_version": "1.0",
  "id": "C.gemv.q4_k.m128n1k2048",
  "stage": "C",
  "component": "gemv",
  "quant": "q4_k",
  "shape": {"m":128, "n":1, "k":2048},
  "threads": 4,
  "seed": 42,
  "cache_mode": "warm",
  "layout": "contiguous",
  "reference": "scalar",
  "tolerance": {"mode":"abs", "max":1e-3},
  "runs": {"warmup":2, "measure":10},
  "fp": {"contract": "on", "ftz": false, "daz": false, "rounding": "nearest"},
  "rng": {"algo": "xoshiro256**", "version": "1"}
}
```

**2. Follow the ID convention:** `<stage>.<component>.<quant_or_model>.<shape>`. No threads/cache in the ID.

**3. Register the adapter (if new):** write `adapters/<name>/adapter.json`, run `harness adapter conformance <name>`, then `harness validate`.

**4. Validate:** `harness validate` checks the case and adapter manifests without executing.

**5. Run:** `harness run --case C.gemv.q4_k.m128n1k2048 --impl avx2`

**6. Save a baseline:** `harness baseline save --in ./harness_runs/<run>/ --name q4_k_gemv_avx2`

**7. Compare:** `harness compare --case C.gemv.q4_k.m128n1k2048 --baseline scalar --candidate avx2`

**8. Check coverage:** `harness coverage --missing` to see if the case fills a gap.

## 71. Principles

- A change is optimised only when it clears its ceiling, its budget, correctness and the end-to-end pipeline together.
- The harness owns verdicts. Candidates and diagnoses never do.
- Diagnoses are advisory and MUST cite evidence.
- Harness claims are only as good as its mutation kill rate.
- No implementation is "done" without a harness number and a ceiling comparison.
- Performance claims come only from benchmark mode. Verify and diagnose numbers are never performance evidence.

---

## Component Inventory (absolute pieces)

Goal: treat every component as an absolute piece with a measured harness. No guessing.
For each piece: **what it does**, **inputs/outputs**, **harness/test**, **metrics** (time, bytes, throughput, calls/streams), **pass/fail**.

Metrics are mandatory per piece:
- time (ns/us/ms), calls, bytes read/written, throughput (GB/s or tok/s), streams/tiles/dispatches, correctness (max abs diff / gate / checksum).

Status legend: `[ ]` not measured. `[~]` partial: static checks, counters, probes, or correctness only, with no recorded harness numbers. `[x]` measured: harness numbers recorded in report.json or a linked run. `[x]` requires both a correctness harness AND a performance number AND a baseline/candidate comparison.

---

## Harness migration (current tools -> one harness)
- `tools/moksha_kernel_harness.cpp` → `harness run --stage C --component gemv`
- `tools/moksha_component_harness.cpp` → `harness run --stage C` (rmsnorm/rope/quant/swiglu cases)
- `tools/moksha_perf_harness.cpp` → `harness run --stage E` (model cases)
- MUST: keep old binaries as thin wrappers until parity tests pass for their case sets, then delete them.
- CLI binary: `harness`, also installed as `moksha-harness`.

## Workflow (agnostic)
For each component: **baseline impl** (harness + correctness) → **candidate impl(s)** (same contract, any backend) → record before/after → keep the Pareto-best correct candidate that also passes the end-to-end gate → next component.

## 0. Harness/trace infrastructure (must exist before optimization)

- [x] `tools/moksha_kernel_harness.cpp` — scalar-vs-opt GEMV per quant type; selfcheck; DRAM BW (`--bw`). Metrics: GB/s, max_abs_diff.
- [x] `tools/moksha_component_harness.cpp` — rmsnorm/rope/quantize_q8_0/quantize_q8_K/swiglu microbench; Vulkan probe. Metrics: us, GB/s, bytes.
- [x] `tools/moksha_perf_harness.cpp` — model open/plan/prefill/decode stage timing; `--vulkan-uma`. Metrics: ms, tok/s.
- [x] Engine SHERLOCK trace (`MOKSHA_TRACE=1`) — attn/router/shared/moe/logits/norm/gemv bytes+calls + TP counters.
- [ ] Extend component harness to compare **scalar vs opt** for every component (not just gemv).
- [ ] Add per-component harness for: attn decode, KV store/read, MoE exec, dense FFN, sampler, tokenizer, GGUF open/plan.
- [ ] Add per-op counters in engine: bytes/calls per GEMV kind (attn_qkv/attn_out/ffn_gate/ffn_up/ffn_down/logits/router), per-layer.
- [ ] Add threadpool dispatch/wait/futex latency histogram (not just totals).

---

## 1. PAL / platform (`src/pal/*`)
### 1.1 `pal.h` (interface)
- [ ] Contract audit: clock, alloc, mmap/file IO, futex, NUMA/affinity, huge pages. Doxygen: each API pre/post/units.
### 1.2 `pal_windows.cpp`
- [ ] Harness: monotonic_ns resolution/overhead; aligned alloc; mmap/read throughput; futex/wake latency.
- [~] Evidence: used by all benches; direct-IO path inspected (TODO P0). Missing: dedicated microbench.
### 1.3 `pal_linux.cpp` / `pal_android.cpp`
- [ ] Portability compile check (Linux CI/cross). Not measured on this Windows session.

## 2. Core (`src/core/*`)
### 2.1 `types.h` — GGML types, block structs, fp16/bf16
- [~] Correctness: block sizes static_asserted; fp16/bf16 conversions used by kernels.
- [ ] Harness: fp16/bf16 conversion throughput; ggml_row_bytes/quantize type coverage table.
### 2.2 `topology.cpp/h` — CPU feature detection
- [ ] Harness: detect latency; report AVX2/FMA/F16C/VNNI/NEON; verify selected kernel table.
### 2.3 `threadpool.cpp/h` — worker pool / dispatch
- [~] Counters: dispatches/futex waits printed in SHERLOCK.
- [ ] Harness: dispatch latency (empty task), barrier cost, scaling 1/2/4/6/12 threads, queue contention; bytes/call overhead.
- [ ] Metric: dispatches/token, waits/token, us/dispatch.
### 2.4 `arena.cpp/h` — StaticArena
- [ ] Harness: alloc/reset/freeze cost; peak bytes; fragmentation (should be none); alignment.
### 2.5 `telemetry.cpp/h`
- [ ] Harness: log overhead when enabled/disabled.
### 2.6 `route_digest.cpp/h`
- [ ] Harness: digest update cost per routed layer/token.

## 3. Config (`src/config/*`)
### 3.1 `binder.cpp/h`
- [ ] Harness: bind/parse time; no hot-path cost after open.

## 4. GGUF / model load (`src/gguf/*`)
### 4.1 `gguf_reader.cpp/h`
- [ ] Harness: open/parse metadata time; tensor table lookup; mmap vs read path; bytes read.
### 4.2 `arch_registry.cpp/h`
- [~] Supported-arch matrix tested manually (`--plan` sweep). Unsupported listed in TODO.
- [ ] Harness: arch detection time; tensor contract validation report per model.
### 4.3 `gguf_writer.cpp/h`
- [ ] Harness: write correctness/throughput (if used).
### 4.4 `bitplane_pack.cpp/h`
- [ ] Harness: pack/unpack throughput; bytes ratio.
### 4.5 `tokenizer_retarget.cpp/h`
- [ ] Harness: retarget correctness/time.

## 5. Tokenizer / sampler (`src/tokenizer/*`)
### 5.1 `tokenizer.cpp/h` (BPE)
- [ ] Harness: encode/decode throughput (tokens/s, bytes/s); long prompt; special tokens.
### 5.2 `sampler.cpp/h`
- [ ] Harness: greedy/top-k/top-p/temperature latency per token; RNG determinism.
### 5.3 `bpe_train.cpp/h`
- [ ] Harness: train throughput/correctness (if in scope).
### 5.4 `eval_corpus.cpp/h`
- [ ] Harness: eval throughput.

## 6. Kernels (`src/kernels/*`) — CPU hot path
### 6.1 `dispatch.cpp/h` — kernel table selection
- [ ] Harness: dispatch selection once; function-pointer call overhead.
### 6.2 `ref_scalar.cpp` — scalar reference
- [x] GEMV selfcheck vs opt for all covered types (harness).
- [x] IQ dequant/gemv/quantize roundtrip for 7 new IQ types.
- [ ] Per-type dequant throughput; per-type quantize throughput.
### 6.3 `quant_act.cpp` — quantize/activation
- [x] Component harness: quantize_q8_0, quantize_q8_K, swiglu.
- [ ] Add scalar-vs-opt comparison; add all activation kinds; add Q4_K activation quant path if used.
### 6.4 `ggml_iq_tables.h` + `iq_quantize.cpp/h`
- [x] Correctness roundtrips for IQ2_XXS/XS/S/3_XXS/3_S/1_S/1_M.
- [ ] Quantize throughput per IQ type; init cost (grid build) once.
### 6.5 `x86_avx2_vnni/gemv_vnni.cpp`
- [~] GEMV throughput via kernel harness (many types). Weak: Q4_1 4.23, Q5_1 4.34, Q2_K 4.50, Q3_K 4.59, Q1_0 1.76, PTQ1_0 1.35.
- [ ] Per-type AVX2 vs scalar vs AVX-VNNI comparison; tile size sensitivity.
### 6.6 `x86_avx2_vnni/gemv_lut_pshufb.cpp`
- [~] Covered by harness (IQ4_NL/X S, TQ/PQ/PTQ paths). PTQ1_0 neutral hsum merge measured.
- [ ] LUT kernel per-type throughput; unpack cost breakdown.
### 6.7 `x86_avx2_vnni/attn_avx2.cpp`
- [ ] Harness: attention decode kernel throughput (tokens/s, GB/s), head sizes, GQA.
### 6.8 `x86_avx2_vnni/swiglu_fused.cpp`
- [ ] Harness: fused swiglu throughput vs separate.
### 6.9 `arm_neon/*`
- [ ] Cross-platform build + correctness (not on this Windows x86 machine).

## 7. Vulkan (`src/kernels/vulkan/*`) — GPU path
### 7.1 `vk_loader.cpp/h`
- [~] Probe works (RX 6700 XT detected). Pipeline not ready / F32 UMA only.
- [ ] Harness: init/shutdown time; capability report.
### 7.2 `vk_uma_ctx.cpp` / `vk_spirv_gemm.h`
- [ ] Quantized Vulkan GEMV/GEMM kernels (ALL quants) — not implemented. Start Q8_0, then Q4_K, then others.
- [ ] Harness: correctness vs CPU scalar and O0; GB/s; dispatch latency; VRAM/shared-memory usage.
### 7.3 `vk_expert_affinity.cpp/h`
- [ ] Harness: expert pin/migration cost; correctness.

## 8. KV cache (`src/kv/*`)
### 8.1 `kv_cache.cpp/h`
- [ ] Harness: alloc/init, append token, readback correctness, bytes/token/layer.
### 8.2 `kv_fetch.cpp/h`
- [ ] Harness: fetch latency/throughput, block size, cache-hit behavior.
### 8.3 `turbo_roto_kv.cpp/h`
- [ ] Harness: roto/turbo transform throughput and correctness.
### 8.4 `dual_band.cpp/h`
- [ ] Harness: dual-band split/merge throughput.

## 9. MoE / dense FFN (`src/moe/*`)
### 9.1 `moe_exec.cpp/h`
- [x] SHERLOCK shows up_gemm/down_gemm/quant/x_quant/acquire/release/reduce breakdown.
- [ ] Harness: per-expert gemm throughput, batch size sensitivity, dispatch count, streaming wait time.
### 9.2 `expert_index.cpp/h`
- [ ] Harness: lookup/route cost.
### 9.3 `expert_policy.cpp/h`
- [ ] Harness: policy decision cost.
### 9.4 `logical_cache.cpp/h` / `physical_store.cpp/h`
- [ ] Harness: hit/miss rate, eviction cost, bytes moved.
### 9.5 `dense_pingpong_store.cpp/h`
- [ ] Harness: ping-pong throughput, overlap, stall time.
### 9.6 `predictor.cpp/h`
- [ ] Harness: prediction accuracy/cost.
### 9.7 `embed_stream.h`
- [ ] Harness: embed load/stream throughput.

## 10. VM / engine (`src/vm/*`)
### 10.1 `engine.cpp/h` — open/prefill/decode
- [x] Stage timings via perf harness (plan/open/prefill/decode).
- [x] SHERLOCK component breakdown.
- [ ] Function-by-function: token embed, rmsnorm, qkv proj, rope, kv store, attn, out proj, ffn/moe, final norm, logits, sample.
- [ ] Metric per function: calls, bytes, us, % of step.
### 10.2 `binding_spec.cpp/h` / `bytecode.cpp/h`
- [ ] Harness: compile/bind cost (open-time).
### 10.3 `tensor_accounting.cpp/h`
- [ ] Harness: accounting correctness (bytes).
### 10.4 `drafter_capture.cpp/h` / `layer_trace.cpp/h`
- [ ] Harness: overhead when enabled/disabled.

## 11. ARD (`src/ard/*`)
### 11.1 `ard_directory.cpp/h` / `ard_sketch.cpp/h`
- [ ] Harness: sketch/update/query cost; memory; independent audit sampling.

## 12. Server (`src/server/*`)
### 12.1 `http.cpp` / `http_win32.cpp` / `http.h`
- [~] Win32 server builds and /health responds.
- [ ] Harness: req/s, latency, streaming overhead, concurrency.
### 12.2 `openai_server.cpp/h`
- [ ] Harness: request parse/dispatch/stream throughput.
### 12.3 `chat_template.cpp/h` / `json.cpp/h`
- [ ] Harness: parse/render cost.

## 13. End-to-end model matrix (real decode proof)
- [x] `E:\Tiny-Moe.Q4_K_M.gguf` 4T/6T/12T measured (overhead-dominated, 146-155 tok/s).
- [x] `E:\Llama-3.2-1B-Instruct-Q8_0.gguf` 4T BW-bound 28.3 tok/s decode.
- [x] `E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf` 13.0 tok/s 4T.
- [x] `E:\s1-mini-IQ3_S.gguf` 13.0 tok/s 4T (IQ3_S end-to-end).
- [x] `E:\Qwen2-1.5B-Instruct.IQ1_M.gguf` 5.5 tok/s 4T (IQ1_M end-to-end).
- [x] `E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf` 2.9 tok/s 6T (MoE).
- [ ] All supported models benchmarked (prefill+decode, same prompt/settings) and recorded.
- [ ] Unsupported-arch models: phi3/mistral3/bitnet/dory2/laguna/inkling2_loop/muse-glimmer/qwen4exp/k2-horizon/deepseek4-dspark/dflash family (see TODO).

## 14. Optimization loop (per piece)
For every component above:
1. baseline (harness)
2. profile (SHERLOCK/traps)
3. optimize one change
4. verify correctness (gateA/selfcheck/unit test)
5. re-measure before/after
6. keep only wins that clear the noise band (see Regression gate) and the end-to-end promotion gate (Section 26)
7. record evidence in docs/TODO.md + this file

**No component is "done" without a harness number and a ceiling comparison.**
