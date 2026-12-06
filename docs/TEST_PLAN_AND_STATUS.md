# Moksha — Test Plan, Known Failures & Pending Work

**Last verified:** `main` @ `1ffc2fd`, CI 5/5, `make check` 42/42,
`make check-asan` 42/42, F1 re-executed on real checkpoints in CI (12/12 clean, see §1.F1).

> **Real-model matrix, re-measured on real checkpoints.** `main` @ `d09d9ff`, four checkpoints
> downloaded from Google Drive (sizes and SHA-256 prefixes in §5): `19 passed, 0 failed, 0 skipped,
> 0 missing, 7 unverified`, exit 0. The `21/21` that previously stood here came from a harness that
> passed on checkpoints it never opened (§1.H2); it is replaced by a run whose inputs are named.
> The seven `unverified` are checks that **ran but could not be exercised** — principally the dense
> sidecar, which never crossed the cold tail on any checkpoint at any threshold. Read §1.H3 before
> treating the sidecar as covered.

This is the operational document: **what is broken, what is unfinished, and exactly how to
reproduce or verify every claim on your own machine.** It deliberately separates three things that
are easy to confuse:

| Category | Meaning |
| :--- | :--- |
| **Bugs** | Something is wrong. A fix is known or unknown, but it is a defect. |
| **Unverified** | Code exists but has never executed on the hardware it targets. Not a bug — unproven. |
| **Not implemented** | The feature does not exist. Docs may still describe it; that is a doc defect. |
| **Doc defects** | The documentation misstates reality. |

Nothing in this file is a performance claim. See §7 for why.

---

## 1. Open failures

**Currently open: F6** (ARD docs), **F7** (the low-RAM ceiling, plus `--plan`'s FITS verdict
being tautological), and **H3 is closed** (the dense sidecar is now exercised, and the reason it looked untestable was
the matrix's own threshold ladder — see §1.H3).
**R1 is delivered** (§1.R1) — `token_embd` is streamed under PAGED_ASYNC, with Gate AH enforcing
byte-identity row by row.
**F8 is withdrawn** — the KV-routing difference was a random-weight-fixture artefact and does not
reproduce on real checkpoints; §1.F8 explains why. **H2** is a fixed harness defect kept here
because its reproducer is worth keeping. **F5 is fixed and gated.** **F1 is closed as "does not
reproduce"** with its root cause explicitly unknown — read §1.F1 before treating the engine as
proven safe on that path. F2, F3, F4, F5 are fixed and gated.

### F1 — DOES NOT REPRODUCE (was: SIGSEGV on a downloaded checkpoint)

| | |
| :--- | :--- |
| **Original status** | Open, 3/3 reproductions in CI, exit 139 |
| **Current status** | **Does not reproduce.** Re-executed against the real files on a CI runner: 12/12 commands clean. |
| **Root cause** | **Never identified.** |
| **Watch** | `f1-probe` job in `ci.yml`, post-merge canary on `main` |

**What originally happened.** A CI job downloaded `SmolLM2-135M-Instruct-Q4_K_M.gguf` and
`qwen2.5-0.5b-instruct-q4_k_m.gguf`, then died inside `scripts/run_real_gguf_gates.sh` with
**exit 139 (SIGSEGV)** on three consecutive attempts. `--plan` succeeded on the same files, so
parsing was fine and the crash was in the decode harness.

**Why it was hard to diagnose.** Raw job logs are served from
`productionresultssa*.blob.core.windows.net`, unreachable from the development environment.
Check-run **annotations** come from `api.github.com` and are readable — that asymmetry was the
whole problem, and exploiting it was the whole solution.

**Blind reproduction, all negative.** None of these reproduced it:

| Dimension emulated | Result |
| :--- | :--- |
| Vocab 49,152 / 151,936 (largest fixture had been 4,200) | pass |
| Layer depth 24 / 30 (no fixture exceeded 8) | pass |
| **Exact real geometry**: d_model 576/896, n_ff 1536/4864 → 161 MB / 621 MB files, 724 MiB arena | pass |
| Truncated downloads | rejected cleanly, even by `--plan` (exit 1) |
| `--threads` 4…128; `--io-threads` 0/1/2/4/8/16 | pass |
| `--slot-frac` 0.0 / 0.01 / 0.05 / 0.50 / 1.0 | pass |
| `--ram-mb` → 128; `ulimit -v` → 300 MB | clean `Out of memory`, exit 1 — no crash |
| 120 randomized flag combinations × 4 models (`scripts/f1_sweep.sh`) | 0 failures |

**Resolution attempt that worked.** The `f1-probe` job runs each command of the original crashing
sequence individually and reports through annotations. On a fresh `ubuntu-24.04` runner it
downloaded the genuine files and reported:

```
[notice] 12 commands across 2 real checkpoint(s)
         [qwen.gguf=491400032B  smol.gguf=105454432B] -- failures: 0
```

The byte sizes are the proof: those are the real published checkpoints, not skipped downloads.

**Honest verdict.** F1 **does not reproduce now**, but the cause was **never found**. The most
likely explanations are (a) something environmental to that earlier runner image, later changed,
or (b) a race whose timing that runner happened to hit. **Neither is proven.** Treat this as
"unreproducible, under watch", not "fixed".

> **Methodological note worth keeping.** The first version of the probe reported success in 57 s
> without testing anything — the model glob was empty and the loop body never ran. It now counts
> checkpoints and commands and exits 1 if either is zero. A probe that passes when it tested
> nothing is the exact failure mode this document exists to prevent.

### F2 — Fixed: raw-copy dense sidecar silently produced garbage

| | |
| :--- | :--- |
| **Status** | **Fixed** in PR #21 (`5c9a330`); locked by `Gate G6` |
| **Severity** | Critical when triggered — silent wrong output, no error |

Kept here because it is the clearest example of how this project fails quietly, and because the
regression test is new.

**Symptom.** Attaching `.moksha.bp` to a dense checkpoint whose FFN tensors are not `Q4_0`/`Q4_K`
turned coherent text into fluent garbage:

```
no sidecar : "The river is the first to be a good place to go to the river."
+ sidecar  : "...by the bank.alousoneorsoryories incessopoundingleyiumouslyted..."
```

`RESIDENT` + sidecar was correct. Only `PAGED_ASYNC` + sidecar was wrong — at **every**
`--bp-tail-thresh` including `1.0`, which ruled out the Plane-0 truncation.

**Cause.** Non-`Q4_0`/`Q4_K` tensors are stored in the sidecar as a raw contiguous copy
(`entry_flags == 0`). `DensePingPongStore` sized its sidecar read buffer (`max_bp_unpack_bytes`)
**only from two-plane entries**, so for a raw-copy sidecar the buffer was never allocated.
`dispatch_ord` then returned early on `!sw.bp_raw`, so **the FFN weights were never loaded at
all** — with no error reported.

**Why no gate caught it.** `Gate G2` exercises the dense sidecar with `Q4_K`, which always takes
the two-plane path. The raw-copy branch was never executed by any test.

**Fix.** One line: size the buffer from every sidecar-backed layer's `slot_bytes`.
**Teeth:** reverting it makes `Gate G6` fail (`max_err` 2.35) and `Gate G2` fail (2.59).

### F3 — Fixed: out-of-bounds write in the looped Secant tables

| | |
| :--- | :--- |
| **Status** | **Fixed**; write-up in `docs/BUG_LOOP_SECANT_OVERFLOW.md` |

`secant_slot()` keyed on `pass * kMaxLayers + layer` while the allocation held
`n_layers * kSecantRank` slots: **120 MiB of overrun past a 16 KiB array** at `loop_count=32`.
Invisible to ASan because `StaticArena` is a single `vm_alloc`, so ASan cannot see
sub-allocation overruns. Bounds are now asserted arithmetically.

> **Durable lesson for anyone extending the tests:** in this codebase, *"ASan is clean" is not
> evidence of in-bounds access.* Arena-backed bounds must be asserted against the allocation.

### F4 — Two CI flakes fixed (both were real signal)

- **ARM64 `Gate J7`** ("admission veto raised cold traffic by more than 1%"). Not a defect in the
  policy: the router's activation path is not bit-identical between ARM64 NEON/SMMLA and x86 AVX2,
  so the top-4 set shifts by one expert and one extra slot (`110592 B`) is read. The 1% bound was
  the wrong instrument for a 3-event signal; it is now stated in slot reads (≤2 extra slots) with
  the proportional bound kept as a second limit.
- **`-Wmismatched-tags`** on Android NDK: `class` vs `struct` forward-declaration mismatches.
  Hit twice (`ExpertEntry`, `KernelTable`). Only clang/NDK enforces it.
- **Windows `Gate H7`** ("loop x3 must cost more compute than loop x1"). This one was **not** a
  flake to be re-tolerated; the assertion was wrong twice over:
  1. It compared wall clock (`st3.prefill_ms > st1.prefill_ms`). On the Windows runner both
     prefills finished inside one clock tick and printed `0.00`/`0.00` ms, so the check was
     `0.00 > 0.00`. On a slow machine the same check would pass on noise alone.
  2. The line directly above it, `CHECK(moksha_effective_layers(c1) == 4, "loop=1 must execute
     4 layer passes")`, **could never fail for the reason its message claims**.
     `moksha_effective_layers()` returns `loop_unroll_ ? loop_unroll_ : loop_count_ * loop_span_`
     (`engine.h:115`) — pure arithmetic over the configuration. It returns 12 whether or not a
     single layer body ran. The gate did not check that loops do work; it checked that a
     multiplication works.

  Fixed by counting the work instead of timing it: `moksha_stats_t.layer_passes_executed` is
  incremented once inside each layer loop body (both the prefill and the verify-batch path), and
  H7 now asserts `st3.layer_passes_executed == 3 * st1.layer_passes_executed`. That is exact,
  deterministic and platform-independent. Verified to have teeth by making the increment
  unconditional-but-dead (`if (false)`), which fails with
  `loop=1 executed no layer passes at all`. Wall clock remains printed as a diagnostic and is no
  longer asserted. This is the only wall-clock assertion in the 16 suites (`grep` for
  `CHECK(..._ms ...)` finds no others).

---

### F4b — `Gate J7c` pinned-slot check was vacuous on x86 (found via CI)

`test_gateJ_adaptive_policy` went red on the ARM64 runner during PR #47 on:

```
[FAIL] test_gateJ_adaptive_policy.cpp:704: pinning lost more than 2% of the activation-ranking win
```

It passes 6/6 locally on x86-64 ×86 and 3/3 after the fix, so this was not reproducible on the
development host — which is itself the finding. On x86 the diagnostic prints

```
[J7c] baseline noise=0 B, allowance=442368 B, admission delta=0 B
      ... +pins cold=37048320 B
```

and `cold_rank` is **also** `37048320 B`: the pins change nothing, so
`cold_pins <= cold_rank + 2%` was comparing a number with itself. The check could not fail on this
host for the reason its message claims — it was only ever graded on a host where the pin set lands
in a *different* layer, i.e. the ARM64 runner.

Two things were wrong:

1. **The tolerance was the wrong instrument.** The neighbouring checks are graded against
   `cold_base` and that is correct for them, but `cold_pins` is a refinement of `cold_rank`, not of
   the baseline; on ARM the extra cold traffic came from the host's slot-assignment order moving
   the pin layer, which `cold_base`-relative noise does not model.
2. **The comparison was unconditional.** It asserted a difference in a configuration where the
   quantity being compared is bit-identical to its reference.

Fixed by requiring the configuration to be *distinguishable* before grading it: if
`cold_pins == cold_rank` **and** `miss_pins == miss_rank`, the pin set is a no-op on this host, the
gate says so explicitly, and the baseline-relative bound (which still has teeth) remains. Where the
pin set does move placement, the 2% refinement check runs as before. So the check is no longer
vacuous *and* no longer fails for a reason unrelated to the code under test.

This is the third instance of the same class of bug in this suite — an assertion whose message
describes a mechanism it does not actually exercise (the other two are the `moksha_effective_layers`
arithmetic check and the `0.00 ms > 0.00 ms` wall-clock check, both above). The pattern is worth
naming: **an assertion that passes for the wrong reason is indistinguishable from a passing test
until a second host runs it.**

### F5 — FIXED: sidecar payload was not integrity-checked

| | |
| :--- | :--- |
| **Was** | Sidecar refused header tampering and truncation, but silently accepted a corrupted data region and decoded garbage with exit 0 |
| **Now** | Sidecar format v3 carries a SHA-256 over the payload; corruption anywhere in the data region is refused at open, exit 1 |
| **Gate** | **G7** in `test_gateG_dense_streaming`: 6 corrupted positions, teeth verified |
| **Cost** | One sequential read of the sidecar at attach; measured +11 to +14 ms on a 2.7 MB sidecar |

**What was wrong.** Format v2 validated magic, version, `model_hash`, `quant_hash`, layer count,
expert count and `slot_bytes`. Every one of those lives in the first 64 bytes. There was no
commitment over the data region at all, so a file whose payload was corrupted, partially written,
or overwritten decoded silently into wrong numbers and returned success. The header-only tamper
gate (G2) passed because it only ever touched `model_hash`.

**The fix.** Format v3 adds two header fields:

```c
uint64_t payload_bytes;      // file_size - data_offset
uint8_t  payload_sha256[32]; // SHA-256 over file[data_offset .. EOF)
```

The packer computes the digest while streaming the payload (it cannot go in the header until the
end, so the header is written, then patched via `fseek`). `verify_sidecar_payload_sha256()`
re-reads the region once at attach time and compares in constant time. `data_offset` is itself
inside the header, and truncation can only shrink the payload, so the triple
`(data_offset, payload_bytes, sha256)` cannot be moved without detection.

Two adjacent holes were closed in the same area, both reachable from a corrupt file:

- The MoE attach path never bounds-checked descriptors before using `abs_offset` and `slot_bytes`
  as DMA targets. A descriptor past EOF meant a read into an arbitrary length.
- The dense attach path loaded descriptors with an **unchecked** `pread`; on failure it carried on
  with uninitialised `BitplaneEntryDesc` memory. Both now validate against `hdr.slot_bytes` and
  the real file size, and the dense load failure is fatal.

**Verified behaviour** (the original attack, on both a dense and a MoE fixture):

| Attack | Before | After |
| :--- | :--- | :--- |
| header `magic`/`version` byte | refused | refused |
| `model_hash` | refused | refused |
| truncation -4 KiB | refused | refused |
| payload, first 1 KiB | **accepted** | refused |
| payload, single byte at mid-file | **accepted** | refused |
| payload, last 4 bytes | **accepted** | refused |
| payload, 64 KiB block | **accepted** | refused |
| clean sidecar | accepted | accepted |

**Teeth check.** Neutering the verifier (making it return `true` unconditionally) makes G7 fail
immediately with `payload corruption at byte 4096 of 1773568 was accepted`. The gate is not
decoration.

**Measured cost** (2-core host, **2,707,456-byte** sidecar, 30-layer dense fixture, 32 tokens,
5 runs each, full process wall clock):

| | wall clock |
| :--- | :--- |
| with payload verification | 123, 132, 126, 123, 129 ms |
| verification temporarily disabled, then restored | 118, 114, 112, 113, 112 ms |

So **+11 to +14 ms for 2.7 MB**, which is the sequential read plus hashing, scaling linearly with
sidecar size. Extrapolating, a 1 GiB sidecar would cost on the order of +4 s at page-cache speed.
That extrapolation is arithmetic, not a measurement, and it is why a per-record digest is worth
considering for large sidecars: it costs a hash per record at pack time and nothing at read time,
and lets a cold start verify only the records it touches.

**Honest scope.** This detects corruption and accident. It is **not** a MAC: anything that can
rewrite the file can recompute the digest. Defending against a deliberate forger needs a key the
format does not carry. Do not describe the sidecar as authenticated, only as integrity-checked
against corruption.

**Format compatibility.** v3 is a breaking change. v2 sidecars are **rejected**, not trusted,
because a v2 file carries no commitment over its contents and there is nothing to validate it
against. Re-run `moksha-pack` after pulling this change.


### F6 — New: ARD is inert on dense, and `gate`/`ucb` change the output

| | |
| :--- | :--- |
| **Severity** | Documentation defect, plus one real surprise |
| **Verified** | Yes, on this branch, with fixtures from `moksha-genmodel` |
| **Feature** | `--ard <off\|exact\|cert\|gate\|ucb>` |

**(a) ARD does nothing on a dense model.** Measured on a 30-layer dense fixture, 32 tokens, three
runs per cell:

| regime | ARD mode | panels omitted | cold I/O | decode tok/s |
| :--- | :--- | :--- | :--- | ---: |
| resident | off | 0 / 0 | 0.00 MiB | 1013.5 |
| resident | exact | 0 / 1290 | 0.00 MiB | 885.8 |
| resident | cert | 0 / 1290 | 0.00 MiB | 929.9 |
| resident | gate | 0 / 1290 | 0.00 MiB | 904.1 |
| resident | ucb | 0 / 1290 | 0.00 MiB | 933.3 |
| paged | off | 0 / 0 | 40.31 MiB | 317.4 |
| paged | exact | 0 / 1290 | 40.31 MiB | 414.0 |
| paged | cert | 0 / 1290 | 40.31 MiB | 421.4 |
| paged | gate | 0 / 1290 | 40.31 MiB | 463.3 |
| paged | ucb | 0 / 1290 | 40.31 MiB | 436.9 |

**Zero panels omitted in every mode. Cold I/O is byte-identical.** ARD does not reduce streaming
traffic on dense at all. The decode column moves between 317 and 463 tok/s with no ordering that
matches the modes, so it is run-to-run noise, not a speedup; do not read a performance claim out of
it. The only observable effect is that the superblock count becomes non-zero once a mode is
selected (`0/0` versus `0/1290`).

So: **ARD is not a low-RAM mechanism.** It does not shrink resident weights or cold I/O on dense.

> **Correction.** An earlier revision of this section said "the paged/streamed path plus the
> sidecar is what actually makes low-RAM work". That was wrong: the sidecar reduces *bytes read*,
> not memory, and only in `--bp-tail-thresh 1.0` mode. See §1.F7, which measures both.

**(b) `gate` and `ucb` change the model output.** On a 4-layer MoE fixture, greedy, fixed seed:

```
--ard off    hello theretok_353e…tok_353e…tok_371tok_503tok_353e…
--ard exact  hello theretok_353e…tok_353e…tok_371tok_503tok_353e…   (identical to off)
--ard cert   hello theretok_353e…tok_353e…tok_371tok_503tok_353e…   (identical to off)
--ard gate   hello theretok_353…tok_347…tok_328…tok_328,…tok_328…   (differs)
--ard ucb    hello theretok_353…tok_353…tok_353…tok_371tok_503…     (differs)
```

`ucb` omitted **60 of 60** superblocks (100%) on that model and produced different text as a
result. That is arguably correct per `ARD_V0_2_SPEC.md` §10, which says statistical screens are
"not a deterministic guarantee", and Track C is explicitly a predictor. But the README lists all
three tracks in one bullet with one framing, and the route digest, which this document relies on
elsewhere as an invariant, **changes** between `off` and `gate`/`ucb`.

**What needs fixing, and what does not.** Nobody should make `gate`/`ucb` bit-identical; that
would delete the thing they exist for. What is wrong is a single lossless framing across three
tracks that are not the same. Separately, a 100% omission rate on a 4-layer model looks like a
calibration problem rather than a working predictor, and should be checked on a real checkpoint
before anyone claims ARD is useful.

**Docs correction needed:** README §8 (the ARD bullet) should split Track A (`EXACT_ZERO`, lossless,
measured) from Tracks B and C (statistical, change output by design).



### F7 — New: what actually limits large models on low RAM, and what the sidecar is for

Measured on this branch with `moksha-genmodel` fixtures, because the earlier claim that "the
sidecar is the low-RAM mechanism" was not supported by any measurement. It is not.

**Fixtures:** `dense-large` 165.3 MiB on disk, 24 layers, `d_model` 1024 (KV 61.7 MiB @ ctx 4096);
`moe-large` 200.8 MiB, 24 layers x 32 experts / 2 used. Spliced files (`cat` x N) produce models of
any size for structural streaming tests, since nothing below depends on the weights being real.

#### (a) The sidecar does not reduce memory. Not by one byte.

Setting the budget changes `peak_rss` and nothing else. Below the floor the process is refused
outright; it never pages the shortfall.

| `--ram-mb` | rc | peak RSS |
| ---: | :--- | ---: |
| 2048 | 0 | 190.1 MiB |
| 512 | 0 | 188.9 MiB |
| 256 | 0 | 189.2 MiB |
| 192 | 0 | 190.1 MiB |
| 128 | **1** | 122.8 MiB |
| 96 | **1** | 99.5 MiB |
| 64 | **1** | 67.3 MiB |

`peak_rss` tracks the budget almost exactly, so the cap is real. The failure is a **hard floor**
refusal (`Gate F0`), not degradation. Measured floor for this model: 130 MiB succeeds, 128 MiB
fails with `StaticArena exhausted allocating RAM-Spine secants`.

#### (b) The floor is the KV cache plus fixed scratch, and it does not shrink

- KV at ctx 4096 is 61.7 MiB and **scales with context**, not with weights.
- Dropping `--ctx` to 512 cuts KV to 9.2 MiB and moves the floor from 130 to somewhere at or below
  120 MiB (not bisected further).
- Even with `--slot-frac 0.0` (stream every FFN layer) the plan still reports **119.92 MiB
  "resident weights"**. Those are attention, norms and embeddings, which are per-layer and
  inherently resident in this design. Only FFN weights stream.

So a 720 MiB dense model cannot run in 64 MiB of RAM on this engine, regardless of sidecar,
because the *non-weight* floor alone is around 120 MiB at 4K context. Streaming a 0.5 GB model in
a 128 MiB budget is arithmetically impossible when 120 MiB is spoken for before any weight loads.

#### (c) What the sidecar is actually for: fewer bytes read, not less memory

16 tokens, `--slot-frac 0.0`, three runs, median decode.

| model | configuration | cold I/O | decode | Plane-0 reads |
| :--- | :--- | ---: | ---: | ---: |
| dense-large | plain, no sidecar | 1336.50 MiB | 7.7 tok/s | 0 |
| dense-large | sidecar, full 4-bit (default) | 1336.50 MiB | 9.6 tok/s | 0 |
| dense-large | sidecar, Plane-0 only (`--bp-tail-thresh 1.0`) | **742.50 MiB (-44.4%)** | 10.2 tok/s | 289 |
| moe-large | plain, no sidecar | 45.35 MiB | 89.3 tok/s | 0 |
| moe-large | sidecar, full 4-bit (default) | 45.35 MiB | 55.6 tok/s | 0 |
| moe-large | sidecar, Plane-0 only | **26.13 MiB (-42.4%)** | 56.2 tok/s | 223 |

> **CORRECTION (Gate Q, measured on a fresh `moe-large` fixture).** Point (c) above
> describes `--bp-tail-thresh 1.0` as the mode that "saves 19 MiB" and reports its decode
> rate beside the 4-bit rate, which reads as a like-for-like comparison. It is not one.
> **Plane-0-only mode is lossy**: a tail expert is reconstructed from its 2-bit MSBs with
> a checkerboard midpoint in place of the LSBs, so the weights — and therefore the logits
> — change. Measured max |Δlogit| = **1.474** against full 4-bit on the Gate Q fixture.
> `--bp-tail-thresh 0.0` (full 4-bit) is bit-exact against running with no sidecar at all;
> only the sub-1.0 modes trade accuracy for bytes. The docs elsewhere cite HOBBIT, an
> explicitly approximate mixed-precision scheme, as the related work while presenting this
> mode as free. `Gate Q` now holds both halves of the property: 4-bit is bit-exact, and
> sub-1.0 is measurably lossy.
>
> A second correction to the same table: its `moe-large` row reports 45.35 MiB of cold I/O
> at `--slot-frac 0.0`. On a regenerated `moe-large` (210 MB, 24x32 experts) at
> `--slot-frac 0.2` the measured cold I/O is **76.4 MiB**, falling to **46.1 MiB** in
> Plane-0-only mode (-39.7%). The fixture differs, so these are not the same number
> re-measured — they are a second data point, and the ~40% ratio reproduces while the
> absolute does not.

**Two findings that change the story told so far:**

1. **The default sidecar configuration saves nothing.** With `--bp-tail-thresh` at its default of
   `0.0` (full 4-bit), cold I/O is *byte-identical* to running without a sidecar on both models.
   It only pays off in Plane-0 mode. Any claim that `moksha-pack` reduces I/O by default is false.
2. **On MoE, the sidecar is a large net loss.** 89.3 → 55.6 tok/s at *identical* cold I/O, and
   56.2 tok/s even in the mode that saves 19 MiB. The coalescing and unpack cost exceeds the
   savings because expert reads were already sequential and page-cached. On flash or spinning
   storage, where 19 MiB of the 45.35 MiB is real `read()` time, this inverts. **On page-cached NVMe
   it is a 37% slowdown**, and the docs currently present it as free.

#### (d) What would actually move the low-RAM ceiling

In descending order of expected value, and none of it is done yet:

1. **Shrink the KV cache.** It is the largest fixed cost (61.7 MiB at 4K, 9.2 MiB at 512) and it
   scales with context, so it, not the weights, sets the floor for small budgets. ROTO/TURBO already
   claim 2.77x / 2.95x compression in Gate KV; the floor here uses uncompressed KV. Wiring a lossy KV
   mode into the floor calculation is the single highest-leverage change.
2. **Per-layer attention streaming.** 119.92 MiB of "resident weights" at `--slot-frac 0.0` is
   attention + norms + embedding. Only FFN streams today. Attention is per-layer and *could* stream;
   it is simply not implemented.
3. **Fix `--plan`'s FITS verdict.** *(Done in this branch; see below.)* At `--ram-mb 128` the plan
   used to print `StaticArena 128.00 MiB`, `Peak budget 128.00 MiB`, and `-> FITS`, then the engine
   refused to open the model. `fits` was `peak_budget <= ram_budget`, and `peak_budget` is derived
   *from* `ram_budget`, so it reduced to `x <= x` and could essentially never be false.

   It is replaced by an estimate plus a three-way verdict. Measured behaviour now:

   | case | `--plan` says | reality |
   | :--- | :--- | :--- |
   | dense-large, `--ram-mb 131` | LIKELY FITS (129.62 MiB estimate) | opens |
   | dense-large, `--ram-mb 130` | LIKELY FITS (129.62 MiB estimate) | opens |
   | dense-large, `--ram-mb 128` | UNCERTAIN | fails to open |
   | moe-large, `--ram-mb 160` | UNCERTAIN | opens |
   | moe-large, `--ram-mb 150` | UNCERTAIN | fails to open |
   | any model, budget < KV cache | WILL FAIL | fails to open |

   Every disagreement between the estimate and reality is now in the **safe** direction: there is
   no case where `--plan` promises a fit and the engine refuses.

   **The estimate is not authoritative, and the doc should not pretend otherwise.** It carries
   +56 MiB / +48 MiB safety margins, and for MoE it sizes the expert pool from `expert_slot_fraction`
   only when that is in `(0,1)`, defaulting to a full-residency `1.0f` otherwise. So `--slot-frac 0.0`
   on a MoE model is not modelled at all: `moe-large` estimates 340.12 MiB and opens in 160 MiB. Making
   that exact would mean modelling the paged expert path in the planner; until then UNCERTAIN is the
   honest answer and closing F7.3 means exactly that, not a bit that flips.
4. **Per-record sidecar digests**, so the payload verification added in F5 does not read the whole
   file at cold start on a large sidecar.

**Honest summary.** The engine's low-memory story today is: weights above the floor stream from
disk, and memory use is genuinely capped at the budget you pass. That is real and it works. But the
floor is the KV cache plus resident attention, the sidecar does not reduce it, and the sidecar only
helps at all in a non-default mode that the docs do not point at.


---

### F8 — WITHDRAWN as a bug: the KV-routing difference does not reproduce on real checkpoints

| | |
| :--- | :--- |
| **Status** | **Not a defect.** Re-measured on real checkpoints; the earlier finding was an artefact |
| **Verified** | Yes — real `Tiny-Moe.Q4_K_M`, `sha256 c70f8bce32ee5fba…` |

An earlier revision of this section reported that `--kv` changed the MoE route digest, and that
`--kv fp16` did so while leaving the decoded text byte-identical. That was **measured on synthetic
`moksha-genmodel` fixtures with random weights**, where expert logits sit close enough to the top-k
boundary that any small perturbation reorders them.

On the real checkpoint, all five KV modes leave the routing digest unchanged:

| `--kv` | route digest vs default | text vs default |
| :--- | :--- | :--- |
| `fp16` | identical | identical |
| `roto4` | identical | identical (this is the default) |
| `roto3` | identical | identical |
| `turbo4` | identical | identical |
| `turbo3` | identical | identical |
| `turbo3 --kv-top-m 16` | identical | identical |

The same holds for `--ard off|exact|cert|gate|ucb`, all identical to the default — which also
retracts the "`gate` and `ucb` change the routing" claim in §1.F6 as far as *routing* is concerned.
F6's finding stands for the **output**, where it was originally measured; what does not survive is
the inference that a changed digest accompanies it.

**The lesson is about fixture choice, not about the harness.** Synthetic fixtures with random weights
are excellent for shape, loader and determinism checks, and misleading for anything that depends on
the top-k boundary — which is most of what a MoE does. A finding measured only on a random-weight
fixture is a hypothesis, and this section said so at the time; that caveat turned out to be the whole
story.

### H2 — FIXED: the real-model matrix passed on inputs that were not there

Harness defect, found while auditing the scripts for the class of error that lets a failed run look
like a successful one. It is the reason `21/21` is withdrawn above.

Three defects compounded:

| # | Defect |
| --- | --- |
| 1 | The capture was `moksha … 2>&1 \| sed`, so the pipeline reported `sed`'s status: **a run that failed with rc=1 entered the comparison as if it had decoded** |
| 2 | Both streams were merged and split on the telemetry banner, so the CLI's own `Failed to open …` text landed in the **decoded-text** slot |
| 3 | Two identical error messages therefore compared **equal** — and an absent file was no different from a present one |

**Reproduced before the fix** — one 200 KB file of random bytes in `/tmp/models`, nothing else:

```
PASS Tiny-LLM.Q4_K_M: RESIDENT == PAGED_ASYNC (byte-identical text)
PASS Tiny-LLM.Q6_K: RESIDENT == PAGED_ASYNC (byte-identical text)   <- file does not exist
PASS Copy of tinyllama-...-Q3_K_M: ...                              <- file does not exist
RESULT: 5 passed, 2 failed, 4 skipped
```

Five passes, of which **four describe files that were never opened.** The script's own exit code was
`1` throughout — the summary was wrong, not the status.

**Fixed, and re-attacked.** The corrected script separates the streams, keeps the status, requires
the telemetry banner as proof a decode happened, treats an absent checkpoint as `MISSING` rather
than a comparison, and requires the route digest to be a **real hash** (`[0-9a-f]{16,}`) so that two
`none (no routed experts)` placeholders cannot match each other. It also adds a fourth outcome,
`UNVERIFIED`, for checks that ran but could not be exercised — see (b) below.

After the fix, the same input gives `0 passed, 1 failed, 1 skipped, 6 missing`.

**(a) Two checks that could not fail, now graded honestly.**
* *Dense sidecar*: byte-identical output with `Plane-0 reads=0` means the sidecar was attached and
  never consulted — parity held because the feature did nothing. Reported `UNVERIFIED`, not `PASS`.
  Reproduced: both dense fixtures report `Plane-0 reads=0` at `--bp-tail-thresh 0.25`.
* *Expert policy*: on a checkpoint whose working set fits the cache the cold-I/O reduction is not
  measurable. Demanding a reduction would fail correct behaviour; the script now says the number is
  below the resolution floor instead of claiming a regression or a win.

**(b) What was decisive, and is a keeper.** Switching the MoE sidecar check from text to digest
found a real difference that text parity had hidden (F8). A comparison of the wrong quantity passes
the wrong things for a long time without complaining.

---

### H3 — CLOSED: the sidecar's streaming path, and the two reasons it looked untestable

| | |
| :--- | :--- |
| **Status** | **Closed.** Exact mode verified byte-identical *and* live; cold tail exercised |
| **Verified** | Yes — real and synthetic dense checkpoints, thresholds 0.25 and 1.0 |

This section previously said the dense sidecar "needs a checkpoint with a larger working set". That
was wrong twice over, and both reasons are worth keeping.

#### Reason 1 — the threshold never reached the activation point

`DensePingPongStore::init` enables plane-0 streaming only when the threshold is **≥ 1.0**
(`dense_pingpong_store.cpp`: `bp_plane0_mode_ = (bitplane_tail_threshold >= 1.0f)`). The matrix's
ladder was `0.25 0.5 0.9` — so on **every** checkpoint it could only ever report `Plane-0 reads 0`,
and I read that as "the model is too small". The argument was too small, not the model. The ladder
now includes `1.0`, and the dense path fires on the same fixtures.

#### Reason 2 — the counter was the wrong evidence for exact mode

`Plane-0 reads` counts the cold-tail path only. In **exact** mode (no `--bp-tail-thresh`) it is `0`
by design even when the sidecar is fully consumed, so requiring `reads > 0` made that check
permanently unsatisfiable — it could never pass, and therefore never had teeth.

What *is* provable in exact mode is a **negative control**: the sidecar is validated at open
(header, model hash, quant hash, payload SHA-256), so a copy with **one byte flipped** must be
refused. A sidecar that was never read would accept the corrupted file just as readily.

#### Measured

| Model | Exact mode | 1-byte corruption | Cold tail (thresh 1.0) |
| :--- | :--- | :--- | :--- |
| `Tiny-LLM.Q4_K_M` (vocab 32000, d_model 192) | identical, `reads 0` | **refused, rc=1** | `reads 0` — FFN too small |
| `dense-large` (24 layers, d_model 1024) | identical, `reads 0` | **refused, rc=1** | **`reads 253`**, text differs (lossy, Gate Q) |
| `Tiny-Moe.Q4_K_M` | identical | **refused, rc=1** | `reads 253` at thresh 1.0 |

The 12 MiB real checkpoints exercise exact mode but not the cold tail; a model whose dense FFN is
large relative to the arena (`moksha-genmodel dense-large`, 173 MB) exercises both. **No larger
download was needed** — the blocker was the argument and the evidence, not the checkpoint.

The `253` figure is stable across real and synthetic models because it is a property of the
workload (20 tokens through 24 streamed layers), not of the file.

---

### H4 — two real checkpoints from Drive do not open: both refusals correct, one message was not

| | |
| :--- | :--- |
| **Status** | **Diagnosed.** No engine capability added; the diagnostic was fixed |
| **Files** | `Bitnet-SmolLM-135M-Q3_K_M.gguf` (46.6 MB), `Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf` (58.6 MB) |

Both were reported last round as "won't open". Both still do not open, and neither should —
but the two fail for **opposite reasons**, and one of them was reporting the wrong thing.

#### Bitnet-SmolLM-135M — the refusal is correct; the file is not usable

`general.architecture` is `llama` and the file has **five tensors per block**:
`attn_{q,k,v,output}`, `ffn_{gate,up,down,norm}`. There is **no `attn_norm.weight` on any of the
six layers** — confirmed against a second, independent GGUF parser — so the residual stream would
enter attention un-normalised.

This is not a header omission. Byte accounting is exact: `file = data_offset + Σ tensor bytes`,
`0` unaccounted bytes in a 46.6 MB file. Six missing 768-float norms would be 18,432 B of payload;
there is nowhere for them to hide. The shape is also not SmolLM2 as this engine models it
(`smollm2` preset uses `attn_norm`), and its `rope.dimension_count = 128` is not
`head_dim = 768/6 = 128` by accident but the file still has no layer norm — so this is a
conversion of a DiT-style or non-standard source, not a SmolLM2 checkpoint.

**No fix is attempted, and none should be.** Fabricating a norm would make a broken file answer
confidently — precisely the failure `kLayerContracts` exists to prevent (§ the Falcon-H1 comment in
`arch_registry.cpp`). Re-quantising from a known-good `HuggingFaceTB/SmolLM2-135M` source would be
the only legitimate route, and that is a new download, not a code change.

#### Falcon-H1-Tiny-Coder-90M — correct refusal, and it was indistinguishable from a corrupt file

Architecture `falcon-h1` is not registered, so the loader refuses at the family `else` branch. That
is right: this engine's `LayerAttnKind` gives each layer **one** attention kind, while Falcon-H1 is a
**parallel** hybrid — **24/24 layers carry both `attn_q/attn_output/attn_norm` *and*
`ssm_in/ssm_out/ssm_a`**. The attention and the recurrence run side by side in the same layer.

Running it needs more than a name in the family chain:
1. the layer must execute attention **and** SSM and combine them, which no current `LayerAttnKind` expresses;
2. its SSM block does not match `kSsmRequires` — it has `ssm_d` + `ssm_dt.bias` and **no**
   `ssm_alpha.weight`, **no** `ssm_norm.weight`;
3. `head_dim` comes from explicit `attention.key_length = 64`, not `d_model / n_heads`;
4. 256K context with `rope.freq_base ≈ 1e11` is untested territory here.

That is a new architecture, not a bug fix, and asserting it without executing the SSM path is
exactly the silent-wrong-answer case the registry comment documents.

**What was fixed instead:** the refusal said `Unsupported GGUF architecture` and nothing else —
identical to the message a truncated download produces. Two refusals now name the architecture:

```
Bitnet:    architecture 'llama': layer 0: attention present without attn_norm.weight
           (missing blk.0.attn_norm.weight)
Falcon-H1: architecture 'falcon-h1' is not implemented by this engine
           (no tensor contract applies: the file's layout was never reached)
```

Second sentence is deliberate: it distinguishes *"we do not implement this"* from *"the file is
damaged"*, which are different actions for the reader.

Gate **AD13** asserts both, and is mutation-proved: reverting the two format strings makes exactly
the two new checks fail (`66 checks, 2 failed`, rc=1); restoring returns rc=0.

**Not done, and not claimed:** Falcon-H1 was **not** made to run. This section records a
diagnosis and a diagnostic-quality fix, not a capability.

---

### H5 — Falcon-H1: the file was valid, Moksha had no Mamba-2 path

| | |
| :--- | :--- |
| **Status** | **Partially delivered.** Architecture runs; output does NOT yet match the reference |
| **Verified by** | upstream llama.cpp built from source in this sandbox, same file |
| **Model** | `Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf` (58.6 MB, 24 layers, d_model 512) |

H4 said this file was "refused correctly" and that running it "needs a new architecture, not a bug
fix". The second half was right; the first was **wrong**. Upstream llama.cpp loads this exact file and
answers *"The capital of France is Paris."* The file is fine. **Moksha was the limitation.**

#### What the reference implementation actually does

Falcon-H1 is a **parallel** hybrid. Read from `src/models/falcon-h1.cpp` and verified against the
tensor list — all 24 of 24 layers carry both:

```
attn_out = attention(attn_norm(x), wo)
ssm_out  = ssm_out_w @ mamba2(attn_norm(x))    <- SAME norm, separate branch
cur      = attn_out + ssm_out
x        = x + cur
```

Moksha's `LayerAttnKind` has one kind per layer, and its recurrent path is a **Gated DeltaNet
delta rule** (`S ← αS + βk(v − Sᵀk)`). Mamba-2 is a different recurrence
(`S ← exp(softplus(dt)·A)·S + dt·x⊗B`, read-out `y = ⟨S,C⟩ + D·x`). They agree on nothing but the
shape of `S`, so the GDN kernels could not stand in.

#### What was built

- `LayerAttnKind::ATTN_AND_MAMBA2` + `LayerSpec::has_mamba2`, and `ArchFamily::FALCON_H1`
- separate `mamba2_*` geometry, kept apart from the GDN fields (the key names collide; `ssm_dt_rank`
  means a scan-head count here and a V-head count there — reusing the GDN accessors would silently
  reinterpret them)
- `KvCache::mamba2_step()`: fused `ssm_in` split into `z | x | B | C | dt`, causal depthwise conv,
  SiLU, selective scan, `D` skip, GLU against `z`, optional grouped RMS norm
- binding of `ssm_in / ssm_conv1d / ssm_dt / ssm_a / ssm_d / ssm_norm / ssm_out` **in addition to**
  the attention tensors, not instead of them
- the forward pass sums the two branches in hidden space, after both projections

#### Bugs found and fixed while doing it (each observable)

| Symptom | Cause |
| :--- | :--- |
| `NaN` from the first step | `conv_dim` wrongly included the `z` slice, so the conv read past the projection |
| `NaN` again | SiLU belongs **after** the conv and **before** splitting B/C; it was missing |
| degenerate loop, logits −1300 | SSM branch added into `attn_out_` (pre-`wo`) and projected through a `wo` of the wrong width |
| time-reversed recurrence | conv taps: upstream's window runs **oldest first**, so weight index 0 multiplies the *oldest* sample |
| gate shape wrong | it is `silu(z) * y` (silu on the **z** side), not `silu(y) * z` |
| RoPE convention wrong | Falcon-H1 is **NEOX** (`rope_neox = true`), not normal |
| 512-float slot for a 768-wide write | `m2_out_` sized to `d_model`, but `ssm_out` maps `d_inner → d_model` |

#### Gate AK — zero-centered RMSNorm (Qwen3.8-Next)

`tests/test_gateAK_zero_centered_rmsnorm.cpp`, **11 checks, rc=0**. Qwen3.8-Next stores
RMSNorm weights as a residual, so the gain is `1 + w`, not `w` (arXiv:2608.30320
Sec. 2.1.1). Feeding a `1 + w` checkpoint through plain-w RMSNorm does not crash and does
not produce garbage — it produces a plausible wrong model, the same class as the
Falcon-H1 `attn_norm` gain.

- **AK1** the zc kernel matches an independently written `(1 + w)` reference exactly, and
  `w = 0` is a unit gain under zc versus an annihilation under plain.
- **AK2** the two kernels **differ** on a residual weight — if they agree the flag is
  decorative, which is the whole failure this gate exists for.
- **AK3** every dispatch table fills `rmsnorm_zc`; it is null by default so a forgotten
  fill is a refusal rather than a silent downgrade.
- **AK5** scalar and SIMD zc agree. A NEON/AVX2 twin that dropped the `+1` passes a
  scalar-only test and fails here — verified by breaking the AVX2 twin.
- **AK4** the flag is set for `qwen3_8_flash` and **clear for `qwen3`**, both directions.

#### Gate AL — the Qwen family coverage contract

`tests/test_gateAL_qwen_family.cpp`, **73 checks, rc=0**. All sixteen accepted Qwen arch
strings are loaded, planned and opened: `qwen`, `qwen2`, `qwen2moe`, `qwen2vl`, `qwen3`,
`qwen3moe`, `qwen3vl`, `qwen3vlmoe`, `qwen3next`, `qwen35`, `qwen3_5`, `qwen35moe`,
`qwen3_5_moe`, `qwen3_8_flash`, `qwen38flash`, `qwen3_8`. **`qwen2` and `qwen2moe` had
zero coverage before AL; `qwen`, `qwen2vl`, `qwen3vl` and `qwen3vlmoe` were refused
outright until v1.11 although all four are real tags in llama.cpp's `llama-arch.cpp`.**

AL4 addresses the one arch whose layout is genuinely different. `qwen` (v1) ships ONE
input projection, `blk.N.attn_qkv.weight` with `[q | k | v]` stacked on rows, plus a
single `attn_qkv.bias` for the same three bands. The binder slices it into three row views
and three F32 bias bands at load, so the forward pass is untouched. AL4 writes the same
weights in both layouts and requires **identical logits**; AL5 requires a fused tensor
whose rows are not `[q|k|v]` at the declared geometry to be refused, naming the tensor and
both counts. Mutation evidence: splitting k and v at swapped offsets gives `max |d| =
2.844`; leaving the `k` bias braided instead of unstacked gives `max |d| = 0.0364`. Both
were applied and reverted.

AL also pins that `ArchFamily` is a label, not dispatch: 21 members, 20 assignments, and
`grep '\.family\|->family'` outside `arch_registry.cpp` returns nothing. Behaviour comes
from the flags beside each assignment, and AL2 asserts against those. See
`docs/QWEN_SUPPORT.md` for the full status and the stated gaps.

#### Gate AM — the tensor layouts that current Qwen checkpoints ship in

`tests/test_gateAM_qwen_fused_layout.cpp`, **27 checks, rc=0**.

Gate AL loads arch strings and could not have caught the thing that matters: it
builds its own fixtures in the layout this engine already understood. Two facts about
published files were represented nowhere in the suite.

1. Current converters stack same-input projections on **rows**:
   `attn_qkv_gate = [attn_qkv | attn_gate]`, `ssm_beta_alpha = [ssm_beta | ssm_alpha]`
   (and Qwen3-Next's `attn_qkvz`, group-interleaved `ssm_ba`). Files converted before
   that change keep the split names, so both layouts are in circulation.
2. Files that inline the NextN/MTP head declare `block_count = N + 1` with
   `nextn_predict_layers = 1`, so the last declared block is not a decoder layer.

| check | property |
|---|---|
| AM2 | the fused names are **discovered** at parse, per file |
| AM3 | both layouts classify the same layers as GDN (a fused file used to read as all-attention) |
| AM4 | the split point is derived (256) and the remainder is exactly the gate width (384 total) |
| AM5 | **same weights in both layouts produce bit-identical logits** — the assertion, not "it opens" |
| AM6 | `block_count = 5` + `nextn = 1` exposes 4 decoder layers, and still runs |
| AM7 | `qwen35` — the string real Qwen3.8-27B files declare — takes the zero-centered path |
| AM8 | `moksha.zero_centered_rmsnorm` overrides the arch default both ways; absent ≠ 0 |

AM5 and AM4 were proved able to fail by mutation: swapping the `ssm_beta_alpha` halves
gives max \|d\| = 5.21 and a different argmax; moving the split off by one row fails the
split-point check and then refuses to open.

The work also exposed a **pre-existing false refusal**: `binding_spec.cpp` demanded
attention geometry for `attn_q`/`attn_k`/`attn_v` on GDN layers, where the forward pass
reads delta-rule geometry — so any split-name GDN file declaring its `ssm.*` metadata
failed validation. No fixture declared `ssm.*`, so both sides defaulted to attention widths
and agreed. The fixture flag `gdn_real_geometry` makes that case representable; it is
opt-in precisely so the other 40 gates' fixtures stay byte-identical (an earlier
unconditional version silently rewrote them and broke AF, G, H and J).

#### Gate S7 — sparse attention is refused, not approximated

`deepseek32` is DeepSeek-V3.2-Exp and `deepseek41` is V4.1. Both are MLA + MoE whose
attention is **sparse by construction**: a lightning indexer
(`blk.N.indexer_proj` / `indexer_attn_k` / `indexer_attn_q_b` / `indexer_k_norm`) scores
every past position and only the top-k are attended to.

Neither tag had a case in the registry, so both matched the `deepseek2` **prefix** and ran
as an ordinary MLA model — every indexer tensor bound into the arena and read by nothing,
full attention over a checkpoint trained to run top-k attention, no warning. That is a
different function, not a slower one. Gate AN names the tensors; for a *known* wrong
computation a warning is the wrong instrument, so both tags now refuse with the mechanism
in the message.

S7 patches `general.architecture` in a good fixture to each tag in turn (length-preserving
header rewrite) and requires `MOKSHA_ERR_UNSUPPORTED_ARCH` **and** the word `indexer` in the
refusal. Mutation-tested one tag at a time: dropping `deepseek41` from the branch fails
only the `deepseek41` check; dropping `deepseek32` fails only the `deepseek32` one. Both
reverted.

#### Gate AN — a file that loads is not a file that was fully read

`tests/test_gateAN_tensor_accounting.cpp`, **24 checks, rc=0**.

Every other loader gate asks whether the engine REFUSES what it cannot run. This one asks
the opposite question, and it is the one with no error path to hang a test on: does the
engine SAY when it ran something incomplete? A checkpoint carrying a tensor no code reads
opens cleanly, satisfies every requirement check — those check the names the binder knows —
prefills, and produces a different model.

The case that motivated it is in the architecture registry. `deepseek32` matched the
DeepSeek V2/V3 family by prefix, so its sparse-attention indexer tensors were bound into
the arena and never read. Fixing that one tag would fix one architecture; the audit fixes
the class.

| check | property |
|---|---|
| AN1 | **control** — a complete fixture reports nothing. Asserted first, because a warning on a correct file makes every assertion below worthless |
| AN2 | an extra tensor nothing knows about is named, with the size on its own line |
| AN3 | the file still **loads and prefills** — the audit reports, it does not refuse |
| AN4 | the tensors that *were* read are not named (no false positives) |
| AN5 | a converter rename is reported: `output.weight` → `output_proj.weight`, same bytes. Nothing in the contract requires `output.weight` (tied models legitimately have none), so the file opens and the head silently becomes the embedding |
| AN6 | a complete MoE file reports **nothing** — expert stacks are read by byte range through `ExpertIndex`, never by name |
| AN7 | a head that loads is not reported; a block past the decoder stack is reported once, as a block |

**How it works, and why not the obvious way.** The audit does not carry a list of tensor
names to compare against the file. Such a list is a second parser: it drifts from the
binder the moment a spelling changes and must be updated per architecture — which is
exactly the maintenance that produced the silent case. Instead `GgufReader::find_tensor()`
records, per tensor, that its name was **asked for** (one byte, allocated with the rest of
the index, no post-open allocation), and the audit reports the tensors nobody asked about.
The answer comes from the loader's own behaviour, so it cannot disagree with the loader and
needs no per-architecture knowledge.

**Mutation evidence, each applied and reverted.**
1. audit returns 0 without writing → AN2 ×3, AN5, AN7 ×2 fail (6 checks).
2. audit call moved back above `ExpertIndex::init()` → **AN6 fails on a healthy file**: every
   expert tensor in every MoE checkpoint is reported as unread. This is why the call sits
   after the expert-index stage, and why AN6 is a control rather than a nicety.
3. size dropped from the per-tensor line (total kept) → AN2 fails. The first version of that
   check looked for `MiB` anywhere in the message and **survived the mutation**, because the
   total still had one — a check that cannot fail is not a check.

**What it cannot prove:** that a reported tensor *matters*. An extra norm and a
sparse-attention indexer produce the same warning. Distinguishing them needs per-architecture
knowledge, which is the thing this mechanism deliberately does not have.

#### Gate AJ — the memory plan must be honest about itself

`tests/test_gateAJ_plan_honesty.cpp`, **22 checks, rc=0**. Added after one afternoon of
measuring found five defects that were all the same defect: the plan said something the
allocator did not do.

| check | property | proved able to fail by |
|---|---|---|
| AJ1 | `AUTO` and explicit `RESIDENT` produce the same plan (same resolved regime) | restoring the `mapped_base != nullptr` test → 2 checks red |
| AJ2 | a budget reported as `fits` never refuses to open | making `fits` ignore the budget → 1 red |
| AJ3 | a budget shortfall never blames the checkpoint | removing the arena-oom branch → `Missing attn_output/ssm_out on layer 2` |
| AJ4 | streaming weights imply the plan reports `PAGED_ASYNC` | (no fix yet; pins the regime switch) |
| AJ5 | the published terms add up (`floor == KV + scratch`) | — |

The headline fix: `plan_arena` decided whether weights were mapped from
`gguf.file().mapped_base != nullptr`, which under the default `MOKSHA_IO_AUTO` is always
null because the file is opened unmapped so the regime can be resolved first. The planner
therefore budgeted a full in-arena copy of every weight tensor while `open()` mapped the
file: **103.88 MiB resident planned vs 32.00 MiB delivered**, and the pessimistic plan was
the default. Reports and refusals were corrected with it; **peak RSS did not change**
(85 MiB at ctx 4096 before and after) because the arena is mapped lazily. Full write-up and
the two rounds of this analysis that were themselves wrong:
`docs/MEMORY_ANALYSIS_10ROUNDS.md` (Addendum).

**AJ3's first version was wrong and passed with the bug present** — it probed a single
budget under the hard floor, which always hits Gate F0, whose message was already good. It
now sweeps the band between the floor and the requirement and requires a refusal there.

#### Gate AI — the scan is bit-exact

`tests/test_gateAI_mamba2.cpp`, **17 checks, rc=0**, against a reference written independently from
the algebra: **worst |diff| = 0.00e+00 over six steps.** Ordering, the GLU side, conv tap order and
statefulness are each asserted separately. Dense output is unchanged (same hash before/after on
`Tiny-LLM.Q4_K_M`).

#### NOT verified — and this is the honest state

The model now opens, runs all 24 layers through both branches, and produces fluent text, but the text
is **not** the reference's:

| | Prompt: "The capital of France is" |
| :--- | :--- |
| llama.cpp | ` Paris. The French government has been working with the French` |
| Moksha | ` the capital of the city of the United States.` |

Logit correlation with upstream is **0.65**, with overlapping top candidates (537 marks *Paris* in
both) and `rank(upstream argmax) = 1`. That is a systematic perturbation, not garbage — but it is
**not correct**, and it must not be reported as support for the architecture.

Two suspects remain, neither tested: `ssm_in` on Moskha is bound as a `TensorBinding` whose row
geometry was never checked against `proj = 2·d_inner + 2·n_group·d_state + n_head = 1664` (upstream
`TODO expand`s fused projections in places), and the SSM half reads its input from `h_norm_`, which a
later `prepare_act_for_weights()` call could have overwritten. Also possible: the attention half
itself is subtly off on this model for a reason predating this work.

**No capability claim is made.** Falcon-H1 needs a real bisection against upstream (compare one
layer's `attn_out` and `ssm_out` in isolation) before it can be called supported.

---

### H6 — Bitnet-SmolLM-135M: loads and matches upstream token-for-token

| | |
| :--- | :--- |
| **Status** | **Runs.** Pre-attention gain reconstructed; both files verified against upstream |
| **Evidence** | Two quantisations, byte-identical to the publisher, matched against a repaired-GGUF oracle |
| **Corrects** | H6 previously recorded this as an unfixable checkpoint defect. That was wrong |

#### The files are the publisher's

| | size | sha256 | matches HF |
| :--- | ---: | :--- | :--- |
| `Q3_K_M` | 46,639,392 | `00f66ea6…b6c3298` | yes |
| `Q8_0` | 71,983,392 | `31c3315f…93cd13a` | yes |

Both byte-identical to `mradermacher/Bitnet-SmolLM-135M-GGUF`. (An earlier 46,639,104-byte
Q3_K_M copy was 288 bytes short of the published size and hashed differently — a damaged
download, unrelated to the defect below.)

#### What was actually wrong

The checkpoint has **no `attn_norm.weight` on any of its six layers**. `gguf-py` sees 50
tensors; `attn_norm anywhere: NONE`. Upstream llama.cpp refuses the same file with the same
tensor name at 70 ms.

The key question was whether that gain was *lost* or *never existed*, and the parameter
count answers it. The base checkpoint `ighoshsubho/Bitnet-SmolLM-135M` declares
**66,065,664** parameters:

```
embeddings (49152 x 768, tied)      37,748,736
6 x (q,k,v,o at 768^2 + gate,up,down at 768x1024)   28,311,552
subtotal without any norms          66,060,288
declared total                      66,065,664
difference                               5,376  =  7 x 768  EXACTLY
```

Seven 768-wide vectors — the six `ffn_norm` plus `output_norm`. **Thirteen would be needed**
if a pre-attention gain existed on every layer. There is no room for one, so none was ever
trained. Measured in the published file, `ffn_norm` sits at mean **1.0006** (std 0.0075) —
essentially its initialisation — while `output_norm`, which does real work, is at **1.24**.
The layer gains never meaningfully moved.

#### The fix

`attn_norm` is no longer required. When absent, a constant **1.0** gain is allocated and
used. For RMSNorm that is not an approximation — the layer computes `x/rms(x) * 1`, exactly
what the kernel already does — so there is no separate code path and no numerical
special-casing. The substitution is always reported:

```
layer 0: no attn_norm.weight; pre-attention gain reconstructed as 1.0
         (the file's declared parameter count leaves no room for a trained one)
```

The softening is **scoped**, not a blanket: `attn_output.weight` is still required, and
every other contract row is unchanged.

#### Verification

Upstream refuses the published files, so a **repaired oracle** was built (`gguf-py`, adds
six literal 1.0 tensors, nothing else touched). llama.cpp then runs it natively, which gives
an independent reference that is executing real tensors rather than my reconstruction:

| prompt `"The capital of France is"` | upstream (repaired oracle) | Moksha (published file) |
| :--- | :--- | :--- |
| Q3_K_M | `a major state of the United States, including the United States` | **identical** |
| Q8_0 | `a major state-based policy policy that is a major state` | **identical** |

Both match token-for-token at `--temp 0`.

#### A second bug this uncovered: `add_bos_token` was ignored

Nothing read `<tokenizer.ggml.add_bos_token>`, and the CLI passed `true` unconditionally.
This file declares **false**, and its `bos_token_id` is 1 = `<|im_start|>` — a *chat*
marker. Moksha was opening a raw completion prompt with a conversational turn the model was
never asked for, and that alone changed the output from
`a major state of the United States…` to unrelated text. The key is now parsed into
`ModelHParams::add_bos_token`, exposed as `moksha_add_bos_token()`, and honoured by the CLI.

#### Gates

Gate **AD15** (reconstruction is loud, and scoped — absent `attn_output` still refused) and
**AD16** (`add_bos_token` honoured both ways). Gate S2 rewritten: it previously asserted the
refusal, i.e. it encoded the belief this section corrects. Gate AD: 85 checks,
mutation-proved.

---

### H7 — Falcon-H1 correctness: the tensor-diff instrument (and what it found)

| | |
| :--- | :--- |
| **Status** | **Instrument landed. Root cause narrowed to layer 0, not yet fixed** |
| **Supersedes** | The "correlate the logits" method used in H5 and in the deep dive |

Two rounds of H5 debugging compared *logits*: Pearson correlation 0.6518, argmax rank,
single-logit deltas. None of those localise a fault. What was missing was the first tensor at
which the two implementations stop agreeing. This adds that.

#### The instrument

- `MOKSHA_TRACE_LAYER=<path>` makes the engine dump per-layer tensor summaries from the layer
  walk (`src/vm/layer_trace.cpp`). Zero cost when unset — one pointer test per hook.
- The reference dumps the same summaries from llama.cpp's own graph via `cb_eval`, which
  reaches **every** intermediate node (1,495 tensors for this model).
- `scripts/trace_compare.py` classifies each difference as `MATCH`, `PERMUTED`,
  `SAME NORM` or `DIFFERENT`. The classification matters: "max|diff| = 0.47" cannot tell a
  wrong norm scale from a rotated head layout, and guessing between them is what costs rounds.
- It dumps **one position** — the newest token of the first prefill. Earlier prompt tokens go
  down the batched path, whose arithmetic differs in shape from a reference's single pass.

#### Two harness bugs it immediately exposed in *itself*

Both worth recording, because both produced confident-looking wrong answers first:

1. **Column convention.** llama.cpp's per-head tensors are `[head_dim, n_head]`, so their last
   column is the last *head*; per-token tensors are `[d_model, n_tok]`, where it is the last
   *token*. Reading both as tokens compared head 7 against head 0 and made a working rotation
   look broken. Now discriminated by second-axis width and recorded in the dump.
2. **Batched-path coverage.** The decode walk and the prompt's last token take different code
   paths. Hooks placed only in the decode walk produced an empty trace, twice.

#### What it established

The divergence begins at **layer 0** and exists *before* RoPE:

| layer 0 tensor | llama.cpp l2 | Moksha l2 | verdict |
| :--- | ---: | ---: | :--- |
| `attn_norm` (normed input) | 22.6271 (RMS 1.000000) | 14.8572 (RMS 0.6566) | **DIFFERENT** |
| `Qcur` pre-RoPE | 5.968 | 2.596 | DIFFERENT |
| `Kcur` pre-RoPE | 317.0 | 378.6 | DIFFERENT |
| `Vcur` post-RoPE | 9.812 | 9.841 | SAME NORM, different values |

Every normed tensor in llama.cpp's graph measures **RMS 1.000000**; the file's own
`blk.0.attn_norm.weight` measures RMS **0.6387**. That 0.64 is what Moksha applies and what
llama.cpp appears not to.

#### The ablation, and why the obvious fix is WRONG

Patching `blk.0.attn_norm.weight` to a constant **2.0** left llama.cpp's `attn_norm-0` node
**bit-identical** (`l2 = 22.62708912` both runs, identical min/max). The tensor appears inert.

So binding a unit gain in its place was the obvious move. **It was tried, and it made the
output strictly worse** — from plausible-but-wrong text to token salad. It has been reverted.

That contradiction is unresolved, and the honest reading is that the ablation and the source
disagree with each other:

- `src/llama-graph.cpp:2047` multiplies by `mw` whenever it is non-NULL, and the Falcon-H1
  graph passes `model.layers[il].attn_norm`, which **is** created with
  `TENSOR_NOT_REQUIRED` absent — i.e. required. By that reading the weight *is* applied.
- The ablation says its value has no effect.

Possible explanations, none yet tested: the patched tensor is not the one the graph binds; the
dump reads a node the multiply does not feed; or the two runs coincidentally agree because the
weight enters somewhere that cancels. **This is the next experiment**: dump
`layer.attn_norm`'s *data pointer and content* from inside the reference build, and confirm
whether the 2.0 survived loading, rather than inferring it from a node downstream.

#### Why this is progress rather than another swing

The search space is a single tensor at a single layer, with a reproducible diff and a
classifier. It is no longer 24 layers, 168 tensors and a correlation coefficient. And the
instrument is permanent: any future architecture mismatch gets the same treatment in one run
instead of two rounds.

---

## 2. Unverified — code exists, has never executed

These are not bugs. They are **unproven**, and no document in this repo may claim them as measured.

| # | Item | Blocker |
| :--- | :--- | :--- |
| U1 | `vkCmdDispatch` device branch (`execute_expert_moe` GPU half) | Needs real Vulkan UMA hardware |
| U2 | GPU mirror descriptor binding (§3.2) | Needs hardware to validate |
| U3 | `maxStorageBufferRange` query (`§3.2`) — currently a hardcoded 128 MiB spec **floor** | Needs an adapter |
| U4 | Device-vs-CPU accuracy table | Needs hardware |
| U5 | COPE crossover `N*` — currently an **inherited guess**, never measured | Needs hardware |
| U6 | Ternary `PTQ1_0` on a real checkpoint | Decoded by `Gate A`/`Gate E` against the FP64 oracle only; no real ternary checkpoint fits the 100 MiB transfer cap |
| U7 | `TQ1_0` / `TQ2_0` / `Q1_0` / `Q2_0` on real checkpoints | Same as U6 |
| U8 | macOS / Apple Silicon | **No macOS CI job exists.** See D2 |

`VulkanExpertAffinity::device_ready()` is hardcoded `false`, `init()` returns `false` without
`approx_allowed`, the engine never instantiates the class, and `--vulkan-experts` is **not a CLI
flag**. The feature is inert by construction; that is intentional and must not be "fixed" without
hardware to verify it on.

---

## 3. Not implemented

| # | Item | Notes |
| :--- | :--- | :--- |
| N1 | `--vulkan-experts <K>` / `--vulkan-experts-approx` CLI flags | Research table describes them; they do not exist (§4.4, TODO §3.5) |
| N2 | `moksha_stats_t`: `vk_expert_dispatches` / `vk_expert_fallbacks` | Verified absent from the public header |
| N3 | `--plan` printing `mirror_bytes` from `plan_mirror_bytes()` | Verified absent from `--plan` output |
| N4 | **RankServe** — rank-aware CPU/GPU MoE scheduling | No GPU path to schedule on |
| N5 | 8 scoped-out papers | `USER_GUIDE.md` §22 — GSQ, DASH, batched GPU SVD, PRISM, OPTIMA, Gauss-Seidel AMG, Attention Latent Feedback, GDN state compression |
| N6 | External `sha256sum` verification of the route digest | `Gate J5b` proves `moksha_route_digest == SHA-256(trace)` internally, but the CLI exposes only `--telemetry`; there is no trace-export flag, so a user **cannot** reproduce the digest with `sha256sum` as the docs imply |

---

## 4. Documentation defects (each verified against the code)

| # | Defect | Evidence |
| :--- | :--- | :--- |
| D1 | `USER_GUIDE.md` §22 research table has **6 duplicated rows** (GSQ, DASH, batched GPU SVD, PRISM, OPTIMA, Gauss-Seidel/CG each appear twice) | `uniq -c` on the table body |
| D2 | Docs claim **5 platforms**; there is no macOS job | `ci.yml` `runs-on:` = ubuntu-24.04 ×3, ubuntu-24.04-arm, windows-latest |
| D3 | §22 says `--vulkan-experts` "selects its device hot set"; the flag does not exist | `--help` |
| D4 | §22 / FlashProve row implies the digest is externally checkable with `sha256sum`; no trace-export flag exists | `--help` |
| D5 | `MERITS_APPROACH_AND_LIMITATIONS.md` §2.2 contains model-by-model **expected throughput** numbers | Contradicts the no-unmeasured-perf-claims rule; see §7 |

These are cheap to fix and worth doing before any external reader sees the tree.

---

## 5. What is actually verified today

Baseline to compare your run against. **42/42 suites, total wall clock ≈ 8.7 s** on a 2-core host.

| Suite | Gate | Time | Key locked-in numbers |
| :--- | :--- | ---: | :--- |
| `test_gate0_tokenizer` | F0 / 0 / M0 | 31 ms | Tokenizer parity, sampler, GGUF refusal, `.moksha.bp` round-trip |
| `test_gateA_kernels` | A | 30 ms | 22 quant formats vs FP64 oracle |
| `test_gateB_determinism` | B | 199 ms | `RESIDENT`/`PAGED_ASYNC`/`TRIMMED` **0-byte parity** |
| `test_gateC_modern_moes` | C | 677 ms | Qwen3.8 Flash GDN, DeepSeek V4 MLA, FLINT, Llama-4 |
| `test_gateD_phase2_tasks` | D | 140 ms | SPIR-V UMA GEMM, bitplane upgrade, 64-bit POPCNT |
| `test_gateE_prism_qwen35` | E | 89 ms | PrismML bands, Hadamard v2, MTP, 260-panel ARD |
| `test_kv_mrr` | KV | 172 ms | **Needle MRR 1.0000**; ROTO4 2.77×, TURBO4 2.95× smaller KV |
| `test_gateF_hardening` | F | 55 ms | ChaCha20-Poly1305 tamper refusal, odd-dim KV |
| `test_gateG_dense_streaming` | G | 554 ms | Ping-pong **0-ULP**, sidecar 0-ULP + Plane-0 55.6% I/O, **G6** raw-copy |
| `test_gateH_elastic_context` | H | **5732 ms** | **KV linear to 1M ctx**; 8B FP16 = 1040.0 MiB @8K; `[H7f]` spec lossless at depth |
| `test_gateI_openai_server` | I | 18 ms | JSON, chat templates, SSE framing, per-request KV isolation |
| `test_gateJ_adaptive_policy` | J | 898 ms | SHA-256 vs 5 NIST vectors; `[J7]` cold **52,752,384 → 36,827,136 B (69.8%)** |
| `test_gateK_vulkan_expert_affinity` | K | 83 ms | K9 mirror bit-identical; **K10** geometry contract; device path never runs |
| `test_gateL_server_batching` | L | — | Server-side batching, per-request KV isolation |
| `test_gateM_batched_moe` | M | — | Batched MoE: one weight load per active expert; 0-byte vs serial |
| `test_gateN_expert_substitution` | N | — | Substitution reported not asserted; 0-byte when twins |
| `test_gateO_policy_liveness` | O | — | Expert policy is live: leases, heat victims, bypass, pins |
| `test_gateP_dualband_wiring` | P | — | Dual-band planner calibration, clamping, 0 heap allocs |
| `test_gateQ_sidecar_planes` | Q | — | Sidecar 4-bit bit-exact; Plane-1 upgrade live; p0-only **lossy** (max \|Δlogit\| 1.474) |
| `test_gateR_dynamic_depth` | R | 1.2 s | Dynamic depth: mode 0 **bit-identical**; gate reachable; a skip still writes KV; prefill never exits. **Measured cost, not a win** — see `USER_GUIDE.md` §25.4 |
| `test_gateAN_tensor_accounting` | AN | 38 ms | **24 checks.** Names every tensor in the file that no code asked for, so a checkpoint this engine only half-reads says so instead of answering anyway. Controls asserted both ways: a complete dense file and a complete MoE file each report **nothing** (a false alarm on a correct checkpoint is the one outcome this channel cannot afford). Mutation-tested three ways — audit disabled (6 checks fail), audit moved above the expert-index stage (AN6 fails on a healthy file), and the per-tensor size dropped while the total kept (AN2 fails) |
| `test_gateAD_loader_strictness` | AD | 180 ms | **75 checks**, plus Gate AG's **14** (1 failing by design). 8 mutations of one good fixture, each refused with an error naming the tensor; the unmutated control opens. Tolerated GDN fallbacks open *with* a warning |
| `test_gateAE_bench_honesty` | AE | 700 ms | **29 checks.** Drives the real `moksha-bench` binary: unknown/misspelled option exits 2, missing value exits 2, `--help` documents what exists, `--regime` restricts the regimes measured, `--repeat 1` refuses to print a fabricated interval |
| `test_gateAF_yardstick` | AF | 1.6 s | **94 checks.** Drives the real `moksha-eval` binary: `--quant-rmse` reproduces all five published weight-RMSE rows through the real encode/decode kernels, two runs are bit-identical (SplitMix64 fixture, not `<random>`), a different seed lands inside the measured envelope, and `--compare` **fails rather than printing a perplexity it did not compute**. AF2 re-reads the numbers from stdout instead of trusting the exit code; AF3 asserts *by construction* that the comparison rejects a wrong value, because a check that cannot be made to fail is not a check. **AF8/AF9** verify the Q8_0 rewriter as an identity (identical metadata, every tensor present, geometry intact, 1-D norms untouched, worst-tensor round-trip 0.374% < 1%) and that a failed rewrite leaves no partial file. **AF10** verifies the BPE trainer: 256 byte tokens, merge rank *r* = id 256+*r*, every merge the exact concatenation of its inputs, real structure learned, deterministic, corpus-dependent, and both refusals. **AF11** checks the measurement end to end: a model against itself must report a delta of exactly 0, perplexity must be plausible for a random-weight fixture (~vocab size), and Q8_0 must cost under 0.05 nats/token. **AF12** is an independent oracle -- re-prefill per position with no KV reuse and require agreement to 1e-4 nats/token. It caught a real off-by-one in the scoring loop that every aggregate check had passed. One more check asserts peak open engine contexts is 1: --compare scores the candidate, closes it, then scores the reference, and the gate measures the high-water mark rather than trusting the ordering. **AF13** covers `--corpus`: the retargeted file must carry byte-identical tensor payloads, all-normal token types, the trained table and merges, and no inherited special ids. Two mutations survived the first version of this gate -- perturbing every tensor payload, and re-emitting the source's own token_type array -- which is why those are now checked on the file rather than inferred. **AF14** requires a size-mismatched vocabulary to be refused. **AF15** covers dequantise-then-requantise: a float fixture is converted to Q4_K, then that *quantised* file is used as the source for a Q8_0 rewrite, which the old code refused outright. The final payload is compared against the original float values and required to sit **inside a band** (relative RMSE between 1e-4 and 0.25) rather than merely below a ceiling -- zero error would mean the values passed through untouched and the test compared a file with itself, which is what the first draft of it did. Observed: 0.0608 over 2 matrices, and the same call reports the transcoder's own worst relative RMS error (0.0004 on a 1.75 bpw source), which is the number that catches a misread block layout directly. **AF16** covers the corpus the yardstick scores: prompts must not share a long prefix, no 40-character window may recur, and `eval_corpus_predictability` must separate a near-constant id sequence (0.98) from a non-repeating one (<0.2) while scoring the real prose under 0.40. It exists because the corpus used to be five sentences repeated to fill the budget, which made top-1 accuracy 0.9528 on a real checkpoint -- the score was measuring copying, and nothing measured the corpus |
| `test_gateAG_binder` | Executable | **14 checks.** The Binder manifest must name every `moksha_config_t` field, every post-open mutator, and explain every knob that is not reachable from both entry points. AG3 reads the struct out of `include/moksha.h` and fails on a field that ships without declaring itself; AG5 reads `tools/moksha-cli.cpp` and `tools/moksha-serve.cpp` and fails on a declared reachability the source does not have. AG7 is a DEBT BUDGET, not an aspiration: sixteen knobs are reachable from the CLI and not the server, that list is written into the check, and a seventeenth fails the build. It was a plain failure first; a permanently-red gate gets turned off within a week, and the finding recurred three times precisely because nothing ever said "no more" Mutation-tested: adding an undeclared field, claiming server reach for a CLI-only knob, and dropping a rationale are each caught by the intended check |
| `test_gateAH_embed_stream` | Executable | **14 checks.** R1: `token_embd` rows are streamed through a fixed ring instead of a whole-table arena copy. AH1 compares **every** streamed row against the resident row with `memcmp` -- not a sample, not a tolerance; AH2 requires a repeated lookup to return the same bytes, which is what catches a slot filled lazily; AH3 cycles more rows than the ring holds, three passes, forward and backward, which is the eviction case; AH4 requires a refused or out-of-range request to return nothing rather than clamping to row 0; AH5 requires a failed file read to return nullptr rather than the stale contents of the slot. Mutation-tested: writing each row into the wrong slot fails 6 of 15 checks and exits 1. **The first mutation tried changed nothing** -- it reordered the tag write but still filled the slot first, so it was not a mutation of the behaviour under test |

**Real-checkpoint results — re-measured.** `main` @ `d09d9ff`, this environment
(2 logical / 1 physical core, §7.1 applies to every timing below and none is a finding).

Checkpoints, downloaded from Google Drive and pinned by size and SHA-256 prefix:

| Checkpoint | Bytes | SHA-256 (16) | Role |
| :--- | ---: | :--- | :--- |
| `Tiny-LLM.Q4_K_M.gguf` | 11 994 368 | `9db93f52244f962b` | dense, Q4_K_M |
| `Tiny-LLM.Q6_K.gguf` | 14 480 384 | `a9a437111792c5ee` | dense, Q6_K (raw-copy sidecar path) |
| `Copy of tinyllama-15M-stories-Q3_K_M.gguf` | 14 028 384 | `58e4a0c44851897f` | dense, Q3_K_M |
| `Tiny-Moe.Q4_K_M.gguf` | 90 008 224 | `c70f8bce32ee5fba` | routed expert, `qwen3moe` |

`MOKSHA_MATRIX_MOE=Tiny-Moe.Q4_K_M ./scripts/real_model_matrix.sh`
→ **19 passed, 0 failed, 0 skipped, 0 missing, 7 unverified**, exit 0.

Verified on real weights:

| Claim | Result |
| :--- | :--- |
| `RESIDENT` == `PAGED_ASYNC`, all 4 checkpoints | byte-identical text, rc 0 |
| route digest unchanged across 5 KV modes | **holds** (`--kv` was a false alarm, §1.F8) |
| route digest unchanged across `--ard off\|exact\|cert\|gate\|ucb` | holds |
| `--kv turbo3 --kv-top-m 16` leaves routing unchanged | holds |
| expert policy reduces cold I/O, routing unchanged | **1077.68 → 793.34 MiB**, 401 → 296 misses, digest identical |
| sidecar exact mode, MoE | attaches, output byte-identical, `Plane-0 reads 0` |
| sidecar cold tail, MoE | exercised at 32 / 200 / 387 plane reads; output differs, as documented |

Sidecar, graded two ways (§1.H3): **exact mode** is byte-identical on all checkpoints and **live** —
a copy with one byte flipped is refused at open, which a sidecar that was never read could not do.
The **cold tail** is exercised at `--bp-tail-thresh 1.0` (the only value that activates it) on
`dense-large`: 253 plane-0 reads, output differs as documented for the lossy path.

No throughput number from this environment is a finding. The single physical core makes wall-clock
comparisons between configurations meaningless, so only direction and byte-identity are reported.

---

## 6. Test methodology — run this on your laptop

### 6.0 Prerequisites

- Linux x86-64 or arm64 (macOS should work but is **untested** — see U8).
- `g++` or `clang++` with C++20, `make`, `git`. **No Python, no CMake, no libraries required.**
- Tiers 1–3 need **no model files and no network.**

```bash
git clone https://github.com/StrangeFrostMax/Moksha.git && cd Moksha
git log --oneline -1          # expect 4fa5882 or later
```

### Tier 0 — What measured it (do this first)

`moksha-bench` prints a provenance block **before any number**, on both the normal and
`--eval-matrix` paths:

```
  ---- provenance (what measured this) ----
      cpu      : Intel(R) Xeon(R) Processor @ 2.60GHz (x86_64)
      os       : unix
      logical  : 2
      compute  : 1 physical (P+E, SMT deduplicated)
      io-cores : 1
      features : avx2 fma3 f16c
      revision : 928932ec5aab
      build    : -O3
      note     : timings on a shared or virtualised host are not comparable to bare metal.
```

A number with no machine attached is not a measurement. Two rules are enforced: **absent is not
zero** (anything undetermined prints `unknown`, never `0`), and **the thing that measured is named**
(cpu from `moksha::detect_cpu_features()`, revision from the build, flags from the build).

`revision` is `unknown (built outside git)` for a tree-less build — it does not guess. The block
above is from a 2-logical-core sandbox: **1 physical core**, which is why every timing from that
environment carries 40–50% noise and none of it is quoted as a result (§7.1).

---

### Tier 1 — Build integrity (~40 s)

```bash
make clean && make -j$(nproc)
```
**Pass:** exit 0, zero warnings. The build uses `-Wall -Wextra -Werror -fno-exceptions -fno-rtti`;
a warning is a build failure, by design.

```bash
# Hardware purity: zero AVX-512 (zmm) and zero AMX instructions.
objdump -d build/libmoksha.a build/bin/moksha \
  | grep -cE 'zmm[0-9]|tdpbssd|tileloadd|tilestored'
```
**Pass:** prints `0`. Anything else means an illegal-instruction path crept in.

### Tier 2 — Gate suite, release (~9 s)

```bash
make check
```
**Pass:** 13 lines containing `ALL GATE`/`PASSED`, and `make check` exits 0.

To see the numbers rather than just the verdict — and to diff them against §5:

```bash
for t in build/bin/test_*; do
  echo "=== $(basename "$t") ==="
  "$t" || echo "!!! FAILED: $t"
done | tee /tmp/gates.txt
```
Then spot-check that the claims still hold:
```bash
grep -E "Needle MRR"                 /tmp/gates.txt   # expect 1.0000
grep -E "\[J7\]|activation-ranked"   /tmp/gates.txt   # expect ~69.8% of baseline
grep -E "\[K10\]"                    /tmp/gates.txt   # expect 3 lines, all accepted/refused correctly
grep -E "\[G6\]"                     /tmp/gates.txt   # expect max_err=0.0e+00
```

### Tier 3 — Sanitizers (~4–5 min; this tier is slow on purpose)

```bash
make check-asan
```
**Pass:** 40/40 and no `AddressSanitizer` / `runtime error` lines.

> **Read this before trusting a clean ASan run.** `StaticArena` is one `pal::vm_alloc`, so ASan
> **cannot** detect overruns inside a sub-allocation. That is precisely how F3 (120 MiB of
> overrun) passed 40/40 under ASan. Bounds correctness is asserted arithmetically in the suites;
> sanitizer-clean is necessary, not sufficient.

### Tier 4 — Real checkpoints (needs models; ~5–10 min)

The sandbox could only receive files under 100 MiB, so these are small models. Any GGUF works.

```bash
mkdir -p models
# Full harness: RESIDENT==PAGED parity, POPCNT KVFetch, .moksha.bp cold tail, roofline
./scripts/run_real_gguf_gates.sh --models-dir models
# or let it fetch one (needs internet):
./scripts/run_real_gguf_gates.sh --download smollm2 --models-dir models
```
**Pass:** `ALL N REAL-GGUF REGRESSION GATES PASSED`.

```bash
# Functional matrix: byte-for-byte comparison between configs
MOKSHA_MATRIX_DIR=/tmp/models ./scripts/real_model_matrix.sh
```
It reads `/tmp/models` by default; set `MOKSHA_MATRIX_DIR`, and optionally
`MOKSHA_MATRIX_DENSE` (newline-separated stems) and `MOKSHA_MATRIX_MOE`, to point it elsewhere.

**Pass criteria — read all four counters, not the exit code alone.** The summary is
`N passed, M failed, K skipped, X missing, U unverified`. Only `failed=0` and `missing=0` means the
matrix holds. `missing` counts checkpoints that were never opened; `unverified` counts checks that
ran but could not be exercised (a sidecar attached and never read, a cold-I/O delta below the
0.5 MiB reporting floor). **Neither is a pass**, and a run whose target models are absent will now
say so instead of reporting success — which is exactly what it used to get wrong (§1.H2).

Suggested checkpoints, all verified to work:

| Model | Why |
| :--- | :--- |
| `SmolLM2-135M-Instruct-Q4_K_M` | Dense, Q8_0/Q4_K mix |
| `qwen2.5-0.5b-instruct-q4_k_m` | Denser, different arch registration |
| any `Q5_0`/`Q6_K` dense model | Exercises the **raw-copy sidecar** path (F2) |
| a small routed-expert MoE | Exercises `ExpertIndex`, leases, route digest |

### Tier 5 — Serve it and poke it (~1 min)

*Every command in this tier was executed and produces the stated output.*

```bash
./build/bin/moksha-bench --emit-synthetic /tmp/s.gguf
./build/bin/moksha-serve --model /tmp/s.gguf --host 127.0.0.1 --port 18080 --api-key sk-test &
sleep 2
curl -s  http://127.0.0.1:18080/health
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18080/v1/models          # expect 401
curl -s  http://127.0.0.1:18080/v1/models -H 'Authorization: Bearer sk-test'       # expect "object":"list"
curl -s  http://127.0.0.1:18080/v1/chat/completions \
  -H 'Authorization: Bearer sk-test' -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}'               # expect chat.completion
curl -sN http://127.0.0.1:18080/v1/chat/completions \
  -H 'Authorization: Bearer sk-test' -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":true}' # expect "data: [DONE]"
kill %1
```

### Tier 6 — Determinism (the property everything else rests on)

Run the same command twice and diff. This is what `Gate B` enforces for synthetic models and what
Tier 4 enforces for real ones:

```bash
M=models/SmolLM2-135M-Instruct-Q4_K_M.gguf
for i in 1 2; do
  ./build/bin/moksha --model "$M" --prompt "The capital of France is" \
    --max-tokens 24 --temp 0.0 --seed 7 --regime resident > /tmp/run$i.txt 2>&1
done
diff -u /tmp/run1.txt /tmp/run2.txt && echo "DETERMINISTIC"
```
**Pass:** no diff. Note the **entire** output must match, including the route digest line.

Then prove the regimes agree — telemetry legitimately differs, decoded text must not:
```bash
for r in resident paged; do
  ./build/bin/moksha --model "$M" --prompt "Once upon a time" --max-tokens 24 \
    --temp 0.0 --seed 11 --regime $r --slot-frac 0.5 2>&1 \
    | sed -n '1,/--- Moksha Telemetry ---/p' > /tmp/t_$r.txt
done
diff -u /tmp/t_resident.txt /tmp/t_paged.txt && echo "RESIDENT == PAGED"
```

### 6.1 How to test the dense sidecar path specifically (F2)

*Verified: the `diff` prints nothing and exits 0 on a correct build.*

```bash
M=<a dense model whose FFN tensors are NOT Q4_0/Q4_K, e.g. Q5_0 or Q6_K>
./build/bin/moksha-pack --in "$M" --out /tmp/m.bp          # expect: "Successfully wrote" + mode
A="--model $M --prompt Hi --max-tokens 20 --temp 0.0 --seed 42 --no-spec"
./build/bin/moksha $A --regime paged --slot-frac 0.50                     > /tmp/a.txt 2>&1
./build/bin/moksha $A --regime paged --slot-frac 0.50 --sidecar /tmp/m.bp > /tmp/b.txt 2>&1
diff <(sed -n '1,/Telemetry/p' /tmp/a.txt) <(sed -n '1,/Telemetry/p' /tmp/b.txt) \
  && echo "SIDECAR IS A NO-OP (correct)"
```
**This is the check that would have caught F2.** Text must be identical, not merely fluent.

### 6.2 How to test MoE routing specifically

```bash
M=<small routed-expert MoE>
D() { ./build/bin/moksha --model "$M" --prompt Hi --max-tokens 20 --temp 0.0 --seed 42 \
        --no-spec --regime paged --slot-frac 0.50 "$@" 2>&1 | grep 'Route Digest'; }
D                                   # baseline
D --kv turbo3                       # must match
D --ard cert                        # must match
D --kv turbo3 --kv-top-m 16         # must match
D --expert-policy lease,victims,admission   # must match, and cold I/O must DROP
```
**Pass:** identical digest every time; `Cold I/O` strictly lower on the last line.
If the digest is `none (no routed experts)`, the model is dense or being treated as dense.

### 6.3 Negative tests — prove the gates actually have teeth

*Items 1 and 2 were executed and refuse correctly (exit 1). Item 3 was executed and is the
open defect F5 — it does **not** refuse, which is the point.*

A gate that cannot fail is decoration. These are cheap and worth running once.

```bash
M=<a dense model>; A="--model $M --regime paged --slot-frac 0.5 --prompt Hi --max-tokens 4"
./build/bin/moksha-pack --in "$M" --out /tmp/m.bp

# 1. HEADER tamper MUST be refused (this is what Gate G2 tests: model_hash).
cp /tmp/m.bp /tmp/hdr.bp
printf '\x01' | dd of=/tmp/hdr.bp bs=1 seek=16 conv=notrunc status=none
./build/bin/moksha $A --sidecar /tmp/hdr.bp   # expect refusal, exit 1

# 2. TRUNCATED file MUST be refused (verified working).
head -c 5096 /tmp/m.bp > /tmp/trunc.bp
./build/bin/moksha $A --sidecar /tmp/trunc.bp # expect "I/O failure ... mismatched", exit 1

# 3. PAYLOAD tamper MUST be refused (this was F5; fixed in sidecar v3). Corrupt the data
#    region, not the header. data_offset is 4096 for these fixtures, so seek=5000 is inside it.
cp /tmp/m.bp /tmp/pay.bp
head -c 65536 /dev/zero | tr '\0' '\377' | dd of=/tmp/pay.bp bs=1 seek=5000 conv=notrunc status=none
./build/bin/moksha $A --sidecar /tmp/pay.bp   # expect refusal, exit 1

# 3b. A SINGLE flipped byte anywhere in the payload must also be refused.
DO=$(od -A n -t u8 -j 56 -N 8 /tmp/m.bp | tr -d ' ')   # data_offset, read from the header
cp /tmp/m.bp /tmp/one.bp
printf '\377' | dd of=/tmp/one.bp bs=1 seek=$((DO+1)) conv=notrunc status=none
./build/bin/moksha $A --sidecar /tmp/one.bp   # expect refusal, exit 1

# 3c. A clean sidecar must still load: integrity checking must not reject valid files.
./build/bin/moksha $A --sidecar /tmp/m.bp     # expect exit 0
```
**Pass criteria:** 1, 2, 3 and 3b all refuse with exit 1; 3c exits 0. Automated as **Gate G7**,
which corrupts six positions (first byte, first+1, a third in, the exact middle, the last byte, and
a 64 KiB block) and requires all six to be refused.

**Note on `seek=3072`:** that offset is *before* `data_offset` (4096) and lands in alignment
padding, which is deliberately outside the hashed region, so flipping it is correctly a no-op. It
is not a useful tamper test.

```bash
# 4. Confirm F2's regression test really guards the fix.
#    Temporarily revert the one-line change, rebuild, and watch G6 fail:
#      src/moe/dense_pingpong_store.cpp -> max_bp_unpack_bytes sizing
#    Expect: "[FAIL] G6 raw-copy sidecar drifted from RESIDENT (max_err=2.35...)"
```

### 6.4 Platform coverage you can reproduce

| Platform | How |
| :--- | :--- |
| Linux x86-64 | `make -j && make check && make check-asan` |
| Linux arm64 | same; gates must pass identically (NEON/SMMLA paths) |
| Windows | `cmake -B build -G Ninja && cmake --build build && ctest --test-dir build` |
| Android arm64 | NDK cross-compile; watch for `-Wmismatched-tags` |
| **macOS** | **Untested — no CI job (U8).** If you run it, treat every result as new information. |

### 6.5 Reproduce F1 specifically (needs internet)

*Status: this recipe was run end-to-end on a CI runner and **did not reproduce** — see §1.F1. It
stays here as the regression recipe, and `scripts/f1_sweep.sh` stays as the randomized search.*

```bash
mkdir -p models-real
curl -fL -o models-real/SmolLM2.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf
curl -fL -o models-real/Qwen25.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf

# Parsing is known-good:
./build/bin/moksha --model models-real/SmolLM2.gguf --plan

# This is the step that crashed with SIGSEGV in CI. Watch it closely.
./scripts/run_real_gguf_gates.sh --models-dir models-real
```
If it crashes, capture:
```bash
gdb -batch -ex run -ex bt --args ./build/bin/moksha --model models-real/SmolLM2.gguf \
  --prompt "Moksha inference engine verification:" --max-tokens 16 \
  --temp 0.0 --seed 42 --no-spec --regime paged --slot-frac 0.50
```
A backtrace from either checkpoint closes F1. Please attach it to an issue.

---

## 7. Standing rules for interpreting results

1. **No unmeasured performance claims.** Decode on a shared 2-core sandbox varied **5.4 → 7.3 tok/s
   for the identical command**. Only direction and byte-identity are findings. Q4_K GEMV bandwidth
   itself swung 5.9 → 10.1 GB/s across runs on the same host.
2. **Byte-identity outranks everything.** "It produced text" means nothing; the check is
   `diff` between two regimes, or an identical route digest.
3. **ASan-clean ≠ in-bounds** (see F3). Assert arena bounds arithmetically.
4. **Never report a hardware-blocked item as done.** Every GPU figure must stay marked unverified
   until it runs on a real adapter.
5. **A test helper that mirrors the buggy function is not testing the buggy function.** Exercise the
   production path (`Gate K9` compares against an independent `dequant_row`, not a copy).
6. **A gate you have not watched fail is not known to have teeth.** §6.3 exists for this reason.

---

## 8. Suggested order of work

| Priority | Item | Why |
| ---: | :--- | :--- |
| 1 | **D1–D5 + F6 doc half** — doc defects | Cheap, and they currently mislead readers. F6 adds a concrete case: ARD is documented as one lossless feature when Track A is lossless and B/C are statistical |
| 2 | **F7.3** — fix `--plan` FITS | It compares the budget to itself and printed FITS for a budget the engine then refused. Anyone sizing a machine is misled. Small, contained fix |
| 3 | **N6** — trace-export flag | Makes the digest claim genuinely verifiable by a third party |
| 4 | **U6/U7** — ternary + TQ real checkpoints | `PTQ1_0` support is asserted but unproven end-to-end |
| 5 | **U8** — macOS CI job | Largest untested platform surface |
| 6 | **U1–U5** — Vulkan | Blocked on hardware; cannot be shortcut |
