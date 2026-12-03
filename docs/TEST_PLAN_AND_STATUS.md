# Moksha — Test Plan, Known Failures & Pending Work

**Last verified:** `main` @ `14f8f99` (PR #23 merged), CI 5/5, `make check` 13/13,
`make check-asan` 13/13, real-model matrix 21/21, F1 re-executed on real checkpoints in CI
(12/12 clean, see §1.F1).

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

**Currently open: F5** (sidecar payload checksum). **F1 is closed as "does not reproduce"** with
its root cause explicitly unknown — read §1.F1 before treating the engine as proven safe on that
path. F2, F3, F4 are fixed and gated.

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

---

### F5 — OPEN: sidecar payload is not integrity-checked

| | |
| :--- | :--- |
| **Status** | **Open. Documented, not fixed.** |
| **Severity** | Medium — corrupt input yields wrong output with no error |
| **Where** | `.moksha.bp` load path (dense *and* MoE use the same header/descriptor scheme) |

**What is protected.** The header is validated: `magic`, `version`, and `model_hash` /
`quant_hash` must match the GGUF, and a truncated file is rejected (`I/O failure ... Invalid or
mismatched Dense .moksha.bp sidecar`, exit 1). `Gate G2` covers the hash-mismatch case.

**What is not.** The **payload is never checksummed**. Overwriting 64 KiB inside the data region
of a valid sidecar is accepted silently and produces fluent nonsense:

```
good sidecar   : "Hi guys!I'm so excited to be able to get the guys out of the guys."
64 KiB of 0xFF : "Hi reviewsasmione).uedceremaioneioneioneioneioneioneioneioneione..."
(exit 0, full telemetry printed, no warning)
```

**Why it matters.** Same failure shape as F2: wrong output, no signal. The header makes
corruption *detectable in principle* but nothing detects it in practice.

**Suggested fix.** Add an optional `uint64_t payload_crc` (or SHA-256) to the header, computed over
the record region at pack time and verified at attach. Cost is one pass over the file at pack time
and one at load — cheap next to the I/O this file exists to save. This is a **format version bump**
(`version` is currently 2), so it needs a compatibility decision.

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

Baseline to compare your run against. **13/13 suites, total wall clock ≈ 8.7 s** on a 2-core host.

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

Real-checkpoint results (`scripts/real_model_matrix.sh`, **21/21**): dense and MoE both
byte-identical between `RESIDENT` and `PAGED_ASYNC`; route digest unchanged across 5 KV modes,
4 ARD modes, `--kv-top-m`; expert policy **1080.2 → 793.3 MiB** cold I/O with an identical digest.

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
**Pass:** 13/13 and no `AddressSanitizer` / `runtime error` lines.

> **Read this before trusting a clean ASan run.** `StaticArena` is one `pal::vm_alloc`, so ASan
> **cannot** detect overruns inside a sub-allocation. That is precisely how F3 (120 MiB of
> overrun) passed 13/13 under ASan. Bounds correctness is asserted arithmetically in the suites;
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
# Functional matrix: byte-for-byte comparison between configs (21 checks)
./scripts/real_model_matrix.sh
```
Note it reads `/tmp/models`; edit the paths at the top if your models live elsewhere.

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

# 3. PAYLOAD tamper is NOT refused -- this is open defect F5, not a bug in your setup.
cp /tmp/m.bp /tmp/pay.bp
head -c 65536 /dev/zero | tr '\0' '\377' | dd of=/tmp/pay.bp bs=1 seek=5000 conv=notrunc status=none
./build/bin/moksha $A --sidecar /tmp/pay.bp   # expect exit 0 and WRONG output
```
**Pass criteria:** items 1 and 2 refuse. Item 3 currently produces fluent garbage with exit 0;
if it ever starts refusing, F5 has been fixed.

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
| 1 | **D1–D5** — doc defects | Cheap, and they currently mislead readers |
| 2 | **F5** — sidecar payload checksum | Silent corruption today, same shape as F2 |
| 3 | **N6** — trace-export flag | Makes the digest claim genuinely verifiable by a third party |
| 4 | **U6/U7** — ternary + TQ real checkpoints | `PTQ1_0` support is asserted but unproven end-to-end |
| 5 | **U8** — macOS CI job | Largest untested platform surface |
| 6 | **U1–U5** — Vulkan | Blocked on hardware; cannot be shortcut |
