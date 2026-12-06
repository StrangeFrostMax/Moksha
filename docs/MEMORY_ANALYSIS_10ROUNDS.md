# Ten Rounds On Footprint: What The Code Must Change To Be Small

_(Ten planned rounds and one that wrote itself — Round 11 is the eleventh because
rounds 1–10 each needed a measurement, and measuring is where the bug was.)_

Status: analysis, evidence-first. **Partially superseded.** The ten rounds below are
preserved as written, because two of them were WRONG and the corrections are the more
useful artefact. What changed is recorded in the Addendum at the end: four defects were
fixed, one round's conclusion was refuted by an existing gate, and the headline numbers
moved. Read the Addendum before quoting any number in Rounds 1-11.
Fixture: `Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf`, **58,597,984 B = 55.88 MiB**, 24 layers,
`d_model 512`, `n_ff 768`, 8 heads / 2 KV heads, `vocab 32768`, hybrid attention + GDN.
Host: Xeon 2 vCPU / 1 physical core, no AVX-VNNI. Ratios only; never absolute t/s.

This is not ten independent essays. Each round is forced to answer the one before it:
a later round may confirm, refute, or reorder an earlier finding, and several do.

---

## 0. Method — why these numbers and not opinions

Two instruments, both already in the tree.

**1. The planner** is pure: it reads the GGUF header and prints a plan without allocating a byte.

```bash
./build/bin/moksha --model <gguf> --ctx N --kv <mode> --ram-mb M --plan
```

**2. Peak RSS**, sampled from `/proc/<pid>/status` so the number is the kernel's, not ours.
`rss.sh` is committed alongside this document and **refuses to report a number for a run
that produced no output** — see Round 11 for why that guard is load-bearing:

```bash
./rss.sh --selftest        # rss.sh self-test: guard separates measured from refused (3/3)
./rss.sh <moksha cmd...>   # peak RSS (VmHWM): N MiB   |   REFUSED (rc=N) <first 160B of stderr>
```

The committed `rss.sh` has three properties the ad-hoc version did not, and each is
proven by the self-test rather than asserted:

1. **A live process is measured.** A child that touches 20 MB and prints is reported in MiB.
2. **A silent death is not.** `sh -c 'exit 1'` yields `REFUSED (rc=1)`, exit code 3.
   This is the exact shape of a Gate F0 refusal, which writes to stderr and exits 1.
3. **A silent success is not either.** `sh -c 'echo oops >&2'` also yields `REFUSED`.
   Exit status alone would have passed this one; the emptiness of stdout is the signal.

`rss.sh` also carries a fourth behaviour that no self-test can prove, only usage:
it is called once per row and returns 3 on refusal, so a table that contains a refusal
**cannot silently become a table with a small number in that row**.

`VmHWM` is the high-water mark, so it survives the process retiring a mapping and it
cannot be fooled by lazy `mmap`. It also cannot *overstate*: a reserved-but-untouched
page is not in RSS, which is exactly the distinction rounds 8 and 9 turn on.

Run-to-run jitter on this host is **±2 MiB** (2 vCPU, 1 physical core); differences
smaller than that are not called out as results anywhere below.

**Measurement IDs used below.** No claim in this document lacks one of these.

| ID | What | Result |
|---|---|---|
| M1 | `--plan`, ctx 4096, default (`roto4`) | Resident 103.88, KV 20.38, arena 128.26, budget 3672.68 |
| M2 | `--plan`, ctx 32768 | KV 126.26, arena 234.14, resident 103.88 |
| M3 | `--plan`, ctx 256 | KV 7.94 (includes 0.09 recall) |
| M4 | `--plan`, ctx 4096, `--kv fp16` | KV **54.46** (includes 1.50 recall) |
| M5 | `--plan`, ctx 32768, `--kv fp16` | KV **401.83** (includes 12.00 recall) |
| M6 | peak RSS, ctx 4096 / 8192 / 16384 / 32768 (RESIDENT) | **85 / 99 / 128 / 190 MiB** |
| M7 | peak RSS @32768, `--kv fp16` / `roto4` / `turbo3` | **465 / 190 / 182 MiB** (all RAN) |
| M8 | peak RSS, `--ram-mb` 200 / 160 / 120 / 90 / 68 | **86 / 85 / 74 / 70 / 72 MiB**, all RAN |
| M9 | `--ram-mb` 24…64 attempted | **all refuse**; 68 MiB is the first that runs |
| M10 | `--plan --ram-mb 200 --slot-frac` 0.0 / 0.5 / 1.0 | 103.88 / 108.92 / 103.88 — resident |
| M11 | `--plan --regime paged --ram-mb 200` | resident 104.55, **streamed 12.16** |
| M12 | `--plan --ram-mb` 90 / 70 / 60 / 50 / 40 | streamed **16.35 MiB every time** |
| M13 | full `--plan` @4096 | "Estimated need 80.26 MiB", "Budget 3672.68 MiB", "LIKELY FITS" |
| M14 | `--plan --ram-mb` 44 and 64 | both report FITS, both **fail to open** |

---

## Round 1 — The +48 MiB is not dequant scratch. It is a literal constant.

**Order of business:** the previous pass left one number unexplained. Resident weights
report **103.88 MiB for a 55.88 MiB file** — a 1.86× inflation, and 48.00 MiB of it
exactly. That is a suspiciously round number, and it is round because it is typed in.

`src/vm/engine.cpp:324`:

```cpp
    } else {
        safety_margin = (48ULL << 20);
        backbone_est  = non_expert_bytes + safety_margin;
```

`non_expert_bytes` is the checkpoint's non-expert payload; `safety_margin` is a flat
**48 MiB** added to it. 55.88 + 48.00 = **103.88**, to the byte.

The siblings are just as direct — `engine.cpp:301` is `32 MiB` and `engine.cpp:311` is
`56 MiB`, the latter for the streaming (`PAGED_ASYNC`) branch. None of the three is
derived from a measurement of anything; none is documented outside a code comment.
`docs/TEST_PLAN_AND_STATUS.md:471` mentions "the +56 MiB / +48 MiB safety margins" in
passing, as though they were a fixture of the design.

**Verdict:** P1. For a 90M model this constant *is* the residency story — it is 60% of
the planner's own "Estimated need" of 80.26 MiB (M13), and it is larger than the entire
KV cache at 4K context. It is also why the reported footprint can never approach the
file size: a 48 MiB floor does not care how big the model is.

**What it is covering.** The honest answer is: something real, badly named. `alloc()`
zeroes what it hands out (`src/core/arena.cpp:55`, `std::memset(ptr, 0, bytes)`), so
anything allocated late is paid for immediately, and prefill scratch is sized for 32
rows (`kPrefillScratchRows = 32`, `src/vm/engine.h:615`). A margin is defensible. A
margin that is the *same* for a 55 MiB model and a 5 GiB model is not an estimate, it
is an admission that nobody measured.

---

## Round 2 — Follow the file: is the KV cache hiding the same trick?

**↳ responds to Round 1** by applying the same test — "is this arithmetic or is this a
number someone typed?" — to the other large line item.

`--kv fp16` @4096 reports **54.46 MiB** (M4); @32768 it reports **401.83 MiB** (M5).
Theoretical FP16 KV for this model is `24 layers × 2 kv heads × 2 (k,v) × 64 head_dim ×
2 B = 12,288 B/token`: 48.00 MiB @4096, 384.00 MiB @32768. At 32K the planner is within
**0.8%** of theory. That is a real computation, not a constant, and it means the KV
estimator is trustworthy.

So where does the default (`roto4`, 20.38 MiB @4096) sit?

| @32768 | KV proper (excl. recall) | B/token | vs 12,288 theory |
|---|---:|---:|---:|
| fp16 | 389.83 MiB | 12,192 | **−0.8%** |
| roto4 | 114.26 MiB | 3,656 | **+19.0%** |

`roto4` is named for 4× and delivers **3.41×** at 32K. At 4K it delivers **2.54×**
(48.00 / 18.88). The shortfall is a fixed fp32 residue — per-slot scales and norms that
do not compress — so the quantisation win *amortises with context*. At the small
contexts a 90M model actually uses, near half the promised saving is not there.

**Verdict:** P2 on the `roto4` overhead (a per-slot metadata term that costs more than
the packing saves at short context). P1 on something else entirely: **the KV cache is
not the footprint problem at any context a 90M model gets used at.** It is 20.38 MiB
against a 48 MiB constant. Rounds 1 and 2 together say the budget is being spent on
weights-by-policy, not on state.

---

## Round 3 — The second constant: the ring, and why the budget does not move it

**↳ responds to Round 1.** If one constant is unexplainable, look for the family.

The previous pass flagged an anomaly: `--ram-mb` 90 / 70 / 60 / 50 / 40 all report
**identical `Streamed weights : 16.35 MiB`** (M12). A budget that shrinks the arena by
half and leaves the streamed fraction untouched to two decimal places is not budgeting.

Two mechanisms, and only one of them is the culprit.

`engine.cpp:162-174`: `reserve_ring_floor()` forces `pingpong_ring_depth = 2`
unconditionally, then `spend_remainder_on_ring()` spends *all* remaining budget on extra
depth. So depth — and therefore the ring's bytes — is a function of budget, and the
streamed figure should move. It does not, because for a **dense** model the streamed
estimate is `dplan.streamed_ffn_bytes` (`engine.cpp:321`), which describes *which FFN
tensors are streamed*, and every FFN tensor is streamed in this regime regardless of
depth. Depth changes how many buffers those bytes land in, not how many bytes exist.

The consequence is that `Streamed weights` is an answer to a question about the
architecture and is being read as an answer about the budget. Users read it as the
latter. It should be reported as `FFN bytes streamed (topology, not budget)` and the
budget-sensitive quantity beside it, which is the ring depth.

**Verdict:** P2, reporting defect, not a memory defect. The budget *does* reach the
allocator — Round 8 proves it with RSS — but the plan's vocabulary hides that.

---

## Round 4 — `--slot-frac 0.0` cannot unpin anything, because there is nothing to pin

> **CORRECTION (see Addendum).** The conclusion below is WRONG. Dense `--slot-frac` is a
> real, tested feature (`tests/test_kv_mrr.cpp`: 25% and 0.5% pinned dense residencies are
> 0-byte logit-identical to a full arena while using strictly less StaticArena). The
> 108.92 MiB reading at 0.5 was an explicit part-fraction forcing PAGED_ASYNC -- a regime
> switch, not a widened reservation. The mistake was inferring "the knob is broken" from
> one knob setting without reading the gate that covers it.

**↳ responds to Round 3** and, unintentionally, hardens Round 1.

`--slot-frac` is documented as "Fraction of experts / Dense FFN layers in RAM".
Falcon-H1 has no routed experts. So:

| `--ram-mb 200 --slot-frac` | Resident weights | arena |
|---|---:|---:|
| 0.0 | 103.88 MiB | 128.26 |
| 0.5 | **108.92 MiB** | 133.31 |
| 1.0 | 103.88 MiB | 128.26 |

M10. Asking for *zero* density in RAM changes nothing, and asking for *half* raises
residency by 5 MiB. Both are the same bug seen from two sides: for a dense model the
dense-store branch activates through a *different* condition than the MoE branch, so the
fraction is applied to a term that is already the whole backbone, and the "spend the
remainder" step then pads the ring to fill the gap. `--slot-frac` is inert-to-harmful
here.

**Verdict:** P1 on the interface. A knob that reads `0.0` and produces the maximum is
worse than no knob: it will be trusted. Either gate it (refuse `--slot-frac` when
`!hp.is_moe()` and there is no dense-streamable plan) or make it mean what it says.

---

## Round 5 — The arena's floor is a *floor instruction*, and the error messages hide it

**↳ responds to Round 1 and Round 4.** Aggregate finding: two knobs and one constant
all conspire to make "small" unaskable. Let me try to actually ask.

Pushing `--ram-mb` down produced this, which is the price of admission for the rest of
the document (M9):

| budget | result |
|---|---|
| 24, 26, 28, 32, 36, 44, 52, 54, 56, 58, 60, 64 MiB | does not run |
| **68 MiB** | **runs** — 70 MiB peak RSS |

The refusal at 24 MiB is honest and precise:
`Gate F0 refusal: ram_budget_bytes (25165824) below minimum KV+scratch floor (25564672)`.
The refusals *above* that floor are not:

- `--ram-mb 44`, `52`, `54`, `56`, `58`, `60`, `64` → `Out of static arena memory (Gate F0) (no detail)`.
- `--ram-mb 36` → **`Corrupt or incomplete GGUF (Missing blk.19.ssm_in.weight)`**.

That last line is the worst thing in this document. The checkpoint is intact — it loads
at 68 MiB, and it is the same file every other row in this table used. A budget that
cannot be honoured is reported as **the model being corrupt**. Every guardrail in this
repo exists so that a failure names its real cause; this one names a different subsystem
entirely, and the finding is one `ram_budget_bytes` comparison away from being free.

**Verdict:** P0. Not for the memory cost — for the diagnosis. An operator whose real
problem is "give me 20 more MiB" is told to go re-download a 56 MiB file. That is worse
than failing, because it is *actionable and wrong*.

---

## Round 6 — The plan says FITS when it is about to fail. Twice.

**↳ responds to Round 5.** Round 5 established that 44…64 MiB refuse. What did the
planner say *before* the refusal?

| budget | plan verdict | actual |
|---|---|---|
| 44 MiB | FITS (`Verdict` line present, no refusal) | **refuses to open** |
| 64 MiB | FITS | **refuses to open** |
| 68 MiB | FITS | runs |

M14. The planner's entire purpose — `moksha_plan_memory()` is documented as "pre-flight,
no allocation" (`engine.cpp:160`) — is to answer this question before the expensive
path. It answers it wrong across a 20 MiB band, and it answers it *optimistically*,
which is the direction that wastes a user's time twice.

The mechanism is arithmetically visible in Round 1's code. `p.required_bytes` is
`need - safety_margin` (`engine.cpp:453`). The fit test compares the budget against a
figure the margin has been **subtracted from**; the arena is then handed `need`, which
still *contains* the margin. So the number that decides "will this work" is strictly
smaller than the number that decides "how much to allocate", by exactly 48 MiB. For any
budget in `[need - 48 MiB, need)` the plan is guaranteed to be wrong, and that band is
48 MiB wide.

**Verdict:** P0, same round as the message bug and the same fix site: the verdict must be
computed from the allocation, not from the allocation minus a fudge factor.

---

## Round 7 — The linear model is right; only the constant is wrong

**↳ responds to Round 2 (KV is modelled correctly) and Round 6 (the verdict is not).**
If the KV estimator is trustworthy, the *shape* of the total should be predictable, and
a wrong constant should then be the only error. Test it.

Fit **RSS ≈ a + b·ctx** on the two largest contexts (M6, default `roto4`):

- ctx 16384 → 128 MiB, ctx 32768 → 190 MiB ⇒ b = 62 MiB / 16384 tok = **3.88 KiB/token**, a = **66 MiB**.
  That fit was made on two points; the two remaining rows are therefore the check, not
  the input.

| ctx | predicted (from 16K/32K only) | measured | error |
|---|---:|---:|---:|
| 4096 | 82 | 85 | **+4%** |
| 8192 | 98 | 99 | **+1%** |
| 16384 | 128 | 128 | 0% (fit) |
| 32768 | 190 | 190 | 0% (fit) |

Within **6% across a 128× range of context**, with no tuning per point. The slope the
planner computes (3.78 KiB/token from M3→M2) matches the slope the kernel measures
(3.88 KiB/token) to within 3%. **The marginal cost of context is modelled correctly.**

Therefore every byte of slack is in the intercept: 66 MiB measured against 55.88 MiB of
weights. The planner's own intercept, `80.26 MiB` "need", is 14 MiB high, and its
`128.26 MiB` arena claim is 46 MiB high. This is a good place to be: the hard part
(making context cost track theory) is already done, and what remains is one constant that
Round 1 located.

**Verdict:** reassuring, P2. Refutes the working assumption that the planner is broadly
pessimistic — it is pessimistic in *one term*.

---

## Round 8 — RSS does track the budget. That refutes a claim we shipped.

**↳ responds to Round 7 directly**: if the intercept is a constant, the budget should be
able to drive RSS *down onto* it, and the earlier ablation said it could not.

`docs/RAM_FLOOR_VS_STRATA.md:91` states, in bold, **"RSS does not track the plan."** The
supporting table (budgets 32…1024 MiB, all reading ~64.7 MiB, one row at 117.8) is
offered as evidence that a budget which shrinks the arena does not shrink RSS.

M8 (every row below verified to print output, not merely to exit — see Round 11):

| `--ram-mb` | peak RSS | ran? |
|---|---:|---|
| 200 | 86 MiB | yes |
| 160 | 85 MiB | yes |
| 120 | 74 MiB | yes |
| 90 | 70 MiB | yes |
| 68 | 72 MiB | yes |

That is monotone within 2 MiB of jitter, and a 14 MiB swing is not noise. The earlier
table's flat 64.7 MiB is explained by Round 5: budgets of 32 and 36 MiB **do not open at
all**, so they were measuring a process that had already failed — the same reading as an
empty process. The one outlier row (117.8 at 256 MiB) is the only budget that ran *and*
could afford the full prefetch ring.

So the honest current statement is the opposite of the shipped one: **RSS does track the
budget, down to a 68 MiB floor; the residual is the prefetch ring, which is
environment-driven (`MOKSHA_PREFETCH_SLOTS`) and therefore not budget-aware.** Same
conclusion about the ring, opposite conclusion about the plan. The doc must be corrected
(mandatory — a false "we are worse than we are" claim is still a false claim, and it
costs us a real result).

**Verdict:** P1, documentation contradicts measurement.

---

## Round 9 — Where the reserved arena actually goes: 15% of 128 MiB

**↳ responds to Round 7's intercept and Round 8's floor.** 66 MiB RSS against 128.26 MiB
reserved (M1) leaves ~62 MiB unaccounted. Reserved is not resident — `vm_alloc` maps
`MAP_PRIVATE | MAP_ANONYMOUS` with **no `MAP_POPULATE`** (`src/pal/pal_linux.cpp:44-48`),
so untouched pages cost page-table entries, not frames. Decompose the 85 MiB @4096:

```
  55.88  weights (mmap, RESIDENT regime)   <- necessary, is the model
 ~ 7.00  process: 0.76 MiB binary + heap   <- Round 7's 66 minus weights
 ~22.00  arena, actually touched           <- the only discretionary term
  ------
  85.00  measured (M6)
```

**About 15% of the reserved arena is ever touched.** The arena is a fine architecture if
you believe "reserve cheap, pay on touch" — and the measurement says it is even cheaper
than Round 8's doc claimed. But two things follow that are *costs*, not savings:

1. **`alloc()` zeroes.** `arena.cpp:55` `memset`s every allocation. So the moment an
   `alloc` runs, the page is resident and the reserve/pay-on-touch split is defeated for
   that region. This is why the touched set is small but not zero, and it is why
   `--no-spec` moves peak RSS by 0 MiB: the spec batch's `spec_logits_` is
   `9 × 32768 × 4 B = 1.13 MiB` (`engine.cpp:993`), allocated and zeroed whether or not
   speculation runs. Small here; it scales as `12 × vocab × kMaxSpecBatch` and will not
   be small on a real vocabulary.
2. **`vm_alloc` requests `MADV_HUGEPAGE`** above 2 MiB (`pal_linux.cpp:49-51`). With
   THP on, one touched byte in a 2 MiB huge page brings in 2 MiB. That is the mechanism
   by which a 22 MiB touched set could become a 40 MiB one, and it means the arena's
   reservation granularity *is* its residency granularity. When the arena is 128 MiB for
   a 56 MiB model, the model is packed in 2 MiB pages it does not need.

**Verdict:** P2, with one P1: `alloc()`-time `memset` plus `MADV_HUGEPAGE` means the
"reserve is free" reasoning holds only while allocations stay small. The arena should
`madvise(MADV_NOHUGEPAGE)` regions under a threshold, or the zeroing should be deferred
to first real use.

---

## Round 10 — The plan cannot see 48 MiB of its own arena. That is why Rounds 1/6/9 existed.

**↳ responds to every prior round, and reorders them.** Each of Rounds 1, 6, 8 and 9
required a measurement that the plan *should* have printed and does not. The common
cause is worth more than any individual finding.

`--plan` reports: weights, KV (with recall inline), resident, streamed, arena capacity,
"estimated need", budget, verdict. It does not report:

- **the safety margin at all** — the single largest independent term (48 MiB, Round 1);
- **the touched/committed split** of the arena — the number Round 9 had to derive by
  subtracting a binary size from `VmHWM`;
- **the prefetch ring's bytes and depth** — the term Round 3 showed is environment-driven;
- **scratch** — `kPrefillScratchRows`×fit and the two logits buffers;
- **the fit band** — Round 6's 48 MiB window in which the verdict is guaranteed wrong.

Including the margin would have made Round 1 a one-line reading instead of a bisection.
Including the band would have caught Round 6 before it shipped. This is the cheapest
change in the document and it gates the others: **you cannot shrink what the instrument
does not print.**

**Verdict:** P0, on cost-of-omission, and it reorders everything above. Rounds 9 (page
behaviour), 1 (the constant), and 6 (the band) were each discovered with a harness that
had to be written for the occasion.

---

## Round 11 — I reproduced the shipped bug while writing this, and the instrument allowed it

**↳ responds to Round 8 and Round 10, and it is the strongest evidence for both.**

Testing the PAGED_ASYNC regime at longer contexts produced this:

| PAGED, `--ram-mb 90` | unguarded reading | guarded reality |
|---|---:|---|
| ctx 4096 | 71 MiB | 72 MiB, RAN |
| ctx 8192 | 86 MiB | 86 MiB, RAN |
| ctx 16384 | **60 MiB** | **REFUSED** — `Out of static arena memory (Gate F0) (no detail)` |
| ctx 32768 | **51 MiB** | **REFUSED** — `ram_budget_bytes (94371840) below minimum KV+scratch floor` |

Non-monotone, and *below the file size* at 32K — a 56 MiB checkpoint cannot occupy 51
MiB while decoding. The numbers were not measurements. Budget 90 MiB is below the
required floor once context grows, so the process **refused to open and exited**, and the
harness dutifully reported the RSS of a process that never loaded anything: less work,
lower peak.

That is precisely the mechanism behind the false table in
`docs/RAM_FLOOR_VS_STRATA.md` (flat ~64.7 MiB across 32…1024 MiB) that Round 8 corrects.
**The same trap caught the same author twice, seven days apart, with a documented warning
in between.** A measurement harness that cannot distinguish "ran and used N bytes" from
"never ran" is not a weak instrument, it is a *misleading* one, and its output is
indistinguishable from a real result until someone checks monotonicity by hand — which is
exactly what nobody does when the number looks good.

The fix is cheap and it is committed: `rss.sh` (repo root) reports a run with no stdout
as `REFUSED (rc=N)` plus the first 160 bytes of stderr, and exits 3 so a shell loop cannot
mistake it for success. `./rss.sh --selftest` proves the guard on three cases, including
the one that matters — a process that exits 0 while printing nothing, which an exit-status
check would have called a measurement.

Every table in this document was re-measured with that guard, and each row additionally
verified with an explicit `RAN`/`REFUSED` column. Seven earlier rows were discarded
because of it, and one of them (the "60 MiB at ctx 16384" row above) is retained
deliberately as the cautionary example.

**Verdict:** P0, and it is the same P0 as Round 10 from a different direction. The plan
cannot print the margin (R10), and the harness cannot tell a run from a refusal (R11);
between them, the repository has already published one table of numbers that were never
measurements of anything. Round 6 is the third face of this: the *binary itself* reports
a starved budget as `Corrupt or incomplete GGUF`. Three separate layers, one question:
**"did it actually run, and what did it cost?" — none of them currently answers it.**



### The floor, stated as a number

**Where the check-point bytes live is the dominant choice — and it is measured.**

| ctx 4096 | weights | arena touched | process | **peak RSS** |
|---|---:|---:|---:|---:|
| default (`RESIDENT`, whole file mapped) | 55.88 | ~22 † | ~7 † | **85 MiB** |
| `--ram-mb 68`…`90` (`PAGED_ASYNC`, ring-streamed) | ~14 resident ‡ | ~52 † | ~7 † | **70–72 MiB** |

† split by subtraction against the mapped file, not by direct instrumentation — this is
precisely what Round 10 says `--plan` should print instead. ‡ estimated from the streamed
fraction; not separately measured.

Same checkpoint, same output, **15 MiB apart (17%)**, purely by moving the FFN read path
from a full-file map to a double-buffered ring. That is the single largest lever found in
these ten rounds, and it is a *policy* lever, not a code-size one: the artefact that
achieved it already ships and is off by default.

Against the stated goal:

| | bytes | × file (55.88) |
|---|---:|---:|
| file | 58,597,984 | 1.00× |
| measured best, ctx 4096, PAGED (70 MiB) | **73,400,320** | **1.25×** |
| measured default, ctx 4096, RESIDENT (85 MiB) | 89,128,960 | 1.53× |
| `--plan` claims (`StaticArena`) | 134,499,942 | **2.30×** |

So the build already reaches **1.25× the file size at the context a 90M model is used
in**, and it does so *below its own claim by 60 MiB*. The remaining 1.25× is: the 48 MiB
constant baked into the arena reservation (Round 1), plus the arena's touched residue
that `alloc()`-time `memset` makes unavoidable (Round 9). Neither is the KV cache.

Below a 68 MiB budget the floor is not memory, it is policy: every budget from 25.56 MiB
(Gate F0's KV+scratch floor, which is honest) up to 68 MiB **refuses to open**, while the
measured cost of the same run is 71 MiB of RSS. That gap — 68 to ~26 MiB — is the
addressable window, and it is blocked by Round 1's constant and Round 6's arithmetic,
not by physics.

### What is *not* a problem — refuted hypotheses

| hypothesis | refuted by |
|---|---|
| "resident weights are inflated by Q4_K→Q8_K dequant scratch or a duplicated weight layout" | R1: 55.88 + 48.00 literal = 103.88. No layout term. |
| "the KV cache is the footprint problem" | R2: 20.38 MiB vs a 48 MiB constant; `roto4` is 3.41× at 32K. |
| "`--ram-mb` does not reach the allocator" | R8: RSS 85→70 MiB monotone. It reaches it. |
| "RSS does not track the plan" (shipped claim) | R8: it tracks to a 68 MiB floor; the shipped table measured refused processes. |
| "the marginal cost of context is mis-modelled" | R7: 3.88 measured vs 3.78 planned KiB/token, ≤6% over 128× context. |
| "`--transition-pred`, `--ard`, `--no-spec` move the arena" | R9: `--plan` arena is 128.26 MiB in all four configurations. |

### Ranked actions, each with its gate

| # | Action | Pri | Reason | Gate |
|---|---|---|---|---|
| 1 | Print the safety margin, ring depth/bytes, scratch, and the fit band in `--plan` | P0 | R10: gates all other work | doc-claims-clean line in TEST_PLAN; gate asserting the sum of printed parts equals `arena_cap` |
| 2 | Report budget shortfall as `out of budget: need N, given M` — never as corrupt GGUF | P0 | R5: misdiagnosis sends operators to re-download a good file | Gate F0 case: budget in the bad band ⇒ error names `ram_budget_bytes`; assert no `Corrupt` for a valid file |
| 3 | Compute the FITS verdict from `need`, not `need - safety_margin` | P0 | R6: 48 MiB band of guaranteed-wrong verdicts | Gate: sweep budgets across `[need−48 MiB, need)`, assert verdict matches won/lost |
| 4 | Make `safety_margin` model-scaled or measured, not a flat 48/56 MiB | P1 | R1: 60% of the estimate, larger than total KV at 4K | Gate: margin ≤ f(weights) and plan accuracy ≤10% vs `VmHWM` on the fixture |
| 5 | Gate `--slot-frac` when it cannot act; do not let it *raise* residency | P1 | R4: `0.0` yields the maximum | Gate: `--slot-frac 0.0` on a dense model either refuses by name or leaves resident unchanged |
| 6 | Correct `docs/RAM_FLOOR_VS_STRATA.md:91` and its table | P1 | R8: contradicted by measurement | `check_doc_claims.sh` entry; re-measure the table with the M9 method |
| 7 | `MADV_NOHUGEPAGE` for sub-threshold arena regions; defer `alloc` zeroing | P2 | R9: 2 MiB pages for a 56 MiB model; `alloc` defeats reserve-on-touch | RSS delta gate at 4K context |
| 8 | Report `Streamed weights` as topology, and ring depth as the budget-sensitive figure | P2 | R3: constant by construction, read as a budget answer | `--plan` vocabulary change + doc |
| 9 | Cut the `roto4` per-slot metadata floor (19% per token at 32K, 58% of nameplate at 4K) | P2 | R2: the win amortises; small contexts are where 90M lives | KV plan ≤ 3,200 B/token @32K |

### The one-sentence version

The build already reaches **1.25× its checkpoint and 70–72 MiB at the context a 90M model
is used in** — closer to the floor than its own report claims, because a flat **48 MiB
constant (`engine.cpp:324`) enters the allocation, is absent from the report, and is
subtracted from the fit test** — so the plan over-states the footprint by 60 MiB, the
verdict is wrong across a 48 MiB band, a starved run blames the checkpoint, and the
measurement harness cannot tell a run from a refusal. The lever that is already proven is
not allocation, it is **regime**: PAGED_ASYNC is 15 MiB lighter than RESIDENT here, and
off by default.

---

## Reproduction

```bash
make -j2 build/bin/moksha
M=/tmp/models/Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf     # 58,597,984 B

# --- planner (header only, ~130 ms, no weights read) ---
./build/bin/moksha --model $M --ctx 4096  --plan                   # M1, M13
./build/bin/moksha --model $M --ctx 256   --plan                   # M3
./build/bin/moksha --model $M --ctx 4096  --kv fp16 --plan         # M4  ->  54.46
./build/bin/moksha --model $M --ctx 32768 --kv fp16 --plan         # M5  -> 401.83
./build/bin/moksha --model $M --ram-mb 200 --slot-frac 0.0 --plan  # M10 -> 103.88
./build/bin/moksha --model $M --ram-mb 200 --slot-frac 0.5 --plan  # M10 -> 108.92

# --- resident regime vs context (M6) ---
for c in 4096 8192 16384 32768; do ./rss.sh ./build/bin/moksha --model $M \
    --prompt hi --max-tokens 4 --temp 0 --ctx $c; done

# --- paged regime vs context (M11/Round 11: 16K+ are refusals, not 60 MiB wins) ---
for c in 4096 8192 16384 32768; do ./rss.sh ./build/bin/moksha --model $M \
    --prompt hi --max-tokens 4 --temp 0 --ram-mb 90 --ctx $c; done

# --- budget sweep (M8) and the floor (M9) ---
for m in 200 160 120 90 68; do ./rss.sh ./build/bin/moksha --model $M \
    --prompt hi --max-tokens 4 --temp 0 --ram-mb $m; done
for m in 24 36 44 64; do ./rss.sh ./build/bin/moksha --model $M \
    --prompt hi --max-tokens 4 --ram-mb $m; done          # all REFUSED
```

Journal of the numbers: the previous pass's planner output is unchanged and reproducible
in ~130 ms per invocation; `--plan` reads the header only, so none of the above requires
the weights to be resident.

---

# Addendum — what was fixed, and what this document got wrong

Written after acting on the analysis. Four defects were fixed; **one round's central
claim was refuted by a gate that already existed**, and that is recorded first because it
is the more useful lesson.

## A1. Round 4 was wrong. Dense `--slot-frac` is a working feature.

`tests/test_kv_mrr.cpp:273-283` already asserted that a dense model at `--slot-frac 0.25`
and `0.005` produces **0-byte-identical logits** to a full arena while using strictly
less StaticArena and streaming cold FFN bytes. I proposed gating the flag off, implemented
it, and `make check` caught me: `[FAIL] Dense Ping-Pong 25%`.

The 108.92 MiB reading this document cited was not a widened reservation. It was a regime
change: an explicit partial fraction forces `PAGED_ASYNC` (`eff_regime` resolution,
`plan_arena`), and the streaming plan legitimately reserves more (112.26 MiB RESIDENT →
128.93 MiB PAGED on the 90M fixture). The knob was doing exactly what it documents.

**The lesson, which is the same one as Round 11 in a different costume:** I inferred a
defect from one configuration of a feature I had not read the test for. The repository had
a gate covering it. *Check the gate before declaring the feature broken.*

## A2. The biggest defect was not the one this document found.

Round 1 blamed the flat 48 MiB `safety_margin`. The constant is real and is still worth
fixing, but the reason `--regime auto` reported **103.88 MiB** where `--regime resident`
reported **32.00 MiB** was a different bug: `plan_arena` computed

```cpp
const bool use_mmap = (eff_regime == MOKSHA_IO_RESIDENT) && (gguf.file().mapped_base != nullptr);
```

Under `MOKSHA_IO_AUTO` — the default — `open()` deliberately opens the file **without**
mmap so the regime can be resolved first, so `mapped_base` was always null, so `use_mmap`
was always false. The planner therefore budgeted a full **in-arena copy of every weight
tensor** while `open()` then called `enable_mmap()` and mapped the file. Two plans for the
same resolved regime, and the pessimistic one was the default.

The fix is one clause: whether weights are mapped is a property of the **resolved regime**,
not of whether a mapping happens to exist at plan time. Effect at ctx 4096:

| | Resident weights | StaticArena |
|---|---:|---:|
| before | 103.88 MiB | 128.26 MiB |
| after | **32.00 MiB** | **112.26 MiB** |

## A3. Fixed: a budget shortfall blamed the checkpoint.

`compile_model_bytecode()` reports `"Missing <tensor>"` whenever a bind fails, and cannot
distinguish an absent tensor from an allocation it could not satisfy — both are
`bind_resident_tensor() == false`. The arena's own oom flag can, and now does. Plus
`StaticArena` records the failed request, so a shortfall names the bytes:

```
before: Corrupt or incomplete GGUF (Missing blk.19.ssm_in.weight)
after : StaticArena exhausted allocating KV cache + exact-residual islands:
        wanted 7077888 B, had 818368 B free (capacity 52428800 B, used 51610432 B)
        -- raise --ram-mb or lower --ctx
```

## A4. Fixed: the plan now prints its own arithmetic.

`--plan` publishes `scratch`, `ring` (depth × stride), `safety margin`, the hard floor, and
the sizing reserve. Round 10 argued this gates everything else; it is now in place, and
Gate AJ5 asserts the published terms are internally consistent (`floor == KV + scratch`).

```
  Estimated need   :    80.26 MiB  (planner estimate, fudge factors included)
    of which      : scratch     4.00 MiB | ring     0.00 MiB (2x     0.00 MiB) | safety margin    32.00 MiB
    hard floor    :    24.38 MiB  (KV + scratch; Gate F0 refuses below this)
    sizing reserve:    32.00 MiB  (added above `Estimated need`; a reserve, not a refusal threshold)
```

## A5. Fixed: the fit verdict, and a second wrong check in the CLI.

Round 6's `required_bytes = need - safety_margin` problem is gone as a side effect of A2
(the band is now empty in practice), and the CLI's `below_floor` no longer recomputes the
floor from `kv_cache_bytes` alone — it uses the planner's `min_required_bytes`, which
includes scratch. Before the fix a budget larger than the KV cache but smaller than
KV+scratch printed LIKELY FITS while Gate F0 refused it.

## A6. A correction I had to make to my own correction.

While fixing this I printed a "verdict band … may disagree with reality" warning, on the
theory that the 32 MiB reserve could still hide a wrong verdict. I then measured 81, 85,
90, 95, 100, 105, 110, 111 MiB — **every one opens.** The warning was false, so it was
replaced with a neutral statement of what the number is. A warning that cannot be
reproduced is how the previous wrong claim about this survived; adding another one to fix
it would have been worse than silence.

## A7. Measured effect, before → after

| property (90M fixture, ctx 4096) | before | after |
|---|---|---|
| `--plan` resident weights | 103.88 MiB (1.86× file) | **32.00 MiB (0.57× file)** |
| `--plan` StaticArena | 128.26 MiB (2.30× file) | **112.26 MiB (2.01× file)** |
| lowest budget that opens | 68 MiB | **66 MiB** |
| `--ram-mb 44` diagnostic | `Corrupt or incomplete GGUF (Missing …)` | bytes wanted vs free |
| `--ram-mb 44..65` plan verdict | LIKELY FITS → refuses | UNCERTAIN → refuses |
| plan arithmetic visible | no | yes (A4) |

**Peak RSS did not improve** (85 MiB → 85 MiB at ctx 4096). The arena is mapped lazily, so
a smaller reservation does not touch fewer pages; the win is in what the plan *says* and
what a refusal *means*, plus one genuinely smaller allocation requirement. Any claim of a
RAM reduction from these fixes would be false, and this document does not make one.

## A8. The gate

`tests/test_gateAJ_plan_honesty.cpp` — 22 checks across five properties, each proved able
to fail by re-introducing the corresponding bug and watching it go red:

| re-introduced bug | checks that fired |
|---|---|
| `use_mmap` back to the mapped_base test | AJ1 ×2 |
| `fits` ignoring the budget | AJ2 ×1 |
| no oom-aware bind message | AJ3 ×1 (`Missing attn_output/ssm_out on layer 2`) |
| rejection removed (when it existed) | AJ4 ×2 |

The AJ3 check was wrong on its first attempt: it probed a single budget just under the
hard floor, which always hits Gate F0 — a path that had always had a good message — so it
passed with the bug present. It now sweeps the band between the floor and the requirement,
and requires that at least one probe there is actually refused. A gate that cannot fail is
not evidence, and the only way to know which kind you have is to break the code on purpose.
