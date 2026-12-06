# RAM: what Strata actually requires, what we actually require, and the one lever that was disconnected

The goal was "beat Strata on RAM". Before anything could be measured, the
premise had to be checked, and it does not survive contact with Strata's own
documentation.

---

## 1. Strata's "8 GB card" is a GPU figure, not a RAM figure

From Strata's `docs/MODELS.md` and `README.md` (verified, not inferred):

| Pack | Your RAM | Graphics card |
|---|---|---|
| **SQ-64** | **64 GiB** | 8, 12 or 16 GiB |
| **SQ-96** | **96 GiB** | 8 or 12 GiB |
| **SQ-128** | **128 GiB** | 8 or 12 GiB |

> *"The number in the name is the RAM the pack is made for."*

And for their main MoE family: *"The model fits when RAM is at least the experts
plus about 10 GB"* — 34 GB of experts for the smallest pack, **37.6 GB total**.
A smaller card does not lower it: *"A bigger graphics card makes it faster and
does not lower the RAM needed."*

So Strata running "even on 8 GB cards" is real, and it is a *VRAM* claim. The
host still needs 37–128 GB. Their low-RAM mode (`--low-ram`) maps experts from
disk for a 32 GB machine — 32 GB, not 8.

**The honest target is therefore not "less than 8 GB of RAM". It is "less RAM
than Strata needs for the same model".** Comparing our RSS against 8 GB would
have been a comparison against a number Strata never claimed, which is the kind
of inverted framing that makes a result look better than it is.

## 2. The lever that was disconnected

Our expert arena is `n_slots × slot_bytes`, and `n_slots` came from
`expert_slot_fraction` (`src/moe/physical_store.cpp:64`). That fraction was
supposed to be the trade: hold fewer experts in RAM, stream the rest.

It was not connected to `--ram-mb`. The budget clamped `arena_cap`, but the
planner sized the expert pool with a **hardcoded 0.25** whatever the budget
said (`src/vm/engine.cpp`, the `moe_est` branch). Measured on a 12-layer /
32-expert / 335 MiB fixture:

| budget | fits | resident | streamed |
|---|---|---|---|
| 512 MiB | yes | 528.25 MiB | 0.00 MiB |
| 16 MiB | **no** | 528.25 MiB | 0.00 MiB |

A 32× difference in budget, an identical residency claim. The only thing the
budget did was change the word "fits". That is not a conservative estimate, it
is the question left unanswered.

After deriving the fraction from the budget (`spare = budget − KV − scratch −
backbone`, then `frac = spare / (experts × 1.25)`, floored at the store's own
`n_experts_used×2+4` slot minimum):

| budget | fits | frac | resident | streamed |
|---|---|---|---|---|
| 32 MiB | no | 0.031 | 135.91 MiB | 313.88 MiB |
| 128 MiB | yes | 0.031 | 135.91 MiB | 313.88 MiB |
| 256 MiB | yes | 0.316 | 251.13 MiB | 221.70 MiB |
| 512 MiB | yes | 0.948 | 507.13 MiB | 16.90 MiB |
| 1024 MiB | yes | 1.000 | 528.25 MiB | 0.00 MiB |

`moksha_open()` builds the store from `plan.expert_slot_fraction_used` — the
same `ArenaPlanResult` that `moksha_plan_memory()` returns — so the report
cannot describe a cache the process does not have. Gate AA (5 checks) asserts
the variation, the monotonicity, the floor, and that an explicit `--slot-frac`
still wins.

## 3. What the process actually touches

Gate AA also records the physical side, per budget, in a fresh process.

**CORRECTION (this table used to be wrong, and misleading in our own favour).** The
previous version read a flat ~64.7 MiB peak RSS across a 32x range of budgets and
concluded, in bold, that "RSS does not track the plan". That conclusion was an artefact
of the measurement: budgets of 32 and 36 MiB do not open at all on the fixture, and the
harness reported the RSS of a process that had never loaded anything. A refusal has a
*lower* peak than a working run, so the table read as "memory does not respond to the
budget" when it meant "the run died".

Re-measured with `rss.sh` (repo root), which refuses to report a number for a run that
produced no output — `./rss.sh --selftest` asserts exactly that, and `make check` runs it:

| budget | planned arena | actual peak RSS | ran? |
|---|---:|---:|---|
| 68 MiB  | 68.0 MiB  | 70 MiB | yes |
| 90 MiB  | 90.0 MiB  | 72 MiB | yes |
| 128 MiB | 112.3 MiB | 82 MiB | yes |
| 200 MiB | 112.3 MiB | 85 MiB | yes |
| 400 MiB | 112.3 MiB | 86 MiB | yes |

Two things are true:

- **The arena is reserved at the budget, not committed.** RSS tracks the budget
  monotonically (70 -> 72 -> 82 -> 85 -> 86 MiB) and sits well under the reservation,
  because `vm_alloc` maps without `MAP_POPULATE`. We do not pay for arena we never fill.
- **RSS does track the plan**, to within a few MiB, down to a 68 MiB budget. The
  residual above ~112 MiB is the arena's touched set, not a detached prefetch ring.

So the accurate statement today is: **the plan follows the budget and the resident set
follows the plan.** Nothing here is a measured win against Strata, and this document does
not claim one.

## 4. Why "beat Strata on RAM" is not yet answerable

A comparison needs the same model, the same context, and the same quality. We
have none of the three wired up:

1. **No trained checkpoint.** There is not one `.gguf` in this repository. Every
   number above is a synthetic fixture, which is fine for proving the *planner*
   behaves, and useless for claiming a memory-per-quality win. This is the same
   blocker as M8, M10 and the Gate V quality gap.
2. **No quality measurement on the streamed path.** Holding 3.1% of experts and
   streaming 313 MiB of 335 changes what the model *is*, not just how fast it
   runs. Without a ppl or task number the "lower RAM" claim has no denominator.
   Gate Q already established the same thing for the sidecar plane: p0-only mode
   moves logits, so it is an accuracy trade, not a free win.
3. **Strata's packs are not our packs.** Their 37.6 GB is a specific quantisation
   of a specific model; ours would be a different file. Comparing `bytes
   resident` across different quantisations is not a comparison.

## 5. What would actually make us win, in order of leverage

1. ~~**Budget-aware prefetch ring.**~~ **DONE** — `MOKSHA_PREFETCH_SLOTS` was
   replaced as the default by a depth the budget buys (Gate AB). Measured on a
   streamed dense fixture: 2 slots 68.8 ms vs 6 slots 42.1 ms for 16 steps
   (1.63×) at +4 MiB, and the deep ring issues *fewer* read-aheads (6 vs 79)
   because it holds more layers in flight. Strata's docs report that a deeper
   read-ahead "did not help" them; it helps us, because our experts live in RAM
   and disk rather than VRAM. See `docs/STRATA_HEAD_TO_HEAD.md`.
2. **A quality yardstick.** No ppl tool, no KL tool, no fixed evaluation set. Until
   that exists, every RAM/speed number here is unfalsifiable and cannot be
   compared to Strata's published KL and top-1 tables. Highest leverage item in
   the repository for RAM work specifically, because the whole premise of
   trading RAM for streaming is a quality question.

3. **Per-layer, not global, slot counts.** The arena is uniform across layers
   while expert activation is not. A layer that uses 4 of 32 experts needs 4
   slots, not a share of a global pool. This is where a real byte win against
   Strata's "all experts in RAM" is available, and it is a design change, not a
   flag.
4. **Then measure against Strata properly**: same model family, same
   quantisation, both at a quality parity point, reporting `bytes resident` and
   `ppl` together. Until that exists, any "we beat them" statement is unfounded.

## 6. Ranking

| | Strata | Moksha (today) |
|---|---|---|
| Min host RAM, 35B-A3B class | 32 GiB (`--low-ram`), 37.6 GB typical | **not measured on a real model** |
| Min VRAM | 6–8 GiB | N/A (CPU) |
| Mechanism | experts mmap'd from SSD, or all in RAM | expert slots in arena, rest streamed by the paged store |
| Budget-aware residency | yes (pack names encode host RAM) | **yes as of this change** (was: hardcoded 0.25) |
| Budget-aware prefetch | tested deeper read-ahead, "did not help" | **yes** — depth bought from the budget, 1.63x measured (Gate AB) |
| Quality at minimum RAM | documented per pack | **unmeasured** |

The one row where we can honestly claim to have moved is budget-aware
residency, and it moved from *absent* to *present and gated*, not from *worse
than Strata* to *better*.
