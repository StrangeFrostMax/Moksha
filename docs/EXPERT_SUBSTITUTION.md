# Resident expert substitution (Gate N)

Status: **implemented, gated, OFF by default.** Not bit-exact — read §1 before enabling.

---

## 1. What this is, and the one thing you must know first

When a routed expert is not in the cache, Moksha normally pays for it: it either evicts a
resident expert and reads the missing one from disk, or (under the admission veto) streams
it transiently. **Resident substitution refuses to pay.** If a functionally similar expert
is already resident, it computes with *that* expert's weights instead.

That means the arithmetic changes, so **logits change**. This is the only MoE feature in
Moksha that violates the engine's bit-exactness contract, and it is the reason it is:

* **off by default** (`expert_substitution_floor = 0.0f`),
* **off unless explicitly requested** (`--expert-substitute <floor>`),
* **excluded from the Gate B determinism claim**, which still holds with the feature
  compiled in but disabled,
* **asserted to be inactive** by `moksha_default_config()`.

Do not enable it by default. It is a quality-for-latency trade, not a free win.

## 2. Why it attacks the measured problem

`docs/BATCHED_MOE.md` records the finding that motivated this: batching MoE produced
**645 expert acquisitions against 501 serial (+28% misses)**, because independent sequences
route to disjoint experts, so the union of their demands exceeds either alone. Dense
batching pays off by sharing weight reads; MoE cannot, because there is nothing shared.
That result said, in as many words, that *selection* — not fewer passes — is the lever.

Substitution is that lever. It does not reduce how many experts are asked for; it reduces
how many of those requests have to touch the disk, by answering them from experts that are
already there.

## 3. The two gates

An incoming miss is served by a resident expert only if **both** hold.

**Importance gate** (`.h`, `substitution_max_weight_ratio`, default 0.15).
The expert's router weight must be at most 15% of the strongest weight in the same routing
decision. This is the half that bounds the error: an expert's contribution is
`weight × activation`, so substituting an expert carrying 2% of the gate mass can perturb
the token's output by at most that share of one expert's contribution. Substituting a
top-1 expert is a different proposition entirely and is never done. This is the part of
SMoE's mechanism that a naive implementation gets wrong.

**Similarity gate** (`--expert-substitute`, default off, `similarity_floor`).
The best resident candidate's cosine similarity to the missing expert must clear the floor.
Default suggestion in code is 0.90 (~25°), but see §6 — that number is a policy knob, not a
measured constant.

## 4. How similarity is computed

One 512-float (or `d_model`) vector per expert, built once at `open()`:

```
signature[e][d] = (1/rows) · Σ_r W_up[r][d]
```

For input `x` the expert's pre-activation is `W_up·x`, whose `d`-th sensitivity is
`Σ_r W_up[r][d]`. Two experts with parallel signature vectors respond to the same input
coordinates with the same gain — they occupy the same region of function space. Two experts
with orthogonal signatures have no systematic relationship, which is what makes them safe to
*reject*. The mean is taken **across rows**, deliberately: a mean down each row would only
say "do these two share an average bias", which is not the question.

This is a first-order, gradient-free filter. It cannot certify that two experts are
interchangeable; it can only reject the ones that are obviously unrelated.

Cost: one `pread` + dequantise sweep over every expert's up matrix at load — the same bytes
the first token would have read anyway. `moe_large` (210 MB, 24×32 experts) takes well under
a second.

## 5. Correctness: how it is actually verified

The interesting problem is that a random-weight fixture **cannot** validate this. Any change
in the logits there proves nothing, because there is no ground truth for what the change
should be.

So Gate N uses a fixture with **byte-identical expert twins** (`moksha-genmodel … moe-twins`,
`SynthModelSpec::twin_experts`): expert `2k+1` is a bit-for-bit copy of expert `2k`. Every
expert therefore has a similarity-1.0 partner. In that world substituting an expert for its
twin is not an approximation, so **the logits must not move by a single bit** — and if the
store hands the kernel the wrong expert's pointers, wrong slice offsets, or the accumulator
the wrong expert id, they will.

Measured, `tests/test_gateN_expert_substitution.cpp`:

| Check | Result |
|---|---|
| N2 twin substitution, 24 decode steps | **44 substitutions, logits bit-identical (0.000e+00 over 259 values)** |
| N6b twin substitution, **prefill only**, ratio 0.15 | 391 scans, **73 substitutions** — the prefill path is not exempt from the gate (see §7 bug 0) |
| N3 physical misses | **52 → 20 (−61.5%)**, cold I/O removed by construction |
| N4 importance gate at 0.0 | 0 substitutions, **0 scans** — gate proven live, not silently dead |
| N5 similarity floor at 1.001 | 52 scans, **0 hits, 52 rejections** — floor proven live |
| N6 random weights, floor 0.5 | 40 scans, **0 hits** — refuses when no redundancy exists |
| N7 64-step run | substitution keeps firing, pool keeps evicting (no lease leak) |
| N8 two disabled runs | identical logits |

N4/N5 exist because this codebase has already shipped a silently dead policy branch: the
admission veto once keyed on a flag that was hardcoded true, so it could never fire, and a
zero-delta gate measurement was the only thing that caught it. Every new policy gate here is
proven by a non-zero counter delta.

## 6. Honest results — including the negative one

### On the available fixtures

`moe_large` is generated with `fill_deterministic_weights`, i.e. **random weights**. Expert
similarity there is pure sampling noise:

| Quantity | Random-vector theory (d=512) | Measured on `moe_large` |
|---|---|---|
| pairwise cosine p99 | 0.103 | **0.1034** |
| max over 23,808 pairs | ~0.177 | **0.1892** |
| per-expert best match, median | 0.089 | **0.0886** |

The estimator reproduces theory to three decimals, so the measurement is sound — and it says
there is **nothing to substitute**. With a generous 0.30 floor: `0 hits in 213 misses`. With
0.12: `0 hits in 9 scans, 9 rejects`. That is the correct answer, and it is the reason this
feature cannot be sold as a general win on synthetic fixtures.

### On the twin fixture (upper bound, not a real model)

* serial path: `subs=61/69`, misses 111 → 92 (−17%), cold 23.41 → 19.41 MiB
* batched path: `subs=19/223`, misses 223 → 204 (−8.5%)

Both understate what the twin fixture could give (every expert has a perfect partner), because
the partner must also *happen to be resident at the moment of the miss*. With a 1–4 slot pool
per layer it usually is not. **Pairing density × pool residency is the ceiling**, and that
product is a property of the checkpoint, not of this code.

The batched number is also the **worst case for the mechanism**, not the best: substitution
can only fire where a miss occurs, and the batched path has the *lowest* hit rate by
construction (13 hits vs 2961 serial). A larger batch both increases the miss count — the
original problem — and increases the pool of resident experts available to answer it, so the
two effects move in opposite directions and only a real checkpoint can settle which wins.

### Regime caveat (why a real checkpoint may show nothing)

On a real checkpoint this feature can only ever fire in the **PAGED_ASYNC** regime. If the
whole file fits the RAM budget, `auto` resolves to RESIDENT, every expert is mapped, no
acquisition can miss, and there is nothing to substitute for. Enabling substitution there is
now refused up front with an explicit message rather than silently building signatures and
reporting zero hits:

```
[moksha] expert substitution inactive: model is fully resident (no expert misses exist to
substitute for). Use --regime paged to measure it.
```

This also avoids paying a full read pass over every expert's up matrix for signatures no call
site would consult.

### What is NOT measured

**No trained MoE checkpoint was available in this environment.** Every number above is from a
synthetic fixture. Whether real experts are redundant enough for a 0.90 floor to fire at a
useful rate is **an open question**, and the literature answer (SMoE reports >60% cache hit)
has not been reproduced here. Treat the mechanism as built and verified, and its benefit as
unmeasured on real weights.

## 7. Bugs this work found and fixed

0. **The importance gate was silently disabled on the entire prefill path** (found in a
   post-merge audit, fixed here). `execute_moe_prefill_layer_major` acquires **one expert at a
   time** with `count == 1`, and passed that expert's own maximum weight as the gate's reference.
   Inside the store, `max_w` is then the max over a one-element array, i.e. `w` itself, so the
   test `w > ratio * max_w` reduces to `w > 0.15 * w` — true for every positive weight. The gate
   rejected **every** prefill miss while decode substituted normally, and only decode was ever
   measured, so nothing caught it.

   Measured on the twin fixture, prefill-only, at the documented default ratio 0.15:

   | | scans | hits |
   |---|---|---|
   | before | **0** | **0** |
   | after | 391 | **73** |

   The reference is now an explicit `gate_reference_weight` argument that the prefill path
   computes over *every token in the chunk*, because that is what "the strongest weight in this
   routing decision" means. Gate N `N6b` locks it: it runs prefill only (no decode step) and
   fails with the exact diagnosis if the reference goes back to being self-referential.


1. **`PhysicalStore::init` did not admit `enable_substitution`** into its policy-init
   condition. A substitution-only configuration fell through to the `else` branch, wiped the
   policy, and reported "signature build failed" — the feature was on and dead. Same class as
   the admission-veto bug. Fixed, and the condition now carries a comment saying why anything
   that can make the policy work belongs in it.
2. **Lease leak.** Substituted acquisitions charge a slot belonging to a *different* expert
   than routing asked for. The three `acquire`/`release` pairs in `moe_exec.cpp` released
   against the requested id, so the substituted slot's `lease_count` was never decremented and
   it became permanently un-evictable. `acquire_layer_experts` now reports
   `effective_ids[]` and all three sites release against it. Gate N7 guards it.
3. **Batched union passed no weights.** The batch path acquired the union of experts with
   `expert_weights = nullptr`, which silently pinned the importance gate shut (a zero weight
   can never clear `w > ratio · max_w`). It now carries the maximum weight each unique expert
   holds in any slot.
4. **INFLIGHT twins were rejected.** In a lockstep batch the twin is often being read in the
   same acquisition wave; requiring `READY` discarded those. The ordinary cached path waits on
   `INFLIGHT`, so substitution now does too.

## 8. Pre-existing issue recorded, not fixed here

**Physical miss counts are not reproducible run to run.** Six identical runs on unmodified
`main` (`d86aa7c`) give 39/40/41/40/41/40 misses while their logits agree bit for bit. This is
unrelated to substitution — it reproduces with the feature compiled out — but it means any
future gate that asserts an exact miss count will be flaky. Gate N therefore asserts
*results*, not counts.

## 9. Knobs

| Flag | Default | Meaning |
|---|---|---|
| (config) `expert_substitution_floor` | `0.0f` | cosine floor; **0 disables** |
| `--expert-substitute <f>` | off | same, from the CLI/server |
| `--expert-substitute-wratio <f>` | `0.15` | importance gate: max weight as a fraction of the strongest in the same decision; **0 disables** |

Telemetry: `policy_substitution_hits`, `policy_substitution_checked`,
`policy_substitution_rejects`; the CLI prints
`Substitution : hits N / scanned M | rejected K (NOT bit-exact when hits > 0)`.

## 10. Reproduction

```bash
make
build/bin/moksha-genmodel /tmp/t/moe_twins.gguf moe-twins
build/bin/test_gateN_expert_substitution        # part of `make check`

# manual A/B on the twin fixture
build/bin/moksha --model /tmp/t/moe_twins.gguf --ram-mb 180 --regime paged \
  --max-tokens 32 --expert-substitute 0.99 --expert-substitute-wratio 1.0
```

## 11. References

* **SMoE** — *Enabling MoE on the Edge via Importance-Driven Expert Scheduling*,
  Zhu et al., arXiv:[2508.18983](https://arxiv.org/abs/2508.18983). Substitutes low-score
  active experts with similar GPU-resident ones; reports 48% lower decode latency and >60%
  cache hit. The importance gate in §3 is this paper's mechanism.
* **BuddyMoE** — resident-substitute on prefetch miss. Named for provenance; a verified
  citation is still outstanding and is deliberately not fabricated here.
