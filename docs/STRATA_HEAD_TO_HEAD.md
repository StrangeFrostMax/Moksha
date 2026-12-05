# "Strata doesn't use our hacks, so we can do better"

That was the hypothesis for this work. I checked it against Strata's own
documentation, and it does not hold up — **Strata uses almost all of the same
mechanisms, and publishes public accuracy numbers for each one.** The framing
that survives is narrower and harder, and it is the one worth pursuing.

This matters because the attractive version of the argument leads straight to a
trap: ship our features with no yardstick, show a speed number, and call it a
win. Strata's docs make that trap visible, because they show what happens to
accuracy when each of those features is switched on.

---

## 1. The mechanisms, side by side

Read from `docs/QUANTS.md`, `docs/MODELS.md` and the README of
github.com/Niko1221/Strata (v0.2.27), not inferred.

| Mechanism | Strata | Moksha | Who is ahead |
|---|---|---|---|
| Expert residency in host RAM | yes, **all experts** by default; `--resident-budget-gib` for a partial budget | expert slot fraction in a static arena — **now budget-derived** (Gate AA) | us, marginally: our budget picks the fraction |
| Stream experts from SSD | yes, `--low-ram`, paged reads | yes, `PhysicalStore` + paged async DMA | par |
| Read-ahead depth | "a deeper read-ahead … did not help" — they **tested and rejected** it | ring depth 2→6 bought from the budget, **1.63× on a streamed fixture** (Gate AB) | **us** — they found no gain, we found one. Cheapest genuine edge in this table |
| KV compression | 8-bit K/V measured; "2-3-bit packs" mentioned | ROTO4 4-bit + **SEAL4 block-mean** (17.85× dot-error reduction at a dominant mean) | **us** on paper, unproven in practice (see §3) |
| Skip a low-ranked expert | `STRATA_ROUTE_TAIL_SKIP` — **off by default since 0.2.17** | resident substitution / policy gating | them; and note they *retired* it |
| Read experts unbuffered on prompt | `STRATA_PROMPT_DIRECT=1`, opt-in, 152→315 tok/s at 4K, but −38% on one case | not implemented | them |
| Prefetch usefulness gate | signal published, gate not closed | `prefetch_slots_used/issued` published, nothing gates on it (`docs/STRATA_REVIEW.md`) | par — both deliberately stopped short |
| **Fused dequant-attention kernels** | yes: "code read directly by fused dequant-attention kernels" | not implemented | **them, and this is the big one** |
| Speculative decode | MTP drafts, 5.8 ms/window | ARD / `--spec` | them at the moment |
| Public accuracy yardstick | **KL + top-1 vs Q8_0 + ppl on a fixed 5,000-position set, per quant, per backend** | **none. No ppl tool, no KL tool, nothing** | **them, decisively** |

## 2. Three things their docs do that ours do not

**They measure each knob and keep it off when it does not pay**, with the number
attached. Their MMQ kernels are opt-in with *"mean KL 0.095 / median 0.0027
against FP16's 0.081 / 0.0047 — a better median everywhere, a worse mean on
Q4/Q5, so it stays opt-in."* That is a one-line example of exactly the discipline
we keep rediscovering the hard way.

**They measure per prompt shape, not per average.** `STRATA_PROMPT_DIRECT=1`
gives +8% on a 6K document and **−15% on a 4K prompt**, +38% to −38% depending on
what the file cache already holds, *"so it stays opt-in."* A single averaged
number would have shipped it and been wrong on half the cases.

**They measure quantisations against a fixed reference for quality and keep the
table.** Their per-quant table is the thing our repo simply does not have.

## 3. The accuracy point, which cuts against us

Our newest feature (SEAL4) is the clearest example. It reports a 17.85×
reduction in dot-product error at a mean-dominated block — measured on a
**synthetic fixture with no trained weights behind it**. Strata would report
that as a KL delta and a top-1 agreement figure over 5,000 real positions.

We cannot. There is no checkpoint, no ppl tool, and no KL tool in this
repository. So right now the honest status of every quality-affecting knob we
have is: *the mechanism is proven, the effect on the model is unmeasured.*

If we ship several of those at once and quote a speed number, we are not
"beating Strata" — we are running an unmeasured configuration faster. Their own
route-tail-skip entry is the cautionary tale: it gave +4–10% decode and cost KL
**0.056 → 0.086**, and they turned it off by default. A knob that is fast and
silently worse is not a feature.

## 4. Where we can genuinely win

Ranked by (size of the prize × how sure I am it is real).

1. **Budget-derived ring depth — done, gated, measured.** Their docs say a
   deeper read-ahead did not help. Ours measurably did: 68.8 ms → 42.1 ms for
   the same 16 steps at +4 MiB, and the deep ring also needs *fewer* read-aheads
   (6 vs 79) because more layers are in flight. Their conclusion was probably
   shaped by their GPU-resident-expert layout, where read-ahead has little to
   overlap. This is a real, cheap, measured edge on the CPU/SSD path.
2. **The quality yardstick nobody has built here.** Not glamorous, and it is the
   single highest-leverage item in this document: without it every claim below
   is unfalsifiable, and we cannot even tell when we have broken something.
   It needs a checkpoint plus a fixed evaluation set, reporting top-1 agreement
   and KL against a higher-precision reference — the same shape as theirs, so
   the comparison is apples to apples.
3. **Fused dequant-attention kernels.** This is where Strata's speed actually
   comes from, and where our KV modes will show their real value. It is a large
   job. It is also the difference between "we store KV in 4 bits" and "we read
   KV in 4 bits", and only the second one is a speed win.
4. **Budget-aware residency — done** (Gate AA). It matches what they do rather
   than beating it, but it was genuinely broken before: a 32× budget difference
   produced the same residency claim.
5. **Then, and only then, a head-to-head on the same model file**: same
   quantisation, same context, both at quality parity, reporting `bytes
   resident`, `tok/s` and `KL` together. Anything less is not a comparison.

## 5. What I am not claiming

- Not that we are faster. We have no tok/s on a real model at all.
- Not that we use less RAM. Same reason; our numbers are synthetic fixtures.
- Not that SEAL4 is better KV compression. It is a measured codec property
  awaiting a model to prove it on.
- Not that their "read-ahead did not help" finding is wrong. It is a finding
  about *their* memory layout; ours differs, which is why ours measured
  differently.

One row in §1 genuinely favours us, one is decisive in their favour, and the
rest are par or unmeasured. That is the real scoreboard.
