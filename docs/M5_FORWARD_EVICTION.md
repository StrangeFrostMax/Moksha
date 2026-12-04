# M5: forward (next-use) expert eviction — built, gated, and honestly bounded

Register row **M5** was `MISSING`, described as *"Belady / next-use eviction … A forward
predictor + 16-token horizon. Paper: 2.1× fewer copies, lossless."*

**What was actually missing was smaller than the row implied.** The engine already predicts the
near future: `issue_fate_lookahead` (`engine.cpp:1862`) computes the experts of layers `cur+1`
and `cur+2` from the current residual and feeds them to `prefetch_experts_async` and
`admit_lookahead`. But `ExpertPolicy::victim_cost` is entirely backward-looking — heat EMA,
lease, read age — so a slot holding a **predicted** expert could be evicted moments before the
layer that needed it ran. The lookahead could prefetch something and then immediately lose it.

M5 is the missing connection between the two, not a new predictor.

---

## 1. What was built

| Piece | Where |
|---|---|
| `enable_forward_victim(horizon)` + `record_prediction(layer, ids, n, tick)` | `src/moe/physical_store.{h,cpp}` |
| Prediction filter in the victim scan | `physical_store.cpp`, `alloc_victim_slot` |
| Lookahead now votes on eviction | `engine.cpp`, `issue_fate_lookahead` |
| Policy bit 3 (`expert_policy_mask & 8`) | `engine.cpp` open path |
| Counters `policy_forward_scanned` / `policy_forward_protected` | `include/moksha.h` |

Design decisions worth stating:

* **A separate filter, not a term in `victim_cost`.** That key was tuned against measurements
  (its own comment records that giving the lease its own high bit regressed eviction
  411→443 misses). Adding a term would silently invalidate those numbers. Skipping predicted
  slots before the comparison leaves the v1.6 key bit-identical for everything else.
* **Horizon 2 ticks.** The lookahead covers `cur+1..cur+2`, i.e. one or two MoE layers away. A
  longer horizon pins slots on a prediction that has already been consumed.
* **Off unless bit3 is set.** With it clear, `pred_tick_` is null, the branch is dead, and Gate T
  asserts the counters stay at zero — so the default path is provably unchanged.

---

## 2. Measurements

Fixture: `moksha-genmodel … moe-large` (24 layers, 32 experts, d=512). Fixed 128-token prompt,
200 greedy decode steps. `--expert-policy` slot fraction forces paging; arena budget 900 MiB so
the slot count, not the arena, is the limit.

**Miss counts are deterministic** — three repeats of each arm gave byte-identical hit/miss
counts, so these differences are real, not sampling noise. tok/s is *not* reliable on this
2-core sandbox and is reported only where the direction matches the miss count.

| slot frac | mode | hits | misses | Δ misses | tok/s |
|---|---|---|---|---|---|
| 0.10 | off | 7663 | 3095 | — | 51.9 |
| 0.10 | heat (bit1) | 7880 | 2878 | **−7.0%** | 44.6 |
| 0.10 | **fwd (bit3)** | 7746 | 3012 | **−2.7%** | 47.7 |
| 0.10 | heat+fwd | 7853 | 2905 | −6.1% | 48.1 |
| 0.20 | off | 8569 | 2189 | — | 54.3 |
| 0.20 | heat (bit1) | 8549 | 2209 | **+0.9% (worse)** | 58.2 |
| 0.20 | **fwd (bit3)** | 8690 | 2068 | **−5.5%** | **64.5** |
| 0.20 | heat+fwd | 8582 | 2176 | −0.6% | 64.7 |
| 0.35 | off | 9289 | 865 | — | 91.4 |
| 0.35 | fwd (bit3) | 9274 | 880 | **+1.7% (worse)** | 90.5 |

Mechanism verified live at 0.20: `fwd_prot=38079` protections across `fwd_scan=895` scans with
bit3 set, and **both counters exactly 0** with it clear.

### The synthetic gate fixture (Gate T)

On the 8-layer × 16-expert fixture with 20% residency: **misses 204 → 137 (−32.8%)**, logits
bit-identical. A stronger effect than any real-ish model showed, which is itself informative:
the synthetic fixture's routing is less structured, so a wrong eviction is more likely to be
re-fetched.

---

## 3. Honest reading

**The feature is wired and safe. It is not a proven win.** Three things bound the result:

1. **It is not uniformly positive.** It helps at 0.20 slots (−5.5%) and at 0.10 (−2.7%), and
   *hurts* at 0.35 (+1.7%). Belady is optimal only given a perfect future; a 2-layer lookahead
   is a local approximation. Where the working set nearly fits, predicting wrongly costs more
   than predicting nothing.
2. **The ceiling is the model's distinct-expert count.** On `moe-large`, 778 misses is close to
   the number of distinct experts touched in 200 tokens. Once the working set fits in the slot
   pool, every policy converges and there is nothing to save. That is why the effect is
   invisible at generous budgets and why the register's cited **2.1× on copies** is not
   reproducible here — that figure comes from a real trained MoE with a working set far larger
   than its cache.
3. **Heat ranking is not always the better baseline.** At 0.20 and 0.35 the shipped v1.6
   heat-ranked eviction is *worse* than the v1.5 LFU|LRU default (+0.9%, +8.8%). That is a
   finding about M1, not M5, and it is worth its own investigation — M1 is marked SHIPPED on the
   strength of "30% fewer cold reads, logits bit-identical" measured under different conditions.

**Conclusion:** M5 is a correct, gated, off-by-default mechanism whose benefit depends on
eviction pressure the fixtures barely create. It should not be enabled by default, and the
register's 2.1× claim should not be repeated as if reproduced.

---

## 4. Gate T (7 checks)

`tests/test_gateT_forward_eviction.cpp`

* **T1a/T1b** inert by default: neither counter moves with the bit clear
* **T2a/T2b** wired: scans and protections both non-zero with the bit set
* **T3** **residency-only**: logits bit-identical on vs off — the load-bearing assertion, since
  a feature that changed routing would invalidate every miss count above
* **T4** non-vacuous: the fixture really streams (misses > 0)

Verified to be able to fail: disabling the filter with `if (false && …)` makes **T2b** fail and
the gate exit 1; restoring it passes. A test that asserts "the mechanism ran" is only worth
having if it goes red when the mechanism is removed.

---

## 5. What would make this a real win

The measurement that decides M5 is not on any fixture in this repo — it needs a trained MoE
whose expert set is much larger than RAM, which is the same blocker as every other residency
result here. Until then the row stays **SHIPPED, OFF BY DEFAULT**, with the numbers above and
this document's caveats attached, rather than a citation.
