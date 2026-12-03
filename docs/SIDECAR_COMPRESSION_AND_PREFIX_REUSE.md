# Sidecar compression + prefix reuse: what the code supports and what it doesn't

Status: **investigated, one negative result, no shipped code.** Two things are recorded
here that changed decisions: prefix reuse is unsound past a single rewind, and the
sidecar has no compression by design.

---

## 1. Prefix reuse is unsound for chained rewinds (measured)

The goal was gap **K5**: `moksha-serve` calls `moksha_reset_kv()` before every prefill
(`openai_server.cpp:356` original), so a client sending the same long prompt repeatedly
pays a full prefill each time. A rewind API was implemented on top of the existing
`KvCache::rollback_to()` and driven from the server.

**What worked.** A single rewind is exact, and the saving is large:

| | avg request (≈590-token prompt, 8 new tokens) |
|---|---|
| `--no-prefix-cache` | 9868 ms |
| prefix reuse | **461 ms** |

21.4× faster, byte-identical output, on repeat requests.

**What did not work.** Chained rewinds diverge. Engine-level harness (`pf4.cpp`),
three requests in sequence exactly as the server issues them:

```
case1 chained-divergence  max|diff|=5.625e+00  argmax 4492/6936  MISMATCH
case2 pure-append         max|diff|=0.000e+00  argmax   same    EXACT
```

- **Single rewind, then diverge: exact.** `pf2.cpp`, five cases including
  `cut == n_prompt-1`, reuse-longer-than-tail, and the exact shapes the server produced
  (`cut=20 la=30 lb=33`, `cut=30 la=30 lb=43`): all `max|diff| = 0.000e+00`.
- **Decode, then rewind, then re-prefill: exact** (`pf3.cpp`).
- **Pure append (chat pattern, prompt only grows): exact** (`pf4.cpp` case 2).
- **Second rewind in a chain: divergent.**

So `rollback_to()` is correct for one rewind and leaves some state that a second rewind
does not restore. The suspect is per-layer/ring bookkeeping that `cur_pos_` alone does
not describe — the same class of bug as the historical slot-window stride defect noted
in `kv_cache.h`. **Not fixed, and the server change was reverted** rather than shipped
with a mode that silently alters output.

### What is safe to ship if this is revisited

The pure-append case is exact and is what chat actually does: turn *n+1*'s prompt is
turn *n*'s prompt plus the previous answer plus the new message. That covers the dominant
TTFT cost without ever needing to diverge from the resident prefix.

Implementation sketch, for whoever picks this up:

1. Keep a strict append-only prefix: if the new prompt does not have the resident
   sequence as a **prefix**, reset. Never partially overwrite.
2. Record exactly one thing: the token ids that were attended. Re-sync against
   `moksha_seq_len()`, never against a counter, because speculative verification commits
   positions the request never emitted.
3. Delete the resident prefix's last token before generating, so the tail is always
   non-empty. `moksha_prefill` rejects `n_tokens == 0`, and a fully-shared prompt
   otherwise leaves the logits buffer stale — that was the first bug found, and it
   presents as "identical output" until the prompt is repeated verbatim.
4. Gate on a `prefix_rewindable()`-style predicate: GDN layers, MoE and stateful ARD
   must be excluded (recurrent state and routing history are not reconstructible).

### A related finding

`--slot-count` (multi-sequence batching, measured 3.30× at B=4) is **not exposed by
`moksha-serve`** at all, and batching does not need any of the above: the KV is split
into disjoint windows up front rather than rewound. It is the safer path to the same
kind of win, and it also helps the separate-drafter case, since a draft model and a
target model need two contexts co-resident.

---

## 2. The sidecar needs no training, and no calibration either

The question was whether the `.moksha.bp` sidecar needs training to reach the low-bit
formats. It needs **neither training nor calibration**, because of how it is
constructed.

`moksha-pack` is **not a quantiser**. `docs/BUILD_ROADMAP.md` and `bitplane_pack.h`
describe it as lossless re-layout: scattered `(gate, up, down)` expert slices become one
4096 B-aligned contiguous record per `(layer, expert)`, optionally split into a
Plane-0 MSB / Plane-1 LSB pair for `Q4_0`/`Q4_K`. Nothing is rounded, so there is no
approximation to calibrate away.

Calibration is only needed to **change** the numeric format (for example, turning a Q4_K
checkpoint into `PTQ1_0`). That is a different tool, and naive round-to-nearest there is
destructive — see the measured table in `docs/OPTIMISATION_GAPS.md` §4b (Q4_K 7.95 %
relative weight RMSE vs `PTQ1_0` 76.4 %). Gradient-free scale/shift fitting would fix
that and needs no backprop, but it is a *new quantiser*, not a sidecar feature.

**So: the sidecar needs nothing. A future re-quantiser would need calibration. Neither
needs training.**

---

## 3. Corrections to the MoE residency paper list (verified)

Titles checked against `arxiv.org/abs/…`. Four of the fourteen had no confirmed title.

| # | Verified title | arXiv | Verdict for this engine |
|---|---|---|---|
| 1 | MoE-Infinity: Offloading-Efficient MoE Model Serving | 2401.14361 | **Already have the equivalent.** `expert_policy.cpp` ranks by activation heat + temporal lease; Gate J measured 30 % fewer cold reads, 50.3→35.3 MiB. Difference: MoE-Infinity keys on request traces, we key on live router mass. |
| 2 | HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference | **2411.01433** (confirmed) | **Mechanism already present.** Key insight is "replace a cache-miss expert with a low-precision copy". Our sidecar's Plane-0/Plane-1 split is exactly a two-precision expert, and `--bp-tail-thresh` routes the cold tail to Plane-0 only. Difference: HOBBIT chooses per-expert dynamically; we choose per-plane by threshold. Worth comparing bounds. |
| 3 | HybriMoE: Hybrid CPU-GPU Scheduling and Cache Management for Efficient MoE Inference | 2504.05897 | Blocked — no GPU scheduling path until Vulkan §3.3 lands. |
| 4 | DAOP: Data-Aware Offloading and Predictive Pre-Calculation | 2501.10375 | Adjacent to our lookahead prefetch; predictive *pre-calculation* (partial compute before load completes) is genuinely new to us. Medium priority. |
| 5 | BuddyMoE: Exploiting Expert Redundancy to Accelerate Memory-Constrained MoE Inference | 2511.10054 (confirmed) | **New mechanism.** On prefetch miss, substitute a *similar already-resident* expert instead of fetching or dropping. Our admission control drops (streams transiently); this substitutes. Would need an expert-similarity table. |
| 6 | **Enabling MoE on the Edge via Importance-Driven Expert Scheduling** (SMoE) | **2508.18983** (was "search") | **Highest-value new item.** See §4. |
| 7 | Not All Experts Are Equal: Efficient Expert Pruning and Skipping for MoE LLMs | *(still unverified)* | Offline artefact — different model file. Low priority. |
| 8 | EAC-MoE: Expert-Selection Aware Compressor for MoE LLMs | **ACL 2025**, pp. 12942–12963 (venue confirmed; no arXiv id found) | Offline. Note it is cited by SSD-LLaMA and HDA-MoE as the reference for router-aware compression. |
| 9 | QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models | 2310.16795 | Custom format, needs its own kernels. We already ship `PTQ1_0`/`Q1_0` at 1.12–1.75 b/w. Low priority. |
| 10 | PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU | 2312.12456 | Hot/cold **neuron** locality, not experts. Our ARD found 0/7128 exact-zero panels in a dense FFN, so the dense analogue of this does not transfer. Dense models: closed. |
| 11 | PowerInfer-2 | *(still unverified)* | Mobile reference; no action. |
| 12 | LLM in a Flash: Efficient LLM Inference with Limited Memory | 2312.11514 | **Already the design.** Flash-aware contiguous reads == our 4096 B-aligned coalesced records. Confirms rather than adds. |
| 13 | SSD Offloading for LLM MoE Weights Considered Harmful in Energy Efficiency — **IEEE CAL 24(2):265–268, 2025, not arXiv** | — | Caution flag only: up to 12× per-token energy vs HBM. Worth quoting in docs; no code. |
| 14 | DeepSeek-V3 Technical Report | 2412.19437 | Architecture reference; we already support MLA + MTP. |

---

## 4. The one paper in the list that changes what we should build

**SSD-LLaMA** (found while verifying #13, arXiv:2609.18110) is the closest published
system to this engine, and it contains one mechanism we do not have:

> Expert packs are stored as a single contiguous block per expert, and **lossless rANS
> compression reduces physical SSD traffic from 8.89 to 5.93 GB per generated token — a
> 33.2 % reduction** — decompressing in VRAM at 0.54 s/token versus 0.93 s/token just to
> read uncompressed. Reported 1.03 tok/s on trillion-parameter Kimi-K2.7-Code, RTX 5090
> + 32 GB RAM.

Why this matters here: it is **lossless**, so it needs no calibration, no training, and
no model change — the three constraints we have been treating as binding. And our sidecar
is already the right shape: one contiguous 4096 B-aligned record per expert, which is
exactly the unit a block compressor wants.

It is not free: rANS needs a decoder in the hot path, and our current kernels read
records straight from a mapped file. A CPU-side rANS decode would have to beat the I/O it
saves (their number says it does: 0.54 vs 0.93 s/token). On a laptop with a slower SSD the
ratio gets *better*, not worse.

**Recommendation:** this is a better next target than either prefix reuse or Belady
eviction. It is a pure byte reduction on the path we already own, it is lossless, and the
prior art is a working system with numbers.

---

## 5. Things still not done

| Item | State |
|---|---|
| Batching (`--slot-count`) into `moksha-serve` | not started; safest remaining win, 3.30× measured at the engine |
| Separate drafter GGUF (`--model-draft`) | not started; needs two contexts, unblocked by batching |
| Calibration pass for a future re-quantiser | not needed for the sidecar; needed only to change formats |
| ARM CI Gate J J7 bound | still a fixed 2 % absolute threshold; flagged as *to do when ARM hardware is available* |
| Elaborate prefix-reuse server integration | reverted; see §1 |
