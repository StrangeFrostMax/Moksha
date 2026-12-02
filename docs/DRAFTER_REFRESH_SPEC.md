# Spec: Discard-Driven Offline Drafter Refresh (v3.1)

**Status:** Finalized v3.1 specification (incorporates non-overlapping chunk masks, `+1` causal token alignment, `log_z` pre-sampler partition function, and ephemeral-DEK crypto-shredding)  
**Scope:** Speculative decoding in **Moksha** (and any target LLM inference engine with a drafter/MTP adapter)

---

## 1. Goal

Reuse verified target computation that speculative decoding already produces. Every verify step computes the target's true hidden states and logits over a verified prefix. Log contiguous non-overlapping verified sequence chunks with exact first-reject boundary masks, periodically train/refresh a drafter offline, and promote it only if paired end-to-end throughput improves on the target hardware.

## 2. Non-goals

- No disk reads on the decode path. Disk is an offline training corpus, not a runtime lookup cache.
- No online (in-session) weight updates in v1.
- No change to output distribution. Verification remains exact (greedy argmax or lossless rejection sampling).
- No promotion based on offline acceptance rate alone.
- No cross-entropy training on rejection-sampled replacement tokens (see §3.5).

---

## 3. Components

### 3.1 Capture (Decode Path)

- Accumulates verified steps per sequence into a lightweight per-sequence staging slot and flushes **non-overlapping** chunks of up to `W` steps (default `W = 64`, or on EOS / eviction) into a lock-free in-memory ring buffer.
  - *Why non-overlapping chunks instead of per-verify sliding windows:* if mean accepted progress is ~3.2 tokens/verify, emitting a 64-token window on every verify step duplicates every `4.4–8.2 KB` hidden state ~20× in memory, disk, and training. Non-overlapping `W = 64` chunks with a 64-bit `reject_mask` write every verified step **exactly once** (`1×` write factor).
- A background writer thread drains the ring buffer to append-only encrypted disk shards.
- If the ring buffer is full, drop the chunk and increment an atomic drop counter (`capture_drops`). **Never block decode.**
- Capture is strictly **off by default** and subject to the privacy and crypto-shredding rules in §9.5.

### 3.2 Record Format (`DrafterSegment`)

Unit of storage is a **contiguous verified segment** of length `len` (`1 <= len <= W`, `W <= 64`):

| Field | Type | Notes |
|---|---|---|
| `seg_id` | `uint64` | Unique monotonic segment ID |
| `prev_seg_id` | `uint64` | Immediately preceding `seg_id` for the same `seq_id` (`0` if start of sequence; allows stitching cross-chunk rollouts) |
| `seq_id` | `uint64` | Sequence identifier |
| `start_pos` | `uint32` | Absolute sequence position of step `0` |
| `len` | `uint32` | Number of verified steps in this chunk (`1..64`) |
| `tokens` | `int32[len + 1]` | Verified token IDs covering `[start_pos .. start_pos + len]`. **Index contract:** `h[i]` at `start_pos + i` conditions on `tokens[0..i]` and predicts `tokens[i + 1]`; EAGLE/MTP step `i` fuses `(h[i], embed(tokens[i + 1]))` to predict `tokens[i + 2]` |
| `h` | `Q8_0` or `fp16 [len, d]` | Pre-LM-head hidden state per verified step (`Q8_0` halves footprint to `~4.25 KB/step` at `d = 4096`) |
| `topk_ids` | `int32[len, 32]` | Raw pre-sampler target top-32 token IDs per step |
| `topk_logits` | `fp16[len, 32]` | Raw pre-sampler target top-32 logits per step |
| `log_z` | `fp32[len]` | Exact pre-sampler full-vocabulary `logsumexp(logits)` per step (replaces `fp16 tail_mass` to avoid `fp16` underflow near `1.0` and caller temperature/penalty contamination) |
| `reject_mask` | `uint64` | Bit `i = 1` iff step `i` was the **first rejected position** of a draft verify step |
| `sibling_hit_mask` | `uint64` | Tree mode only: bit `i = 1` iff step `i` rejected on the primary branch while a sibling branch matched |
| `drafted_tokens` | `int32[len]` | Drafter's proposed token at step `i` when `(reject_mask >> i) & 1` (`-1` otherwise; diagnostic only, never a label) |
| `quant_hash` | `uint64` | 64-bit hash of target quantization configuration |
| `model_hash` | `uint64` | 64-bit hash of target weights and tokenizer |

**Invariant:** Unverified draft steps *after* a rejected position in a verify pass are **never** written into the staging chunk, because they were conditioned on a drafted token the target rejected.

### 3.3 Storage

- Append-only encrypted shards (`~256 MB` target size), accompanied by a compact `(seq_id, start_pos) -> shard_offset` index.
- Stores `h`, `topk_ids`, `topk_logits`, and `log_z` directly — **never** stores full-vocabulary logits and **never** re-executes the frozen `LM_head` at train time.
- Footprint per verified step (`d = 4096`):
  - `FP16 h`: `8,192 B + 128 B (topk_ids) + 64 B (topk_logits) + 4 B (log_z) + 8 B (tokens/draft) ≈ 8.4 KB/step`.
  - `Q8_0 h`: `4,352 B + 204 B ≈ 4.55 KB/step` (`~291 KB` per 64-token chunk).
- Retention: keep shards for at most the last `K` promotion cycles, bounded by hard TTL crypto-shredding (§9.5).

### 3.4 Training Data Mix

- **Live verified segments (`85–90%`):** Contiguous verified traffic chunks containing both accepted positives and `reject_mask` boundary positions.
- **Target-generated canary set (`10–15%`):** Target outputs on a representative prompt suite formatted with the production chat template, regenerated whenever `quant_hash` or `model_hash` changes.

### 3.5 Offline Training

- **Unrolled multi-step rollouts (`HASS`-style):** For starting indices `i` with `i + K < len` (or stitched across `prev_seg_id -> seg_id`), unroll `depth = 1..K` feeding the drafter's own predicted hidden states forward so training matches inference-time rollout conditioning.
- **Soft target reconstruction from `(topk_logits, log_z)`:**
  For step `i` at distillation temperature $\tau = 1$, target top-32 probabilities are $p_r = \exp(\text{topk\_logits}[i, r] - \text{log\_z}[i])$ with exact tail bucket $p_{\text{tail}} = \max\!\big(0, 1 - \sum_{r=0}^{31} p_r\big)$ computed in `fp32`.
- **Never train on rejection-sampled replacement tokens:** In sampling mode (`T > 0`), a rejected step's emitted token is drawn from $\max(0, p - q) / Z$, not $p$. Soft targets reconstructed from `(topk_logits, log_z)` are mandatory in both sampling and greedy modes.
- **Boundary up-weighting:** Apply multiplier $w_{\text{rej}} \in [1.5, 3.0]$ (default `2.0×`) to steps where `(reject_mask >> i) & 1 == 1`.
- **Objective selection (`arXiv:2609.24150`, `arXiv:2610.10411`):** Benchmark Total-Variation / `WTV`, reverse KL, and Expected Acceptance Length (`EAL` / `EDR`) against forward KL on held-out wall-clock `tok/s`.

### 3.6 Retraining Trigger & 3.7 Promotion Gate

- **Hybrid trigger:** At least `N_min` (starting `200k`) `reject_mask` bits accumulated since last cycle, **or** sustained EWMA drop in acceptance length / probe `tok/s` exceeding `delta` across `W_win` windows with hysteresis.
- **Promotion gate:** Paired interleaved A/B benchmark (`>= 5` reps) on target hardware with identical engine binary and `quant_hash`; promote iff 95%-CI lower bound of `tok/s` gain exceeds `margin` (starting `+3%`) and all §9.3 parity/latency/memory guardrails pass.

---

## 4–8. Scope & Risk Summary

- **Online in-session updates (§4):** Deferred; offline sidecar refresh only in v1.
- **Tree verification (§5):** Tracks `sibling_hit_mask`; gated on MoE verifier expert-byte budget (`SpecFit` `arXiv:2610.15417`, `Cascade` `arXiv:2506.20675`) so wider trees do not regress offloaded MoE latency.

---

## 9. Normative Safeguards

1. **Anti-Bias Holdout (§9.1):** Deduplicate `(prefix_hash, step_token)` caps; block promotion if canary-holdout acceptance drops while live-mix acceptance rises.
2. **Quantization Hash Lock (§9.2):** Training and serving verify exact `quant_hash` and `model_hash` match; mismatch invalidates shards.
3. **Finite-Precision Verification Parity (§9.3, `arXiv:2609.15504`):**
   - Do **not** require 512-token bitwise trajectory equality (batched `K+1` verification alters SIMD reduction grouping on near-ties).
   - Require **step-level argmax parity** on every fixed-prefix step whose baseline top-1 minus top-2 logit margin exceeds `eps_fp` (`1e-3`), plus aggregate benchmark parity and p95 latency / peak RAM caps.
4. **Fail-Closed Adapter Contract (§9.4):** Narrow adapter ABI (`prelm_hidden`, `topk_logits_and_logz`, `embedding`, `rollback`, `arch_id`) verified at load against a reference pass; SSM/GDN hybrid layers require tested recurrent-state ring checkpointing (`src/kv/kv_cache.h`).
5. **Privacy & Ephemeral-DEK Crypto-Shredding (§9.5):**
   - Capture disabled by default; per-session `no_log` bit honored before ring-buffer insertion.
   - Each shard is written `0600` (`O_NOFOLLOW | O_CLOEXEC`) and encrypted with **RFC 8439 ChaCha20-Poly1305 AEAD** (header bound as AAD + 128-bit Poly1305 authentication tag verified in constant time) using a unique 256-bit **per-shard ephemeral Data Encryption Key (DEK)** stored in an `mlock`ed keyring entry.
   - **Hard TTL via Crypto-Shredding:** Because NVMe wear-leveling and CoW filesystems leave overwritten blocks intact in unmapped flash, TTL expiry **zeroizes (via volatile wipe) and destroys each shard's DEK** before unlinking the ciphertext shard, guaranteeing cryptographic erasure on SSDs.
