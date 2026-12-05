# SealKV block-mean subtraction: citation verified, mechanism built, operating point unknown

Status: **citation verified. Mode `MOKSHA_KV_SEAL4` implemented and measured on synthetic
fixtures. OFF by default. The end-to-end gain is UNKNOWN and is not claimed.**

---

## 1. The citation is real

The register previously listed K4 as *"citation unverified — arXiv is unreachable from this
environment, so nobody here has opened it"*. It has now been opened:

| | |
|---|---|
| id | **arXiv:2612.02036** ([abs](https://arxiv.org/abs/2612.02036)) |
| title | *SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference* |
| authors | Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, Muhammed Fatih Balın |
| submitted | **1 Dec 2026**, 15:32 UTC (v1) |
| length | 29 pages, 14 figures, 23 tables |

The earlier note that called the ID *"future-dated"* was wrong, and the later correction
that `2612` is a valid December-2026 submission number was right. The register's
`+32 points on GPT-OSS-120B retrieval` figure and the `6.6× at 2 bits` / `3.44× at 64K`
throughput figures are all in the abstract as stated.

## 2. The mechanism, precisely

Two claims, and only the first is about us:

1. **A per-channel offset survives rotation.** For orthogonal `R`, `‖μR‖₂ = ‖μ‖₂`, so a
   rotation *redistributes* a mean but cannot remove it. Our codecs rotate (FWHT) and then
   divide by a per-signal sigma; the offset remains inside that sigma and consumes
   quantiser levels that should be describing content.
2. Subtract it. SealKV can, because it quantises a block only once the block is *complete*,
   so the block's mean is known and permanent. It also uses trellis-coded quantisation
   rather than Lloyd-Max, a BF16 sink for the first ~16 positions (they are 1.5% of the
   cache but 38% of the attention-output error at 2 bits), and a BF16 recent window.

**This does not contradict M9.** KIVI's finding was that a *per-channel quantiser* beats a
per-token one unrotated and the rotation erases the difference (measured: ratio 0.657 → 0.995).
SealKV says something compatible: the rotation erases the per-channel *scale* structure, but
the per-channel *mean* is an additive term the rotation preserves. Removing it is a separate
degree of freedom from where the scale comes from. Both can be true, and both are.

## 3. What was built

`MOKSHA_KV_SEAL4` (enum value 5), built on the existing ROTO4 layout so no format changes:

| Piece | Where |
|---|---|
| `seal_build_block_mean()` | per-channel mean of a completed block, quantised to int8 with one fp32 scale per block |
| `encode_rotated_kv_seal()` | subtracts the offset, then codes the **residual** with the ROTO4 layout |
| `dot_rotated_q_key_seal()` | `<q, μ>` as an integer dot against a head_dim table, plus the ROTO4 dot on the residual |
| `avx2_dot_seal4()` | the same in AVX2: two extra `madd` per 32 dims |
| `kv_vec_bytes(SEAL4)` | **identical to ROTO4** — the offset is a side table, not a per-token tax |

Default remains `MOKSHA_KV_ROTO4`. Nothing switches to SEAL4 automatically.

## 4. Measured — and the one mistake worth recording

Gate Z (`tests/test_gateZ_sealkv_block_mean.cpp`), 128-dim head, 256-token blocks, 32
queries, through the **real** encoder and **real** kernel:

| mean energy | ROTO4 | SEAL4 | SEAL4/ROTO4 | speedup |
|---|---|---|---|---|
| 99.9% | 0.08277 | 0.00464 | 5.6% | **17.85×** |
| 81.2% | 0.09778 | 0.04237 | 43.3% | 2.31× |
| 45.8% | 0.09600 | 0.07039 | 73.3% | 1.36× |
| 19.0% | 0.09609 | 0.08501 | 88.5% | 1.13× |
| 7.7% | 0.09467 | 0.09007 | 95.1% | 1.05× |
| 4.1% | 0.09449 | 0.09215 | 97.5% | 1.03× |

**The first implementation was 12× worse than doing nothing**, and the shape of the error is
what gave it away: SEAL4 error went *up* as the mean got *bigger* (0.984 at 99.9% energy vs
0.221 at 4.1%) — the opposite of the mechanism. The cause: I coded the **full** key vector
and then added the mean back at read time, counting the offset twice. SealKV subtracts
*before* coding. Fixed with `encode_rotated_kv_seal()`; the same fixture then gave the table
above.

That is recorded because it is the exact failure mode this document is meant to prevent —
a plausible-looking implementation of a real mechanism, with a regression that a
green-looking test on a different fixture would have missed. Gate Z now asserts the
*direction* of the effect (Z2: the gain must grow with mean energy), which is what caught it.

Also verified:
- **Z4** byte width identical to ROTO4 (72 B/vector at head_dim 128).
- **Z5** a block that has not sealed falls back to the plain kernel **bit-exactly**, so a
  partially-filled cache is always correct, merely less accurate for unsealed blocks.

## 5. What is NOT claimed

This is the important section.

- **The operating point is unknown.** The fixtures are synthetic: a mean plus i.i.d.
  content. The 99.9% end of that sweep is a mean-dominated block, which a real KV cache is
  not. Where a real Qwen/Llama key block sits on the curve has **not** been measured — there
  are no trained weights in this repository, the same blocker as M8, M10 and the Gate V
  quality gap.
- **No end-to-end number.** The paper's 6.6× memory at 2 bits and 3.44× throughput at 64K are
  measured on trained models with the full SealKV stack (trellis codes, BF16 sink, BF16
  window). We took **one** component. The +32-point retrieval figure is likewise not
  reproduced.
- **Trellis coding is not implemented.** SealKV's core is trellis-coded quantisation with an
  online-shortened trellis; we kept Lloyd-Max. Trellis coding is where the 2-bit accuracy
  comes from, and it is a much larger piece of work than the offset.
- **The BF16 sink is not implemented.** The paper's finding that the first 16 positions are
  1.5% of the cache and 38% of the error at 2 bits is cheap to exploit (keep the first P
  positions in fp16) and is a candidate next step.

## 6. To make this shippable

1. A trained checkpoint, and a retrieval-style evaluation (the paper uses hidden-needle and
   RULER-style tasks) rather than ppl, because the mechanism targets long-context retrieval.
2. Measure the real mean-energy fraction per (layer, head) on that checkpoint. If it is in
   the 4–19% band the gain is 1.03–1.13× and **not worth the complexity**; if it is above
   ~50% it is worth 1.36×+ and the mode should be considered.
3. Only then consider the BF16 sink, and then trellis coding.
