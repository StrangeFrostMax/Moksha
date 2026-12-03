# rANS on the sidecar: measured, and smaller than hoped

Status: **investigated, negative for our format, no code shipped.**

The proposal (from SSD-LLaMA, arXiv:2609.18110) was attractive because it is *lossless*:
no calibration, no training, no model change. It reduces physical SSD traffic by 33.2 %
on trillion-parameter MoE expert packs. Our sidecar is already one contiguous 4096 B
-aligned record per (layer, expert), which is the right unit for a block compressor.

So I measured whether our records are compressible. **They mostly are not**, and the
reason is the format, not the coder.

---

## 1. What was measured

Sidecar built from the 173 MB dense fixture:

```
moksha-pack --in /tmp/t/dl.gguf --out /tmp/t/dl.bp
-> 116,789,248 B, flags=3 (two-plane), 24 layers, slot_bytes 4,866,048
```

Byte-level entropy over the whole payload region:

| Quantity | Value |
|---|---|
| distinct byte values | 256 |
| **entropy** | **7.930 bits/byte** |
| theoretical ratio | **1.009×** |
| zero fraction | 0.34 % |

The fixture's weights are pseudo-random fills, so this is the *uniform* worst case and is
not representative of a trained model. The useful question is what a trained model does
after Q4_0 quantisation, which is what the second experiment answers.

## 2. Trained-weight distributions, modelled

Q4_0 quantisation (per 32-value block, `d = max|x| / -8`, `q = round(x/d)+8`, clamp 0..15)
applied to the four distributions that appear in real FFN/expert weights:

| Weight distribution | Q4_0 nibble entropy | **ratio** | interpretation |
|---|---|---|---|
| Uniform (synthetic fixture) | 3.991 bits | **1.002×** | nothing to gain |
| **Gaussian** (trained FFN) | 3.778 bits | **1.059×** | **~6 %** |
| Laplacian (sparse-ish) | 3.424 bits | **1.168×** | ~17 % |
| Cauchy (heavy tail) | 1.961 bits | **2.040×** | 2× but unrealistic |

The realistic number for a normally-distributed trained FFN at Q4 is **≈6 %**.

## 3. No cheap context model beats it

Both obvious tricks were tested and both fail:

| Scheme | Gaussian | Laplacian |
|---|---|---|
| flat Q4_0 nibble | 1.059× | 1.168× |
| MSB plane \| LSB split | **1.059×** | **1.168×** |
| adjacent-nibble delta | 1.008× | 1.045× |

- **Splitting the nibble into planes is exactly lossless re-partitioning**
  (`H(MSB) + H(LSB|MSB) == H(joint)`), so by construction it cannot beat the joint
  marginal. Confirmed numerically — identical to three decimal places.
- **Delta coding makes it worse.** Adjacent weights are not correlated in any way a
  first-order difference exploits; it destroys the strong "near 8" peak.

A real rANS encode of 30,000 Q4 nibbles produced **28,370 bytes = 1.057×**, against an
entropy bound of 1.058× — the coder reaches the bound, so the bound *is* the answer.

> Caveat on that experiment: my reference rANS decoder had a renormalisation bug and did
> not round-trip. The **size** is valid (it matches the independently-computed entropy
> bound); the decoder is not, and is not being proposed as a starting point.

## 4. Why SSD-LLaMA gets 33 % and we would get 6 %

Three differences, all structural:

1. **They compress the whole pack including scales, not just nibbles.** Their 8.89 →
   5.93 GB/token is measured against their own *uncompressed pack layout*, which includes
   per-expert scales and alignment padding. Our sidecar's payload is already tightly
   packed nibbles; the padding we have is 4096-byte record alignment, which is a
   *different* saving (see §5).
2. **MoE expert weights are more imbalanced than dense FFN weights.** Router-selected
   experts specialise, so their distributions are heavier-tailed — closer to the
   Laplacian row (17 %) than the Gaussian row (6 %). We cannot test that here: the only
   MoE fixture available is synthetic.
3. **Their model is 1T parameters.** Compressing 8.89 GB/token is worth a lot when the
   absolute volume is that large. At 6 % on an 8B model we would save ~100 MB.

## 5. The bigger and cheaper win is already sitting in the layout

Every record is 4096 B-aligned, and `slot_bytes` (4,866,048) is a *max* across entries.
Any expert whose real footprint is smaller than the maximum carries **alignment padding
that no compressor would ever see** — it is not part of the nibble stream at all.

That is worth measuring before writing any entropy coder, and it is a pure-format change
with no decode cost in the hot path. It is not measured here because the synthetic
fixture has one uniform expert geometry, so it has essentially no padding. **On a real
MoE GGUF with ragged expert shapes this could well exceed the 6 % an entropy coder
offers, at zero runtime cost.**

## Verdict

| Option | Gain | Hot-path cost | Verdict |
|---|---|---|---|
| rANS over Q4_0 nibbles | ~6 % (dense), maybe ~17 % (real MoE) | a decoder per layer per token | **not worth it now** |
| Split planes / delta | ≤ 6 % | same | **rejected** (cannot beat marginal) |
| Re-quantise to PTQ1_0 | 2.77× smaller | none (existing kernels) | **already shipped**, but −76 % fidelity without calibration |
| Tighten record alignment on ragged MoE | unknown, possibly > 6 % | **none** | **measure this first** |

The honest conclusion: the 33.2 % figure does not transfer, because it was obtained on a
different container and a different weight distribution. Before spending effort on an
entropy coder we should measure alignment waste on a real ragged MoE sidecar — it is free
at runtime, unlike rANS, and it is the one part of the SSD-LLaMA story that is really
about *layout*, which is what our sidecar actually is.
