# The KIVI quantisation axis, measured against this engine's rotation

Status: **measured, not applicable.** Verdict recorded in the register as M9 so it is not
re-derived later. Gate X (`tests/test_gateX_kv_axis.cpp`) is the standing evidence.

---

## 1. The claim being tested

KIVI (arXiv:2402.02750) splits the KV cache quantisation axis:

- **Keys are quantised per-channel** (one scale per input dimension, shared across tokens).
- **Values are quantised per-token** (one scale per token, shared across channels).

The reason the asymmetry works is anisotropy. In an unrotated KV cache a handful of
channels carry most of the magnitude (the familiar "outlier channel" of Qwen/Llama
checkpoints), so a per-token scale would be dominated by them while per-channel scales
absorb them individually. On the value side the quantity consumed is a weighted *sum* over
positions, so the useful invariance is across tokens instead.

## 2. Why it might not apply here

Every compressed KV mode in this engine applies an FWHT rotation before quantising
(`MOKSHA_KV_ROTO4/ROTO3/TURBO3/TURBO4`). A rotation is precisely the operation that
equalises a vector's coordinate distribution — the standard argument for rotation-based
quantisation is that it removes outliers. If the rotation does what it is supposed to,
there is no anisotropy left for the per-channel axis to exploit, and the axis choice
becomes a distinction without a difference.

That is a testable prediction, so it was tested rather than argued.

## 3. The measurement

Fixture (`Gate X`): 384 positions × 128 dimensions, with channels 0 and 17 scaled 24.5×
and 10× (real Qwen/Llama magnitudes) and the rest i.i.d. uniform — i.e. deliberately
anisotropic. Quantiser held fixed at the 4-bit Lloyd-Max codebook `BlockRoto4` already
uses, so the only variable is the **axis**: group-of-32 (per-channel) vs whole-vector
(per-token).

The error metric is the one attention actually consumes: relative RMSE of the q·k dot
product for Keys, and of the weighted value sum for Values.

| Domain | Axis | K dot rel-RMSE | Ratio (ch/tok) |
|---|---|---|---|
| unrotated | per-channel (32) | **0.41693** | **0.657** |
| unrotated | per-token (vector) | 0.63459 | |
| rotated | per-channel (32) | 0.09563 | **0.995** |
| rotated | per-token (vector) | 0.09610 | |

Same pattern at lower widths — the unrotated advantage shrinks as the quantiser gets
coarser, and the rotated gap stays at half a percent:

| Bits | unrotated ratio | rotated ratio |
|---|---|---|
| 4 | 0.657 | 0.995 |
| 3 | 0.750 | 0.994 |
| 2 | 0.877 | 0.998 |

Values, rotated, 4-bit: per-channel 0.09010 · per-token 0.09027 · ratio **1.002** —
per-token is 0.2% *worse*, and both are far from the unrotated numbers above.

The shipped encoder, at the same width (72 B/vector), measures **0.09553** — marginally
better than a hand-rolled per-channel quantiser, so switching axes would not recover
anything the engine does not already have.

## 4. Verdict

**KIVI's finding is real and reproduces** — in the unrotated domain, per-channel Keys beat
per-token by 34%. **And it is already subsumed here**: after the FWHT rotation the two
axes agree to within 0.5%, and the shipped encoder is at or below the per-channel number.

Implementing per-channel Keys and per-token Values would mean a second K layout and a
second V layout (different byte strides, different encode paths, two more kernels to
validate) to recover half a percent of dot-product error that the rotation removes for
free. That is a bad trade, and the number is what makes it a decision rather than an
opinion.

This entry exists so the question is not reopened on the strength of the paper alone.

## 5. When to re-open it

- If a KV mode is added that quantises in the **unrotated** domain (e.g. a
  bandwidth-constrained path that skips the butterfly to save ALU). Then the anisotropy
  returns and this table applies to it directly.
- If a mode drops the rotation for large head dims where the FWHT cost is not amortised.
- Not for a change in bit width: the gap narrows towards 2 bits (0.994–0.998) rather than
  widening.
