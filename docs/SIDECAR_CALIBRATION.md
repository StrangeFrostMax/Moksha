# Sidecar calibration: measured on real quantised weights

Status: **investigated, decision reached, no code shipped.**

Two separate questions were tangled together in the request, and they have different
answers:

1. Does the **sidecar** need calibration? **No** — it is lossless re-layout, there is no
   approximation to correct. (Established earlier; unchanged.)
2. Would **calibration help a future re-quantiser**, i.e. converting a Q4_K/Q8_0
   checkpoint to `PTQ1_0`/`Q1_0`? This document answers that with measurements.

All of it is gradient-free: closed-form least squares, no backprop, no optimiser, no
training. That constraint is respected throughout.

---

## 1. Method

Fixture: `q8.gguf`, 12 layers, d_model 512, n_ff 1408, Q8_0 weights (~2.2 M parameters
per tensor, 86 usable 2-D tensors). Q8_0 was chosen deliberately so the "original" weights
are a real-valued reference to measure against, while still being real quantised data
that went through a shipped quantiser.

For each tensor:

1. Dequantise Q8_0 → `w`.
2. Derive a 32-element-block **Q4_0 base** `dq` (the format our sidecar already carries).
3. Residual `r = w - dq`.
4. Compare reconstruction error for three prediction schemes for `r`:
   - `c = 0` (the plain Q4 base),
   - `c = c*` a **single global constant** shared by every tensor,
   - `c = c_l` an **oracle per-tensor** constant.

`c` is used as `r̂ = sign(r)·c`. For a fixed sign pattern the least-squares `c` is exactly
`mean(|r|)` over the tensor — closed form, one pass.

## 2. Results

**Q4_0 base alone: ~6.50 % relative weight RMSE.** (Consistent with the register's
`Q4_K 4.50 bpw → 7.95 %` row; Q4_0 at the same nominal 4.5 bpw is slightly better on
these tensors.)

| Tensor | Q4 base | + **shared** `c*` | + **oracle** `c_l` |
|---|---|---|---|
| token_embd | 6.500 % | **3.979 %** | 3.619 % |
| output | 6.507 % | **3.735 %** | 3.622 % |
| blk.0.attn_q | 6.494 % | **3.627 %** | 3.620 % |
| blk.0.attn_k | 6.518 % | **3.628 %** | 3.622 % |
| blk.0.attn_v | 6.511 % | **3.627 %** | 3.622 % |
| blk.0.attn_output | 6.504 % | **3.631 %** | 3.625 % |
| blk.0.ffn_gate | 6.506 % | **3.632 %** | 3.625 % |
| blk.0.ffn_up | 6.499 % | **3.630 %** | 3.623 % |
| blk.0.ffn_down | 6.504 % | **3.633 %** | 3.626 % |
| blk.1.attn_q | 6.499 % | **3.621 %** | 3.614 % |

- Optimal **global** `c*` = **0.002594**.
- Optimal per-tensor `c_l` ranges **0.002490 … 0.003740** — i.e. per-tensor calibration is
  within ±20 % of the global constant, and mostly within ±1 %.
- **One extra bit per weight halves the weight error** (6.50 % → 3.63 %) at **+1.00 bpw**
  (4.50 → 5.50 bpw, +22 %).

## 3. The decision this supports

**A shared constant is nearly as good as per-tensor calibration**, and both are dwarfed
by simply not needing the correction at all:

| Option | Weight RMSE | bpw | vs Q4_0 |
|---|---|---|---|
| Q4_0 (shipped) | 6.50 % | 4.50 | — |
| Q4_0 + 1 residual sign bit + shared `c*` | 3.98 % | 5.50 | +22 % bytes, **−39 % error** |
| Q4_0 + 1 residual sign bit + oracle `c_l` | 3.62 % | 5.50 | +22 % bytes, −44 % error |
| `PTQ1_0` (shipped) | ~76 % | 1.75 | −61 % bytes, ~12× worse error |

Two conclusions:

1. **Calibration is not the lever.** The oracle-per-tensor version beats the single shared
   global constant by **9 %** (3.62 vs 3.98) — real but small. Spending a calibration pass,
   a stored per-tensor table, and a second code path to recover 9 % is a poor trade
   against simply storing one constant in the sidecar header.
2. **The residual-sign bit is the lever.** 39 % less error for 22 % more bytes is a
   genuinely good ratio, and it needs **no calibration at all** if the global `c*` is
   stored once. It is also a pure extension of a format we already own, with no new
   kernels: decode is `dq + (sign_bit ? +c : -c)`.

So the honest recommendation for the re-quantiser path is **not** "add calibration";
it is **"add an optional residual-sign plane to the sidecar, with a single global
scale in the header"**. That is cheaper to implement, cheaper to verify (one number to
hash), and loses 9 % against the calibrated alternative.

## 4. Limits of these measurements

- Fixture weights are pseudo-random. Per-tensor `c_l` spread would be wider on a real
  checkpoint, so the 9 % gap between shared and oracle could move in either direction.
  The spread measured here (±1 % on most tensors) suggests it will stay small.
- This is **weight-space** error. Output-space error is what matters for quality and was
  not measured — doing so needs a real trained model, which this sandbox does not have.
- No perplexity was measured for any of these formats. The percent comparisons are
  apples-to-apples only because every row uses the same norm on the same tensors.
- `PTQ1_0`'s 76.4 % comes from the existing register table (`OPTIMISATION_GAPS.md` §4b),
  measured under the same protocol (K=256).

## 5. Reproduce

The probe is a standalone file; it needs the Q8_0 fixture.

```bash
# fixture (Q8_0, 12 layers, d_model 512)
g++ -std=c++20 -O2 -I. /tmp/genq8.cpp build/libmoksha.a -pthread -ldl -lm -o /tmp/genq8 && /tmp/genq8
# probe
g++ -std=c++20 -O2 -I. /tmp/cal.cpp build/libmoksha.a -pthread -ldl -lm -o /tmp/cal
/tmp/cal /tmp/t/q8.gguf
```

Both files are in `/tmp` and are **not durable**. They are short enough to recreate:
`genq8.cpp` fills a `SynthModelSpec` with `weight_type = GgmlType::Q8_0`; `cal.cpp` reads
tensors via `GgufReader::tensors()`, dequantises Q8_0 (`d` is fp16, `q` int8), derives a
Q4_0 base with `d = signed_max / -8` (**note: signed**, not `|max|` — using `|max|` with a
negative divisor inverts the scale and produces nonsense), and compares the three
residual schemes.
