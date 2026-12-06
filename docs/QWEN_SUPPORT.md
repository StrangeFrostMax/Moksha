# Qwen Support: What Is Implemented, What Is Verified, What Is Not

Status: the zero-centered RMSNorm mechanism is **implemented and gated**; the Qwen
architecture **set** is **coverage-verified**. No Qwen checkpoint has been run against a
reference implementation in this repository, and this document does not claim otherwise.

## 1. The arch set

Sixteen arch strings are accepted, and every one is loaded, planned and opened by
`tests/test_gateAL_qwen_family.cpp` (73 checks):

| arch | shape | zero-centered RMSNorm |
|---|---|---|
| `qwen` | dense, **fused `[q\|k\|v]`** projection + one bias vector | no |
| `qwen2` | dense, plain RoPE | no |
| `qwen2moe` | MoE | no |
| `qwen2vl` | Qwen2.5-VL **text tower** | no |
| `qwen3` | dense, QK-norm | no |
| `qwen3moe` | MoE, QK-norm | no |
| `qwen3vl` | Qwen3-VL text tower, QK-norm | no |
| `qwen3vlmoe` | Qwen3-VL text tower, MoE | no |
| `qwen3next` | 3:1 GDN hybrid | no |
| `qwen35`, `qwen3_5` | GDN hybrid | **yes** |
| `qwen35moe`, `qwen3_5_moe` | GDN hybrid + MoE | **yes** |
| `qwen3_8_flash`, `qwen38flash`, `qwen3_8` | GDN hybrid + QK-norm | **yes** |

Three of these were **missing entirely** until v1.11 and were refused as unknown
architectures, although `LLM_ARCH_QWEN`, `LLM_ARCH_QWEN2VL`, `LLM_ARCH_QWEN3VL` and
`LLM_ARCH_QWEN3VLMOE` are all real tags in llama.cpp's `llama-arch.cpp`:

- **`qwen`** (v1) has one input projection rather than three:
  `blk.N.attn_qkv.weight` with `[q | k | v]` stacked on rows, and a single
  `blk.N.attn_qkv.bias` covering the same three bands. The binder slices it into three
  row views at load (`LayerBindings::wq_is_fused_qkv`), so the forward pass is unchanged.
  Gate AL4 requires the fused and split layouts to produce **identical logits**
  (`max |Δlogit| = 0`), and AL5 requires a fused tensor whose rows are not `[q|k|v]` at
  the declared geometry to be **refused** with both counts, rather than sliced at
  whatever offset happens to fit.
  `qwen` deliberately does not share the `qwen2` branch: qwen2 sets `rope_freq_base = 1e6`
  and Qwen v1 uses the 10000 default, so importing the neighbour's value would rotate
  every position differently.
- **`qwen2vl`, `qwen3vl`, `qwen3vlmoe`** are the **text towers** of the VL checkpoints.
  The vision encoder is a separate `mmproj` file, so what is evaluated is an ordinary
  dense (or MoE) Qwen stack. `deepstack`, the one VL-specific mechanism, injects image
  embeddings at the first N layers and lives in the mmproj file; a `deepstack` tensor in
  the text file would be reported by the tensor audit (Gate AN) rather than dropped
  silently.

`qwen2` and `qwen2moe` previously had **zero** test coverage despite being accepted.
That hole is closed.

## 2. Zero-centered RMSNorm (the one semantic fix)

Qwen3.8-Next stores RMSNorm weights as a residual, so the effective gain is `1 + w`:

> "Following Qwen3-Next, we adopt zero-centered RMSNorm to constrain the growth of
> RMSNorm weights. The same formulation is consistently applied to all other RMSNorm
> layers used throughout the model." — arXiv:2608.30320, Sec. 2.1.1

Implementation:

- `ModelHParams::zero_centered_rmsnorm` plus `zcr_apply_block_norm` / `zcr_apply_qk_norm`.
- `KernelTable::rmsnorm_zc`, a separate entry point, so a model that does not need it runs
  byte-identical code to before. Populated by the scalar table, `avx2_rmsnorm_zc` and
  `neon_rmsnorm_zc`; **null by default and refused rather than silently downgraded**.
- Set for `qwen3_8_flash` (its two aliases), **`qwen35`** and **`qwen35moe`**.
  The last two matter far more than the first three: `qwen35` is the architecture string
  every published Qwen3.5 *and* Qwen3.8-27B GGUF actually declares (the 27B census reports
  `general.architecture = qwen35`, 64 blocks), while the literal string `qwen3_8_flash` is
  not emitted by any converter. Setting the flag only on the invented names meant it never
  fired on a real file — and the gates could not notice, because they build their own arch
  strings. Gate AM7 pins the real string.
- Overridable per file: `moksha.zero_centered_rmsnorm` (BOOL or U32). **Absent** means
  "use the arch default", which is deliberately not the same as 0.

Site coverage is split deliberately:

| site | zc? | why |
|---|---|---|
| pre-attention, pre-FFN, output norm (26 call sites) | yes | the paper's "all RMSNorm layers" |
| per-head QK norms (4 call sites) | yes | same sentence; QK-norm is a transformer norm |
| MLA latent norms (`q_a_norm`, `kv_a_norm`) | **no** | separate projection, not discussed by the paper |
| GDN internal `ssm_norm` | **no** | inside the recurrence, not a transformer norm |

The two "no" rows are a deliberate refusal to extrapolate. `zcr_apply_*` exists so a
checkpoint that disagrees can be switched without a code change.

## 2b. Fused GDN projections — the layouts real files ship in

Current `convert_hf_to_gguf.py` merges same-input matmuls before writing
(`_SHARED_INPUT_MERGES` in `conversion/qwen.py`), unconditionally. So two tensor layouts
are in circulation and **both must load**:

| layout | tensors | where it comes from |
|---|---|---|
| split | `attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha` | files converted before the merge, and re-quants of them |
| **fused (qwen35)** | `attn_qkv_gate` = `[q\|k\|v\|z]`, `ssm_beta_alpha` = `[beta\|alpha]` | every current conversion |
| **fused (qwen3next)** | `attn_qkvz` = `[q\|k\|v\|z]`, `ssm_ba` = beta/alpha **interleaved per K group** | Qwen3-Next / Coder-Next |

Moksha bound only the split names, so a current file was refused at inspection
(`missing "blk.0.attn_gate.weight"` … four per linear-attention layer). Four independent
projects hit the same wall with the same names and shapes.

**Why this costs nothing at load time.** A GGUF block never straddles a row, so a fused
tensor is exactly its halves concatenated and a row range is a byte range.
`split_rows()` (`vm/bytecode.cpp`) returns **two views of one buffer** — no copy, no
dequantisation, no arena. The whole feature is bookkeeping.

**The part that is not bookkeeping** is where the fused tensor splits. The row count alone
does not say: `q+k+v+z` and `(q+k+v)+z` are both self-consistent readings of the same
number, and choosing the wrong one yields a correctly-shaped gate built from q rows.
So the split is **derived from declared geometry and then cross-checked**:

- `LayerSpec::qkv_rows` is filled from `ssm.group_count` × `ssm.state_size` for GDN layers
  (`2·n_k·d_k + n_v·d_v`) and from the attention head counts otherwise — the same
  expressions `engine.cpp` slices with, repeated rather than shared so the registry stays
  parseable on its own.
- `ModelHParams::gdn_fused_qkv_split()` returns 0 unless **every** GDN layer agrees, the
  remainder is exactly the gate width `n_v·d_v`, and the split is in range. On 0 the binder
  falls back to the split names and warns — it never guesses.

**A false refusal this exposed.** `binding_spec.cpp` declared attention geometry
(`n_heads·head_dim`) for `attn_q`/`attn_k`/`attn_v` on **every** layer, including GDN
layers, where the forward pass reads delta-rule geometry. Any split-name GDN file that
declares its `ssm.*` metadata — which is what real converters write — failed the shape
check on every linear-attention layer. It went unnoticed because **no fixture declared
`ssm.*` at all**, so both sides defaulted to attention widths and agreed. The fixture flag
`gdn_real_geometry` now makes that layout representable, and Gate AM exercises it.

Two smaller corrections in the same area:

- The GDN layer probe looked only for `ssm_conv1d` / `ssm_alpha` / `ssm_in`. A fused file
  carries none of them, so its layers were classified **full attention** and the hybrid
  stack was planned as 64 attention layers with no error at open.
- `attn_qkvz` carries z *inside* `ssm_in`. The engine's existing fused path already slices
  it, but it must not then also run an `attn_gate` GEMV and overwrite it.

### The NextN / MTP block

Published files disagree about `block_count`:

| publisher | `block_count` | head |
|---|---|---|
| ggml-org | N (64) | separate `mtp-*.gguf` |
| unsloth, bartowski, lmstudio-community | **N + 1 (65)**, `nextn_predict_layers = 1` | inline in `blk.64` |

The old detector looked for `blk.<n_layers>.nextn.eh_proj` — one block *past* the declared
count — so it could only fire on files that declared N. With `block_count = 65` and 64 real
layers, block 64 was planned as a decoder layer, every tensor was missing, and the failure
surfaced as a corrupt-checkpoint error. `ModelHParams::n_main_layers` now resolves this
once, and the schedule, the structural contract, the requirement enumeration, the loop
window and the NextN binding all use it.

## 3. ArchFamily is a label, not a dispatcher

`ArchFamily` has 21 members and 20 assignments. `grep '\.family\|->family'` outside
`arch_registry.cpp` returns **nothing**. It is used for naming and chat-template
selection; behaviour comes from the flags beside each assignment (`rope_neox`,
`has_qk_norm`, `gdn_layer_stride`, `gdn_tiled_kv_heads`, `zero_centered_rmsnorm`).

This is documented at the enum and again at the struct field, because it reads as a
dispatcher and that misreading is expensive: it invites adding an arch by copying a
neighbouring block and assuming behaviour came with it. Gate AL2 pins the real property
by asserting against the flags.

## 4. Known gaps — stated, not hidden

| gap | consequence | status |
|---|---|---|
| GDN output gate is SiLU (`kv_cache.cpp`: `z·σ(z)`) | **downgraded to "probably correct"** | llama.cpp's `build_norm_gated()` emits `ggml_silu` for `qwen35`, `qwen35moe` and `qwen3next` alike (measured by a llama.cpp contributor), and llama.cpp is the parity target. The sigmoid wording belongs to Qwen3.8-Flash-Next / Qwen4. Left as SiLU; not changed on the strength of one paper sentence. |
| `ssm_ba` (Qwen3-Next) beta/alpha is **group-interleaved**, not halves | those two projections fall back to constant defaults | **open** — refused with a warning rather than split wrong. A contiguous split would give each head another head's decay: right shape, wrong numbers, no error. |
| MTP/NextN block is bound but only used for speculation | a file whose head layout differs from `blk.N.nextn.*` would warn at open | partially implemented |
| `gdn_tiled_kv_heads` not set for Qwen3-Next / Qwen3.8 (only Qwen3.5) | head mapping may be wrong for those archs | **open** — genuinely ambiguous; not guessed |
| QSA sparse attention | Qwen3.8-Next full-attention layers can only run dense | not implemented |
| Gated Residual (4-branch) | not implemented | not implemented |
| n-gram embedding tables (51B off-accelerator) | not implemented | not implemented |
| Qwen2-VL / Qwen2.5-VL / Qwen3-VL | no multimodal machinery exists at all; an unregistered `*vl` arch is **refused by name**, which is correct | out of scope |

## 4b. A separate defect found while testing this (not Qwen-specific)

`n_compute_threads = 2` makes **dense prefill nondeterministic** on the base commit,
independent of anything in this change. Measured on an 8-layer dense Q4_K fixture with a
fixed prompt: `threads = 1` gives one logits hash on every run, `threads = 2` gives a
different one roughly one run in five, in both `RESIDENT` and `PAGED_ASYNC`. Verified by
stashing all of this work and reproducing it at `5d7bcde` unchanged.

This is why `test_gateG_dense_streaming` (and AF12, H7f, the Gate J policy check) are
intermittent rather than wrong: they set `n_compute_threads = 2` and compare two runs of
the same computation. It is a data race in the threaded prefill path, not a numerics
change, and it is **not fixed here** — it is out of scope for Qwen support and deserves its
own investigation with TSan.

## 5. What "verified" means here, precisely

Gate AL proves, for all sixteen archs: the fixture parses as itself (no fall-through
refusal), the behavioural flags are as declared, `--plan` succeeds, and `moksha_open`
succeeds. Gate AK proves the zc kernel computes `1 + w` (matching an independently
written reference), that zc and plain **differ** on a residual weight, that every backend
fills the entry point, that scalar and SIMD agree, and that the flag is set for Qwen3.8
and clear for its neighbours.

Neither gate proves a real Qwen checkpoint produces correct logits. Synthetic fixtures
write their own tensors, so they cannot detect a semantically wrong activation or a
wrongly applied norm on a trained checkpoint — they detect *mechanism* errors only.

**The first thing to do with a real Qwen3.8 checkpoint** is not to trust the output. It
is to diff one layer against llama.cpp with `MOKSHA_TRACE_LAYER` (see
`docs/TEST_PLAN_AND_STATUS.md`, H7) and confirm the pre-attention norm's effective gain
matches. If the checkpoint is zero-centered, `1 + w` will match and `w` will not.

## 6. Gates

| gate | what it pins |
|---|---|
| `test_gateAK_zero_centered_rmsnorm` | 11 checks — the zc kernel, table fills, cross-backend agreement, flag selection |
| `test_gateAL_qwen_family` | 73 checks — all sixteen archs load/plan/open; flags not ambient; the fused `[q\|k\|v]` layout is bit-identical to the split one and its split point is checked |
| `test_gateAM_qwen_fused_layout` | 27 checks — both layouts load, are bit-exact, MTP block excluded, real arch string takes the zc path |

Gate AM writes the **same weights in both layouts** and requires the logits to be
identical. Acceptance alone would pass on a split at the wrong boundary, and a gate built
from q rows has exactly the right shape — so equality is the assertion, not "it opens".

All three were proved able to fail by re-introducing the corresponding bug:

| re-introduced bug | fired |
|---|---|
| `+1` dropped in the AVX2 zc twin only | AK5 (cross-backend) |
| `zero_centered_rmsnorm` set false for `qwen3_8_flash` | AK4 |
| `ssm_beta_alpha` halves swapped (alpha and beta) | **AM5** — max \|d\| = 5.21, different argmax |
| `gdn_fused_qkv_split()` off by one row | **AM4** (split point) and **AM5** (open fails) |

### A note on what Gate AM cannot see

Its fixtures are this repo's own writer, so they cannot show that a *converter's* tensor
set is complete. What they prove is that the row arithmetic is right and the layouts are
interchangeable. Confirming a real checkpoint still needs a real file diffed against
llama.cpp — the fixture flag `gdn_real_geometry` reproduces the *geometry* of a hybrid
checkpoint, not its tensor set.
