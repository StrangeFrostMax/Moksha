# Qwen Support: What Is Implemented, What Is Verified, What Is Not

Status: the zero-centered RMSNorm mechanism is **implemented and gated**; the Qwen
architecture **set** is **coverage-verified**. No Qwen checkpoint has been run against a
reference implementation in this repository, and this document does not claim otherwise.

## 1. The arch set

Twelve arch strings are accepted, and every one is loaded, planned and opened by
`tests/test_gateAL_qwen_family.cpp` (53 checks):

| arch | shape | zero-centered RMSNorm |
|---|---|---|
| `qwen2` | dense, plain RoPE | no |
| `qwen2moe` | MoE | no |
| `qwen3` | dense, QK-norm | no |
| `qwen3moe` | MoE, QK-norm | no |
| `qwen3next` | 3:1 GDN hybrid | no |
| `qwen35`, `qwen3_5` | GDN hybrid | no |
| `qwen35moe`, `qwen3_5_moe` | GDN hybrid + MoE | no |
| `qwen3_8_flash`, `qwen38flash`, `qwen3_8` | GDN hybrid + QK-norm | **yes** |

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
- Set for `qwen3_8_flash` (and its two aliases) only.

Site coverage is split deliberately:

| site | zc? | why |
|---|---|---|
| pre-attention, pre-FFN, output norm (26 call sites) | yes | the paper's "all RMSNorm layers" |
| per-head QK norms (4 call sites) | yes | same sentence; QK-norm is a transformer norm |
| MLA latent norms (`q_a_norm`, `kv_a_norm`) | **no** | separate projection, not discussed by the paper |
| GDN internal `ssm_norm` | **no** | inside the recurrence, not a transformer norm |

The two "no" rows are a deliberate refusal to extrapolate. `zcr_apply_*` exists so a
checkpoint that disagrees can be switched without a code change.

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
| GDN output gate is unconditional SiLU (`kv_cache.cpp`: `z·σ(z)`); Qwen3.8 specifies bounded sigmoid | Qwen3.8 GDN layers use the wrong activation | **open** — needs a real checkpoint to confirm the paper's wording against a converted file |
| `gdn_tiled_kv_heads` not set for Qwen3-Next / Qwen3.8 (only Qwen3.5) | head mapping may be wrong for those archs | **open** — genuinely ambiguous; not guessed |
| QSA sparse attention | Qwen3.8-Next full-attention layers can only run dense | not implemented |
| Gated Residual (4-branch) | not implemented | not implemented |
| n-gram embedding tables (51B off-accelerator) | not implemented | not implemented |
| Qwen2-VL / Qwen2.5-VL / Qwen3-VL | no multimodal machinery exists at all; an unregistered `*vl` arch is **refused by name**, which is correct | out of scope |

## 5. What "verified" means here, precisely

Gate AL proves, for all twelve archs: the fixture parses as itself (no fall-through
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
| `test_gateAL_qwen_family` | 53 checks — all twelve archs load/plan/open; flags not ambient |

Both were proved able to fail by re-introducing the corresponding bug:

| re-introduced bug | fired |
|---|---|
| `+1` dropped in the AVX2 zc twin only | AK5 (cross-backend) |
| `zero_centered_rmsnorm` set false for `qwen3_8_flash` | AK4 |
