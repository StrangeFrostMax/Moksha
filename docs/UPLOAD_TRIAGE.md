# Triage of the nine uploaded documents

Nine files were uploaded across three rounds. **All nine are superseded versions of
specifications this repository already contains.** None contains a mechanism that is
missing from the tree, and none was applied.

Method: `md5sum` for exact duplicates, then a line diff against the corresponding file in
`docs/`, then a section-heading diff for the one file with no exact counterpart. No
document was accepted on the strength of its title.

---

## 1. Results

| Upload | md5 | Verdict |
|---|---|---|
| `ARXIV-docs.txt` | `580be89b…` | **Duplicate** of `research-ARXIV-docs.txt` (byte-identical). Already reviewed: it is the 70-paper list triaged in `docs/ARXIV_DEEP_DIVE.md`. |
| `research-ARXIV-docs.txt` | `580be89b…` | Same file. |
| `activation_relevance_directory_spec.md` | `f3e8bf42…` | **Superseded.** ARD **v0.1**. `docs/ARD_V0_2_SPEC.md` is the v0.2 redesign. |
| `activation_relevance_directory_spec (1).md` | `c11d884e…` | **Superseded.** ARD "v0.2 critical review revision". A strict **subset** of (2): identical except that (2) appends §21 (the redesigned architecture, 185 lines) and changes the version line. Nothing in (1) is absent from (2). |
| `activation_relevance_directory_spec (2).md` | `21b975fb…` | **Already applied.** Byte-identical to `docs/ARD_V0_2_SPEC.md` apart from CRLF endings — the repo copy additionally carries a §21.13 v3.1 addendum. |
| `discard-driven-drafter-refresh-spec.md` | `3303e0de…` | **Superseded.** Drafter refresh **draft v2**. `docs/DRAFTER_REFRESH_SPEC.md` is v3.1. |
| `discard-driven-drafter-refresh-spec-update.md` | `7679f44b…` | **Superseded.** Draft **v3**. The repo copy is v3.1 and adds non-overlapping chunk masks, `+1` causal alignment, the `log_z` pre-sampler partition function and ephemeral-DEK crypto-shredding. |
| `densi-densi.txt` | `810f7fbb…` | **Superseded.** `DENSE_ARD_SPEC.md` v1.0 — the early dense/hybrid execution plan. |
| `densi-densi-1.txt` | `0deed0af…` | **Not present as such, and deliberately so** — see §2. |
| `densi-densi-2.txt` | `29cd518b…` | Same series: an `io_uring`/IoRing DMA backend sketch. |
| `densi-densi-3.txt` | `89f8e830…` | Same series: a Q4_K split-bitplane SIMD kernel sketch. |

Eleven files, nine distinct contents, zero new information.

## 2. The `densi-densi` series is a set of sketches, not a specification

The three long files (`-1`, `-2`, `-3`) are described in their own opening lines as
"copy-pasteable Markdown" containing C++ source for a dense-FFN coalesced slab, a
concrete `AsyncBlockQueue` backend, and a `q4k_bitplane_simd.h` kernel.

None of the three names exists in the tree, and the corresponding functionality does:

| Sketch proposes | What the tree already has |
|---|---|
| `src/pal/dense_panel_dma_backend.cpp` — io_uring / Win32 IoRing / preadv | `src/pal/pal_linux.cpp`, `pal_windows.cpp` with an io queue; `DensePingPongStore` drives it (`src/moe/dense_pingpong_store.h`, ring depth `kMaxSlots = 6`, `MOKSHA_PREFETCH_SLOTS`) |
| `src/kernels/q4k_bitplane_simd.h` — split-bitplane Q4_K dot products | `src/gguf/bitplane_pack.cpp` + the Plane-0/Plane-1 tail-threshold path (`bitplane_tail_threshold`), verified by Gate Q |
| `.moksha.bp` sidecar with `--permute-ffn` panel permutation | `.moksha.bp` sidecar with `--dense-panels`; the panel/permutation design is specified in `docs/DENSE_STREAMING_SPEC.md` |

Dropping three unverified source files into `src/` would create a **second** implementation
of paths that already have gates, silently unexercised by any test and diverging from the
one that is. That is a net loss even if the sketches are correct, so they were read,
mapped, and not applied.

If any specific mechanism in that series is wanted, the right step is a register row with
a measurement — not a file drop. `docs/DENSE_SIDECAR_RESEARCH.md` and
`docs/SIDECAR_RANS_MEASUREMENT.md` record what has already been measured on that path.

## 3. Consequence

No code change. The three specs that these uploads describe in earlier drafts — ARD,
drafter refresh, dense streaming — are present at a later revision, and the dense-slab
sketches target paths that exist under different names and are already gated.
