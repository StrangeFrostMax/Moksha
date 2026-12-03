# Dense models and the sidecar: what is actually available

Status: **measured, not proposed.** Every claim below has a number attached from a run
in this repo, or is explicitly labelled as an estimate. Sections 1–4 are dead ends and
say why, so nobody re-spends a week on them. Section 5 is the only thing that moved the
needle and it is a memory-allocation change, not an algorithm. Section 6 is the honest
ceiling for a 30–40 GB dense model on 16 GB.

Test hardware: 2 logical cores, AVX2. Q4_K GEMV: 10.0 GB/s effective weight bandwidth.
Sandbox storage: buffered 7.2 GB/s, `O_DIRECT` 1.1 GB/s. **Ratios transfer to a laptop
NVMe; absolute tok/s do not.** A laptop NVMe is ~3 GB/s, which is the number to use for
extrapolation and the one used in §6.

Reproduce any of this:

```
make -j
./build/bin/moksha-genmodel /tmp/t/dense.gguf dense-large
./build/bin/moksha-bench --model /tmp/t/dense.gguf --prompt 96 --tokens 24 --io paged
./build/bin/moksha-locality-probe /tmp/t/dense.gguf 8 32
```

---

## 0. The accounting that decides everything

A dense FFN is `gate + up + down` = `3 · d_model · n_ff` weights per layer, and **all of
them are consumed for every token**. There is no routing, so there is no per-token subset
to skip. Per token the sidecar must therefore move the entire streamed FFN.

Measured on `dense_large` (24 layers, n_ff 2816, d_model 1024, Q4_K):

| | value |
|---|---|
| bytes per token, streamed | 104.6 MiB (2509056 KB ÷ 24 tok) |
| decode time | 2335 ms / 24 tok = 97 ms/tok |
| **stall** (blocked on I/O) | **37.3 ms/tok** |
| **compute** (kernels) | **35.6 ms/tok** |
| resident (no streaming) | 30.3 tok/s |
| paged (streaming) | 11.5 tok/s |

Streaming costs 2.6x throughput here, and only about half of the wall time is spent
waiting for the disk. The other half is the kernels. **Both halves matter, and the
kernel half is not something a cache can fix.**

The lever ordering follows immediately: bytes/weight (quantization) reduces *both*
halves; anything that re-orders, re-times, or caches the same bytes reduces only the
stall half, and only by the fraction of it that is real queue-idle rather than
bandwidth-saturated.

---

## 1. DEAD: panel-granular activation-keyed cache

**The idea.** Stream 256-row FFN panels instead of whole layers. Key residency on
observed activation magnitude (reusing ARD's importance ranking as a *cache policy*),
so a small resident set covers the panels that actually fire and only the rest is read.
If activations are sparse-ish, this reads far fewer bytes than a layer cache.

**The measurement.** `tools/moksha_locality_probe.cpp` streams a model with speculative
decoding off, has the engine record which 256-row panels each token actually computed
(`MokshaEngine::trace_*`), then replays that exact touch sequence offline against four
policies.

```
./build/bin/moksha-locality-probe /tmp/t/dense_large.gguf 8 32
  layers=24 n_ff=2816 panels/layer=11 d_model=1024
  traced tokens=8  touches=2112 (100.0% of all panels)
```

**100.0% of panels are touched, every token.** There is no panel-level reuse to exploit
on a SwiGLU dense model, because SwiGLU does not produce exact zeros: the `silu(gate)*up`
product is nonzero for every panel. Replaying the trace confirms it — at a 32 MiB pool
(23% of the model) panel LRU is at 1.00x and static top-N at 1.22x versus 1.20x for the
positional layer pinning we already do. A cache cannot beat reading, when every byte is
wanted every token.

**Confirmed on real checkpoints in CI** (`f1-probe`, which downloads Qwen2.5-0.5B and
SmolLM2-135M and runs the probe on both):

```
qwen: touches=2736 (100.0% of all panels)
smol: touches=1080 (100.0% of all panels)
```

Two real SwiGLU checkpoints, two different shapes (896/4864/24 and 576/1536/30), the same
answer as the synthetic fixture. It is a property of the activation function, not of one
model.

This is corroborated independently by the ARD counters: on Qwen2.5 0.5B, ARD EXACT_ZERO
omitted **0 of 1290 panels** and cold I/O was identical with ARD on and off (40.31 MiB
both ways, docs/TEST_PLAN_AND_STATUS.md §1.F6–F7). Three different measurements, one
answer.

**Verdict: dead. Do not build.** The probe is kept so the claim can be re-tested against
any future architecture without new code.

### 1a. The one architecture where it is not dead

`ActKind::RELU2` (`max(0, up)²`) produces exact zeros by construction — squaring makes
the sign irrelevant and the max produces true zeros, so whole panels are *bit-identically*
skippable and the skip is lossless. Relu² models are genuinely sparse in the FFN (the
relu2 paper's premise). `src/gguf/arch_registry.h` already supports the activation and
Gate K exercises the ReLU² path.

**But:** this only helps a model that was *trained* with relu². Applying it to an
existing SwiGLU checkpoint is a different model, not an optimization. Stated plainly so
it is not mistaken for a rescue for the user's existing files: **requires a retrained
model.**

---

## 2. DEAD: deeper prefetch / bigger I/O ring

**The hypothesis.** `DensePingPongStore` keeps 2 slots and issues one layer of lookahead
DMA. If the stall in §0 is queue-idle time rather than bandwidth, a deeper ring should
convert it into overlap.

**Implementation (kept, default off).** `n_slots_` is now a runtime ring depth,
`MOKSHA_PREFETCH_SLOTS` ∈ [2,6], default 2 (bit-identical to the old ping-pong). The
prefetch loop issues DMA `n_slots_-1` layers ahead and the I/O queue depth scales with
the ring. `plan_arena()` reserves `ring_slots * slot_stride` so a deeper ring cannot OOM.
Two latent bugs were fixed on the way: the completion tag decoded the slot with `& 1`,
which silently credits the wrong slot for any ring deeper than 2 (the first 3-slot run
hung forever), and the queue depth was pinned at 16.

**The measurement.** 3 runs each, 24 tokens, 165 MiB model, 128 MiB of it resident:

| ring depth | tg32 tok/s | stall ms/tok | compute ms/tok |
|---|---|---|---|
| 2 (baseline) | 11.2 / 11.5 / 11.5 | 37.3 | 35.6 |
| 3 | 11.2 / 11.2 / 11.4 | 52.7 | 38.0 |
| 4 | 11.0 / 11.4 / 11.8 | 50.7 | 37.4 |

**Flat within noise.** The reason is in the buffered-vs-direct numbers at the top: once
any part of the model is in page cache, the read path is already far ahead of the
kernels. The stall that remains is real device bandwidth for the resident miss, not an
idle queue, and no amount of lookahead creates bandwidth that does not exist.

**Verdict: dead as a throughput lever.** Kept as an env-gated dial because it is
zero-risk at the default and it is the correct control for the next experiment (below).

---

## 3. DEAD: re-ordering bytes

Any scheme that reads the same number of bytes in a friendlier order — layout
transforms, interleaved streams, access-pattern shaping — is bounded by the same device
bandwidth. Given §2 shows the queue is never the constraining resource, there is no
ordering gain to collect. This was already the stated acceptance rule (re-ordering same
bytes is worthless) and the measurement now justifies it.

---

## 4. DEAD (for this problem): 3-bit base + low-rank correction

Quality per byte, not bytes per token. It does raise quality at a given footprint, and
it is worth doing for *context* (KV is already compressed 3.13x at needle MRR 1.0000):
but it does not reduce the number of FFN bytes a token must read unless the overall
bit-width drops. The thing that reduces bytes is *fewer bits per weight*, full stop —
which is §5, and it is a quantization choice, not a sidecar feature.

---

## 5. THE ONLY THING THAT MOVED: residency, and it is an allocation decision

The measured spread on `dense-1g` (492 MiB) at a 4096 MiB budget, from
docs/TEST_PLAN_AND_STATUS.md:

| `--slot-frac` | RSS | cold bytes read | tok/s |
|---|---|---|---|
| 0.00 | 400.1 MiB | 3564.0 MiB | 3.40 |
| 0.50 | 475.6 MiB | 2376.0 MiB | 4.30 |
| 0.75 | 548.7 MiB | 1188.0 MiB | **9.20** |
| 1.00 | 585.9 MiB | 0.0 MiB | 9.20 |

**2.7x for +149 MiB of RAM.** Nothing else measured in this repo comes close. Every
byte resident is a byte not read, and the relationship is close to linear until the
working set fits.

The obvious follow-up the numbers point at: *which* layers get pinned is currently a
fixed positional heuristic (prefix ≈50%, the final LM_head anchor, strided interior
anchors) — `src/moe/dense_pingpong_store.cpp:120-162`. Profiling which layers
contribute most per byte, and pinning by that instead of by position, is the one
remaining unmeasured idea that could beat the table above. It is cheap to test (a
`--slot-frac` sweep with a different pinning order) and it does not need the sidecar to
change format. **This is the next experiment, not a deeper ring.**

---

## 6. The honest ceiling for 30–40 GB dense on 16 GB

Model the steady state as `time/token ≈ max(bytes_to_read / device_BW, kernel_time)`.

- A 40 GB dense model has ~2/3 of its weights in the FFN, and all of them are read every
  token. The sidecar's plane-0-only mode cuts that by the measured **44.4%** — that is
  the entire format-level gain available, and it is already implemented.
- At a laptop NVMe's 3 GB/s, 40 GB/token is 13.3 s/token; with the plane-0 cut, ~7.4 s.
- Locality cannot improve on that, because §1 shows there is no locality: every byte is
  wanted every token.
- Kernel time at the same size is minutes per token on a 2-core host and single-digit
  seconds on a modern laptop — comparable to the I/O floor, so both must be attacked and
  neither alone helps.

**So: 40 GB dense on 16 GB lands at roughly 5–15 s/token (0.07–0.2 tok/s).** Usable for
batch and for one careful answer; not interactive. Nothing in the sidecar's design space
changes that, because the sidecar's job is to make a *fraction* of the weights hot, and
for a dense model there is no fraction to make hot.

The only category change is fewer bits per weight (§4/§5): a 40 GB Q4_K model at Q2_K is
~18 GB, still above 16 GB, but the marginal GB read per token falls proportionally. That
is a quantization decision the sidecar can exploit but cannot invent.

---

## 7. What to do next, in order

| # | Experiment | Cost | Decides |
|---|---|---|---|
| 1 | Pinning by profiled per-layer contribution instead of position (§5) | ~1 day, no format change | whether the 2.7x gets better at fixed RAM |
| 2 | Re-run `--slot-frac` sweep at 0.75/0.9/1.0 on a ~2 GB model | hours | where the working set actually fits |
| 3 | `MOKSHA_PREFETCH_SLOTS` ∈ {2,4} at *cold* cache on a model larger than RAM | hours | whether §2 is bandwidth or page cache; the 165 MiB fixture is too small to tell |
| — | Panel-granular caching (§1) | — | **closed, measured** |
| — | Deeper prefetch as a throughput lever (§2) | — | **closed, measured** |
| — | Re-ordering bytes (§3) | — | **closed, by construction** |

For MoE the story is different and unchanged: routing gives a real per-token subset, which
is why the same sidecar gets 2.6–6x there. Dense and MoE are not the same problem and
should not share a punch list.
