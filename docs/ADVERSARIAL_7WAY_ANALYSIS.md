# Adversarial Seven-Way Analysis — Moksha v1.6

**Date:** 1 December 2026
**Branch base:** `424c674` (PR #51 merged)
**Method:** seven independent adversarial lenses, each run as a separate pass with its
own definition of "better", then cross-examined against each other. A lens that found
nothing is reported as having found nothing — §9 lists them.

**Every finding below was reproduced in this session** on generated GGUF models with
`moksha-serve` on a live socket or `moksha-bench` in-process. Reproduction commands and
raw numbers are attached to each. Nothing here is inferred from reading alone unless it
says so.

**Headline:** the previous audit (`UNIFIED_ARCHITECTURE_V2.md`) ranked "no quality
yardstick" as the top gap. That was wrong about the priority. The top gap is that **the
measurement instruments that already exist are unreliable, and the model loader accepts
inconsistent files silently.** Both produce numbers that look like evidence and are not.

---

## §0. The seven lenses

| # | Lens | Question it asks | Definition of "better" |
|---|---|---|---|
| 1 | **Performance engineer** | Where do the cycles actually go? | tokens/sec, stall fraction |
| 2 | **Adversary** | What can I make it do that it must not? | no wrong output, no crash, no hang |
| 3 | **Correctness auditor** | Where is a claim asserted but unenforced? | invariant holds or is checked |
| 4 | **Numerics specialist** | Where is the math approximate without a bound? | error bounded and stated |
| 5 | **Maintainer** | What will rot, and what will mislead the next person? | a check fails when it should |
| 6 | **Skeptic** | Which published numbers are real? | reproducible or marked NOT RUN |
| 7 | **Product/user advocate** | What does a user hit in the first ten minutes? | a working, honest default |

Lens 6 is the one that attacked the others. Lenses 1, 3 and 4 all produced numbers in
this session that lens 6 then invalidated. That interaction is the main result of this
document, so it is reported first.

---

## §1. The instrument problem (lens 6 attacking lenses 1, 3, 4)

### A1 — `moksha-bench` takes ten flags and silently ignores every other argument (P0)

`tools/moksha_bench.cpp` parses exactly these: `--model`, `--emit-synthetic`,
`--synthetic`, `--eval-matrix`, `--pp`, `--tg`, `--ctx`, `--loop`, `--loop-layers`,
`--loop-renorm`. There is **no unknown-argument rejection** anywhere in the parser, and
in particular **no `--threads`, no `--regime`, no `--slot-frac`, no `--ram-mb`.**

Reproduction:

```
$ ./build/bin/moksha-bench --model /tmp/moel.gguf --threads 2 --regime paged --slot-frac 0.0
$ ./build/bin/moksha-bench --model /tmp/moel.gguf --threads 2 --regime paged --slot-frac 0.9
```

Both print the *same* line, because `--threads`, `--regime` and `--slot-frac` were
discarded. During this analysis I initially read the three `slot-frac` rows as evidence
that "budget does not affect residency" — a serious claim. It was an artefact: I was
comparing three runs of the same command.

```
slot-frac=0.1  tg32: 98.5  P hits=1466 misses=229
slot-frac=0.5  tg32: 104.9 P hits=1466 misses=229
slot-frac=0.9  tg32: 98.5  P hits=1466 misses=229
```

Identical counters across a 9× range. The `tg32` column still *varied* (98.5 / 104.9 /
98.5), which is what made it look like a real experiment with noise rather than a
constant.

**Why this is P0 and not hygiene.** It is the fourth instance of the exact pattern
`UNIFIED_ARCHITECTURE_V2.md` F1 recorded (batched decode and speculation both unreachable;
12 flags missing from the server). But those three instances made a feature *unavailable*.
This one makes a tool **lie**: it accepts the flags a user would obviously try, ignores
them, and prints a confident measurement line. The existing `check_doc_claims.sh` cannot
see it, because it compares documents to code, not command lines to parsers.

**The one-line class of fix** is the same as F1's Binder: a single flag table that both
parses and rejects, compiled into every tool. Until then, every number produced by
`moksha-bench` is of unknown configuration.

### A2 — decode throughput is not reproducible to better than ±20%, and the tool reports one pass (P1)

Ten identical runs, same model, same command:

```
8605  8753  9037  9073  9198  9266  9532  9592  9627  12180   tok/s
min 8605 · median 9266 · max 12180 · spread 1.42x
```

`moksha-bench` performs **one** timed pass and prints it. There is no repetition, no
median, no discard of a warm-up pass.

Earlier in the same session a looser loop over `--threads 1 2 4` produced
`8865 / 2773 / 11728 / 2045 / 9527 / 2335` — an apparent 5.7× "spread" that I briefly
read as a thread-scaling anomaly. It was noise, amplified by the flag being ignored
(A1). **Two separate misreadings in one session, from one tool.**

Consequence: this repository cannot currently distinguish a 10% optimisation from
measurement noise. Any A/B in the register or the docs that was produced with a single
`moksha-bench` pass is not evidence. That includes numbers I would otherwise be tempted
to cite.

**Fix:** report `n=5` runs, median and IQR; refuse to print a result whose IQR exceeds
some fraction of the median; discard the first pass explicitly.

### A3 — `--threads` selects nothing (P1)

`moksha_config.n_compute_threads` is read (`cfg_.n_compute_threads` appears in
`engine.cpp`), so threads work through the *CLI*, but `moksha-bench` cannot set it. On
this 2-vCPU sandbox the observable was `compute 8.2 ms/tok` unchanged across every
invocation. The tool that exists to answer "how fast" cannot answer "how fast with N
threads".

---

## §2. The loader accepts inconsistent files (lenses 2 and 3) — the most serious finding

### A4 — a GGUF that declares shared experts but omits their weights opens successfully and produces wrong logits (P0)

`src/vm/bytecode.cpp:292-298` binds the four shared-expert tensors with the return value
**discarded**:

```cpp
std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_shexp.weight", l);
(void)bind_resident_tensor(gguf, hp, name, arena, &lb.w_gate);      // <- no check
std::snprintf(name, sizeof(name), "blk.%u.ffn_up_shexp.weight", l);
(void)bind_resident_tensor(gguf, hp, name, arena, &lb.w_up);        // <- no check
std::snprintf(name, sizeof(name), "blk.%u.ffn_down_shexp.weight", l);
(void)bind_resident_tensor(gguf, hp, name, arena, &lb.w_down);      // <- no check
std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp_shexp.weight", l);
(void)bind_resident_tensor(gguf, hp, name, arena, &lb.w_shexp_gate_inp);
```

The header still says `expert_shared_count = 1`, so the execution plan routes through the
shared-expert path while four of its tensors are null.

Reproduced by renaming the six `shexp` tensor names in a fixture, leaving the KV header
untouched:

```
header says expert_shared_count=1, tensors RENAMED away:
  open    -> OK          <-- a partially-bound model opened
  prefill -> OK (and produced logits)
```

Measured divergence against the complete model on identical tokens:

| metric | value |
|---|---|
| max \|logit diff\| | 0.1818 |
| mean \|logit diff\| | 0.0493 |
| max \|logit\| | 1.351 |
| **relative error** | **13.5%** |

There is no warning, no error code, no stat. The model runs at 13.5% logit error
indefinitely. Every downstream claim measured on such a file — perplexity, KL, acceptance
rate — would be wrong, and no gate would say so.

**This is worse than a crash**, because a crash is falsifiable.

### A5 — a missing dense FFN gate is also silently accepted (P0)

`bytecode.cpp:354`:

```cpp
std::snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
(void)bind_resident_tensor(gguf, hp, name, arena, &lb.w_gate);   // no check
std::snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
if (!bind_resident_tensor(gguf, hp, name, arena, &lb.w_up)) { return false; }  // checked
std::snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
if (!bind_resident_tensor(gguf, hp, name, arena, &lb.w_down)) { return false; } // checked
```

`gate` is the *only* one of the three with no check. Renaming just that tensor:

```
dense FFN gate tensor missing (up/down present):
  open    -> OK          <-- SILENTLY HALF-BOUND
  prefill -> OK (garbage logits)
  logit[0..3] = 0.238491 0.742483 0.435936 -0.201634
```

A SwiGLU FFN without its gate is not an approximation — it is a different function. The
engine computes `down(silu(null) * up(x))` and the null operand is a null-pointer read
that happens to be guarded somewhere (the logits are finite), so this should also be
checked under ASan.

### A6 — there is no shape validation of FFN tensors whatsoever (P0)

`bind_resident_tensor` records `cols`/`rows` from the file and returns; it never compares
them to `hp.d_model` or `hp.n_ff`. Across the whole binder there is exactly **one** shape
assertion, for a fused Q projection:

```
$ grep -c "rows ==\|cols ==\|rows !=\|cols !=" src/vm/bytecode.cpp
1
$ grep -n "rows ==\|cols ==" src/vm/bytecode.cpp
164:  if (!lb.is_gdn && (lb.wq.rows == 2 * hp.n_heads * hp.head_dim)) {
```

So a GGUF whose `ffn_gate` has the wrong `ne[0]`/`ne[1]` — a mis-converted checkpoint, a
partially-downloaded file, a bit-flipped tensor-info table — binds, plans, and executes
against buffers sized from a different assumption. The kernel then reads a row length the
tensor does not have. This is the classic shape-confusion read.

**Not yet reproduced** (it needs a hand-patched `ne[]` table, which the fixture builder
does not expose). Marked **NOT RUN** rather than claimed.

### A7 — the whole GGUF load path is unvalidated by the test suite (P1)

All 31 gates obtain their model from `write_synthetic_model_gguf()` — the same generator
that produces well-formed files. `grep -l write_synthetic_model_gguf tests/*.cpp` matches
28 of 31. **No gate opens a deliberately malformed, truncated or inconsistent GGUF.**

That is why A4, A5 and A6 exist: the loader's error paths are the least-tested code in
the engine, and they are the first code to touch unverified bytes from the internet.

---

## §3. Concurrency and the server (lens 2)

### A8 — CONFIRMED FIXED: three concurrent requests on a 4096 context (regression guard)

The P0 fixed in PR #51 was verified end-to-end against a live socket, not just in a gate:

```
13/13 requests http=200 across 3-, 4- and 5-concurrent bursts on ctx=4096
worker log: "[moksha-serve] batch width 3 -> 2 (context must divide evenly; ...)"
```

Engine-level confirmation on the same file: `batch_begin(2)->2`, `batch_begin(3)->2`,
`batch_begin(4)->4`.

This is reported because a finding that old behaviour **no longer** occurs is as valuable
as a new one, and because the gate alone did not prove the server used the fitted width —
the log line did.

### A9 — nothing bounds how many concurrent connections are queued (P2)

40 concurrent requests against `--slot-count 1` all completed (40/40, 129 ms total,
max latency 117 ms) because the backlog and the 120 s socket timeout absorb them. But
there is **no admission control**: the server accepts every connection, then serialises
them into a backlog whose depth is the kernel's `SOMAXCONN`. With `--slot-count 4` and 400
clients, 396 wait 120 s each in a queue nobody can see, and a client that times out
earlier has already been counted as resident.

**Not reproduced as a failure** — 40 is too few to exhaust the backlog here. Marked
**NOT RUN** for the saturation case; the absence of any counter or cap is read from code.

### A10 — auth comparison is not constant-time (P3)

`openai_server.cpp`:

```cpp
const bool ok = (klen == want_len) && std::memcmp(key, opts_.api_key, klen) == 0;
```

`memcmp` short-circuits on the first differing byte, so the time to reject leaks the
length of the matching prefix. Mitigated in practice by the network and by
`set_socket_timeouts(fd, 120)` dominating; wrong-key rejection measured **0.23 ms**
median vs 0.90 ms for a correct key (the difference is the work, not the comparison).
P3: worth fixing (a `volatile` XOR-accumulate loop is four lines) but not a practical
oracle here.

### A11 — what the adversary could NOT break (worth recording)

| attack | result |
|---|---|
| 32 MB body cap | enforced (`kMaxRequestBytes`, `http.h:22`) |
| unbounded headers | capped at the same 32 MB, returns **413** |
| 8 MB body with a wrong API key | rejected **401 in 6 ms** — auth runs before the body is read |
| slowloris | `SO_RCVTIMEO`/`SO_SNDTIMEO` = 120 s on every accepted socket |
| 40 concurrent | 40/40 completed |
| rate limiting | **absent entirely** (`grep -c 'rate.limit\|429\|throttle'` = 0) — a local server, so arguably correct, but it is an undocumented choice |

The HTTP layer is in better shape than the model loader. That is the opposite of what
the code size would predict (`openai_server.cpp` is 1,689 lines against
`bytecode.cpp`'s few hundred), and it is because the server's failure modes are visible.

---

## §4. Numerics (lens 4)

### A12 — quantisation error is characterised per tensor but never end-to-end (P1)

`docs/OPTIMISATION_GAPS.md` carries a weight-RMSE ladder (Q4_K 7.95%, Q2_K 33.1%,
Q1_0 60.9%). These are **per-tensor weight** errors. The engine has no measurement of
logit-level or token-level error for any of them on a real file.

The 13.5% logit divergence in A4 is, accidentally, the first end-to-end number this
repository has — and it was produced by a *bug*, not by a yardstick.

Everything in `UNIFIED_ARCHITECTURE_V2.md` §6.2 (the Yardstick) assumes the model loader
is trustworthy. A4/A5/A6 mean it is not: the yardstick would measure the loader as well
as the codec, and the two would be indistinguishable. **§6.2's ordering must change: fix
the loader before building the yardstick.**

### A13 — the KV error model is stated as a reduction, not as a bound (P2)

SEAL4 is documented as "17.85× dot-error reduction at a 99.9%-energy mean". That is a
*relative* figure against ROTO4 on a fixture. It does not bound the attention weight error
seen by the softmax, which is what propagates. Reading the doc alone, a consumer cannot
say "4-bit KV costs at most X in KL". This is a documentation-shape problem more than a
code one, but it is the kind that survives into shipping decisions.

---

## §5. Structure and maintenance (lens 5)

### A14 — twelve call sites discard a boolean that signals "this model cannot run correctly" (P1)

The `(void)bind_resident_tensor(...)` pattern appears at `bytecode.cpp:189, 192, 194, 292,
294, 296, 298, 354, 417`. Two of these are deliberate fallbacks (an alternative tensor
name, and an MTP projection that is genuinely optional); the rest are the loader declining
to know whether the model is complete.

The fix is not "check all of them" — it is to make completeness a **property of the
result**: bind into a temporary, count the failures, and fail `open()` with the list. The
reason this did not happen is that `bind_resident_tensor` returns `bool` for two unrelated
meanings ("absent" and "present but unreadable"), so callers cannot tell a legitimate
optional tensor from a corrupt mandatory one.

### A15 — `engine.cpp` is 5,098 lines and the ordering contracts are prose (carried over)

Unchanged from `UNIFIED_ARCHITECTURE_V2.md` F6. Not re-litigated here; the P8 extraction
remains the smallest useful change.

### A16 — 31 gates and not one of them feeds the engine a bad file (extends A7)

The suite is strong on *behaviour* (bit-exactness across regimes, gate-can-fail
discipline) and empty on *input validation*. A single gate that takes a good fixture,
applies a list of mutations (truncate, rename a tensor, shrink `ne[]`, corrupt a KV
entry), and asserts `open()` fails with a specific message would cover A4–A6 in one file.
That is a higher-value gate than any of the 31 currently present, because those 31 all
assume the file is good.

---

## §6. Product (lens 7)

### A17 — the first thing a user does is pass flags that do not exist, and nothing says so (P0-adjacent)

This is A1 seen from the user's side. `moksha-bench --threads 4` is the first command a
performance-minded user types. It succeeds, prints a number, and is meaningless.

### A18 — `/v1/responses` and `/v1/embeddings` return 501 with no roadmap surface (P2)

Unchanged from F5 in the previous doc. A client library that probes for these gets a 501
and no guidance.

### A19 — a model that half-loads still serves requests (P0)

A4/A5/A6 combined: a user who downloads a truncated checkpoint gets a server that starts,
answers every request in 13.5%-wrong text, and reports `/health` = ok. There is no way to
ask the server "are you sure you loaded what you think you did". A `--verify` flag that
binds every tensor and reports completeness is small and would make the failure
falsifiable.

---

## §7. Cross-examination — where the lenses disagreed

The lenses were run independently, then compared. Three real disagreements:

**Disagreement 1 — what is the top priority.**
Lens 1 said *threads do not scale*; lens 6 showed the thread flag does not exist and the
"scaling" was noise. **Lens 6 wins.** Performance work is currently unmeasurable.

**Disagreement 2 — whether the yardstick should come first.**
Lenses 4 and 7 said yes (no quality number exists anywhere). Lens 3 showed the loader is
unvalidated. A yardstick built now would silently measure loader corruption as codec
error. **Lens 3 wins on ordering**: loader validation must precede the yardstick, which
is a direct revision of `UNIFIED_ARCHITECTURE_V2.md` §6.2.

**Disagreement 3 — whether the server or the engine is the weak point.**
Lens 2 assumed the 1,689-line HTTP server was the risk; it survived every attack tried.
The few-hundred-line binder is where a 13.5% silent error lives. **Lens 2 loses**: code
size predicted the wrong file. Visibility, not size, determines which component is safe.

**What no lens found.** No memory-safety bug in the hot path (ASan/UBSan clean,
31/31, as of `424c674`); no crash; no hang; no data race observed; no auth bypass. The
engine is not fragile in the ways adversarial testing usually breaks things. It is
fragile in the ways that produce *wrong answers*, which is harder to notice.

---

## §8. Revised priority (supersedes `UNIFIED_ARCHITECTURE_V2.md` §7.2 ordering)

Ordered by (silent-wrongness removed) × (cost to fix). The first three are new.

| # | Item | Fixes | Cost | Why it is here |
|---|---|---|---|---|
| **N1** | **Loader completeness + shape validation** | A4, A5, A6, A14, A19 | 3–5 days | Turns a 13.5% silent error into a refusal. Nothing else can be trusted until this is in. |
| **N2** | **Bad-input gate** (mutate a good fixture 6 ways; assert each fails with a message) | A7, A16 | 2–3 days | Makes N1 permanent; the only gate that tests the untested half. |
| **N3** | **Bench honesty**: reject unknown flags, n=5 + median + IQR, discard pass 1 | A1, A2, A3, A17 | 3–4 days | Without it no other number in this repo is evidence. |
| N4 | P2 Yardstick (quality: ppl / top-1 / KL vs Q8_0) | A12, and §6.2 | 3–5 days | Now correctly ordered *after* N1. |
| N5 | P1 Binder (one flag table, all tools, rejects unknown) | F1, A1 | 1 wk | N3 is its minimal version; N5 makes it structural. |
| N6 | P6 lookahead per-source attribution | F4 | 1 wk | Still unmeasured; still paying for two predictors. |
| N7 | Connector back-pressure + a visible queue counter | A9 | 1 wk | NOT RUN; only matters at >40 clients. |
| N8 | `--verify` flag on the server | A19 | 2 days | Cheap; makes A4 diagnosable by a user. |
| — | P3, P4, P5, P7, P8 from the previous doc | — | unchanged | Not reprioritised by this analysis. |

**The single sentence:** this engine's ceiling is not set by its kernels or its
scheduler, both of which are in reasonable shape; it is set by the fact that **its
instruments and its loader both accept input they should reject**, so neither a speedup
nor a regression can currently be believed.

---

## §9. Lenses that found nothing (reported, not omitted)

| Lens | Outcome |
|---|---|
| 2 (adversary) | Broke nothing in the HTTP layer: body cap, header cap, auth-before-body, socket timeouts and a 40-client burst all held. Its one real find (A9) is unexercised at this scale. |
| 5 (maintainer) | The 129 `(void)` casts are almost all legitimate (log writes, `madvise`, affinity). No dead `moksha_config` field: all 38 are read somewhere as `cfg.X` or `cfg_.X`. That check was worth running — my first pass wrongly reported 18 unread fields because it only grepped `cfg.`. |
| 7 (product) | Beyond A17–A19 it agreed with the other lenses rather than adding its own; recorded as corroboration, not as independent evidence. |

---

## §10. Reproduction index

| ID | Command / artefact |
|---|---|
| A1 | `grep -cE '"--[a-z-]+"' tools/moksha_bench.cpp` → 10; no unknown-arg branch |
| A2 | 10× `moksha-bench --model /tmp/q25s.gguf` → 8605…12180 tok/s |
| A4 | rename `shexp`→`SHEXP` in a fixture; `moksha_open` → OK; 13.5% logit divergence |
| A5 | rename `blk.0.ffn_gate.weight`; `moksha_open` → OK |
| A6 | `grep -c "rows ==\|cols ==" src/vm/bytecode.cpp` → 1 |
| A7 | `grep -l write_synthetic_model_gguf tests/*.cpp` → 28 of 31 |
| A8 | `moksha-serve --ctx 4096 --slot-count 4` + 3 concurrent curls → 3×200; fit log line |
| A9 | 40 concurrent → 40/40; absence of counter read from code |
| A10 | wrong key 0.23 ms vs right key 0.90 ms; `memcmp` at `authorize` |
| A11 | 8 MB body + wrong key → 401 in 6 ms |

Models used: `moksha-genmodel qwen25-small` (4 layers, ctx 2048, d_model 128) and
`moe-large` (24 layers, 32 experts, 201 MiB). Sandbox: 2 vCPU, AVX2 (no AVX-VNNI).
All numbers are from this 2-vCPU sandbox and **do not transfer** to other hardware.
