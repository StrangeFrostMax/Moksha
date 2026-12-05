# N1 / N2 / N3 — reproduction before the fix

Commands in this file were run on branch `arena/193c0ad4-moksha` at commit `81a24da`,
before any source change. Each block is the literal command and its literal output.
This exists so the gates added in the same pull request can be checked against a
failure that was actually observed, not one that was assumed.

Sandbox: 2 vCPU, AVX2 without AVX-VNNI. Timing numbers describe this machine only.

---

## R1 — A missing shared expert binds to nothing, and the model still runs

`bytecode.cpp:292-298` binds `ffn_{gate,up,down}_shexp` with `(void)`. The fixture
declares `<arch>.expert_shared_count = 1`, so `hp.n_shared_experts == 1` and the
engine will call `execute_shared_expert()` on every MoE layer. The bindings are null,
and `execute_shared_expert()` begins with `if (!lb.w_up.ptr || !lb.w_down.ptr) return;`
— so the tensor the architecture file promises is silently absent from the forward pass.

```
$ ./build/bin/moksha-genmodel /tmp/repro_moe.gguf moe-tiny
wrote /tmp/repro_moe.gguf (arch=qwen3moe vocab=512 layers=4 d_model=128 experts=8)

sidecar -- rename the three shared-expert tensor names in the header, nothing else
  ("ffn_gate_shexp" -> "FFN_GATE_SHEXP", same for up/down)

$ ./build/bin/moksha --model /tmp/repro_moe_broken.gguf --prompt hello --max-tokens 4
hellotok_411tok_353tok_325 <U+FFFD>
  Prefill : 6 tok in 1.06 ms (5671.4 tok/s)
  Decode  : 3 tok in 0.51 ms (5884.3 tok/s)
rc=0
```

The healthy model emits `hellotok_411tok_353tok_325` — **the same tokens**. With this
fixture the shared expert contributes a rounding-level amount, so the corruption is
invisible in the token stream and only visible in the logits. That is the point: there
was no diagnostic of any kind, and the run was a success by every signal the tool
reports. The earlier 13.5% relative logit error (adversarial analysis, A4) was measured
with a fixture where the shared expert carries more weight.

**Expected after N1:** `moksha_open` returns `MOKSHA_ERR_BAD_GGUF` and the CLI prints
`Failed to open '...': bad or unsupported GGUF (Missing blk.0.ffn_up_shexp.weight ...)`.

## R2 — A missing dense FFN gate binds to nothing, and changes the answer

`bytecode.cpp:354` binds `ffn_gate.weight` with `(void)` while `ffn_up` and `ffn_down`
on the next two lines are checked. `execute_dense_ffn()` branches on `lb.w_gate.ptr`
(`engine.cpp:1778`): present means gated activation, absent silently means an ungated
ReLU2-style FFN. The declared architecture is SwiGLU.

```
$ ./build/bin/moksha-genmodel /tmp/repro_dense.gguf dense-large
wrote /tmp/repro_dense.gguf (arch=llama vocab=8192 layers=24 d_model=1024 experts=0)

sidecar -- rename "blk.5.ffn_gate.weight" -> "blk.5.FFN_GATE.weight"

$ ./build/bin/moksha --model /tmp/repro_dense.gguf        --prompt hello --max-tokens 4
hellotok_6988tok_1804tok_7979tok_4650      rc=0
$ ./build/bin/moksha --model /tmp/repro_dense_broken.gguf --prompt hello --max-tokens 4
hellotok_3929tok_3854tok_1281tok_4795      rc=0
```

Different continuation, exit code 0, no warning. The activation for layer 5 changed
shape because a tensor was absent, and absence was indistinguishable from "this model
is not gated".

**Expected after N1:** open fails naming `blk.5.ffn_gate.weight`.

## R3 — A hybrid GDN model missing its decay/beta projections opens

`bytecode.cpp:189-194` binds `ssm_alpha` and `ssm_beta` with `(void)`. With
`gdn_stride = 2` and no `include_full_gdn`, the fixture writer omits both, and the
binder is content. The GDN kernel then runs with `alpha = beta = nullptr`
(`engine.cpp:1573-1612`), which is a different recurrence, not a missing one.

This one is deliberately *not* turned into a hard refusal: see the note in
`docs/ADVERSARIAL_7WAY_ANALYSIS.md` §8 and the `requires_warning` column of
`required_tensor_specs()`. The GDN fallbacks were documented in the binder as tolerated
variants, and the existing firmware is not the place to relitigate that. What changes is
that the tolerance is now **declared** rather than accidental: `resolve_required_bindings()`
reports it as a warning, the CLI prints it, and the bad-input gate asserts the warning
exists. Turning it into an error is a one-line change to `Requirement::severity` once a
real checkpoint is known to need it.

## R4 — `moksha-bench` accepts arguments it does not implement

```
$ ./build/bin/moksha-bench --nonsense-flag
  [RESIDENT   ] ctx=4096 | ... tg32: 1620.3 tok/s ...
  [PAGED_ASYNC] ctx=4096 | ... tg32: 1168.9 tok/s ...
rc=0
```

The same is true of `--threads`, `--regime`, `--slot-frac`, `--ram-mb`, and every other
flag a user would reasonably guess from the config struct. During the adversarial
analysis I used `--slot-frac` three times and concluded "budget does not affect
residency" from three runs of the same command; the `tg32` column varied enough between
them to look like an experiment. A tool that silently ignores an argument is worse than
one that has no such argument, because the second is discoverable from `--help`.

**Expected after N3:** `moksha-bench --nonsense-flag` prints the usage line, names the
offending argument on stderr, and exits 2.

## R5 — one pass, no dispersion, no repeat count

Ten identical runs of `moksha-bench` in the adversarial analysis produced
`8605 8753 9037 9073 9198 9266 9532 9592 9627 12180` tok/s — median 9266, spread 1.42x.
The tool reports a single pass with no median, no IQR, and no discarded warm-up, so a
number it prints is not an estimate of anything with a stated uncertainty.

**Expected after N3:** the tool reports `n`, median, p25..p75 and min..max, and takes
`--repeat`. During this work a CI probe step read a wrong fixture path and exited 0;
that class of failure is a separate issue and is not addressed here.

---

# After the fix

These are the same inputs, re-run on the same machine against the fixed build.

## R1 / R2 — refusal, with a diagnosis

```
$ ./build/bin/moksha --model /tmp/r1_broken.gguf --prompt hi --max-tokens 1
[moksha] Failed to open '/tmp/r1_broken.gguf': Corrupt or incomplete GGUF
  (blk.0.ffn_gate_shexp.weight is required (FFN gate (selects the activation)) and
   it is missing from the file; 3 required tensor(s) failed validation)
rc=1

$ ./build/bin/moksha --model /tmp/r2_broken.gguf --prompt hi --max-tokens 1
[moksha] Failed to open '/tmp/r2_broken.gguf': Corrupt or incomplete GGUF
  (blk.5.ffn_gate.weight is required (FFN gate (selects the activation)) and it is
   missing from the file; 1 required tensor(s) failed validation)
rc=1

$ ./build/bin/moksha --model /tmp/r1.gguf --prompt hi --max-tokens 1
hia            <- the unmutated fixture still loads and still runs
rc=0
```

The count in the message ("3 required tensor(s)") is the number of distinct failures,
not the number of `(void)` sites: all three shared-expert tensors are named by AD2,
and the first is quoted.

## R3 — the tolerated case now announces itself

```
$ ./build/bin/moksha --model /tmp/gdn_warn.gguf --prompt hi --max-tokens 1
[moksha] The model opened with tolerated substitutions; outputs will differ from the
fully-specified architecture:
layer 0: no attn_gate.weight or ssm_z.weight; the output gate is omitted (ungated DeltaNet)
layer 0: no ssm_alpha.weight; decay falls back to the constant default
layer 0: no ssm_beta.weight; write rate falls back to the constant default
layer 2: no attn_gate.weight or ssm_z.weight; the output gate is omitted (ungated DeltaNet)
layer 2: no ssm_alpha.weight; decay falls back to the constant default
layer 2: no ssm_beta.weight; write rate falls back to the constant default
```

## R4 — unknown arguments are errors

```
$ ./build/bin/moksha-bench --nonsense-flag
moksha-bench: unrecognized option '--nonsense-flag'
usage: ./build/bin/moksha-bench [options]
  ...
rc=2

$ ./build/bin/moksha-bench --threads
moksha-bench: --threads requires a value
rc=2
```

## R5 — repetition and dispersion

```
$ ./build/bin/moksha-bench --synthetic --pp 8 --tg 8 --repeat 3 --regime resident \
      --threads 1 --slot-frac 0.5 --ram-mb 2048
  [RESIDENT   ] ctx=4096 | loop x1 (4 passes/token, 0 looped layers) | pp8 / tg8 | n=2 (+1 warm-up)
      slot-frac=0.50 threads=1 ram=explicit
      prefill  median   2181.4 tok/s  [p25 2181.1, p75 2181.6]  min 2180.9 max 2181.8
      decode   median   1891.0 tok/s  [p25 1886.9, p75 1895.0]  min 1882.8 max 1899.1
      misses   median   0.0%       cold read median 0.00 MB
      decode IQR is 0.4% of the median -- a difference smaller than this is not a difference.
```

`--repeat 1` reports one number and says so, rather than printing a zero-width
interval and implying certainty.

## The `--slot-frac` result, re-measured

The analysis concluded from three identical runs that budget did not affect
residency. With the flag actually wired:

```
frac=0.05:  misses median  58.4%   cold read 8.81 MB
frac=0.35:  misses median  35.3%   cold read 5.33 MB
frac=1.00:  misses median  14.0%   cold read 2.11 MB
```

The original conclusion was not merely unsupported, it was backwards.

## A defect the new check found on its own

`write_synthetic_model_gguf` asked the tokenizer writer for `n_vocab` ids and then
sized the embedding table to `s.n_vocab`. The writer always emits 3 special tokens
plus all 256 byte tokens before padding, so requesting 256 produced 259 ids against a
256-row table -- three token ids (256, 257, 258) indexed past the end of the
embedding. Every gate using a small `n_vocab` had that latent overrun; nothing had
compared the two numbers because no shape check existed. The writer now returns the
count it emitted and the table is sized from it.

This is recorded rather than quietly fixed because it is the argument for N1 in one
paragraph: the check that was missing found a real bug in the fixtures within its
first hour, and the fixtures had been run hundreds of times.
