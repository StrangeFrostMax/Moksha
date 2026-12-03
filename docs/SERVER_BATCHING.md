# Server-side request batching (`--slot-count`)

Status: **shipped and measured.** Batching is opt-in (`--slot-count 1` is still the
default and still runs the old serial loop byte-for-byte).

---

## 1. What was actually missing

The engine has decoded multiple sequences in one streamed weight pass since Gate G9
(3.30× at B=4, bit-exact). None of it reached `moksha-serve`, for two structural reasons:

1. **No two requests were ever alive at once.** `serve_loop` accepted a connection,
   served it to completion, closed it, and only then called `accept()` again. There was
   nothing to batch with.
2. **No decode driver for a batch.** `generate()` runs prefill + decode for exactly one
   sequence; the batch API wants `batch_prefill_slot()` per slot and then
   `batch_decode_step()` in lockstep.

So the work was: a cooperative scheduler that holds several requests, a lockstep decode
loop on top of the batch API, and a CLI flag. It was **not** a new kernel and not a new
engine primitive.

## 2. Design

`CoScheduler` (in `src/server/openai_server.cpp`), POSIX only, matching the HTTP server:

| Concern | Decision | Why |
|---|---|---|
| Prefill | one request at a time, unchanged `moksha_prefill` | it is weight-bound at width 1 either way; a second attention implementation would be a second thing to get wrong |
| Decode | `moksha_batch_decode_step()` for 2..N requests | the only place the engine multiplexes |
| Join window | `--batch-window-ms`, default 3 | bounds added latency for a lone request |
| Streaming (`stream:true`) | bypasses the scheduler entirely | a client must see its first token, not wait for batch-mates |
| `n > 1` | bypasses | already sequential on one KV cache |
| Gated DeltaNet models | refused by `moksha_batch_begin`, which the server propagates | recurrent state is per-sequence; refusing beats silently degrading |
| Context | split N ways by the engine | `--ctx` must be raised; the engine refuses an uneven split |

A finished slot keeps stepping (its output is discarded) because the batch is in
lockstep. That is the throughput-for-tail-latency trade, and it is why batching is opt-in.

## 3. A pre-existing bug this found: the server dropped every first token

Gate L compares the batched answer to the serial answer for the same request. They
disagreed, and the reason was **not** batching:

```
serial : "text":"\u0019\u000b\u000b"     (3 chars, completion_tokens 6)
batched: "text":"\u0019\u000b"           (2 chars ...)
```

`generate()` sampled the first token from the prefill logits and then immediately called
`decode_step()` on it **without emitting it**, so every completion ever served started at
the *second* predicted token. It was invisible in practice because the synthetic
vocabulary detokenizes to non-printable bytes that the JSON writer escapes, and nobody
had compared two paths token-for-token.

Fixed by reordering to emit-then-advance, which is what `moksha_cli` and the batch driver
both already did. All three paths now produce the same stream.

This is the argument for keeping Gate L even though Gate G9 already proves the engine
bit-exact: G9 says the *engine* agrees with itself; L says the *server* does.

## 4. Measurements

Host: 2 physical cores, 3 GB RAM. Fixture: `moksha-genmodel /tmp/t/dl.gguf dense-large`
(173 MB, 24 layers, d_model 1024, vocab 8192), Q4, `--ctx 4096`, `--threads 2`.
24 generated tokens per request, identical prompt, `temperature 0`.

### Resident regime (`--ram-mb` unset) — the model fits in RAM

| Concurrent requests | `--slot-count 1` | `--slot-count 4` | Speedup |
|---|---|---|---|
| 4 | 3765 ms | 3478 ms | **1.08×** |

**Low, and legitimately so.** A 173 MB model on a 3 GB box is fully resident, so the
per-token cost is CPU arithmetic, not weight traffic — and batching shares *reads*, not
FLOPs. There are also only 2 cores. This number is the honest "batching does not help
when you are not I/O-bound" result, and it should be quoted as such.

### Streaming regime (`--ram-mb 150`) — the model does NOT fit, layers are streamed

| Concurrent requests | `--slot-count` | Wall time | Speedup |
|---|---|---|---|
| 1 (lone, x3) | 1 | 4524 ms | — |
| 1 (lone, x3) | 4 | 4533 ms | **0.998× (no penalty)** |
| 2 | 1 → 2 | 8680 → 4589 ms | **1.89×** |
| 4 | 1 → 4 | 18709 → 5778 ms | **3.24×** |

The 3.24× at B=4 reproduces the engine's Gate G9 figure (3.30×) through the full HTTP
stack, which is the point: prefill, tokenization, JSON, and the scheduler add ~2%.

### Output fidelity

All 4 concurrent answers were **byte-identical** to the serial answer in both regimes,
verified on the 173 MB fixture as well as in Gate L's synthetic model.

## 5. What this does and does not buy

Does:
- raises aggregate throughput ~3.2× for concurrent clients on an I/O-bound deployment;
- leaves single-client latency untouched (0.998×);
- costs nothing when disabled (default `--slot-count 1` is the old loop).

Does not:
- help when the model is resident and you are CPU-bound (1.08×);
- speed up one request on its own;
- work on Gated-DeltaNet architectures, which are refused.

## 6. Gate L

`tests/test_gateL_server_batching.cpp`

| Check | Assertion |
|---|---|
| L1 | serial baseline answers all 4 requests |
| L3 | **batched bodies byte-identical to serial, all 4 slots** (ids/timestamps normalized) |
| L4 | reports timing (not asserted: a 2-layer model measures the machine, not the change) |
| L5 | a non-multiplexable model is refused by both engine and server |
| L6 | a streaming request ignores a 1000 ms join window and returns in ~2 ms |
| L7 | 401 / 400 / `/health` / recovery all still behave through the scheduler |

Registered in `Makefile` and `CMakeLists.txt`, so it runs on every platform (no-op on
Windows, like Gate I).
