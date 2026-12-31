# Moksha OpenAI-Compatible Server (`moksha-serve`)

Run any Moksha-supported GGUF checkpoint as an **OpenAI-compatible remote LLM server**.
Any OpenAI SDK, LangChain, LlamaIndex, Continue/Cline, or `curl` script can point at it.

```bash
./build/bin/moksha-serve --model qwen3-8b-q4km.gguf --host 0.0.0.0 --port 8080
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://your-host:8080/v1", api_key="not-needed")
print(client.chat.completions.create(
    model="qwen3-8b-q4km",
    messages=[{"role": "user", "content": "Explain Hadamard KV caches."}],
).choices[0].message.content)
```

---

## 1. What is guaranteed

| Property | Detail |
| :--- | :--- |
| **Wire protocol** | HTTP/1.1, one request per connection, `Content-Length` bodies, `Expect: 100-continue` |
| **Response envelope** | Exact OpenAI field names: `id`, `object`, `created`, `model`, `choices[]`, `usage` |
| **Streaming** | `text/event-stream` SSE with `data: {...}\n\n` frames terminated by `data: [DONE]` |
| **Auth** | `Authorization: Bearer <key>` (scheme case-insensitive), or open with no `--api-key` |
| **Errors** | OpenAI error shape: `{"error":{"message","type","param","code"}}` with correct status |
| **Dependencies** | **Zero.** No TLS library, no JSON library, no HTTP library, no Python runtime. |
| **CORS** | `Access-Control-Allow-Origin: *` plus a `204` preflight, so browser clients work |
| **Isolation** | Each request resets the KV cache; concurrent clients are serialized, never corrupted |
| **Allocation** | **Not** zero-allocation. The server calls `malloc` on the per-request path -- the logits buffer it hands to `moksha_prefill`, the HTTP read/realloc growth, the JSON arena, and the chat-template scratch buffer (**24 call sites** across `openai_server.cpp`, `json.cpp`, `http.cpp`, `chat_template.cpp`). The *engine* still performs zero post-open heap allocation; the server is a heap-using caller of it, exactly as `docs/USER_GUIDE.md` §18 describes. A second heap-using component is `src/kernels/iq_quantize.cpp`, which allocates one-time IQ quantization lookup tables (grids, neighbor maps) at quantization time via `malloc` -- these run during model quantization, never during `moksha_open()` or decode |

Verified by **`Gate I`** (`tests/test_gateI_openai_server.cpp`): JSON parser round-trips, chat
templates for five families, real-socket request parsing, every route, SSE chunk framing,
JSON-validity of every stream frame, and KV isolation across sequential requests.

---

## 2. Endpoint matrix

| Method | Path | Status | Notes |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` · `/healthz` | **200** | Liveness. **No auth required.** |
| `GET` | `/` · `/v1` | **200** | Capability discovery |
| `GET` | `/v1/models` | **200** | Model list with `context_length` |
| `GET` | `/v1/models/{id}` | **200 / 404** | Single model |
| `POST` | `/v1/completions` | **200** | Legacy completion, streaming + `n>1` |
| `POST` | `/v1/chat/completions` | **200** | Chat, template-rendered per model family |
| `POST` | `/v1/embeddings` | **501** | No pooled-embedding head exists in the engine |
| `POST` | `/v1/responses` | **501** | Not implemented |
| `OPTIONS` | any | **204** | CORS preflight (before auth, as browsers send no credentials) |

`501` is deliberate: it is honest. The engine produces next-token logits and ships no trained
embedding head, so a fake 200 would be a lie a client could not detect.

---

## 3. CLI reference

```
./build/bin/moksha-serve --model <file.gguf> [options]
```

### Network

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--host <addr>` | `127.0.0.1` | `0.0.0.0` exposes every interface (needed for remote clients / containers) |
| `--port <N>` | `8080` | `0` picks an ephemeral port and prints it |
| `--api-key <key>` | *(none)* | Require `Authorization: Bearer <key>`; omit to run open |
| `--model-id <id>` | basename of `--model` | The `model` string reported and validated |
| `--system <text>` | *(none)* | Force this system prompt on every chat request, overriding the client's |
| `--verbose` | off | Log one line per request to stderr |

### Server limits

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--max-tokens-cap <N>` | `16384` | Hard ceiling on `max_tokens` per request |
| `--default-max-tokens <N>` | `256` | Used when the request omits `max_tokens` |

### Engine (identical semantics to the `moksha` CLI)

`--ctx`, `--ram-mb`, `--ram-gb`, `--kv`, `--kv-top-m`, `--regime`, `--slot-frac`, `--threads`,
`--io-threads`, `--sidecar`, `--bp-tail-thresh`, `--ard`, `--spec`, `--no-spec`, `--draft-k`,
`--loop`, `--loop-layers`, `--loop-renorm`, `--loop-mid`, `--loop-last`, `--vulkan-uma`.

### Speculative decoding (server)

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--spec <mode>` | `auto` | `auto` = draft only if the model carries an MTP/NextN drafter (see `moksha_has_drafter()`); `on` = always draft; `off` = one token per step |
| `--no-spec` | — | Same as `--spec off` |
| `--draft-k <N>` | `4` | Maximum speculative draft length K |

`auto` is the default because `decode_speculative()` is a **measured ~6% loss** on a model
with nothing to draft from: it still runs the verify machinery and accepts nothing. On a
drafter-carrying checkpoint it is a win. Greedy output is unchanged either way — verified
token-identical across `--spec auto|on|off` on the dense fixture.

The server's startup banner reports the resolved decision, e.g.
`speculative decoding: off (auto: no drafter in this model)`.

See [`USER_GUIDE.md`](USER_GUIDE.md) §11 for their meaning. Everything that controls how the
weights are held in RAM (paged streaming, `.moksha.bp` sidecars, KV compression, looped execution)
works unchanged under the server.

---

## 4. Request surface

### 4.1 `POST /v1/chat/completions`

```json
{
  "model": "qwen3-8b-q4km",
  "messages": [
    {"role": "system", "content": "You are terse."},
    {"role": "user", "content": "Say hi."}
  ],
  "max_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.95,
  "stream": false
}
```

Supported fields:

| Field | Behavior |
| :--- | :--- |
| `messages[].role` | `system`, `user`, `assistant`, `tool`, `developer` are all mapped |
| `messages[].content` | A string, **or** an array of `{"type":"text","text":...}` parts (images/audio parts are ignored) |
| `max_tokens` / `max_completion_tokens` | Output cap (also clamped by `--max-tokens-cap` and remaining context) |
| `temperature` | `0` = deterministic greedy |
| `top_p`, `top_k`, `min_p` | All honored (`top_k`/`min_p` are Moksha extensions; harmless to OpenAI clients) |
| `stop` | String or up to 4 strings; generation halts **before** emitting the sequence |
| `seed` | Deterministic SplitMix64 sampling |
| `stream` | SSE streaming |
| `add_generation_prompt` | Default `true`; set `false` to continue an assistant turn instead of starting one |
| `chat_template` | Force `chatml` / `llama3` / `llama2` / `gemma` / `phi3` / `plain` instead of auto-detection |
| `presence_penalty`, `frequency_penalty` | Folded into the engine's multiplicative repetition penalty (see §8) |
| `n` | 1–4, served sequentially on one KV cache |

### 4.2 `POST /v1/completions`

```json
{"prompt": "Once upon a time", "max_tokens": 64, "stream": true}
```

`prompt` accepts:

* a **string** → tokenized with a BOS token,
* an **array of strings** (single element) → same as above,
* an **array of token ids** → used verbatim, no tokenizer round-trip.

Everything else matches §4.1, plus `ignore_eos` to force exactly `max_tokens`.

---

## 5. Chat templating

This is the part that makes chat completions *work* rather than emit mush. The style is chosen
by, in order:

1. the `chat_template` request field (explicit override),
2. the checkpoint's `general.architecture` and model name,
3. ChatML as a fallback.

| Style | Used by | Framing |
| :--- | :--- | :--- |
| **ChatML** | Qwen 2/3/3.5/3.8, DeepSeek V2–V4, Kimi-K2, GLM-4.5/5, MiniMax, Step, FLINT, Dots, OLMoE, Nemotron-H, GPT-OSS | `<\|im_start\|>role\n…<\|im_end\|>\n` |
| **Llama-3** | Llama-3 / Llama-4 / iRoPE | `<\|begin_of_text\|><\|start_header_id\|>role<\|end_header_id\|>\n\n…<\|eot_id\|>` |
| **Llama-2** | Llama-1/2, Mistral, Mixtral | `<s>[INST] system + user [/INST] …` |
| **Gemma** | Gemma 2/3/4 | `<start_of_turn>user\n…<end_of_turn>\n<start_of_turn>model\n` |
| **Phi-3** | Phi-3 family | `<\|user\|>\n…<\|end\|>\n<\|assistant\|>\n` |
| **Plain** | anything unrecognized | `user: …\nassistant: ` |

Every style ends with the **assistant prefix** so the model continues as the assistant instead of
switching speaker. `--system "…"` replaces whatever system message the client sent — useful when
you want one fixed persona regardless of caller.

> **Honest caveat.** These are the conventions, not the checkpoint's literal Jinja template. If a
> model was trained with a bespoke template, pass `chat_template` or put the exact framing in your
> prompt. The engine does not execute Jinja (deliberately: no template interpreter is worth the
> attack surface in a zero-dependency binary).

---

## 6. Client examples

### curl (non-streaming)

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-local" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-8b-q4km",
       "messages":[{"role":"user","content":"Name three uses for a KV cache."}],
       "max_tokens":128}' | python3 -m json.tool
```

### curl (streaming)

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-local" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Count to five."}],"stream":true}'
```

```
data: {"id":"chatcmpl-…","object":"chat.completion.chunk",…,"delta":{"role":"assistant","content":""}…}
data: {"id":"chatcmpl-…","object":"chat.completion.chunk",…,"delta":{"content":"One"}…}
data: {"id":"chatcmpl-…","object":"chat.completion.chunk",…,"choices":[{"delta":{},"finish_reason":"stop"}]…}
data: [DONE]
```

### Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-local")

# Non-streaming
r = client.chat.completions.create(
    model="qwen3-8b-q4km",
    messages=[{"role": "user", "content": "Explain paged MoE streaming."}],
    max_tokens=256,
)
print(r.choices[0].message.content, r.usage.total_tokens)

# Streaming
for chunk in client.chat.completions.create(
    model="qwen3-8b-q4km",
    messages=[{"role": "user", "content": "Count to five."}],
    stream=True,
):
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Node SDK

```js
import OpenAI from "openai";
const client = new OpenAI({ baseURL: "http://127.0.0.1:8080/v1", apiKey: "sk-local" });

const stream = await client.chat.completions.create({
  model: "qwen3-8b-q4km",
  messages: [{ role: "user", content: "Hello" }],
  stream: true,
});
for await (const part of stream) process.stdout.write(part.choices[0]?.delta?.content ?? "");
```

### Editors (Continue, Cline, Roo)

Any tool with an "OpenAI-compatible" provider setting needs three values:

| Field | Value |
| :--- | :--- |
| Base URL / API base | `http://<host>:8080/v1` |
| API key | your `--api-key`, or any non-empty string if auth is off |
| Model | the id printed by `/v1/models` (defaults to the GGUF basename) |

---

## 7. Exposing it remotely

### 7.1 On a LAN

```bash
./build/bin/moksha-serve --model m.gguf --host 0.0.0.0 --port 8080 --api-key "$(openssl rand -hex 24)"
```

### 7.2 Over the internet — always terminate TLS in front

The server speaks **plain HTTP by design**: it links no TLS stack. Put a terminator in front.

**Caddy** (automatic certificates):

```caddyfile
llm.example.com {
    reverse_proxy 127.0.0.1:8080 {
        flush_interval -1   # critical: stream SSE immediately, do not buffer
    }
}
```

**nginx**:

```nginx
location /v1/ {
    proxy_pass http://127.0.0.1:8080;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_buffering off;          # SSE must not be buffered
    proxy_read_timeout 3600s;
}
```

**Tunnel without a proxy**:

```bash
ssh -L 8080:127.0.0.1:8080 user@host     # then point the SDK at localhost:8080
```

> Any proxy that buffers `text/event-stream` will make streaming look broken (all tokens arrive at
> the end). `flush_interval -1` / `proxy_buffering off` are not optional.

### 7.3 Containers

```bash
docker run --rm -p 8080:8080 -v "$PWD/models:/models" moksha-serve \
  --model /models/qwen3-8b-q4km.gguf --host 0.0.0.0 --port 8080
```

The server already emits `Access-Control-Allow-Origin: *`, binds `0.0.0.0` on request, and sends
`X-Accel-Buffering: no`, so container preview proxies and iframes work without extra config.

---

## 8. Concurrency, performance, and honest limits

### 8.1 One request at a time

The engine owns **one** `moksha_context_t` with one KV cache, frozen in a `StaticArena` allocated
at startup. The accept loop is single-threaded: a request is prefill + decode to completion, then
the KV cache is reset for the next request.

* **Correct** under concurrency — requests are serialized, never interleaved, so no cache bleed.
* **Not parallel** — a second client waits. For a single-GPU-class machine this is the right
  trade: two concurrent generations each running at half speed are not faster in aggregate.

To scale horizontally, run one `moksha-serve` per GPU/NUMA node on different ports and put a
load-balancing proxy in front.

### 8.2 Streaming latency

SSE frames are written as tokens are produced, one `send()` per token, `TCP_NODELAY` enabled. There
is no batching delay: a token appears the moment the sampler returns it. `X-Accel-Buffering: no`
and `Cache-Control: no-cache, no-transform` stop intermediaries from coalescing frames.

### 8.3 Timeouts and abuse limits

| Guard | Value |
| :--- | :--- |
| Request body cap | 32 MiB (`413` beyond) |
| Header block cap | 32 MiB |
| Socket read/write timeout | 120 s (slow-loris guard) |
| `max_tokens` cap | `--max-tokens-cap`, default 16384 |
| Messages per request | 512 |
| JSON nesting depth | 48 (depth-bomb refusal) |
| `stop` sequences | 4 |
| `n` | 4 |

Prompts longer than the context are refused **before** generating, with
`context_length_exceeded`, rather than truncating silently.

### 8.4 Sampling-fidelity mapping

OpenAI's `presence_penalty` / `frequency_penalty` are *additive on raw logits*. Moksha's engine
exposes a *multiplicative* repetition penalty. Rather than silently ignore the fields:

```
additive = presence_penalty + frequency_penalty        # both 0.0 by default
repetition_penalty = 1.0 + 0.1 * max(additive, 0)      # clamped to 2.0
```

With the OpenAI defaults (`0.0`) this is exactly `1.0`, i.e. **penalties are off**, which matches
upstream behavior. If you need exact additive semantics, pass `repetition_penalty` explicitly and
set the OpenAI penalties to `0`.

### 8.5 What is not implemented

| Feature | Why | Workaround |
| :--- | :--- | :--- |
| `logprobs` / `top_logprobs` | Always emitted as `null`. | Use the in-process C ABI (`moksha_sample`) if you need logits. |
| `tool_calls` / function calling | Requires grammar-constrained decoding. | Prompt-level JSON agreement; the engine does not constrain the sampler. |
| `response_format: json_object` | Same: no grammar engine. | Prompt for JSON and validate client-side. |
| Vision / audio parts | The engine is text-only. | Extract the text yourself and send only that. |
| `/v1/embeddings`, `/v1/responses` | No embedding head, no Responses API. | `501` with an explanatory message. |
| TLS, HTTP/2, keep-alive | Zero-dependency scope. | Terminate in front (§7.2). |
| Usage/billing accounting | Not an inference-engine concern. | Read `usage` from each response. |

Emitting `null` for `logprobs` and a truthful `501` for embeddings means a client gets a clear
answer instead of plausible-looking garbage.

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `bind(): Address already in use` | Port taken. | `--port 0` or pick another port. |
| Client hangs, then all text appears at once | A proxy is buffering SSE. | `proxy_buffering off` (nginx) / `flush_interval -1` (Caddy). |
| `401 invalid_api_key` | Missing/mismatched `--api-key`. | Send `Authorization: Bearer <key>`, or restart without `--api-key`. |
| `400 context_length_exceeded` | Prompt + `max_tokens` > `--ctx`. | Raise `--ctx` (see USER_GUIDE §7) or shorten the prompt. |
| Garbled text from a real checkpoint | Wrong chat template. | Pass `chat_template`, or set `--system` and check the tool's prompt. |
| Model id mismatch in the SDK | SDK sends `model` verbatim; we validate it. | Use the id from `/v1/models`, or pass `--model-id` to match what the client sends. |
| `501` from an MCP/AI-SDK tool that probes embeddings | We do not fake it. | Disable the tool's embedding/RAG path, or front it with a real embedding service. |
| Second client waits a long time | By design (§8.1). | Run multiple instances; load-balance in front. |

---

## 10. Verification

```bash
make -j$(nproc)
./build/bin/test_gateI_openai_server
```

Expected tail:

```
  [I1] JSON parser: escapes, surrogate pairs, typed access, 7 malformed bodies and a depth bomb all handled
  [I2] JSON writer: lossless escaping, numeric formatting, UTF-8 validation
  [I3] chat templates: ChatML / Llama-3 / Llama-2 / Gemma / Phi-3 + override and architecture detection
  [I4] HTTP parser: request line, path, Authorization, exact body, bodiless GET
  [I5] all routes live: /health /v1/models /v1/models/{id} /v1/completions /v1/chat/completions
  [I6] SSE: chunked framing, JSON-only payloads, [DONE] terminator
  [I7] KV isolation: identical prompts identical, no cache bleed across requests
=== ALL GATE I OPENAI-SERVER TESTS PASSED ===
```

Gate I is also driven by a real `openai` Python SDK in CI-adjacent local checks: `models.list()`,
`completions.create()`, `chat.completions.create()`, both streaming variants, `n=2`, `stop`, and
the 400/401/404 error paths all succeed unmodified.
