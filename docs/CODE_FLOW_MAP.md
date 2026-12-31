# Moksha Full Flow Charts (code-level)

Generated from source-structure analysis in this workspace (headers + `.cpp` symbol scan + targeted reads). These charts map intended/control flow; they are not a runtime trace from Windows execution.

## 1) System/component flow (who owns what)

```mermaid
flowchart TB
    User[CLI / SDK / HTTP Client] --> API[Public C ABI: include/moksha.h]
    API --> Ctx[moksha_context_t -> MokshaEngine]

    subgraph Engine[MokshaEngine (src/vm/engine.*)]
      Cfg[Config/Stats/Errors]
      Plan[ArenaPlanResult / plan_arena]
      Arena[StaticArena]
      TP[ThreadPool]
      CPU[CpuFeatures detect_cpu_features]
      K[KernelTable dispatch]
      GGUF[GgufReader]
      HP[ModelHParams arch_registry]
      Bind[ModelBindings + Bytecode compile/binding_spec]
      Tok[Tokenizer + Sampler]
      KV[KvCache + KvFetchIndex + DualBandPlanner]
      ARD[ArdController/Sketch]
      EI[ExpertIndex]
      LC[LogicalCache]
      PP[PhysicalStore (MoE paged/resident)]
      DP[DensePingPongStore]
      MOE[MoeWorkspace + moe_exec]
      DR[DrafterCapture]
      TR[LayerTrace/Telemetry/RouteDigest]
      VK[VulkanUmaContext + VulkanExpertAffinity (optional)]
    end

    Ctx --> Engine
    GGUF --> HP --> Bind
    CPU --> K
    Bind --> Engine
    K --> Engine
    Arena --> KV
    Arena --> PP
    Arena --> DP
    Arena --> MOE
    EI --> PP
    EI --> DP
    LC --> MOE
    PP --> MOE
    DP --> Engine
    KV --> Engine
    Tok --> Engine
    Engine --> PAL[PAL: vm/file/io/futex/clock/ram]
    PAL --> OS[(Linux/Windows/Android OS)]
```

## 2) Open / plan / initialization flow (`moksha_open` -> `MokshaEngine::open`)

```mermaid
flowchart TD
    A[moksha_open(path,cfg,out_ctx)] --> B[alloc moksha_context_t]
    B --> C[MokshaEngine::open]
    C --> D[set defaults / copy cfg]
    D --> E[detect_cpu_features + get_optimal_kernels]
    E --> F[GgufReader::open + parse metadata/tensors]
    F --> G[parse_model_hparams(arch_registry)]
    G --> H[plan_arena(): compute KV/scratch/resident/streamed/ring/expert budget\nresolve regime AUTO/RESIDENT/PAGED_ASYNC\nvalidate floor + fits]
    H --> I[StaticArena::init(capacity)]
    I --> J[compile_model_bytecode()\n- enumerate/check binding_spec (required/tolerated/optional)\n- bind tensors / aliases / fused QKV etc\n- build layer_order/program/loop metadata\n- optional embed row stream setup]
    J --> K[audit_tensor_consumption() warnings]
    K --> L[init Tokenizer]
    L --> M[init KV cache / recall index / head-budget state]
    M --> N{MoE model?}
    N -- yes --> O[ExpertIndex::init + attach sidecar optional\nLogicalCache::init\nPhysicalStore::init (slots/io queue/policy)\nMoeWorkspace alloc]
    N -- no --> P[Dense path only]
    O --> Q[DensePingPongStore plan/init if dense FFNs streamed]
    P --> Q
    Q --> R[ARD init (mode/budget/sketch/meta)]
    R --> S[optional Vulkan UMA init + expert affinity]
    S --> T[init DrafterCapture / telemetry / trace hooks / secant/LM shortlist buffers]
    T --> U[build_expert_signatures() if substitution enabled]
    U --> V[arena.freeze() (no hot-path heap alloc after this)]
    V --> W[return MOKSHA_OK + context]
```

## 3) Request-to-tokens flow (CLI/server common engine calls)

```mermaid
flowchart TD
    A[Input text/tokens] --> B{Need tokenize?}
    B -- yes --> C[moksha_tokenize]
    B -- no --> D[token ids]
    C --> D
    D --> E[moksha_reset_kv / new request state]
    E --> F[moksha_prefill(tokens,n,out_logits)]
    F --> G{Generate loop}
    G --> H{Speculative enabled & has drafter?}
    H -- no --> I[moksha_decode_step(token)->logits]
    I --> J[moksha_sample(logits,params,history)]
    J --> K[emit token / detokenize]
    K --> L{stop/EOS/max tokens?}
    H -- yes --> M[moksha_decode_speculative]
    M --> N[return 1..K+1 accepted tokens]
    N --> O[append accepted tokens / history]
    O --> L
    L -- no --> G
    L -- yes --> P[stats/trace/digest/export as needed]
```

## 4) Engine forward execution flow (prefill/decode internal)

```mermaid
flowchart TD
    A[forward_single_token_internal / run_prefill_chunk_batched] --> B[lookup_token_embd\nresident ptr OR EmbedRowStream::lookup()]
    B --> C[set h_cur = embedding (+ optional loop reinject seed)]
    C --> D[iterate bytecode/program or layer_order entries]

    D --> E{Op / layer kind}
    E -- EMBED_LOOKUP --> D

    E -- LAYER_ATTN_BLOCK (FULL/MLA/GDN/Mamba2) --> F[RMSNorm (block_norm_fn, zc-aware)]
    F --> G[prepare activations / quantize Q8K/Q80 as needed]
    G --> H{Layer type}
    H -- FULL/MLA Attention --> I[QKV projections (fused/split/MLA path)\nRoPE (partial/scaled as needed)\nKV store\nattention decode/read (dense or sparse top-m/per-head budgets)\noutput proj]
    H -- GDN --> J[conv1d+silu+gdn projections/state update\n(ssm_alpha/beta/a/dt, z gate, norm)]
    H -- ATTN_AND_MAMBA2 --> K[attention branch + mamba2 scan branch\nsum outputs]
    I --> L[residual add / trace hooks]
    J --> L
    K --> L
    L --> M{Early-exit gate active?}
    M -- skip remaining compute but keep KV validity rules --> D
    M -- continue --> D

    E -- LAYER_DENSE_FFN --> N[RMSNorm]
    N --> O{Dense streamed/pinned?}
    O -- streamed --> P[DensePingPongStore::on_enter/acquire\n(wait DMA if needed, unpack sidecar plane0/1)]
    O -- resident/pinned --> Q[direct tensor pointers]
    P --> R[fused gate+up (+act) -> quant mid -> down proj]
    Q --> R
    R --> S[release layer / prefetch next]
    S --> T[residual add + secant update + ARD stats hooks]
    T --> D

    E -- LAYER_MOE_FFN --> U[RMSNorm]
    U --> V[router logits (+bias/group/topk/threshold/top-p rules)\nLogicalCache::route_and_update (canonical sorted experts)]
    V --> W[ExpertPolicy observe/lease/admission decisions]
    W --> X[PhysicalStore::prefetch/acquire experts\nGGUF or .moksha.bp sidecar DMA\nslot table/eviction/pins/substitution/Vulkan mirror hooks]
    X --> Y[moe_exec::execute_moe_decode/prefill/batch\n(up+gate+act+quant+down, canonical reduce)]
    Y --> Z[shared expert path if configured]
    Z --> AA[release leases / update stats / route trace]
    AA --> D

    E -- FINAL_LOGITS --> AB[final norm\nLM head GEMV/GEMM\nwrite logits]
    AB --> AC[HALT]
```

## 5) Dense streaming / ping-pong DMA flow (`DensePingPongStore`)

```mermaid
flowchart TD
    A[plan: compute_plan()] --> B[choose pinned vs streamed FFN layers\ncompute slot_stride/ring depth]
    B --> C[init(): map GGUF file / sidecar\nalloc ring slots (n_slots)\ncreate AsyncIoQueue]
    C --> D[prefetch_first_streamed_layer() at step boundary]

    D --> E[on_enter_layer_attn(layer N)] --> F[dispatch_ord(N,+ahead) if needed]
    F --> G[acquire_layer(N)]
    G --> H{slot ready?}
    H -- no --> I[drain_completions(wait_at_least_one)]
    I --> H
    H -- yes --> J[unpack_slot_if_needed (sidecar plane0/plane1)]
    J --> K[return gate/up/down pointers + io stats]
    K --> L[compute FFN for N]
    L --> M[release_layer(N)]
    M --> N[dispatch next streamed ord into reused slot (keep queue full)]
    N --> O{io error? consume_io_error()} 
    O -- yes --> P[fail token/step]
    O -- no --> Q[continue]
```

## 6) MoE paged expert flow (`LogicalCache` + `PhysicalStore` + `moe_exec`)

```mermaid
flowchart TD
    A[Router input x_norm] --> B[compute raw gate logits / bias / group-limited top-k]
    B --> C[LogicalCache::route_and_update\nPSR + deterministic active expert ordering]
    C --> D[ExpertPolicy::observe (heat/lease/stats)\noptional transition predictor update]
    D --> E[issue lookahead/prefetch (Fate / transition) for future layers]
    E --> F[PhysicalStore::acquire_layer_experts]

    F --> G{expert resident in slot table?}
    G -- yes --> H[hit: lease/touch, return pointers]
    G -- no --> I{admission/substitution/pinning decision}
    I -- substitute resident expert --> J[use resident substitute (if enabled)]
    I -- bypass/admit miss --> K[select victim slot / evict if needed]
    K --> L[submit DMA read from GGUF or .moksha.bp sidecar\n(plane0-only or full; 4096B aligned)]
    L --> M[drain_completed_io / wait]
    M --> N[unpack sidecar slot / optional plane1 upgrade]
    N --> O[mark READY, return pointers]

    H --> P[moe_exec execute (decode/prefill/batch)]
    J --> P
    O --> P
    P --> Q[gate/up GEMV/GEMM + activation + quant mid + down GEMV/GEMM]
    Q --> R[weighted accumulate in canonical expert_id order]
    R --> S[release layer leases / update stats / route trace]
```

## 7) Speculative decode flow (`MokshaEngine::decode_speculative`)

```mermaid
flowchart TD
    A[decode_speculative(cur_token, max_k)] --> B{has drafter / policy allows?}
    B -- no --> C[fallback to normal decode_step path]
    B -- yes --> D[draft_tokens(): NextN/MTP head / n-gram / RAM-spine secant path]
    D --> E[build verify batch: cur + drafted tokens]
    E --> F[forward_verify_batch_internal / batched verify]
    F --> G[score drafted tokens with target logits]
    G --> H[accept prefix while target agrees (lossless verify rule)]
    H --> I{accepted < drafted?}
    I -- yes --> J[sample/reject point correction token from target]
    I -- no --> K[accept all drafted + sample next]
    J --> L[rollback KV/spec state to accepted length]
    K --> L
    L --> M[update acceptance meter / drafter capture / history]
    M --> N[return accepted token count + tokens]
```

## 8) KV / recall / autotune flow

```mermaid
flowchart TD
    A[store_kv(layer,pos,K,V)] --> B{mode}
    B -- FP16 islands/ring --> C[write FP16 exact sink/local ring]
    B -- ROTO/TURBO/SEAL4 --> D[FWHT rotate + quantize + optional Seal block-mean path\nwrite compressed K/V pools]
    D --> E[KvFetchIndex::record_key_sketch (sign sketch)]

    F[attention_decode(query)] --> G[select sparse candidates?]
    G -- no --> H[dense scan over valid range]
    G -- yes --> I[KvFetchIndex select/top_m (global or per-head budget)]
    I --> J[score candidates + local/sink paths]
    H --> J
    J --> K[softmax/weighted value accumulation\n(V decode/madd in rotated domain as needed)]
    K --> L[output projection]

    M[moksha_kv_autotune_begin/arm/collect] --> N[DualBandPlanner observes attention mass]
    N --> O[suggest far budget / near mass]
    O --> P[explicit apply via set_kv_top_m or calib_apply\n(no silent logits-changing auto-apply)]
```

## 9) OpenAI server flow (POSIX build)

```mermaid
flowchart TD
    A[tools/moksha_serve.cpp main] --> B[parse args + open model via moksha_open]
    B --> C[OpenAIServer::start()]
    C --> D[http::Server::listen + resolve spec mode + model id]
    D --> E[serve_loop() accept loop]

    E --> F[read_request()]
    F --> G{route}
    G -- GET /health --> H[200 OK]
    G -- GET /v1/models(/id) --> I[JSON model info]
    G -- POST /v1/completions --> J[route_completion]
    G -- POST /v1/chat/completions --> K[route_chat]
    G -- /v1/embeddings,/v1/responses --> L[501 not implemented]
    G -- other --> M[404/405/400]

    J --> N[parse JSON -> build prompt + GenParams]
    K --> O[parse messages -> chat_template render -> tokenize + GenParams]
    N --> P{batchable? (slots>=2, multiplexable model, non-stream,n==1)}
    O --> P
    P -- no --> Q[serial path: reset_kv -> prefill -> decode/spec loop -> sample -> JSON/SSE]
    P -- yes --> R[CoScheduler: collect/join window -> prep requests -> batch prefill/decode -> per-slot sample/stop -> responses]

    Q --> S[http::Response send_json / SSE chunks]
    R --> S
    S --> E
```

## 10) Windows-port impact flow (what breaks / what stays)

```mermaid
flowchart LR
    A[Windows target] --> B[Core engine/lib/tools/tests mostly portable]
    A --> C[PAL Windows exists: pal_windows.cpp]
    A --> D[Server is blocked on WIN32]
    D --> D1[http.cpp #error on _WIN32 + POSIX sockets/poll]
    D --> D2[openai_server.cpp includes sys/socket.h]
    D --> D3[CMake excludes server sources and moksha-serve on WIN32]
    B --> E[Need Windows build+CTest baseline]
    C --> E
    E --> F[Then implement http_win32.cpp / WinSock path and re-enable serve target]
```
