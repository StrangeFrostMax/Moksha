#ifndef MOKSHA_SERVER_OPENAI_SERVER_H
#define MOKSHA_SERVER_OPENAI_SERVER_H

// ============================================================================
// OpenAI-compatible HTTP surface for the Moksha engine.
//
// Routes
//   GET  /health                 liveness probe (no auth)
//   GET  /v1/models              model list
//   GET  /v1/models/{id}         single model
//   POST /v1/completions         legacy text completion (SSE when stream=true)
//   POST /v1/chat/completions    chat completion (SSE when stream=true)
//   POST /v1/embeddings         501 — Moksha has no pooled-embedding head
//   POST /v1/responses          501 — not implemented
//
// Design notes
//   * One request per connection, fully driven by a single thread. KV cache state is
//     per-request: the context is reset before prefill, so requests never share state.
//   * When `slot_count >= 2` AND the model can be multiplexed (no Gated-DeltaNet
//     layers, context divides evenly), up to `batch_width` requests are decoded
//     TOGETHER in one streamed weight pass (see CoScheduler in openai_server.cpp).
//     The serial path is untouched and is still used for prefill, `n > 1`, streaming
//     responses, and every model that cannot be multiplexed.
//   * No TLS. Terminate TLS in front (nginx / Caddy / stunnel) for public exposure.
//   * `--api-key` enables bearer auth; empty means the endpoint is unauthenticated.
// ============================================================================

#include <cstddef>
#include <cstdint>

#include "src/server/http.h"

struct moksha_context;

namespace moksha::server {

struct ServerOptions {
    const char* model_path  = nullptr;
    const char* model_id    = nullptr; // defaults to the basename of model_path
    const char* api_key     = nullptr; // NULL/empty = no auth
    const char* system      = nullptr; // force a system prompt for chat requests
    const char* host        = "127.0.0.1";
    uint16_t    port        = 8080;
    uint32_t    max_tokens_cap = 16384; // hard ceiling for one request
    uint32_t    default_max_tokens = 256;
    bool        verbose     = false;
    bool        allow_origin = true;    // emit permissive CORS headers

    // Speculative decoding. The engine has had decode_speculative() since v1.6 but the
    // server called decode_step() only, so every HTTP request ran undrafted.
    //
    // `spec_auto` (default) turns speculation on only when the model actually carries a
    // drafter (moksha_has_drafter()) -- a measured ~6% tax on drafting-less models with
    // zero acceptance in return, so enabling it unconditionally would be a regression.
    // `--spec on` forces it (useful where the n-gram path dominates), `--spec off`
    // restores the old one-token-per-step behaviour unconditionally.
    enum class SpecMode { Auto, On, Off };
    SpecMode    spec_mode   = SpecMode::Auto;
    bool        spec_enabled = true;    // resolved from spec_mode at start(); read by generate()
    uint32_t    spec_draft_k = 0;       // 0 = leave the engine's --draft-k untouched

    // ------------------------------------------------------------------------
    // Early exit (dynamic depth), applied by the host AFTER moksha_open().
    //
    // These live here rather than in moksha_config_t because early exit is not a
    // config field: it is an entire second struct with its own setter. That is the
    // structural reason it stayed unreachable from the server for so long -- the
    // audit's F1 finding called it out precisely because no field-parity test could
    // ever report it missing. The server only carries the operator's intent; the
    // opener (tools/moksha_serve.cpp) calls moksha_set_early_exit and fails startup
    // if the engine refuses, because a server that ignored this flag would answer
    // every request at full depth while its operator believed otherwise.
    bool        early_exit_set        = false;
    uint32_t    early_exit_min_layers = 0;      // 0 = keep the engine default
    uint32_t    early_exit_patience   = 0;      // 0 = keep the engine default
    float       early_exit_threshold  = 0.0f;   // 0 = keep the engine default

    // ------------------------------------------------------------------------
    // Multi-request decode batching (--slot-count).
    //
    // The engine has had bit-exact multi-sequence decode since Gate G9: B sequences
    // share ONE streamed weight pass, so weight traffic per generated token falls by
    // ~B while every slot's logits stay bit-identical to running it alone. None of
    // that reached the server, which ran one request at a time and paid the full
    // weight read per token.
    //
    // `slot_count` is what was reserved at moksha_open() (cfg.n_decode_slots) and is
    // the ceiling on batch width: the exact-value islands are sized from it, so going
    // wider runs off the end of those arrays. 1 disables batching entirely.
    //
    // `batch_window_ms` is the join window. A request that arrives while fewer than
    // batch_width requests are resident waits up to this long for company, then the
    // batch is dispatched short. It bounds added latency for a lone request; 0 means
    // dispatch immediately with whatever is resident (batching then only helps when
    // requests genuinely overlap).
    // ------------------------------------------------------------------------
    uint32_t slot_count      = 1;
    uint32_t batch_window_ms = 3;
};

class OpenAIServer {
public:
    OpenAIServer() noexcept = default;
    ~OpenAIServer() noexcept;

    OpenAIServer(const OpenAIServer&) = delete;
    OpenAIServer& operator=(const OpenAIServer&) = delete;

    // Binds the socket and prepares request scratch. Returns false with `err` set on failure.
    // Split from serve_loop() so an embedder (or a test) can read the bound port before
    // the blocking accept loop starts.
    bool start(moksha_context* ctx, const ServerOptions& opts, char* err, size_t err_cap) noexcept;

    // Blocking accept loop. Runs until request_stop() or a fatal accept failure.
    void serve_loop() noexcept;

    // start() + serve_loop() in one call (what the CLI uses).
    bool run(moksha_context* ctx, const ServerOptions& opts, char* err, size_t err_cap) noexcept;

    void request_stop() noexcept {
        stop_requested_ = true;
        srv_.stop(); // unblock accept()
    }

    // Valid after start(): the port actually bound (resolves port 0 to the real one).
    uint16_t port() const noexcept { return srv_.port(); }

private:
    // The batched-request scheduler lives in openai_server.cpp and drives the socket
    // directly, so it needs this class's private scratch and options.
    friend struct CoScheduler;

    bool handle(int fd, http::Request* req) noexcept;
    bool handle_stream(int fd, http::Request* req) noexcept;

    bool route_models(int fd) noexcept;
    bool route_model(int fd, const char* id) noexcept;
    bool route_completion(int fd, http::Request* req) noexcept;
    bool route_chat(int fd, http::Request* req) noexcept;
    bool route_not_implemented(int fd, const char* what) noexcept;

    // Bearer-token gate, shared by the serial handler and the batched scheduler.
    // Sends 401 itself when it refuses.
    bool authorize(int fd, http::Request* req) noexcept;



    moksha_context* ctx_    = nullptr;
    ServerOptions   opts_{};
    http::Server    srv_{};
    bool            stop_requested_ = false;
};

} // namespace moksha::server

#endif // MOKSHA_SERVER_OPENAI_SERVER_H
