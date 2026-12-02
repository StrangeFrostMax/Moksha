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
//   * Single-threaded accept loop, one request per connection. KV cache state is
//     per-request: the context is reset before prefill, so concurrent SDK clients
//     are serialized rather than corrupting each other's cache.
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
    bool handle(int fd, http::Request* req) noexcept;
    bool handle_stream(int fd, http::Request* req) noexcept;

    bool route_models(int fd) noexcept;
    bool route_model(int fd, const char* id) noexcept;
    bool route_completion(int fd, http::Request* req) noexcept;
    bool route_chat(int fd, http::Request* req) noexcept;
    bool route_not_implemented(int fd, const char* what) noexcept;

    moksha_context* ctx_    = nullptr;
    ServerOptions   opts_{};
    http::Server    srv_{};
    bool            stop_requested_ = false;
};

} // namespace moksha::server

#endif // MOKSHA_SERVER_OPENAI_SERVER_H
