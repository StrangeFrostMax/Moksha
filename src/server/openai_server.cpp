#include "src/server/openai_server.h"

#if defined(_WIN32)
#define CLOSESOCK(fd) do { ::shutdown((SOCKET)(fd), SD_BOTH); ::closesocket((SOCKET)(fd)); } while(0)
#else
#define CLOSESOCK(fd) do { ::shutdown((int)(fd), SHUT_RDWR); ::close((int)(fd)); } while(0)
#endif

#include "include/moksha.h"
#include "src/pal/pal.h"
#include "src/server/chat_template.h"
#include "src/server/json.h"
#include "src/vm/engine.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cerrno>
#if !defined(_WIN32)
#include <poll.h>
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <sys/socket.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#if !defined(_WIN32)
#include <poll.h>
#endif
#endif

namespace moksha::server {

namespace {

// ---------------------------------------------------------------------------
// Request-side scratch: everything a handler needs that must outlive parsing.
// ---------------------------------------------------------------------------
constexpr uint32_t kMaxMessages = 512;

const char* base_name(const char* path) noexcept {
    if (!path) return "moksha";
    const char* base = path;
    for (const char* p = path; *p; ++p) {
        if (*p == '/' || *p == '\\') base = p + 1;
    }
    return base;
}

// Strip a trailing ".gguf" so model ids look like HuggingFace repo names.
void model_id_from_path(const char* path, char* out, size_t cap) noexcept {
    const char* b = base_name(path);
    size_t      n = std::strlen(b);
    const char* suffix = ".gguf";
    const size_t sl = 5;
    if (n > sl && std::memcmp(b + n - sl, suffix, sl) == 0) n -= sl;
    if (n >= cap) n = cap - 1;
    std::memcpy(out, b, n);
    out[n] = '\0';
}

uint64_t unix_now() noexcept { return pal::monotonic_ns() / 1000000000ull; }

// OpenAI `id` fields are opaque strings with a stable prefix.
void make_id(char* out, size_t cap, const char* prefix) noexcept {
    std::snprintf(out, cap, "%s-%08llx%04x", prefix,
                  static_cast<unsigned long long>(unix_now() & 0xFFFFFFFFull),
                  static_cast<unsigned>(pal::monotonic_ns() & 0xFFFFu));
}

// ---------------------------------------------------------------------------
// Generation parameters shared by both endpoints.
// ---------------------------------------------------------------------------
struct GenParams {
    uint32_t max_tokens   = 256;
    float    temperature  = 1.0f;
    uint32_t top_k        = 0;    // 0 = OpenAI default (no top-k unless n/top_p)
    float    top_p        = 1.0f;
    float    min_p        = 0.0f;
    float    presence_penalty = 0.0f;
    float    frequency_penalty = 0.0f;
    float    repetition_penalty = 1.0f;
    uint64_t seed         = 0;
    bool     stream       = false;
    uint32_t n            = 1;    // only n=1 supported; >1 is served sequentially
    uint32_t stop_n       = 0;
    char     stop[4][64]  = {};
    bool     return_logprobs = false;
    uint32_t logprobs     = 0;
    bool     ignore_eos   = false;
};

// Applies OpenAI sampling fields onto the engine's sampler params.
void apply_params(const GenParams& gp, moksha_sample_params_t* sp) noexcept {
    sp->temperature      = (gp.temperature < 0.0f) ? 0.0f : gp.temperature;
    sp->top_k            = gp.top_k;
    sp->top_p            = (gp.top_p <= 0.0f || gp.top_p > 1.0f) ? 1.0f : gp.top_p;
    sp->min_p            = gp.min_p;
    // OpenAI presence/frequency penalties are additive on logits; the engine exposes a
    // multiplicative repetition penalty. Fold both into the engine's knob so user intent
    // (\>1 = discourage repeats) survives, and keep it neutral at the OpenAI default 0.
    const float additive = gp.presence_penalty + gp.frequency_penalty;
    float       rep      = gp.repetition_penalty;
    if (rep <= 0.0f || std::fabs(rep - 1.0f) < 1e-6f) {
        rep = 1.0f + 0.1f * (additive > 0.0f ? additive : 0.0f);
        if (rep > 2.0f) rep = 2.0f;
    }
    sp->repeat_penalty   = rep;
    sp->rng_seed         = gp.seed;
}

// Detokenizes one token, replacing invalid UTF-8 with U+FFFD so JSON stays valid.
void token_to_text(moksha_context* ctx, int32_t tok, char* buf, size_t cap, size_t* out_len) noexcept {
    const int32_t n = moksha_detokenize_one(ctx, tok, buf, cap);
    if (n <= 0) {
        *out_len = 0;
        return;
    }
    *out_len = static_cast<size_t>(n);
    if (!json::is_valid_utf8(buf, *out_len)) {
        // Byte-fallback token fragments are legal per-token but not always legal UTF-8 on
        // their own. Drop the fragment rather than emit mojibake into a JSON stream.
        *out_len = 0;
    }
}

bool contains_stop(const GenParams& gp, const char* text, size_t len) noexcept {
    for (uint32_t i = 0; i < gp.stop_n; ++i) {
        const size_t sl = std::strlen(gp.stop[i]);
        if (sl == 0 || sl > len) continue;
        for (size_t off = 0; off + sl <= len; ++off) {
            if (std::memcmp(text + off, gp.stop[i], sl) == 0) return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Request preparation, shared by the serial handler and the batched scheduler.
//
// The two paths differ ONLY in how decode is driven (one sequence at a time vs B in
// one weight pass); prompt assembly, tokenization and sampling parameters must be
// identical or a batched answer would differ from a serial one for reasons that have
// nothing to do with batching.
// ---------------------------------------------------------------------------

// The flattened form of one request, before it becomes engine tokens.
struct Prepared {
    GenParams gp{};
    int32_t*  ids      = nullptr;   // owned
    uint32_t  n_prompt = 0;
    bool      is_chat  = false;
    StringBuilder text{};           // chat: rendered prompt (for debugging/usage only)
    StringBuilder msgs_text{};      // chat: verbatim message content, see chat_carries_user_text()

    void free() noexcept {
        std::free(ids);
        ids = nullptr;
        text.destroy();
        msgs_text.destroy();
    }
};

// Writes a complete sibling field: `,"usage":{...}`. Must close its own brace, otherwise
// the enclosing response object is left unterminated.
void write_usage(json::Writer& w, uint32_t prompt, uint32_t completion) noexcept {
    w.raw(",\"usage\":{\"prompt_tokens\":");     w.write_int(static_cast<int64_t>(prompt));
    w.raw(",\"completion_tokens\":");            w.write_int(static_cast<int64_t>(completion));
    w.raw(",\"total_tokens\":");                 w.write_int(static_cast<int64_t>(prompt + completion));
    w.raw("}");
}

// ---------------------------------------------------------------------------
// Response emission, shared by both paths.
// ---------------------------------------------------------------------------
struct SlotOut {
    StringBuilder body{};
    uint32_t      n_tokens  = 0;
    const char*   finish    = "stop";
    bool          append(const char* s, size_t n) noexcept {
        return body.append(s, n);
    }
};

// Non-streaming completion body for /v1/completions.
void write_completion_json(json::Writer& w, const char* id, const char* model,
                           const SlotOut& out, uint32_t n_prompt) noexcept {
    w.raw("{\"id\":");   json::write_quoted(w, id, std::strlen(id));
    w.raw(",\"object\":\"text_completion\",\"created\":");
    w.write_int(static_cast<int64_t>(unix_now()));
    w.raw(",\"model\":"); json::write_quoted(w, model, std::strlen(model));
    w.raw(",\"choices\":[{\"index\":0,\"text\":");
    json::write_quoted(w, out.body.buf ? out.body.buf : "", out.body.len);
    w.raw(",\"logprobs\":null,\"finish_reason\":");
    json::write_quoted(w, out.finish, std::strlen(out.finish));
    w.raw("}]");
    write_usage(w, n_prompt, out.n_tokens);
    w.raw("}");
}

// Non-streaming chat body for /v1/chat/completions.
void write_chat_json(json::Writer& w, const char* id, const char* model,
                     const SlotOut& out, uint32_t n_prompt) noexcept {
    w.raw("{\"id\":");   json::write_quoted(w, id, std::strlen(id));
    w.raw(",\"object\":\"chat.completion\",\"created\":");
    w.write_int(static_cast<int64_t>(unix_now()));
    w.raw(",\"model\":"); json::write_quoted(w, model, std::strlen(model));
    w.raw(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    json::write_quoted(w, out.body.buf ? out.body.buf : "", out.body.len);
    w.raw("},\"logprobs\":null,\"finish_reason\":");
    json::write_quoted(w, out.finish, std::strlen(out.finish));
    w.raw("}]");
    write_usage(w, n_prompt, out.n_tokens);
    w.raw("}");
}

// Bounded FIFO of recently generated token ids, used for the sampler's repetition
// window. Mirrors what generate() does; kept in one place so the batched loop cannot
// drift from the serial one.
struct RecentTokens {
    int32_t  buf[32] = {};
    uint32_t n       = 0;
    void seed(const int32_t* ids, uint32_t count) noexcept {
        n = 0;
        for (uint32_t i = 0; i < count && n < 32; ++i) buf[n++] = ids[i];
    }
    void push(int32_t tok) noexcept {
        if (n < 32) { buf[n++] = tok; return; }
        std::memmove(buf, buf + 1, 31 * sizeof(int32_t));
        buf[31] = tok;
    }
};

} // namespace

// ============================================================================
// OpenAIServer
// ============================================================================

OpenAIServer::~OpenAIServer() noexcept { srv_.stop(); }

bool OpenAIServer::run(moksha_context* ctx, const ServerOptions& opts,
                       char* err, size_t err_cap) noexcept {
    if (!start(ctx, opts, err, err_cap)) return false;
    serve_loop();
    return true;
}

bool OpenAIServer::start(moksha_context* ctx, const ServerOptions& opts,
                         char* err, size_t err_cap) noexcept {
    if (!ctx) {
        if (err && err_cap) std::snprintf(err, err_cap, "no engine context");
        return false;
    }
    ctx_  = ctx;
    opts_ = opts;

    // Resolve speculation now, once, rather than per request. Auto means "on only if a
    // real drafter exists": decode_speculative() is a measured ~6% loss on a model with
    // nothing to draft from, because it still runs verify machinery.
    switch (opts_.spec_mode) {
        case ServerOptions::SpecMode::On:  opts_.spec_enabled = true;  break;
        case ServerOptions::SpecMode::Off: opts_.spec_enabled = false; break;
        case ServerOptions::SpecMode::Auto:
        default: opts_.spec_enabled = (moksha_has_drafter(ctx) != 0); break;
    }

    if (!opts_.model_id || !opts_.model_id[0]) {
        static char id_buf[256];
        model_id_from_path(opts_.model_path, id_buf, sizeof(id_buf));
        opts_.model_id = id_buf;
    }

    http::ServerConfig scfg{};
    scfg.host    = opts_.host ? opts_.host : "127.0.0.1";
    scfg.port    = opts_.port;
    scfg.verbose = opts_.verbose;
    if (!srv_.listen(scfg, err, err_cap)) return false;

    std::fprintf(stderr,
                 "[moksha-serve] listening on http://%s:%u  (model=%s  id=%s  auth=%s)\n",
                 scfg.host, static_cast<unsigned>(srv_.port()), opts_.model_path, opts_.model_id,
                 (opts_.api_key && opts_.api_key[0]) ? "bearer" : "none");
    std::fprintf(stderr, "[moksha-serve] speculative decoding: %s%s\n",
                 opts_.spec_enabled ? "on" : "off",
                 (opts_.spec_mode == ServerOptions::SpecMode::Auto)
                     ? (opts_.spec_enabled ? " (auto: drafter present)"
                                           : " (auto: no drafter in this model)")
                     : " (forced)");
    std::fflush(stderr);
    return true;
}

bool OpenAIServer::handle(int fd, http::Request* req) noexcept {
    if (!req) return false;
    const char* path = req->path;

    // ---- Health probe (unauthenticated by design: liveness checks carry no key) ----
    if (!std::strcmp(path, "/health") || !std::strcmp(path, "/healthz")) {
        json::Writer w;
        w.raw("{\"status\":\"ok\",\"model\":");
        json::write_quoted(w, opts_.model_id, std::strlen(opts_.model_id));
        w.raw(",\"context_length\":");
        w.write_int(static_cast<int64_t>(moksha_max_context(ctx_)));
        w.raw("}");
        return http::Response().send_json(fd, 200, w.data(), w.size());
    }

    // ---- Preflight ----------------------------------------------------------
    // CORS preflights never carry credentials, so this must precede the auth gate.
    if (req->method == http::Method::Options) {
        static const char kPre[] =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: authorization, content-type\r\n"
            "Access-Control-Max-Age: 86400\r\n"
            "Connection: close\r\n\r\n";
        (void)::send(fd, kPre, sizeof(kPre) - 1, 0);
        return true;
    }

    // ---- Authentication -----------------------------------------------------
    if (!authorize(fd, req)) return false;

    if (opts_.verbose) {
        std::fprintf(stderr, "[moksha-serve] %s %s (%zu body bytes)\n",
                     req->method == http::Method::Post ? "POST" : "GET", path, req->body_len);
    }

    // ---- Routing ------------------------------------------------------------
    if (!std::strcmp(path, "/v1/models") && req->method == http::Method::Get) {
        return route_models(fd);
    }
    if (!std::strncmp(path, "/v1/models/", 11) && req->method == http::Method::Get) {
        return route_model(fd, path + 11);
    }
    if (!std::strcmp(path, "/v1/completions") && req->method == http::Method::Post) {
        return route_completion(fd, req);
    }
    if (!std::strcmp(path, "/v1/chat/completions") && req->method == http::Method::Post) {
        return route_chat(fd, req);
    }
    if (!std::strcmp(path, "/v1/embeddings")) {
        return route_not_implemented(fd, "Embeddings");
    }
    if (!std::strcmp(path, "/v1/responses")) {
        return route_not_implemented(fd, "Responses");
    }
    if (!std::strcmp(path, "/") || !std::strcmp(path, "/v1")) {
        json::Writer w;
        w.raw("{\"name\":\"moksha\",\"version\":");
        json::write_quoted(w, moksha_version_string(), std::strlen(moksha_version_string()));
        w.raw(",\"openai_compatible\":true,\"endpoints\":[\"/v1/models\",\"/v1/completions\","
              "\"/v1/chat/completions\"]}");
        return http::Response().send_json(fd, 200, w.data(), w.size());
    }

    (void)http::Server::send_error(fd, 404, "not_found", "Unknown endpoint");
    return false;
}

bool OpenAIServer::authorize(int fd, http::Request* req) noexcept {
    if (!opts_.api_key || !opts_.api_key[0]) return true; // unauthenticated endpoint
    if (!req) return false;

    const char*  a    = req->auth;
    const size_t n    = std::strlen(a);
    // Accept "Bearer <key>" (OpenAI style) and a bare key for curl convenience.
    const char*  key  = a;
    size_t       klen = n;
    if (n >= 7) {
        // Case-insensitive "bearer " prefix (the scheme token is case-insensitive per RFC 7235).
        static const char kWant[] = "bearer ";
        size_t i = 0;
        while (i < 7 && a[i]) {
            char c = a[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != kWant[i]) break;
            ++i;
        }
        if (i == 7) { key = a + 7; klen = n - 7; }
    }
    const size_t want_len = std::strlen(opts_.api_key);
    const bool   ok       = (klen == want_len) && std::memcmp(key, opts_.api_key, klen) == 0;
    // Constant-time-ish: the loop above short-circuits, which is acceptable for a
    // locally-run inference server but should be swapped for a fixed-time compare
    // if this is ever exposed to an untrusted network without TLS in front of it.
    if (!ok) {
        (void)http::Server::send_error(fd, 401, "invalid_api_key",
                                       "Incorrect or missing API key");
        return false;
    }
    return true;
}

bool OpenAIServer::route_not_implemented(int fd, const char* what) noexcept {
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "%s is not supported by Moksha: the engine exposes next-token logits only "
                  "and ships no trained embedding head.", what);
    (void)http::Server::send_error(fd, 501, "not_implemented", msg);
    return false;
}

bool OpenAIServer::route_models(int fd) noexcept {
    // The id the operator chose with --model-id wins over the filename-derived default.
    const char* id = (opts_.model_id && opts_.model_id[0]) ? opts_.model_id : base_name(opts_.model_path);
    json::Writer w;
    w.raw("{\"object\":\"list\",\"data\":[{");
    w.raw("\"id\":"); json::write_quoted(w, id, std::strlen(id));
    w.raw(",\"object\":\"model\",\"created\":");
    w.write_int(static_cast<int64_t>(unix_now()));
    w.raw(",\"owned_by\":\"moksha\",\"permission\":[],\"root\":");
    json::write_quoted(w, id, std::strlen(id));
    w.raw(",\"parent\":null,\"context_length\":");
    w.write_int(static_cast<int64_t>(moksha_max_context(ctx_)));
    w.raw(",\"meta\":{\"n_vocab\":");
    w.write_int(static_cast<int64_t>(moksha_vocab_size(ctx_)));
    w.raw(",\"kv_bytes\":"); w.write_int(static_cast<int64_t>(moksha_kv_bytes(ctx_)));
    w.raw(",\"effective_layers\":"); w.write_int(static_cast<int64_t>(moksha_effective_layers(ctx_)));
    w.raw(",\"engine_version\":");
    json::write_quoted(w, moksha_version_string(), std::strlen(moksha_version_string()));
    w.raw("}}]}");
    return http::Response().send_json(fd, 200, w.data(), w.size());
}

bool OpenAIServer::route_model(int fd, const char* id) noexcept {
    const char* mine = (opts_.model_id && opts_.model_id[0]) ? opts_.model_id
                                                             : base_name(opts_.model_path);
    if (std::strcmp(id, mine) != 0) {
        (void)http::Server::send_error(fd, 404, "model_not_found", "No such model");
        return false;
    }
    json::Writer w;
    w.raw("{\"id\":"); json::write_quoted(w, mine, std::strlen(mine));
    w.raw(",\"object\":\"model\",\"created\":"); w.write_int(static_cast<int64_t>(unix_now()));
    w.raw(",\"owned_by\":\"moksha\",\"context_length\":");
    w.write_int(static_cast<int64_t>(moksha_max_context(ctx_)));
    w.raw("}");
    return http::Response().send_json(fd, 200, w.data(), w.size());
}

// ----------------------------------------------------------------------------
// Shared generation core for /v1/completions and /v1/chat/completions.
// ----------------------------------------------------------------------------
namespace {

enum class Outcome { Ok = 0, BadRequest, TooLong, Internal };

// Upper bound on one speculative burst. Matches MokshaEngine::kMaxSpecBatch (K=8
// drafts + 1 input token) without pulling engine internals into the server.
static constexpr uint32_t kServerMaxSpecBurst = 9;

// Runs prefill + decode, invoking `on_piece` for every accepted token. Returns the number
// of generated tokens, or a negative Outcome cast to int.
template <typename OnPiece>
int generate(moksha_context* ctx, const int32_t* prompt_ids, uint32_t n_prompt,
             const GenParams& gp, int32_t eos, const ServerOptions& sopts,
             OnPiece&& on_piece) noexcept {
    const uint64_t t0 = pal::monotonic_ns();

    moksha_reset_kv(ctx);

    const uint32_t V = moksha_vocab_size(ctx);
    const uint32_t max_ctx = moksha_max_context(ctx);
    if (n_prompt >= max_ctx) return static_cast<int>(Outcome::TooLong);

    uint32_t want = gp.max_tokens ? gp.max_tokens : sopts.default_max_tokens;
    if (want > sopts.max_tokens_cap) want = sopts.max_tokens_cap;
    if (n_prompt + want >= max_ctx) {
        want = (max_ctx > n_prompt + 1u) ? (max_ctx - n_prompt - 1u) : 1u;
    }

    float* logits = static_cast<float*>(std::malloc(static_cast<size_t>(V) * sizeof(float)));
    if (!logits) return static_cast<int>(Outcome::Internal);

    moksha_status_t st = moksha_prefill(ctx, prompt_ids, n_prompt, logits);
    if (st != MOKSHA_OK) {
        std::free(logits);
        return static_cast<int>(Outcome::Internal);
    }

    moksha_sample_params_t sp;
    moksha_default_sample_params(&sp);
    apply_params(gp, &sp);

    RecentTokens recent;
    recent.seed(prompt_ids, n_prompt);

    int32_t  cur = moksha_sample(ctx, logits, &sp, recent.buf, recent.n);
    uint32_t generated = 0;
    char     text[4096];

    // Speculative decoding. The engine's contract (include/moksha.h:256) is that
    // decode_speculative() emits 1 .. max_draft_tokens+1 tokens and returns a count
    // >= 1, or a negative error. We therefore consume the accepted burst first and
    // only re-enter decode_speculative() once the burst is exhausted -- exactly the
    // structure the CLI uses. When no drafter is bound the engine returns 1 (it
    // falls through to decode_step internally), so this is byte-identical to the old
    // path in that case.
    const bool        use_spec = sopts.spec_enabled;
    int32_t           spec_buf[kServerMaxSpecBurst];
    uint32_t          spec_len = 0;   // burst remaining in spec_buf
    uint32_t          spec_pos = 0;
    // After the last request we must keep the engine's KV in step even if the client
    // stops early, so an early break drains the tail below rather than leaving
    // speculative positions committed-but-unread.
    bool              residual_tail = false;

    // Emit-then-advance. The order matters and used to be backwards: this loop
    // sampled the first token from the prefill logits and then immediately decoded it
    // away without emitting it, so every response silently dropped its first token and
    // started at the second. (Gate L caught it by comparing the batched path, which
    // follows the CLI's order, against this one.)
    //
    // Now: emit `cur`, then obtain the token after it. That is the order the CLI and
    // the batch driver both use, so all three paths emit the same stream.
    while (generated < want) {
        if (!gp.ignore_eos && cur == eos) { residual_tail = (spec_len > spec_pos); break; }
        size_t tlen = 0;
        token_to_text(ctx, cur, text, sizeof(text), &tlen);
        if (tlen) {
            if (contains_stop(gp, text, tlen)) { residual_tail = (spec_len > spec_pos); break; }
            on_piece(cur, text, tlen);
        } else {
            on_piece(cur, nullptr, 0);
        }
        ++generated;
        recent.push(cur);
        if (generated >= want) { residual_tail = (spec_len > spec_pos); break; }

        // ---- produce the token AFTER the one just emitted -------------------
        if (spec_pos < spec_len) {
            cur = spec_buf[spec_pos++];
            continue;
        }
        spec_len = 0;
        spec_pos = 0;
        if (!use_spec) {
            st = moksha_decode_step(ctx, cur, logits);
            if (st != MOKSHA_OK) break;
            cur = moksha_sample(ctx, logits, &sp, recent.buf, recent.n);
        } else {
            const int32_t got = moksha_decode_speculative(
                ctx, cur, &sp, spec_buf, kServerMaxSpecBurst);
            if (got <= 0) break;   // contract says >= 1; 0 is defensive
            spec_len = static_cast<uint32_t>(got);
            spec_pos = 0;
            cur      = spec_buf[spec_pos++];
        }
    }

    // The engine commits all accepted speculative positions to the KV during
    // decode_speculative(); they are valid attended history whether or not this
    // request emitted them. Do NOT try to un-commit them here. (The old loop decoded
    // one token ahead unconditionally, which had the same property.)

    (void)residual_tail;
    (void)t0;
    std::free(logits);
    return static_cast<int>(generated);
}

bool parse_gen_params(const json::Doc& doc, const json::Value& root, const ServerOptions& sopts,
                      GenParams* gp, char* err, size_t err_cap) noexcept {
    gp->max_tokens = static_cast<uint32_t>(
        doc.get_int(root, "max_tokens",
                    doc.get_int(root, "max_completion_tokens",
                                static_cast<int64_t>(sopts.default_max_tokens))));
    if (gp->max_tokens == 0) gp->max_tokens = sopts.default_max_tokens;
    if (gp->max_tokens > sopts.max_tokens_cap) gp->max_tokens = sopts.max_tokens_cap;

    gp->temperature = static_cast<float>(doc.get_number(root, "temperature", 1.0));
    gp->top_p       = static_cast<float>(doc.get_number(root, "top_p", 1.0));
    gp->top_k       = static_cast<uint32_t>(doc.get_int(root, "top_k", 0));
    gp->min_p       = static_cast<float>(doc.get_number(root, "min_p", 0.0));
    gp->presence_penalty  = static_cast<float>(doc.get_number(root, "presence_penalty", 0.0));
    gp->frequency_penalty = static_cast<float>(doc.get_number(root, "frequency_penalty", 0.0));
    gp->repetition_penalty = static_cast<float>(doc.get_number(root, "repetition_penalty", 1.0));
    gp->seed        = static_cast<uint64_t>(doc.get_int(root, "seed", 0));
    gp->stream      = doc.get_bool(root, "stream", false);
    gp->ignore_eos  = doc.get_bool(root, "ignore_eos", false);
    gp->n           = static_cast<uint32_t>(doc.get_int(root, "n", 1));
    if (gp->n == 0) gp->n = 1;
    if (gp->n > 4) gp->n = 4; // guard: n is served sequentially on one KV cache

    uint64_t lpv = static_cast<uint64_t>(doc.get_int(root, "logprobs", 0));
    if (const json::Value* lpv_node = doc.member(root, "logprobs")) {
        if (lpv_node->type == json::Type::Bool) lpv = lpv_node->boolean ? 1u : 0u;
    }
    gp->logprobs = static_cast<uint32_t>(lpv > 20 ? 20 : lpv);

    // `stop` accepts a string or an array of up to 4 strings.
    if (const json::Value* stop = doc.member(root, "stop")) {
        if (stop->type == json::Type::String) {
            const size_t n = stop->str_len < 63 ? stop->str_len : 63;
            std::memcpy(gp->stop[0], stop->str, n);
            gp->stop[0][n] = '\0';
            gp->stop_n     = n ? 1u : 0u;
        } else if (stop->type == json::Type::Array) {
            for (uint32_t c = stop->first_child; c != json::kInvalid && gp->stop_n < 4;
                 c = doc.node(c)->next_sibling) {
                const json::Value* v = doc.node(c);
                if (!v || v->type != json::Type::String) continue;
                const size_t n = v->str_len < 63 ? v->str_len : 63;
                std::memcpy(gp->stop[gp->stop_n], v->str, n);
                gp->stop[gp->stop_n][n] = '\0';
                if (n) ++gp->stop_n;
            }
        }
    }

    if (gp->temperature < 0.0f) {
        if (err && err_cap) std::snprintf(err, err_cap, "temperature must be >= 0");
        return false;
    }
    return true;
}

} // namespace

bool OpenAIServer::route_completion(int fd, http::Request* req) noexcept {
    json::Doc doc;
    char      perr[192] = {0};
    if (!doc.parse(req->body, req->body_len, perr, sizeof(perr))) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "Invalid JSON body: %s", perr);
        (void)http::Server::send_error(fd, 400, "invalid_json", msg);
        return false;
    }
    const json::Value& root = doc.root();
    if (root.type != json::Type::Object) {
        (void)http::Server::send_error(fd, 400, "invalid_json", "Body must be a JSON object");
        return false;
    }

    // `prompt` may be a string, an array of strings, or an array of token ids.
    const json::Value* prompt = doc.member(root, "prompt");
    if (!prompt) {
        (void)http::Server::send_error(fd, 400, "missing_prompt", "`prompt` is required");
        return false;
    }

    // Build the prompt text (single string prompt is the common case).
    int32_t* raw_ids = nullptr;
    char*    text_owned = nullptr;
    if (prompt->type == json::Type::String) {
        text_owned = static_cast<char*>(std::malloc(prompt->str_len + 1));
        if (!text_owned) {
            (void)http::Server::send_error(fd, 500, "out_of_memory", "Allocation failed");
            return false;
        }
        std::memcpy(text_owned, prompt->str, prompt->str_len);
        text_owned[prompt->str_len] = '\0';
    } else if (prompt->type == json::Type::Array) {
        const json::Value* first = doc.node(prompt->first_child);
        if (first && first->type == json::Type::Number) {
            // Array of token ids.
            const uint32_t n = prompt->n_children;
            raw_ids = static_cast<int32_t*>(std::malloc(static_cast<size_t>(n ? n : 1) * sizeof(int32_t)));
            if (!raw_ids) {
                (void)http::Server::send_error(fd, 500, "out_of_memory", "Allocation failed");
                return false;
            }
            uint32_t k = 0;
            for (uint32_t c = prompt->first_child; c != json::kInvalid; c = doc.node(c)->next_sibling) {
                raw_ids[k++] = static_cast<int32_t>(doc.node(c)->number);
            }
            // Reuse the field to carry the id count.
            const_cast<json::Value*>(prompt)->n_children = k;
        } else if (first && first->type == json::Type::String) {
            if (prompt->n_children != 1) {
                (void)http::Server::send_error(fd, 400, "unsupported_prompt",
                                               "Only a single-element prompt array is supported");
                return false;
            }
            text_owned = static_cast<char*>(std::malloc(first->str_len + 1));
            if (!text_owned) {
                (void)http::Server::send_error(fd, 500, "out_of_memory", "Allocation failed");
                return false;
            }
            std::memcpy(text_owned, first->str, first->str_len);
            text_owned[first->str_len] = '\0';
        } else {
            (void)http::Server::send_error(fd, 400, "unsupported_prompt",
                                           "`prompt` array must hold strings or token ids");
            return false;
        }
    } else {
        (void)http::Server::send_error(fd, 400, "unsupported_prompt",
                                       "`prompt` must be a string or an array");
        return false;
    }

    GenParams gp;
    char      gerr[128] = {0};
    if (!parse_gen_params(doc, root, opts_, &gp, gerr, sizeof(gerr))) {
        std::free(text_owned);
        std::free(raw_ids);
        (void)http::Server::send_error(fd, 400, "invalid_parameter", gerr);
        return false;
    }

    // Tokenize.
    uint32_t n_prompt = 0;
    int32_t* ids      = nullptr;
    if (raw_ids) {
        ids      = raw_ids;
        n_prompt = prompt->n_children;
    } else {
        const size_t tlen = text_owned ? std::strlen(text_owned) : 0;
        const uint32_t cap = static_cast<uint32_t>(tlen + 16);
        ids = static_cast<int32_t*>(std::malloc(static_cast<size_t>(cap) * sizeof(int32_t)));
        if (!ids) {
            std::free(text_owned);
            (void)http::Server::send_error(fd, 500, "out_of_memory", "Allocation failed");
            return false;
        }
        const int32_t n = moksha_tokenize(ctx_, text_owned ? text_owned : "", tlen, true, ids, cap);
        if (n <= 0) {
            std::free(ids);
            std::free(text_owned);
            (void)http::Server::send_error(fd, 400, "tokenization_failed",
                                           "Prompt could not be tokenized");
            return false;
        }
        n_prompt = static_cast<uint32_t>(n);
    }
    std::free(text_owned);

    const int32_t eos = moksha_eos_token(ctx_);
    char          cmpl_id[64];
    make_id(cmpl_id, sizeof(cmpl_id), "cmpl");

    // Per-choice bookkeeping (n is capped at 4).
    struct ChoiceState {
        uint32_t idx = 0;
        char*    text = nullptr;
        size_t   len = 0;
        size_t   cap = 0;
        uint32_t n_tokens = 0;
        bool     finished = false;
        const char* finish_reason = nullptr;
        bool     append(const char* s, size_t n) noexcept {
            if (len + n + 1 > cap) {
                size_t ncap = (cap == 0) ? 256 : cap;
                while (ncap < len + n + 1) ncap *= 2;
                char* g = static_cast<char*>(std::realloc(text, ncap));
                if (!g) return false;
                text = g;
                cap  = ncap;
            }
            std::memcpy(text + len, s, n);
            len += n;
            text[len] = '\0';
            return true;
        }
    };
    ChoiceState choices[4]{};

    http::Response resp;
    bool ok = true;
    if (gp.stream) {
        if (!resp.begin_stream(fd)) ok = false;
    }

    for (uint32_t c = 0; c < gp.n && ok; ++c) {
        choices[c].idx = c;
        GenParams one  = gp;
        one.n          = 1;
        // Deterministic per-choice seed so n>1 explores different sequences.
        if (c > 0) one.seed = gp.seed + 0x9E3779B97F4A7C15ull * (c + 1);

        if (gp.stream) {
            char head[256];
            std::snprintf(head, sizeof(head),
                          "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%llu,"
                          "\"model\":\"%s\",\"choices\":[{\"index\":%u,\"text\":\"\",\"logprobs\":null,"
                          "\"finish_reason\":null}]}\n\n",
                          cmpl_id, static_cast<unsigned long long>(unix_now()), opts_.model_id, c);
            ok = resp.write_chunk(head, std::strlen(head));
        }

        const int n_gen = generate(ctx_, ids, n_prompt, one, eos, opts_,
            [&](int32_t, const char* text, size_t len) {
                if (!len) return;
                choices[c].append(text, len);
                choices[c].n_tokens++;
                if (gp.stream && ok) {
                    json::Writer w;
                    w.raw("data: {\"id\":"); json::write_quoted(w, cmpl_id, std::strlen(cmpl_id));
                    w.raw(",\"object\":\"text_completion\",\"created\":");
                    w.write_int(static_cast<int64_t>(unix_now()));
                    w.raw(",\"model\":"); json::write_quoted(w, opts_.model_id, std::strlen(opts_.model_id));
                    w.raw(",\"choices\":[{\"index\":"); w.write_int(static_cast<int64_t>(c));
                    w.raw(",\"text\":"); json::write_quoted(w, text, len);
                    w.raw(",\"logprobs\":null,\"finish_reason\":null}]}\n\n");
                    ok = resp.write_chunk(w.data(), w.size());
                }
            });

        if (n_gen < 0) {
            const char* msg = (n_gen == static_cast<int>(Outcome::TooLong))
                                  ? "Prompt exceeds the configured context length"
                                  : "Generation failed";
            if (gp.stream) {
                char e[320];
                std::snprintf(e, sizeof(e),
                              "data: {\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}\n\n", msg);
                (void)resp.write_chunk(e, std::strlen(e));
            } else {
                std::free(ids);
                for (auto& ch : choices) std::free(ch.text);
                (void)http::Server::send_error(fd, 400,
                                               (n_gen == static_cast<int>(Outcome::TooLong))
                                                   ? "context_length_exceeded"
                                                   : "generation_failed",
                                               msg);
                return false;
            }
            choices[c].finish_reason = "error";
            break;
        }
        choices[c].n_tokens      = static_cast<uint32_t>(n_gen);
        choices[c].finished      = true;
        choices[c].finish_reason = (static_cast<uint32_t>(n_gen) >= gp.max_tokens) ? "length" : "stop";
    }

    if (gp.stream) {
        if (ok) {
            for (uint32_t c = 0; c < gp.n; ++c) {
                json::Writer w;
                w.raw("data: {\"id\":"); json::write_quoted(w, cmpl_id, std::strlen(cmpl_id));
                w.raw(",\"object\":\"text_completion\",\"created\":");
                w.write_int(static_cast<int64_t>(unix_now()));
                w.raw(",\"model\":"); json::write_quoted(w, opts_.model_id, std::strlen(opts_.model_id));
                w.raw(",\"choices\":[{\"index\":"); w.write_int(static_cast<int64_t>(c));
                w.raw(",\"text\":\"\",\"logprobs\":null,\"finish_reason\":");
                json::write_quoted(w, choices[c].finish_reason ? choices[c].finish_reason : "stop",
                                   std::strlen(choices[c].finish_reason ? choices[c].finish_reason : "stop"));
                w.raw("}]");
                if (c + 1 == gp.n) {
                    write_usage(w, n_prompt, choices[c].n_tokens);
                }
                w.raw("}\n\n");
                ok = resp.write_chunk(w.data(), w.size());
            }
            const char done[] = "data: [DONE]\n\n";
            ok = resp.write_chunk(done, sizeof(done) - 1);
        }
        (void)resp.end_chunked();
    } else {
        json::Writer w;
        w.raw("{\"id\":"); json::write_quoted(w, cmpl_id, std::strlen(cmpl_id));
        w.raw(",\"object\":\"text_completion\",\"created\":");
        w.write_int(static_cast<int64_t>(unix_now()));
        w.raw(",\"model\":"); json::write_quoted(w, opts_.model_id, std::strlen(opts_.model_id));
        w.raw(",\"choices\":[");
        for (uint32_t c = 0; c < gp.n; ++c) {
            if (c) w.ch(',');
            w.raw("{\"index\":"); w.write_int(static_cast<int64_t>(c));
            w.raw(",\"text\":"); json::write_quoted(w, choices[c].text ? choices[c].text : "", choices[c].len);
            w.raw(",\"logprobs\":null,\"finish_reason\":");
            const char* fr = choices[c].finish_reason ? choices[c].finish_reason : "stop";
            json::write_quoted(w, fr, std::strlen(fr));
            w.ch('}');
        }
        w.ch(']');
        write_usage(w, n_prompt, choices[0].n_tokens);
        w.raw("}");
        (void)resp.send_json(fd, 200, w.data(), w.size());
    }

    std::free(ids);
    for (auto& ch : choices) std::free(ch.text);
    return ok;
}

bool OpenAIServer::route_chat(int fd, http::Request* req) noexcept {
    json::Doc doc;
    char      perr[192] = {0};
    if (!doc.parse(req->body, req->body_len, perr, sizeof(perr))) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "Invalid JSON body: %s", perr);
        (void)http::Server::send_error(fd, 400, "invalid_json", msg);
        return false;
    }
    const json::Value& root = doc.root();
    if (root.type != json::Type::Object) {
        (void)http::Server::send_error(fd, 400, "invalid_json", "Body must be a JSON object");
        return false;
    }

    const json::Value* messages = doc.get_array(root, "messages");
    if (!messages || messages->n_children == 0) {
        (void)http::Server::send_error(fd, 400, "missing_messages",
                                       "`messages` must be a non-empty array");
        return false;
    }
    if (messages->n_children > kMaxMessages) {
        (void)http::Server::send_error(fd, 400, "too_many_messages", "Too many messages");
        return false;
    }

    // Flatten messages. OpenAI also allows content as an array of typed parts; we accept
    // the `text` parts and ignore images/audio (the engine is text-only).
    MessageIn msgs[kMaxMessages];
    uint32_t  n_msgs = 0;
    StringBuilder partbufs[kMaxMessages];
    for (auto& b : partbufs) b = StringBuilder{};

    for (uint32_t c = messages->first_child; c != json::kInvalid; c = doc.node(c)->next_sibling) {
        const json::Value* m = doc.node(c);
        if (!m || m->type != json::Type::Object) continue;
        const json::Value* role = doc.get_string(*m, "role");
        const json::Value* content = doc.member(*m, "content");
        if (!role || !content) continue;

        MessageIn& out = msgs[n_msgs];
        out.role       = role->str;
        out.role_len   = role->str_len;

        if (content->type == json::Type::String) {
            out.content     = content->str;
            out.content_len = content->str_len;
        } else if (content->type == json::Type::Array) {
            StringBuilder& sb = partbufs[n_msgs];
            for (uint32_t p = content->first_child; p != json::kInvalid; p = doc.node(p)->next_sibling) {
                const json::Value* part = doc.node(p);
                if (!part || part->type != json::Type::Object) continue;
                const json::Value* txt = doc.get_string(*part, "text");
                if (txt) sb.append(txt->str, txt->str_len);
            }
            out.content     = sb.buf ? sb.buf : "";
            out.content_len = sb.len;
        } else {
            continue;
        }
        ++n_msgs;
    }
    if (n_msgs == 0) {
        (void)http::Server::send_error(fd, 400, "missing_messages",
                                       "No usable messages (need {\"role\",\"content\"})");
        return false;
    }

    // Chat convention: the request's own GGUF metadata wins, then a `chat_template`
    // style hint from the client, then the architecture family.
    ChatStyle style = detect_style(opts_.model_path, opts_.model_id);
    if (const json::Value* st = doc.get_string(root, "chat_template")) {
        if (st->str_len == 6 && !std::memcmp(st->str, "llama3", 6)) style = ChatStyle::Llama3;
        else if (st->str_len == 6 && !std::memcmp(st->str, "chatml", 6)) style = ChatStyle::ChatML;
        else if (st->str_len == 6 && !std::memcmp(st->str, "llama2", 6)) style = ChatStyle::Llama2;
        else if (st->str_len == 5 && !std::memcmp(st->str, "gemma", 5)) style = ChatStyle::Gemma;
        else if (st->str_len == 4 && !std::memcmp(st->str, "phi3", 4)) style = ChatStyle::Phi3;
        else if (st->str_len == 5 && !std::memcmp(st->str, "plain", 5)) style = ChatStyle::Plain;
    }

    RenderOptions ropts;
    ropts.add_generation_prompt = doc.get_bool(root, "add_generation_prompt", true);
    StringBuilder prompt;
    if (!render(msgs, n_msgs, style, ropts, &prompt, opts_.system)) {
        prompt.destroy();
        for (auto& b : partbufs) b.destroy();
        (void)http::Server::send_error(fd, 500, "out_of_memory", "Prompt assembly failed");
        return false;
    }

    GenParams gp;
    char      gerr[128] = {0};
    if (!parse_gen_params(doc, root, opts_, &gp, gerr, sizeof(gerr))) {
        prompt.destroy();
        for (auto& b : partbufs) b.destroy();
        (void)http::Server::send_error(fd, 400, "invalid_parameter", gerr);
        return false;
    }

    const uint32_t cap = static_cast<uint32_t>(prompt.len + 32);
    int32_t* ids = static_cast<int32_t*>(std::malloc(static_cast<size_t>(cap) * sizeof(int32_t)));
    if (!ids) {
        prompt.destroy();
        for (auto& b : partbufs) b.destroy();
        (void)http::Server::send_error(fd, 500, "out_of_memory", "Allocation failed");
        return false;
    }
    const int32_t n_tok = moksha_tokenize(ctx_, prompt.buf ? prompt.buf : "", prompt.len, false,
                                          ids, cap);
    const uint32_t n_prompt = (n_tok > 0) ? static_cast<uint32_t>(n_tok) : 0u;
    if (n_prompt == 0) {
        std::free(ids);
        prompt.destroy();
        for (auto& b : partbufs) b.destroy();
        (void)http::Server::send_error(fd, 400, "tokenization_failed",
                                       "Chat prompt could not be tokenized");
        return false;
    }

    const int32_t eos = moksha_eos_token(ctx_);
    char          chat_id[64];
    make_id(chat_id, sizeof(chat_id), "chatcmpl");

    http::Response resp;
    bool ok = true;
    if (gp.stream) {
        if (!resp.begin_stream(fd)) ok = false;
        // Role preamble, exactly like OpenAI's first delta.
        json::Writer w;
        w.raw("data: {\"id\":"); json::write_quoted(w, chat_id, std::strlen(chat_id));
        w.raw(",\"object\":\"chat.completion.chunk\",\"created\":");
        w.write_int(static_cast<int64_t>(unix_now()));
        w.raw(",\"model\":"); json::write_quoted(w, opts_.model_id, std::strlen(opts_.model_id));
        w.raw(",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},"
              "\"logprobs\":null,\"finish_reason\":null}]}\n\n");
        ok = resp.write_chunk(w.data(), w.size());
    }

    StringBuilder full;
    uint32_t n_gen_tokens = 0;

    const int n_gen = generate(ctx_, ids, n_prompt, gp, eos, opts_,
        [&](int32_t, const char* text, size_t len) {
            if (!len) return;
            full.append(text, len);
            ++n_gen_tokens;
            if (gp.stream && ok) {
                json::Writer w;
                w.raw("data: {\"id\":"); json::write_quoted(w, chat_id, std::strlen(chat_id));
                w.raw(",\"object\":\"chat.completion.chunk\",\"created\":");
                w.write_int(static_cast<int64_t>(unix_now()));
                w.raw(",\"model\":"); json::write_quoted(w, opts_.model_id, std::strlen(opts_.model_id));
                w.raw(",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
                json::write_quoted(w, text, len);
                w.raw("},\"logprobs\":null,\"finish_reason\":null}]}\n\n");
                ok = resp.write_chunk(w.data(), w.size());
            }
        });

    if (n_gen < 0) {
        const char* msg = (n_gen == static_cast<int>(Outcome::TooLong))
                              ? "Prompt exceeds the configured context length"
                              : "Generation failed";
        if (gp.stream) {
            char e[320];
            std::snprintf(e, sizeof(e),
                          "data: {\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}\n\n", msg);
            (void)resp.write_chunk(e, std::strlen(e));
            (void)resp.end_chunked();
        } else {
            (void)http::Server::send_error(fd, 400,
                                           (n_gen == static_cast<int>(Outcome::TooLong))
                                               ? "context_length_exceeded"
                                               : "generation_failed",
                                           msg);
        }
        std::free(ids);
        prompt.destroy();
        full.destroy();
        for (auto& b : partbufs) b.destroy();
        return false;
    }

    const char* finish = (static_cast<uint32_t>(n_gen) >= gp.max_tokens) ? "length" : "stop";

    if (gp.stream) {
        if (ok) {
            json::Writer w;
            w.raw("data: {\"id\":"); json::write_quoted(w, chat_id, std::strlen(chat_id));
            w.raw(",\"object\":\"chat.completion.chunk\",\"created\":");
            w.write_int(static_cast<int64_t>(unix_now()));
            w.raw(",\"model\":"); json::write_quoted(w, opts_.model_id, std::strlen(opts_.model_id));
            w.raw(",\"choices\":[{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":");
            json::write_quoted(w, finish, std::strlen(finish));
            w.raw("}]");
            write_usage(w, n_prompt, n_gen_tokens);
            w.raw("}\n\n");
            ok = resp.write_chunk(w.data(), w.size());
            const char done[] = "data: [DONE]\n\n";
            ok = resp.write_chunk(done, sizeof(done) - 1);
        }
        (void)resp.end_chunked();
    } else {
        json::Writer w;
        w.raw("{\"id\":"); json::write_quoted(w, chat_id, std::strlen(chat_id));
        w.raw(",\"object\":\"chat.completion\",\"created\":");
        w.write_int(static_cast<int64_t>(unix_now()));
        w.raw(",\"model\":"); json::write_quoted(w, opts_.model_id, std::strlen(opts_.model_id));
        w.raw(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        json::write_quoted(w, full.buf ? full.buf : "", full.len);
        w.raw("},\"logprobs\":null,\"finish_reason\":");
        json::write_quoted(w, finish, std::strlen(finish));
        w.raw("}]");
        write_usage(w, n_prompt, n_gen_tokens);
        w.raw("}");
        (void)resp.send_json(fd, 200, w.data(), w.size());
    }

    std::free(ids);
    prompt.destroy();
    full.destroy();
    for (auto& b : partbufs) b.destroy();
    return ok;
}


// ============================================================================
// CoScheduler: cooperative multi-request decode batching.
//
// The engine can decode B sequences in ONE streamed weight pass (Gate G9: bit-exact,
// 3.30x at B=4). Reaching it from HTTP needs two things the server did not have:
//
//   1. Requests alive at the same time. serve_loop() previously accepted, served and
//      closed one connection before touching the next, so there was never a second
//      sequence to batch with.
//   2. A decode driver that advances many slots per weight pass. generate() runs
//      prefill + decode for exactly one sequence.
//
// This does both, deliberately narrowly:
//
//   * PREFILL stays exactly as it is -- one request at a time through generate()'s
//     statement of the work (moksha_prefill). It is a weight-bound pass at batch width
//     1 either way, so sharing it buys nothing and would put a second copy of
//     attention logic in the tree.
//   * DECODE for up to batch_width requests runs through moksha_batch_decode_step(),
//     which is the only place the engine multiplexes. All slots step in lockstep, so a
//     finished sequence contributes a pad token and has its output discarded.
//   * Everything that cannot be batched faithfully falls back to the serial path:
//     streaming responses (no value in delaying), n > 1, requests whose prompt does
//     not resolve to one token per slot, and every model where batch_supported() is
//     false.
//
// Lockstep costs a finished slot nothing in correctness (its outputs are dropped) but
// the finished slot still occupies a KV window, so a short request that finishes early
// waits for its batch-mates. That is the scheduling tradeoff -- throughput bought with
// tail latency -- and it is why the join window is bounded and batching is opt-in.
// ============================================================================
struct CoScheduler {
    OpenAIServer& s_;

    enum class Kind : uint8_t { None = 0, Completion, Chat };

    struct Slot {
        int         fd   = -1;
        Kind        kind = Kind::None;
        Prepared    prep{};
        SlotOut     out{};
        RecentTokens recent{};
        int32_t     cur        = -1;
        uint32_t    generated  = 0;
        uint32_t    want       = 0;
        bool        finished   = true;
        bool        failed     = false;
        const char* finish_reason = "stop";
    };

    Slot slots_[4];
    uint32_t resident_ = 0;

    // Left-rotate slots_[0..n) by `by`, i.e. A B C D with by=2 -> C D A B, keeping the
    // first `n-by` entries in place. Uses move assignment only, so StringBuilder's
    // owned buffer transfers rather than aliasing. n is at most 4 here.
    void rotate_slots_left(uint32_t by, uint32_t n) noexcept {
        if (by == 0 || by >= n) return;
        for (uint32_t start = 0; start < by; ++start) {
            Slot tmp = std::move(slots_[start]);
            uint32_t i = start;
            for (;;) {
                const uint32_t src = i + by;
                if (src >= n) break;
                slots_[i] = std::move(slots_[src]);
                i = src;
            }
            slots_[i] = std::move(tmp);
        }
    }

    explicit CoScheduler(OpenAIServer& srv) noexcept : s_(srv) {}

    uint32_t width() const noexcept {
        return (s_.opts_.slot_count < 2) ? 0u : s_.opts_.slot_count;
    }

    // ---- request preparation ------------------------------------------------

    // Tokenize/parse a /v1/completions body into `p`. Returns a status code to send on
    // failure, or 0 on success.
    int prep_completion(const http::Request& req, Prepared* p) noexcept {
        json::Doc doc;
        char      perr[192] = {0};
        if (!doc.parse(req.body, req.body_len, perr, sizeof(perr))) return 400;
        const json::Value& root = doc.root();
        if (root.type != json::Type::Object) return 400;

        const json::Value* prompt = doc.member(root, "prompt");
        if (!prompt) return 400;

        int32_t* raw_ids   = nullptr;
        char*    text_owned = nullptr;
        uint32_t n_ids      = 0;

        if (prompt->type == json::Type::String) {
            text_owned = static_cast<char*>(std::malloc(prompt->str_len + 1));
            if (!text_owned) return 500;
            std::memcpy(text_owned, prompt->str, prompt->str_len);
            text_owned[prompt->str_len] = '\0';
        } else if (prompt->type == json::Type::Array) {
            const json::Value* first = doc.node(prompt->first_child);
            if (first && first->type == json::Type::Number) {
                const uint32_t n = prompt->n_children;
                raw_ids = static_cast<int32_t*>(
                    std::malloc(static_cast<size_t>(n ? n : 1) * sizeof(int32_t)));
                if (!raw_ids) return 500;
                uint32_t k = 0;
                for (uint32_t c = prompt->first_child; c != json::kInvalid;
                     c = doc.node(c)->next_sibling) {
                    raw_ids[k++] = static_cast<int32_t>(doc.node(c)->number);
                }
                n_ids = k;
            } else if (first && first->type == json::Type::String && prompt->n_children == 1) {
                text_owned = static_cast<char*>(std::malloc(first->str_len + 1));
                if (!text_owned) return 500;
                std::memcpy(text_owned, first->str, first->str_len);
                text_owned[first->str_len] = '\0';
            } else {
                return 400;
            }
        } else {
            return 400;
        }

        char gerr[128] = {0};
        if (!parse_gen_params(doc, root, s_.opts_, &p->gp, gerr, sizeof(gerr))) {
            std::free(text_owned);
            std::free(raw_ids);
            return 400;
        }

        p->is_chat = false;
        if (raw_ids) {
            p->ids      = raw_ids;
            p->n_prompt = n_ids;
        } else {
            const size_t tlen  = text_owned ? std::strlen(text_owned) : 0;
            const uint32_t cap = static_cast<uint32_t>(tlen + 16);
            p->ids = static_cast<int32_t*>(
                std::malloc(static_cast<size_t>(cap ? cap : 1) * sizeof(int32_t)));
            if (!p->ids) {
                std::free(text_owned);
                return 500;
            }
            const int32_t n = moksha_tokenize(s_.ctx_, text_owned ? text_owned : "", tlen, true,
                                              p->ids, cap);
            if (n <= 0) {
                std::free(text_owned);
                return 400;
            }
            p->n_prompt = static_cast<uint32_t>(n);
        }
        std::free(text_owned);
        return 0;
    }

    // Tokenize/parse a /v1/chat/completions body into `p`. Returns a status code to
    // send on failure, or 0 on success.
    int prep_chat(const http::Request& req, Prepared* p) noexcept {
        json::Doc doc;
        char      perr[192] = {0};
        if (!doc.parse(req.body, req.body_len, perr, sizeof(perr))) return 400;
        const json::Value& root = doc.root();
        if (root.type != json::Type::Object) return 400;

        const json::Value* messages = doc.get_array(root, "messages");
        if (!messages || messages->n_children == 0 || messages->n_children > kMaxMessages) {
            return 400;
        }

        MessageIn msgs[kMaxMessages];
        uint32_t  n_msgs = 0;
        StringBuilder partbufs[kMaxMessages];
        for (auto& b : partbufs) b = StringBuilder{};

        for (uint32_t c = messages->first_child; c != json::kInvalid;
             c = doc.node(c)->next_sibling) {
            const json::Value* m = doc.node(c);
            if (!m || m->type != json::Type::Object) continue;
            const json::Value* role    = doc.get_string(*m, "role");
            const json::Value* content = doc.member(*m, "content");
            if (!role || !content) continue;

            MessageIn& out = msgs[n_msgs];
            out.role       = role->str;
            out.role_len   = role->str_len;

            if (content->type == json::Type::String) {
                out.content     = content->str;
                out.content_len = content->str_len;
                p->msgs_text.append(content->str, content->str_len);
            } else if (content->type == json::Type::Array) {
                StringBuilder& sb = partbufs[n_msgs];
                for (uint32_t q = content->first_child; q != json::kInvalid;
                     q = doc.node(q)->next_sibling) {
                    const json::Value* part = doc.node(q);
                    if (!part || part->type != json::Type::Object) continue;
                    const json::Value* txt = doc.get_string(*part, "text");
                    if (txt) {
                        sb.append(txt->str, txt->str_len);
                        p->msgs_text.append(txt->str, txt->str_len);
                    }
                }
                out.content     = sb.buf ? sb.buf : "";
                out.content_len = sb.len;
            } else {
                continue;
            }
            ++n_msgs;
        }
        if (n_msgs == 0) {
            for (auto& b : partbufs) b.destroy();
            return 400;
        }

        ChatStyle style = detect_style(s_.opts_.model_path, s_.opts_.model_id);
        if (const json::Value* st = doc.get_string(root, "chat_template")) {
            if (st->str_len == 6 && !std::memcmp(st->str, "llama3", 6)) style = ChatStyle::Llama3;
            else if (st->str_len == 6 && !std::memcmp(st->str, "chatml", 6)) style = ChatStyle::ChatML;
            else if (st->str_len == 6 && !std::memcmp(st->str, "llama2", 6)) style = ChatStyle::Llama2;
            else if (st->str_len == 5 && !std::memcmp(st->str, "gemma", 5)) style = ChatStyle::Gemma;
            else if (st->str_len == 4 && !std::memcmp(st->str, "phi3", 4)) style = ChatStyle::Phi3;
            else if (st->str_len == 5 && !std::memcmp(st->str, "plain", 5)) style = ChatStyle::Plain;
        }

        RenderOptions ropts;
        ropts.add_generation_prompt = doc.get_bool(root, "add_generation_prompt", true);
        if (!render(msgs, n_msgs, style, ropts, &p->text, s_.opts_.system)) {
            for (auto& b : partbufs) b.destroy();
            return 500;
        }
        for (auto& b : partbufs) b.destroy();

        char gerr[128] = {0};
        if (!parse_gen_params(doc, root, s_.opts_, &p->gp, gerr, sizeof(gerr))) return 400;

        const uint32_t cap = static_cast<uint32_t>(p->text.len + 32);
        p->ids = static_cast<int32_t*>(
            std::malloc(static_cast<size_t>(cap ? cap : 1) * sizeof(int32_t)));
        if (!p->ids) return 500;
        const int32_t n = moksha_tokenize(s_.ctx_, p->text.buf ? p->text.buf : "", p->text.len,
                                          false, p->ids, cap);
        if (n <= 0) return 400;
        p->n_prompt = static_cast<uint32_t>(n);
        p->is_chat  = true;
        return 0;
    }

    // ---- dispatch -----------------------------------------------------------

    // Runs `s` to completion on its own (prefill + decode), i.e. the pre-existing path.
    // This is what every request uses unless it takes part in a batch.
    bool run_serial(Slot& s) noexcept {
        const int n_gen = generate(s_.ctx_, s.prep.ids, s.prep.n_prompt, s.prep.gp,
                                   moksha_eos_token(s_.ctx_), s_.opts_,
                                   [&](int32_t, const char* text, size_t len) {
                                       if (!len) return;
                                       s.out.append(text, len);
                                       s.out.n_tokens++;
                                   });
        if (n_gen < 0) return false;
        s.out.n_tokens = static_cast<uint32_t>(n_gen);
        s.out.finish   = (static_cast<uint32_t>(n_gen) >= s.prep.gp.max_tokens) ? "length" : "stop";
        return true;
    }

    // Sends the non-streaming JSON body for one slot and closes it.
    void emit(Slot& s) noexcept {
        if (s.fd < 0) return;
        char id[64];
        make_id(id, sizeof(id), s.prep.is_chat ? "chatcmpl" : "cmpl");
        json::Writer w;
        if (s.prep.is_chat) {
            write_chat_json(w, id, s_.opts_.model_id, s.out, s.prep.n_prompt);
        } else {
            write_completion_json(w, id, s_.opts_.model_id, s.out, s.prep.n_prompt);
        }
        if (s.failed) {
            (void)http::Server::send_error(s.fd, 400, "generation_failed", "Generation failed");
        } else {
            (void)http::Response().send_json(s.fd, 200, w.data(), w.size());
        }
        CLOSESOCK(s.fd);
        s.fd = -1;
        s.prep.free();
        s.out.body.destroy();
        s.kind = Kind::None;
    }

    void clear() noexcept {
        for (auto& s : slots_) {
            if (s.fd >= 0) {
                CLOSESOCK(s.fd);
                s.fd = -1;
            }
            s.prep.free();
            s.out.body.destroy();
            s.kind = Kind::None;
        }
        resident_ = 0;
    }

    // ---- accept + queue -----------------------------------------------------

    // Non-blocking poll: >0 when a connection is ready, 0 on timeout, <0 on error.
    int poll_listener(int timeout_ms) noexcept {
        const int lfd = s_.srv_.listen_fd();
        for (;;) {
#if defined(_WIN32)
            WSAPOLLFD wp{}; wp.fd = (SOCKET)lfd; wp.events = POLLRDNORM;
            const int rc = ::WSAPoll(&wp, 1, timeout_ms);
            return rc;
#else
            struct pollfd p{}; p.fd = lfd; p.events = POLLIN;
            const int rc = ::poll(&p, 1, timeout_ms);
            if (rc < 0 && errno == EINTR) continue;
            return rc;
#endif
        }
    }

    // Is this the kind of request batching can serve? Anything else goes serial.
    static bool batchable(const Prepared& p) noexcept {
        return p.gp.n <= 1 && !p.gp.stream && p.n_prompt > 0;
    }

    // Try to admit one connection. Returns:
    //    1  admitted (prepared into a slot, or served+closed serial)
    //    0  nothing admitted
    //   -1  listener died
    int admit_one() noexcept {
        const int fd = s_.srv_.accept_client();
        if (fd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) return 0;
            if (s_.stop_requested_) return -1;
            return 0; // EMFILE and friends: do not spin
        }

        http::Request req;
        char         rerr[192] = {0};
        const int    rc        = s_.srv_.read_request(fd, &req, rerr, sizeof(rerr));
        if (rc != 200) {
            const char* code = (rc == 413) ? "payload_too_large"
                             : (rc == 415) ? "unsupported_media_type"
                             : (rc == 408) ? "timeout"
                                           : "bad_request";
            (void)http::Server::send_error(fd, rc, code, rerr[0] ? rerr : "malformed request");
            http::Server::release(&req);
            CLOSESOCK(fd);
            return 1;
        }

        // Auth + routing are the existing handler's job; anything it answers itself
        // (models, health, 404, 501) is complete when it returns true.
        const bool is_completion = !std::strcmp(req.path, "/v1/completions") &&
                                   req.method == http::Method::Post;
        const bool is_chat = !std::strcmp(req.path, "/v1/chat/completions") &&
                             req.method == http::Method::Post;

        if (!is_completion && !is_chat) {
            (void)s_.handle(fd, &req);
            http::Server::release(&req);
            CLOSESOCK(fd);
            return 1;
        }

        // Auth check, using the same code the serial handler uses.
        if (!s_.authorize(fd, &req)) {
            http::Server::release(&req);
            CLOSESOCK(fd);
            return 1;
        }

        Slot& sl   = slots_[resident_];
        sl         = Slot{};
        sl.fd      = fd;
        sl.kind    = is_chat ? Kind::Chat : Kind::Completion;

        const int perr = is_chat ? prep_chat(req, &sl.prep) : prep_completion(req, &sl.prep);
        if (perr != 0) {
            http::Server::release(&req);
            const char* code = (perr == 500) ? "out_of_memory" : "invalid_request";
            const char* msg  = is_chat ? "Chat prompt could not be prepared"
                                       : "Prompt could not be prepared";
            (void)http::Server::send_error(fd, perr, code, msg);
            CLOSESOCK(fd);
            sl.fd   = -1;
            sl.kind = Kind::None;
            sl.prep.free();
            return 1;
        }

        if (!batchable(sl.prep)) {
            // Streaming, n>1, or empty prompt: serve immediately on the serial path.
            // A streaming client must not wait for batch-mates to see its first token,
            // so these never queue. `req` is still valid here, so the existing handler
            // can do the whole job -- one extra JSON parse on the minority path is a
            // far better trade than a second copy of the response writers.
            sl.prep.free();
            sl.kind = Kind::None;
            (void)s_.handle(fd, &req);
            http::Server::release(&req);
            CLOSESOCK(fd);
            sl.fd = -1;
            return 1;
        }

        http::Server::release(&req);
        ++resident_;
        return 1;
    }

    // Main loop. Replaces the old strictly-serial serve_loop().
    void run() noexcept {
        const uint32_t W = width();
        if (W < 2) {
            // No batching: behaviour is exactly the old serve_loop().
            while (!s_.stop_requested_) {
                const int fd = s_.srv_.accept_client();
                if (fd < 0) {
                    if (errno == EINTR) continue;
                    if (s_.stop_requested_) break;
                    continue;
                }
                http::Request req;
                char         rerr[192] = {0};
                const int    rc        = s_.srv_.read_request(fd, &req, rerr, sizeof(rerr));
                if (rc == 200) {
                    (void)s_.handle(fd, &req);
                } else if (rc == 400 || rc == 408 || rc == 413 || rc == 415 || rc == 500) {
                    const char* code = (rc == 413) ? "payload_too_large"
                                     : (rc == 415) ? "unsupported_media_type"
                                     : (rc == 408) ? "timeout"
                                                   : "bad_request";
                    (void)http::Server::send_error(fd, rc, code, rerr[0] ? rerr : "malformed request");
                }
                http::Server::release(&req);
                CLOSESOCK(fd);
            }
            s_.srv_.stop();
            return;
        }

        std::fprintf(stderr,
                     "[moksha-serve] batching: width <= %u (join window %u ms), lockstep decode\n",
                     W, s_.opts_.batch_window_ms);
        std::fflush(stderr);

        const int window = static_cast<int>(s_.opts_.batch_window_ms);
        for (;;) {
            if (s_.stop_requested_) break;

            // Nothing resident: block indefinitely for the first request.
            if (resident_ == 0) {
                if (admit_one() < 0) break;
                if (resident_ == 0) continue; // it was served serially
            }

            // Fill the batch. After the first arrival we wait at most `window` ms for
            // company, and stop waiting the moment the batch is full.
            while (resident_ < W) {
                const int rc = poll_listener(window);
                if (rc <= 0) break;          // timeout (or error): dispatch what we have
                if (admit_one() < 0) break;
            }

            if (resident_ < 2) {
                for (uint32_t i = 0; i < resident_; ++i) {
                    run_serial(slots_[i]);
                    emit(slots_[i]);
                }
                resident_ = 0;
                continue;
            }

            run_batched();
            for (uint32_t i = 0; i < resident_; ++i) emit(slots_[i]);
            resident_ = 0;
        }
        clear();
        s_.srv_.stop();
    }

    // ---- decode -------------------------------------------------------------

    // Prefill all resident slots, then decode them in lockstep through the batched
    // engine entry point until every slot has produced its tokens.
    void run_batched() noexcept {
        const uint32_t W = resident_;
        if (W < 2) return;

        if (!moksha_batch_begin(s_.ctx_, W)) {
            for (uint32_t i = 0; i < W; ++i) slots_[i].failed = true;
            return;
        }

        // The engine may have accepted a NARROWER batch than requested. `batch_begin`
        // fits the width down to a divisor of the context length, because the KV
        // allocation must split evenly: with a 4096-token context, three concurrent
        // requests used to make batch_begin fail outright and answer all three with an
        // error (4096 % 3 != 0). It now serves them two-at-a-time instead. Everything
        // below must therefore use the width the engine actually accepted -- using the
        // resident count would index slots that were never selected.
        const uint32_t W_eff = moksha_batch_width(s_.ctx_);
        if (W_eff < 2 || W_eff > W) {
            // Defensive: the engine should never widen, and a width below 2 means
            // batching is not in effect at all.
            for (uint32_t i = 0; i < W; ++i) slots_[i].failed = true;
            moksha_batch_end(s_.ctx_);
            return;
        }
        if (W_eff != W) {
            std::fprintf(stderr,
                         "[moksha-serve] batch width %u -> %u (context must divide evenly; "
                         "requests beyond %u wait for the next batch)\n",
                         W, W_eff, W_eff);
            std::fflush(stderr);
        }
        // Requests that did not fit this batch stay resident for the next cycle.
        //
        // NOT a memmove: Slot owns a StringBuilder (malloc'd `buf`) and memmoving it
        // would duplicate the pointer, leak the overwritten one and double-free on
        // teardown. Rotate instead -- A B C D -> C D A B -- which uses only the
        // compiler-generated move assignment and so transfers ownership correctly.
        // rotate() is std::rotate's forward-iterator form (cycles + swaps), and Slot is
        // trivially move-assignable apart from the owning StringBuilder.
        if (W_eff < resident_) {
            rotate_slots_left(W_eff, resident_);
            resident_ = W_eff;
        }

        const uint32_t V     = moksha_vocab_size(s_.ctx_);
        const uint32_t max_c = moksha_max_context(s_.ctx_);
        const int32_t  eos   = moksha_eos_token(s_.ctx_);

        float* logits = static_cast<float*>(
            std::malloc(static_cast<size_t>(W_eff) * V * sizeof(float)));
        float* one = static_cast<float*>(std::malloc(static_cast<size_t>(V) * sizeof(float)));
        if (!logits || !one) {
            std::free(logits);
            std::free(one);
            moksha_batch_end(s_.ctx_);
            for (uint32_t i = 0; i < resident_; ++i) slots_[i].failed = true;
            return;
        }

        // --- prefill each slot on its own (unchanged single-sequence routine) ---
        for (uint32_t i = 0; i < W_eff; ++i) {
            Slot& s = slots_[i];
            if (s.prep.n_prompt >= max_c) { s.failed = true; s.finished = true; continue; }

            uint32_t want = s.prep.gp.max_tokens ? s.prep.gp.max_tokens
                                                 : s_.opts_.default_max_tokens;
            if (want > s_.opts_.max_tokens_cap) want = s_.opts_.max_tokens_cap;
            // Leave room for this slot's own generation inside ITS window.
            const uint32_t room = max_c / W_eff;
            if (s.prep.n_prompt + want >= room) {
                want = (room > s.prep.n_prompt + 1u) ? (room - s.prep.n_prompt - 1u) : 1u;
            }
            s.want = want;

            if (moksha_batch_prefill_slot(s_.ctx_, i, s.prep.ids, s.prep.n_prompt, one)
                != MOKSHA_OK) {
                s.failed   = true;
                s.finished = true;
                continue;
            }
            moksha_sample_params_t sp;
            moksha_default_sample_params(&sp);
            apply_params(s.prep.gp, &sp);
            s.recent.seed(s.prep.ids, s.prep.n_prompt);

            s.cur = moksha_sample(s_.ctx_, one, &sp, s.recent.buf, s.recent.n);
            s.generated = 0;
            s.finished  = false;
        }

        // --- lockstep decode ---------------------------------------------------
        int32_t step_toks[4] = {0, 0, 0, 0};
        char    text[4096];
        for (;;) {
            bool any = false;
            for (uint32_t i = 0; i < W_eff; ++i) {
                if (!slots_[i].finished) { any = true; break; }
            }
            if (!any) break;

            // A finished slot still has to supply a position; reuse its last token so
            // the KV it appends is a plausible continuation rather than padding noise
            // that could perturb a shared MoE routing decision.
            for (uint32_t i = 0; i < W_eff; ++i) {
                step_toks[i] = slots_[i].finished ? (slots_[i].cur >= 0 ? slots_[i].cur : 0)
                                                  : slots_[i].cur;
            }

            const uint32_t advanced = moksha_batch_decode_step(s_.ctx_, step_toks, logits);
            if (advanced != W_eff) {
                for (uint32_t i = 0; i < W_eff; ++i) {
                    if (!slots_[i].finished) slots_[i].failed = true;
                }
                break;
            }

            for (uint32_t i = 0; i < W_eff; ++i) {
                Slot& s = slots_[i];
                if (s.finished) continue;
                float* lgt = logits + static_cast<size_t>(i) * V;

                moksha_sample_params_t sp;
                moksha_default_sample_params(&sp);
                apply_params(s.prep.gp, &sp);
                const int32_t next = moksha_sample(s_.ctx_, lgt, &sp, s.recent.buf, s.recent.n);

                const int32_t emit_tok = s.cur;
                if (!s.prep.gp.ignore_eos && emit_tok == eos) { s.finished = true; continue; }
                size_t tlen = 0;
                token_to_text(s_.ctx_, emit_tok, text, sizeof(text), &tlen);
                if (tlen && contains_stop(s.prep.gp, text, tlen)) {
                    s.finished = true;
                    continue;
                }
                if (tlen) s.out.append(text, tlen);
                s.out.n_tokens++;
                s.recent.push(emit_tok);
                s.generated++;
                s.cur = next;
                if (s.generated >= s.want) {
                    s.finished    = true;
                    s.out.finish  = "length";
                }
            }
        }

        std::free(logits);
        std::free(one);
        moksha_batch_end(s_.ctx_);
    }
};


void OpenAIServer::serve_loop() noexcept {
    CoScheduler sched(*this);
    sched.run();
}

} // namespace moksha::server





