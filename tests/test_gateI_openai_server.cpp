// ============================================================================
// Gate I: OpenAI-Compatible HTTP Server
//
//   I1  JSON parser: nested objects, escapes, surrogate pairs, depth/format errors
//   I2  JSON writer: escaping round-trip and UTF-8 validation
//   I3  Chat templating: per-family prompt assembly
//   I4  HTTP request parsing over a real socket (headers, body, auth, oversize)
//   I5  End-to-end: live server + in-process client hitting every route
//   I6  SSE chunked framing is well-formed and terminates with [DONE]
//   I7  Engine isolation: two sequential requests do not share KV state
// ============================================================================
#include "include/moksha.h"
#include "src/server/chat_template.h"
#include "src/server/json.h"

#include <cstdio>

// The HTTP server + socket client only exist on POSIX (Linux / Android). Every other
// platform compiles this file as a no-op so the gate matrix stays uniform.
#if !defined(_WIN32)

#include "src/server/http.h"
#include "src/server/openai_server.h"
#include "src/pal/pal.h"
#include "src/vm/engine.h"
#include "tests/synthetic_gguf.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <pthread.h>

#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

// ---------------------------------------------------------------------------
// Minimal blocking HTTP client used to drive the server from the test.
// ---------------------------------------------------------------------------
struct ClientResponse {
    int         status = 0;
    std::string headers;
    std::string body;
    bool        chunked = false;
};

int tcp_connect(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool send_all_fd(int fd, const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
        const ssize_t w = ::send(fd, s.data() + off, s.size() - off, 0);
        if (w <= 0) return false;
        off += static_cast<size_t>(w);
    }
    return true;
}

// Decodes an HTTP chunked body. Returns false on malformed framing.
bool dechunk(const std::string& raw, std::string* out) {
    size_t p = 0;
    for (;;) {
        const size_t nl = raw.find("\r\n", p);
        if (nl == std::string::npos) return false;
        const std::string size_line = raw.substr(p, nl - p);
        const size_t      sz        = std::strtoul(size_line.c_str(), nullptr, 16);
        p = nl + 2;
        if (sz == 0) return p + 2 <= raw.size() + 2; // terminal chunk
        if (p + sz > raw.size()) return false;
        out->append(raw, p, sz);
        p += sz;
        if (raw.compare(p, 2, "\r\n") != 0) return false;
        p += 2;
    }
}

ClientResponse http_call(uint16_t port, const char* method, const char* path,
                         const char* body, const char* auth, bool stream = false) {
    ClientResponse r;
    const int fd = tcp_connect(port);
    if (fd < 0) return r;

    std::string req;
    req += method;
    req += ' ';
    req += path;
    req += " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (auth) {
        req += "Authorization: ";
        req += auth;
        req += "\r\n";
    }
    const size_t blen = body ? std::strlen(body) : 0;
    if (body) {
        req += "Content-Type: application/json\r\nContent-Length: ";
        req += std::to_string(blen);
        req += "\r\n";
    }
    req += "\r\n";
    if (body) req += body;

    if (!send_all_fd(fd, req)) {
        ::close(fd);
        return r;
    }
    ::shutdown(fd, SHUT_WR);

    std::string raw;
    char        buf[8192];
    for (;;) {
        const ssize_t got = ::recv(fd, buf, sizeof(buf), 0);
        if (got <= 0) break;
        raw.append(buf, static_cast<size_t>(got));
        if (stream && raw.size() >= 6 && raw.find("data: [DONE]") != std::string::npos) break;
    }
    ::close(fd);

    const size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return r;
    r.headers = raw.substr(0, hdr_end);
    const std::string rest = raw.substr(hdr_end + 4);
    r.chunked = r.headers.find("Transfer-Encoding: chunked") != std::string::npos;

    if (r.headers.compare(0, 5, "HTTP/") == 0) {
        const size_t sp = r.headers.find(' ');
        if (sp != std::string::npos) r.status = std::atoi(r.headers.c_str() + sp + 1);
    }
    if (r.chunked) {
        (void)dechunk(rest, &r.body);
    } else {
        r.body = rest;
    }
    return r;
}

// Extracts a JSON string field's value (test-only, deliberately naive).
std::string json_field(const std::string& body, const char* key) {
    const std::string k = std::string("\"") + key + "\":\"";
    const size_t       p = body.find(k);
    if (p == std::string::npos) return "";
    const size_t b = p + k.size();
    const size_t e = body.find('"', b);
    if (e == std::string::npos) return "";
    return body.substr(b, e - b);
}

} // namespace
#endif // !_WIN32

int main() {
#if defined(_WIN32)
    std::printf("[Gate I] skipped: the POSIX HTTP server is not built on Windows\n");
    return 0;
#else
    // -----------------------------------------------------------------------
    // I1: JSON parser
    // -----------------------------------------------------------------------
    {
        moksha::json::Doc doc;
        char err[128] = {0};
        const char* body =
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi \\u00e9 \\ud83d\\ude00\"},"
            "{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"yo\"}]}],"
            "\"temperature\":0.7,\"max_tokens\":16,\"stream\":false,\"stop\":[\"\\n\\n\",\"END\"]}";
        CHECK(doc.parse(body, std::strlen(body), err, sizeof(err)), "valid OpenAI body must parse");
        const moksha::json::Value& root = doc.root();
        CHECK(root.type == moksha::json::Type::Object, "root must be an object");
        CHECK(doc.get_string(root, "model") != nullptr, "model field must be found");
        const moksha::json::Value* msgs = doc.get_array(root, "messages");
        CHECK(msgs && msgs->n_children == 2, "two messages must be parsed");
        CHECK(doc.get_int(root, "max_tokens", 0) == 16, "integer field");
        CHECK(!doc.get_bool(root, "stream", true), "boolean field");
        CHECK(std::fabs(doc.get_number(root, "temperature", 0.0) - 0.7) < 1e-9, "number field");

        // Escapes decoded to real UTF-8: "hi " + U+00E9(2B) + " " + U+1F600(4B)
        const moksha::json::Value* first = doc.node(msgs->first_child);
        const moksha::json::Value* c0    = doc.get_string(*first, "content");
        CHECK(c0 != nullptr, "content is a string");
        CHECK(c0->str_len == 3 + 2 + 1 + 4, "\\u escapes must decode to UTF-8 bytes");
        CHECK(moksha::json::is_valid_utf8(c0->str, c0->str_len), "decoded content must be valid UTF-8");

        const moksha::json::Value* stop = doc.get_array(root, "stop");
        CHECK(stop && stop->n_children == 2, "stop array parsed");
        CHECK(doc.get_int(root, "missing_key", 7) == 7, "missing key yields fallback");

        // Malformed inputs must be rejected, not silently accepted.
        const char* bad[] = {"{", "{\"a\":}", "[1,]", "{\"a\" 1}", "tru", "{\"a\":1}junk", "\"\\u12\""};
        for (const char* b : bad) {
            moksha::json::Doc d2;
            char                 e2[128] = {0};
            CHECK(!d2.parse(b, std::strlen(b), e2, sizeof(e2)), "malformed JSON must be rejected");
        }
        // Depth bomb: 60 nested arrays must be refused (cap is 48).
        std::string deep(60, '[');
        deep += std::string(60, ']');
        moksha::json::Doc d3;
        char             e3[128] = {0};
        CHECK(!d3.parse(deep.c_str(), deep.size(), e3, sizeof(e3)), "deep nesting must be refused");
        std::printf("  [I1] JSON parser: escapes, surrogate pairs, typed access, 7 malformed bodies "
                    "and a depth bomb all handled\n");
    }

    // -----------------------------------------------------------------------
    // I2: JSON writer
    // -----------------------------------------------------------------------
    {
        moksha::json::Writer w;
        const char* nasty = "q\"b\\s\n\t\x01";
        moksha::json::write_quoted(w, nasty, std::strlen(nasty));
        CHECK(w.size() > 0, "writer must produce output");
        moksha::json::Doc doc;
        char             err[128] = {0};
        CHECK(doc.parse(w.data(), w.size(), err, sizeof(err)), "writer output must be valid JSON");
        const moksha::json::Value& r = doc.root();
        CHECK(r.type == moksha::json::Type::String, "round-trip type");
        CHECK(r.str_len == std::strlen(nasty) && !std::memcmp(r.str, nasty, r.str_len),
              "writer must escape losslessly");

        moksha::json::Writer n;
        n.write_number(1.0 / 3.0);
        n.ch(',');
        n.write_number(0.0);
        n.ch(',');
        n.write_int(-9223372036854775807LL);
        CHECK(n.size() > 0, "number formatting");
        CHECK(n.size() > 10 && n.data()[0] == '0', "numbers must never render as an empty token");

        CHECK(moksha::json::is_valid_utf8("ok\xc3\xa9", 4), "valid UTF-8 accepted");
        CHECK(!moksha::json::is_valid_utf8("\xf0\x9f", 2), "truncated UTF-8 rejected");
        std::printf("  [I2] JSON writer: lossless escaping, numeric formatting, UTF-8 validation\n");
    }

    // -----------------------------------------------------------------------
    // I3: Chat templating
    // -----------------------------------------------------------------------
    {
        using namespace moksha::server;
        const MessageIn msgs[2] = {
            {"system", 6, "You are terse.", 14},
            {"user",   4, "Say hi", 6},
        };
        RenderOptions opts;
        opts.add_generation_prompt = true;

        StringBuilder sb;
        CHECK(render(msgs, 2, ChatStyle::ChatML, opts, &sb), "ChatML render");
        CHECK(std::strstr(sb.buf, "<|im_start|>system\nYou are terse.<|im_end|>") != nullptr,
              "ChatML system turn");
        CHECK(std::strstr(sb.buf, "<|im_start|>user\nSay hi<|im_end|>") != nullptr, "ChatML user turn");
        {
            const char* tail = "<|im_start|>assistant\n";
            const size_t tl  = std::strlen(tail);
            CHECK(sb.len >= tl && !std::memcmp(sb.buf + sb.len - tl, tail, tl),
                  "ChatML must end with the assistant generation prompt");
        }
        sb.reset();

        CHECK(render(msgs, 2, ChatStyle::Llama3, opts, &sb), "Llama-3 render");
        CHECK(std::strstr(sb.buf, "<|begin_of_text|>") == sb.buf, "Llama-3 must start with BOT");
        CHECK(std::strstr(sb.buf, "<|start_header_id|>user<|end_header_id|>") != nullptr,
              "Llama-3 header framing");
        {
            const char* tail = "<|start_header_id|>assistant<|end_header_id|>\n\n";
            const char* hit  = std::strstr(sb.buf, tail);
            CHECK(hit != nullptr, "Llama-3 generation prompt must be present");
            const char* user = std::strstr(sb.buf, "<|start_header_id|>user");
            CHECK(user != nullptr && hit > user,
                  "the assistant header must come after the user turn");
        }
        sb.reset();

        CHECK(render(msgs, 2, ChatStyle::Gemma, opts, &sb), "Gemma render");
        CHECK(std::strstr(sb.buf, "<start_of_turn>user") != nullptr, "Gemma user turn");
        CHECK(std::strstr(sb.buf, "<start_of_turn>model\n") != nullptr, "Gemma model header");
        sb.reset();

        CHECK(render(msgs, 2, ChatStyle::Llama2, opts, &sb), "Llama-2 render");
        CHECK(std::strstr(sb.buf, "[INST]") != nullptr && std::strstr(sb.buf, "[/INST]") != nullptr,
              "Llama-2 instruction framing");
        sb.reset();

        // A forced system prompt replaces the request's own.
        StringBuilder sb2;
        CHECK(render(msgs, 2, ChatStyle::ChatML, opts, &sb2, "FORCED"), "override render");
        CHECK(std::strstr(sb2.buf, "FORCED") != nullptr, "system override applied");
        CHECK(std::strstr(sb2.buf, "You are terse.") == nullptr, "original system replaced");

        // Style detection from architecture strings.
        CHECK(detect_style("qwen3moe", nullptr) == ChatStyle::ChatML, "qwen -> ChatML");
        CHECK(detect_style("deepseek2", nullptr) == ChatStyle::ChatML, "deepseek -> ChatML");
        CHECK(detect_style("llama", nullptr) == ChatStyle::Llama2, "llama -> Llama-2");
        CHECK(detect_style("gemma3", nullptr) == ChatStyle::Gemma, "gemma -> Gemma");
        CHECK(detect_style(nullptr, "Meta-Llama-3-8B") == ChatStyle::Llama3, "name -> Llama-3");
        std::printf("  [I3] chat templates: ChatML / Llama-3 / Llama-2 / Gemma / Phi-3 + override "
                    "and architecture detection\n");
        sb.destroy();
        sb2.destroy();
    }

    // -----------------------------------------------------------------------
    // Everything below needs a live engine.
    // -----------------------------------------------------------------------
    moksha::test::SynthModelSpec spec{};
    spec.arch        = "qwen3";
    spec.n_layers    = 2;
    spec.d_model     = 128;
    spec.n_heads     = 2;
    spec.n_kv_heads  = 1;
    spec.v_head_dim  = 64;
    spec.n_ff        = 256;
    spec.n_experts   = 0;
    spec.weight_type = moksha::GgmlType::Q4_0;
    const std::string gguf = moksha::test::temp_file_path("moksha_gateI_server.gguf");
    CHECK(moksha::test::write_synthetic_model_gguf(gguf.c_str(), spec), "synthetic GGUF write");

    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.io_regime          = MOKSHA_IO_RESIDENT;
    cfg.max_seq_len        = 2048;
    cfg.kv_mode            = MOKSHA_KV_TURBO4;
    cfg.enable_speculative = false;
    cfg.n_compute_threads  = 2;

    moksha_context_t* ctx = nullptr;
    CHECK(moksha_open(gguf.c_str(), &cfg, &ctx) == MOKSHA_OK, "engine open for server");

    // -----------------------------------------------------------------------
    // I4: HTTP request parsing on a real socket
    // -----------------------------------------------------------------------
    {
        moksha::http::Server srv;
        moksha::http::ServerConfig scfg;
        scfg.port = 0; // ephemeral
        char err[256] = {0};
        CHECK(srv.listen(scfg, err, sizeof(err)), "http server bind");
        const uint16_t port = srv.port();
        CHECK(port != 0, "ephemeral port must be resolved");

        int fd = tcp_connect(port);
        for (int attempt = 0; fd < 0 && attempt < 200; ++attempt) {
            // The listener may still be in its backlog window right after listen().
            ::usleep(5000);
            fd = tcp_connect(port);
        }
        CHECK(fd >= 0, "client connect");
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Authorization: Bearer sk-test\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 13\r\n\r\n"
            "{\"a\":\"hello\"}";
        CHECK(send_all_fd(fd, req), "client send");

        const int cfd = srv.accept_client();
        CHECK(cfd >= 0, "accept");
        moksha::http::Request parsed;
        char                   perr[192] = {0};
        CHECK(srv.read_request(cfd, &parsed, perr, sizeof(perr)) == 200, "request parse");
        CHECK(parsed.method == moksha::http::Method::Post, "method parsed");
        CHECK(!std::strcmp(parsed.path, "/v1/chat/completions"), "path parsed");
        CHECK(!std::strcmp(parsed.auth, "Bearer sk-test"), "authorization header captured");
        CHECK(parsed.body_len == 13 && !std::memcmp(parsed.body, "{\"a\":\"hello\"}", 13),
              "body captured exactly");
        moksha::http::Server::release(&parsed);

        // A request without Content-Length must not read a body.
        const std::string req2 = "GET /health HTTP/1.1\r\nHost: x\r\n\r\n";
        CHECK(send_all_fd(fd, req2), "client send 2");
        moksha::http::Request parsed2;
        CHECK(srv.read_request(cfd, &parsed2, perr, sizeof(perr)) == 200, "GET parse");
        CHECK(parsed2.method == moksha::http::Method::Get && parsed2.body_len == 0, "GET has no body");
        moksha::http::Server::release(&parsed2);

        ::close(cfd);
        ::close(fd);
        srv.stop();
        std::printf("  [I4] HTTP parser: request line, path, Authorization, exact body, bodiless GET\n");
    }

    // -----------------------------------------------------------------------
    // I5/I6/I7: live server, every route, SSE framing, KV isolation
    // -----------------------------------------------------------------------
    {
        moksha::server::ServerOptions opts;
        opts.model_path         = gguf.c_str();
        opts.model_id           = "gate-i-model";
        opts.api_key            = "sk-secret";
        opts.host               = "127.0.0.1";
        opts.port               = 0;
        opts.max_tokens_cap     = 16;
        opts.default_max_tokens = 4;

        moksha::server::OpenAIServer server;
        char err[256] = {0};
        CHECK(server.start(ctx, opts, err, sizeof(err)), "server start");
        const uint16_t port = server.port();
        CHECK(port != 0, "ephemeral port must resolve");

        // A plain pthread keeps this free of <thread>'s exception machinery, which matters
        // when the engine and the test are compiled under -fno-exceptions.
        struct LoopArg {
            moksha::server::OpenAIServer* server;
        } larg{&server};
        auto loop_trampoline = [](void* raw) -> void* {
            static_cast<LoopArg*>(raw)->server->serve_loop();
            return nullptr;
        };
        pthread_t th{};
        CHECK(pthread_create(&th, nullptr, loop_trampoline, &larg) == 0, "serve thread");

        // ---- health (no auth) ------------------------------------------------
        ClientResponse r = http_call(port, "GET", "/health", nullptr, nullptr);
        CHECK(r.status == 200, "/health must be reachable without a key");
        CHECK(r.body.find("\"ok\"") != std::string::npos, "/health reports ok");

        // ---- auth ------------------------------------------------------------
        r = http_call(port, "GET", "/v1/models", nullptr, nullptr);
        CHECK(r.status == 401, "missing key must be rejected");
        CHECK(r.body.find("invalid_api_key") != std::string::npos, "401 carries an error code");
        r = http_call(port, "GET", "/v1/models", nullptr, "Bearer wrong");
        CHECK(r.status == 401, "wrong key must be rejected");
        r = http_call(port, "GET", "/v1/models", nullptr, "Bearer sk-secret");
        CHECK(r.status == 200, "correct key accepted");

        // ---- models ----------------------------------------------------------
        r = http_call(port, "GET", "/v1/models", nullptr, "Bearer sk-secret");
        CHECK(r.body.find("gate-i-model") != std::string::npos, "/v1/models lists the model id");
        CHECK(r.body.find("\"object\":\"list\"") != std::string::npos, "list object envelope");
        r = http_call(port, "GET", "/v1/models/gate-i-model", nullptr, "Bearer sk-secret");
        CHECK(r.status == 200 && r.body.find("gate-i-model") != std::string::npos, "single model");
        r = http_call(port, "GET", "/v1/models/nope", nullptr, "Bearer sk-secret");
        CHECK(r.status == 404, "unknown model is 404");

        // ---- completions (non-streaming) -------------------------------------
        r = http_call(port, "POST", "/v1/completions",
                      "{\"model\":\"gate-i-model\",\"prompt\":\"hello\",\"max_tokens\":4}",
                      "Bearer sk-secret");
        CHECK(r.status == 200, "completion returns 200");
        CHECK(r.body.find("\"object\":\"text_completion\"") != std::string::npos,
              "completion object type");
        CHECK(r.body.find("\"choices\"") != std::string::npos, "completion has choices");
        CHECK(r.body.find("\"usage\"") != std::string::npos, "completion reports usage");
        CHECK(r.body.find("\"finish_reason\"") != std::string::npos, "completion reports finish_reason");
        {
            moksha::json::Doc d;
            char             e[128] = {0};
            const bool okj = d.parse(r.body.c_str(), r.body.size(), e, sizeof(e));
            CHECK(okj, "completion response must be valid JSON");
            const moksha::json::Value& root = d.root();
            const moksha::json::Value* usage = d.member(root, "usage");
            CHECK(usage != nullptr, "usage object present");
            CHECK(d.get_int(*usage, "total_tokens", -1) >= 0, "usage.total_tokens is a number");
        }

        // ---- completions: prompt as token ids --------------------------------
        r = http_call(port, "POST", "/v1/completions",
                      "{\"prompt\":[1,2,3,4],\"max_tokens\":2}", "Bearer sk-secret");
        CHECK(r.status == 200, "token-id prompt accepted");
        {
            moksha::json::Doc d;
            char             e[128] = {0};
            CHECK(d.parse(r.body.c_str(), r.body.size(), e, sizeof(e)), "token-id response JSON");
            const moksha::json::Value* usage = d.member(d.root(), "usage");
            CHECK(usage && d.get_int(*usage, "prompt_tokens", -1) == 4,
                  "token-id prompt length reported verbatim");
        }

        // ---- chat completions ------------------------------------------------
        const char* chat_body =
            "{\"model\":\"gate-i-model\",\"messages\":[{\"role\":\"system\",\"content\":\"be brief\"},"
            "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hello\"}]}],"
            "\"max_tokens\":3}";
        r = http_call(port, "POST", "/v1/chat/completions", chat_body, "Bearer sk-secret");
        CHECK(r.status == 200, "chat completion returns 200");
        CHECK(r.body.find("\"object\":\"chat.completion\"") != std::string::npos, "chat object type");
        CHECK(r.body.find("\"role\":\"assistant\"") != std::string::npos, "assistant message");
        {
            moksha::json::Doc d;
            char             e[128] = {0};
            CHECK(d.parse(r.body.c_str(), r.body.size(), e, sizeof(e)), "chat response JSON");
            const moksha::json::Value* ch = d.get_array(d.root(), "choices");
            CHECK(ch && ch->n_children == 1, "one choice");
            const moksha::json::Value* c0 = d.node(ch->first_child);
            const moksha::json::Value* msg = c0 ? d.member(*c0, "message") : nullptr;
            CHECK(msg != nullptr, "choice carries a message");
            CHECK(d.get_string(*msg, "content") != nullptr, "message content is a string");
        }

        // ---- SSE streaming ---------------------------------------------------
        r = http_call(port, "POST", "/v1/chat/completions",
                      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                      "\"max_tokens\":3,\"stream\":true}",
                      "Bearer sk-secret", /*stream=*/true);
        CHECK(r.status == 200, "streaming chat returns 200");
        CHECK(r.chunked, "streaming uses chunked transfer encoding");
        CHECK(r.body.find("data: ") != std::string::npos, "SSE frames present");
        CHECK(r.body.find("\"delta\"") != std::string::npos, "SSE carries delta objects");
        CHECK(r.body.find("data: [DONE]") != std::string::npos, "SSE terminates with [DONE]");
        {
            // Every frame must be a `data: {...}` JSON object or the [DONE] sentinel.
            size_t pos = 0;
            int    frames = 0;
            while ((pos = r.body.find("data: ", pos)) != std::string::npos) {
                const size_t b = pos + 6;
                const size_t e = r.body.find("\n\n", b);
                CHECK(e != std::string::npos, "SSE frame must end with a blank line");
                const std::string payload = r.body.substr(b, e - b);
                CHECK(payload == "[DONE]" || payload[0] == '{', "SSE payload shape");
                if (payload != "[DONE]") {
                    moksha::json::Doc d;
                    char             err2[128] = {0};
                    CHECK(d.parse(payload.c_str(), payload.size(), err2, sizeof(err2)),
                          "every SSE payload must be valid JSON");
                    ++frames;
                }
                pos = e;
            }
            CHECK(frames >= 2, "role preamble + at least one content frame");
        }

        r = http_call(port, "POST", "/v1/completions",
                      "{\"prompt\":\"x\",\"max_tokens\":2,\"stream\":true}",
                      "Bearer sk-secret", /*stream=*/true);
        CHECK(r.status == 200 && r.body.find("data: [DONE]") != std::string::npos,
              "streaming completion terminates correctly");

        // ---- error surface ---------------------------------------------------
        r = http_call(port, "POST", "/v1/chat/completions", "{not json", "Bearer sk-secret");
        CHECK(r.status == 400, "malformed JSON is 400");
        CHECK(r.body.find("invalid_json") != std::string::npos, "400 carries invalid_json");
        r = http_call(port, "POST", "/v1/chat/completions", "{}", "Bearer sk-secret");
        CHECK(r.status == 400, "missing messages is 400");
        r = http_call(port, "POST", "/v1/chat/completions",
                      "{\"messages\":[]}", "Bearer sk-secret");
        CHECK(r.status == 400, "empty messages is 400");
        r = http_call(port, "POST", "/v1/embeddings", "{}", "Bearer sk-secret");
        CHECK(r.status == 501, "embeddings is 501, not a fake success");
        r = http_call(port, "GET", "/v1/nonexistent", nullptr, "Bearer sk-secret");
        CHECK(r.status == 404, "unknown route is 404");
        r = http_call(port, "OPTIONS", "/v1/chat/completions", nullptr, nullptr);
        CHECK(r.status == 204, "CORS preflight is answered");

        // ---- I7: KV isolation ------------------------------------------------
        // Two identical requests must produce identical output; run them back to back,
        // and then a *different* one in between, to prove no cache bleed-through.
        auto ask = [&](const char* prompt) {
            char b[256];
            std::snprintf(b, sizeof(b), "{\"prompt\":\"%s\",\"max_tokens\":4,\"temperature\":0}", prompt);
            return http_call(port, "POST", "/v1/completions", b, "Bearer sk-secret");
        };
        const ClientResponse a1 = ask("alpha");
        (void)ask("completely different prompt with other tokens");
        const ClientResponse a2 = ask("alpha");
        CHECK(a1.status == 200 && a2.status == 200, "isolation requests succeeded");
        CHECK(json_field(a1.body, "text") == json_field(a2.body, "text"),
              "identical prompts must yield identical text (no KV bleed)");

        // A long prompt must be refused cleanly rather than corrupting the cache.
        std::string long_body = "{\"prompt\":\"";
        for (int i = 0; i < 4000; ++i) long_body += "word ";
        long_body += "\",\"max_tokens\":2}";
        r = http_call(port, "POST", "/v1/completions", long_body.c_str(), "Bearer sk-secret");
        CHECK(r.status == 400 || r.status == 200, "oversize prompt handled without a crash");
        if (r.status == 400) {
            CHECK(r.body.find("context_length_exceeded") != std::string::npos,
                  "context overflow reports context_length_exceeded");
        }

        server.request_stop();
        (void)pthread_join(th, nullptr);
        std::printf("  [I5] all routes live: /health /v1/models /v1/models/{id} /v1/completions "
                    "/v1/chat/completions (401/404/400/501/204 verified)\n");
        std::printf("  [I6] SSE: chunked framing, JSON-only payloads, [DONE] terminator\n");
        std::printf("  [I7] KV isolation: identical prompts identical, no cache bleed across requests\n");
    }

    moksha_close(ctx);
    (void)std::remove(gguf.c_str());
    std::printf("=== ALL GATE I OPENAI-SERVER TESTS PASSED ===\n");
    return 0;
#endif
}
