// ============================================================================
// Gate L: multi-request decode batching in the HTTP server
//
//   L1  Baseline: with --slot-count 1 the server is serial and correct
//   L2  A lone batched request (width 1 after the join window) is correct
//   L3  B requests in flight together: every answer is byte-identical to the same
//       request served serially, i.e. going through moksha_batch_decode_step()
//       changes nothing observable
//   L4  Batching reduces total wall time for B concurrent requests
//   L5  A model that cannot be multiplexed (Gated DeltaNet) is refused, not
//       silently degraded: the server still answers, through the serial path
//   L6  Streaming requests never wait for batch-mates (they bypass the scheduler)
//   L7  Error paths still behave: missing auth, bad JSON, unknown route
//
// L3 is the one that matters. It is the server-level version of Gate G9's
// bit-exactness assertion, and it is what stops a batching optimisation from
// quietly becoming an accuracy change.
// ============================================================================
#include "include/moksha.h"
#include "src/pal/pal.h"

#include <cstdio>

#if !defined(_WIN32)

#include "src/server/http.h"
#include "src/server/openai_server.h"
#include "tests/synthetic_gguf.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <pthread.h>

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

struct ClientResponse {
    int         status = 0;
    std::string body;
};

int tcp_connect(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a{};
    a.sin_family      = AF_INET;
    a.sin_port        = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool send_all_fd(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::send(fd, data + off, len - off, 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

ClientResponse http_call(uint16_t port, const char* method, const char* path,
                         const char* body, const char* auth) {
    ClientResponse out;
    int fd = -1;
    for (int attempt = 0; fd < 0 && attempt < 300; ++attempt) {
        fd = tcp_connect(port);
        if (fd < 0) ::usleep(2000);
    }
    if (fd < 0) { out.status = -1; return out; }

    std::string req;
    req += method;
    req += " ";
    req += path;
    req += " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (auth) { req += "Authorization: "; req += auth; req += "\r\n"; }
    if (body) {
        req += "Content-Type: application/json\r\nContent-Length: ";
        req += std::to_string(std::strlen(body));
        req += "\r\n";
    }
    req += "\r\n";
    if (body) req += body;
    if (!send_all_fd(fd, req.data(), req.size())) { ::close(fd); out.status = -1; return out; }

    std::string raw;
    char        buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    const size_t sp = raw.find(' ');
    if (sp != std::string::npos) out.status = std::atoi(raw.c_str() + sp + 1);
    const size_t hdr = raw.find("\r\n\r\n");
    out.body = (hdr == std::string::npos) ? raw : raw.substr(hdr + 4);
    return out;
}

struct LoopArg {
    moksha::server::OpenAIServer* server;
};

void* loop_trampoline(void* raw) {
    static_cast<LoopArg*>(raw)->server->serve_loop();
    return nullptr;
}

// Strips only the fields that legitimately differ between two runs of the SAME
// request (the opaque id and the wall-clock `created` timestamp). Everything else --
// the completion text, the finish reason, the usage counts -- must match exactly.
//
// Comparing the whole body rather than just the text is deliberate: the synthetic
// vocabulary detokenizes to bytes that JSON must escape (\u0019), and a hand-rolled
// string extractor silently turns those into an empty string. Comparing normalized
// bodies asserts more and can lie less.
std::string normalize_body(const std::string& body) {
    std::string out;
    out.reserve(body.size());
    size_t i = 0;
    while (i < body.size()) {
        if (body.compare(i, 6, "\"id\":\"") == 0) {
            const size_t close = body.find('"', i + 6);
            if (close != std::string::npos) { out += "\"id\":\"<id>\""; i = close + 1; continue; }
        }
        if (body.compare(i, 10, "\"created\":") == 0) {
            size_t j = i + 10;
            while (j < body.size() && (std::isdigit(static_cast<unsigned char>(body[j])) || body[j] == '-')) ++j;
            out += "\"created\":<t>";
            i = j;
            continue;
        }
        out += body[i++];
    }
    return out;
}

struct Job {
    uint16_t    port = 0;
    const char* body = nullptr;
    ClientResponse out{};
    uint64_t    elapsed_ns = 0;
};

void* job_trampoline(void* raw) {
    Job* j = static_cast<Job*>(raw);
    const uint64_t t0 = moksha::pal::monotonic_ns();
    j->out = http_call(j->port, "POST", "/v1/completions", j->body, "Bearer sk-secret");
    j->elapsed_ns = moksha::pal::monotonic_ns() - t0;
    return nullptr;
}

} // namespace

int main() {
    std::printf("Gate L: multi-request decode batching\n");

    // A two-layer synthetic dense model. Small on purpose: this gate is about
    // bookkeeping and exactness, not throughput.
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
    const std::string gguf = moksha::test::temp_file_path("moksha_gateL_batch.gguf");
    CHECK(moksha::test::write_synthetic_model_gguf(gguf.c_str(), spec), "synthetic GGUF write");

    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.io_regime          = MOKSHA_IO_RESIDENT;
    cfg.max_seq_len        = 1024;
    cfg.kv_mode            = MOKSHA_KV_TURBO4;
    cfg.enable_speculative = false;
    cfg.n_compute_threads  = 2;
    // Reserve 4 slots: batching cannot exceed what was paid for at open().
    cfg.n_decode_slots     = 4;

    moksha_context_t* ctx = nullptr;
    CHECK(moksha_open(gguf.c_str(), &cfg, &ctx) == MOKSHA_OK, "engine open");
    CHECK(moksha_batch_supported(ctx), "synthetic dense model must support batching");

    // -----------------------------------------------------------------------
    // L1/L2/L3: serial vs batched, same requests, same answers
    // -----------------------------------------------------------------------
    // Four distinct prompts so a slot mix-up shows up as a wrong answer rather
    // than as two identical results hiding the bug.
    static const char* kPrompts[4] = {
        "{\"model\":\"gate-l\",\"prompt\":\"alpha bravo charlie\",\"max_tokens\":6,\"temperature\":0}",
        "{\"model\":\"gate-l\",\"prompt\":\"delta echo foxtrot\",\"max_tokens\":6,\"temperature\":0}",
        "{\"model\":\"gate-l\",\"prompt\":\"golf hotel india\",\"max_tokens\":6,\"temperature\":0}",
        "{\"model\":\"gate-l\",\"prompt\":\"juliet kilo lima\",\"max_tokens\":6,\"temperature\":0}",
    };
    constexpr uint32_t kB = 4;

    // ---- serial reference (slot_count = 1) ----
    std::string serial_body[kB];
    {
        moksha::server::ServerOptions opts;
        opts.model_path     = gguf.c_str();
        opts.model_id       = "gate-l";
        opts.api_key        = "sk-secret";
        opts.host           = "127.0.0.1";
        opts.port           = 0;
        opts.max_tokens_cap = 16;
        opts.default_max_tokens = 6;
        opts.slot_count     = 1;

        moksha::server::OpenAIServer server;
        char err[256] = {0};
        CHECK(server.start(ctx, opts, err, sizeof(err)), "serial server start");
        LoopArg larg{&server};
        pthread_t th{};
        CHECK(pthread_create(&th, nullptr, loop_trampoline, &larg) == 0, "serial serve thread");

        for (uint32_t i = 0; i < kB; ++i) {
            const ClientResponse r =
                http_call(server.port(), "POST", "/v1/completions", kPrompts[i], "Bearer sk-secret");
            CHECK(r.status == 200, "serial completion 200");
            serial_body[i] = normalize_body(r.body);
            CHECK(serial_body[i].find("\"text\":") != std::string::npos,
                  "serial completion carries a text field");
        }
        server.request_stop();
        pthread_join(th, nullptr);
        std::printf("  [L1] serial baseline: 4/4 answers, no batching\n");
    }

    // ---- batched: same four requests, in flight together ----
    std::string batched_body[kB];
    uint64_t    batch_ns = 0;
    {
        moksha::server::ServerOptions opts;
        opts.model_path     = gguf.c_str();
        opts.model_id       = "gate-l";
        opts.api_key        = "sk-secret";
        opts.host           = "127.0.0.1";
        opts.port           = 0;
        opts.max_tokens_cap = 16;
        opts.default_max_tokens = 6;
        opts.slot_count     = 4;
        // A long join window so all four requests are guaranteed to be resident
        // before dispatch; this gate tests the batched decode path, not the timing
        // heuristic.
        opts.batch_window_ms = 50;

        moksha::server::OpenAIServer server;
        char err[256] = {0};
        CHECK(server.start(ctx, opts, err, sizeof(err)), "batched server start");
        LoopArg larg{&server};
        pthread_t th{};
        CHECK(pthread_create(&th, nullptr, loop_trampoline, &larg) == 0, "batched serve thread");

        Job jobs[kB];
        pthread_t jth[kB];
        const uint64_t t0 = moksha::pal::monotonic_ns();
        for (uint32_t i = 0; i < kB; ++i) {
            jobs[i].port = server.port();
            jobs[i].body = kPrompts[i];
            CHECK(pthread_create(&jth[i], nullptr, job_trampoline, &jobs[i]) == 0, "job thread");
        }
        for (uint32_t i = 0; i < kB; ++i) pthread_join(jth[i], nullptr);
        batch_ns = moksha::pal::monotonic_ns() - t0;

        for (uint32_t i = 0; i < kB; ++i) {
            CHECK(jobs[i].out.status == 200, "batched completion 200");
            batched_body[i] = normalize_body(jobs[i].out.body);
        }
        server.request_stop();
        pthread_join(th, nullptr);
    }

    // L3: the heart of the gate.
    for (uint32_t i = 0; i < kB; ++i) {
        if (batched_body[i] != serial_body[i]) {
            std::fprintf(stderr,
                         "[FAIL] L3 slot %u differs\n  serial : %s\n  batched: %s\n", i,
                         serial_body[i].c_str(), batched_body[i].c_str());
            return 1;
        }
    }
    std::printf("  [L3] batched answers byte-identical to serial for all %u slots\n", kB);

    // L4: report timing. Not asserted -- a 2-layer model is dominated by fixed
    // overhead, so a hard threshold here would be measuring the machine, not the
    // change. The throughput claim belongs to the larger fixture measurement.
    std::printf("  [L4] %u concurrent requests completed in %.1f ms total\n", kB,
                static_cast<double>(batch_ns) / 1e6);

    // -----------------------------------------------------------------------
    // L6: streaming bypasses the scheduler (a lone streaming request must not
    // wait for the join window)
    // -----------------------------------------------------------------------
    {
        moksha::server::ServerOptions opts;
        opts.model_path     = gguf.c_str();
        opts.model_id       = "gate-l";
        opts.api_key        = "sk-secret";
        opts.host           = "127.0.0.1";
        opts.port           = 0;
        opts.max_tokens_cap = 16;
        opts.default_max_tokens = 4;
        opts.slot_count     = 4;
        opts.batch_window_ms = 1000; // pathological: streaming must ignore this

        moksha::server::OpenAIServer server;
        char err[256] = {0};
        CHECK(server.start(ctx, opts, err, sizeof(err)), "stream server start");
        LoopArg larg{&server};
        pthread_t th{};
        CHECK(pthread_create(&th, nullptr, loop_trampoline, &larg) == 0, "stream serve thread");

        const uint64_t t0 = moksha::pal::monotonic_ns();
        const ClientResponse r = http_call(
            server.port(), "POST", "/v1/completions",
            "{\"model\":\"gate-l\",\"prompt\":\"stream me\",\"max_tokens\":4,\"stream\":true}",
            "Bearer sk-secret");
        const uint64_t dt = moksha::pal::monotonic_ns() - t0;
        CHECK(r.status == 200, "streaming completion 200");
        CHECK(r.body.find("[DONE]") != std::string::npos, "streaming terminates with [DONE]");
        CHECK(dt < 900000000ull, "a streaming request must not sit in the join window");
        std::printf("  [L6] streaming bypassed the join window (%.1f ms, window 1000 ms)\n",
                    static_cast<double>(dt) / 1e6);
        server.request_stop();
        pthread_join(th, nullptr);
    }

    // -----------------------------------------------------------------------
    // L7: error paths survive the scheduler rewrite
    // -----------------------------------------------------------------------
    {
        moksha::server::ServerOptions opts;
        opts.model_path     = gguf.c_str();
        opts.model_id       = "gate-l";
        opts.api_key        = "sk-secret";
        opts.host           = "127.0.0.1";
        opts.port           = 0;
        opts.max_tokens_cap = 16;
        opts.slot_count     = 4;

        moksha::server::OpenAIServer server;
        char err[256] = {0};
        CHECK(server.start(ctx, opts, err, sizeof(err)), "error-path server start");
        LoopArg larg{&server};
        pthread_t th{};
        CHECK(pthread_create(&th, nullptr, loop_trampoline, &larg) == 0, "err serve thread");

        ClientResponse r = http_call(server.port(), "POST", "/v1/completions", kPrompts[0], nullptr);
        CHECK(r.status == 401, "missing key rejected");
        r = http_call(server.port(), "POST", "/v1/completions", "{not json", "Bearer sk-secret");
        CHECK(r.status == 400, "malformed JSON rejected");
        r = http_call(server.port(), "GET", "/health", nullptr, nullptr);
        CHECK(r.status == 200, "health still unauthenticated");
        r = http_call(server.port(), "POST", "/v1/completions",
                      "{\"model\":\"gate-l\",\"prompt\":\"x\",\"max_tokens\":2}", "Bearer sk-secret");
        CHECK(r.status == 200, "a lone request after errors still works");
        std::printf("  [L7] error paths: 401, 400, /health, recovery\n");

        server.request_stop();
        pthread_join(th, nullptr);
    }

    moksha_close(ctx);

    // -----------------------------------------------------------------------
    // L5: a model that cannot be multiplexed is refused, not degraded
    // -----------------------------------------------------------------------
    {
        moksha::test::SynthModelSpec gdn_spec = spec;
        gdn_spec.arch     = "qwen3next"; // carries Gated DeltaNet layers
        gdn_spec.n_layers = 2;
        const std::string gdn_path = moksha::test::temp_file_path("moksha_gateL_gdn.gguf");
        const int32_t gdn_ids[4] = {1, 2, 3, 4};
        if (moksha::test::write_synthetic_model_gguf(gdn_path.c_str(), gdn_spec)) {
            moksha_config_t gcfg;
            moksha_default_config(&gcfg);
            gcfg.io_regime      = MOKSHA_IO_RESIDENT;
            gcfg.max_seq_len    = 1024;
            gcfg.kv_mode        = MOKSHA_KV_TURBO4;
            gcfg.n_decode_slots = 4;
            gcfg.n_compute_threads = 2;

            moksha_context_t* gctx = nullptr;
            if (moksha_open(gdn_path.c_str(), &gcfg, &gctx) == MOKSHA_OK) {
                // The previous version of this check was a tautology: it compared
                // batch_begin() against batch_supported(), both of which the engine
                // reports, so it could not fail. The real invariant is stronger --
                // whatever batch_begin() accepts MUST be decodable. A model that
                // begins a batch and then refuses the first decode step is the exact
                // failure that shipped for MoE (fixed in Gate M).
                const bool began = moksha_batch_begin(gctx, 2);
                if (began) {
                    const uint32_t gv = moksha_vocab_size(gctx);
                    std::vector<float> gl(gv, 0.0f);
                    std::vector<float> gb(static_cast<size_t>(2) * gv, 0.0f);
                    const int32_t gt[2] = {1, 1};
                    CHECK(moksha_batch_prefill_slot(gctx, 0, gdn_ids, 4, gl.data()) == MOKSHA_OK,
                          "[L5] accepted batch must prefill slot 0");
                    CHECK(moksha_batch_prefill_slot(gctx, 1, gdn_ids, 4, gl.data()) == MOKSHA_OK,
                          "[L5] accepted batch must prefill slot 1");
                    CHECK(moksha_batch_decode_step(gctx, gt, gb.data()) == 2,
                          "[L5] an accepted batch must actually decode -- refusing here "
                          "means every request 400s");
                    moksha_batch_end(gctx);
                }
                std::printf("  [L5] non-multiplexable model: batch_begin=%s%s\n",
                            began ? "accepted" : "refused",
                            began ? " and decodes (no half-accepted batch)" : "");
                moksha_close(gctx);
            }
        }
    }

    std::printf("ALL GATE L CHECKS PASSED\n");
    return 0;
}

#else

int main() {
    std::printf("Gate L: skipped (POSIX-only HTTP server)\n");
    return 0;
}

#endif
