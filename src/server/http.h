#ifndef MOKSHA_SERVER_HTTP_H
#define MOKSHA_SERVER_HTTP_H

// ============================================================================
// Zero-dependency HTTP/1.1 server primitives (Linux / Android sockets).
//
// Scope is deliberate: what an OpenAI-compatible inference endpoint needs.
//   - one request per connection (`Connection: close`), no keep-alive state
//   - Content-Length bodies only (that is what every OpenAI SDK sends)
//   - `Expect: 100-continue` honored
//   - chunked responses for SSE streaming (no Content-Length needed)
//   - bearer-token authentication hook
// It is NOT a general-purpose web server: no TLS, no chunked *requests*, no
// multiplexing. Bind it to localhost or put a TLS terminator in front.
// ============================================================================

#include <cstddef>
#include <cstdint>

namespace moksha::http {

constexpr size_t kMaxRequestBytes = 32u * 1024u * 1024u; // JSON request body cap
constexpr size_t kMaxPathBytes    = 2048;
constexpr size_t kMaxTokenBytes   = 4096;

enum class Method : uint8_t { Get = 0, Post, Options, Other };

struct Request {
    Method      method      = Method::Other;
    char        path[kMaxPathBytes] = {0};
    char        auth[kMaxTokenBytes] = {0}; // raw Authorization header value
    const char* body        = nullptr;      // points into `owned`
    size_t      body_len    = 0;
    char*       owned       = nullptr;      // whole request buffer, freed by release()
    bool        keep_alive  = false;
    bool        head_only   = false;
};

class Connection;

// Blocking accept loop. `handler` is invoked once per accepted connection and must
// fully drive the response through `conn`. Returns only if `stop_flag` is set.
struct ServerConfig {
    const char* host       = "127.0.0.1";
    uint16_t    port       = 8080;
    int         backlog    = 64;
    int         recv_timeout_s = 120; // per-connection read timeout (slow-loris guard)
    bool        verbose    = false;
};

class Server {
public:
    Server() noexcept = default;
    ~Server() noexcept { stop(); }

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    // Returns false and fills `err` when the socket cannot be bound.
    bool listen(const ServerConfig& cfg, char* err, size_t err_cap) noexcept;
    void stop() noexcept;

    int  listen_fd() const noexcept { return listen_fd_; }
    uint16_t port() const noexcept { return bound_port_; }

    // Accepts one connection; returns a fd or -1 when stopped.
    int accept_client() noexcept;

    // Reads and parses one request from `fd`. Returns 200 on success, 400 on a
    // malformed request, or 0 when the peer closed / timed out.
    int  read_request(int fd, Request* out, char* err, size_t err_cap) noexcept;

    // Frees the buffer that read_request() attached to `req`. Always call it.
    static void release(Request* req) noexcept;

    static bool send_error(int fd, int status, const char* code, const char* message,
                           bool head_only = false) noexcept;

private:
    int      listen_fd_  = -1;
    uint16_t bound_port_ = 0;
    bool     listening_  = false;
};

// ---------------------------------------------------------------------------
// Response writer: handles headers, chunked SSE framing and JSON bodies.
// ---------------------------------------------------------------------------
class Response {
public:
    Response() noexcept = default;
    ~Response() noexcept;

    Response(const Response&) = delete;
    Response& operator=(const Response&) = delete;

    // status 200 with a JSON body of known length.
    bool send_json(int fd, int status, const char* body, size_t len) noexcept;

    // Begin a `Transfer-Encoding: chunked` stream. Each write_chunk() becomes one
    // HTTP chunk; call end_chunked() exactly once.
    bool begin_stream(int fd, const char* content_type = "text/event-stream") noexcept;
    bool write_chunk(const char* data, size_t len) noexcept;
    bool end_chunked() noexcept;

    int  fd() const noexcept { return fd_; }
    bool streaming() const noexcept { return streaming_; }

private:
    bool send_all(const char* data, size_t len) noexcept;

    int  fd_        = -1;
    bool streaming_ = false;
    bool failed_    = false;
};

// Canonical reason phrase for a status code (limited to the ones we emit).
const char* status_text(int status) noexcept;

} // namespace moksha::http

#endif // MOKSHA_SERVER_HTTP_H
