#include "src/server/http.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#error "src/server/http.cpp targets POSIX sockets (Linux / Android). Windows uses http_win32.cpp."
#endif

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

// MSG_NOSIGNAL is Linux/Android only; macOS/BSD use SO_NOSIGPIPE instead.
#if !defined(MSG_NOSIGNAL)
#define MOKSHA_HTTP_MSG_FLAGS 0
#else
#define MOKSHA_HTTP_MSG_FLAGS MSG_NOSIGNAL
#endif

namespace moksha::http {

namespace {

constexpr int kListenBacklog = 64;

bool set_socket_timeouts(int fd, int seconds) noexcept {
    if (seconds <= 0) return true;
    struct timeval tv{};
    tv.tv_sec  = seconds;
    tv.tv_usec = 0;
    if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0) return false;
    if (::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) return false;
    return true;
}

// Case-insensitive ASCII compare of `len` bytes.
bool ieq(const char* a, const char* b, size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        char ca = a[i], cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

bool starts_with_ci(const char* s, size_t s_len, const char* prefix, size_t p_len) noexcept {
    return s_len >= p_len && ieq(s, prefix, p_len);
}

const char* find_sub(const char* hay, size_t hay_len, const char* needle, size_t n_len) noexcept {
    if (n_len == 0 || hay_len < n_len) return nullptr;
    const char* last = hay + (hay_len - n_len);
    for (const char* p = hay; p <= last; ++p) {
        if (std::memcmp(p, needle, n_len) == 0) return p;
    }
    return nullptr;
}

// Trims ASCII whitespace from both ends of a [begin, end) run.
void trim(const char** begin, const char** end) noexcept {
    while (*begin < *end && (**begin == ' ' || **begin == '\t')) ++*begin;
    while (*end > *begin && ((*end)[-1] == ' ' || (*end)[-1] == '\t' || (*end)[-1] == '\r')) --*end;
}

} // namespace

const char* status_text(int status) noexcept {
    switch (status) {
        case 200: return "OK";
        case 201: return "Created";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "Unknown";
    }
}

// ============================================================================
// Server
// ============================================================================

bool Server::listen(const ServerConfig& cfg, char* err, size_t err_cap) noexcept {
    stop();
    if (err && err_cap) err[0] = '\0';

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        if (err && err_cap) std::snprintf(err, err_cap, "socket(): %s", std::strerror(errno));
        return false;
    }
    int yes = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(cfg.port);

    // "0.0.0.0" / empty / "*" binds every interface (needed for remote access and for
    // container preview proxies). A hostname other than those must be a dotted quad.
    if (!cfg.host || cfg.host[0] == '\0' || !std::strcmp(cfg.host, "*") ||
        !std::strcmp(cfg.host, "0.0.0.0")) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (!std::strcmp(cfg.host, "localhost")) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    } else if (::inet_pton(AF_INET, cfg.host, &addr.sin_addr) != 1) {
        std::snprintf(err, err_cap, "unsupported --host '%s' (use an IPv4 address, "
                                    "'localhost', or 0.0.0.0)", cfg.host);
        ::close(fd);
        return false;
    }

    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (err && err_cap) {
            std::snprintf(err, err_cap, "bind(%s:%u): %s", cfg.host ? cfg.host : "0.0.0.0",
                          static_cast<unsigned>(cfg.port), std::strerror(errno));
        }
        ::close(fd);
        return false;
    }
    if (::listen(fd, cfg.backlog > 0 ? cfg.backlog : kListenBacklog) != 0) {
        if (err && err_cap) std::snprintf(err, err_cap, "listen(): %s", std::strerror(errno));
        ::close(fd);
        return false;
    }

    // Recover the actual port when the caller asked for 0 (ephemeral).
    struct sockaddr_in bound{};
    socklen_t          blen = sizeof(bound);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound), &blen) == 0) {
        bound_port_ = ntohs(bound.sin_port);
    } else {
        bound_port_ = cfg.port;
    }

    listen_fd_ = fd;
    listening_ = true;
    return true;
}

void Server::stop() noexcept {
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    listening_ = false;
}

int Server::accept_client() noexcept {
    if (listen_fd_ < 0) return -1;
    struct sockaddr_in peer{};
    socklen_t          plen = sizeof(peer);
    const int          fd   = ::accept(listen_fd_, reinterpret_cast<struct sockaddr*>(&peer), &plen);
    if (fd < 0) return -1;
    int yes = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    (void)set_socket_timeouts(fd, 120);
    return fd;
}

int Server::read_request(int fd, Request* out, char* err, size_t err_cap) noexcept {
    if (!out) return 400;
    *out = Request{};
    if (err && err_cap) err[0] = '\0';

    // One request per connection: grow the buffer until the header terminator shows up.
    size_t cap  = 8192;
    size_t len  = 0;
    char*  buf  = static_cast<char*>(std::malloc(cap));
    if (!buf) {
        if (err && err_cap) std::snprintf(err, err_cap, "out of memory");
        return 500;
    }

    size_t header_end = 0; // offset just past "\r\n\r\n"
    for (;;) {
        if (len + 4096 + 1 > cap) {
            if (cap >= kMaxRequestBytes) {
                std::free(buf);
                std::snprintf(err, err_cap, "request headers exceed %zu bytes", kMaxRequestBytes);
                return 413;
            }
            const size_t ncap = cap * 2;
            char*        grown = static_cast<char*>(std::realloc(buf, ncap));
            if (!grown) {
                std::free(buf);
                std::snprintf(err, err_cap, "out of memory");
                return 500;
            }
            buf = grown;
            cap = ncap;
        }
        const ssize_t got = ::recv(fd, buf + len, cap - len - 1, 0);
        if (got < 0) {
            if (errno == EINTR) continue;
            std::free(buf);
            std::snprintf(err, err_cap, "recv(): %s", std::strerror(errno));
            return (errno == EAGAIN || errno == EWOULDBLOCK) ? 408 : 400;
        }
        if (got == 0) {
            std::free(buf);
            if (err && err_cap) std::snprintf(err, err_cap, "connection closed before headers");
            return 0;
        }
        len += static_cast<size_t>(got);
        buf[len] = '\0';
        const char* term = find_sub(buf, len, "\r\n\r\n", 4);
        if (term) {
            header_end = static_cast<size_t>(term - buf) + 4u;
            break;
        }
        if (find_sub(buf, len, "\n\n", 2)) {
            // Tolerate bare-LF clients (some proxies rewrite CRLF).
            const char* t2 = find_sub(buf, len, "\n\n", 2);
            header_end     = static_cast<size_t>(t2 - buf) + 2u;
            break;
        }
        if (len >= kMaxRequestBytes) {
            std::free(buf);
            std::snprintf(err, err_cap, "request headers exceed %zu bytes", kMaxRequestBytes);
            return 413;
        }
    }

    // ---- Request line -----------------------------------------------------
    const char* line_end = find_sub(buf, header_end, "\r\n", 2);
    if (!line_end) line_end = find_sub(buf, header_end, "\n", 1);
    if (!line_end) {
        std::free(buf);
        std::snprintf(err, err_cap, "malformed request line");
        return 400;
    }
    const char* sp1 = static_cast<const char*>(std::memchr(buf, ' ', static_cast<size_t>(line_end - buf)));
    if (!sp1) {
        std::free(buf);
        std::snprintf(err, err_cap, "malformed request line");
        return 400;
    }
    const size_t m_len = static_cast<size_t>(sp1 - buf);
    if (m_len == 3 && std::memcmp(buf, "GET", 3) == 0)         out->method = Method::Get;
    else if (m_len == 4 && std::memcmp(buf, "POST", 4) == 0)   out->method = Method::Post;
    else if (m_len == 7 && std::memcmp(buf, "OPTIONS", 7) == 0) out->method = Method::Options;
    else                                                        out->method = Method::Other;

    const char* path_b = sp1 + 1;
    const char* sp2    = static_cast<const char*>(std::memchr(path_b, ' ',
                           static_cast<size_t>(line_end - path_b)));
    const char* path_e = sp2 ? sp2 : line_end;
    size_t      plen   = static_cast<size_t>(path_e - path_b);
    if (plen == 0 || plen >= kMaxPathBytes) {
        std::free(buf);
        std::snprintf(err, err_cap, "bad request path");
        return 400;
    }
    // Strip a query string: the OpenAI routes never use one, but SDK probes might.
    const char* q = static_cast<const char*>(std::memchr(path_b, '?', plen));
    if (q) plen = static_cast<size_t>(q - path_b);
    std::memcpy(out->path, path_b, plen);
    out->path[plen] = '\0';

    // ---- Headers ----------------------------------------------------------
    size_t      content_length = 0;
    const char* cursor         = line_end;
    const char* const hdr_end  = buf + header_end;
    bool        chunked_body   = false;
    bool        expect_100     = false;

    while (cursor < hdr_end) {
        if (cursor[0] == '\n') { ++cursor; continue; }
        if (cursor[0] == '\r' && cursor + 1 < hdr_end && cursor[1] == '\n') { cursor += 2; continue; }
        const char* eol = find_sub(cursor, static_cast<size_t>(hdr_end - cursor), "\n", 1);
        if (!eol) break;
        const char* colon = static_cast<const char*>(std::memchr(cursor, ':', static_cast<size_t>(eol - cursor)));
        if (colon) {
            const char* vb = colon + 1;
            const char* ve = eol;
            trim(&vb, &ve);
            const size_t name_len = static_cast<size_t>(colon - cursor);
            const size_t val_len  = static_cast<size_t>(ve - vb);
            if (ieq(cursor, "Content-Length", name_len) && name_len == 14) {
                content_length = static_cast<size_t>(std::strtoull(vb, nullptr, 10));
            } else if (name_len == 17 && ieq(cursor, "Transfer-Encoding", name_len)) {
                chunked_body = (val_len >= 7 && starts_with_ci(vb, val_len, "chunked", 7));
            } else if (name_len == 13 && ieq(cursor, "Authorization", name_len)) {
                const size_t copy = (val_len < kMaxTokenBytes - 1) ? val_len : kMaxTokenBytes - 1;
                std::memcpy(out->auth, vb, copy);
                out->auth[copy] = '\0';
            } else if (name_len == 10 && ieq(cursor, "Connection", name_len)) {
                out->keep_alive = (val_len >= 10 && starts_with_ci(vb, val_len, "keep-alive", 10));
            } else if (name_len == 6 && ieq(cursor, "Expect", name_len)) {
                expect_100 = (val_len >= 12 && starts_with_ci(vb, val_len, "100-continue", 12));
            }
        }
        cursor = eol + 1;
    }

    if (chunked_body) {
        std::free(buf);
        if (err && err_cap) std::snprintf(err, err_cap, "chunked request bodies are not supported");
        return 415;
    }
    if (content_length > kMaxRequestBytes) {
        std::free(buf);
        if (err && err_cap) {
            std::snprintf(err, err_cap, "request body of %zu bytes exceeds the %zu byte cap",
                          content_length, kMaxRequestBytes);
        }
        return 413;
    }
    if (expect_100) {
        static const char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
        (void)::send(fd, kContinue, sizeof(kContinue) - 1, 0);
    }

    // ---- Body -------------------------------------------------------------
    size_t have = len - header_end;
    if (have < content_length) {
        if (header_end + content_length + 1 > cap) {
            if (header_end + content_length + 1 > kMaxRequestBytes) {
                std::free(buf);
                std::snprintf(err, err_cap, "request body exceeds the %zu byte cap", kMaxRequestBytes);
                return 413;
            }
            char* grown = static_cast<char*>(std::realloc(buf, header_end + content_length + 1));
            if (!grown) {
                std::free(buf);
                std::snprintf(err, err_cap, "out of memory");
                return 500;
            }
            buf = grown;
        }
        while (have < content_length) {
            const ssize_t got = ::recv(fd, buf + header_end + have, content_length - have, 0);
            if (got < 0) {
                if (errno == EINTR) continue;
                std::free(buf);
                std::snprintf(err, err_cap, "recv(body): %s", std::strerror(errno));
                return 400;
            }
            if (got == 0) {
                std::free(buf);
                std::snprintf(err, err_cap, "connection closed mid-body");
                return 400;
            }
            have += static_cast<size_t>(got);
        }
    }
    buf[header_end + content_length] = '\0';
    out->body     = buf + header_end;
    out->body_len = content_length;
    out->owned    = buf; // caller frees via Server::release()
    return 200;
}

void Server::release(Request* req) noexcept {
    if (!req) return;
    std::free(req->owned);
    req->owned    = nullptr;
    req->body     = nullptr;
    req->body_len = 0;
}

bool Server::send_error(int fd, int status, const char* code, const char* message,
                        bool head_only) noexcept {
    char body[512];
    const int n = std::snprintf(body, sizeof(body),
                                "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\","
                                "\"param\":null,\"code\":\"%s\"}}",
                                message ? message : "", code ? code : "");
    if (n <= 0) return false;
    char head[512];
    const int h = std::snprintf(head, sizeof(head),
                                "HTTP/1.1 %d %s\r\n"
                                "Content-Type: application/json\r\n"
                                "Content-Length: %d\r\n"
                                "Access-Control-Allow-Origin: *\r\n"
                                "Access-Control-Allow-Headers: authorization, content-type\r\n"
                                "Connection: close\r\n\r\n",
                                status, status_text(status), n);
    if (h <= 0) return false;
    size_t off = 0;
    while (off < static_cast<size_t>(h)) {
        const ssize_t w = ::send(fd, head + off, static_cast<size_t>(h) - off, 0);
        if (w <= 0) return false;
        off += static_cast<size_t>(w);
    }
    if (head_only) return true;
    off = 0;
    while (off < static_cast<size_t>(n)) {
        const ssize_t w = ::send(fd, body + off, static_cast<size_t>(n) - off, 0);
        if (w <= 0) return false;
        off += static_cast<size_t>(w);
    }
    return true;
}

// ============================================================================
// Response
// ============================================================================

Response::~Response() = default;

bool Response::send_all(const char* data, size_t len) noexcept {
    if (fd_ < 0 || failed_) return false;
    size_t off = 0;
    while (off < len) {
        const ssize_t w = ::send(fd_, data + off, len - off, MOKSHA_HTTP_MSG_FLAGS);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            failed_ = true;
            return false;
        }
        off += static_cast<size_t>(w);
    }
    return true;
}

bool Response::send_json(int fd, int status, const char* body, size_t len) noexcept {
    fd_        = fd;
    streaming_ = false;
    char head[320];
    const int h = std::snprintf(head, sizeof(head),
                                "HTTP/1.1 %d %s\r\n"
                                "Content-Type: application/json\r\n"
                                "Content-Length: %zu\r\n"
                                "Access-Control-Allow-Origin: *\r\n"
                                "Access-Control-Allow-Headers: authorization, content-type\r\n"
                                "Connection: close\r\n\r\n",
                                status, status_text(status), len);
    if (h <= 0) return false;
    if (!send_all(head, static_cast<size_t>(h))) return false;
    return send_all(body, len);
}

bool Response::begin_stream(int fd, const char* content_type) noexcept {
    fd_        = fd;
    streaming_ = true;
    char head[400];
    const int h = std::snprintf(head, sizeof(head),
                                "HTTP/1.1 200 OK\r\n"
                                "Content-Type: %s\r\n"
                                "Cache-Control: no-cache, no-transform\r\n"
                                "Transfer-Encoding: chunked\r\n"
                                "Access-Control-Allow-Origin: *\r\n"
                                "Access-Control-Allow-Headers: authorization, content-type\r\n"
                                "X-Accel-Buffering: no\r\n"
                                "Connection: close\r\n\r\n",
                                content_type ? content_type : "text/event-stream");
    if (h <= 0) return false;
    return send_all(head, static_cast<size_t>(h));
}

bool Response::write_chunk(const char* data, size_t len) noexcept {
    if (fd_ < 0 || !streaming_ || failed_ || len == 0) return !failed_;
    char size_line[24];
    const int n = std::snprintf(size_line, sizeof(size_line), "%zx\r\n", len);
    if (n <= 0) return false;
    if (!send_all(size_line, static_cast<size_t>(n))) return false;
    if (!send_all(data, len)) return false;
    return send_all("\r\n", 2);
}

bool Response::end_chunked() noexcept {
    if (fd_ < 0 || !streaming_ || failed_) return !failed_;
    if (!send_all("0\r\n\r\n", 5)) return false;
    streaming_ = false;
    return true;
}

} // namespace moksha::http
