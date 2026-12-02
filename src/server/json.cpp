#include "src/server/json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace moksha::json {

namespace {

constexpr size_t kInitialNodeCap = 128;
constexpr size_t kInitialMemCap  = 4096;

bool is_ws(char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

int hex_val(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Encodes one code point as UTF-8 into dst (cap >= 4); returns bytes written or 0.
size_t utf8_encode(uint32_t cp, char* dst) noexcept {
    if (cp <= 0x7Fu) {
        dst[0] = static_cast<char>(cp);
        return 1;
    }
    if (cp <= 0x7FFu) {
        dst[0] = static_cast<char>(0xC0u | (cp >> 6));
        dst[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        dst[0] = static_cast<char>(0xE0u | (cp >> 12));
        dst[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        dst[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 3;
    }
    if (cp <= 0x10FFFFu) {
        dst[0] = static_cast<char>(0xF0u | (cp >> 18));
        dst[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
        dst[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        dst[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 4;
    }
    return 0; // out of range (lone surrogate or > U+10FFFF)
}

} // namespace

// ============================================================================
// Doc
// ============================================================================

void Doc::reset() noexcept {
    std::free(mem_);
    std::free(nodes_);
    mem_       = nullptr;
    mem_cap_   = 0;
    mem_used_  = 0;
    nodes_     = nullptr;
    n_nodes_   = 0;
    cap_nodes_ = 0;
    root_      = kInvalid;
    p_         = nullptr;
    end_       = nullptr;
    beg_       = nullptr;
}

bool Doc::fail(char* err, size_t err_cap, const char* msg) noexcept {
    if (err && err_cap) {
        const long off = (beg_ && p_) ? static_cast<long>(p_ - beg_) : -1;
        std::snprintf(err, err_cap, "%s at byte %ld", msg, off);
    }
    return false;
}

bool Doc::reserve_nodes(uint32_t want) noexcept {
    if (want <= cap_nodes_) return true;
    uint32_t ncap = (cap_nodes_ == 0) ? static_cast<uint32_t>(kInitialNodeCap) : cap_nodes_;
    while (ncap < want) {
        if (ncap > (0xFFFFFFFFu / 2u)) return false;
        ncap *= 2u;
    }
    Value* grown = static_cast<Value*>(std::realloc(nodes_, static_cast<size_t>(ncap) * sizeof(Value)));
    if (!grown) return false;
    nodes_     = grown;
    cap_nodes_ = ncap;
    return true;
}

uint32_t Doc::alloc_node() noexcept {
    if (!reserve_nodes(n_nodes_ + 1u)) return kInvalid;
    const uint32_t idx = n_nodes_++;
    nodes_[idx]        = Value{};
    return idx;
}

bool Doc::push_str(const char* s, uint32_t len, uint32_t* out_off) noexcept {
    if (mem_used_ + len + 1u > mem_cap_) {
        size_t ncap = (mem_cap_ == 0) ? kInitialMemCap : mem_cap_;
        while (ncap < mem_used_ + len + 1u) ncap *= 2u;
        char* grown = static_cast<char*>(std::realloc(mem_, ncap));
        if (!grown) return false;
        mem_     = grown;
        mem_cap_ = ncap;
    }
    char* dst = mem_ + mem_used_;
    if (len) std::memcpy(dst, s, len);
    dst[len] = '\0';
    *out_off = static_cast<uint32_t>(mem_used_);
    mem_used_ += static_cast<size_t>(len) + 1u;
    return true;
}

void Doc::skip_ws() noexcept {
    while (p_ < end_ && is_ws(*p_)) ++p_;
}

bool Doc::parse_string_raw(uint32_t* out_off, uint32_t* out_len, char* err, size_t err_cap) noexcept {
    if (p_ >= end_ || *p_ != '"') return fail(err, err_cap, "expected string");
    ++p_;
    // Fast path: no escapes -> point straight at the input bytes.
    const char* start = p_;
    bool        escaped = false;
    while (p_ < end_) {
        const unsigned char c = static_cast<unsigned char>(*p_);
        if (c == '"') break;
        if (c == '\\') { escaped = true; break; }
        if (c < 0x20u) return fail(err, err_cap, "raw control character in string");
        ++p_;
    }
    if (!escaped) {
        if (p_ >= end_) return fail(err, err_cap, "unterminated string");
        const size_t len = static_cast<size_t>(p_ - start);
        ++p_; // closing quote
        uint32_t off = 0;
        if (!push_str(start, static_cast<uint32_t>(len), &off)) return fail(err, err_cap, "out of memory");
        *out_off = off;
        *out_len = static_cast<uint32_t>(len);
        return true;
    }

    // Slow path: decode escapes into the bump arena (worst case: same length).
    uint32_t off = 0;
    if (!push_str("", 0, &off)) return fail(err, err_cap, "out of memory");
    char*  dst     = mem_ + off;
    size_t written = 0;
    p_             = start;
    while (p_ < end_) {
        const unsigned char c = static_cast<unsigned char>(*p_);
        if (c == '"') {
            ++p_;
            dst[written] = '\0';
            *out_off     = off;
            *out_len     = static_cast<uint32_t>(written);
            mem_used_    = static_cast<size_t>(off) + written + 1u;
            return true;
        }
        if (c < 0x20u) return fail(err, err_cap, "raw control character in string");
        if (c != '\\') {
            // Ensure capacity for one plain byte.
            if (written + 2u > mem_cap_ - off) {
                const size_t need = off + written + 64u;
                size_t       ncap = (mem_cap_ == 0) ? kInitialMemCap : mem_cap_;
                while (ncap < need) ncap *= 2u;
                char* grown = static_cast<char*>(std::realloc(mem_, ncap));
                if (!grown) return fail(err, err_cap, "out of memory");
                mem_     = grown;
                mem_cap_ = ncap;
                dst      = mem_ + off;
            }
            dst[written++] = *p_++;
            continue;
        }
        // Escape sequence.
        ++p_;
        if (p_ >= end_) return fail(err, err_cap, "truncated escape");
        char       buf[4];
        size_t     emit = 0;
        const char e    = *p_++;
        switch (e) {
            case '"':  buf[0] = '"';  emit = 1; break;
            case '\\': buf[0] = '\\'; emit = 1; break;
            case '/':  buf[0] = '/';  emit = 1; break;
            case 'b':  buf[0] = '\b'; emit = 1; break;
            case 'f':  buf[0] = '\f'; emit = 1; break;
            case 'n':  buf[0] = '\n'; emit = 1; break;
            case 'r':  buf[0] = '\r'; emit = 1; break;
            case 't':  buf[0] = '\t'; emit = 1; break;
            case 'u': {
                if (end_ - p_ < 4) return fail(err, err_cap, "truncated \\u escape");
                int v = 0;
                for (int i = 0; i < 4; ++i) {
                    const int h = hex_val(p_[i]);
                    if (h < 0) return fail(err, err_cap, "bad \\u hex digit");
                    v = (v << 4) | h;
                }
                p_ += 4;
                uint32_t cp = static_cast<uint32_t>(v);
                // Handle UTF-16 surrogate pairs so emoji in chat messages survive.
                if (cp >= 0xD800u && cp <= 0xDBFFu && (end_ - p_) >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                    int lo = 0;
                    bool good = true;
                    for (int i = 0; i < 4; ++i) {
                        const int h = hex_val(p_[2 + i]);
                        if (h < 0) { good = false; break; }
                        lo = (lo << 4) | h;
                    }
                    if (good && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (static_cast<uint32_t>(lo) - 0xDC00u);
                        p_ += 6;
                    } else {
                        cp = 0xFFFDu; // lone high surrogate
                    }
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    cp = 0xFFFDu; // lone low surrogate
                }
                emit = utf8_encode(cp, buf);
                if (emit == 0) { buf[0] = '?'; emit = 1; }
                break;
            }
            default: return fail(err, err_cap, "unknown escape");
        }
        // Grow for the emitted bytes.
        if (written + emit + 2u > mem_cap_ - off) {
            const size_t need = off + written + emit + 64u;
            size_t       ncap = (mem_cap_ == 0) ? kInitialMemCap : mem_cap_;
            while (ncap < need) ncap *= 2u;
            char* grown = static_cast<char*>(std::realloc(mem_, ncap));
            if (!grown) return fail(err, err_cap, "out of memory");
            mem_     = grown;
            mem_cap_ = ncap;
            dst      = mem_ + off;
        }
        std::memcpy(dst + written, buf, emit);
        written += emit;
    }
    return fail(err, err_cap, "unterminated string");
}

bool Doc::parse_number(double* out, char* err, size_t err_cap) noexcept {
    const char* start = p_;
    if (p_ < end_ && (*p_ == '-' || *p_ == '+')) ++p_;
    bool any_digit = false;
    while (p_ < end_ && is_digit(*p_)) { ++p_; any_digit = true; }
    if (p_ < end_ && *p_ == '.') {
        ++p_;
        while (p_ < end_ && is_digit(*p_)) { ++p_; any_digit = true; }
    }
    if (!any_digit) return fail(err, err_cap, "malformed number");
    if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
        ++p_;
        if (p_ < end_ && (*p_ == '-' || *p_ == '+')) ++p_;
        bool exp_digit = false;
        while (p_ < end_ && is_digit(*p_)) { ++p_; exp_digit = true; }
        if (!exp_digit) return fail(err, err_cap, "malformed exponent");
    }
    // strtod needs a nul-terminated run; the input buffer is NUL-terminated by the caller.
    char*       copy_end = nullptr;
    const double v       = std::strtod(start, &copy_end);
    if (copy_end != p_) return fail(err, err_cap, "malformed number");
    *out = v;
    return true;
}

bool Doc::parse_value(uint32_t parent, uint32_t depth, uint32_t* out_idx,
                      char* err, size_t err_cap) noexcept {
    if (depth > kMaxDepth) return fail(err, err_cap, "nesting too deep");
    skip_ws();
    if (p_ >= end_) return fail(err, err_cap, "unexpected end of input");

    const uint32_t idx = alloc_node();
    if (idx == kInvalid) return fail(err, err_cap, "node table overflow");
    nodes_[idx].parent = parent;

    const char c = *p_;
    if (c == '{' || c == '[') {
        const bool is_obj = (c == '{');
        nodes_[idx].type = is_obj ? Type::Object : Type::Array;
        ++p_;
        skip_ws();
        const char close = is_obj ? '}' : ']';
        if (p_ < end_ && *p_ == close) {
            ++p_;
            *out_idx = idx;
            return true;
        }
        for (;;) {
            uint32_t key_off = 0, key_len = 0;
            if (is_obj) {
                skip_ws();
                if (!parse_string_raw(&key_off, &key_len, err, err_cap)) return false;
                skip_ws();
                if (p_ >= end_ || *p_ != ':') return fail(err, err_cap, "expected ':'");
                ++p_;
            }
            uint32_t child = kInvalid;
            if (!parse_value(idx, depth + 1u, &child, err, err_cap)) return false;
            if (is_obj) {
                nodes_[child].key     = mem_ + key_off;
                nodes_[child].key_len = key_len;
            }
            if (nodes_[idx].first_child == kInvalid) {
                nodes_[idx].first_child = child;
            } else {
                nodes_[nodes_[idx].last_child].next_sibling = child;
            }
            nodes_[idx].last_child = child;
            nodes_[idx].n_children++;

            skip_ws();
            if (p_ >= end_) return fail(err, err_cap, "unterminated container");
            if (*p_ == ',') { ++p_; continue; }
            if (*p_ == close) { ++p_; break; }
            return fail(err, err_cap, is_obj ? "expected ',' or '}'" : "expected ',' or ']'");
        }
        *out_idx = idx;
        return true;
    }

    if (c == '"') {
        nodes_[idx].type = Type::String;
        uint32_t off = 0, len = 0;
        if (!parse_string_raw(&off, &len, err, err_cap)) return false;
        nodes_[idx].str     = mem_ + off;
        nodes_[idx].str_len = len;
        *out_idx            = idx;
        return true;
    }
    if (c == 't' || c == 'f') {
        const char* lit = (c == 't') ? "true" : "false";
        const size_t n  = std::strlen(lit);
        if (static_cast<size_t>(end_ - p_) < n || std::memcmp(p_, lit, n) != 0) {
            return fail(err, err_cap, "malformed literal");
        }
        p_ += n;
        nodes_[idx].type    = Type::Bool;
        nodes_[idx].boolean = (c == 't');
        *out_idx            = idx;
        return true;
    }
    if (c == 'n') {
        if (static_cast<size_t>(end_ - p_) < 4 || std::memcmp(p_, "null", 4) != 0) {
            return fail(err, err_cap, "malformed null");
        }
        p_ += 4;
        nodes_[idx].type = Type::Null;
        *out_idx         = idx;
        return true;
    }

    nodes_[idx].type = Type::Number;
    double num       = 0.0;
    if (!parse_number(&num, err, err_cap)) return false;
    nodes_[idx].number = num;
    *out_idx           = idx;
    return true;
}

bool Doc::parse(const char* text, size_t len, char* err, size_t err_cap) noexcept {
    reset();
    if (!text) {
        if (err && err_cap) std::snprintf(err, err_cap, "null body");
        return false;
    }
    beg_ = p_   = text;
    end_        = text + len;
    root_       = kInvalid;
    uint32_t r  = kInvalid;
    if (!parse_value(kInvalid, 0, &r, err, err_cap)) return false;
    skip_ws();
    if (p_ != end_) return fail(err, err_cap, "trailing garbage after JSON value");
    root_ = r;
    return true;
}

const Value* Doc::member(const Value& obj, const char* key) const noexcept {
    return member(obj, key, Writer::cstr_len(key));
}

const Value* Doc::member(const Value& obj, const char* key, size_t key_len) const noexcept {
    if (obj.type != Type::Object) return nullptr;
    for (uint32_t c = obj.first_child; c != kInvalid; c = nodes_[c].next_sibling) {
        if (nodes_[c].key_len == key_len && std::memcmp(nodes_[c].key, key, key_len) == 0) {
            return &nodes_[c];
        }
    }
    return nullptr;
}

double Doc::get_number(const Value& obj, const char* key, double fallback) const noexcept {
    const Value* v = member(obj, key);
    if (!v) return fallback;
    if (v->type == Type::Number) return v->number;
    if (v->type == Type::Bool) return v->boolean ? 1.0 : 0.0;
    return fallback;
}

int64_t Doc::get_int(const Value& obj, const char* key, int64_t fallback) const noexcept {
    const Value* v = member(obj, key);
    if (!v) return fallback;
    if (v->type == Type::Number) return static_cast<int64_t>(v->number);
    if (v->type == Type::Bool) return v->boolean ? 1 : 0;
    return fallback;
}

bool Doc::get_bool(const Value& obj, const char* key, bool fallback) const noexcept {
    const Value* v = member(obj, key);
    if (!v) return fallback;
    if (v->type == Type::Bool) return v->boolean;
    if (v->type == Type::Number) return v->number != 0.0;
    return fallback;
}

const Value* Doc::get_string(const Value& obj, const char* key) const noexcept {
    const Value* v = member(obj, key);
    return (v && v->type == Type::String) ? v : nullptr;
}

const Value* Doc::get_array(const Value& obj, const char* key) const noexcept {
    const Value* v = member(obj, key);
    return (v && v->type == Type::Array) ? v : nullptr;
}

bool Doc::copy_string(const Value& v, char* dst, size_t cap) noexcept {
    if (!dst || cap == 0) return false;
    if (v.type != Type::String || v.str_len + 1u > cap) {
        dst[0] = '\0';
        return false;
    }
    std::memcpy(dst, v.str, v.str_len);
    dst[v.str_len] = '\0';
    return true;
}

// ============================================================================
// Writer
// ============================================================================

size_t Writer::cstr_len(const char* s) noexcept {
    return s ? std::strlen(s) : 0;
}

void Writer::reset() noexcept {
    std::free(buf_);
    buf_ = nullptr;
    cap_ = 0;
    len_ = 0;
}

bool Writer::reserve(size_t extra) noexcept {
    if (len_ + extra + 1u <= cap_) return true;
    size_t ncap = (cap_ == 0) ? 1024u : cap_;
    while (ncap < len_ + extra + 1u) ncap *= 2u;
    char* grown = static_cast<char*>(std::realloc(buf_, ncap));
    if (!grown) return false;
    buf_ = grown;
    cap_ = ncap;
    return true;
}

void Writer::raw(const char* s, size_t n) noexcept {
    if (!reserve(n)) return;
    std::memcpy(buf_ + len_, s, n);
    len_ += n;
    buf_[len_] = '\0';
}

void Writer::raw(const char* s) noexcept { raw(s, cstr_len(s)); }

void Writer::ch(char c) noexcept {
    if (!reserve(1)) return;
    buf_[len_++] = c;
    buf_[len_]   = '\0';
}

void Writer::write_string(const char* s, size_t n) noexcept {
    write_quoted(*this, s, n);
}

void Writer::write_int(int64_t v) noexcept {
    char tmp[24];
    const int n = std::snprintf(tmp, sizeof(tmp), "%lld", static_cast<long long>(v));
    if (n > 0) raw(tmp, static_cast<size_t>(n));
}

void Writer::write_number(double v, int max_decimals) noexcept {
    if (std::isnan(v) || std::isinf(v)) {
        raw("null", 4);
        return;
    }
    char tmp[40];
    int  n = std::snprintf(tmp, sizeof(tmp), "%.*g", max_decimals, v);
    if (n <= 0) {
        raw("0", 1);
        return;
    }
    raw(tmp, static_cast<size_t>(n));
}

void Writer::write_bool(bool v) noexcept {
    if (v) raw("true", 4);
    else raw("false", 5);
}

void Writer::write_null() noexcept { raw("null", 4); }

void write_quoted(Writer& w, const char* s, size_t n) noexcept {
    w.ch('"');
    size_t run = 0; // run of bytes that need no escaping
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const bool needs = (c == '"' || c == '\\' || c < 0x20u);
        if (!needs) { ++run; continue; }
        if (run) { w.raw(s + i - run, run); run = 0; }
        switch (c) {
            case '"':  w.raw("\\\"", 2); break;
            case '\\': w.raw("\\\\", 2); break;
            case '\n': w.raw("\\n", 2); break;
            case '\r': w.raw("\\r", 2); break;
            case '\t': w.raw("\\t", 2); break;
            case '\b': w.raw("\\b", 2); break;
            case '\f': w.raw("\\f", 2); break;
            default: {
                char esc[7];
                std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(c));
                w.raw(esc, 6);
                break;
            }
        }
    }
    if (run) w.raw(s + n - run, run);
    w.ch('"');
}

bool is_valid_utf8(const char* s, size_t n) noexcept {
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t need = 0;
        if (c < 0x80u) { ++i; continue; }
        else if ((c & 0xE0u) == 0xC0u) { need = 1; }
        else if ((c & 0xF0u) == 0xE0u) { need = 2; }
        else if ((c & 0xF8u) == 0xF0u) { need = 3; }
        else return false;
        if (i + need >= n) return false;
        for (size_t k = 1; k <= need; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0u) != 0x80u) return false;
        }
        i += need + 1;
    }
    return true;
}

} // namespace moksha::json
