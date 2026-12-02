#ifndef MOKSHA_SERVER_JSON_H
#define MOKSHA_SERVER_JSON_H

// ============================================================================
// Zero-dependency JSON (RFC 8259) parser + streaming writer.
//
// The engine forbids std::string / std::vector / exceptions, so this is a
// hand-rolled recursive-descent parser over a caller-owned byte range that
// builds a flat node array in a bump arena. It is tuned for OpenAI request
// bodies: a depth cap, an explicit error offset, and no allocation on parse
// after a single reserve.
// ============================================================================

#include <cstddef>
#include <cstdint>

namespace moksha::json {

enum class Type : uint8_t { Null = 0, Bool, Number, String, Array, Object };

constexpr uint32_t kInvalid = 0xFFFFFFFFu;
constexpr uint32_t kMaxDepth = 48;

struct Value {
    Type        type        = Type::Null;
    bool        boolean     = false;
    double      number      = 0.0;
    const char* str         = nullptr; // string payload (NOT nul-terminated)
    uint32_t    str_len     = 0;
    const char* key         = nullptr; // member name when the parent is an object
    uint32_t    key_len     = 0;
    uint32_t    parent      = kInvalid;
    uint32_t    first_child = kInvalid;
    uint32_t    last_child  = kInvalid;
    uint32_t    next_sibling = kInvalid;
    uint32_t    n_children  = 0;
};

class Doc {
public:
    Doc() noexcept = default;
    ~Doc() noexcept { reset(); }

    Doc(const Doc&) = delete;
    Doc& operator=(const Doc&) = delete;

    // Parses exactly one JSON value; trailing whitespace is allowed, trailing garbage is not.
    // On failure returns false and writes a short human-readable reason plus a byte offset.
    bool parse(const char* text, size_t len, char* err, size_t err_cap) noexcept;
    void reset() noexcept;

    bool              valid() const noexcept { return root_ != kInvalid; }
    const Value&      root() const noexcept { return nodes_[root_]; }
    const Value*      node(uint32_t idx) const noexcept {
        return (idx == kInvalid || idx >= n_nodes_) ? nullptr : &nodes_[idx];
    }

    // Object member lookup (exact byte match). Returns nullptr when absent.
    const Value* member(const Value& obj, const char* key) const noexcept;
    const Value* member(const Value& obj, const char* key, size_t key_len) const noexcept;

    // Convenience typed accessors; they return `fallback` when the field is missing
    // or has the wrong type, which is exactly OpenAI's "absent means default" behavior.
    double           get_number(const Value& obj, const char* key, double fallback) const noexcept;
    int64_t          get_int(const Value& obj, const char* key, int64_t fallback) const noexcept;
    bool             get_bool(const Value& obj, const char* key, bool fallback) const noexcept;
    const Value*     get_string(const Value& obj, const char* key) const noexcept;
    const Value*     get_array(const Value& obj, const char* key) const noexcept;

    // Copies a string payload into dst (nul-terminated) if it fits; returns false otherwise.
    static bool copy_string(const Value& v, char* dst, size_t cap) noexcept;

private:
    uint32_t alloc_node() noexcept;
    bool     reserve_nodes(uint32_t want) noexcept;
    bool     push_str(const char* s, uint32_t len, uint32_t* out_off) noexcept;
    bool     parse_value(uint32_t parent, uint32_t depth, uint32_t* out_idx, char* err, size_t err_cap) noexcept;
    bool     parse_string_raw(uint32_t* out_off, uint32_t* out_len, char* err, size_t err_cap) noexcept;
    bool     parse_number(double* out, char* err, size_t err_cap) noexcept;
    void     skip_ws() noexcept;
    bool     fail(char* err, size_t err_cap, const char* msg) noexcept;

    char*       mem_      = nullptr;
    size_t      mem_cap_  = 0;
    size_t      mem_used_ = 0;
    Value*      nodes_    = nullptr;
    uint32_t    n_nodes_  = 0;
    uint32_t    cap_nodes_ = 0;
    uint32_t    root_     = kInvalid;

    const char* p_   = nullptr;
    const char* end_ = nullptr;
    const char* beg_ = nullptr;
};

// ---------------------------------------------------------------------------
// Minimal growable output buffer + JSON string escaping for streaming responses.
// ---------------------------------------------------------------------------
class Writer {
public:
    Writer() noexcept = default;
    ~Writer() noexcept { reset(); }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    void reset() noexcept;
    void clear() noexcept { len_ = 0; }

    const char* data() const noexcept { return buf_; }
    size_t      size() const noexcept { return len_; }
    bool        ok() const noexcept { return buf_ != nullptr || cap_ == 0; }
    bool        reserve(size_t extra) noexcept;

    void raw(const char* s, size_t n) noexcept;
    void raw(const char* s) noexcept;
    void ch(char c) noexcept;

    void write_string(const char* s, size_t n) noexcept;
    void write_number(double v, int max_decimals = 17) noexcept;
    void write_int(int64_t v) noexcept;
    void write_bool(bool v) noexcept;
    void write_null() noexcept;

    // `{"a":1,"b":"x"}` helpers
    void key(const char* k) noexcept { write_string(k, cstr_len(k)); ch(':'); }

    static size_t cstr_len(const char* s) noexcept;

private:
    char*  buf_ = nullptr;
    size_t cap_ = 0;
    size_t len_ = 0;
};

// Escapes `s` into `w` as a quoted JSON string (adds the surrounding quotes).
void write_quoted(Writer& w, const char* s, size_t n) noexcept;

// True when [s, s+n) is a valid UTF-8 sequence run (used to sanitize model output).
bool is_valid_utf8(const char* s, size_t n) noexcept;

} // namespace moksha::json

#endif // MOKSHA_SERVER_JSON_H
