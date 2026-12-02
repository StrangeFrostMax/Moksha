#ifndef MOKSHA_CORE_ROUTE_DIGEST_H
#define MOKSHA_CORE_ROUTE_DIGEST_H

#include <cstddef>
#include <cstdint>

namespace moksha {

// ============================================================================
// Streaming SHA-256 Route Digest (v1.6)
//
// `moksha_export_route_trace()` already emits the exact expert-selection trace a
// run produced. That trace is a *commitment* to what the model computed, but a
// 200 KB trace cannot be compared cheaply across machines, and it cannot be
// recomputed if the trace buffer was truncated.
//
// This is a streaming SHA-256 over the same bytes (FIPS 180-4, hand-written:
// this project is zero-dependency), so a router trace can be reduced to a
// 32-byte fingerprint that is:
//   * deterministic across runs, thread counts, I/O regimes and RAM budgets
//     (the route trace itself is already INV-1/INV-7 canonical),
//   * cheap to ship in telemetry / an HTTP response header,
//   * verifiable by any third party with an off-the-shelf sha256sum, because the
//     digest input is simply the raw little-endian uint16 trace bytes.
//
// Honest scope: this is an integrity and reproducibility commitment, NOT a
// zero-knowledge or attestation proof. It proves "this run routed exactly these
// experts", not "this run executed these weights on trusted hardware". An
// attestation story needs a TEE or a committee, which is out of scope for a
// single-binary inference engine -- the docs say so explicitly.
// ============================================================================
class RouteDigest {
public:
    static constexpr size_t kDigestBytes = 32;

    RouteDigest() noexcept { reset(); }

    void reset() noexcept;
    void update(const void* data, size_t len) noexcept;
    void final(uint8_t out[kDigestBytes]) noexcept;

    // One-shot convenience.
    static void hash(const void* data, size_t len, uint8_t out[kDigestBytes]) noexcept;

    // Lowercase hex, 64 chars + NUL. Returns out for chaining.
    static char* hex(const uint8_t digest[kDigestBytes], char out[65]) noexcept;

private:
    void compress(const uint8_t block[64]) noexcept;

    uint32_t h_[8];
    uint8_t  buf_[64];
    size_t   buf_len_;
    uint64_t total_len_;
};

} // namespace moksha

#endif // MOKSHA_CORE_ROUTE_DIGEST_H
