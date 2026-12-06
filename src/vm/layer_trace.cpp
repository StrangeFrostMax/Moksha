// ============================================================================
// Layer-tensor trace.
//
// WHY THIS EXISTS
// ---------------
// Two rounds of Falcon-H1 debugging were spent comparing *logits*: Pearson
// correlation, argmax rank, single-logit deltas. None of those localise a
// fault. They tell you that two implementations disagree; they cannot tell you
// the first tensor at which they stop agreeing, which is the only fact that
// ends the search.
//
// A per-tensor dump can, because the residual stream is sequential: whatever
// differs at layer L propagates to layer L+1, so the first differing tensor IS
// the site and everything after it is explained by it.
//
// The comparison shape is deliberately narrow. Exactly one position is dumped:
// the newest token of the first prefill. Earlier prompt tokens go down the
// batched prefill path, whose arithmetic is a different shape from a reference
// implementation's single-pass prefill, so comparing them would compare the
// wrong thing.
//
// Zero cost when unset: every hook is one pointer test on a file-scope null.
// ============================================================================

#include "src/vm/layer_trace.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace moksha {
namespace trace {

namespace {
std::FILE* g_file      = nullptr;
uint32_t   g_last_pos  = 0xFFFFFFFFu;   // armed on the first prefill
uint32_t   g_emitted   = 0;             // records written, for a sanity ceiling
constexpr uint32_t kMaxRecords = 4096;
} // namespace

void open(const ModelHParams& hp) noexcept {
    const char* path = std::getenv("MOKSHA_TRACE_LAYER");
    if (!path || !path[0]) return;
    std::FILE* f = std::fopen(path, "wb");
    if (!f) return;
    g_file = f;
    std::fprintf(f, "# d_model=%u n_layers=%u\n", hp.d_model, hp.n_layers);
}

void close() noexcept {
    if (g_file) {
        std::fclose(g_file);
        g_file = nullptr;
    }
}

void arm(uint32_t position) noexcept {
    if (!g_file || g_last_pos != 0xFFFFFFFFu) return;
    g_last_pos = position;

}

bool wants(uint32_t seq_pos) noexcept {
    return g_file != nullptr && seq_pos == g_last_pos;
}

bool enabled() noexcept { return g_file != nullptr; }

// Summary statistics, not the vector. Three numbers localise a fault faster than 512
// of them: the first tensor whose L2 norm disagrees by more than round-off is the
// site. `first`/`last` are included because they catch a transposed or rotated
// tensor whose norm happens to be preserved -- a real failure mode here (RoPE,
// NEOX vs interleaved, preserves norms exactly).
void tensor(const char* name, uint32_t layer, const float* v, uint32_t n,
            uint64_t token) noexcept {
    if (!g_file || !v || n == 0 || g_emitted >= kMaxRecords) return;
    ++g_emitted;
    double ss = 0.0, mn = 1e30, mx = -1e30;
    for (uint32_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(v[i]);
        ss += d * d;
        if (d < mn) mn = d;
        if (d > mx) mx = d;
    }
    // 8 evenly-spaced samples, not just first/last. A NEOX-vs-interleaved rotation swaps
    // v[i] with v[i+n/2] and preserves the norm exactly, so a norm-only dump cannot see the
    // most likely fault on this path. Element-wise values can.
    const uint32_t nsamp = (n <= 128) ? n : 8u;
    const uint32_t step = (nsamp == 8u && n > 8) ? (n / 8u) : 1u;
    std::fprintf(g_file,
                 "T %llu %u %s %u l2=%.8f min=%.8f max=%.8f first=%.8f last=%.8f s=",
                 static_cast<unsigned long long>(token), layer, name, n, std::sqrt(ss), mn, mx,
                 static_cast<double>(v[0]), static_cast<double>(v[n - 1]));
    for (uint32_t i = 0, k = 0; k < nsamp && i < n; ++k, i += step) {
        std::fprintf(g_file, "%.6f,", static_cast<double>(v[i]));
    }
    std::fputc('\n', g_file);
}

} // namespace trace
} // namespace moksha
