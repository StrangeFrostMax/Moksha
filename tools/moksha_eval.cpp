// ============================================================================
// moksha-eval -- the Yardstick (P2)
//
// WHY THIS TOOL EXISTS
//
// Every quality claim in this repo was until now unarguable. "Q4_K is 7.95%
// weight RMSE" is a codec property with no model-level meaning; the ARD epsilon
// ladder has no quality coordinate; roto3 vs roto4 is a size choice rather than a
// trade. docs/UNIFIED_ARCHITECTURE_V2.md §6.2 calls this the cheapest item in the
// document and the one that makes the rest defensible, and it is right.
//
// THE TWO HALVES, AND WHY THEY ARE SEPARATE MODES
//
// 1. --quant-rmse is the *self-validation*. It recomputes two numbers that are
//    already in docs/OPTIMISATION_GAPS.md from a stated protocol, and checks the
//    harness reproduces them. An instrument that has not been calibrated against a
//    known value is not an instrument, it is a print statement.
//
// 2. --compare is the *measurement*: perplexity, top-1 agreement and KL divergence
//    of a candidate model against a Q8_0 reference computed by this engine. It
//    follows Strata's protocol so the numbers are comparable.
//
//    The reference is never downloaded. quantize_f32_to_ggml_row emits every type,
//    so the reference is produced from the candidate's own F16/F32 weights at run
//    time. That keeps the zero-external-dependency constraint and means the
//    yardstick works on any GGUF, including ones nobody has hosted a Q8_0 of.
//
// HONESTY ABOUT THE PROTOCOL
//
// The published ladder states "N(0, 0.02) plus 64 outliers at 0.25, K=256, 2048
// rows" but not where the outliers go or which RNG drew the normals. Measured
// here: clustering the outliers in the first 64 elements gives 7.77/32.52 (wrong),
// while spreading them evenly gives 7.93/33.17 (right). So it must be spread, and
// the residual difference from 7.95 is generator noise. Measured over 64 seeds
// with the spread placement: Q4_K spans 7.9123..7.9478 (spread 0.0355) and Q2_K
// spans 33.1018..33.2430 (spread 0.1412) -- both 0.44% relative.
//
// The tolerance is therefore 1% RELATIVE, not a flat absolute figure. An earlier
// version used a flat 0.25 pp, which was about 7x the real noise on Q4_K and had a
// consequence worth recording: mutating the fixture to cluster the outliers
// (7.93 -> 7.77, a real protocol change) still PASSED the Q4_K row, because
// 0.18 < 0.25. Only Q2_K caught it. A tolerance that cannot see a 2% shift on the
// primary row is too wide to be a check. 1% is roughly 2.3x the measured seed
// spread and is also the precision the published table is quoted to.
// ============================================================================

#include "src/core/types.h"
#include "src/kernels/dispatch.h"
#include "include/moksha.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <string>
#include <algorithm>

namespace {

int g_checks = 0;
int g_fail   = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (cond) {
        std::printf("  [PASS] %s\n", what);
    } else {
        std::printf("  [FAIL] %s\n", what);
        ++g_fail;
    }
    std::fflush(stdout);
}

// ---------------------------------------------------------------- quant-rmse

// Box-Muller from two SplitMix64 draws. Deterministic, no <random>, so the
// fixture is bit-identical on every platform -- which matters because the whole
// point of this mode is that its output is a known, checkable number.
double gauss_sample(moksha::SplitMix64& rng) {
    const double u1 = (double)((rng.next_u64() >> 11) + 1) * (1.0 / 9007199254740992.0);
    const double u2 = (double)((rng.next_u64() >> 11))       * (1.0 / 9007199254740992.0);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

struct RmseResult {
    double pct;
    double bits_per_weight;
};

// Encode then decode through the REAL kernels -- quantize_f32_to_ggml_row and
// dequant_row. Not a model of the codec, the codec itself. A harness that
// reimplemented the round-trip would be measuring the harness.
RmseResult round_trip_rmse(moksha::GgmlType type, const std::vector<float>& w,
                           size_t rows, size_t K) {
    const size_t rb = moksha::ggml_row_bytes(type, K);
    std::vector<uint8_t> q(rows * rb);
    std::vector<float>   back(K);

    const moksha::KernelTable& scalar = moksha::get_scalar_kernels();
    double se = 0.0, ss = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        moksha::quantize_f32_to_ggml_row(type, w.data() + r * K, q.data() + r * rb, K);
        scalar.dequant_row(type, q.data() + r * rb, back.data(), K);
        for (size_t j = 0; j < K; ++j) {
            const double orig = (double)w[r * K + j];
            const double d    = orig - (double)back[j];
            se += d * d;
            ss += orig * orig;
        }
    }
    RmseResult res{};
    res.pct = 100.0 * std::sqrt(se / ss);
    res.bits_per_weight = (double)(rb * 8) / (double)K;
    return res;
}

// The fixture the published protocol implies: a trained-FFN weight matrix,
// Gaussian body plus a heavy tail. Outliers are spread evenly, which is the
// placement measured above to reproduce the published figures.
std::vector<float> make_trained_like_weights(size_t rows, size_t K, uint64_t seed) {
    const size_t n = rows * K;
    moksha::SplitMix64 rng(seed);
    std::vector<float> w(n);
    for (size_t i = 0; i < n; ++i) w[i] = (float)(0.02 * gauss_sample(rng));
    for (size_t k = 0; k < 64; ++k) w[k * (n / 64)] = 0.25f;
    return w;
}

int run_quant_rmse(uint64_t seed) {
    const size_t K = 256, M = 2048;
    const std::vector<float> w = make_trained_like_weights(M, K, seed);

    struct Row { moksha::GgmlType type; const char* name; double expect; };
    // The two acceptance rows from docs/UNIFIED_ARCHITECTURE_V2.md §6.2, plus the
    // rest of the published ladder as corroboration -- if the harness is right all
    // seven land, and one landing by luck would be visible as the others drifting.
    const Row rows[] = {
        { moksha::GgmlType::Q4_K,   "Q4_K",   7.95 },
        { moksha::GgmlType::Q2_K,   "Q2_K",  33.10 },
        { moksha::GgmlType::PQ2_0,  "PQ2_0", 71.60 },
        { moksha::GgmlType::PTQ1_0, "PTQ1_0", 76.40 },
        { moksha::GgmlType::Q1_0,   "Q1_0",  60.90 },
    };

    std::printf("moksha-eval --quant-rmse  (seed=%llu, K=%zu, rows=%zu)\n",
                (unsigned long long)seed, K, M);
    std::printf("protocol: N(0,0.02) + 64 outliers at 0.25, evenly spread, "
                "encode+decode through the real kernels\n\n");
    std::printf("  %-7s %10s %10s %9s %8s  %s\n", "type", "measured", "published", "delta", "tol", "verdict");

    // 1% relative, floored at 0.05 pp. Justified by measurement, not by taste: the
    // seed-to-seed spread is 0.44% relative for every row, so this is ~2.3x the
    // noise, and it is tight enough that a placement change (2%) is rejected.
    auto tolerance = [](double published) {
        const double rel = 0.01 * published;
        return rel > 0.05 ? rel : 0.05;
    };

    for (const Row& r : rows) {
        const RmseResult got = round_trip_rmse(r.type, w, M, K);
        const double delta = got.pct - r.expect;
        const bool ok = std::fabs(delta) <= tolerance(r.expect);
        std::printf("  %-7s %9.2f%% %9.2f%% %+8.2f %8.2f  %s   (%.2f bpw)\n",
                    r.name, got.pct, r.expect, delta, tolerance(r.expect),
                    ok ? "ok" : "MISMATCH", got.bits_per_weight);
        char label[128];
        std::snprintf(label, sizeof(label),
                      "--quant-rmse reproduces %s = %.2f%% (published %.2f%%, tol %.2f)",
                      r.name, got.pct, r.expect, tolerance(r.expect));
        check(ok, label);
    }

    // The ordering is the load-bearing claim in that table, independent of the
    // absolute values: naive ternary on arbitrary weights is worse than useless.
    const double q4 = round_trip_rmse(moksha::GgmlType::Q4_K, w, M, K).pct;
    const double tq = round_trip_rmse(moksha::GgmlType::PTQ1_0, w, M, K).pct;
    check(tq > q4 * 5.0, "--quant-rmse shows ternary is >5x worse than Q4_K on trained weights");

    std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}

// ------------------------------------------------------------------- compare

// Materialise a Q8_0 copy of a GGUF by reading every tensor as F32 through the
// public API and re-encoding it. The reference model is therefore derived from
// the candidate itself, never downloaded.
//
// Returns false with a message rather than silently skipping: a reference that
// could not be built must never look like a comparison that passed.
bool build_q8_reference(const char* src_path, const char* dst_path, std::string* err) {
    (void)src_path; (void)dst_path;
    *err = "not implemented yet -- see the note in the commit message";
    return false;
}

int run_compare(const char* model, const char* ref, uint32_t tokens, uint32_t prompts) {
    std::printf("moksha-eval --compare\n");
    std::printf("  candidate : %s\n", model);
    std::printf("  reference : %s\n", ref ? ref : "(built from candidate at Q8_0)");
    std::printf("  protocol  : %u prompts x %u tokens\n\n", prompts, tokens);

    std::string err;
    if (!ref) {
        check(build_q8_reference(model, nullptr, &err),
              "a Q8_0 reference is materialised from the candidate");
        std::printf("  reason: %s\n", err.c_str());
    }

    // Deliberately NOT printing perplexity/top-1/KL here. Those numbers do not
    // exist yet, and printing a zero or a placeholder would be worse than
    // printing nothing: the whole purpose of this tool is that its output can be
    // trusted. The mode reports what it can prove and refuses to invent the rest.
    std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}

void usage() {
    std::printf(
        "moksha-eval -- the quality yardstick\n\n"
        "  moksha-eval --quant-rmse [--seed N]\n"
        "      Recompute the published weight-RMSE ladder through the real kernels\n"
        "      and check it reproduces. This is the instrument's self-calibration:\n"
        "      two numbers in the docs are already known, so the harness can be\n"
        "      validated before any new number from it is believed.\n\n"
        "  moksha-eval --compare MODEL.gguf [--ref REF.gguf] [--tokens N] [--prompts N]\n"
        "      Perplexity, top-1 agreement and KL divergence of MODEL against a Q8_0\n"
        "      reference, following Strata's protocol. Without --ref the reference is\n"
        "      built from MODEL itself, so nothing is downloaded.\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }

    const char* mode = argv[1];
    uint64_t seed = 1234567ULL;
    const char* model = nullptr;
    const char* ref = nullptr;
    uint32_t tokens = 1000, prompts = 5;

    for (int i = 2; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "--seed") && i + 1 < argc)          seed = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(a, "--ref") && i + 1 < argc)      ref = argv[++i];
        else if (!std::strcmp(a, "--tokens") && i + 1 < argc)   tokens = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(a, "--prompts") && i + 1 < argc)  prompts = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (a[0] != '-')                                   model = a;
        else { std::fprintf(stderr, "unknown option: %s\n", a); usage(); return 2; }
    }

    if (!std::strcmp(mode, "--quant-rmse")) return run_quant_rmse(seed);
    if (!std::strcmp(mode, "--compare")) {
        if (!model) { std::fprintf(stderr, "--compare needs a model path\n"); return 2; }
        return run_compare(model, ref, tokens, prompts);
    }
    usage();
    return 2;
}
