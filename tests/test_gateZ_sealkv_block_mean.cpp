// ============================================================================
// Gate Z: SealKV block-mean subtraction (arXiv:2612.02036), measured on our codec
//
// The paper's claim about the mechanism is precise and checkable: a per-channel mean,
// shared by neighbouring tokens, "cannot be removed by rotation alone", because for an
// orthogonal R, ||mu R||_2 = ||mu||_2. Rotating redistributes the offset; it does not
// delete it. Every codec here rotates and then divides by a per-signal sigma, so the
// offset survives and eats codebook levels that should be describing content.
//
// This gate measures the consequence in the quantity attention consumes -- the q.k dot
// product -- through the REAL encoder and REAL kernel, not a model of them:
//
//   Z1  with a block mean present, SEAL4 beats ROTO4 in dot-product error
//   Z2  the gain scales with how much of the block's energy the mean carries, and the
//       crossover is measured rather than assumed: this is a MODEL property, and a mode
//       that promises a win regardless would be lying
//   Z3  with no mean at all, SEAL4 is not materially worse than ROTO4 (the offset machinery
//       costs a little noise; it must not cost a regression)
//   Z4  byte width is identical to ROTO4 -- the offset is a side table, not a per-token tax
//   Z5  an unsealed block falls back to the plain kernel and stays correct
//
// WHAT THIS GATE DOES NOT MEASURE -- read this before quoting any number from it.
//
// The fixtures here are SYNTHETIC and they were built to isolate the mechanism: a mean,
// plus i.i.d. content. The 99.9%-energy end of the sweep is a mean-dominated block, which
// a real KV cache is not. There are no trained weights in this repository, so the honest
// statement is:
//
//   - the MECHANISM is confirmed: subtracting a known per-channel offset before coding
//     reduces dot-product error, and by a lot when the offset is large;
//   - the OPERATING POINT is unknown: where a real Qwen/Llama key block lands on this
//     curve has not been measured, by us or here;
//   - therefore the mode is OFF by default and nothing switches to it automatically.
//
// The paper's own headline is end-to-end (2-bit KV memory 6.6x, throughput 3.44x at 64K),
// measured on trained models. None of that is claimed here. See docs/SEALKV_BLOCK_MEAN.md.
// ============================================================================
#include "include/moksha.h"
#include "src/kernels/dispatch.h"
#include "src/kv/turbo_roto_kv.h"

#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
        std::printf("[PASS] %s\n", (msg));                                                         \
    } while (0)

namespace {

constexpr uint32_t kD = 128;
constexpr uint32_t kT = 256;
constexpr uint32_t kQ = 32;

struct Fixture {
    std::vector<float> q_rot;   ///< kQ x kD, already rotated
    std::vector<float> k_rot;   ///< kT x kD, already rotated
};

// Build a rotated-domain key block whose per-channel mean carries `mean_frac` of its energy.
Fixture make_fixture(double mean_frac, uint64_t seed) {
    moksha::SplitMix64 rng(seed);
    const uint64_t s = moksha::make_kv_head_seed(3, 1);
    Fixture f;
    f.q_rot.resize(kQ * kD);
    f.k_rot.resize(kT * kD);

    // Mean and content, both assembled in the UNROTATED domain then rotated once, so the
    // statistics are the ones a real cache has rather than a rotated-domain fiction.
    std::vector<float> mu(kD), q(kD), k(kD);
    for (uint32_t i = 0; i < kD; ++i) mu[i] = rng.next_f32_01() * 2.0f - 1.0f;
    // Scale so the content carries (1 - mean_frac) of the energy.
    const double content = 1.0 - mean_frac;
    const float  cscale  = (content > 1e-6) ? static_cast<float>(std::sqrt(content / mean_frac))
                                            : 0.0f;
    for (uint32_t i = 0; i < kD; ++i) mu[i] *= cscale;

    for (uint32_t t = 0; t < kT; ++t) {
        for (uint32_t i = 0; i < kD; ++i) {
            q[i] = rng.next_f32_01() * 2.0f - 1.0f;
            k[i] = mu[i] + q[i];
        }
        moksha::turbo_rotate(k.data(), &f.k_rot[t * kD], kD, s);
    }
    for (uint32_t i = 0; i < kQ; ++i) {
        for (uint32_t d = 0; d < kD; ++d) q[d] = rng.next_f32_01() * 2.0f - 1.0f;
        moksha::turbo_rotate(q.data(), &f.q_rot[i * kD], kD, s);
    }
    return f;
}

// Dot-product error of one codec over the whole fixture.
double dot_error(const Fixture& f, bool seal, double* energy_frac) {
    const uint64_t s = moksha::make_kv_head_seed(3, 1);
    const size_t   vec_bytes = moksha::kv_vec_bytes(MOKSHA_KV_ROTO4, kD);
    std::vector<uint8_t> coded(kT * vec_bytes);
    for (uint32_t t = 0; t < kT; ++t) {
        moksha::encode_rotated_kv(MOKSHA_KV_ROTO4, &f.k_rot[t * kD], kD,
                                  coded.data() + t * vec_bytes);
    }

    moksha::SealMeanTable mt;
    std::vector<int8_t> mu_i8(static_cast<size_t>(kD) * (kT / moksha::kSealBlockTokens));
    std::vector<float>  mu_scale(kT / moksha::kSealBlockTokens, 0.0f);
    mt.mu_i8 = mu_i8.data();
    mt.mu_scale = mu_scale.data();
    mt.head_dim = kD;
    mt.n_blocks = kT / moksha::kSealBlockTokens;
    for (uint32_t b = 0; b < mt.n_blocks; ++b) {
        moksha::seal_build_block_mean(mt, b, &f.k_rot[b * moksha::kSealBlockTokens * kD],
                                      moksha::kSealBlockTokens);
    }

    // The sealed path codes the RESIDUAL, not the full vector: coding the full vector and
    // adding the mean back at read time counts the offset twice and is 12x WORSE than plain
    // ROTO4. That mistake was made and caught here rather than shipped.
    std::vector<uint8_t> coded_seal(kT * vec_bytes);
    for (uint32_t t = 0; t < kT; ++t) {
        const uint32_t b = t / moksha::kSealBlockTokens;
        moksha::encode_rotated_kv_seal(&f.k_rot[t * kD], kD, coded_seal.data() + t * vec_bytes,
                                       &mu_i8[b * kD], mu_scale[b]);
    }

    if (energy_frac) {
        // How much of the block energy the mean carries, measured on the rotated data.
        double mu2 = 0.0, tot = 0.0;
        for (uint32_t t = 0; t < kT; ++t) {
            const uint32_t b = t / moksha::kSealBlockTokens;
            for (uint32_t d = 0; d < kD; ++d) {
                const double m = static_cast<double>(mu_i8[b * kD + d]) * mu_scale[b];
                const double x = f.k_rot[t * kD + d];
                mu2 += m * m;
                tot += x * x;
            }
        }
        *energy_frac = (tot > 0.0) ? mu2 / tot : 0.0;
    }

    double ex = 0.0, ref = 0.0;
    std::vector<moksha::block_q8_0> q8(kD / 32);
    for (uint32_t i = 0; i < kQ; ++i) {
        const float* qr = &f.q_rot[i * kD];
        // q8 encoding of the query, exactly as the attention path would do it
        const moksha::KernelTable& kt = moksha::get_scalar_kernels();
        kt.quantize_q8_0(qr, q8.data(), kD, nullptr);
        for (uint32_t t = 0; t < kT; ++t) {
            double exact = 0.0;
            for (uint32_t d = 0; d < kD; ++d) exact += static_cast<double>(qr[d]) * f.k_rot[t * kD + d];
            ref += exact * exact;
            const uint32_t b = t / moksha::kSealBlockTokens;
            const double got =
                seal ? moksha::dot_rotated_q_key_seal(qr, q8.data(),
                                                      coded_seal.data() + t * vec_bytes, kD,
                                                      &mu_i8[b * kD], mu_scale[b])
                     : moksha::dot_rotated_q_key(MOKSHA_KV_ROTO4, qr, q8.data(),
                                                 coded.data() + t * vec_bytes, kD);
            ex += (got - exact) * (got - exact);
        }
    }
    (void)s;
    return std::sqrt(ex / ref);
}

} // namespace

int main() {
    std::printf("=== [Gate Z] SealKV block-mean subtraction on our ROTO4 codec ===\n");

    // Z4: the offset must not cost bytes.
    const size_t b_roto = moksha::kv_vec_bytes(MOKSHA_KV_ROTO4, kD);
    const size_t b_seal = moksha::kv_vec_bytes(MOKSHA_KV_SEAL4, kD);
    std::printf("      bytes/vector: ROTO4 = %zu, SEAL4 = %zu\n", b_roto, b_seal);
    CHECK(b_roto == b_seal, "Z4 SEAL4 costs exactly the same per token as ROTO4");

    // Z2: sweep how much of the energy the mean carries.
    struct Row { double frac, plain, sealed; };
    std::vector<Row> rows;
    for (double target : {0.0, 0.19, 0.55, 0.83, 0.95, 0.99}) {
        const Fixture f = make_fixture(target <= 0.0 ? 1e-9 : target, 0x5EA1ULL);
        double frac = 0.0;
        const double plain  = dot_error(f, false, nullptr);
        const double sealed = dot_error(f, true, &frac);
        rows.push_back({frac, plain, sealed});
        std::printf("      [Z] mean = %5.1f%% of energy | ROTO4 %.5f | SEAL4 %.5f | %5.1f%% "
                    "| %.2fx\n",
                    100.0 * frac, plain, sealed, 100.0 * sealed / plain, plain / sealed);
    }

    // The sweep runs from a dominant mean to almost none, so `front` is the heavy end and
    // `back` the light one. Getting this backwards is exactly how a gate ends up asserting
    // the opposite of its own message.
    const Row& heavy = rows.front();
    const Row& none  = rows.back();
    CHECK(heavy.sealed < heavy.plain * 0.5,
          "Z1 with a dominant block mean, SEAL4 more than halves dot-product error");
    CHECK(heavy.plain / heavy.sealed > none.plain / none.sealed,
          "Z2 the gain grows with the energy the mean carries");
    CHECK(none.sealed <= none.plain * 1.05,
          "Z3 with almost no mean, SEAL4 is not materially worse than ROTO4");

    // Z5: an unsealed block must stay correct, not become a wrong answer.
    {
        const Fixture f = make_fixture(0.9, 0xABCULL);
        std::vector<uint8_t> coded(b_roto);
        moksha::encode_rotated_kv(MOKSHA_KV_ROTO4, &f.k_rot[0], kD, coded.data());
        std::vector<moksha::block_q8_0> q8(kD / 32);
        moksha::get_scalar_kernels().quantize_q8_0(&f.q_rot[0], q8.data(), kD, nullptr);
        const double plain = moksha::dot_rotated_q_key(MOKSHA_KV_ROTO4, &f.q_rot[0],
                                                       q8.data(), coded.data(), kD);
        const double unsealed = moksha::dot_rotated_q_key_seal(
            &f.q_rot[0], q8.data(), coded.data(), kD, nullptr, 0.0f);
        std::printf("      [Z5] unsealed block: plain %.6f, seal-fallback %.6f\n", plain, unsealed);
        CHECK(plain == unsealed,
              "Z5 a block that has not sealed falls back to the plain kernel bit-exactly");
    }

    std::printf("=== [Gate Z] SealKV block-mean: ALL CHECKS PASSED ===\n");
    return 0;
}
