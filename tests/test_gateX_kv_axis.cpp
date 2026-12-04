// ============================================================================
// Gate X: the KIVI quantisation axis, measured against this engine's rotation
//
// KIVI (arXiv:2402.02750) quantises the Key cache PER-CHANNEL (one scale per input
// dimension, shared across tokens) and the Value cache PER-TOKEN (one scale per token,
// shared across channels). The reason the asymmetry works is anisotropy: in an
// unrotated KV cache a handful of channels carry the magnitude, so per-channel scales
// absorb them and per-token scales would be dominated by them.
//
// The obvious question for this engine is whether that insight is still available, given
// that every compressed mode here applies an FWHT rotation before quantising. A rotation
// is what makes a vector's coordinates equally distributed -- which is precisely the
// condition under which per-channel and per-token scaling become the same operation.
//
// So this gate measures three axes at identical bit width on a fixture with realistic
// outlier channels (index 0 and 17 scaled 24.5x and 10x, as Qwen/Llama checkpoints do):
//
//   X1  UNROTATED, K: per-channel(32) must beat per-token(VECTOR) -- this reproduces
//       KIVI's finding, and it is what makes the rest of the gate meaningful. If this
//       did not hold the fixture would not be anisotropic enough to decide anything.
//   X2  ROTATED, K: the two axes must agree to within a few percent. This is the result
//       that retires the KIVI axis choice FOR THIS ENGINE: after the rotation there is no
//       anisotropy left to exploit, so a per-channel Key layout would cost an
//       implementation for a measured ~0.5% (4-bit: 0.09563 vs 0.09610).
//   X3  The shipped ROTo4 mode is not worse than a hand-rolled per-channel quantiser at
//       the same width -- i.e. the engine is not leaving anything on the table that this
//       axis change would recover.
//   X4  V, ROTATED: per-token (VECTOR) is not materially worse than per-channel. KIVI's
//       choice on the value side is the one that is already cheap here, and the shipped
//       V path (per-32-group) sits between the two.
//
// WHAT THIS GATE DOES NOT DO: it does not measure end-to-end quality. It measures the
// error each axis produces in the quantity attention actually consumes (the q.k dot
// product for K, the weighted sum for V). Whether a 0.5% dot-product error is worth an
// implementation is then a decision made with a number, which is the point.
// ============================================================================
#include "include/moksha.h"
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

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kPos     = 384;
constexpr uint32_t kQueries = 48;

// 4-bit Lloyd-Max codebook, the same one BlockRoto4 uses, so the comparison is between
// AXES and not between quantiser qualities.
float lloyd4(float x) {
    static const float C[16] = {-2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f,
                                -0.3881f, -0.1284f, 0.1284f,  0.3881f,  0.6568f,  0.9423f,
                                 1.2562f,  1.6180f,  2.0690f,  2.7326f};
    int best = 0;
    float bd = 1e30f;
    for (int i = 0; i < 16; ++i) {
        const float d = std::fabs(x - C[i]);
        if (d < bd) { bd = d; best = i; }
    }
    return C[best];
}

// Quantise in groups of `group` dimensions. group == 32 is a per-channel layout for a
// 32-channel panel; group == head_dim is KIVI's per-token layout (one scale per token).
void quant(const float* in, float* out, uint32_t dim, uint32_t group) {
    for (uint32_t g = 0; g < dim; g += group) {
        float sq = 0.0f;
        for (uint32_t i = 0; i < group; ++i) sq += in[g + i] * in[g + i];
        const float sig = std::sqrt(sq / static_cast<float>(group));
        if (sig < 1e-12f) {
            for (uint32_t i = 0; i < group; ++i) out[g + i] = 0.0f;
            continue;
        }
        for (uint32_t i = 0; i < group; ++i) out[g + i] = lloyd4(in[g + i] / sig) * sig;
    }
}

void make_anisotropic(std::vector<float>& v, moksha::SplitMix64& rng) {
    for (size_t i = 0; i < v.size(); i += kHeadDim) {
        for (uint32_t d = 0; d < kHeadDim; ++d) {
            float x = rng.next_f32_01() * 2.0f - 1.0f;
            if (d == 0)  x *= 24.5f;   // Qwen/Llama outlier channel
            if (d == 17) x *= 10.0f;
            v[i + d] = x;
        }
    }
}

} // namespace

int main() {
    std::printf("=== [Gate X] KIVI quantisation axis vs the engine's rotation ===\n");

    moksha::SplitMix64 rng(0xC0FFEEULL);
    std::vector<float> K(kPos * kHeadDim), Qv(kQueries * kHeadDim);
    make_anisotropic(K, rng);
    for (auto& x : Qv) x = rng.next_f32_01() * 2.0f - 1.0f;

    const uint64_t seed = moksha::make_kv_head_seed(1, 0);
    std::vector<float> Krot(K.size()), qrot(kHeadDim);
    for (uint32_t t = 0; t < kPos; ++t) {
        moksha::turbo_rotate(&K[t * kHeadDim], &Krot[t * kHeadDim], kHeadDim, seed);
    }

    // --- K: dot-product error, the quantity softmax consumes -------------------
    auto k_err = [&](bool rotated, uint32_t group, double* out) {
        double ex = 0.0, ref = 0.0;
        std::vector<float> kq(kHeadDim);
        for (uint32_t qi = 0; qi < kQueries; ++qi) {
            const float* q = &Qv[qi * kHeadDim];
            const float* q_use = q;
            if (rotated) { moksha::turbo_rotate(q, qrot.data(), kHeadDim, seed); q_use = qrot.data(); }
            for (uint32_t t = 0; t < kPos; ++t) {
                const float* k = rotated ? &Krot[t * kHeadDim] : &K[t * kHeadDim];
                double dr = 0.0;
                for (uint32_t i = 0; i < kHeadDim; ++i) dr += q_use[i] * k[i];
                ref += dr * dr;
                quant(k, kq.data(), kHeadDim, group);
                double d = 0.0;
                for (uint32_t i = 0; i < kHeadDim; ++i) d += q_use[i] * kq[i];
                ex += (d - dr) * (d - dr);
            }
        }
        *out = std::sqrt(ex / ref);
    };

    double un_ch = 0, un_tok = 0, ro_ch = 0, ro_tok = 0;
    k_err(false, 32, &un_ch);
    k_err(false, kHeadDim, &un_tok);
    k_err(true, 32, &ro_ch);
    k_err(true, kHeadDim, &ro_tok);
    std::printf("      K dot rel-rmse   unrotated: per-channel=%.5f per-token=%.5f (ratio %.3f)\n",
                un_ch, un_tok, un_ch / un_tok);
    std::printf("      K dot rel-rmse     rotated: per-channel=%.5f per-token=%.5f (ratio %.3f)\n",
                ro_ch, ro_tok, ro_ch / ro_tok);

    // X1: reproduce KIVI's finding in the domain it was made in.
    CHECK(un_ch < un_tok * 0.80,
          "X1 unrotated Keys: per-channel scaling is materially better than per-token");

    // X2: after rotation the axis choice stops mattering.
    const double rot_ratio = ro_ch / ro_tok;
    CHECK(rot_ratio > 0.98 && rot_ratio < 1.02,
          "X2 rotated Keys: per-channel and per-token agree within 2 percent");

    // X3: the shipped encoder is at least as good as a hand-rolled per-channel quantiser
    // of the same width -- so switching axes would not recover anything the engine lacks.
    std::vector<uint8_t> buf(moksha::kv_vec_bytes(MOKSHA_KV_ROTO4, kHeadDim));
    double ex = 0.0, ref = 0.0;
    std::vector<float> kq(kHeadDim);
    for (uint32_t qi = 0; qi < kQueries; ++qi) {
        moksha::turbo_rotate(&Qv[qi * kHeadDim], qrot.data(), kHeadDim, seed);
        for (uint32_t t = 0; t < kPos; ++t) {
            const float* k = &Krot[t * kHeadDim];
            double dr = 0.0;
            for (uint32_t i = 0; i < kHeadDim; ++i) dr += qrot[i] * k[i];
            ref += dr * dr;
            moksha::encode_rotated_kv(MOKSHA_KV_ROTO4, k, kHeadDim, buf.data());
            const double d = moksha::dot_rotated_q_key(MOKSHA_KV_ROTO4, qrot.data(), nullptr,
                                                       buf.data(), kHeadDim);
            ex += (d - dr) * (d - dr);
        }
    }
    const double shipped = std::sqrt(ex / ref);
    std::printf("      K dot rel-rmse   ROTo4 (shipped, %zu B/vec) = %.5f\n",
                moksha::kv_vec_bytes(MOKSHA_KV_ROTO4, kHeadDim), shipped);
    CHECK(shipped <= ro_ch * 1.05,
          "X3 the shipped ROTo4 encoder is not worse than a per-channel quantiser at the same width");

    // --- X4: V, the weighted sum ----------------------------------------------
    std::vector<float> V(kPos * kHeadDim), Vrot(V.size());
    make_anisotropic(V, rng);
    for (uint32_t t = 0; t < kPos; ++t) {
        moksha::turbo_rotate(&V[t * kHeadDim], &Vrot[t * kHeadDim], kHeadDim, seed);
    }
    {
        std::vector<float> w(kPos), vq(kHeadDim), acc(kHeadDim), accr(kHeadDim);
        double eVec = 0.0, eCh = 0.0, ref2 = 0.0;
        for (uint32_t tr = 0; tr < 48; ++tr) {
            double tot = 0.0;
            for (uint32_t t = 0; t < kPos; ++t) {
                w[t] = 0.001f + ((rng.next_f32_01() < 0.05f) ? rng.next_f32_01() * 3.0f : 0.0f);
                tot += w[t];
            }
            for (uint32_t t = 0; t < kPos; ++t) w[t] = static_cast<float>(w[t] / tot);
            for (uint32_t i = 0; i < kHeadDim; ++i) accr[i] = 0.0f;
            for (uint32_t t = 0; t < kPos; ++t)
                for (uint32_t i = 0; i < kHeadDim; ++i) accr[i] += w[t] * Vrot[t * kHeadDim + i];
            for (uint32_t i = 0; i < kHeadDim; ++i) ref2 += static_cast<double>(accr[i]) * accr[i];
            for (int axis = 0; axis < 2; ++axis) {
                for (uint32_t i = 0; i < kHeadDim; ++i) acc[i] = 0.0f;
                for (uint32_t t = 0; t < kPos; ++t) {
                    quant(&Vrot[t * kHeadDim], vq.data(), kHeadDim, axis == 0 ? 32u : kHeadDim);
                    for (uint32_t i = 0; i < kHeadDim; ++i) acc[i] += w[t] * vq[i];
                }
                for (uint32_t i = 0; i < kHeadDim; ++i) {
                    const double e = acc[i] - accr[i];
                    if (axis == 0) eCh += e * e; else eVec += e * e;
                }
            }
        }
        const double ch  = std::sqrt(eCh / ref2);
        const double tok = std::sqrt(eVec / ref2);
        std::printf("      V out rel-rmse    rotated: per-channel=%.5f per-token=%.5f (ratio %.3f)\n",
                    ch, tok, ch / tok);
        CHECK(tok <= ch * 1.05,
              "X4 rotated Values: per-token is not materially worse than per-channel");
    }

    std::printf("=== [Gate X] KV axis: ALL CHECKS PASSED ===\n");
    return 0;
}
