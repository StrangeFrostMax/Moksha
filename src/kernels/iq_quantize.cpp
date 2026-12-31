#include "src/kernels/iq_quantize.h"
#include "src/core/types.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace moksha {
namespace {

#ifndef GGML_RESTRICT
#  ifdef __GNUC__
#    define GGML_RESTRICT __restrict__
#  else
#    define GGML_RESTRICT
#  endif
#endif

static inline int nearest_int(float fval) {
    assert(std::fabs(fval) <= 4194303.f);
    float val = fval + 12582912.f;
    int i; std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

static inline float fp32_from_bits(uint32_t w) { float f; std::memcpy(&f,&w,4); return f; }

static constexpr float kGroupMaxEps = 1e-15f;

static float make_qp_quants(int n, int nmax, const float * GGML_RESTRICT x, uint8_t * GGML_RESTRICT L, const float * quant_weights) {
    float max = 0;
    for (int i = 0; i < n; ++i) max = std::max(max, x[i]);
    if (max < kGroupMaxEps) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.f;
    }
    float iscale = (float)nmax / max;
    for (int i = 0; i < n; ++i) L[i] = (uint8_t)nearest_int(iscale * x[i]);
    float scale = 1/iscale;
    float best_mse = 0;
    for (int i = 0; i < n; ++i) {
        float diff = x[i] - scale*L[i];
        float w = quant_weights[i];
        best_mse += w*diff*diff;
    }
    for (int is = -4; is <= 4; ++is) {
        if (is == 0) continue;
        float iscale_is = (0.1f*is + nmax)/max;
        float scale_is = 1/iscale_is;
        float mse = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale_is*x[i]);
            l = std::min(nmax, l);
            float diff = x[i] - scale_is*l;
            float w = quant_weights[i];
            mse += w*diff*diff;
        }
        if (mse < best_mse) { best_mse = mse; iscale = iscale_is; }
    }
    float sumlx = 0; float suml2 = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * x[i]);
        l = std::min(nmax, l);
        L[i] = (uint8_t)l;
        float w = quant_weights[i];
        sumlx += w*x[i]*l;
        suml2 += w*l*l;
    }
    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < n; ++i) {
            float w = quant_weights[i];
            float slx = sumlx - w*x[i]*L[i];
            float sl2 = suml2 - w*L[i]*L[i];
            if (slx > 0 && sl2 > 0) {
                int new_l = nearest_int(x[i] * sl2 / slx);
                new_l = std::min(nmax, new_l);
                if (new_l != (int)L[i]) {
                    slx += w*x[i]*new_l;
                    sl2 += w*new_l*new_l;
                    if (slx*slx*suml2 > sumlx*sumlx*sl2) {
                        L[i] = (uint8_t)new_l; sumlx = slx; suml2 = sl2; ++n_changed;
                    }
                }
            }
        }
        if (!n_changed) break;
    }
    return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}
static int iq2_find_best_neighbour(const uint16_t * GGML_RESTRICT neighbours, const uint64_t * GGML_RESTRICT grid,
        const float * GGML_RESTRICT xval, const float * GGML_RESTRICT weight, float scale, int8_t * GGML_RESTRICT L) {
    int num_neighbors = neighbours[0];
    float best_d2 = 1e30f;
    int grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const int8_t * pg = (const int8_t *)(grid + neighbours[j]);
        float d2 = 0;
        for (int i = 0; i < 8; ++i) {
            float q = (float)pg[i];
            float diff = scale*q - xval[i];
            d2 += weight[i]*diff*diff;
        }
        if (d2 < best_d2) { best_d2 = d2; grid_index = neighbours[j]; }
    }
    const int8_t * pg = (const int8_t *)(grid + grid_index);
    for (int i = 0; i < 8; ++i) L[i] = (int8_t)((pg[i] - 1)/2);
    return grid_index;
}

#define IQ2_NEIGHBOUR_CACHE_MAX 512

typedef struct {
    int pattern;
    int last_best;
    double sum_w, sum_wx, sum_wxx, sum_w1, sum_w1x, sum_w1xx;
    double lin_term[8][8], quad_term[8][8];
    double lin_coef[IQ2_NEIGHBOUR_CACHE_MAX];
    double quad_coef[IQ2_NEIGHBOUR_CACHE_MAX];
} iq2_neighbour_cache;

static void iq2_neighbour_cache_init(iq2_neighbour_cache * cache, const float * GGML_RESTRICT xval, const float * GGML_RESTRICT weight) {
    cache->pattern = -1;
    cache->sum_w = cache->sum_wx = cache->sum_wxx = cache->sum_w1 = cache->sum_w1x = cache->sum_w1xx = 0;
    for (int i = 0; i < 8; ++i) {
        const double w = (double)weight[i], x = (double)xval[i], abs_w = std::fabs(w), abs_x = std::fabs(x);
        cache->sum_w  += abs_w;     cache->sum_wx  += abs_w*abs_x;       cache->sum_wxx  += abs_w*abs_x*abs_x;
        cache->sum_w1 += 1 + abs_w; cache->sum_w1x += (1 + abs_w)*abs_x; cache->sum_w1xx += (1 + abs_w)*abs_x*abs_x;
        for (int q = 0; q < 8; ++q) { cache->lin_term[i][q]  = 2*w*x*q; cache->quad_term[i][q] = w*q*q; }
    }
}

static int iq2_count_at_most(const double * GGML_RESTRICT values, int n, double limit) {
    int count = 0; for (int j = 0; j < n; ++j) count += values[j] <= limit; return count;
}

static int iq2_find_best_neighbour_cached(iq2_neighbour_cache * cache, int pattern, const uint16_t * GGML_RESTRICT neighbours, const uint64_t * GGML_RESTRICT grid,
        const float * GGML_RESTRICT xval, const float * GGML_RESTRICT weight, float scale, int8_t * GGML_RESTRICT L) {
    const int num_neighbors = neighbours[0];
    const double scale_d = (double)scale;
    const double max_level = 7*scale_d;
    const double size           = max_level*max_level*cache->sum_w + 2*max_level*cache->sum_wx + cache->sum_wxx;
    const double size_subnormal = (1 + max_level)*(1 + max_level)*cache->sum_w1 + 2*(1 + max_level)*cache->sum_w1x + cache->sum_w1xx;
    const double tolerance = (0x1p-18*size + 0x1p-100*size_subnormal)/scale_d;
    if (num_neighbors <= 0 || num_neighbors > IQ2_NEIGHBOUR_CACHE_MAX || !(scale_d > 0 && size < 0x1p100 && size_subnormal < 0x1p100 && tolerance > 0)) {
        return iq2_find_best_neighbour(neighbours, grid, xval, weight, scale, L);
    }
    if (cache->pattern != pattern) {
        for (int j = 0; j < num_neighbors; ++j) {
            const int8_t * levels = (const int8_t *)(grid + neighbours[j+1]);
            double lin = 0, quad = 0;
            for (int i = 0; i < 8; ++i) { lin += cache->lin_term[i][levels[i]]; quad += cache->quad_term[i][levels[i]]; }
            cache->lin_coef[j] = lin; cache->quad_coef[j] = quad;
        }
        cache->pattern = pattern; cache->last_best = 0;
    }
    double score[IQ2_NEIGHBOUR_CACHE_MAX];
    for (int j = 0; j < num_neighbors; ++j) score[j] = scale_d*cache->quad_coef[j] - cache->lin_coef[j];
    int best = cache->last_best;
    if (iq2_count_at_most(score, num_neighbors, score[best] + tolerance) != 1) {
        for (int j = 0; j < num_neighbors; ++j) if (score[j] < score[best]) best = j;
        if (iq2_count_at_most(score, num_neighbors, score[best] + tolerance) != 1) {
            return iq2_find_best_neighbour(neighbours, grid, xval, weight, scale, L);
        }
        cache->last_best = best;
    }
    const int grid_index = neighbours[best+1];
    const int8_t * levels = (const int8_t *)(grid + grid_index);
    for (int i = 0; i < 8; ++i) L[i] = (int8_t)((levels[i] - 1)/2);
    return grid_index;
}

struct Iq2Data { uint64_t* grid=nullptr; int* map=nullptr; uint16_t* neighbours=nullptr; bool inited=false; };
static Iq2Data g_iq2_xxs;

static void iq2xs_init_impl_iq2xxs() {
    if (g_iq2_xxs.inited) return;
    const int grid_size = 256;
    const int kmap_size = 65536;
    static const uint16_t kgrid_2bit_256[256] = {
                0,     2,     5,     8,    10,    17,    20,    32,    34,    40,    42,    65,    68,    80,    88,    97,
              100,   128,   130,   138,   162,   257,   260,   272,   277,   320,   388,   408,   512,   514,   546,   642,
             1025,  1028,  1040,  1057,  1060,  1088,  1090,  1096,  1120,  1153,  1156,  1168,  1188,  1280,  1282,  1288,
             1312,  1350,  1385,  1408,  1425,  1545,  1552,  1600,  1668,  1700,  2048,  2053,  2056,  2068,  2088,  2113,
             2116,  2128,  2130,  2184,  2308,  2368,  2562,  2580,  4097,  4100,  4112,  4129,  4160,  4192,  4228,  4240,
             4245,  4352,  4360,  4384,  4432,  4442,  4480,  4644,  4677,  5120,  5128,  5152,  5157,  5193,  5248,  5400,
             5474,  5632,  5654,  6145,  6148,  6160,  6208,  6273,  6400,  6405,  6560,  6737,  8192,  8194,  8202,  8260,
             8289,  8320,  8322,  8489,  8520,  8704,  8706,  9217,  9220,  9232,  9280,  9302,  9472,  9537,  9572,  9872,
            10248, 10272, 10388, 10820, 16385, 16388, 16400, 16408, 16417, 16420, 16448, 16456, 16470, 16480, 16513, 16516,
            16528, 16640, 16672, 16737, 16768, 16773, 16897, 16912, 16968, 16982, 17000, 17408, 17416, 17440, 17536, 17561,
            17682, 17700, 17920, 18433, 18436, 18448, 18496, 18501, 18688, 18776, 18785, 18818, 19013, 19088, 20480, 20488,
            20497, 20505, 20512, 20608, 20616, 20740, 20802, 20900, 21137, 21648, 21650, 21770, 22017, 22100, 22528, 22545,
            22553, 22628, 22848, 23048, 24580, 24592, 24640, 24680, 24832, 24917, 25112, 25184, 25600, 25605, 25872, 25874,
            25988, 26690, 32768, 32770, 32778, 32833, 32898, 33028, 33048, 33088, 33297, 33793, 33796, 33808, 33813, 33856,
            33888, 34048, 34118, 34196, 34313, 34368, 34400, 34818, 35076, 35345, 36868, 36880, 36900, 36928, 37025, 37142,
            37248, 37445, 37888, 37922, 37956, 38225, 39041, 39200, 40962, 41040, 41093, 41225, 41472, 42008, 43088, 43268,
        };
    uint64_t * kgrid_q2xs = (uint64_t*)std::malloc(grid_size*sizeof(uint64_t));
    for (int i=0;i<grid_size;++i){ uint64_t v=kgrid_2bit_256[i]; /* expand 16-bit packed to 64-bit grid like ggml? */ kgrid_q2xs[i]=0; uint8_t* aux8=(uint8_t*)&kgrid_q2xs[i]; for(int k=0;k<8;++k){ uint16_t q=(v>>(2*k))&3; aux8[k]=(uint8_t)(2*q+1); } }
    int * kmap_q2xs = (int*)std::malloc(kmap_size*sizeof(int));
    for(int i=0;i<kmap_size;++i) kmap_q2xs[i]=-1;
    for (int i = 0; i < grid_size; ++i) {
        const uint8_t * aux8 = (const uint8_t *)&kgrid_q2xs[i];
        uint16_t index = 0;
        for (int k=0; k<8; ++k) { uint16_t q = (aux8[k] - 1)/2; index |= (q << 2*k); }
        kmap_q2xs[index] = i;
    }
    // build neighbours (single-threaded)
    int * n_per_i = (int *)std::malloc(kmap_size*sizeof(int));
    int num_neighbors = 0, num_not_in_map = 0;
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) { n_per_i[i] = 0; continue; }
            ++num_not_in_map;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) {
                const int8_t * pg = (const int8_t *)(kgrid_q2xs + j);
                int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]);
                dist2[2*j+0] = d2; dist2[2*j+1] = j;
            }
            // simple sort
            for(int a=0;a<grid_size;a++) for(int b=a+1;b<grid_size;b++){ if(dist2[2*b]<dist2[2*a] || (dist2[2*b]==dist2[2*a] && dist2[2*b+1]<dist2[2*a+1])){ int t0=dist2[2*a],t1=dist2[2*a+1]; dist2[2*a]=dist2[2*b]; dist2[2*a+1]=dist2[2*b+1]; dist2[2*b]=t0; dist2[2*b+1]=t1; } }
            int n = 0; int d2 = dist2[0]; int nhave = 1; int nwant = 8;
            for (int j = 0; j < grid_size; ++j) { if (dist2[2*j] > d2) { if (nhave == nwant) break; d2 = dist2[2*j]; ++nhave; } ++n; }
            n_per_i[i] = n; num_neighbors += n;
        }
        std::free(dist2);
    }
    uint16_t * kneighbors_q2xs = (uint16_t *)std::malloc((num_neighbors + num_not_in_map)*sizeof(uint16_t));
    int * offsets = (int *)std::malloc(kmap_size*sizeof(int));
    int counter = 0;
    for (int i = 0; i < kmap_size; ++i) { if (kmap_q2xs[i] >= 0) { offsets[i] = -1; continue; } offsets[i] = counter; counter += 1 + n_per_i[i]; }
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) continue;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q2xs + j); int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            for(int a=0;a<grid_size;a++) for(int b=a+1;b<grid_size;b++){ if(dist2[2*b]<dist2[2*a] || (dist2[2*b]==dist2[2*a] && dist2[2*b+1]<dist2[2*a+1])){ int t0=dist2[2*a],t1=dist2[2*a+1]; dist2[2*a]=dist2[2*b]; dist2[2*a+1]=dist2[2*b+1]; dist2[2*b]=t0; dist2[2*b+1]=t1; } }
            int n = n_per_i[i];
            int off = offsets[i];
            kneighbors_q2xs[off] = (uint16_t)n;
            for (int j = 0; j < n; ++j) kneighbors_q2xs[off + 1 + j] = (uint16_t)dist2[2*j+1];
        }
        std::free(dist2);
    }
    std::free(n_per_i); std::free(offsets);
    g_iq2_xxs.grid = kgrid_q2xs; g_iq2_xxs.map = kmap_q2xs; g_iq2_xxs.neighbours = kneighbors_q2xs; g_iq2_xxs.inited=true;
}


static void quantize_row_iq2_xxs_impl(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t n) {
    iq2xs_init_impl_iq2xxs();
    const uint64_t * kgrid_q2xs      = g_iq2_xxs.grid;
    const int      * kmap_q2xs       = g_iq2_xxs.map;
    const uint16_t * kneighbors_q2xs = g_iq2_xxs.neighbours;
    const int kMaxQ = 3;
    const int64_t nbl = n / QK_K;
    block_iq2_xxs * y = (block_iq2_xxs*)vy;

    float scales[QK_K/32];
    float weight[32];
    float xval[32];
    int8_t L[32];
    int8_t Laux[32];
    float  waux[32];
    uint8_t block_signs[4];
    uint32_t q2[2*(QK_K/32)];
    iq2_neighbour_cache neighbour_cache[4];
    int8_t Laux_prev[32];

    for (int ibl = 0; ibl < nbl; ++ibl) {
        y[ibl].d = fp32_to_fp16(0.f);
        std::memset(q2, 0, sizeof(q2));
        float max_scale = 0;
        const float * xbl = x + QK_K*ibl;
        float sumx2 = 0; for (int i = 0; i < (int)QK_K; ++i) sumx2 += xbl[i]*xbl[i];
        float sigma2 = sumx2/QK_K;

        for (int ib = 0; ib < (int)(QK_K/32); ++ib) {
            const float * xb = xbl + 32*ib;
            for (int i = 0; i < 32; ++i) weight[i] = 1.0f * std::sqrt(sigma2 + xb[i]*xb[i]);
            for (int i = 0; i < 32; ++i) waux[i] = std::sqrt(weight[i]);
            for (int k = 0; k < 4; ++k) {
                int nflip = 0; uint8_t s = 0;
                for (int i = 0; i < 8; ++i) {
                    if (xb[8*k + i] >= 0) xval[8*k + i] = xb[8*k + i];
                    else { xval[8*k + i] = -xb[8*k + i]; ++nflip; s |= (uint8_t)(1 << i); }
                }
                if (nflip%2) {
                    int imin = 0; float minv = weight[8*k+imin]*xb[8*k+imin]*xb[8*k+imin];
                    for (int i = 1; i < 8; ++i) { float ax = weight[8*k+i]*xb[8*k+i]*xb[8*k+i]; if (ax < minv) { minv = ax; imin = i; } }
                    xval[8*k+imin] = -xval[8*k+imin]; s ^= (uint8_t)(1 << imin);
                }
                block_signs[k] = s & 127;
            }
            float maxv = xval[0]; for (int i = 1; i < 32; ++i) maxv = std::max(maxv, xval[i]);
            if (maxv < kGroupMaxEps) { scales[ib] = 0; std::memset(L, 0, 32); continue; }
            float scale = make_qp_quants(32, kMaxQ+1, xval, (uint8_t*)L, weight);
            float eff_max = scale*kMaxQ;
            if (eff_max <= 0) { scales[ib] = 0; std::memset(L, 0, 32); continue; }
            float best = 0;
            for (int k = 0; k < 4; ++k) iq2_neighbour_cache_init(&neighbour_cache[k], xval + 8*k, waux + 8*k);
            for (int is = -6; is <= 6; ++is) {
                float id = (2*kMaxQ-1+is*0.1f)/eff_max;
                float this_scale = 1/id;
                for (int k = 0; k < 4; ++k) {
                    for (int i = 0; i < 8; ++i) { int l = nearest_int(0.5f*(id*xval[8*k+i]-1)); Laux[8*k+i] = (int8_t)std::max(0, std::min(kMaxQ-1, l)); }
                    uint16_t u = 0; for (int i = 0; i < 8; ++i) u |= (uint16_t)(Laux[8*k+i] << 2*i);
                    int grid_index = kmap_q2xs[u];
                    if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour_cached(&neighbour_cache[k], u, neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, this_scale, Laux + 8*k); }
                }
                if (is > -6 && std::memcmp(Laux, Laux_prev, 32) == 0) continue;
                std::memcpy(Laux_prev, Laux, 32);
                float sumqx = 0, sumq2 = 0;
                for (int i = 0; i < 32; ++i) { float w = weight[i]; float q = 2*Laux[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0 && sumqx*sumqx > best*sumq2) { scale = sumqx/sumq2; best = scale*sumqx; std::memcpy(L, Laux, 32); }
            }
            if (scale > 0) {
                float id = 1/scale;
                for (int k = 0; k < 4; ++k) {
                    uint16_t u = 0; for (int i = 0; i < 8; ++i) { int l = nearest_int(0.5f*(id*xval[8*k+i]-1)); l = std::max(0, std::min(kMaxQ-1, l)); u |= (uint16_t)(l << 2*i); }
                    int grid_index = kmap_q2xs[u];
                    if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour_cached(&neighbour_cache[k], u, neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, scale, L + 8*k); }
                    const int8_t * pg = (const int8_t *)(kgrid_q2xs + grid_index);
                    for (int i = 0; i < 8; ++i) L[8*k+i] = (int8_t)((pg[i] - 1)/2);
                }
                float sumqx = 0, sumq2 = 0;
                for (int i = 0; i < 32; ++i) { float w = weight[i]; float q = 2*L[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0) scale = sumqx/sumq2;
            }
            if (scale < 0) { scale = -scale; for (int k = 0; k < 4; ++k) block_signs[k] = (~block_signs[k]) & 127; }
            for (int k = 0; k < 4; ++k) {
                uint16_t u = 0; for (int i = 0; i < 8; ++i) u |= (uint16_t)(L[8*k+i] << 2*i);
                int grid_index = kmap_q2xs[u];
                if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour(neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, scale > 0 ? scale : 1.0f, L + 8*k); }
                q2[2*ib+0] |= ((uint32_t) grid_index << 8*k);
                q2[2*ib+1] |= ((uint32_t)block_signs[k] << 7*k);
            }
            if (scale < 0) scale = 0; // safety
            scales[ib] = scale;
            max_scale = std::max(max_scale, scale);
        }
        if (!max_scale) { std::memset(y[ibl].qs, 0, QK_K/4); y[ibl].d = fp32_to_fp16(0.f); continue; }
        float d = max_scale/31;
        y[ibl].d = fp32_to_fp16(d);
        float id = 1/d;
        for (int ib = 0; ib < (int)(QK_K/32); ++ib) {
            int l = nearest_int(0.5f*(id*scales[ib]-1));
            l = std::max(0, std::min(15, l));
            q2[2*ib+1] |= ((uint32_t)l << 28);
        }
        std::memcpy(y[ibl].qs, q2, QK_K/4);
    }
}


static Iq2Data g_iq2_xs;

static void iq2xs_init_impl_iq2xs() {
    if (g_iq2_xs.inited) return;
    const int grid_size = 512;
    const int kmap_size = 65536;
    static const uint16_t kgrid_2bit_512[512] = {
                0,     2,     5,     8,    10,    17,    20,    22,    25,    32,    34,    37,    40,    65,    68,    70,
               73,    80,    82,    85,    88,    97,   100,   128,   130,   133,   136,   145,   148,   153,   160,   257,
              260,   262,   265,   272,   274,   277,   280,   282,   289,   292,   320,   322,   325,   328,   337,   340,
              352,   360,   385,   388,   400,   512,   514,   517,   520,   529,   532,   544,   577,   580,   592,   597,
              640,   650,  1025,  1028,  1030,  1033,  1040,  1042,  1045,  1048,  1057,  1060,  1088,  1090,  1093,  1096,
             1105,  1108,  1110,  1120,  1153,  1156,  1168,  1280,  1282,  1285,  1288,  1297,  1300,  1312,  1345,  1348,
             1360,  1377,  1408,  1537,  1540,  1552,  1574,  1600,  1602,  1668,  2048,  2050,  2053,  2056,  2058,  2065,
             2068,  2080,  2085,  2113,  2116,  2128,  2136,  2176,  2208,  2218,  2305,  2308,  2320,  2368,  2433,  2441,
             2560,  2592,  2600,  2710,  2720,  4097,  4100,  4102,  4105,  4112,  4114,  4117,  4120,  4129,  4132,  4160,
             4162,  4165,  4168,  4177,  4180,  4192,  4202,  4225,  4228,  4240,  4352,  4354,  4357,  4360,  4369,  4372,
             4384,  4417,  4420,  4432,  4480,  4500,  4502,  4609,  4612,  4614,  4624,  4672,  4704,  5120,  5122,  5125,
             5128,  5137,  5140,  5152,  5185,  5188,  5193,  5200,  5220,  5248,  5377,  5380,  5392,  5440,  5632,  5652,
             5705,  6145,  6148,  6160,  6162,  6208,  6228,  6278,  6400,  6405,  6502,  6737,  6825,  8192,  8194,  8197,
             8200,  8202,  8209,  8212,  8224,  8257,  8260,  8272,  8320,  8352,  8449,  8452,  8464,  8512,  8520,  8549,
             8704,  8738,  8832,  8872,  9217,  9220,  9232,  9257,  9280,  9472,  9537,  9554,  9625,  9729,  9754,  9894,
            10240, 10248, 10250, 10272, 10325, 10376, 10402, 10600, 10640, 10760, 10784, 10882, 10888, 10890, 16385, 16388,
            16390, 16393, 16400, 16402, 16405, 16408, 16417, 16420, 16448, 16450, 16453, 16456, 16458, 16465, 16468, 16480,
            16485, 16513, 16516, 16528, 16640, 16642, 16645, 16648, 16657, 16660, 16672, 16705, 16708, 16720, 16768, 16773,
            16802, 16897, 16900, 16912, 16914, 16937, 16960, 17408, 17410, 17413, 17416, 17425, 17428, 17433, 17440, 17473,
            17476, 17488, 17536, 17556, 17665, 17668, 17680, 17700, 17728, 17818, 17920, 17930, 17988, 18000, 18433, 18436,
            18448, 18496, 18501, 18516, 18530, 18688, 18705, 18756, 18768, 18793, 18948, 20480, 20482, 20485, 20488, 20497,
            20500, 20512, 20520, 20545, 20548, 20560, 20608, 20737, 20740, 20752, 20757, 20800, 20802, 20992, 21060, 21162,
            21505, 21508, 21520, 21537, 21568, 21600, 21633, 21665, 21760, 21768, 21888, 21896, 22049, 22120, 22177, 22528,
            22548, 22593, 22608, 22681, 22810, 22848, 22850, 23173, 24577, 24580, 24592, 24640, 24660, 24674, 24710, 24745,
            24832, 25124, 25162, 25234, 25600, 25622, 25872, 25920, 25925, 26020, 26625, 26730, 26917, 27142, 27220, 27234,
            32768, 32770, 32773, 32776, 32785, 32788, 32800, 32810, 32833, 32836, 32848, 32896, 32898, 32936, 32938, 33025,
            33028, 33030, 33040, 33088, 33105, 33113, 33280, 33312, 33408, 33410, 33440, 33448, 33793, 33796, 33808, 33810,
            33813, 33856, 33888, 33929, 34048, 34116, 34213, 34328, 34410, 34816, 34824, 34853, 34906, 34944, 34946, 34984,
            35078, 35362, 35456, 35464, 35478, 35496, 36865, 36868, 36880, 36928, 36950, 36996, 37120, 37154, 37220, 37462,
            37513, 37888, 37893, 37956, 37968, 37976, 38185, 38288, 38290, 38465, 38993, 39078, 39241, 39445, 39520, 40960,
            40962, 40968, 40970, 40992, 41002, 41120, 41297, 41305, 41382, 41472, 41474, 41480, 41514, 41600, 41632, 42048,
            42133, 42597, 42648, 43018, 43040, 43042, 43048, 43168, 43176, 43268, 43396, 43398, 43560, 43562, 43665, 43690,
        };
    uint64_t * kgrid_q2xs = (uint64_t*)std::malloc(grid_size*sizeof(uint64_t));
    for (int i=0;i<grid_size;++i){ uint64_t v=kgrid_2bit_512[i]; kgrid_q2xs[i]=0; uint8_t* aux8=(uint8_t*)&kgrid_q2xs[i]; for(int k=0;k<8;++k){ uint16_t q=(v>>(2*k))&3; aux8[k]=(uint8_t)(2*q+1); } }
    int * kmap_q2xs = (int*)std::malloc(kmap_size*sizeof(int));
    for(int i=0;i<kmap_size;++i) kmap_q2xs[i]=-1;
    for (int i = 0; i < grid_size; ++i) { const uint8_t * aux8 = (const uint8_t *)&kgrid_q2xs[i]; uint16_t index = 0; for (int k=0; k<8; ++k) { uint16_t q = (aux8[k] - 1)/2; index |= (q << 2*k); } kmap_q2xs[index] = i; }
    int * n_per_i = (int *)std::malloc(kmap_size*sizeof(int));
    int num_neighbors = 0, num_not_in_map = 0;
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) { n_per_i[i] = 0; continue; }
            ++num_not_in_map;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q2xs + j); int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            // sort by (d2, j)
            for(int a=0;a<grid_size;a++) for(int b=a+1;b<grid_size;b++){ if(dist2[2*b]<dist2[2*a] || (dist2[2*b]==dist2[2*a] && dist2[2*b+1]<dist2[2*a+1])){ int t0=dist2[2*a],t1=dist2[2*a+1]; dist2[2*a]=dist2[2*b]; dist2[2*a+1]=dist2[2*b+1]; dist2[2*b]=t0; dist2[2*b+1]=t1; } }
            int n = 0; int d2 = dist2[0]; int nhave = 1; int nwant = 2;
            for (int j = 0; j < grid_size; ++j) { if (dist2[2*j] > d2) { if (nhave == nwant) break; d2 = dist2[2*j]; ++nhave; } ++n; }
            n_per_i[i] = n; num_neighbors += n;
        }
        std::free(dist2);
    }
    uint16_t * kneighbors_q2xs = (uint16_t *)std::malloc((num_neighbors + num_not_in_map)*sizeof(uint16_t));
    int * offsets = (int *)std::malloc(kmap_size*sizeof(int));
    int counter = 0;
    for (int i = 0; i < kmap_size; ++i) { if (kmap_q2xs[i] >= 0) { offsets[i] = -1; continue; } offsets[i] = counter; counter += 1 + n_per_i[i]; }
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) continue;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q2xs + j); int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            for(int a=0;a<grid_size;a++) for(int b=a+1;b<grid_size;b++){ if(dist2[2*b]<dist2[2*a] || (dist2[2*b]==dist2[2*a] && dist2[2*b+1]<dist2[2*a+1])){ int t0=dist2[2*a],t1=dist2[2*a+1]; dist2[2*a]=dist2[2*b]; dist2[2*a+1]=dist2[2*b+1]; dist2[2*b]=t0; dist2[2*b+1]=t1; } }
            int n = n_per_i[i]; int off = offsets[i]; kneighbors_q2xs[off] = (uint16_t)n; for (int j = 0; j < n; ++j) kneighbors_q2xs[off + 1 + j] = (uint16_t)dist2[2*j+1];
        }
        std::free(dist2);
    }
    std::free(n_per_i); std::free(offsets);
    g_iq2_xs.grid = kgrid_q2xs; g_iq2_xs.map = kmap_q2xs; g_iq2_xs.neighbours = kneighbors_q2xs; g_iq2_xs.inited=true;
}

static void quantize_row_iq2_xs_impl(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t n) {
    iq2xs_init_impl_iq2xs();
    const uint64_t * kgrid_q2xs      = g_iq2_xs.grid;
    const int      * kmap_q2xs       = g_iq2_xs.map;
    const uint16_t * kneighbors_q2xs = g_iq2_xs.neighbours;
    const int kMaxQ = 3;
    const int64_t nbl = n/QK_K;
    block_iq2_xs * y = (block_iq2_xs*)vy;
    float scales[QK_K/16]; float weight[16]; float xval[16]; int8_t L[16]; int8_t Laux[16]; float waux[16];
    bool is_on_grid[2], is_on_grid_aux[2]; uint8_t block_signs[2]; uint16_t q2[2*(QK_K/16)];
    iq2_neighbour_cache neighbour_cache[2]; int8_t Laux_prev[16]; bool is_on_grid_prev[2] = {false, false};
    for (int ibl = 0; ibl < nbl; ++ibl) {
        y[ibl].d = fp32_to_fp16(0.f); std::memset(q2, 0, sizeof(q2)); std::memset(y[ibl].scales, 0, QK_K/32);
        float max_scale = 0; const float * xbl = x + QK_K*ibl;
        float sumx2 = 0; for (int i = 0; i < (int)QK_K; ++i) sumx2 += xbl[i]*xbl[i]; float sigma2 = sumx2/QK_K;
        for (int ib = 0; ib < (int)(QK_K/16); ++ib) {
            const float * xb = xbl + 16*ib;
            for (int i = 0; i < 16; ++i) weight[i] = 1.0f * std::sqrt(sigma2 + xb[i]*xb[i]);
            for (int i = 0; i < 16; ++i) waux[i] = std::sqrt(weight[i]);
            for (int k = 0; k < 2; ++k) {
                int nflip = 0; uint8_t sgn = 0;
                for (int i = 0; i < 8; ++i) { if (xb[8*k + i] >= 0) xval[8*k + i] = xb[8*k + i]; else { xval[8*k + i] = -xb[8*k + i]; ++nflip; sgn |= (uint8_t)(1 << i); } }
                if (nflip%2) { int imin = 0; float minv = weight[8*k+imin]*xb[8*k+imin]*xb[8*k+imin]; for (int i = 1; i < 8; ++i) { float ax = weight[8*k+i]*xb[8*k+i]*xb[8*k+i]; if (ax < minv) { minv = ax; imin = i; } } xval[8*k+imin] = -xval[8*k+imin]; sgn ^= (uint8_t)(1 << imin); }
                block_signs[k] = sgn & 127;
            }
            float maxv = xval[0]; for (int i = 1; i < 16; ++i) maxv = std::max(maxv, xval[i]); std::memset(L, 0, 16);
            if (maxv < kGroupMaxEps) { scales[ib] = 0; continue; }
            float best = 0; float scale = maxv/(2*kMaxQ-1); is_on_grid[0]=is_on_grid[1]=true;
            for (int k = 0; k < 2; ++k) iq2_neighbour_cache_init(&neighbour_cache[k], xval + 8*k, waux + 8*k);
            for (int is = -9; is <= 9; ++is) {
                float id = (2*kMaxQ-1+is*0.1f)/maxv; float this_scale = 1/id;
                for (int k = 0; k < 2; ++k) {
                    for (int i = 0; i < 8; ++i) { int l = nearest_int(0.5f*(id*xval[8*k+i]-1)); Laux[8*k+i] = (int8_t)std::max(0, std::min(kMaxQ-1, l)); }
                    uint16_t u = 0; for (int i = 0; i < 8; ++i) u |= (uint16_t)(Laux[8*k+i] << 2*i);
                    int grid_index = kmap_q2xs[u]; is_on_grid_aux[k] = true;
                    if (grid_index < 0) { is_on_grid_aux[k] = false; const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour_cached(&neighbour_cache[k], u, neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, this_scale, Laux + 8*k); }
                }
                if (is > -9 && std::memcmp(Laux, Laux_prev, 16) == 0 && is_on_grid_aux[0] == is_on_grid_prev[0] && is_on_grid_aux[1] == is_on_grid_prev[1]) continue;
                std::memcpy(Laux_prev, Laux, 16); is_on_grid_prev[0]=is_on_grid_aux[0]; is_on_grid_prev[1]=is_on_grid_aux[1];
                float sumqx = 0, sumq2 = 0; for (int i = 0; i < 16; ++i) { float w = weight[i]; float q = 2*Laux[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0 && sumqx*sumqx > best*sumq2) { scale = sumqx/sumq2; best = scale*sumqx; for (int i = 0; i < 16; ++i) L[i] = Laux[i]; for (int k = 0; k < 2; ++k) is_on_grid[k] = is_on_grid_aux[k]; }
            }
            int n_not_ongrid = 0; for (int k = 0; k < 2; ++k) if (!is_on_grid[k]) ++n_not_ongrid;
            if (n_not_ongrid > 0 && scale > 0) {
                float id = 1/scale;
                for (int k = 0; k < 2; ++k) {
                    if (is_on_grid[k]) continue;
                    uint16_t u = 0; for (int i = 0; i < 8; ++i) { int l = nearest_int(0.5f*(id*xval[8*k+i]-1)); l = std::max(0, std::min(kMaxQ-1, l)); u |= (uint16_t)(l << 2*i); L[8*k + i] = (int8_t)l; }
                    int grid_index = kmap_q2xs[u];
                    if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour_cached(&neighbour_cache[k], u, neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, scale, L + 8*k); }
                }
                float sumqx = 0, sumq2 = 0; for (int i = 0; i < 16; ++i) { float w = weight[i]; float q = 2*L[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0) scale = sumqx/sumq2;
            }
            if (scale < 0) { scale = -scale; for (int k = 0; k < 2; ++k) block_signs[k] = (~block_signs[k]) & 127; }
            for (int k = 0; k < 2; ++k) {
                uint16_t u = 0; for (int i = 0; i < 8; ++i) u |= (uint16_t)(L[8*k+i] << 2*i);
                int grid_index = kmap_q2xs[u];
                if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour(neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, scale > 0 ? scale : 1.0f, L + 8*k); }
                q2[2*ib+k] = (uint16_t)(grid_index | (block_signs[k] << 9));
            }
            if (scale < 0) scale = 0;
            scales[ib] = scale; max_scale = std::max(max_scale, scale);
        }
        if (!max_scale) { std::memset(y[ibl].qs, 0, QK_K/4); y[ibl].d = fp32_to_fp16(0.f); continue; }
        float d = max_scale/31; y[ibl].d = fp32_to_fp16(d); float id = 1/d;
        for (int ib = 0; ib < (int)(QK_K/16); ++ib) {
            int l = nearest_int(0.5f*(id*scales[ib]-1)); l = std::max(0, std::min(15, l));
            if (ib%2 == 0) y[ibl].scales[ib/2] = (uint8_t)l; else y[ibl].scales[ib/2] |= (uint8_t)(l << 4);
        }
        std::memcpy(y[ibl].qs, q2, QK_K/4);
    }
}


static Iq2Data g_iq2_s;

static void iq2xs_init_impl_iq2s() {
    if (g_iq2_s.inited) return;
    const int grid_size = 1024;
    const int kmap_size = 65536;
    static const uint16_t kgrid_2bit_1024[1024] = {
                0,     2,     5,     8,    10,    17,    20,    22,    25,    32,    34,    37,    40,    65,    68,    70,
               73,    80,    82,    85,    88,    97,   100,   102,   105,   128,   130,   133,   136,   145,   148,   160,
              165,   170,   257,   260,   262,   265,   272,   274,   277,   280,   289,   292,   320,   322,   325,   328,
              337,   340,   342,   345,   352,   357,   360,   385,   388,   400,   402,   405,   417,   420,   512,   514,
              517,   520,   529,   532,   544,   554,   577,   580,   582,   585,   592,   597,   640,   645,   650,   660,
              674,  1025,  1028,  1030,  1033,  1040,  1042,  1045,  1048,  1057,  1060,  1062,  1065,  1088,  1090,  1093,
             1096,  1098,  1105,  1108,  1110,  1113,  1120,  1122,  1125,  1153,  1156,  1158,  1161,  1168,  1173,  1176,
             1185,  1188,  1280,  1282,  1285,  1288,  1290,  1297,  1300,  1302,  1305,  1312,  1317,  1320,  1345,  1348,
             1350,  1353,  1360,  1362,  1365,  1368,  1377,  1380,  1408,  1410,  1413,  1416,  1425,  1428,  1440,  1537,
             1540,  1542,  1545,  1552,  1557,  1600,  1605,  1608,  1617,  1620,  1632,  1665,  1668,  1680,  2048,  2050,
             2053,  2056,  2065,  2068,  2070,  2073,  2080,  2085,  2090,  2113,  2116,  2118,  2121,  2128,  2130,  2133,
             2136,  2145,  2148,  2176,  2181,  2196,  2218,  2305,  2308,  2320,  2322,  2325,  2328,  2337,  2368,  2373,
             2376,  2385,  2388,  2400,  2433,  2448,  2560,  2577,  2580,  2594,  2600,  2602,  2640,  2713,  4097,  4100,
             4102,  4105,  4112,  4114,  4117,  4120,  4129,  4132,  4134,  4160,  4162,  4165,  4168,  4177,  4180,  4182,
             4185,  4192,  4194,  4197,  4200,  4225,  4228,  4230,  4240,  4245,  4248,  4257,  4260,  4352,  4354,  4357,
             4360,  4362,  4369,  4372,  4374,  4377,  4384,  4386,  4389,  4392,  4417,  4420,  4422,  4425,  4432,  4434,
             4437,  4440,  4449,  4452,  4480,  4482,  4485,  4488,  4497,  4500,  4609,  4612,  4617,  4624,  4629,  4641,
             4644,  4672,  4677,  4689,  4692,  4737,  4740,  4752,  5120,  5122,  5125,  5128,  5137,  5140,  5142,  5145,
             5152,  5157,  5160,  5185,  5188,  5190,  5193,  5200,  5202,  5205,  5208,  5217,  5220,  5248,  5250,  5253,
             5256,  5265,  5268,  5280,  5377,  5380,  5382,  5385,  5392,  5394,  5397,  5400,  5409,  5412,  5440,  5442,
             5445,  5448,  5457,  5460,  5472,  5505,  5508,  5520,  5632,  5637,  5640,  5649,  5652,  5664,  5697,  5700,
             5712,  5760,  5802,  6145,  6148,  6150,  6153,  6160,  6165,  6168,  6177,  6208,  6210,  6213,  6216,  6225,
             6228,  6240,  6273,  6276,  6400,  6402,  6405,  6408,  6417,  6420,  6432,  6465,  6468,  6480,  6505,  6562,
             6660,  6672,  6720,  6742,  8192,  8194,  8197,  8200,  8209,  8212,  8214,  8217,  8224,  8229,  8234,  8257,
             8260,  8272,  8274,  8277,  8292,  8320,  8330,  8340,  8362,  8449,  8452,  8464,  8466,  8469,  8481,  8512,
             8514,  8517,  8529,  8532,  8544,  8577,  8580,  8592,  8704,  8714,  8738,  8744,  8746,  8772,  8784,  8840,
             8842,  8872,  9217,  9220,  9222,  9225,  9232,  9237,  9240,  9249,  9252,  9280,  9282,  9285,  9288,  9297,
             9300,  9312,  9345,  9348,  9360,  9472,  9477,  9480,  9489,  9492,  9504,  9537,  9540,  9552,  9574,  9600,
             9729,  9732,  9744,  9792,  9817, 10240, 10245, 10257, 10260, 10305, 10308, 10320, 10378, 10410, 10497, 10500,
            10512, 10645, 10762, 10786, 10852, 10888, 10890, 16385, 16388, 16390, 16393, 16400, 16402, 16405, 16408, 16410,
            16417, 16420, 16422, 16448, 16450, 16453, 16456, 16458, 16465, 16468, 16470, 16473, 16480, 16482, 16485, 16513,
            16516, 16528, 16533, 16536, 16545, 16548, 16640, 16642, 16645, 16648, 16657, 16660, 16662, 16665, 16672, 16674,
            16677, 16705, 16708, 16710, 16713, 16720, 16722, 16725, 16728, 16737, 16740, 16768, 16770, 16773, 16776, 16785,
            16788, 16800, 16897, 16900, 16912, 16914, 16917, 16920, 16932, 16960, 16965, 16968, 16977, 16980, 16992, 17025,
            17028, 17408, 17410, 17413, 17416, 17418, 17425, 17428, 17430, 17433, 17440, 17442, 17445, 17448, 17473, 17476,
            17478, 17481, 17488, 17490, 17493, 17496, 17505, 17508, 17536, 17538, 17541, 17544, 17553, 17556, 17568, 17665,
            17668, 17670, 17673, 17680, 17682, 17685, 17688, 17697, 17700, 17728, 17730, 17733, 17736, 17745, 17748, 17760,
            17770, 17793, 17796, 17808, 17920, 17922, 17925, 17928, 17937, 17940, 17952, 17985, 17988, 18000, 18048, 18085,
            18433, 18436, 18441, 18448, 18450, 18453, 18456, 18465, 18468, 18496, 18498, 18501, 18504, 18513, 18516, 18528,
            18564, 18576, 18688, 18690, 18693, 18696, 18705, 18708, 18720, 18753, 18756, 18768, 18816, 18838, 18945, 18948,
            18960, 19008, 20480, 20482, 20485, 20488, 20497, 20500, 20502, 20505, 20512, 20514, 20517, 20520, 20545, 20548,
            20550, 20553, 20560, 20562, 20565, 20568, 20577, 20580, 20608, 20610, 20613, 20616, 20625, 20628, 20737, 20740,
            20742, 20745, 20752, 20754, 20757, 20760, 20769, 20772, 20800, 20802, 20805, 20808, 20817, 20820, 20832, 20865,
            20868, 20880, 20992, 20997, 21000, 21009, 21012, 21024, 21057, 21060, 21072, 21097, 21120, 21505, 21508, 21510,
            21513, 21520, 21522, 21525, 21528, 21537, 21540, 21568, 21570, 21573, 21576, 21585, 21588, 21600, 21633, 21636,
            21648, 21760, 21762, 21765, 21768, 21777, 21780, 21792, 21825, 21828, 21840, 21888, 22017, 22020, 22032, 22054,
            22080, 22528, 22530, 22533, 22536, 22545, 22548, 22560, 22593, 22596, 22608, 22618, 22656, 22785, 22788, 22800,
            22848, 23040, 23065, 23173, 23208, 24577, 24580, 24582, 24592, 24594, 24597, 24600, 24609, 24612, 24640, 24645,
            24648, 24657, 24660, 24672, 24708, 24720, 24832, 24834, 24837, 24840, 24849, 24852, 24864, 24897, 24900, 24912,
            24960, 24985, 25092, 25104, 25152, 25174, 25249, 25600, 25605, 25608, 25617, 25620, 25632, 25665, 25668, 25680,
            25728, 25857, 25860, 25872, 25920, 25930, 25960, 26002, 26112, 26260, 26625, 26628, 26640, 26725, 26776, 26880,
            26922, 27202, 27297, 32768, 32770, 32773, 32776, 32785, 32788, 32793, 32800, 32805, 32833, 32836, 32848, 32850,
            32853, 32856, 32865, 32896, 32901, 32913, 32916, 33025, 33028, 33033, 33040, 33042, 33045, 33048, 33057, 33060,
            33088, 33090, 33093, 33096, 33105, 33108, 33153, 33156, 33168, 33193, 33280, 33285, 33290, 33297, 33300, 33345,
            33348, 33360, 33793, 33796, 33798, 33801, 33808, 33810, 33813, 33816, 33825, 33856, 33858, 33861, 33864, 33873,
            33876, 33888, 33921, 33924, 33936, 34048, 34050, 34053, 34056, 34065, 34068, 34080, 34113, 34116, 34128, 34176,
            34186, 34305, 34308, 34320, 34345, 34368, 34816, 34821, 34833, 34836, 34881, 34884, 34896, 34978, 35073, 35076,
            35136, 35173, 35362, 35416, 35418, 35458, 35490, 36865, 36868, 36873, 36880, 36882, 36885, 36888, 36900, 36928,
            36930, 36933, 36936, 36945, 36948, 36960, 36993, 36996, 37008, 37120, 37125, 37137, 37140, 37185, 37188, 37200,
            37210, 37377, 37380, 37392, 37440, 37542, 37888, 37890, 37893, 37896, 37905, 37908, 37920, 37953, 37956, 37968,
            38016, 38038, 38145, 38148, 38160, 38208, 38296, 38305, 38400, 38470, 38500, 38913, 38916, 38928, 38950, 38976,
            39081, 39168, 39241, 39250, 39568, 40960, 40965, 40970, 40980, 40994, 41002, 41025, 41028, 41040, 41122, 41130,
            41280, 41317, 41474, 41482, 41506, 41512, 41514, 41602, 41608, 41610, 41640, 41985, 41988, 42000, 42048, 42121,
            42148, 42240, 42265, 42577, 43018, 43048, 43170, 43348, 43398, 43528, 43530, 43552, 43554, 43560, 43656, 43690,
        };
    uint64_t * kgrid_q2xs = (uint64_t*)std::malloc(grid_size*sizeof(uint64_t));
    for (int i=0;i<grid_size;++i){ uint64_t v=kgrid_2bit_1024[i]; kgrid_q2xs[i]=0; uint8_t* aux8=(uint8_t*)&kgrid_q2xs[i]; for(int k=0;k<8;++k){ uint16_t q=(v>>(2*k))&3; aux8[k]=(uint8_t)(2*q+1); } }
    int * kmap_q2xs = (int*)std::malloc(kmap_size*sizeof(int));
    for(int i=0;i<kmap_size;++i) kmap_q2xs[i]=-1;
    for (int i = 0; i < grid_size; ++i) { const uint8_t * aux8 = (const uint8_t *)&kgrid_q2xs[i]; uint16_t index = 0; for (int k=0; k<8; ++k) { uint16_t q = (aux8[k] - 1)/2; index |= (q << 2*k); } kmap_q2xs[index] = i; }
    int * n_per_i = (int *)std::malloc(kmap_size*sizeof(int));
    int num_neighbors = 0, num_not_in_map = 0;
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) { n_per_i[i] = 0; continue; }
            ++num_not_in_map;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q2xs + j); int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            // sort
            std::vector<std::pair<int,int>> dv(grid_size); for(int j=0;j<grid_size;++j){ dv[j]={dist2[2*j], dist2[2*j+1]}; }
            std::sort(dv.begin(),dv.end()); for(int j=0;j<grid_size;++j){ dist2[2*j]=dv[j].first; dist2[2*j+1]=dv[j].second; }
            int n = 0; int d2 = dist2[0]; int nhave = 1; int nwant = 1; // IQ2_S uses nwant=1
            for (int j = 0; j < grid_size; ++j) { if (dist2[2*j] > d2) { if (nhave == nwant) break; d2 = dist2[2*j]; ++nhave; } ++n; }
            n_per_i[i] = n; num_neighbors += n;
        }
        std::free(dist2);
    }
    uint16_t * kneighbors_q2xs = (uint16_t *)std::malloc((num_neighbors + num_not_in_map)*sizeof(uint16_t));
    int * offsets = (int *)std::malloc(kmap_size*sizeof(int));
    int counter = 0; for (int i = 0; i < kmap_size; ++i) { if (kmap_q2xs[i] >= 0) { offsets[i] = -1; continue; } offsets[i] = counter; counter += 1 + n_per_i[i]; }
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) continue;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q2xs + j); int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            std::vector<std::pair<int,int>> dv(grid_size); for(int j=0;j<grid_size;++j){ dv[j]={dist2[2*j], dist2[2*j+1]}; }
            std::sort(dv.begin(),dv.end()); for(int j=0;j<grid_size;++j){ dist2[2*j]=dv[j].first; dist2[2*j+1]=dv[j].second; }
            int n = n_per_i[i]; int off = offsets[i]; kneighbors_q2xs[off] = (uint16_t)n; for (int j = 0; j < n; ++j) kneighbors_q2xs[off + 1 + j] = (uint16_t)dist2[2*j+1];
        }
        std::free(dist2);
    }
    std::free(n_per_i); std::free(offsets);
    g_iq2_s.grid = kgrid_q2xs; g_iq2_s.map = kmap_q2xs; g_iq2_s.neighbours = kneighbors_q2xs; g_iq2_s.inited=true;
}

static constexpr float kGroupMaxEpsIq2S = 1e-8f;

static void quantize_row_iq2_s_impl(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t n) {
    iq2xs_init_impl_iq2s();
    const uint64_t * kgrid_q2xs      = g_iq2_s.grid;
    const int      * kmap_q2xs       = g_iq2_s.map;
    const uint16_t * kneighbors_q2xs = g_iq2_s.neighbours;
    const int kMaxQ = 3;
    const int64_t nbl = n/QK_K;
    block_iq2_s * y = (block_iq2_s*)vy;
    float scales[QK_K/16]; float weight[16]; float xval[16]; int8_t L[16]; int8_t Laux[16]; float waux[16];
    bool is_on_grid[2], is_on_grid_aux[2]; uint8_t block_signs[2]; iq2_neighbour_cache neighbour_cache[2]; int8_t Laux_prev[16]; bool is_on_grid_prev[2] = {false, false};
    for (int ibl = 0; ibl < nbl; ++ibl) {
        std::memset(&y[ibl], 0, sizeof(block_iq2_s)); y[ibl].d = fp32_to_fp16(0.f);
        float max_scale = 0; const float * xbl = x + QK_K*ibl;
        float sumx2 = 0; for (int i = 0; i < (int)QK_K; ++i) sumx2 += xbl[i]*xbl[i]; float sigma2 = 2*sumx2/QK_K;
        for (int ib = 0; ib < (int)(QK_K/16); ++ib) {
            const float * xb = xbl + 16*ib;
            for (int i = 0; i < 16; ++i) weight[i] = 0.25f*sigma2 + xb[i]*xb[i];
            for (int i = 0; i < 16; ++i) waux[i] = std::sqrt(weight[i]);
            for (int k = 0; k < 2; ++k) {
                uint8_t sgn = 0; for (int i = 0; i < 8; ++i) { if (xb[8*k + i] >= 0) xval[8*k + i] = xb[8*k + i]; else { xval[8*k + i] = -xb[8*k + i]; sgn |= (uint8_t)(1 << i); } }
                block_signs[k] = sgn;
            }
            float maxv = xval[0]; for (int i = 1; i < 16; ++i) maxv = std::max(maxv, xval[i]); std::memset(L, 0, 16);
            if (maxv < kGroupMaxEpsIq2S) { scales[ib] = 0; continue; }
            float best = 0; float scale = maxv/(2*kMaxQ-1); is_on_grid[0]=is_on_grid[1]=true;
            for (int k = 0; k < 2; ++k) iq2_neighbour_cache_init(&neighbour_cache[k], xval + 8*k, waux + 8*k);
            for (int is = -9; is <= 9; ++is) {
                float id = (2*kMaxQ-1+is*0.1f)/maxv; float this_scale = 1/id;
                for (int k = 0; k < 2; ++k) {
                    for (int i = 0; i < 8; ++i) { int l = nearest_int(0.5f*(id*xval[8*k+i]-1)); Laux[8*k+i] = (int8_t)std::max(0, std::min(kMaxQ-1, l)); }
                    uint16_t u = 0; for (int i = 0; i < 8; ++i) u |= (uint16_t)(Laux[8*k+i] << 2*i);
                    int grid_index = kmap_q2xs[u]; is_on_grid_aux[k] = true;
                    if (grid_index < 0) { is_on_grid_aux[k] = false; const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour_cached(&neighbour_cache[k], u, neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, this_scale, Laux + 8*k); }
                }
                if (is > -9 && std::memcmp(Laux, Laux_prev, 16) == 0 && is_on_grid_aux[0] == is_on_grid_prev[0] && is_on_grid_aux[1] == is_on_grid_prev[1]) continue;
                std::memcpy(Laux_prev, Laux, 16); is_on_grid_prev[0]=is_on_grid_aux[0]; is_on_grid_prev[1]=is_on_grid_aux[1];
                float sumqx = 0, sumq2 = 0; for (int i = 0; i < 16; ++i) { float w = weight[i]; float q = 2*Laux[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0 && sumqx*sumqx > best*sumq2) { scale = sumqx/sumq2; best = scale*sumqx; for (int i = 0; i < 16; ++i) L[i] = Laux[i]; for (int k = 0; k < 2; ++k) is_on_grid[k] = is_on_grid_aux[k]; }
            }
            int n_not_ongrid = 0; for (int k = 0; k < 2; ++k) if (!is_on_grid[k]) ++n_not_ongrid;
            if (n_not_ongrid > 0 && scale > 0) {
                float id = 1/scale;
                for (int k = 0; k < 2; ++k) {
                    if (is_on_grid[k]) continue;
                    uint16_t u = 0; for (int i = 0; i < 8; ++i) { int l = nearest_int(0.5f*(id*xval[8*k+i]-1)); l = std::max(0, std::min(kMaxQ-1, l)); u |= (uint16_t)(l << 2*i); L[8*k + i] = (int8_t)l; }
                    int grid_index = kmap_q2xs[u]; if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour_cached(&neighbour_cache[k], u, neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, scale, L + 8*k); }
                }
                float sumqx = 0, sumq2 = 0; for (int i = 0; i < 16; ++i) { float w = weight[i]; float q = 2*L[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0) scale = sumqx/sumq2;
            }
            if (scale < 0) { scale = -scale; for (int k = 0; k < 2; ++k) block_signs[k] = (uint8_t)~block_signs[k]; }
            for (int k = 0; k < 2; ++k) {
                uint16_t u = 0; for (int i = 0; i < 8; ++i) u |= (uint16_t)(L[8*k+i] << 2*i);
                int grid_index = kmap_q2xs[u];
                if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq2_find_best_neighbour(neighbours, kgrid_q2xs, xval + 8*k, waux + 8*k, scale > 0 ? scale : 1.0f, L + 8*k); }
                const int i8 = 2*ib + k;
                y[ibl].qs[i8] = (uint8_t)(grid_index & 255);
                y[ibl].qh[i8/4] |= (uint8_t)(((grid_index >> 8) << 2*(i8%4)));
                y[ibl].qs[QK_K/8 + i8] = block_signs[k];
            }
            if (scale < 0) scale = 0;
            scales[ib] = scale; max_scale = std::max(max_scale, scale);
        }
        if (!max_scale) continue;
        float d = max_scale/31; y[ibl].d = fp32_to_fp16(d * 0.9875f); float id = 1/d;
        for (int ib = 0; ib < (int)(QK_K/16); ++ib) { int l = nearest_int(0.5f*(id*scales[ib]-1)); l = std::max(0, std::min(15, l)); if (ib%2 == 0) y[ibl].scales[ib/2] = (uint8_t)l; else y[ibl].scales[ib/2] |= (uint8_t)(l << 4); }
    }
}


struct Iq3Data { uint32_t* grid=nullptr; int* map=nullptr; uint16_t* neighbours=nullptr; bool inited=false; };
static Iq3Data g_iq3_256;

static void iq3xs_init_impl_256() {
    if (g_iq3_256.inited) return;
    const int grid_size = 256;
    const int kmap_size = 4096;
    static const uint16_t kgrid_256[256] = {
                0,     2,     4,     9,    11,    15,    16,    18,    25,    34,    59,    61,    65,    67,    72,    74,
               81,    85,    88,    90,    97,   108,   120,   128,   130,   132,   137,   144,   146,   153,   155,   159,
              169,   175,   189,   193,   199,   200,   202,   213,   248,   267,   287,   292,   303,   315,   317,   321,
              327,   346,   362,   413,   436,   456,   460,   462,   483,   497,   513,   515,   520,   522,   529,   531,
              536,   538,   540,   551,   552,   576,   578,   585,   592,   594,   641,   643,   648,   650,   657,   664,
              698,   704,   706,   720,   729,   742,   758,   769,   773,   808,   848,   852,   870,   889,   901,   978,
              992,  1024,  1026,  1033,  1035,  1040,  1042,  1046,  1049,  1058,  1089,  1091,  1093,  1096,  1098,  1105,
             1112,  1139,  1143,  1144,  1152,  1154,  1161,  1167,  1168,  1170,  1183,  1184,  1197,  1217,  1224,  1228,
             1272,  1276,  1309,  1323,  1347,  1367,  1377,  1404,  1473,  1475,  1486,  1509,  1537,  1544,  1546,  1553,
             1555,  1576,  1589,  1594,  1600,  1602,  1616,  1625,  1636,  1638,  1665,  1667,  1672,  1685,  1706,  1722,
             1737,  1755,  1816,  1831,  1850,  1856,  1862,  1874,  1901,  1932,  1950,  1971,  2011,  2032,  2052,  2063,
             2077,  2079,  2091,  2095,  2172,  2192,  2207,  2208,  2224,  2230,  2247,  2277,  2308,  2345,  2356,  2389,
             2403,  2424,  2501,  2504,  2506,  2520,  2570,  2593,  2616,  2624,  2630,  2646,  2669,  2700,  2714,  2746,
             2754,  2795,  2824,  2835,  2839,  2874,  2882,  2905,  2984,  3028,  3042,  3092,  3108,  3110,  3124,  3153,
             3185,  3215,  3252,  3288,  3294,  3364,  3397,  3434,  3483,  3523,  3537,  3587,  3589,  3591,  3592,  3610,
             3626,  3670,  3680,  3722,  3749,  3754,  3776,  3789,  3803,  3824,  3857,  3873,  3904,  3906,  3924,  3992,
        };
    uint32_t * kgrid_q3xs = (uint32_t*)std::malloc(grid_size*sizeof(uint32_t));
    for (int k = 0; k < grid_size; ++k) {
        uint32_t v = kgrid_256[k];
        uint32_t g = 0;
        uint8_t * pos = (uint8_t *)&g;
        for (int i = 0; i < 4; ++i) { int l = (v >> 3*i) & 0x7; pos[i] = (uint8_t)(2*l + 1); }
        kgrid_q3xs[k] = g;
    }
    int * kmap_q3xs = (int*)std::malloc(kmap_size*sizeof(int));
    for(int i=0;i<kmap_size;++i) kmap_q3xs[i]=-1;
    for (int i = 0; i < grid_size; ++i) { const uint8_t * aux8 = (const uint8_t *)&kgrid_q3xs[i]; uint16_t index = 0; for (int k=0; k<4; ++k) { uint16_t q = (aux8[k] - 1)/2; index |= (q << 3*k); } kmap_q3xs[index] = i; }
    int * n_per_i = (int *)std::malloc(kmap_size*sizeof(int));
    int num_neighbors = 0, num_not_in_map = 0;
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[4];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q3xs[i] >= 0) { n_per_i[i] = 0; continue; }
            ++num_not_in_map;
            for (int k = 0; k < 4; ++k) { int l = (i >> 3*k) & 0x7; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q3xs + j); int d2 = 0; for (int k = 0; k < 4; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            std::vector<std::pair<int,int>> dv(grid_size); for(int j=0;j<grid_size;++j){ dv[j]={dist2[2*j], dist2[2*j+1]}; } std::sort(dv.begin(),dv.end()); for(int j=0;j<grid_size;++j){ dist2[2*j]=dv[j].first; dist2[2*j+1]=dv[j].second; }
            int n = 0; int d2 = dist2[0]; int nhave = 1; int nwant = 2;
            for (int j = 0; j < grid_size; ++j) { if (dist2[2*j] > d2) { if (nhave == nwant) break; d2 = dist2[2*j]; ++nhave; } ++n; }
            n_per_i[i] = n; num_neighbors += n;
        }
        std::free(dist2);
    }
    uint16_t * kneighbors_q3xs = (uint16_t *)std::malloc((num_neighbors + num_not_in_map)*sizeof(uint16_t));
    int * offsets = (int *)std::malloc(kmap_size*sizeof(int));
    int counter = 0; for (int i = 0; i < kmap_size; ++i) { if (kmap_q3xs[i] >= 0) { offsets[i] = -1; continue; } offsets[i] = counter; counter += 1 + n_per_i[i]; }
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[4];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q3xs[i] >= 0) continue;
            for (int k = 0; k < 4; ++k) { int l = (i >> 3*k) & 0x7; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q3xs + j); int d2 = 0; for (int k = 0; k < 4; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            std::vector<std::pair<int,int>> dv(grid_size); for(int j=0;j<grid_size;++j){ dv[j]={dist2[2*j], dist2[2*j+1]}; } std::sort(dv.begin(),dv.end()); for(int j=0;j<grid_size;++j){ dist2[2*j]=dv[j].first; dist2[2*j+1]=dv[j].second; }
            int n = n_per_i[i]; int off = offsets[i]; kneighbors_q3xs[off] = (uint16_t)n; for (int j = 0; j < n; ++j) kneighbors_q3xs[off + 1 + j] = (uint16_t)dist2[2*j+1];
        }
        std::free(dist2);
    }
    std::free(n_per_i); std::free(offsets);
    g_iq3_256.grid = kgrid_q3xs; g_iq3_256.map = kmap_q3xs; g_iq3_256.neighbours = kneighbors_q3xs; g_iq3_256.inited=true;
}

static int iq3_find_best_neighbour(const uint16_t * GGML_RESTRICT neighbours, const uint32_t * GGML_RESTRICT grid,
        const float * GGML_RESTRICT xval, const float * GGML_RESTRICT weight, float scale, int8_t * GGML_RESTRICT L) {
    int num_neighbors = neighbours[0];
    float best_d2 = 1e30f; int grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const int8_t * pg = (const int8_t *)(grid + neighbours[j]);
        float d2 = 0; for (int i = 0; i < 4; ++i) { float q = (float)pg[i]; float diff = scale*q - xval[i]; d2 += weight[i]*diff*diff; }
        if (d2 < best_d2) { best_d2 = d2; grid_index = neighbours[j]; }
    }
    const int8_t * pg = (const int8_t *)(grid + grid_index);
    for (int i = 0; i < 4; ++i) L[i] = (int8_t)((pg[i] - 1)/2);
    return grid_index;
}

static constexpr float kGroupMaxEpsIq3Xxs = 1e-8f;

static void quantize_row_iq3_xxs_impl(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t n) {
    iq3xs_init_impl_256();
    const uint32_t * kgrid_q3xs      = g_iq3_256.grid;
    const int      * kmap_q3xs       = g_iq3_256.map;
    const uint16_t * kneighbors_q3xs = g_iq3_256.neighbours;
    const int kMaxQ = 8;
    const int64_t nbl = n/QK_K;
    block_iq3_xxs * y = (block_iq3_xxs*)vy;
    float scales[QK_K/32]; float weight[32]; float xval[32]; int8_t L[32]; int8_t Laux[32]; float waux[32];
    bool is_on_grid[8]; bool is_on_grid_aux[8]; uint8_t block_signs[8]; uint8_t q3[3*(QK_K/8)+QK_K/32];
    uint32_t * scales_and_signs = (uint32_t *)(q3 + QK_K/4);
    for (int ibl = 0; ibl < nbl; ++ibl) {
        y[ibl].d = fp32_to_fp16(0.f); std::memset(q3, 0, sizeof(q3)); float max_scale = 0;
        const float * xbl = x + QK_K*ibl;
        float sumx2 = 0; for (int i = 0; i < (int)QK_K; ++i) sumx2 += xbl[i]*xbl[i]; (void)sumx2;
        for (int ib = 0; ib < (int)(QK_K/32); ++ib) {
            const float * xb = xbl + 32*ib;
            for (int i = 0; i < 32; ++i) weight[i] = xb[i]*xb[i];
            for (int i = 0; i < 32; ++i) waux[i] = std::sqrt(weight[i]);
            for (int k = 0; k < 4; ++k) {
                int nflip = 0; uint8_t sgn = 0;
                for (int i = 0; i < 8; ++i) { if (xb[8*k + i] >= 0) xval[8*k + i] = xb[8*k + i]; else { xval[8*k + i] = -xb[8*k + i]; ++nflip; sgn |= (uint8_t)(1 << i); } }
                if (nflip%2) { int imin = 0; float minv = weight[8*k+imin]*xb[8*k+imin]*xb[8*k+imin]; for (int i = 1; i < 8; ++i) { float ax = weight[8*k+i]*xb[8*k+i]*xb[8*k+i]; if (ax < minv) { minv = ax; imin = i; } } xval[8*k+imin] = -xval[8*k+imin]; sgn ^= (uint8_t)(1 << imin); }
                block_signs[k] = sgn & 127;
            }
            float maxv = xval[0]; for (int i = 1; i < 32; ++i) maxv = std::max(maxv, xval[i]); std::memset(L, 0, 32);
            if (maxv < kGroupMaxEpsIq3Xxs) { scales[ib] = 0; continue; }
            float best = 0; float scale = maxv/(2*kMaxQ-1); for (int k = 0; k < 8; ++k) is_on_grid[k] = true;
            for (int is = -15; is <= 15; ++is) {
                float id = (2*kMaxQ-1+is*0.2f)/maxv; float this_scale = 1/id;
                for (int k = 0; k < 8; ++k) {
                    for (int i = 0; i < 4; ++i) { int l = nearest_int(0.5f*(id*xval[4*k+i]-1)); Laux[4*k+i] = (int8_t)std::max(0, std::min(kMaxQ-1, l)); }
                    uint16_t u = 0; for (int i = 0; i < 4; ++i) u |= (uint16_t)(Laux[4*k+i] << 3*i);
                    int grid_index = kmap_q3xs[u]; is_on_grid_aux[k] = true;
                    if (grid_index < 0) { is_on_grid_aux[k] = false; const uint16_t * neighbours = kneighbors_q3xs - kmap_q3xs[u] - 1; grid_index = iq3_find_best_neighbour(neighbours, kgrid_q3xs, xval + 4*k, waux + 4*k, this_scale, Laux + 4*k); }
                }
                float sumqx = 0, sumq2 = 0; for (int i = 0; i < 32; ++i) { float w = weight[i]; float q = 2*Laux[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0 && sumqx*sumqx > best*sumq2) { scale = sumqx/sumq2; best = scale*sumqx; for (int i = 0; i < 32; ++i) L[i] = Laux[i]; for (int k = 0; k < 8; ++k) is_on_grid[k] = is_on_grid_aux[k]; }
            }
            int n_not_ongrid = 0; for (int k = 0; k < 8; ++k) if (!is_on_grid[k]) ++n_not_ongrid;
            if (n_not_ongrid > 0 && scale > 0) {
                float id = 1/scale;
                for (int k = 0; k < 8; ++k) {
                    if (is_on_grid[k]) continue;
                    uint16_t u = 0; for (int i = 0; i < 4; ++i) { int l = nearest_int(0.5f*(id*xval[4*k+i]-1)); l = std::max(0, std::min(kMaxQ-1, l)); u |= (uint16_t)(l << 3*i); }
                    int grid_index = kmap_q3xs[u];
                    if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q3xs - kmap_q3xs[u] - 1; grid_index = iq3_find_best_neighbour(neighbours, kgrid_q3xs, xval + 4*k, waux + 4*k, scale, L + 4*k); }
                    const int8_t * pg = (const int8_t *)(kgrid_q3xs + grid_index);
                    for (int i = 0; i < 4; ++i) L[4*k+i] = (int8_t)((pg[i] - 1)/2);
                }
                float sumqx = 0, sumq2 = 0; for (int i = 0; i < 32; ++i) { float w = weight[i]; float q = 2*L[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0) scale = sumqx/sumq2;
            }
            if (scale < 0) { scale = -scale; for (int k = 0; k < 4; ++k) block_signs[k] = (~block_signs[k]) & 127; }
            for (int k = 0; k < 8; ++k) {
                uint16_t u = 0; for (int i = 0; i < 4; ++i) u |= (uint16_t)(L[4*k+i] << 3*i);
                int grid_index = kmap_q3xs[u];
                if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q3xs - kmap_q3xs[u] - 1; grid_index = iq3_find_best_neighbour(neighbours, kgrid_q3xs, xval + 4*k, waux + 4*k, scale > 0 ? scale : 1.0f, L + 4*k); }
                q3[8*ib+k] = (uint8_t)grid_index;
            }
            scales_and_signs[ib] = (uint32_t)block_signs[0] | ((uint32_t)block_signs[1] << 7) | ((uint32_t)block_signs[2] << 14) | ((uint32_t)block_signs[3] << 21);
            if (scale < 0) scale = 0;
            scales[ib] = scale; max_scale = std::max(max_scale, scale);
        }
        if (!max_scale) { std::memset(y[ibl].qs, 0, 3*QK_K/8+QK_K/32); y[ibl].d = fp32_to_fp16(0.f); continue; }
        float d = max_scale/31; y[ibl].d = fp32_to_fp16(d * 1.0125f); float id = 1/d;
        for (int ib = 0; ib < (int)(QK_K/32); ++ib) { int l = nearest_int(0.5f*(id*scales[ib]-1)); l = std::max(0, std::min(15, l)); scales_and_signs[ib] |= ((uint32_t)l << 28); }
        std::memcpy(y[ibl].qs, q3, 3*QK_K/8);
    }
}


static Iq2Data g_iq1s;

static void iq1s_init_impl() {
    if (g_iq1s.inited) return;
    const int grid_size = 2048;
    const int kmap_size = 65536;
    static const uint16_t kgrid_1bit_2048[2048] = {
                0,     2,     5,     8,    10,    17,    21,    32,    34,    40,    42,    69,    81,    84,    86,   101,
              128,   130,   136,   138,   149,   160,   162,   168,   170,   260,   261,   273,   276,   278,   281,   282,
              293,   321,   326,   329,   338,   341,   346,   353,   356,   358,   360,   389,   401,   404,   406,   421,
              512,   514,   520,   522,   533,   544,   546,   552,   554,   581,   593,   601,   612,   617,   640,   642,
              648,   650,   657,   661,   665,   672,   674,   680,   682,  1041,  1044,  1046,  1061,  1089,  1097,  1109,
             1114,  1124,  1125,  1169,  1177,  1189,  1281,  1284,  1285,  1286,  1301,  1304,  1306,  1321,  1344,  1349,
             1354,  1360,  1361,  1364,  1365,  1366,  1369,  1376,  1378,  1381,  1384,  1386,  1409,  1425,  1429,  1432,
             1434,  1441,  1444,  1445,  1446,  1449,  1556,  1561,  1601,  1604,  1616,  1618,  1621,  1624,  1632,  1633,
             1638,  1641,  1669,  1681,  1684,  1689,  2048,  2050,  2056,  2058,  2069,  2080,  2082,  2088,  2090,  2117,
             2129,  2134,  2149,  2176,  2178,  2184,  2186,  2197,  2208,  2210,  2216,  2218,  2309,  2321,  2324,  2329,
             2340,  2341,  2369,  2384,  2385,  2389,  2401,  2404,  2409,  2449,  2452,  2454,  2457,  2469,  2560,  2562,
             2568,  2570,  2581,  2592,  2594,  2600,  2602,  2629,  2641,  2649,  2657,  2661,  2688,  2690,  2693,  2696,
             2698,  2709,  2720,  2722,  2728,  2730,  4112,  4113,  4116,  4121,  4132,  4133,  4161,  4164,  4176,  4181,
             4184,  4193,  4196,  4197,  4201,  4241,  4244,  4246,  4257,  4261,  4353,  4356,  4358,  4361,  4368,  4370,
             4373,  4376,  4385,  4388,  4393,  4421,  4426,  4432,  4433,  4434,  4436,  4437,  4438,  4441,  4448,  4453,
             4484,  4498,  4501,  4513,  4516,  4625,  4628,  4630,  4645,  4672,  4678,  4681,  4690,  4693,  4696,  4698,
             4708,  4710,  4741,  4753,  4756,  4758,  4773,  5121,  5126,  5129,  5140,  5141,  5144,  5145,  5153,  5158,
             5185,  5189,  5190,  5192,  5194,  5201,  5204,  5205,  5206,  5209,  5218,  5221,  5224,  5252,  5257,  5264,
             5268,  5269,  5272,  5273,  5274,  5281,  5284,  5285,  5289,  5378,  5381,  5386,  5393,  5396,  5397,  5398,
             5401,  5408,  5410,  5413,  5416,  5418,  5441,  5444,  5445,  5446,  5457,  5458,  5460,  5461,  5462,  5465,
             5466,  5473,  5476,  5477,  5478,  5481,  5504,  5506,  5508,  5509,  5512,  5514,  5520,  5521,  5524,  5525,
             5526,  5529,  5530,  5536,  5538,  5541,  5633,  5636,  5637,  5638,  5653,  5654,  5656,  5658,  5665,  5670,
             5696,  5698,  5700,  5701,  5704,  5706,  5713,  5717,  5718,  5720,  5721,  5729,  5732,  5733,  5736,  5737,
             5738,  5766,  5770,  5778,  5781,  5796,  5801,  6161,  6166,  6181,  6209,  6212,  6214,  6217,  6224,  6229,
             6232,  6234,  6240,  6241,  6244,  6246,  6249,  6277,  6289,  6292,  6309,  6416,  6418,  6421,  6426,  6433,
             6437,  6466,  6468,  6469,  6472,  6481,  6484,  6485,  6486,  6489,  6490,  6496,  6501,  6506,  6537,  6545,
             6546,  6549,  6552,  6561,  6566,  6569,  6665,  6678,  6692,  6694,  6724,  6726,  6729,  6736,  6738,  6741,
             6744,  6753,  6758,  6761,  6789,  6801,  6806,  6810,  8192,  8194,  8200,  8202,  8213,  8224,  8226,  8229,
             8232,  8234,  8261,  8273,  8281,  8289,  8293,  8320,  8322,  8328,  8330,  8341,  8352,  8354,  8357,  8360,
             8362,  8453,  8465,  8468,  8473,  8485,  8514,  8516,  8521,  8533,  8536,  8538,  8545,  8548,  8549,  8550,
             8581,  8592,  8598,  8601,  8613,  8705,  8712,  8714,  8721,  8725,  8736,  8738,  8744,  8746,  8773,  8785,
             8790,  8793,  8805,  8833,  8840,  8842,  8849,  8853,  8864,  8866,  8872,  8874,  9221,  9236,  9238,  9241,
             9253,  9284,  9285,  9286,  9289,  9298,  9301,  9304,  9306,  9318,  9349,  9361,  9364,  9369,  9377,  9381,
             9481,  9493,  9505,  9513,  9536,  9541,  9544,  9553,  9556,  9557,  9561,  9570,  9573,  9576,  9609,  9616,
             9620,  9621,  9624,  9626,  9633,  9636,  9638,  9641,  9733,  9744,  9746,  9753,  9765,  9793,  9801,  9813,
             9824,  9825,  9833,  9860,  9862,  9872,  9882, 10240, 10242, 10248, 10250, 10261, 10272, 10274, 10280, 10282,
            10309, 10321, 10324, 10341, 10368, 10370, 10376, 10378, 10400, 10402, 10408, 10410, 10505, 10513, 10516, 10521,
            10533, 10566, 10569, 10578, 10581, 10593, 10596, 10598, 10601, 10629, 10640, 10646, 10649, 10660, 10661, 10752,
            10754, 10760, 10762, 10784, 10786, 10792, 10794, 10821, 10833, 10838, 10841, 10853, 10880, 10882, 10888, 10890,
            10901, 10912, 10914, 10920, 10922, 16389, 16401, 16406, 16421, 16457, 16466, 16469, 16472, 16474, 16481, 16484,
            16486, 16532, 16537, 16545, 16550, 16640, 16641, 16644, 16646, 16649, 16658, 16661, 16662, 16664, 16666, 16673,
            16678, 16681, 16709, 16712, 16714, 16721, 16724, 16725, 16726, 16729, 16730, 16741, 16744, 16746, 16769, 16772,
            16774, 16784, 16786, 16789, 16800, 16801, 16802, 16901, 16913, 16916, 16918, 16933, 16961, 16978, 16981, 16986,
            16996, 17001, 17033, 17044, 17061, 17409, 17429, 17433, 17449, 17477, 17480, 17482, 17489, 17492, 17493, 17494,
            17505, 17506, 17509, 17512, 17514, 17537, 17542, 17545, 17552, 17554, 17557, 17568, 17569, 17577, 17665, 17666,
            17669, 17674, 17681, 17684, 17685, 17686, 17689, 17696, 17701, 17706, 17729, 17732, 17733, 17734, 17737, 17744,
            17745, 17748, 17749, 17750, 17752, 17753, 17761, 17764, 17765, 17766, 17769, 17794, 17796, 17797, 17800, 17809,
            17812, 17813, 17814, 17817, 17818, 17829, 17832, 17834, 17921, 17925, 17929, 17940, 17941, 17944, 17946, 17953,
            17956, 17961, 17984, 17986, 17989, 17992, 18000, 18001, 18002, 18005, 18006, 18009, 18018, 18021, 18024, 18049,
            18053, 18058, 18068, 18069, 18081, 18084, 18086, 18437, 18449, 18453, 18458, 18469, 18498, 18505, 18512, 18517,
            18520, 18529, 18532, 18534, 18537, 18565, 18577, 18580, 18582, 18585, 18597, 18689, 18693, 18694, 18698, 18704,
            18708, 18709, 18712, 18721, 18724, 18726, 18752, 18757, 18762, 18769, 18770, 18772, 18773, 18774, 18777, 18784,
            18786, 18789, 18790, 18794, 18822, 18825, 18834, 18837, 18838, 18840, 18849, 18852, 18854, 18857, 18966, 19012,
            19014, 19017, 19029, 19032, 19034, 19044, 19049, 19092, 19109, 20481, 20484, 20485, 20486, 20489, 20498, 20501,
            20506, 20513, 20516, 20521, 20544, 20549, 20552, 20561, 20564, 20565, 20566, 20569, 20581, 20584, 20614, 20617,
            20629, 20632, 20640, 20641, 20646, 20649, 20741, 20744, 20745, 20746, 20753, 20756, 20757, 20758, 20760, 20761,
            20768, 20773, 20774, 20776, 20778, 20801, 20804, 20805, 20806, 20809, 20816, 20817, 20818, 20820, 20821, 20822,
            20824, 20825, 20826, 20833, 20836, 20837, 20838, 20841, 20866, 20869, 20881, 20884, 20885, 20886, 20889, 20896,
            20901, 20906, 20993, 20998, 21010, 21013, 21018, 21025, 21028, 21058, 21061, 21066, 21073, 21076, 21077, 21078,
            21081, 21090, 21093, 21125, 21136, 21138, 21141, 21145, 21146, 21156, 21508, 21509, 21521, 21524, 21525, 21526,
            21528, 21529, 21537, 21541, 21544, 21546, 21569, 21572, 21573, 21574, 21577, 21578, 21584, 21585, 21588, 21589,
            21590, 21592, 21593, 21594, 21601, 21602, 21604, 21605, 21606, 21609, 21632, 21640, 21642, 21649, 21652, 21653,
            21654, 21657, 21665, 21668, 21669, 21674, 21761, 21762, 21764, 21765, 21766, 21769, 21776, 21777, 21778, 21780,
            21781, 21782, 21785, 21786, 21793, 21796, 21797, 21798, 21801, 21824, 21825, 21826, 21828, 21829, 21830, 21832,
            21833, 21840, 21841, 21842, 21844, 21845, 21846, 21848, 21849, 21850, 21856, 21857, 21860, 21861, 21862, 21864,
            21865, 21866, 21889, 21892, 21893, 21897, 21898, 21904, 21905, 21908, 21909, 21910, 21912, 21913, 21921, 21924,
            21925, 21926, 21929, 22016, 22017, 22018, 22020, 22022, 22024, 22025, 22033, 22036, 22037, 22040, 22041, 22048,
            22049, 22050, 22052, 22053, 22054, 22056, 22057, 22081, 22085, 22086, 22088, 22089, 22090, 22096, 22097, 22098,
            22100, 22101, 22102, 22104, 22105, 22106, 22113, 22116, 22117, 22121, 22146, 22149, 22150, 22152, 22153, 22154,
            22161, 22165, 22170, 22178, 22181, 22182, 22184, 22185, 22532, 22533, 22534, 22537, 22544, 22549, 22552, 22561,
            22570, 22597, 22600, 22602, 22609, 22612, 22613, 22614, 22616, 22617, 22624, 22626, 22628, 22629, 22658, 22665,
            22672, 22674, 22677, 22680, 22689, 22697, 22785, 22786, 22789, 22794, 22801, 22804, 22805, 22806, 22809, 22821,
            22849, 22852, 22853, 22854, 22857, 22864, 22865, 22866, 22868, 22869, 22870, 22872, 22873, 22874, 22881, 22884,
            22885, 22886, 22889, 22913, 22917, 22921, 22929, 22932, 22933, 22934, 22936, 22937, 22949, 23044, 23048, 23061,
            23066, 23072, 23077, 23078, 23081, 23109, 23112, 23113, 23121, 23125, 23126, 23128, 23129, 23138, 23141, 23144,
            23146, 23169, 23178, 23186, 23189, 23190, 23192, 23194, 23201, 24581, 24596, 24598, 24601, 24613, 24644, 24656,
            24661, 24662, 24664, 24666, 24673, 24676, 24678, 24681, 24705, 24726, 24741, 24833, 24836, 24838, 24841, 24850,
            24853, 24865, 24866, 24870, 24873, 24901, 24905, 24913, 24917, 24918, 24921, 24933, 24934, 24938, 24964, 24970,
            24978, 24981, 24993, 24998, 25001, 25105, 25110, 25113, 25152, 25153, 25158, 25173, 25174, 25176, 25184, 25221,
            25233, 25238, 25253, 25617, 25618, 25621, 25622, 25626, 25633, 25638, 25641, 25664, 25666, 25669, 25672, 25674,
            25681, 25684, 25685, 25686, 25689, 25690, 25696, 25698, 25701, 25732, 25733, 25737, 25744, 25746, 25748, 25749,
            25750, 25752, 25754, 25761, 25764, 25769, 25861, 25864, 25866, 25873, 25877, 25878, 25881, 25924, 25925, 25926,
            25929, 25936, 25937, 25940, 25941, 25942, 25945, 25953, 25956, 25957, 25958, 25961, 25990, 25993, 25994, 26001,
            26005, 26006, 26009, 26010, 26018, 26021, 26022, 26024, 26114, 26121, 26133, 26144, 26150, 26152, 26153, 26176,
            26181, 26184, 26186, 26193, 26196, 26197, 26198, 26200, 26202, 26208, 26213, 26216, 26240, 26242, 26245, 26250,
            26260, 26262, 26264, 26265, 26272, 26276, 26278, 26282, 26646, 26649, 26661, 26689, 26706, 26709, 26714, 26721,
            26729, 26757, 26769, 26776, 26790, 26881, 26884, 26896, 26901, 26913, 26916, 26918, 26921, 26944, 26945, 26949,
            26950, 26952, 26961, 26964, 26965, 26966, 26969, 26976, 26981, 26986, 27010, 27012, 27018, 27029, 27041, 27044,
            27045, 27049, 27153, 27158, 27160, 27201, 27204, 27209, 27216, 27221, 27224, 27226, 27236, 27237, 27241, 27270,
            27284, 27288, 27290, 27302, 32768, 32770, 32776, 32778, 32800, 32802, 32808, 32810, 32837, 32848, 32849, 32852,
            32854, 32857, 32869, 32896, 32898, 32904, 32906, 32917, 32928, 32930, 32936, 32938, 33029, 33041, 33044, 33046,
            33049, 33061, 33089, 33092, 33097, 33104, 33106, 33109, 33110, 33112, 33113, 33124, 33126, 33129, 33157, 33161,
            33172, 33174, 33177, 33189, 33280, 33282, 33288, 33290, 33301, 33312, 33314, 33320, 33322, 33361, 33364, 33369,
            33381, 33408, 33410, 33416, 33418, 33429, 33440, 33442, 33448, 33450, 33812, 33817, 33857, 33860, 33873, 33877,
            33882, 33889, 33892, 33897, 33940, 33945, 34049, 34057, 34066, 34069, 34074, 34086, 34089, 34112, 34113, 34117,
            34120, 34129, 34132, 34133, 34134, 34137, 34138, 34149, 34150, 34152, 34154, 34177, 34180, 34182, 34185, 34192,
            34194, 34197, 34200, 34214, 34321, 34326, 34329, 34341, 34369, 34372, 34377, 34378, 34384, 34389, 34393, 34394,
            34401, 34406, 34410, 34437, 34449, 34458, 34468, 34816, 34818, 34824, 34826, 34837, 34848, 34850, 34856, 34858,
            34881, 34885, 34897, 34900, 34905, 34917, 34921, 34944, 34946, 34952, 34954, 34965, 34976, 34978, 34984, 34986,
            35077, 35078, 35089, 35092, 35094, 35109, 35137, 35140, 35142, 35145, 35152, 35154, 35157, 35162, 35169, 35172,
            35205, 35222, 35225, 35237, 35328, 35330, 35336, 35338, 35349, 35360, 35362, 35368, 35370, 35397, 35409, 35412,
            35414, 35456, 35458, 35464, 35466, 35477, 35488, 35490, 35496, 35498, 36869, 36881, 36886, 36888, 36889, 36901,
            36929, 36934, 36937, 36949, 36952, 36954, 36969, 36970, 36997, 37009, 37012, 37014, 37017, 37029, 37121, 37124,
            37126, 37129, 37136, 37141, 37144, 37146, 37153, 37156, 37158, 37161, 37184, 37189, 37200, 37201, 37204, 37205,
            37206, 37209, 37218, 37221, 37252, 37254, 37266, 37269, 37272, 37281, 37284, 37286, 37289, 37381, 37393, 37396,
            37401, 37413, 37444, 37446, 37449, 37456, 37458, 37461, 37464, 37478, 37481, 37509, 37524, 37526, 37545, 37889,
            37892, 37894, 37904, 37909, 37912, 37926, 37952, 37962, 37969, 37972, 37973, 37974, 37976, 37977, 37984, 37985,
            37986, 37989, 38020, 38022, 38034, 38036, 38037, 38040, 38049, 38057, 38144, 38149, 38152, 38154, 38160, 38161,
            38164, 38165, 38166, 38169, 38177, 38181, 38185, 38186, 38209, 38212, 38213, 38214, 38217, 38224, 38225, 38226,
            38228, 38229, 38230, 38232, 38233, 38234, 38241, 38244, 38245, 38246, 38249, 38273, 38277, 38280, 38289, 38290,
            38292, 38293, 38294, 38297, 38298, 38304, 38306, 38309, 38312, 38314, 38401, 38404, 38416, 38421, 38425, 38432,
            38438, 38441, 38469, 38472, 38473, 38481, 38482, 38485, 38486, 38489, 38501, 38504, 38530, 38532, 38537, 38538,
            38546, 38548, 38549, 38564, 38566, 38569, 38917, 38934, 38937, 38949, 38977, 38982, 38992, 38994, 38997, 38998,
            39002, 39012, 39013, 39045, 39057, 39062, 39065, 39077, 39172, 39174, 39177, 39184, 39186, 39189, 39192, 39194,
            39200, 39201, 39204, 39206, 39232, 39234, 39237, 39240, 39242, 39249, 39252, 39253, 39254, 39257, 39266, 39269,
            39270, 39274, 39297, 39300, 39312, 39314, 39317, 39322, 39329, 39334, 39429, 39445, 39461, 39492, 39494, 39497,
            39504, 39509, 39512, 39521, 39557, 39569, 39572, 39573, 39574, 40960, 40962, 40968, 40970, 40981, 40992, 40994,
            41000, 41002, 41029, 41041, 41044, 41046, 41049, 41088, 41090, 41096, 41098, 41109, 41120, 41122, 41128, 41130,
            41221, 41225, 41233, 41236, 41238, 41241, 41242, 41286, 41289, 41297, 41301, 41304, 41306, 41313, 41316, 41349,
            41360, 41362, 41366, 41369, 41474, 41480, 41482, 41488, 41497, 41506, 41512, 41514, 41541, 41553, 41558, 41561,
            41573, 41600, 41602, 41608, 41610, 41621, 41632, 41634, 41640, 41642, 42009, 42021, 42049, 42052, 42064, 42068,
            42069, 42072, 42074, 42081, 42085, 42086, 42088, 42089, 42117, 42246, 42249, 42256, 42258, 42261, 42264, 42278,
            42281, 42306, 42309, 42321, 42324, 42325, 42326, 42329, 42341, 42346, 42369, 42372, 42373, 42374, 42377, 42386,
            42389, 42392, 42501, 42513, 42518, 42522, 42529, 42533, 42564, 42566, 42570, 42578, 42581, 42582, 42584, 42592,
            42594, 42630, 42640, 42645, 42646, 42649, 42657, 42660, 42662, 43008, 43010, 43016, 43018, 43040, 43042, 43048,
            43050, 43089, 43092, 43094, 43097, 43136, 43138, 43144, 43146, 43157, 43168, 43170, 43176, 43178, 43269, 43284,
            43289, 43297, 43301, 43329, 43344, 43349, 43354, 43361, 43366, 43369, 43408, 43414, 43520, 43522, 43528, 43530,
            43552, 43554, 43560, 43562, 43601, 43604, 43606, 43648, 43650, 43656, 43658, 43669, 43680, 43682, 43688, 43690,
        };
    uint64_t * kgrid_q2xs = (uint64_t*)std::malloc(grid_size*sizeof(uint64_t));
    for (int k = 0; k < grid_size; ++k) { uint64_t v=kgrid_1bit_2048[k]; kgrid_q2xs[k]=0; uint8_t* aux8=(uint8_t*)&kgrid_q2xs[k]; for(int i=0;i<8;++i){ uint16_t qv=(v>>(2*i))&3; aux8[i]=(uint8_t)(2*qv+1); } }
    int * kmap_q2xs = (int*)std::malloc(kmap_size*sizeof(int));
    for(int i=0;i<kmap_size;++i) kmap_q2xs[i]=-1;
    for (int i = 0; i < grid_size; ++i) { const uint8_t * aux8 = (const uint8_t *)&kgrid_q2xs[i]; uint16_t index = 0; for (int k=0; k<8; ++k) { uint16_t qv = (aux8[k] - 1)/2; index |= (qv << 2*k); } kmap_q2xs[index] = i; }
    int * n_per_i = (int *)std::malloc(kmap_size*sizeof(int));
    int num_neighbors = 0, num_not_in_map = 0;
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) { n_per_i[i] = 0; continue; }
            ++num_not_in_map;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q2xs + j); int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            std::vector<std::pair<int,int>> dv(grid_size); for(int j=0;j<grid_size;++j){ dv[j]={dist2[2*j], dist2[2*j+1]}; } std::sort(dv.begin(),dv.end()); for(int j=0;j<grid_size;++j){ dist2[2*j]=dv[j].first; dist2[2*j+1]=dv[j].second; }
            int n = 0; int d2 = dist2[0]; int nhave = 1; int nwant = 3; // IQ1_S uses nwant=3
            for (int j = 0; j < grid_size; ++j) { if (dist2[2*j] > d2) { if (nhave == nwant) break; d2 = dist2[2*j]; ++nhave; } ++n; }
            n_per_i[i] = n; num_neighbors += n;
        }
        std::free(dist2);
    }
    uint16_t * kneighbors_q2xs = (uint16_t *)std::malloc((num_neighbors + num_not_in_map)*sizeof(uint16_t));
    int * offsets = (int *)std::malloc(kmap_size*sizeof(int));
    int counter = 0; for (int i = 0; i < kmap_size; ++i) { if (kmap_q2xs[i] >= 0) { offsets[i] = -1; continue; } offsets[i] = counter; counter += 1 + n_per_i[i]; }
    {
        int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int));
        int8_t pos[8];
        for (int i = 0; i < kmap_size; ++i) {
            if (kmap_q2xs[i] >= 0) continue;
            for (int k = 0; k < 8; ++k) { int l = (i >> 2*k) & 0x3; pos[k] = (int8_t)(2*l + 1); }
            for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q2xs + j); int d2 = 0; for (int k = 0; k < 8; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; }
            std::vector<std::pair<int,int>> dv(grid_size); for(int j=0;j<grid_size;++j){ dv[j]={dist2[2*j], dist2[2*j+1]}; } std::sort(dv.begin(),dv.end()); for(int j=0;j<grid_size;++j){ dist2[2*j]=dv[j].first; dist2[2*j+1]=dv[j].second; }
            int n = n_per_i[i]; int off = offsets[i]; kneighbors_q2xs[off] = (uint16_t)n; for (int j = 0; j < n; ++j) kneighbors_q2xs[off + 1 + j] = (uint16_t)dist2[2*j+1];
        }
        std::free(dist2);
    }
    std::free(n_per_i); std::free(offsets);
    g_iq1s.grid = kgrid_q2xs; g_iq1s.map = kmap_q2xs; g_iq1s.neighbours = kneighbors_q2xs; g_iq1s.inited=true;
}

static int iq1_sort_helper(const void * left, const void * right) {
    const float * l = (const float*)left; const float * r = (const float*)right;
    return *l < *r ? -1 : *l > *r ? 1 : 0;
}

static int iq1_find_best_neighbour2(const uint16_t * GGML_RESTRICT neighbours, const uint64_t * GGML_RESTRICT grid,
        const float * GGML_RESTRICT xval, const float * GGML_RESTRICT weight, float scale, const float * GGML_RESTRICT xg, int8_t * GGML_RESTRICT L, int ngrid) {
    int num_neighbors = neighbours[0];
    float best_score = 1e30f;
    int grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const int8_t * pg = (const int8_t *)(grid + neighbours[j]);
        float d2 = 0;
        for (int i = 0; i < 8; ++i) { float q = xg[(pg[i] - 1)/2]; float diff = scale*q - xval[i]; d2 += weight[i]*diff*diff; }
        if (d2 < best_score) { best_score = d2; grid_index = neighbours[j]; }
    }
    if (grid_index < 0) {
        for (int gi = 0; gi < ngrid; ++gi) {
            const int8_t * grid_i = (const int8_t *)(grid + gi);
            float d2 = 0;
            for (int j = 0; j < 8; ++j) { float q = xg[(grid_i[j] - 1)/2]; float diff = scale*q - xval[j]; d2 += weight[j]*diff*diff; }
            if (d2 < best_score) { best_score = d2; grid_index = gi; }
        }
    }
    const int8_t * pg = (const int8_t *)(grid + grid_index);
    for (int i = 0; i < 8; ++i) L[i] = (int8_t)((pg[i] - 1)/2);
    return grid_index;
}

#define IQ1S_BLOCK_SIZE 32
#define IQ1S_DELTA_F 0.125f

static void quantize_row_iq1_s_impl(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t n) {
    iq1s_init_impl();
    const uint64_t * kgrid_q2xs      = g_iq1s.grid;
    const int      * kmap_q2xs       = g_iq1s.map;
    const uint16_t * kneighbors_q2xs = g_iq1s.neighbours;
    block_iq1_s * y = (block_iq1_s*)vy;
    const int64_t nbl = n/QK_K;
    const int block_size = IQ1S_BLOCK_SIZE;
    const float x_p[3] = {-1 + IQ1S_DELTA_F,  IQ1S_DELTA_F, 1 + IQ1S_DELTA_F};
    const float x_m[3] = {-1 - IQ1S_DELTA_F, -IQ1S_DELTA_F, 1 - IQ1S_DELTA_F};

    float scales[QK_K/IQ1S_BLOCK_SIZE];
    float weight[IQ1S_BLOCK_SIZE];
    int8_t L[IQ1S_BLOCK_SIZE];
    float sumx[IQ1S_BLOCK_SIZE+1];
    float sumw[IQ1S_BLOCK_SIZE+1];
    float pairs[2*IQ1S_BLOCK_SIZE];
    uint16_t index[IQ1S_BLOCK_SIZE/8];
    int8_t shifts[QK_K/IQ1S_BLOCK_SIZE];
    int * idx = (int *)(pairs + 1);

    for (int ibl = 0; ibl < nbl; ++ibl) {
        y[ibl].d = fp32_to_fp16(0.f); std::memset(y[ibl].qs, 0, QK_K/8); std::memset(y[ibl].qh, 0, QK_K/16);
        float max_scale = 0;
        const float * xbl = x + QK_K*ibl;
        float sumx2 = 0; for (int i = 0; i < (int)QK_K; ++i) sumx2 += xbl[i]*xbl[i]; float sigma2 = 2*sumx2/QK_K;
        for (int ib = 0; ib < (int)(QK_K/block_size); ++ib) {
            const float * xb = xbl + block_size*ib;
            for (int i = 0; i < block_size; ++i) weight[i] = std::sqrt(sigma2 + xb[i]*xb[i]);
            float maxv = std::fabs(xb[0]); for (int i = 1; i < block_size; ++i) maxv = std::max(maxv, std::fabs(xb[i]));
            if (maxv < kGroupMaxEps) { scales[ib] = 0; shifts[ib] = 1; std::memset(L, 1, block_size); continue; }
            for (int j = 0; j < block_size; ++j) { pairs[2*j] = xb[j]; idx[2*j] = j; }
            qsort(pairs, block_size, 2*sizeof(float), iq1_sort_helper);
            { sumx[0] = sumw[0] = 0; for (int j = 0; j < block_size; ++j) { int i = idx[2*j]; sumx[j+1] = sumx[j] + weight[i]*xb[i]; sumw[j+1] = sumw[j] + weight[i]; } }
            float best_score = -1e30f, scale = maxv; int besti1 = -1, besti2 = -1, best_shift = 0;
            for (int i1 = 0; i1 <= block_size; ++i1) {
                for (int i2 = i1; i2 <= block_size; ++i2) {
                    float sumqx = (sumx[i1] - sumx[0])*x_p[0] + (sumx[i2] - sumx[i1])*x_p[1] + (sumx[block_size] - sumx[i2])*x_p[2];
                    float sumq2 = (sumw[i1] - sumw[0])*x_p[0]*x_p[0] + (sumw[i2] - sumw[i1])*x_p[1]*x_p[1] + (sumw[block_size] - sumw[i2])*x_p[2]*x_p[2];
                    if (sumq2 > 0 && sumqx*sumqx > best_score*sumq2) { scale = sumqx/sumq2; best_score = scale*sumqx; besti1 = i1; besti2 = i2; best_shift = 1; }
                    sumqx = (sumx[i1] - sumx[0])*x_m[0] + (sumx[i2] - sumx[i1])*x_m[1] + (sumx[block_size] - sumx[i2])*x_m[2];
                    sumq2 = (sumw[i1] - sumw[0])*x_m[0]*x_m[0] + (sumw[i2] - sumw[i1])*x_m[1]*x_m[1] + (sumw[block_size] - sumw[i2])*x_m[2]*x_m[2];
                    if (sumq2 > 0 && sumqx*sumqx > best_score*sumq2) { scale = sumqx/sumq2; best_score = scale*sumqx; besti1 = i1; besti2 = i2; best_shift = -1; }
                }
            }
            if (besti1 < 0 || besti2 < 0 || best_shift == 0) { scales[ib] = 0; shifts[ib] = 1; std::memset(L, 1, block_size); continue; }
            for (int j = 0; j < besti1; ++j) L[idx[2*j]] = 0;
            for (int j = besti1; j < besti2; ++j) L[idx[2*j]] = 1;
            for (int j = besti2; j < block_size; ++j) L[idx[2*j]] = 2;
            if (scale < 0) { for (int j = 0; j < block_size; ++j) L[j] = (int8_t)(2 - L[j]); scale = -scale; best_shift = -best_shift; }
            bool all_on_grid = true;
            const float * xx = best_shift == 1 ? x_p : x_m;
            for (int k = 0; k < block_size/8; ++k) {
                uint16_t u = 0; for (int j = 0; j < 8; ++j) u |= (uint16_t)(L[8*k+j] << 2*j);
                int grid_index = kmap_q2xs[u];
                if (grid_index < 0) { all_on_grid = false; const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq1_find_best_neighbour2(neighbours, kgrid_q2xs, xb + 8*k, weight + 8*k, scale, xx, L + 8*k, 2048); }
                index[k] = (uint16_t)grid_index;
            }
            if (!all_on_grid) {
                float sumqx = 0, sumq2 = 0;
                for (int k = 0; k < block_size/8; ++k) {
                    const int8_t * pg = (const int8_t *)(kgrid_q2xs + index[k]);
                    for (int j = 0; j < 8; ++j) { float w = weight[8*k + j]; float q = xx[(pg[j] - 1)/2]; sumqx += w*q*xb[8*k+j]; sumq2 += w*q*q; }
                }
                if (sumqx > 0 && sumq2 > 0) scale = sumqx/sumq2;
            }
            uint16_t h = 0;
            for (int k = 0; k < block_size/8; ++k) { y[ibl].qs[(block_size/8)*ib + k] = (uint8_t)(index[k] & 255); h |= (uint16_t)((index[k] >> 8) << 3*k); }
            y[ibl].qh[ib] = h;
            scales[ib] = scale; shifts[ib] = (int8_t)best_shift; max_scale = std::max(max_scale, scale);
        }
        if (!max_scale) continue;
        float d = max_scale/15; y[ibl].d = fp32_to_fp16(d*1.125f); float id = 1/d;
        for (int ib = 0; ib < (int)(QK_K/block_size); ++ib) { int l = nearest_int(0.5f*(id*scales[ib]-1)); l = std::max(0, std::min(7, l)); if (shifts[ib] == -1) l |= 8; y[ibl].qh[ib] |= (uint16_t)(l << 12); }
    }
}


#define IQ1M_BLOCK_SIZE 16

static void quantize_row_iq1_m_impl(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t n) {
    iq1s_init_impl(); // IQ1_M shares gindex=2 with IQ1_S
    const uint64_t * kgrid_q2xs      = g_iq1s.grid;
    const int      * kmap_q2xs       = g_iq1s.map;
    const uint16_t * kneighbors_q2xs = g_iq1s.neighbours;
    block_iq1_m * y = (block_iq1_m*)vy;
    const int64_t nbl = n/QK_K;
    const int block_size = IQ1M_BLOCK_SIZE;
    const float x_p[3] = {-1 + 0.125f,  0.125f, 1 + 0.125f};
    const float x_m[3] = {-1 - 0.125f, -0.125f, 1 - 0.125f};
    const uint8_t masks[4] = {0x00, 0x80, 0x08, 0x88};
    float scales[QK_K/IQ1M_BLOCK_SIZE];
    float weight[IQ1M_BLOCK_SIZE];
    int8_t L[IQ1M_BLOCK_SIZE];
    float pairs[2*IQ1M_BLOCK_SIZE];
    uint16_t index[IQ1M_BLOCK_SIZE/8];
    int8_t shifts[QK_K/IQ1M_BLOCK_SIZE];
    int * idx = (int *)(pairs + 1);
    float sumqx[4], sumq2[4];
    union { uint16_t f16; uint16_t u16; } scs; const float * xx;

    for (int ibl = 0; ibl < nbl; ++ibl) {
        std::memset(y[ibl].qs, 0, QK_K/8); std::memset(y[ibl].qh, 0, QK_K/16); std::memset(y[ibl].scales, 0, QK_K/32);
        float max_scale = 0;
        const float * xbl = x + QK_K*ibl;
        float sumx2 = 0; for (int i = 0; i < (int)QK_K; ++i) sumx2 += xbl[i]*xbl[i]; (void)sumx2;
        for (int ib = 0; ib < (int)(QK_K/block_size); ++ib) {
            const float * xb = xbl + block_size*ib;
            for (int i = 0; i < block_size; ++i) weight[i] = xb[i]*xb[i];
            float maxv = std::fabs(xb[0]); for (int i = 1; i < block_size; ++i) maxv = std::max(maxv, std::fabs(xb[i]));
            if (maxv < kGroupMaxEps) { scales[ib] = 0; shifts[ib] = 0; std::memset(L, 1, block_size); continue; }
            for (int j = 0; j < block_size; ++j) { pairs[2*j] = xb[j]; idx[2*j] = j; }
            qsort(pairs, block_size, 2*sizeof(float), iq1_sort_helper);
            float best_score = -1e30f, scale = maxv; int besti1 = -1, besti2 = -1, best_k = -1;
            {
                float px[2][IQ1M_BLOCK_SIZE+1]; float pw[2][IQ1M_BLOCK_SIZE+1];
                px[0][0]=px[1][0]=0; pw[0][0]=pw[1][0]=0;
                for (int j = 0; j < block_size; ++j) { const int ii = idx[2*j]; const int h = ii < block_size/2 ? 0 : 1; px[h][j+1]=px[h][j]+weight[ii]*xb[ii]; px[1-h][j+1]=px[1-h][j]; pw[h][j+1]=pw[h][j]+weight[ii]; pw[1-h][j+1]=pw[1-h][j]; }
                const float txs[2] = {px[0][block_size], px[1][block_size]}; const float tws[2] = {pw[0][block_size], pw[1][block_size]};
                const float p2=x_p[2], m2=x_m[2]; const float cp1=x_p[0]*x_p[0]-x_p[1]*x_p[1]; const float cp2=x_p[1]*x_p[1]-x_p[2]*x_p[2]; const float cm1=x_m[0]*x_m[0]-x_m[1]*x_m[1]; const float cm2=x_m[1]*x_m[1]-x_m[2]*x_m[2];
                for (int i1 = 0; i1 <= block_size; ++i1) {
                    for (int i2 = i1; i2 <= block_size; ++i2) {
                        float qx_p[2], qx_m[2], q2_p[2], q2_m[2];
                        for (int h = 0; h < 2; ++h) { const float sx = px[h][i1] + px[h][i2]; qx_p[h]=txs[h]*p2-sx; qx_m[h]=txs[h]*m2-sx; q2_p[h]=tws[h]*p2*p2+pw[h][i1]*cp1+pw[h][i2]*cp2; q2_m[h]=tws[h]*m2*m2+pw[h][i1]*cm1+pw[h][i2]*cm2; }
                        sumqx[0]=qx_p[0]+qx_p[1]; sumqx[1]=qx_p[0]+qx_m[1]; sumqx[2]=qx_m[0]+qx_p[1]; sumqx[3]=qx_m[0]+qx_m[1];
                        sumq2[0]=q2_p[0]+q2_p[1]; sumq2[1]=q2_p[0]+q2_m[1]; sumq2[2]=q2_m[0]+q2_p[1]; sumq2[3]=q2_m[0]+q2_m[1];
                        for (int kk = 0; kk < 4; ++kk) { if (sumq2[kk] > 0 && sumqx[kk]*sumqx[kk] > best_score*sumq2[kk]) { scale = sumqx[kk]/sumq2[kk]; best_score = scale*sumqx[kk]; besti1=i1; besti2=i2; best_k=kk; } }
                    }
                }
            }
            if (besti1 < 0 || besti2 < 0 || best_k < 0) { scales[ib] = 0; shifts[ib] = 0; std::memset(L, 1, block_size); continue; }
            for (int j = 0; j < besti1; ++j) L[idx[2*j]] = 0;
            for (int j = besti1; j < besti2; ++j) L[idx[2*j]] = 1;
            for (int j = besti2; j < block_size; ++j) L[idx[2*j]] = 2;
            if (scale < 0) { for (int j = 0; j < block_size; ++j) L[j] = (int8_t)(2 - L[j]); scale = -scale; best_k = best_k == 0 ? 3 : best_k == 1 ? 2 : best_k == 2 ? 1 : 0; }
            bool all_on_grid = true;
            for (int k = 0; k < block_size/8; ++k) {
                if (k == 0) xx = best_k < 2 ? x_p : x_m; else xx = best_k%2 == 0 ? x_p : x_m;
                uint16_t u = 0; for (int j = 0; j < 8; ++j) u |= (uint16_t)(L[8*k+j] << 2*j);
                int grid_index = kmap_q2xs[u];
                if (grid_index < 0) { all_on_grid = false; const uint16_t * neighbours = kneighbors_q2xs - kmap_q2xs[u] - 1; grid_index = iq1_find_best_neighbour2(neighbours, kgrid_q2xs, xb + 8*k, weight + 8*k, scale, xx, L + 8*k, 2048); }
                index[k] = (uint16_t)grid_index;
            }
            if (!all_on_grid) {
                float sumqx_f = 0, sumq2_f = 0;
                for (int k = 0; k < block_size/8; ++k) {
                    if (k == 0) xx = best_k < 2 ? x_p : x_m; else xx = best_k%2 == 0 ? x_p : x_m;
                    const int8_t * pg = (const int8_t *)(kgrid_q2xs + index[k]);
                    for (int j = 0; j < 8; ++j) { float w = weight[8*k + j]; float q = xx[(pg[j] - 1)/2]; sumqx_f += w*q*xb[8*k+j]; sumq2_f += w*q*q; }
                }
                if (sumqx_f > 0 && sumq2_f > 0) scale = sumqx_f/sumq2_f;
            }
            y[ibl].qs[2*ib + 0] = (uint8_t)(index[0] & 255);
            y[ibl].qs[2*ib + 1] = (uint8_t)(index[1] & 255);
            y[ibl].qh[ib] = (uint8_t)((index[0] >> 8) | ((index[1] >> 8) << 4));
            scales[ib] = scale; shifts[ib] = (int8_t)best_k; max_scale = std::max(max_scale, scale);
        }
        if (!max_scale) continue;
        uint16_t * sc = (uint16_t *)y[ibl].scales;
        float d = max_scale/15; float id = 1/d; float sumqx_f = 0, sumq2_f = 0;
        for (int ib = 0; ib < (int)(QK_K/block_size); ++ib) {
            int l = nearest_int(0.5f*(id*scales[ib+0]-1)); l = std::max(0, std::min(7, l));
            sc[ib/4] |= (uint16_t)(l << 3*(ib%4));
            y[ibl].qh[ib] |= masks[shifts[ib]];
            const float * xb = xbl + block_size*ib;
            for (int i = 0; i < block_size; ++i) weight[i] = xb[i]*xb[i];
            for (int k = 0; k < block_size/8; ++k) {
                if (k == 0) xx = shifts[ib] < 2 ? x_p : x_m; else xx = shifts[ib]%2 == 0 ? x_p : x_m;
                const int8_t * pg = (const int8_t *)(kgrid_q2xs + (y[ibl].qs[2*ib+k] + ((y[ibl].qh[ib] << (8 - 4*k)) & 0x700)));
                for (int j = 0; j < 8; ++j) { float w = weight[8*k + j]; float q = xx[(pg[j] - 1)/2]*(2*l+1); sumqx_f += w*q*xb[8*k+j]; sumq2_f += w*q*q; }
            }
        }
        if (sumq2_f > 0) d = sumqx_f/sumq2_f;
        scs.f16 = fp32_to_fp16(d*1.1125f);
        sc[0] |= (uint16_t)((scs.u16 & 0x000f) << 12);
        sc[1] |= (uint16_t)((scs.u16 & 0x00f0) <<  8);
        sc[2] |= (uint16_t)((scs.u16 & 0x0f00) <<  4);
        sc[3] |= (uint16_t)((scs.u16 & 0xf000) <<  0);
    }
}


static Iq3Data g_iq3_512;
static void iq3xs_init_impl_512() {
    if (g_iq3_512.inited) return;
    const int grid_size = 512; const int kmap_size = 4096;
    static const uint16_t kgrid_512[512] = {
                0,     1,     2,     5,     7,     8,     9,    10,    12,    14,    16,    17,    21,    27,    32,    34,
               37,    39,    41,    43,    48,    50,    57,    60,    63,    64,    65,    66,    68,    72,    73,    77,
               80,    83,    87,    89,    93,   100,   113,   117,   122,   128,   129,   133,   135,   136,   139,   142,
              145,   149,   152,   156,   162,   165,   167,   169,   171,   184,   187,   195,   201,   205,   208,   210,
              217,   219,   222,   228,   232,   234,   247,   249,   253,   256,   267,   271,   273,   276,   282,   288,
              291,   297,   312,   322,   324,   336,   338,   342,   347,   353,   357,   359,   374,   379,   390,   393,
              395,   409,   426,   441,   448,   450,   452,   464,   466,   470,   475,   488,   492,   512,   513,   514,
              516,   520,   521,   523,   525,   527,   528,   530,   537,   540,   542,   556,   558,   561,   570,   576,
              577,   579,   582,   584,   588,   593,   600,   603,   609,   616,   618,   632,   638,   640,   650,   653,
              655,   656,   660,   666,   672,   675,   685,   688,   698,   705,   708,   711,   712,   715,   721,   727,
              728,   732,   737,   754,   760,   771,   773,   778,   780,   793,   795,   802,   806,   808,   812,   833,
              840,   843,   849,   856,   858,   873,   912,   916,   919,   932,   934,   961,   963,   968,   970,   977,
              989,   993,  1010,  1016,  1024,  1025,  1027,  1029,  1031,  1032,  1034,  1036,  1038,  1041,  1043,  1047,
             1048,  1050,  1057,  1059,  1061,  1064,  1066,  1079,  1080,  1083,  1085,  1088,  1090,  1096,  1099,  1103,
             1106,  1109,  1113,  1116,  1122,  1129,  1153,  1156,  1159,  1169,  1171,  1176,  1183,  1185,  1195,  1199,
             1209,  1212,  1216,  1218,  1221,  1225,  1234,  1236,  1241,  1243,  1250,  1256,  1270,  1281,  1287,  1296,
             1299,  1306,  1309,  1313,  1338,  1341,  1348,  1353,  1362,  1375,  1376,  1387,  1400,  1408,  1410,  1415,
             1425,  1453,  1457,  1477,  1481,  1494,  1496,  1507,  1512,  1538,  1545,  1547,  1549,  1551,  1554,  1561,
             1563,  1565,  1570,  1572,  1575,  1577,  1587,  1593,  1601,  1603,  1605,  1612,  1617,  1619,  1632,  1648,
             1658,  1662,  1664,  1674,  1680,  1690,  1692,  1704,  1729,  1736,  1740,  1745,  1747,  1751,  1752,  1761,
             1763,  1767,  1773,  1787,  1795,  1801,  1806,  1810,  1817,  1834,  1840,  1844,  1857,  1864,  1866,  1877,
             1882,  1892,  1902,  1915,  1934,  1953,  1985,  1987,  2000,  2002,  2013,  2048,  2052,  2058,  2064,  2068,
             2071,  2074,  2081,  2088,  2104,  2114,  2119,  2121,  2123,  2130,  2136,  2141,  2147,  2153,  2157,  2177,
             2179,  2184,  2189,  2193,  2203,  2208,  2223,  2226,  2232,  2244,  2249,  2251,  2256,  2258,  2265,  2269,
             2304,  2306,  2324,  2335,  2336,  2361,  2373,  2375,  2385,  2418,  2443,  2460,  2480,  2504,  2509,  2520,
             2531,  2537,  2562,  2568,  2572,  2578,  2592,  2596,  2599,  2602,  2614,  2620,  2625,  2627,  2629,  2634,
             2641,  2650,  2682,  2688,  2697,  2707,  2712,  2718,  2731,  2754,  2759,  2760,  2775,  2788,  2793,  2805,
             2811,  2817,  2820,  2832,  2842,  2854,  2890,  2902,  2921,  2923,  2978,  3010,  3012,  3026,  3081,  3083,
             3085,  3097,  3099,  3120,  3136,  3152,  3159,  3188,  3210,  3228,  3234,  3245,  3250,  3256,  3264,  3276,
             3281,  3296,  3349,  3363,  3378,  3392,  3395,  3420,  3440,  3461,  3488,  3529,  3531,  3584,  3588,  3591,
             3600,  3602,  3614,  3616,  3628,  3634,  3650,  3657,  3668,  3683,  3685,  3713,  3716,  3720,  3726,  3729,
             3736,  3753,  3778,  3802,  3805,  3819,  3841,  3845,  3851,  3856,  3880,  3922,  3938,  3970,  3993,  4032,
        };
    uint32_t * kgrid_q3xs = (uint32_t*)std::malloc(grid_size*sizeof(uint32_t));
    for (int k = 0; k < grid_size; ++k) { uint32_t v = kgrid_512[k]; uint32_t g = 0; uint8_t * pos = (uint8_t *)&g; for (int i = 0; i < 4; ++i) { int l = (v >> 3*i) & 0x7; pos[i] = (uint8_t)(2*l + 1); } kgrid_q3xs[k] = g; }
    int * kmap_q3xs = (int*)std::malloc(kmap_size*sizeof(int));
    for(int i=0;i<kmap_size;++i) kmap_q3xs[i]=-1;
    for (int i = 0; i < grid_size; ++i) { const uint8_t * aux8 = (const uint8_t *)&kgrid_q3xs[i]; uint16_t index = 0; for (int k=0; k<4; ++k) { uint16_t q = (aux8[k] - 1)/2; index |= (q << 3*k); } kmap_q3xs[index] = i; }
    int * n_per_i = (int *)std::malloc(kmap_size*sizeof(int)); int num_neighbors = 0, num_not_in_map = 0;
    { int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int)); int8_t pos[4];
      for (int i = 0; i < kmap_size; ++i) { if (kmap_q3xs[i] >= 0) { n_per_i[i] = 0; continue; } ++num_not_in_map; for (int k = 0; k < 4; ++k) { int l = (i >> 3*k) & 0x7; pos[k] = (int8_t)(2*l + 1); } for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q3xs + j); int d2 = 0; for (int k = 0; k < 4; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; } std::vector<std::pair<int,int>> dv(grid_size); for(int j=0;j<grid_size;++j){ dv[j]={dist2[2*j], dist2[2*j+1]}; } std::sort(dv.begin(),dv.end()); for(int j=0;j<grid_size;++j){ dist2[2*j]=dv[j].first; dist2[2*j+1]=dv[j].second; } int n = 0; int d2 = dist2[0]; int nhave = 1; int nwant = 2; for (int j = 0; j < grid_size; ++j) { if (dist2[2*j] > d2) { if (nhave == nwant) break; d2 = dist2[2*j]; ++nhave; } ++n; } n_per_i[i] = n; num_neighbors += n; } std::free(dist2); }
    uint16_t * kneighbors_q3xs = (uint16_t *)std::malloc((num_neighbors + num_not_in_map)*sizeof(uint16_t));
    int * offsets = (int *)std::malloc(kmap_size*sizeof(int)); int counter = 0; for (int i = 0; i < kmap_size; ++i) { if (kmap_q3xs[i] >= 0) { offsets[i] = -1; continue; } offsets[i] = counter; counter += 1 + n_per_i[i]; }
    { int * dist2 = (int *)std::malloc(2*grid_size*sizeof(int)); int8_t pos[4]; for (int i = 0; i < kmap_size; ++i) { if (kmap_q3xs[i] >= 0) continue; for (int k = 0; k < 4; ++k) { int l = (i >> 3*k) & 0x7; pos[k] = (int8_t)(2*l + 1); } for (int j = 0; j < grid_size; ++j) { const int8_t * pg = (const int8_t *)(kgrid_q3xs + j); int d2 = 0; for (int k = 0; k < 4; ++k) d2 += (pg[k] - pos[k])*(pg[k] - pos[k]); dist2[2*j+0] = d2; dist2[2*j+1] = j; } std::vector<std::pair<int,int>> dv(grid_size); for(int j=0;j<grid_size;++j){ dv[j]={dist2[2*j], dist2[2*j+1]}; } std::sort(dv.begin(),dv.end()); for(int j=0;j<grid_size;++j){ dist2[2*j]=dv[j].first; dist2[2*j+1]=dv[j].second; } int n = n_per_i[i]; int off = offsets[i]; kneighbors_q3xs[off] = (uint16_t)n; for (int j = 0; j < n; ++j) kneighbors_q3xs[off + 1 + j] = (uint16_t)dist2[2*j+1]; } std::free(dist2); }
    std::free(n_per_i); std::free(offsets);
    g_iq3_512.grid = kgrid_q3xs; g_iq3_512.map = kmap_q3xs; g_iq3_512.neighbours = kneighbors_q3xs; g_iq3_512.inited=true;
}

static void quantize_row_iq3_s_impl(int block_size, const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t n) {
    iq3xs_init_impl_512();
    const uint32_t * kgrid_q3xs      = g_iq3_512.grid;
    const int      * kmap_q3xs       = g_iq3_512.map;
    const uint16_t * kneighbors_q3xs = g_iq3_512.neighbours;
    const int kMaxQ = 8;
    const int64_t nbl = n/QK_K;
    block_iq3_s * y = (block_iq3_s*)vy;
    const int bs4 = block_size/4;
    const int bs8 = block_size/8;
    float scales[8]; float weight[32]; float xval[32]; int8_t L[32]; int8_t Laux[32]; float waux[32]; bool is_on_grid[8]; bool is_on_grid_aux[8]; uint8_t block_signs[4];

    for (int ibl = 0; ibl < nbl; ++ibl) {
        std::memset(&y[ibl], 0, sizeof(block_iq3_s));
        y[ibl].d = fp32_to_fp16(0.f);
        uint8_t * qs = y[ibl].qs; uint8_t * qh = y[ibl].qh; uint8_t * signs = y[ibl].signs;
        float max_scale = 0;
        const float * xbl = x + QK_K*ibl;
        float sumx2 = 0; for (int i = 0; i < (int)QK_K; ++i) sumx2 += xbl[i]*xbl[i]; (void)sumx2;
        for (int ib = 0; ib < (int)(QK_K/block_size); ++ib) {
            const float * xb = xbl + block_size*ib;
            for (int i = 0; i < block_size; ++i) weight[i] = xb[i]*xb[i];
            for (int i = 0; i < block_size; ++i) waux[i] = std::sqrt(weight[i]);
            for (int k = 0; k < bs8; ++k) {
                uint8_t sgn = 0; for (int i = 0; i < 8; ++i) { if (xb[8*k + i] >= 0) xval[8*k + i] = xb[8*k + i]; else { xval[8*k + i] = -xb[8*k + i]; sgn |= (uint8_t)(1 << i); } }
                block_signs[k] = sgn;
            }
            float maxv = xval[0]; for (int i = 1; i < block_size; ++i) maxv = std::max(maxv, xval[i]); std::memset(L, 0, block_size);
            if (!maxv) { scales[ib] = 0; continue; }
            float best = 0; float scale = maxv/(2*kMaxQ-1); for (int k = 0; k < bs4; ++k) is_on_grid[k] = false;
            for (int is = -9; is <= 9; ++is) {
                float id = (2*kMaxQ-1+is*0.2f)/maxv; float this_scale = 1/id;
                for (int k = 0; k < bs4; ++k) {
                    for (int i = 0; i < 4; ++i) { int l = nearest_int(0.5f*(id*xval[4*k+i]-1)); Laux[4*k+i] = (int8_t)std::max(0, std::min(kMaxQ-1, l)); }
                    uint16_t u = 0; for (int i = 0; i < 4; ++i) u |= (uint16_t)(Laux[4*k+i] << 3*i);
                    int grid_index = kmap_q3xs[u]; is_on_grid_aux[k] = true;
                    if (grid_index < 0) { is_on_grid_aux[k] = false; const uint16_t * neighbours = kneighbors_q3xs - kmap_q3xs[u] - 1; grid_index = iq3_find_best_neighbour(neighbours, kgrid_q3xs, xval + 4*k, waux + 4*k, this_scale, Laux + 4*k); }
                }
                float sumqx = 0, sumq2 = 0; for (int i = 0; i < block_size; ++i) { float w = weight[i]; float q = 2*Laux[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0 && sumqx*sumqx > best*sumq2) { scale = sumqx/sumq2; best = scale*sumqx; std::memcpy(L, Laux, block_size); for (int k = 0; k < bs4; ++k) is_on_grid[k] = is_on_grid_aux[k]; }
            }
            int n_not_ongrid = 0; for (int k = 0; k < bs4; ++k) if (!is_on_grid[k]) ++n_not_ongrid;
            if (n_not_ongrid > 0 && scale > 0) {
                float id = 1/scale;
                for (int k = 0; k < bs4; ++k) {
                    if (is_on_grid[k]) continue;
                    uint16_t u = 0; for (int i = 0; i < 4; ++i) { int l = nearest_int(0.5f*(id*xval[4*k+i]-1)); l = std::max(0, std::min(kMaxQ-1, l)); u |= (uint16_t)(l << 3*i); L[4*k + i] = (int8_t)l; }
                    int grid_index = kmap_q3xs[u]; if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q3xs - kmap_q3xs[u] - 1; grid_index = iq3_find_best_neighbour(neighbours, kgrid_q3xs, xval + 4*k, waux + 4*k, scale, L + 4*k); }
                }
                float sumqx = 0, sumq2 = 0; for (int i = 0; i < block_size; ++i) { float w = weight[i]; float q = 2*L[i] + 1; sumqx += w*xval[i]*q; sumq2 += w*q*q; }
                if (sumq2 > 0) scale = sumqx/sumq2;
            }
            if (scale < 0) { scale = -scale; for (int k = 0; k < bs8; ++k) block_signs[k] = (uint8_t)~block_signs[k]; }
            for (int k = 0; k < bs4; ++k) {
                uint16_t u = 0; for (int i = 0; i < 4; ++i) u |= (uint16_t)(L[4*k+i] << 3*i);
                int grid_index = kmap_q3xs[u];
                if (grid_index < 0) { const uint16_t * neighbours = kneighbors_q3xs - kmap_q3xs[u] - 1; grid_index = iq3_find_best_neighbour(neighbours, kgrid_q3xs, xval + 4*k, waux + 4*k, scale > 0 ? scale : 1.0f, L + 4*k); }
                qs[k] = (uint8_t)(grid_index & 255);
                qh[(ib*bs4+k)/8] |= (uint8_t)(((grid_index >> 8) << ((ib*bs4+k)%8)));
            }
            qs += bs4;
            for (int k = 0; k < bs8; ++k) signs[k] = block_signs[k];
            signs += bs8;
            if (scale < 0) scale = 0;
            scales[ib] = scale; max_scale = std::max(max_scale, scale);
        }
        if (!max_scale) continue;
        float d = max_scale/31; y[ibl].d = fp32_to_fp16(d * 1.033f); float id = 1/d;
        for (int ib = 0; ib < (int)(QK_K/block_size); ib += 2) {
            int l1 = nearest_int(0.5f*(id*scales[ib+0]-1)); l1 = std::max(0, std::min(15, l1));
            int l2 = nearest_int(0.5f*(id*scales[ib+1]-1)); l2 = std::max(0, std::min(15, l2));
            y[ibl].scales[ib/2] = (uint8_t)(l1 | (l2 << 4));
        }
    }
}

} // namespace

void quantize_row_iq2_xxs_ref(const float* src, void* dst, size_t n) { if (n % QK_K != 0) return; quantize_row_iq2_xxs_impl(src, dst, (int64_t)n); }
void quantize_row_iq2_xs_ref(const float* src, void* dst, size_t n)  { if (n % QK_K != 0) return; quantize_row_iq2_xs_impl(src, dst, (int64_t)n); }
void quantize_row_iq2_s_ref(const float* src, void* dst, size_t n)   { if (n % QK_K != 0) return; quantize_row_iq2_s_impl(src, dst, (int64_t)n); }
void quantize_row_iq3_xxs_ref(const float* src, void* dst, size_t n) { if (n % QK_K != 0) return; quantize_row_iq3_xxs_impl(src, dst, (int64_t)n); }
void quantize_row_iq3_s_ref(const float* src, void* dst, size_t n)   { if (n % QK_K != 0) return; quantize_row_iq3_s_impl(32, src, dst, (int64_t)n); }
void quantize_row_iq1_s_ref(const float* src, void* dst, size_t n)   { if (n % QK_K != 0) return; quantize_row_iq1_s_impl(src, dst, (int64_t)n); }
void quantize_row_iq1_m_ref(const float* src, void* dst, size_t n)   { if (n % QK_K != 0) return; quantize_row_iq1_m_impl(src, dst, (int64_t)n); }

} // namespace moksha
