#include "include/moksha.h"
#include "src/core/topology.h"
#include "src/kernels/dispatch.h"
#include "src/pal/pal.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <thread>
#include <atomic>

namespace {

struct TypeCase {
    moksha::GgmlType type;
    const char* name;
};

static const TypeCase kCases[] = {
    {moksha::GgmlType::Q4_0, "Q4_0"},
    {moksha::GgmlType::Q4_1, "Q4_1"},
    {moksha::GgmlType::Q5_0, "Q5_0"},
    {moksha::GgmlType::Q5_1, "Q5_1"},
    {moksha::GgmlType::Q8_0, "Q8_0"},
    {moksha::GgmlType::Q2_K, "Q2_K"},
    {moksha::GgmlType::Q3_K, "Q3_K"},
    {moksha::GgmlType::Q4_K, "Q4_K"},
    {moksha::GgmlType::Q5_K, "Q5_K"},
    {moksha::GgmlType::Q6_K, "Q6_K"},
    {moksha::GgmlType::Q1_0, "Q1_0"},
    {moksha::GgmlType::Q2_0, "Q2_0"},
    {moksha::GgmlType::IQ4_NL, "IQ4_NL"},
    {moksha::GgmlType::IQ4_XS, "IQ4_XS"},
    {moksha::GgmlType::TQ1_0, "TQ1_0"},
    {moksha::GgmlType::TQ2_0, "TQ2_0"},
    {moksha::GgmlType::PQ1_0, "PQ1_0"},
    {moksha::GgmlType::PQ2_0, "PQ2_0"},
    {moksha::GgmlType::PTQ1_0, "PTQ1_0"},
    {moksha::GgmlType::IQ2_XXS, "IQ2_XXS"},
    {moksha::GgmlType::IQ2_XS, "IQ2_XS"},
    {moksha::GgmlType::IQ3_XXS, "IQ3_XXS"},
    {moksha::GgmlType::IQ3_S, "IQ3_S"},
    {moksha::GgmlType::IQ1_S, "IQ1_S"},
    {moksha::GgmlType::IQ1_M, "IQ1_M"},
    {moksha::GgmlType::IQ2_S, "IQ2_S"},
};

static float frand(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return ((s >> 8) & 0xFFFFu) / 65535.0f * 2.0f - 1.0f;
}

struct Result {
    const char* name = nullptr;
    double scalar_gbs = 0.0;
    double opt_gbs = 0.0;
    double speedup = 0.0;
    double max_abs_diff = 0.0;
    bool ok = false;
};

static bool selfcheck_one(const TypeCase& tc, const moksha::KernelTable& scalar, const moksha::KernelTable& opt,
                           uint32_t n_rows, uint32_t k) {
    const size_t row_bytes = moksha::ggml_row_bytes(tc.type, k);
    if (row_bytes == 0) return false;
    std::vector<float> src(k);
    uint32_t seed = 1234567u ^ (uint32_t)k ^ (n_rows * 17u);
    std::vector<uint8_t> weights(row_bytes * n_rows);
    for (uint32_t row = 0; row < n_rows; ++row) {
        for (uint32_t i = 0; i < k; ++i) src[i] = frand(seed) * 2.0f;
        if (false /* IQ1_M quantized */) {
            uint32_t s2 = seed; for (size_t i = 0; i < row_bytes; ++i) { s2 = s2 * 1664525u + 1013904223u; weights[row*row_bytes+i] = (uint8_t)(s2 >> 24); }
            uint16_t* d = reinterpret_cast<uint16_t*>(weights.data() + (size_t)row * row_bytes); *d = 0x3C00;
        } else {
            moksha::quantize_f32_to_ggml_row(tc.type, src.data(), weights.data() + row_bytes * row, k);
        }
    }
    std::vector<float> x(k); for (uint32_t i = 0; i < k; ++i) x[i] = frand(seed);
    const size_t q8k_n = (k % moksha::QK_K == 0) ? (k / moksha::QK_K) : 0;
    const size_t q80_n = (k % moksha::QK8_0 == 0) ? (k / moksha::QK8_0) : 0;
    std::vector<moksha::block_q8_K> xq8k(q8k_n); std::vector<moksha::block_q8_0> xq80(q80_n);
    if (q8k_n) scalar.quantize_q8_K(x.data(), xq8k.data(), k, nullptr, nullptr);
    if (q80_n) scalar.quantize_q8_0(x.data(), xq80.data(), k, nullptr);
    std::vector<float> y_scalar(n_rows, 0.0f), y_opt(n_rows, 0.0f), y_ref(n_rows, 0.0f);
    scalar.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr, y_scalar.data(), n_rows, k, 0, false);
    opt.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr, y_opt.data(), n_rows, k, 0, false);
    // reference: dequant each row then dot (f32 activation). Note: gemv paths that use
    // quantized activations (q8_0/q8_k) will differ slightly from this f32 ref; that is expected.
    for (uint32_t r = 0; r < n_rows; ++r) {
        std::vector<float> tmp(k,0.0f);
        scalar.dequant_row(tc.type, weights.data() + (size_t)r*row_bytes, tmp.data(), k);
        double acc=0.0; for(uint32_t i=0;i<k;++i) acc += (double)tmp[i]*(double)x[i];
        y_ref[r] = (float)acc;
    }
    double max_scalar_ref=0.0, max_opt_scalar=0.0;
    for (uint32_t r=0;r<n_rows;++r){
        double d=std::fabs((double)y_scalar[r]-(double)y_ref[r]); if(d>max_scalar_ref) max_scalar_ref=d;
        double d2=std::fabs((double)y_opt[r]-(double)y_scalar[r]); if(d2>max_opt_scalar) max_opt_scalar=d2;
    }
    // PASS criterion: opt matches scalar (the authoritative correctness contract, same as gateA).
    // scalar-vs-f32-ref is informational (can differ when gemv uses quantized activations).
    const bool pass = (max_opt_scalar < 1e-3);
    std::printf("%-8s max|opt-scalar|=%g max|scalar-f32ref|=%g %s\n", tc.name, max_opt_scalar, max_scalar_ref, pass?"PASS":"FAIL");
    return pass;
}

static Result bench_one(const TypeCase& tc, const moksha::KernelTable& scalar, const moksha::KernelTable& opt,
                        uint32_t n_rows, uint32_t k, uint32_t iters) {
    Result r;
    r.name = tc.name;
    const size_t row_bytes = moksha::ggml_row_bytes(tc.type, k);
    if (row_bytes == 0) return r;

    std::vector<float> src(k);
    uint32_t seed = 1234567u ^ (uint32_t)k ^ (n_rows * 17u);
    for (uint32_t i = 0; i < k; ++i) src[i] = frand(seed) * 2.0f;

    std::vector<uint8_t> weights(row_bytes * n_rows);
    if (false /* IQ1_M quantized */) {
        // No quantize path yet; fill with deterministic bytes for dequant+gemv bench.
        uint32_t s2 = seed;
        for (size_t i = 0; i < weights.size(); ++i) { s2 = s2 * 1664525u + 1013904223u; weights[i] = (uint8_t)(s2 >> 24); }
        // set valid-ish fp16 scales
        // set fp16 d=1.0 for first field of any block (common layout)
        for (uint32_t row = 0; row < n_rows; ++row) { uint16_t* d = reinterpret_cast<uint16_t*>(weights.data() + (size_t)row * row_bytes); *d = 0x3C00; }
    } else {
        for (uint32_t row = 0; row < n_rows; ++row) {
            // vary per row
            for (uint32_t i = 0; i < k; ++i) src[i] = frand(seed) * 2.0f;
            moksha::quantize_f32_to_ggml_row(tc.type, src.data(), weights.data() + row_bytes * row, k);
        }
    }

    // activation
    std::vector<float> x(k);
    for (uint32_t i = 0; i < k; ++i) x[i] = frand(seed);

    const size_t q8k_n = (k % moksha::QK_K == 0) ? (k / moksha::QK_K) : 0;
    const size_t q80_n = (k % moksha::QK8_0 == 0) ? (k / moksha::QK8_0) : 0;
    std::vector<moksha::block_q8_K> xq8k(q8k_n);
    std::vector<moksha::block_q8_0> xq80(q80_n);
    if (q8k_n) scalar.quantize_q8_K(x.data(), xq8k.data(), k, nullptr, nullptr);
    if (q80_n) scalar.quantize_q8_0(x.data(), xq80.data(), k, nullptr);

    std::vector<float> y_scalar(n_rows, 0.0f), y_opt(n_rows, 0.0f);

    // warmup / correctness
    scalar.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr,
                     y_scalar.data(), n_rows, k, 0, false);
    opt.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr,
                  y_opt.data(), n_rows, k, 0, false);
    double maxd = 0.0;
    for (uint32_t i = 0; i < n_rows; ++i) {
        double d = std::fabs((double)y_scalar[i] - (double)y_opt[i]);
        if (d > maxd) maxd = d;
    }
    r.max_abs_diff = maxd;

    // scalar timing
    uint64_t t0 = moksha::pal::monotonic_ns();
    for (uint32_t it = 0; it < iters; ++it) {
        scalar.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr,
                         y_scalar.data(), n_rows, k, 0, false);
    }
    uint64_t t1 = moksha::pal::monotonic_ns();
    // opt timing
    uint64_t t2 = moksha::pal::monotonic_ns();
    for (uint32_t it = 0; it < iters; ++it) {
        opt.gemv_rows(tc.type, weights.data(), x.data(), q8k_n ? xq8k.data() : nullptr, q80_n ? xq80.data() : nullptr,
                      y_opt.data(), n_rows, k, 0, false);
    }
    uint64_t t3 = moksha::pal::monotonic_ns();

    const double bytes = (double)row_bytes * (double)n_rows * (double)iters;
    const double scalar_s = (double)(t1 - t0) * 1e-9;
    const double opt_s = (double)(t3 - t2) * 1e-9;
    r.scalar_gbs = bytes / scalar_s / 1e9;
    r.opt_gbs = bytes / opt_s / 1e9;
    r.speedup = r.opt_gbs / (r.scalar_gbs > 0 ? r.scalar_gbs : 1e-9);
    r.ok = true;
    return r;
}

} // namespace

static void bench_bw(uint32_t threads) {
    const size_t bytes_per_thread = 256ull * 1024ull * 1024ull; // 256MB per thread
    std::vector<std::vector<uint8_t>> bufs(threads);
    for (uint32_t t = 0; t < threads; ++t) {
        bufs[t].assign(bytes_per_thread, (uint8_t)(t + 1));
    }
    std::atomic<uint64_t> sink{0};
    auto worker = [&](uint32_t tid) {
        const uint8_t* p = bufs[tid].data();
        uint64_t s = 0;
        for (size_t i = 0; i < bytes_per_thread; i += 64) s += p[i];
        sink.fetch_add(s, std::memory_order_relaxed);
    };
    // warmup
    std::vector<std::thread> ws;
    for (uint32_t t = 0; t < threads; ++t) ws.emplace_back(worker, t);
    for (auto& th : ws) th.join();
    // timed
    const uint32_t reps = 4;
    uint64_t t0 = moksha::pal::monotonic_ns();
    for (uint32_t r = 0; r < reps; ++r) {
        std::vector<std::thread> w2;
        for (uint32_t t = 0; t < threads; ++t) w2.emplace_back(worker, t);
        for (auto& th : w2) th.join();
    }
    uint64_t t1 = moksha::pal::monotonic_ns();
    double sec = (double)(t1 - t0) * 1e-9;
    double total = (double)bytes_per_thread * threads * reps;
    std::printf("  threads=%u  read BW=%.2f GB/s  (%.0f MB total, sink=%llu)\n", threads, total / sec / 1e9, total / 1e6, (unsigned long long)sink.load());
}

int main(int argc, char** argv) {
    uint32_t n_rows = 256;
    uint32_t k = 4096;
    uint32_t iters = 200;
    uint32_t threads = 1;
    bool bw = false; bool selfcheck=false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rows") == 0 && i + 1 < argc) n_rows = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) k = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bw") == 0) bw = true;
        else if (std::strcmp(argv[i], "--selfcheck") == 0) selfcheck = true;
    }

    const auto& cpu = moksha::detect_cpu_features();
    const auto& scalar = moksha::get_scalar_kernels();
    const auto& opt = moksha::get_optimal_kernels();
    std::printf("CPU: %s\n", cpu.brand);
    std::printf("Kernel: %s\n", opt.backend_name);

    if (bw) {
        std::printf("\n[DRAM READ BW]\n");
        for (uint32_t t : {1u,2u,4u,6u,(uint32_t)cpu.physical_compute_cores}) {
            if (t == 0) continue;
            bench_bw(t);
        }
        return 0;
    }
    if (selfcheck) {
        std::printf("rows=%u k=%u\n", n_rows, k);
        bool all=true; for (const auto& tc : kCases) { if(!selfcheck_one(tc, scalar, opt, n_rows, k)) all=false; }
        std::printf("%s\n", all?"ALL PASS":"FAIL");
        return all?0:1;
    }

    (void)threads;
    std::printf("rows=%u k=%u iters=%u\n", n_rows, k, iters);
    std::printf("\n%-8s %12s %12s %10s %12s\n", "type", "scalar GB/s", "opt GB/s", "speedup", "max_abs_diff");
    std::printf("--------------------------------------------------------------------------------\n");

    for (const auto& tc : kCases) {
        Result r = bench_one(tc, scalar, opt, n_rows, k, iters);
        if (!r.ok) {
            std::printf("%-8s %12s\n", tc.name, "(unsupported)");
            continue;
        }
        std::printf("%-8s %12.2f %12.2f %9.2fx %12.6g\n", r.name, r.scalar_gbs, r.opt_gbs, r.speedup, r.max_abs_diff);
    }
    return 0;
}











