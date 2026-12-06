#include "src/core/topology.h"
#include <cstdio>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1UL << 9)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#endif
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace moksha {

namespace {

#if defined(__x86_64__) || defined(_M_X64)
void x86_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t regs[4]) noexcept {
#if defined(_MSC_VER)
    int tmp[4];
    __cpuidex(tmp, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i = 0; i < 4; ++i) regs[i] = static_cast<uint32_t>(tmp[i]);
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

uint64_t x86_xgetbv(uint32_t xcr) noexcept {
#if defined(_MSC_VER)
    return _xgetbv(xcr);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(xcr));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}
#endif

CpuFeatures probe_once() noexcept {
    CpuFeatures f{};
    for (int i = 0; i < 128; ++i) f.compute_cpu_ids[i] = i;

#if defined(__x86_64__) || defined(_M_X64)
    std::snprintf(f.arch_name, sizeof(f.arch_name), "x86_64");
    uint32_t r[4] = {0, 0, 0, 0};
    x86_cpuid(0, 0, r);
    const uint32_t max_leaf = r[0];

    if (max_leaf >= 1) {
        x86_cpuid(1, 0, r);
        const bool osxsave = (r[2] & (1u << 27)) != 0;
        const bool avx     = (r[2] & (1u << 28)) != 0;
        const bool ymm_ok  = osxsave && avx && ((x86_xgetbv(0) & 0x6ULL) == 0x6ULL);
        if (ymm_ok) {
            f.has_fma3 = (r[2] & (1u << 12)) != 0;
            f.has_f16c = (r[2] & (1u << 29)) != 0;
            if (max_leaf >= 7) {
                x86_cpuid(7, 0, r);
                f.has_avx2 = (r[1] & (1u << 5)) != 0;
                f.has_bmi2 = (r[1] & (1u << 8)) != 0;
                const uint32_t max_sub7 = r[0];
                if (max_sub7 >= 1) {
                    x86_cpuid(7, 1, r);
                    // VEX-encoded 256-bit AVX-VNNI on Intel 135H / 235U (strictly NO AVX-512!)
                    f.has_avx_vnni = f.has_avx2 && ((r[0] & (1u << 4)) != 0);
                }
            }
        }
    }

    x86_cpuid(0x80000000u, 0, r);
    if (r[0] >= 0x80000004u) {
        uint32_t brand_words[12];
        x86_cpuid(0x80000002u, 0, &brand_words[0]);
        x86_cpuid(0x80000003u, 0, &brand_words[4]);
        x86_cpuid(0x80000004u, 0, &brand_words[8]);
        std::memcpy(f.brand, brand_words, 48);
        f.brand[48] = '\0';
    } else {
        std::snprintf(f.brand, sizeof(f.brand), "x86_64 Processor");
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    std::snprintf(f.arch_name, sizeof(f.arch_name), "arm64");
    std::snprintf(f.brand, sizeof(f.brand), "ARM64 Processor");
    f.has_neon = true;
#if defined(__linux__) || defined(__ANDROID__)
    const unsigned long hwcap  = getauxval(AT_HWCAP);
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
    f.has_arm_dotprod = (hwcap & HWCAP_ASIMDDP) != 0;
    f.has_arm_fp16    = (hwcap & HWCAP_FPHP) != 0;
    f.has_arm_i8mm    = (hwcap2 & HWCAP2_I8MM) != 0;
#elif defined(_WIN32)
#ifndef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#endif
    f.has_arm_dotprod = IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;
#elif defined(__APPLE__)
    f.has_arm_dotprod = true;
    f.has_arm_fp16    = true;
#endif
#else
    std::snprintf(f.arch_name, sizeof(f.arch_name), "generic");
    std::snprintf(f.brand, sizeof(f.brand), "Portable CPU");
#endif

#if defined(__linux__) || defined(__ANDROID__)
    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    f.logical_cpus = (nprocs > 0) ? static_cast<uint32_t>(nprocs) : 1u;

    // Deduplicate SMT siblings so strictly 1 compute worker binds per physical core,
    // exclude SoC LP-E island cores lacking L3 LLC on hybrid Intel CPUs (INV-6),
    // and sort P-cores ahead of ring-bus E-cores via cpuinfo_max_freq / cpu_capacity.
    bool     sibling_seen[256]    = {};
    uint32_t phys_count           = 0;
    uint64_t core_perf_score[128] = {};
    bool     core_has_l3[128]     = {};
    bool     any_has_l3           = false;

    for (uint32_t cpu = 0; cpu < f.logical_cpus && cpu < 128; ++cpu) {
        char path[160];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%u/topology/thread_siblings_list", cpu);
        FILE* fp = std::fopen(path, "r");
        if (fp) {
            unsigned first_sib = cpu;
            if (std::fscanf(fp, "%u", &first_sib) == 1 && first_sib < 256) {
                std::fclose(fp);
                if (sibling_seen[first_sib]) continue;
                sibling_seen[first_sib] = true;
            } else {
                std::fclose(fp);
            }
        }

        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%u/cache/index3/size", cpu);
        fp = std::fopen(path, "r");
        const bool has_l3 = (fp != nullptr);
        if (fp) std::fclose(fp);
        any_has_l3 |= has_l3;

        uint64_t score = 1024;
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", cpu);
        fp = std::fopen(path, "r");
        if (fp) {
            unsigned long long khz = 0;
            if (std::fscanf(fp, "%llu", &khz) == 1 && khz > 0) score = khz;
            std::fclose(fp);
        } else {
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%u/cpu_capacity", cpu);
            fp = std::fopen(path, "r");
            if (fp) {
                unsigned long long cap = 0;
                if (std::fscanf(fp, "%llu", &cap) == 1 && cap > 0) score = cap;
                std::fclose(fp);
            }
        }
        core_has_l3[phys_count]       = has_l3;
        core_perf_score[phys_count]   = score;
        f.compute_cpu_ids[phys_count] = static_cast<int32_t>(cpu);
        ++phys_count;
    }

    // INV-6: Filter out SoC LP-E cores lacking shared L3 cache when >= 4 ring-bus LLC cores exist
    if (any_has_l3 && phys_count > 4) {
        uint32_t l3_cnt = 0;
        for (uint32_t i = 0; i < phys_count; ++i) {
            if (core_has_l3[i]) l3_cnt++;
        }
        if (l3_cnt >= 4 && l3_cnt < phys_count) {
            uint32_t out_w = 0;
            for (uint32_t i = 0; i < phys_count; ++i) {
                if (core_has_l3[i]) {
                    core_perf_score[out_w]   = core_perf_score[i];
                    f.compute_cpu_ids[out_w] = f.compute_cpu_ids[i];
                    ++out_w;
                }
            }
            phys_count = out_w;
        }
    }

    // Stable descending sort by performance score so P-cores occupy [0 .. n_perf-1]
    for (uint32_t i = 1; i < phys_count; ++i) {
        const uint64_t sc = core_perf_score[i];
        const int32_t  id = f.compute_cpu_ids[i];
        uint32_t j = i;
        while (j > 0 && core_perf_score[j - 1] < sc) {
            core_perf_score[j]   = core_perf_score[j - 1];
            f.compute_cpu_ids[j] = f.compute_cpu_ids[j - 1];
            --j;
        }
        core_perf_score[j]   = sc;
        f.compute_cpu_ids[j] = id;
    }
    f.physical_compute_cores = (phys_count > 0) ? phys_count : 1u;
#elif defined(_WIN32)
    SYSTEM_INFO sysinfo{};
    GetSystemInfo(&sysinfo);
    f.logical_cpus = sysinfo.dwNumberOfProcessors ? sysinfo.dwNumberOfProcessors : 1u;

    // `Processor.EfficiencyClass` exists only in headers new enough to describe
    // hybrid CPUs, and mingw-w64's are not: a MinGW build failed here with
    // "PROCESSOR_RELATIONSHIP has no member named EfficiencyClass". That is a
    // header gap, not a capability gap -- the field is filled in by the same
    // GetLogicalProcessorInformationEx call, and MinGW links the same kernel32.
    //
    // The fallback treats every core as one class, which is correct on a
    // homogeneous part and merely conservative on a hybrid one (it does not skip
    // LP-E island cores). It is selected by whether the member exists, which is
    // decided here rather than by guessing at a version number.
#if defined(__has_member_EfficiencyClass)
    constexpr bool kHasEfficiencyClass = __has_member_EfficiencyClass;
#elif defined(__MINGW32__)
    // mingw-w64: absent from current headers (verified on the user report,
    // 2026-12-06). If a future release carries it, define the macro above and
    // this branch stops being taken.
    constexpr bool kHasEfficiencyClass = false;
#else
    // MSVC and Windows SDK builds have had it since 10.0.17134.
    constexpr bool kHasEfficiencyClass = true;
#endif

    // Reads PROCESSOR_RELATIONSHIP::EfficiencyClass when this toolchain's headers
    // declare it, and 0 when they do not. constexpr-if discards the other branch
    // at parse time, which is the only form that works: a conditional operator
    // still names the member in both arms.
    auto kEffClass = [](const PROCESSOR_RELATIONSHIP* cur) -> uint8_t {
        if constexpr (kHasEfficiencyClass) {
            return static_cast<uint8_t>(cur->EfficiencyClass);
        } else {
            (void)cur;
            return 0;
        }
    };

    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    uint32_t phys_count     = 0;
    uint8_t  eff_class[128] = {};
    uint8_t  max_eff        = 0;
    if (len > 0 && len <= 65536) {
        alignas(8) uint8_t buf[65536];
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) {
            uint8_t* ptr = buf;
            while (ptr < buf + len && phys_count < 128) {
                auto* cur = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(ptr);
                if (cur->Relationship == RelationProcessorCore && cur->Processor.GroupCount > 0) {
                    KAFFINITY mask = cur->Processor.GroupMask[0].Mask;
                    for (uint32_t bit = 0; bit < 64; ++bit) {
                        if ((mask >> bit) & 1ULL) {
                            // See kHasEfficiencyClass above. When the member is
                            // unavailable every core reports class 0, so max_eff
                            // stays 0 and the LP-E filtering below is skipped.
                            // One expression, not `cond ? member : 0` -- the
                            // conditional operator still names the member in both
                            // arms, so a compiler whose headers lack it rejects the
                            // whole expression even when the condition is false.
                            const uint8_t ec = kEffClass(&cur->Processor);
                            if (ec > max_eff) max_eff       = ec;
                            eff_class[phys_count]           = ec;
                            f.compute_cpu_ids[phys_count++] = static_cast<int32_t>(bit);
                            break;
                        }
                    }
                }
                ptr += cur->Size;
            }
        }
    }
    // Exclude LP-E island cores (EfficiencyClass == 0 when >= 3 hybrid classes exist) & sort P-cores first
    if (max_eff >= 2 && phys_count > 4) {
        uint32_t w = 0;
        for (uint32_t i = 0; i < phys_count; ++i) {
            if (eff_class[i] > 0) {
                eff_class[w]         = eff_class[i];
                f.compute_cpu_ids[w] = f.compute_cpu_ids[i];
                ++w;
            }
        }
        if (w >= 4) phys_count = w;
    }
    for (uint32_t i = 1; i < phys_count; ++i) {
        const uint8_t ec = eff_class[i];
        const int32_t id = f.compute_cpu_ids[i];
        uint32_t j = i;
        while (j > 0 && eff_class[j - 1] < ec) {
            eff_class[j]         = eff_class[j - 1];
            f.compute_cpu_ids[j] = f.compute_cpu_ids[j - 1];
            --j;
        }
        eff_class[j]         = ec;
        f.compute_cpu_ids[j] = id;
    }
    f.physical_compute_cores = (phys_count > 0) ? phys_count : f.logical_cpus;
#else
    f.logical_cpus           = 1u;
    f.physical_compute_cores = 1u;
#endif

    f.io_efficiency_cores = (f.physical_compute_cores > 4) ? 2u : 1u;
    return f;
}

} // namespace

const CpuFeatures& detect_cpu_features() noexcept {
    static const CpuFeatures kFeatures = probe_once();
    return kFeatures;
}

} // namespace moksha
