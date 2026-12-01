#ifndef MOKSHA_CORE_TOPOLOGY_H
#define MOKSHA_CORE_TOPOLOGY_H

#include <cstdint>

namespace moksha {

struct CpuFeatures {
    char     arch_name[16];
    char     brand[64];
    uint32_t logical_cpus;
    uint32_t physical_compute_cores; // P + E physical cores (SMT deduplicated)
    uint32_t io_efficiency_cores;    // LPE / LITTLE cores reserved for async I/O
    int32_t  compute_cpu_ids[128];

    // x86_64 Intel 135H / 235U feature flags (NO AVX-512, NO AMX!)
    bool has_avx2;
    bool has_fma3;
    bool has_f16c;
    bool has_bmi2;
    bool has_avx_vnni; // 256-bit VEX vpdpbusd (CPUID.07H.01H:EAX[4])

    // ARM64 <12 GB phone feature flags
    bool has_neon;
    bool has_arm_dotprod;
    bool has_arm_fp16;
    bool has_arm_i8mm;
};

const CpuFeatures& detect_cpu_features() noexcept;

} // namespace moksha

#endif // MOKSHA_CORE_TOPOLOGY_H
