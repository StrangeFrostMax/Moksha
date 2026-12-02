#include "src/kernels/dispatch.h"
#include "src/core/topology.h"

namespace moksha {

namespace {

KernelTable select_kernels_once() noexcept {
    KernelTable tbl = get_scalar_kernels();
    const CpuFeatures& cpu = detect_cpu_features();

#if defined(__x86_64__) || defined(_M_X64)
    if (cpu.has_avx2 && cpu.has_fma3 && cpu.has_f16c) {
        fill_avx2_kernels(&tbl);
        if (cpu.has_avx_vnni) {
            fill_avx_vnni_kernels(&tbl);
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    fill_arm_neon_base_kernels(&tbl);
    if (cpu.has_arm_dotprod) {
        fill_arm_dotprod_kernels(&tbl);
    }
    if (cpu.has_arm_i8mm) {
        fill_arm_i8mm_kernels(&tbl);
    }
#endif
    return tbl;
}

} // namespace

const KernelTable& get_optimal_kernels() noexcept {
    static const KernelTable kOpt = select_kernels_once();
    return kOpt;
}

} // namespace moksha
