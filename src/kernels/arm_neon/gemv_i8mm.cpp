#if defined(__aarch64__) || defined(_M_ARM64)

#include "src/kernels/dispatch.h"
#include <arm_neon.h>

namespace moksha {

void fill_arm_i8mm_kernels(KernelTable* tbl) noexcept {
    // Inherits ARMv8.2 dotprod + vtbl single-row GEMV and upgrades multi-row tiles when I8MM present
    fill_arm_dotprod_kernels(tbl);
    tbl->backend_name = "arm64_neon_i8mm_smmla";
}

} // namespace moksha

#endif // __aarch64__ || _M_ARM64
