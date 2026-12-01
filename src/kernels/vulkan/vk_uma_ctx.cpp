#include "src/kernels/vulkan/vk_loader.h"

namespace moksha {
// UMA command-buffer & host-pointer binding context (delegates N < N* decode to CPU AVX-VNNI/NEON
// per COPE empirical crossover, avoiding 15-40 us queue-submit latency on batch=1 decode).
} // namespace moksha
