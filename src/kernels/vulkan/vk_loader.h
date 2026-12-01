#ifndef MOKSHA_VULKAN_LOADER_H
#define MOKSHA_VULKAN_LOADER_H

#include <cstddef>
#include <cstdint>

namespace moksha {

// ============================================================================
// Zero-SDK Dynamic Vulkan 1.3 UMA Loader & COPE Crossover Calibrator
// Dynamically probes libvulkan.so.1 / vulkan-1.dll at runtime without requiring
// Vulkan headers or SDK at build time. Gracefully falls back to CPU SIMD when
// no UMA Vulkan 1.3 physical device or ICD is installed.
// ============================================================================
struct VulkanUmaContext {
    void*    lib_handle             = nullptr;
    bool     available              = false;
    bool     unified_memory         = false;
    bool     external_host_mem      = false;
    uint32_t crossover_batch_n_star = 0xFFFFFFFFu; // COPE min batch size N* where iGPU beats CPU
    char     device_name[128]{};
};

bool init_vulkan_uma(VulkanUmaContext* ctx, void* host_arena_base, size_t host_arena_bytes) noexcept;
void shutdown_vulkan_uma(VulkanUmaContext* ctx) noexcept;

} // namespace moksha

#endif // MOKSHA_VULKAN_LOADER_H
