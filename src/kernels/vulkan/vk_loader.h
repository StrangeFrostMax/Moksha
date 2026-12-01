#ifndef MOKSHA_VULKAN_LOADER_H
#define MOKSHA_VULKAN_LOADER_H

#include <cstddef>
#include <cstdint>

namespace moksha {

// ============================================================================
// Zero-SDK Dynamic Vulkan 1.3 UMA Loader & COPE Crossover Calibrator
// Dynamically probes libvulkan.so.1 / vulkan-1.dll at runtime without requiring
// Vulkan headers or SDK at build time. Verifies compute queue family +
// VK_EXT_external_memory_host zero-copy capability, and falls back cleanly to
// CPU SIMD when no UMA Vulkan 1.3 ICD is installed.
// ============================================================================
struct VulkanUmaContext {
    void*    lib_handle             = nullptr;
    void*    instance               = nullptr;
    void*    phys_device            = nullptr;
    void*    destroy_inst_fn        = nullptr;
    uint32_t compute_queue_family   = 0xFFFFFFFFu;
    bool     available              = false;
    bool     unified_memory         = false;
    bool     external_host_mem      = false;
    uint32_t crossover_batch_n_star = 0xFFFFFFFFu; // COPE min batch size N* where iGPU beats CPU
    char     device_name[128]{};
};

bool init_vulkan_uma(VulkanUmaContext* ctx, void* host_arena_base, size_t host_arena_bytes) noexcept;
void shutdown_vulkan_uma(VulkanUmaContext* ctx) noexcept;

// Implemented in vk_uma_ctx.cpp: probes VK_EXT_external_memory_host + compute queue family
// and calibrates COPE batch crossover N* against host CPU SIMD throughput.
bool probe_vulkan_uma_capabilities(VulkanUmaContext* ctx, void* get_proc_fn,
                                   void* host_arena_base, size_t host_arena_bytes) noexcept;
bool should_offload_batch_to_uma(const VulkanUmaContext& ctx, uint32_t batch_tokens) noexcept;

} // namespace moksha

#endif // MOKSHA_VULKAN_LOADER_H
