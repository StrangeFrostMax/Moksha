#ifndef MOKSHA_VULKAN_LOADER_H
#define MOKSHA_VULKAN_LOADER_H

#include <cstddef>
#include <cstdint>

namespace moksha {

class ThreadPool;

// --- VkStructureType values this subsystem uses --------------------------------
// Hand-typed, because the tree has no Vulkan headers and takes no SDK dependency
// (AGENTS_VULKAN.md §3). They live in the header rather than in the .cpp so that
// Gate AO can assert them against the Khronos registry -- a constant nothing can
// address is a constant nothing can check.
//
// This one earned its name: until Gate AO, vk_uma_ctx.cpp chained 1000072001 into
// a VkBufferCreateInfo. That value is VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
// the buffer one is 1000072000. Both structures are 24 bytes with identical layout,
// so the mistake type-checked, passed every device-free gate, and could only have
// been surfaced by a validation layer -- which this tree does not run.
constexpr uint32_t kVkStructureTypeExternalMemoryBufferCreateInfo = 1000072000u;

// ============================================================================
// Zero-SDK Dynamic Vulkan 1.3 UMA Loader, SPIR-V Compute Pipeline & COPE
// Dynamically probes libvulkan.so.1 / vulkan-1.dll at runtime without requiring
// Vulkan headers or SDK at build time. Compiles the pre-assembled SPIR-V 1.3
// F32 GEMM compute pipeline, imports StaticArena zero-copy via coherent
// VK_EXT_external_memory_host, and dispatches F32 prefill GEMMs above COPE
// crossover N* (quantized weights and N < N* route to CPU SIMD).
// ============================================================================
struct VulkanUmaContext {
    void*    lib_handle             = nullptr;
    void*    instance               = nullptr;
    void*    phys_device            = nullptr;
    void*    device                 = nullptr;
    void*    compute_queue          = nullptr;
    void*    get_dev_proc_fn        = nullptr;
    void*    destroy_inst_fn        = nullptr;

    // Zero-copy imported StaticArena + SPIR-V compute pipeline handles (64-bit non-dispatchable)
    void*    host_arena_base        = nullptr;
    size_t   host_arena_bytes       = 0;
    uint64_t arena_dev_mem          = 0;
    uint64_t arena_vk_buf           = 0;
    uint64_t shader_module          = 0;
    uint64_t desc_set_layout        = 0;
    uint64_t pipeline_layout        = 0;
    uint64_t compute_pipeline       = 0;
    uint64_t desc_pool              = 0;
    uint64_t desc_set               = 0;
    uint64_t cmd_pool               = 0;
    void*    cmd_buf                = nullptr;

    uint32_t compute_queue_family   = 0xFFFFFFFFu;
    bool     available              = false;
    bool     unified_memory         = false;
    bool     external_host_mem      = false;
    bool     pipeline_ready         = false;
    uint32_t crossover_batch_n_star = 0xFFFFFFFFu; // COPE min batch size N* where iGPU beats CPU
    char     device_name[128]{};
};

bool init_vulkan_uma(VulkanUmaContext* ctx, void* host_arena_base, size_t host_arena_bytes) noexcept;
void shutdown_vulkan_uma(VulkanUmaContext* ctx) noexcept;

bool probe_vulkan_uma_capabilities(VulkanUmaContext* ctx, void* get_proc_fn,
                                   void* host_arena_base, size_t host_arena_bytes) noexcept;
void destroy_vulkan_uma_pipeline(VulkanUmaContext* ctx) noexcept;
bool should_offload_batch_to_uma(const VulkanUmaContext& ctx, uint32_t batch_tokens) noexcept;

// Dispatches Y[N, M] = X[N, K] * W[M, K]^T via zero-copy Vulkan 1.3 UMA compute if
// pipeline_ready && N >= crossover_batch_n_star && pointers lie in StaticArena;
// otherwise executes deterministic multi-threaded CPU SIMD fallback!
bool dispatch_uma_prefill_f32_gemm(VulkanUmaContext* ctx, const float* w_ptr,
                                   const float* x_ptr, float* y_ptr,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   ThreadPool* cpu_pool = nullptr) noexcept;

} // namespace moksha

#endif // MOKSHA_VULKAN_LOADER_H
