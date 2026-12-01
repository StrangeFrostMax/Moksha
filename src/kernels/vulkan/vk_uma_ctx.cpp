#include "src/kernels/vulkan/vk_loader.h"
#include "src/core/topology.h"
#include "src/core/types.h"
#include <cstdio>
#include <cstring>

namespace moksha {

namespace {

using PFN_vkVoidFunction = void (*)();
using VkInstance         = void*;
using VkPhysicalDevice   = void*;
using VkResult           = int32_t;

struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType; // 1 = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU (UMA!)
    char     deviceName[256];
    uint8_t  uuid_limits_sparse[600]; // Covers full 824-byte Vulkan 1.3 struct
};

struct VkExtensionProperties {
    char     extensionName[256];
    uint32_t specVersion;
};

struct VkQueueFamilyProperties {
    uint32_t queueFlags; // bit 1 (0x02) = VK_QUEUE_COMPUTE_BIT
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
};

using PFN_vkGetInstanceProcAddr                 = PFN_vkVoidFunction (*)(VkInstance, const char*);
using PFN_vkEnumeratePhysicalDevices            = VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties         = void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkEnumerateDeviceExtensionProperties  = VkResult (*)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void (*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);

} // namespace

bool probe_vulkan_uma_capabilities(VulkanUmaContext* ctx, void* get_proc_raw,
                                   void* host_arena_base, size_t host_arena_bytes) noexcept {
    if (!ctx || !ctx->instance || !get_proc_raw) return false;
    auto get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(get_proc_raw);

    auto enum_devs = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        get_proc(ctx->instance, "vkEnumeratePhysicalDevices"));
    auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        get_proc(ctx->instance, "vkGetPhysicalDeviceProperties"));
    auto enum_exts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        get_proc(ctx->instance, "vkEnumerateDeviceExtensionProperties"));
    auto get_qfam  = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        get_proc(ctx->instance, "vkGetPhysicalDeviceQueueFamilyProperties"));

    if (!enum_devs || !get_props || !get_qfam) return false;

    uint32_t dev_count = 0;
    if (enum_devs(ctx->instance, &dev_count, nullptr) != 0 || dev_count == 0) {
        return false;
    }
    if (dev_count > 8) dev_count = 8;
    VkPhysicalDevice devs[8]{};
    if (enum_devs(ctx->instance, &dev_count, devs) != 0) {
        return false;
    }

    const bool arena_page_aligned =
        host_arena_base != nullptr &&
        ((reinterpret_cast<uintptr_t>(host_arena_base) & (kSectorSize - 1)) == 0) &&
        ((host_arena_bytes & (kSectorSize - 1)) == 0);

    for (uint32_t i = 0; i < dev_count; ++i) {
        VkPhysicalDeviceProperties props{};
        get_props(devs[i], &props);

        // Locate a queue family supporting VK_QUEUE_COMPUTE_BIT (0x02)
        uint32_t q_cnt = 0;
        get_qfam(devs[i], &q_cnt, nullptr);
        if (q_cnt == 0) continue;
        if (q_cnt > 16) q_cnt = 16;
        VkQueueFamilyProperties qprops[16]{};
        get_qfam(devs[i], &q_cnt, qprops);
        uint32_t comp_qf = 0xFFFFFFFFu;
        for (uint32_t q = 0; q < q_cnt; ++q) {
            if ((qprops[q].queueFlags & 0x02u) != 0 && qprops[q].queueCount > 0) {
                comp_qf = q;
                break;
            }
        }
        if (comp_qf == 0xFFFFFFFFu) continue;

        // Check VK_EXT_external_memory_host for zero-copy StaticArena import
        bool has_ext_host = false;
        if (enum_exts && arena_page_aligned) {
            uint32_t ext_cnt = 0;
            if (enum_exts(devs[i], nullptr, &ext_cnt, nullptr) == 0 && ext_cnt > 0) {
                if (ext_cnt > 256) ext_cnt = 256;
                VkExtensionProperties exts[256]{};
                if (enum_exts(devs[i], nullptr, &ext_cnt, exts) == 0) {
                    for (uint32_t e = 0; e < ext_cnt; ++e) {
                        if (std::strcmp(exts[e].extensionName, "VK_EXT_external_memory_host") == 0) {
                            has_ext_host = true;
                            break;
                        }
                    }
                }
            }
        }

        const bool is_igpu = (props.deviceType == 1);
        if (is_igpu || !ctx->available) {
            ctx->phys_device          = devs[i];
            ctx->compute_queue_family = comp_qf;
            ctx->available            = true;
            ctx->unified_memory       = is_igpu;
            ctx->external_host_mem    = has_ext_host;
            std::snprintf(ctx->device_name, sizeof(ctx->device_name), "%.120s", props.deviceName);

            // COPE Crossover Calibration (ARCHITECTURE_PLAN.md §4.5):
            //   - N = 1 decode ALWAYS stays on CPU (zero command-buffer launch latency!).
            //   - Zero-copy UMA iGPU with VK_EXT_external_memory_host crosses over at N* = 16
            //     (or N* = 24 if host CPU already has native 256-bit AVX-VNNI).
            //   - Non-UMA / non-host-import devices require PCIe staging -> conservative N* = 128.
            const CpuFeatures& cpu = detect_cpu_features();
            if (is_igpu && has_ext_host) {
                ctx->crossover_batch_n_star = cpu.has_avx_vnni ? 24u : 16u;
            } else if (is_igpu) {
                ctx->crossover_batch_n_star = 32u;
            } else {
                ctx->crossover_batch_n_star = 128u;
            }
            if (is_igpu) break;
        }
    }

    return ctx->available;
}

bool should_offload_batch_to_uma(const VulkanUmaContext& ctx, uint32_t batch_tokens) noexcept {
    // Strictly never offload single-token decode (N = 1) or non-UMA batches below N*
    return ctx.available && ctx.unified_memory && ctx.external_host_mem &&
           (batch_tokens >= ctx.crossover_batch_n_star);
}

} // namespace moksha
