#include "src/kernels/vulkan/vk_loader.h"
#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace moksha {

namespace {

// Minimal Vulkan C ABI subset for zero-SDK dynamic device & UMA discovery
using PFN_vkVoidFunction = void (*)();
using VkInstance         = void*;
using VkPhysicalDevice   = void*;
using VkResult           = int32_t;

struct VkApplicationInfo {
    uint32_t    sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t    applicationVersion;
    const char* pEngineName;
    uint32_t    engineVersion;
    uint32_t    apiVersion;
};

struct VkInstanceCreateInfo {
    uint32_t                 sType;
    const void*              pNext;
    uint32_t                 flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char* const*       ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char* const*       ppEnabledExtensionNames;
};

struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType; // 1 = INTEGRATED_GPU (UMA!)
    char     deviceName[256];
    uint8_t  uuid_and_limits[600]; // Sufficient room for driver writeback
};

using PFN_vkGetInstanceProcAddr        = PFN_vkVoidFunction (*)(VkInstance, const char*);
using PFN_vkCreateInstance             = VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance            = void (*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices   = VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties= void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);

} // namespace

bool init_vulkan_uma(VulkanUmaContext* ctx, void* /*host_arena_base*/, size_t /*host_arena_bytes*/) noexcept {
    if (!ctx) return false;
    *ctx = VulkanUmaContext{};
    ctx->crossover_batch_n_star = 0xFFFFFFFFu;

#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    if (!lib) return false;
    auto get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(lib, "vkGetInstanceProcAddr"));
    ctx->lib_handle = reinterpret_cast<void*>(lib);
#else
    void* lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
    auto get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
    ctx->lib_handle = lib;
#endif

    if (!get_proc) {
        shutdown_vulkan_uma(ctx);
        return false;
    }

    auto create_inst = reinterpret_cast<PFN_vkCreateInstance>(get_proc(nullptr, "vkCreateInstance"));
    if (!create_inst) {
        shutdown_vulkan_uma(ctx);
        return false;
    }

    VkApplicationInfo app{};
    app.sType              = 0; // VK_STRUCTURE_TYPE_APPLICATION_INFO
    app.pApplicationName   = "Moksha";
    app.applicationVersion = 1;
    app.pEngineName        = "Moksha";
    app.engineVersion      = 1;
    app.apiVersion         = (1u << 22) | (3u << 12); // Vulkan 1.3

    VkInstanceCreateInfo ci{};
    ci.sType            = 1; // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    ci.pApplicationInfo = &app;

    VkInstance inst = nullptr;
    if (create_inst(&ci, nullptr, &inst) != 0 || !inst) {
        shutdown_vulkan_uma(ctx);
        return false;
    }

    auto enum_devs = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(get_proc(inst, "vkEnumeratePhysicalDevices"));
    auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(get_proc(inst, "vkGetPhysicalDeviceProperties"));
    auto destroy_i = reinterpret_cast<PFN_vkDestroyInstance>(get_proc(inst, "vkDestroyInstance"));

    uint32_t dev_count = 0;
    if (enum_devs && get_props && enum_devs(inst, &dev_count, nullptr) == 0 && dev_count > 0) {
        VkPhysicalDevice devs[8]{};
        if (dev_count > 8) dev_count = 8;
        if (enum_devs(inst, &dev_count, devs) == 0) {
            for (uint32_t i = 0; i < dev_count; ++i) {
                VkPhysicalDeviceProperties props{};
                get_props(devs[i], &props);
                // Prefer INTEGRATED_GPU (deviceType == 1: Intel Arc Xe-LPG, Adreno, Mali UMA)
                if (props.deviceType == 1 || i == 0) {
                    ctx->available      = true;
                    ctx->unified_memory = (props.deviceType == 1);
                    ctx->crossover_batch_n_star = ctx->unified_memory ? 16u : 64u;
                    std::snprintf(ctx->device_name, sizeof(ctx->device_name), "%.120s", props.deviceName);
                    if (props.deviceType == 1) break;
                }
            }
        }
    }

    if (destroy_i) destroy_i(inst, nullptr);
    if (!ctx->available) {
        shutdown_vulkan_uma(ctx);
        return false;
    }
    return true;
}

void shutdown_vulkan_uma(VulkanUmaContext* ctx) noexcept {
    if (!ctx) return;
    if (ctx->lib_handle) {
#if defined(_WIN32)
        FreeLibrary(reinterpret_cast<HMODULE>(ctx->lib_handle));
#else
        dlclose(ctx->lib_handle);
#endif
        ctx->lib_handle = nullptr;
    }
    ctx->available      = false;
    ctx->unified_memory = false;
}

} // namespace moksha
