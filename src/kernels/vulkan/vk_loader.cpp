#include "src/kernels/vulkan/vk_loader.h"
#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace moksha {

namespace {

using PFN_vkVoidFunction = void (*)();
using VkInstance         = void*;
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

using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction (*)(VkInstance, const char*);
using PFN_vkCreateInstance      = VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance     = void (*)(VkInstance, const void*);

} // namespace

bool init_vulkan_uma(VulkanUmaContext* ctx, void* host_arena_base, size_t host_arena_bytes) noexcept {
    if (!ctx) return false;
    shutdown_vulkan_uma(ctx);
    *ctx = VulkanUmaContext{};
    ctx->crossover_batch_n_star = 0xFFFFFFFFu;
    ctx->compute_queue_family   = 0xFFFFFFFFu;

#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    if (!lib) return false;
    // FARPROC is a function pointer of unspecified signature, so a direct
    // function-pointer-to-function-pointer cast is a type-punning conversion that
    // GCC and Clang warn about under -Wcast-function-type and MinGW rejects
    // outright. Routing through void* is the standard-safe form: it is the
    // conversion the C ABI actually performs, and it keeps -Werror quiet on every
    // compiler without #ifdefs. (Reported as a MinGW build failure 2026-12-06.)
    auto get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        reinterpret_cast<void*>(GetProcAddress(lib, "vkGetInstanceProcAddr")));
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

    ctx->instance        = inst;
    ctx->destroy_inst_fn = reinterpret_cast<void*>(get_proc(inst, "vkDestroyInstance"));

    if (!probe_vulkan_uma_capabilities(ctx, reinterpret_cast<void*>(get_proc),
                                       host_arena_base, host_arena_bytes)) {
        shutdown_vulkan_uma(ctx);
        return false;
    }
    return true;
}

void shutdown_vulkan_uma(VulkanUmaContext* ctx) noexcept {
    if (!ctx) return;
    destroy_vulkan_uma_pipeline(ctx);
    if (ctx->instance && ctx->destroy_inst_fn) {
        auto destroy_fn = reinterpret_cast<PFN_vkDestroyInstance>(ctx->destroy_inst_fn);
        destroy_fn(ctx->instance, nullptr);
    }
    ctx->instance        = nullptr;
    ctx->phys_device     = nullptr;
    ctx->destroy_inst_fn = nullptr;
    if (ctx->lib_handle) {
#if defined(_WIN32)
        FreeLibrary(reinterpret_cast<HMODULE>(ctx->lib_handle));
#else
        dlclose(ctx->lib_handle);
#endif
        ctx->lib_handle = nullptr;
    }
    ctx->available              = false;
    ctx->unified_memory         = false;
    ctx->external_host_mem      = false;
    ctx->pipeline_ready         = false;
    ctx->compute_queue_family   = 0xFFFFFFFFu;
    ctx->crossover_batch_n_star = 0xFFFFFFFFu;
}

} // namespace moksha
