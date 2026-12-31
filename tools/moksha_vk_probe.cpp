// ============================================================================
// moksha-vk-probe -- ask the Vulkan driver what it has, and say why Moksha's
// zero-copy UMA path would or would not accept it.
//
// This tool exists because `--vulkan-uma` is silent. When the engine declines a
// device it returns false from init_vulkan_uma() and execution simply continues
// on the CPU with no message. On a machine where the user expects the GPU to be
// used, that silence is indistinguishable from "not implemented". This tool
// reproduces every precondition in src/kernels/vulkan/vk_uma_ctx.cpp against the
// real driver and prints the verdict per condition, so a failure has a name.
//
// >>> IT DELIBERATELY DOES NOT INCLUDE VULKAN HEADERS. <<<
// Moksha builds with no Vulkan SDK and no shaderc (see AGENTS_VULKAN.md). This
// tool re-declares the minimum C ABI it needs and dlopen()s the ICD loader,
// exactly as src/kernels/vulkan/vk_loader.cpp does. If you find yourself adding
// `#include <vulkan/vulkan.h>` here, stop: that turns a zero-dependency build
// into one that needs the SDK.
//
// Read-only. Allocates nothing on the device, submits no work, writes no files.
// ============================================================================
#include <cstdint>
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

namespace {

// --- minimal Vulkan C ABI -----------------------------------------------------
using VkInstance        = void*;
using VkPhysicalDevice  = void*;
using VkResult          = int32_t;
using PFN_vkVoidFunction = void (*)();

// VK_SUCCESS. Anything else is a failure for our purposes.
constexpr VkResult kVkSuccess = 0;

// VK_STRUCTURE_TYPE_APPLICATION_INFO / INSTANCE_CREATE_INFO (Vulkan 1.0, never changed).
constexpr uint32_t kSTypeApplicationInfo     = 0u;
constexpr uint32_t kSTypeInstanceCreateInfo  = 1u;

// VK_PHYSICAL_DEVICE_TYPE_*
const char* device_type_name(uint32_t t) {
    switch (t) {
        case 0: return "OTHER";
        case 1: return "INTEGRATED_GPU";
        case 2: return "DISCRETE_GPU";
        case 3: return "VIRTUAL_GPU";
        case 4: return "CPU";
        default: return "(unknown)";
    }
}

// VK_API_VERSION_1_3 == (1<<22)|(3<<12)
constexpr uint32_t kVkApi13 = (1u << 22) | (3u << 12);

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

// The five fields we read. NOTE: this is NOT the full VkPhysicalDeviceProperties.
// deviceType is at offset 16 and deviceName at 20 in the real struct too, so these
// reads are sound -- but see AGENTS_VULKAN.md: limits[126] follows deviceName and is
// deliberately treated as an opaque blob (vk_uma_ctx.cpp calls it
// `uuid_limits_sparse[600]`). Read individual limits with a named helper struct.
struct VkPhysicalDevicePropertiesHead {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char     deviceName[256];
};

struct VkQueueFamilyPropertiesHead {
    uint32_t queueFlags;   // bit 0x02 = VK_QUEUE_COMPUTE_BIT
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity_w;
    uint32_t minImageTransferGranularity_h;
    uint32_t minImageTransferGranularity_d;
};

struct VkExtensionProperties {
    char     extensionName[256];
    uint32_t specVersion;
};

struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    struct { uint32_t propertyFlags; uint32_t heapIndex; } memoryTypes[32];
    uint32_t memoryHeapCount;
    struct { uint64_t size; uint32_t flags; } memoryHeaps[16];
};

// --- loader -------------------------------------------------------------------
#if defined(_WIN32)
void*       g_lib  = nullptr;
// GetProcAddress returns FARPROC, a function pointer of no fixed signature. Exposing
// that to the call sites forces a function-pointer-to-function-pointer cast, which
// -Wcast-function-type rejects and MinGW rejects under -Werror. Launder it to void*
// here -- the conversion the C ABI performs anyway -- so every call site does the
// one cast that is well-defined. (This exact defect was found by the MinGW CI job
// added in the same commit as this file's first failing build.)
#define VK_SYM(name) reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(g_lib), name))
#else
void*       g_lib  = nullptr;
#define VK_SYM(name) dlsym(g_lib, name)
#endif

int print_pass(const char* what)  { std::printf("  [ pass ] %s\n", what); return 0; }
int print_fail(const char* what)  { std::printf("  [ FAIL ] %s\n", what); return 1; }

} // namespace

int main() {
    std::printf("moksha-vk-probe -- would Moksha's zero-copy UMA path accept this machine?\n\n");

    // ---- 1. Is there an ICD loader at all? -----------------------------------
    // Same two names, same order, as vk_loader.cpp:60-61 (and -1.dll on Windows).
    std::printf("[1] ICD loader\n");
#if defined(_WIN32)
    g_lib = reinterpret_cast<void*>(LoadLibraryA("vulkan-1.dll"));
    if (!g_lib) return print_fail("vulkan-1.dll not found -- install the GPU vendor driver");
#else
    g_lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_lib) g_lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_lib) {
        print_fail("libvulkan.so.1 not found");
        std::printf("         fix: Debian/Ubuntu `apt install libvulkan1` + the vendor ICD package\n");
        std::printf("              (mesa-vulkan-drivers covers AMD and Intel -- level-zero is a different API)\n");
        std::printf("         the GPU's kernel driver can be perfectly fine and this still missing.\n");
        return 1;
    }
#endif
    print_pass("loader opened");

    auto get_instance_proc = reinterpret_cast<PFN_vkVoidFunction (*)(VkInstance, const char*)>(
        VK_SYM("vkGetInstanceProcAddr"));
    if (!get_instance_proc) return print_fail("vkGetInstanceProcAddr missing");

    // ---- 2. Is there any ICD installed (json manifest)? ----------------------
    std::printf("\n[2] ICD manifest presence\n");
    // A loader with no ICD returns VK_ERROR_INCOMPATIBLE_DRIVER from vkCreateInstance.
    // We do not guess from paths; we let the next step prove it.

    auto create_instance = reinterpret_cast<VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*)>(
        get_instance_proc(nullptr, "vkCreateInstance"));
    if (!create_instance) return print_fail("vkCreateInstance missing");

    VkApplicationInfo app{};
    app.sType            = kSTypeApplicationInfo;
    app.pApplicationName = "moksha-vk-probe";
    app.apiVersion       = kVkApi13;  // vk_loader.cpp:84 requests 1.3

    VkInstanceCreateInfo ici{};
    ici.sType            = kSTypeInstanceCreateInfo;
    ici.pApplicationInfo = &app;

    VkInstance instance = nullptr;
    const VkResult ci = create_instance(&ici, nullptr, &instance);
    if (ci != kVkSuccess) {
        print_fail("vkCreateInstance(Vulkan 1.3) returned an error");
        std::printf("         VkResult = %d. -9 = VK_ERROR_INCOMPATIBLE_DRIVER, meaning the loader\n", (int)ci);
        std::printf("         found no ICD: install mesa-vulkan-drivers (AMD/Intel) or the vendor ICD.\n");
        std::printf("         -7 = VK_ERROR_EXTENSION_NOT_PRESENT (unexpected: we request no extensions).\n");
        return 1;
    }
    print_pass("vkCreateInstance(1.3) succeeded");
    std::printf("         NOTE: this only means SOME ICD answers. It does not mean the GPU you\n");
    std::printf("         care about is the one enumerated. Read on.\n");

    auto destroy_instance = reinterpret_cast<void (*)(VkInstance, const void*)>(
        get_instance_proc(instance, "vkDestroyInstance"));
    auto enum_devices = reinterpret_cast<VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*)>(
        get_instance_proc(instance, "vkEnumeratePhysicalDevices"));
    auto get_props = reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDevicePropertiesHead*)>(
        get_instance_proc(instance, "vkGetPhysicalDeviceProperties"));
    auto get_qfam = reinterpret_cast<void (*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyPropertiesHead*)>(
        get_instance_proc(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto get_mem = reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*)>(
        get_instance_proc(instance, "vkGetPhysicalDeviceMemoryProperties"));
    auto enum_exts = reinterpret_cast<VkResult (*)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*)>(
        get_instance_proc(instance, "vkEnumerateDeviceExtensionProperties"));

    if (!enum_devices || !get_props || !get_qfam || !get_mem || !enum_exts) {
        if (destroy_instance) destroy_instance(instance, nullptr);
        return print_fail("a core device-level entry point is missing");
    }

    // ---- 3. Enumerate, exactly as the engine does ----------------------------
    // vk_uma_ctx.cpp caps the scan at 8 devices. Mirror that, and say what we cut.
    uint32_t dev_count = 0;
    if (enum_devices(instance, &dev_count, nullptr) != kVkSuccess || dev_count == 0) {
        if (destroy_instance) destroy_instance(instance, nullptr);
        return print_fail("no physical devices enumerated");
    }
    std::printf("\n[3] physical devices: %u found", dev_count);
    if (dev_count > 8) std::printf("  (Moksha scans only the first 8 -- vk_uma_ctx.cpp:633)");
    std::printf("\n");

    uint32_t scan = dev_count > 8 ? 8 : dev_count;
    VkPhysicalDevice devs[8]{};
    enum_devices(instance, &scan, devs);

    int  selected        = -1;   // the device init_vulkan_uma() would keep
    bool selected_uma    = false;
    bool selected_xhost  = false;

    for (uint32_t i = 0; i < scan; ++i) {
        VkPhysicalDevicePropertiesHead props{};
        get_props(devs[i], &props);

        std::printf("\n  device %u: %s\n", i, props.deviceName);
        std::printf("    type          : %s (%u)\n", device_type_name(props.deviceType), props.deviceType);
        std::printf("    apiVersion    : %u.%u.%u\n",
                    (props.apiVersion >> 22) & 0x7Fu,
                    (props.apiVersion >> 12) & 0x3FFu,
                    props.apiVersion & 0xFFFu);
        std::printf("    vendorID      : 0x%04X%s\n", props.vendorID,
                    props.vendorID == 0x1002 ? " (AMD)" :
                    props.vendorID == 0x8086 ? " (Intel)" :
                    props.vendorID == 0x10DE ? " (NVIDIA)" :
                    props.vendorID == 0x5143 ? " (Qualcomm)" : "");

        // -- queue family with compute --
        uint32_t q_cnt = 0;
        get_qfam(devs[i], &q_cnt, nullptr);
        if (q_cnt > 16) q_cnt = 16;
        VkQueueFamilyPropertiesHead qprops[16]{};
        get_qfam(devs[i], &q_cnt, qprops);
        bool has_compute = false;
        for (uint32_t q = 0; q < q_cnt; ++q) {
            if ((qprops[q].queueFlags & 0x02u) != 0 && qprops[q].queueCount > 0) { has_compute = true; break; }
        }
        std::printf("    compute queue : %s\n", has_compute ? "yes" : "NO -- device is skipped");

        // -- VK_EXT_external_memory_host --
        uint32_t ext_cnt = 0;
        bool has_xhost = false;
        if (enum_exts(devs[i], nullptr, &ext_cnt, nullptr) == kVkSuccess && ext_cnt > 0) {
            if (ext_cnt > 256) ext_cnt = 256;
            VkExtensionProperties exts[256]{};
            if (enum_exts(devs[i], nullptr, &ext_cnt, exts) == kVkSuccess) {
                for (uint32_t e = 0; e < ext_cnt; ++e) {
                    if (std::strcmp(exts[e].extensionName, "VK_EXT_external_memory_host") == 0) {
                        has_xhost = true;
                    }
                }
            }
        }
        std::printf("    ext_memory_host: %s%s\n", has_xhost ? "yes" : "NO",
                    has_xhost ? "" : "  (this alone disables the path: vk_uma_ctx.cpp:684-700)");

        // -- memory types: the loader must offer HOST_VISIBLE|HOST_COHERENT --
        // vk_uma_ctx.cpp:440-445 intersects the buffer's memoryTypeBits with this
        // and requires (flags & 0x06) == 0x06, i.e. BOTH bits. A non-coherent
        // host-visible type is rejected outright -- there is no flush/invalidate
        // path anywhere in the tree.
        VkPhysicalDeviceMemoryProperties mem{};
        get_mem(devs[i], &mem);
        int  coherent_visible = -1;
        int  visible_only     = -1;
        int  device_local     = -1;
        for (uint32_t m = 0; m < mem.memoryTypeCount && m < 32; ++m) {
            const uint32_t f = mem.memoryTypes[m].propertyFlags;
            if ((f & 0x06u) == 0x06u && coherent_visible < 0) coherent_visible = (int)m;
            if ((f & 0x02u) != 0 && coherent_visible < 0 && visible_only < 0) visible_only = (int)m;
            if ((f & 0x01u) != 0 && device_local < 0) device_local = (int)m;
        }
        std::printf("    mem types     : %u\n", mem.memoryTypeCount);
        std::printf("    HOST_VISIBLE|HOST_COHERENT : %s\n",
                    coherent_visible >= 0 ? "present" : "ABSENT -- import cannot pick a memory type");
        if (coherent_visible < 0 && visible_only >= 0) {
            std::printf("         (a HOST_VISIBLE-but-not-COHERENT type exists at index %d;\n", visible_only);
            std::printf("          Moksha has no vkFlushMappedMemoryRanges/vkInvalidateMappedMemoryRanges\n");
            std::printf("          anywhere, so it cannot legally use it. See AGENTS_VULKAN.md trap T4.)\n");
        }
        (void)device_local;

        // -- heaps, so a big-BAR card is visible as a fact rather than a guess --
        std::printf("    heaps         :\n");
        for (uint32_t h = 0; h < mem.memoryHeapCount && h < 16; ++h) {
            std::printf("      heap %u: %.2f GiB%s\n", h,
                        (double)mem.memoryHeaps[h].size / (1024.0 * 1024.0 * 1024.0),
                        (mem.memoryHeaps[h].flags & 0x01u) ? "  DEVICE_LOCAL" : "  (host)");
        }

        // -- the actual verdict, replicating vk_uma_ctx.cpp:679-696 ------------
        // is_igpu == (deviceType == 1). A discrete card is 2 and can never be
        // unified_memory, so should_offload_batch_to_uma() is false forever.
        const bool is_igpu = (props.deviceType == 1);
        const bool would_keep = (is_igpu || selected < 0);
        std::printf("    --- verdict ---\n");
        if (is_igpu && !has_xhost) {
            std::printf("    device kept as UMA target, but external_host_mem = NO\n");
            std::printf("      => pipeline_ready stays false => every GEMM is the CPU loop.\n");
        } else if (is_igpu) {
            std::printf("    device ACCEPTED: iGPU + external_memory_host + coherent memory\n");
            std::printf("      => the GPU path can arm. It has still never been observed to produce\n");
            std::printf("         correct output -- see AGENTS_VULKAN.md step 4.\n");
        } else if (!has_compute) {
            std::printf("    device skipped (no compute queue)\n");
        } else {
            std::printf("    device REJECTED for UMA: type is DISCRETE_GPU, and\n");
            std::printf("      vk_uma_ctx.cpp:679 tests deviceType == 1 strictly.\n");
            std::printf("      unified_memory = false => should_offload_batch_to_uma() is false\n");
            std::printf("      for every batch size => zero dispatches. This is not a driver\n");
            std::printf("      problem and not an AMD problem; Vulkan itself is fine here.\n");
            std::printf("      (Trap T1 in AGENTS_VULKAN.md. Fixing it is ~40 lines plus a shader\n");
            std::printf("       that can actually beat AVX2 -- read part 4 before starting.)\n");
        }

        if (would_keep && has_compute && selected < 0) {
            selected       = (int)i;
            selected_uma   = is_igpu;
            selected_xhost = has_xhost;
        } else if (would_keep && has_compute && is_igpu && !selected_uma) {
            // the loop in vk_uma_ctx.cpp prefers the first iGPU, then breaks
            selected       = (int)i;
            selected_uma   = is_igpu;
            selected_xhost = has_xhost;
        }
    }

    // ---- 4. Summary ----------------------------------------------------------
    std::printf("\n[4] summary\n");
    if (selected < 0) {
        std::printf("  no device is even a candidate. Nothing to measure.\n");
    } else if (selected_uma && selected_xhost) {
        std::printf("  selected device index %d -- the UMA path CAN arm on this machine.\n", selected);
        std::printf("  Next: run a F32-router model with --vulkan-uma and prove a dispatch happens.\n");
        std::printf("  Do not quote a speedup before that; there is no counter in the engine yet.\n");
    } else if (selected_uma) {
        std::printf("  selected device index %d is an iGPU but lacks VK_EXT_external_memory_host.\n", selected);
        std::printf("  Update the driver, or this machine cannot use the path at all.\n");
    } else {
        std::printf("  selected device index %d is DISCRETE. Moksha will compile its Vulkan code,\n", selected);
        std::printf("  run its gates, and never dispatch a single workgroup on it.\n");
        std::printf("  That is the current, intended behaviour -- see AGENTS_VULKAN.md part 4.\n");
    }
    std::printf("\n  A build succeeding proves nothing about the GPU. This probe proves a device\n");
    std::printf("  exists and whether the gate would accept it -- still not that anything computes.\n");

    if (destroy_instance) destroy_instance(instance, nullptr);
    return 0;
}
