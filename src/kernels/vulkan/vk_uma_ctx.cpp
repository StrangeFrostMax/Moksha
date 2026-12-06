#include "src/kernels/vulkan/vk_loader.h"
#include "src/kernels/vulkan/vk_spirv_gemm.h"
#include "src/core/threadpool.h"
#include "src/core/topology.h"
#include "src/core/types.h"
#include "src/kernels/dispatch.h"
#include <cstdio>
#include <cstring>

namespace moksha {

namespace {


using PFN_vkVoidFunction = void (*)();
using VkInstance         = void*;
using VkPhysicalDevice   = void*;
using VkDevice           = void*;
using VkQueue            = void*;
using VkCommandBuffer    = void*;
using VkResult           = int32_t;

struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType; // 1 = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU (UMA!)
    char     deviceName[256];
    uint8_t  uuid_limits_sparse[600];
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

struct VkDeviceQueueCreateInfo {
    uint32_t     sType; // 2 = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
    const void*  pNext;
    uint32_t     flags;
    uint32_t     queueFamilyIndex;
    uint32_t     queueCount;
    const float* pQueuePriorities;
};

struct VkDeviceCreateInfo {
    uint32_t                       sType; // 3 = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO
    const void*                    pNext;
    uint32_t                       flags;
    uint32_t                       queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t                       enabledLayerCount;
    const char* const*             ppEnabledLayerNames;
    uint32_t                       enabledExtensionCount;
    const char* const*             ppEnabledExtensionNames;
    const void*                    pEnabledFeatures;
};

struct VkShaderModuleCreateInfo {
    uint32_t        sType; // 16 = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO
    const void*     pNext;
    uint32_t        flags;
    size_t          codeSize;
    const uint32_t* pCode;
};

struct VkDescriptorSetLayoutBinding {
    uint32_t    binding;
    uint32_t    descriptorType;  // 7 = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    uint32_t    descriptorCount; // 1
    uint32_t    stageFlags;      // 0x20 = VK_SHADER_STAGE_COMPUTE_BIT
    const void* pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
    uint32_t                            sType; // 32
    const void*                         pNext;
    uint32_t                            flags;
    uint32_t                            bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
    uint32_t stageFlags; // 0x20 = VK_SHADER_STAGE_COMPUTE_BIT
    uint32_t offset;
    uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
    uint32_t                   sType; // 30
    const void*                pNext;
    uint32_t                   flags;
    uint32_t                   setLayoutCount;
    const uint64_t*            pSetLayouts;
    uint32_t                   pushConstantRangeCount;
    const VkPushConstantRange* pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
    uint32_t    sType; // 18
    const void* pNext;
    uint32_t    flags;
    uint32_t    stage; // 0x20 = VK_SHADER_STAGE_COMPUTE_BIT
    uint64_t    module;
    const char* pName;
    const void* pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    uint32_t                        sType; // 29
    const void*                     pNext;
    uint32_t                        flags;
    VkPipelineShaderStageCreateInfo stage;
    uint64_t                        layout;
    uint64_t                        basePipelineHandle;
    int32_t                         basePipelineIndex;
};

struct VkExternalMemoryBufferCreateInfo {
    uint32_t    sType;       // 1000072000 = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO
                             // (was documented as 1000072001, which is the IMAGE one -- see Gate AO)
    const void* pNext;
    uint32_t    handleTypes; // 0x80 = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
};

struct VkBufferCreateInfo {
    uint32_t        sType; // 12
    const void*     pNext;
    uint32_t        flags;
    uint64_t        size;
    uint32_t        usage;       // 0x20 = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    uint32_t        sharingMode; // 0 = VK_SHARING_MODE_EXCLUSIVE
    uint32_t        queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};

struct VkMemoryType {
    uint32_t propertyFlags; // 0x02 = HOST_VISIBLE, 0x04 = HOST_COHERENT
    uint32_t heapIndex;
};

struct VkMemoryHeap {
    uint64_t size;
    uint32_t flags;
    uint32_t pad;
};

struct VkPhysicalDeviceMemoryProperties {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};

struct VkPhysicalDeviceExternalMemoryHostPropertiesEXT {
    uint32_t sType; // 1000178002 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT
    void*    pNext;
    uint64_t minImportedHostPointerAlignment;
};

struct VkPhysicalDeviceProperties2 {
    uint32_t                   sType; // 1000059001 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
    void*                      pNext;
    VkPhysicalDeviceProperties properties;
};

struct VkMemoryRequirements {
    uint64_t size;
    uint64_t alignment;
    uint32_t memoryTypeBits;
};

struct VkMemoryBarrier {
    uint32_t    sType;         // 46 = VK_STRUCTURE_TYPE_MEMORY_BARRIER
    const void* pNext;
    uint32_t    srcAccessMask; // 0x40 = VK_ACCESS_SHADER_WRITE_BIT
    uint32_t    dstAccessMask; // 0x2000 = VK_ACCESS_HOST_READ_BIT
};

struct VkMemoryHostPointerPropertiesEXT {
    uint32_t sType; // 1000178001 = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT
    void*    pNext;
    uint32_t memoryTypeBits;
};

struct VkImportMemoryHostPointerInfoEXT {
    uint32_t    sType;      // 1000178000 = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT
    const void* pNext;
    uint32_t    handleType; // 0x80 = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
    void*       pHostPointer;
};

struct VkMemoryAllocateInfo {
    uint32_t    sType; // 5
    const void* pNext;
    uint64_t    allocationSize;
    uint32_t    memoryTypeIndex;
};

struct VkDescriptorPoolSize {
    uint32_t type; // 7 = STORAGE_BUFFER
    uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
    uint32_t                    sType; // 33
    const void*                 pNext;
    uint32_t                    flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
    uint32_t        sType; // 34
    const void*     pNext;
    uint64_t        descriptorPool;
    uint32_t        descriptorSetCount;
    const uint64_t* pSetLayouts;
};

struct VkDescriptorBufferInfo {
    uint64_t buffer;
    uint64_t offset;
    uint64_t range;
};

struct VkWriteDescriptorSet {
    uint32_t                      sType; // 35
    const void*                   pNext;
    uint64_t                      dstSet;
    uint32_t                      dstBinding;
    uint32_t                      dstArrayElement;
    uint32_t                      descriptorCount;
    uint32_t                      descriptorType; // 7
    const void*                   pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void*                   pTexelBufferView;
};

struct VkCommandPoolCreateInfo {
    uint32_t    sType; // 39
    const void* pNext;
    uint32_t    flags; // 0x02 = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
    uint32_t    queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
    uint32_t    sType; // 40
    const void* pNext;
    uint64_t    commandPool;
    uint32_t    level; // 0 = PRIMARY
    uint32_t    commandBufferCount;
};

struct VkCommandBufferBeginInfo {
    uint32_t    sType; // 42
    const void* pNext;
    uint32_t    flags; // 0x01 = ONE_TIME_SUBMIT
    const void* pInheritanceInfo;
};

struct VkSubmitInfo {
    uint32_t               sType; // 4
    const void*            pNext;
    uint32_t               waitSemaphoreCount;
    const uint64_t*        pWaitSemaphores;
    const uint32_t*        pWaitDstStageMask;
    uint32_t               commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t               signalSemaphoreCount;
    const uint64_t*        pSignalSemaphores;
};

using PFN_vkGetInstanceProcAddr                    = PFN_vkVoidFunction (*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr                      = PFN_vkVoidFunction (*)(VkDevice, const char*);
using PFN_vkEnumeratePhysicalDevices               = VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties            = void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkGetPhysicalDeviceProperties2           = void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
using PFN_vkGetPhysicalDeviceMemoryProperties      = void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkEnumerateDeviceExtensionProperties     = VkResult (*)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void (*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
using PFN_vkCreateDevice                           = VkResult (*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
using PFN_vkDestroyDevice                          = void (*)(VkDevice, const void*);
using PFN_vkGetDeviceQueue                         = void (*)(VkDevice, uint32_t, uint32_t, VkQueue*);
using PFN_vkGetMemoryHostPointerPropertiesEXT      = VkResult (*)(VkDevice, uint32_t, const void*, VkMemoryHostPointerPropertiesEXT*);
using PFN_vkAllocateMemory                         = VkResult (*)(VkDevice, const VkMemoryAllocateInfo*, const void*, uint64_t*);
using PFN_vkFreeMemory                             = void (*)(VkDevice, uint64_t, const void*);
using PFN_vkCreateBuffer                           = VkResult (*)(VkDevice, const VkBufferCreateInfo*, const void*, uint64_t*);
using PFN_vkDestroyBuffer                          = void (*)(VkDevice, uint64_t, const void*);
using PFN_vkGetBufferMemoryRequirements            = void (*)(VkDevice, uint64_t, VkMemoryRequirements*);
using PFN_vkBindBufferMemory                       = VkResult (*)(VkDevice, uint64_t, uint64_t, uint64_t);
using PFN_vkCreateShaderModule                     = VkResult (*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, uint64_t*);
using PFN_vkDestroyShaderModule                    = void (*)(VkDevice, uint64_t, const void*);
using PFN_vkCreateDescriptorSetLayout              = VkResult (*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, uint64_t*);
using PFN_vkDestroyDescriptorSetLayout             = void (*)(VkDevice, uint64_t, const void*);
using PFN_vkCreatePipelineLayout                   = VkResult (*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, uint64_t*);
using PFN_vkDestroyPipelineLayout                  = void (*)(VkDevice, uint64_t, const void*);
using PFN_vkCreateComputePipelines                 = VkResult (*)(VkDevice, uint64_t, uint32_t, const VkComputePipelineCreateInfo*, const void*, uint64_t*);
using PFN_vkDestroyPipeline                        = void (*)(VkDevice, uint64_t, const void*);
using PFN_vkCreateDescriptorPool                   = VkResult (*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, uint64_t*);
using PFN_vkDestroyDescriptorPool                  = void (*)(VkDevice, uint64_t, const void*);
using PFN_vkAllocateDescriptorSets                 = VkResult (*)(VkDevice, const VkDescriptorSetAllocateInfo*, uint64_t*);
using PFN_vkUpdateDescriptorSets                   = void (*)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
using PFN_vkCreateCommandPool                      = VkResult (*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, uint64_t*);
using PFN_vkDestroyCommandPool                     = void (*)(VkDevice, uint64_t, const void*);
using PFN_vkAllocateCommandBuffers                 = VkResult (*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
using PFN_vkBeginCommandBuffer                     = VkResult (*)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
using PFN_vkCmdBindPipeline                        = void (*)(VkCommandBuffer, uint32_t, uint64_t);
using PFN_vkCmdBindDescriptorSets                  = void (*)(VkCommandBuffer, uint32_t, uint64_t, uint32_t, uint32_t, const uint64_t*, uint32_t, const uint32_t*);
using PFN_vkCmdPushConstants                       = void (*)(VkCommandBuffer, uint64_t, uint32_t, uint32_t, uint32_t, const void*);
using PFN_vkCmdDispatch                            = void (*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
using PFN_vkCmdPipelineBarrier                     = void (*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*);
using PFN_vkEndCommandBuffer                       = VkResult (*)(VkCommandBuffer);
using PFN_vkQueueSubmit                            = VkResult (*)(VkQueue, uint32_t, const VkSubmitInfo*, uint64_t);
using PFN_vkQueueWaitIdle                          = VkResult (*)(VkQueue);

bool build_vulkan_uma_compute_pipeline(VulkanUmaContext* ctx, PFN_vkGetInstanceProcAddr get_iproc) noexcept {
    if (!ctx || !ctx->phys_device || !ctx->unified_memory || !ctx->external_host_mem) return false;
    if (!validate_uma_spirv_module(kMokshaSpirvUmaGemm,
                                   sizeof(kMokshaSpirvUmaGemm) / sizeof(uint32_t))) {
        return false;
    }

    auto create_dev = reinterpret_cast<PFN_vkCreateDevice>(
        get_iproc(ctx->instance, "vkCreateDevice"));
    auto get_dproc  = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        get_iproc(ctx->instance, "vkGetDeviceProcAddr"));
    auto get_mem_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        get_iproc(ctx->instance, "vkGetPhysicalDeviceMemoryProperties"));
    auto get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        get_iproc(ctx->instance, "vkGetPhysicalDeviceProperties2"));
    if (!create_dev || !get_dproc || !get_mem_props) return false;

    uint64_t min_host_align = kSectorSize;
    if (get_props2) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT ext_host_props{};
        ext_host_props.sType = 1000178002u;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = 1000059001u;
        props2.pNext = &ext_host_props;
        get_props2(ctx->phys_device, &props2);
        if (ext_host_props.minImportedHostPointerAlignment > min_host_align) {
            min_host_align = ext_host_props.minImportedHostPointerAlignment;
        }
    }
    if (!ctx->host_arena_base || ctx->host_arena_bytes == 0 ||
        (reinterpret_cast<uintptr_t>(ctx->host_arena_base) & (min_host_align - 1)) != 0 ||
        (ctx->host_arena_bytes & (min_host_align - 1)) != 0) {
        return false;
    }

    VkPhysicalDeviceMemoryProperties dev_mem_props{};
    get_mem_props(ctx->phys_device, &dev_mem_props);

    const float q_prio     = 1.0f;
    const char* req_exts[] = {"VK_EXT_external_memory_host"};

    VkDeviceQueueCreateInfo qci{};
    qci.sType            = 2;
    qci.queueFamilyIndex = ctx->compute_queue_family;
    qci.queueCount       = 1;
    qci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci{};
    dci.sType                   = 3;
    dci.queueCreateInfoCount    = 1;
    dci.pQueueCreateInfos       = &qci;
    dci.enabledExtensionCount   = 1;
    dci.ppEnabledExtensionNames = req_exts;

    VkDevice dev = nullptr;
    if (create_dev(ctx->phys_device, &dci, nullptr, &dev) != 0 || !dev) {
        return false;
    }
    ctx->device          = dev;
    ctx->get_dev_proc_fn = reinterpret_cast<void*>(get_dproc);

    auto get_queue     = reinterpret_cast<PFN_vkGetDeviceQueue>(get_dproc(dev, "vkGetDeviceQueue"));
    auto get_host_prop = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        get_dproc(dev, "vkGetMemoryHostPointerPropertiesEXT"));
    auto alloc_mem     = reinterpret_cast<PFN_vkAllocateMemory>(get_dproc(dev, "vkAllocateMemory"));
    auto create_buf    = reinterpret_cast<PFN_vkCreateBuffer>(get_dproc(dev, "vkCreateBuffer"));
    auto get_buf_reqs  = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(get_dproc(dev, "vkGetBufferMemoryRequirements"));
    auto bind_buf      = reinterpret_cast<PFN_vkBindBufferMemory>(get_dproc(dev, "vkBindBufferMemory"));
    auto create_sm     = reinterpret_cast<PFN_vkCreateShaderModule>(get_dproc(dev, "vkCreateShaderModule"));
    auto create_dsl    = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(get_dproc(dev, "vkCreateDescriptorSetLayout"));
    auto create_pl     = reinterpret_cast<PFN_vkCreatePipelineLayout>(get_dproc(dev, "vkCreatePipelineLayout"));
    auto create_cp     = reinterpret_cast<PFN_vkCreateComputePipelines>(get_dproc(dev, "vkCreateComputePipelines"));
    auto create_dp     = reinterpret_cast<PFN_vkCreateDescriptorPool>(get_dproc(dev, "vkCreateDescriptorPool"));
    auto alloc_ds      = reinterpret_cast<PFN_vkAllocateDescriptorSets>(get_dproc(dev, "vkAllocateDescriptorSets"));
    auto create_cpool  = reinterpret_cast<PFN_vkCreateCommandPool>(get_dproc(dev, "vkCreateCommandPool"));
    auto alloc_cbuf    = reinterpret_cast<PFN_vkAllocateCommandBuffers>(get_dproc(dev, "vkAllocateCommandBuffers"));

    if (!get_queue || !get_host_prop || !alloc_mem || !create_buf || !get_buf_reqs || !bind_buf || !create_sm ||
        !create_dsl || !create_pl || !create_cp || !create_dp || !alloc_ds || !create_cpool || !alloc_cbuf) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    get_queue(dev, ctx->compute_queue_family, 0, &ctx->compute_queue);

    // 1. Zero-Copy Host-Pointer Import of StaticArena via coherent VK_EXT_external_memory_host!
    //
    // VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO is 1000072000. This was
    // 1000072001 until Gate AO -- that value is *_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, and
    // it was being chained into a VkBufferCreateInfo. Both structures have identical
    // (sType, pNext, handleTypes) layout, so it compiled, passed every device-free gate,
    // and was invisible without a driver: the chain declared an image while creating a
    // buffer. Gate AO now pins this table against the Khronos registry.
    VkExternalMemoryBufferCreateInfo ext_bci{};
    ext_bci.sType       = kVkStructureTypeExternalMemoryBufferCreateInfo;
    ext_bci.handleTypes = 0x80u;

    VkBufferCreateInfo bci{};
    bci.sType = 12;
    bci.pNext = &ext_bci;
    bci.size  = ctx->host_arena_bytes;
    bci.usage = 0x20u; // VK_BUFFER_USAGE_STORAGE_BUFFER_BIT

    if (create_buf(dev, &bci, nullptr, &ctx->arena_vk_buf) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    VkMemoryRequirements buf_reqs{};
    get_buf_reqs(dev, ctx->arena_vk_buf, &buf_reqs);
    if (buf_reqs.size > ctx->host_arena_bytes) {
        // Host allocation cannot safely satisfy padded driver buffer tail beyond arena
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    VkMemoryHostPointerPropertiesEXT host_props{};
    host_props.sType = 1000178001u;
    if (get_host_prop(dev, 0x80u, ctx->host_arena_base, &host_props) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    const uint32_t allowed_types = host_props.memoryTypeBits & buf_reqs.memoryTypeBits;
    uint32_t mem_type_idx = 0xFFFFFFFFu;
    for (uint32_t mt = 0; mt < dev_mem_props.memoryTypeCount && mt < 32; ++mt) {
        if (((allowed_types >> mt) & 1u) != 0 &&
            (dev_mem_props.memoryTypes[mt].propertyFlags & 0x06u) == 0x06u) {
            // Require VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT (0x02) | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT (0x04)
            mem_type_idx = mt;
            break;
        }
    }
    if (mem_type_idx == 0xFFFFFFFFu) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    VkImportMemoryHostPointerInfoEXT import_info{};
    import_info.sType        = 1000178000u;
    import_info.handleType   = 0x80u; // VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
    import_info.pHostPointer = ctx->host_arena_base;

    VkMemoryAllocateInfo mai{};
    mai.sType           = 5;
    mai.pNext           = &import_info;
    mai.allocationSize  = ctx->host_arena_bytes;
    mai.memoryTypeIndex = mem_type_idx;

    if (alloc_mem(dev, &mai, nullptr, &ctx->arena_dev_mem) != 0 ||
        bind_buf(dev, ctx->arena_vk_buf, ctx->arena_dev_mem, 0) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    // 2. Compile Pre-Assembled SPIR-V 1.3 Compute Shader Module & Pipeline
    VkShaderModuleCreateInfo smci{};
    smci.sType    = 16;
    smci.codeSize = sizeof(kMokshaSpirvUmaGemm);
    smci.pCode    = kMokshaSpirvUmaGemm;
    if (create_sm(dev, &smci, nullptr, &ctx->shader_module) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t b = 0; b < 3; ++b) {
        bindings[b].binding         = b;
        bindings[b].descriptorType  = 7;    // STORAGE_BUFFER
        bindings[b].descriptorCount = 1;
        bindings[b].stageFlags      = 0x20; // COMPUTE_BIT
    }
    VkDescriptorSetLayoutCreateInfo dslci{32, nullptr, 0, 3, bindings};
    if (create_dsl(dev, &dslci, nullptr, &ctx->desc_set_layout) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    VkPushConstantRange pcr{0x20u, 0, 12}; // {uint32_t M, N, K}
    VkPipelineLayoutCreateInfo plci{30, nullptr, 0, 1, &ctx->desc_set_layout, 1, &pcr};
    if (create_pl(dev, &plci, nullptr, &ctx->pipeline_layout) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType        = 29;
    cpci.stage.sType  = 18;
    cpci.stage.stage  = 0x20u;
    cpci.stage.module = ctx->shader_module;
    cpci.stage.pName  = "main";
    cpci.layout       = ctx->pipeline_layout;
    if (create_cp(dev, 0, 1, &cpci, nullptr, &ctx->compute_pipeline) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    VkDescriptorPoolSize pool_sz{7, 3};
    VkDescriptorPoolCreateInfo dpci{33, nullptr, 0, 1, 1, &pool_sz};
    if (create_dp(dev, &dpci, nullptr, &ctx->desc_pool) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    VkDescriptorSetAllocateInfo dsai{34, nullptr, ctx->desc_pool, 1, &ctx->desc_set_layout};
    if (alloc_ds(dev, &dsai, &ctx->desc_set) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    VkCommandPoolCreateInfo cp_ci{39, nullptr, 0x02u, ctx->compute_queue_family};
    if (create_cpool(dev, &cp_ci, nullptr, &ctx->cmd_pool) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    VkCommandBufferAllocateInfo cb_ai{40, nullptr, ctx->cmd_pool, 0, 1};
    if (alloc_cbuf(dev, &cb_ai, &ctx->cmd_buf) != 0) {
        destroy_vulkan_uma_pipeline(ctx);
        return false;
    }

    ctx->pipeline_ready = true;
    return true;
}

} // namespace

void destroy_vulkan_uma_pipeline(VulkanUmaContext* ctx) noexcept {
    if (!ctx || !ctx->device || !ctx->get_dev_proc_fn) return;
    VkDevice dev   = ctx->device;
    auto get_dproc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(ctx->get_dev_proc_fn);

    if (ctx->cmd_pool) {
        if (auto fn = reinterpret_cast<PFN_vkDestroyCommandPool>(get_dproc(dev, "vkDestroyCommandPool"))) {
            fn(dev, ctx->cmd_pool, nullptr);
        }
        ctx->cmd_pool = 0;
        ctx->cmd_buf  = nullptr;
    }
    if (ctx->desc_pool) {
        if (auto fn = reinterpret_cast<PFN_vkDestroyDescriptorPool>(get_dproc(dev, "vkDestroyDescriptorPool"))) {
            fn(dev, ctx->desc_pool, nullptr);
        }
        ctx->desc_pool = 0;
        ctx->desc_set  = 0;
    }
    if (ctx->compute_pipeline) {
        if (auto fn = reinterpret_cast<PFN_vkDestroyPipeline>(get_dproc(dev, "vkDestroyPipeline"))) {
            fn(dev, ctx->compute_pipeline, nullptr);
        }
        ctx->compute_pipeline = 0;
    }
    if (ctx->pipeline_layout) {
        if (auto fn = reinterpret_cast<PFN_vkDestroyPipelineLayout>(get_dproc(dev, "vkDestroyPipelineLayout"))) {
            fn(dev, ctx->pipeline_layout, nullptr);
        }
        ctx->pipeline_layout = 0;
    }
    if (ctx->desc_set_layout) {
        if (auto fn = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(get_dproc(dev, "vkDestroyDescriptorSetLayout"))) {
            fn(dev, ctx->desc_set_layout, nullptr);
        }
        ctx->desc_set_layout = 0;
    }
    if (ctx->shader_module) {
        if (auto fn = reinterpret_cast<PFN_vkDestroyShaderModule>(get_dproc(dev, "vkDestroyShaderModule"))) {
            fn(dev, ctx->shader_module, nullptr);
        }
        ctx->shader_module = 0;
    }
    if (ctx->arena_vk_buf) {
        if (auto fn = reinterpret_cast<PFN_vkDestroyBuffer>(get_dproc(dev, "vkDestroyBuffer"))) {
            fn(dev, ctx->arena_vk_buf, nullptr);
        }
        ctx->arena_vk_buf = 0;
    }
    if (ctx->arena_dev_mem) {
        if (auto fn = reinterpret_cast<PFN_vkFreeMemory>(get_dproc(dev, "vkFreeMemory"))) {
            fn(dev, ctx->arena_dev_mem, nullptr);
        }
        ctx->arena_dev_mem = 0;
    }
    if (auto fn = reinterpret_cast<PFN_vkDestroyDevice>(get_dproc(dev, "vkDestroyDevice"))) {
        fn(dev, nullptr);
    }
    ctx->device          = nullptr;
    ctx->compute_queue   = nullptr;
    ctx->get_dev_proc_fn = nullptr;
    ctx->pipeline_ready  = false;
}

bool probe_vulkan_uma_capabilities(VulkanUmaContext* ctx, void* get_proc_raw,
                                   void* host_arena_base, size_t host_arena_bytes) noexcept {
    if (!ctx || !ctx->instance || !get_proc_raw) return false;
    auto get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(get_proc_raw);

    ctx->host_arena_base  = host_arena_base;
    ctx->host_arena_bytes = host_arena_bytes;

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

    if (ctx->available && ctx->unified_memory && ctx->external_host_mem) {
        (void)build_vulkan_uma_compute_pipeline(ctx, get_proc);
    }
    return ctx->available;
}

bool should_offload_batch_to_uma(const VulkanUmaContext& ctx, uint32_t batch_tokens) noexcept {
    return ctx.available && ctx.unified_memory && ctx.external_host_mem &&
           ctx.pipeline_ready && (batch_tokens >= ctx.crossover_batch_n_star);
}

bool dispatch_uma_prefill_f32_gemm(VulkanUmaContext* ctx, const float* w_ptr,
                                   const float* x_ptr, float* y_ptr,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   ThreadPool* cpu_pool) noexcept {
    if (!w_ptr || !x_ptr || !y_ptr || M == 0 || N == 0 || K == 0) return false;

    // Zero-copy Vulkan 1.3 UMA Compute Dispatch when eligible & pointers reside in StaticArena!
    if (ctx && should_offload_batch_to_uma(*ctx, N) && ctx->device && ctx->get_dev_proc_fn) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->host_arena_base);
        const uintptr_t end  = base + ctx->host_arena_bytes;
        const uintptr_t wa   = reinterpret_cast<uintptr_t>(w_ptr);
        const uintptr_t xa   = reinterpret_cast<uintptr_t>(x_ptr);
        const uintptr_t ya   = reinterpret_cast<uintptr_t>(y_ptr);
        const size_t    wb   = static_cast<size_t>(M) * K * sizeof(float);
        const size_t    xb   = static_cast<size_t>(N) * K * sizeof(float);
        const size_t    yb   = static_cast<size_t>(N) * M * sizeof(float);

        const uint64_t w_off     = wa - base;
        const uint64_t x_off     = xa - base;
        const uint64_t y_off     = ya - base;
        const uint64_t total_inv = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
        const uint64_t groups_x64 = (total_inv + 63ULL) / 64ULL;
        constexpr size_t kMinSpecStorageRange = 128ULL << 20; // Vulkan spec floor for maxStorageBufferRange

        // Require spec-universal 256B storage-buffer offset alignment, <=128 MiB range, and <=65535 workgroups
        if (wa >= base && wa + wb <= end && xa >= base && xa + xb <= end && ya >= base && ya + yb <= end &&
            ((w_off | x_off | y_off) & 255ULL) == 0 &&
            wb <= kMinSpecStorageRange && xb <= kMinSpecStorageRange && yb <= kMinSpecStorageRange &&
            groups_x64 <= 65535ULL) {
            VkDevice dev   = ctx->device;
            auto get_dproc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(ctx->get_dev_proc_fn);
            auto upd_ds    = reinterpret_cast<PFN_vkUpdateDescriptorSets>(get_dproc(dev, "vkUpdateDescriptorSets"));
            auto beg_cb    = reinterpret_cast<PFN_vkBeginCommandBuffer>(get_dproc(dev, "vkBeginCommandBuffer"));
            auto bind_pl   = reinterpret_cast<PFN_vkCmdBindPipeline>(get_dproc(dev, "vkCmdBindPipeline"));
            auto bind_ds   = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(get_dproc(dev, "vkCmdBindDescriptorSets"));
            auto push_c    = reinterpret_cast<PFN_vkCmdPushConstants>(get_dproc(dev, "vkCmdPushConstants"));
            auto disp_c    = reinterpret_cast<PFN_vkCmdDispatch>(get_dproc(dev, "vkCmdDispatch"));
            auto bar_c     = reinterpret_cast<PFN_vkCmdPipelineBarrier>(get_dproc(dev, "vkCmdPipelineBarrier"));
            auto end_cb    = reinterpret_cast<PFN_vkEndCommandBuffer>(get_dproc(dev, "vkEndCommandBuffer"));
            auto q_sub     = reinterpret_cast<PFN_vkQueueSubmit>(get_dproc(dev, "vkQueueSubmit"));
            auto q_wait    = reinterpret_cast<PFN_vkQueueWaitIdle>(get_dproc(dev, "vkQueueWaitIdle"));

            if (upd_ds && beg_cb && bind_pl && bind_ds && push_c && disp_c && bar_c && end_cb && q_sub && q_wait) {
                VkDescriptorBufferInfo binfo[3]{
                    {ctx->arena_vk_buf, w_off, wb},
                    {ctx->arena_vk_buf, x_off, xb},
                    {ctx->arena_vk_buf, y_off, yb}
                };
                VkWriteDescriptorSet writes[3]{};
                for (uint32_t b = 0; b < 3; ++b) {
                    writes[b].sType           = 35;
                    writes[b].dstSet          = ctx->desc_set;
                    writes[b].dstBinding      = b;
                    writes[b].descriptorCount = 1;
                    writes[b].descriptorType  = 7;
                    writes[b].pBufferInfo     = &binfo[b];
                }
                upd_ds(dev, 3, writes, 0, nullptr);

                VkCommandBufferBeginInfo cbbi{42, nullptr, 0x01u, nullptr};
                const uint32_t pc_vals[3] = {M, N, K};
                const uint32_t groups_x   = static_cast<uint32_t>(groups_x64);
                const VkMemoryBarrier mem_bar{46u, nullptr, 0x40u /*SHADER_WRITE*/, 0x2000u /*HOST_READ*/};
                if (beg_cb(ctx->cmd_buf, &cbbi) == 0) {
                    bind_pl(ctx->cmd_buf, 1 /*COMPUTE*/, ctx->compute_pipeline);
                    bind_ds(ctx->cmd_buf, 1 /*COMPUTE*/, ctx->pipeline_layout, 0, 1, &ctx->desc_set, 0, nullptr);
                    push_c(ctx->cmd_buf, ctx->pipeline_layout, 0x20u, 0, 12, pc_vals);
                    disp_c(ctx->cmd_buf, groups_x, 1, 1);
                    // Ensure compute shader writes are visible to coherent host reads before CPU continues!
                    bar_c(ctx->cmd_buf, 0x0800u /*COMPUTE_SHADER_BIT*/, 0x4000u /*HOST_BIT*/,
                          0u, 1u, &mem_bar, 0u, nullptr, 0u, nullptr);
                    if (end_cb(ctx->cmd_buf) == 0) {
                        VkSubmitInfo si{4, nullptr, 0, nullptr, nullptr, 1, &ctx->cmd_buf, 0, nullptr};
                        if (q_sub(ctx->compute_queue, 1, &si, 0) == 0 && q_wait(ctx->compute_queue) == 0) {
                            return true;
                        }
                    }
                }
            }
        }
    }

    // Seamless CPU SIMD fallback (used when N < N* or no Vulkan 1.3 UMA ICD is installed)
    const KernelTable& kt = get_optimal_kernels();
    if (cpu_pool) {
        struct CpuGemmCtx {
            const KernelTable* kt;
            const float*       w;
            const float*       x;
            float*             y;
            uint32_t           M;
            uint32_t           N;
            uint32_t           K;
        };
        CpuGemmCtx cctx{&kt, w_ptr, x_ptr, y_ptr, M, N, K};
        cpu_pool->parallel_for_tiles(N, [](uint32_t tok_n, uint32_t /*tid*/, void* raw) noexcept {
            auto* c = static_cast<CpuGemmCtx*>(raw);
            c->kt->gemv_rows(GgmlType::F32, c->w, c->x + static_cast<size_t>(tok_n) * c->K,
                             nullptr, nullptr, c->y + static_cast<size_t>(tok_n) * c->M,
                             c->M, c->K, 0ULL, false);
        }, &cctx);
    } else {
        for (uint32_t tok_n = 0; tok_n < N; ++tok_n) {
            kt.gemv_rows(GgmlType::F32, w_ptr, x_ptr + static_cast<size_t>(tok_n) * K,
                         nullptr, nullptr, y_ptr + static_cast<size_t>(tok_n) * M,
                         M, K, 0ULL, false);
        }
    }
    return true;
}

} // namespace moksha
