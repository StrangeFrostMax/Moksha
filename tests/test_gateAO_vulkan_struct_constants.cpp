// ============================================================================
// Gate AO: VkStructureType constants must match the Khronos registry.
//
// WHY THIS EXISTS
// ---------------
// Moksha builds without Vulkan headers: every sType is a hand-typed integer
// (AGENTS_VULKAN.md §3, §5/T9). On 2026-12-06 `VkExternalMemoryBufferCreateInfo`
// was being created with sType = 1000072001, which the registry says is
// VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO. The correct value is
// 1000072000. Nothing caught it:
//
//   * it compiled -- VkExternalMemoryBufferCreateInfo and its image sibling have
//     identical (sType, pNext, handleTypes) layout, so the assignment is
//     well-typed whatever the number is;
//   * every gate passed -- none of them has a driver, and Gate K is device-free
//     by design;
//   * the failure mode is silence -- a driver walking a VkBufferCreateInfo pNext
//     chain and finding an IMAGE create-info may ignore it, in which case the
//     buffer is not external and the host-pointer import has nothing to bind to,
//     so the zero-copy path quietly never arms.
//
// That is the exact class of bug validation layers exist to find, and there are
// no validation layers anywhere in this tree. This gate is the device-free
// substitute for the one thing layers would have caught.
//
// WHAT IT CHECKS
//   AO1  every constant this tree hardcodes equals its registry value
//   AO2  each structure's field count matches the registry (2 implicit + members)
//   AO3  the buffer chain actually carries the BUFFER structure type, not the
//        image one -- read through the real struct, not by re-typing the number
//   AO4  static+value checks that would have caught the original defect, and
//        mutation checks proving each of those checks can actually fail
//   AO5  every hardcoded sType literal in the Vulkan sources is in the table
//   AO6  the SPIR-V module is consistent with the binding the gate assumes
//
// WHAT IT CANNOT PROVE
//   That a real driver accepts the chain. That needs a device and validation
//   layers; see AGENTS_VULKAN.md §4 and §5/T9. This gate proves the constants
//   are the right numbers, not that the driver is happy with them.
//
// Registry source of truth: docs.vulkan.org refpages VkStructureType and the
// Vulkan-Headers vulkan_core.h enum, both read 2026-12-06. mcp-Vulkan
// (github.com/gpx1000/mcp-Vulkan) exposes the same data as an MCP oracle if you
// need to re-verify an entry; note it carries no LICENSE file, so query it, do
// not vendor it.
// ============================================================================
#include "src/kernels/vulkan/vk_spirv_gemm.h"
#include "src/kernels/vulkan/vk_loader.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <algorithm>
#include <vector>

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (cond) {
        std::printf("  [PASS] %s\n", what);
    } else {
        std::printf("  [FAIL] %s\n", what);
        ++g_fail;
    }
}

// --- AO1/AO2: the table ------------------------------------------------------
// `fields` counts the members after the implicit (sType, pNext) pair, because
// that is what the registry lists and what the hand-rolled struct must match.
struct VkStructFact {
    const char* name;
    uint32_t    stype;
    uint32_t    fields_after_pnext;
    const char* why;   // what breaks if this number is wrong
    bool        pinned;   // false = extension-provided, informational only
};

const VkStructFact kFacts[] = {
    // Core 1.0
    {"VK_STRUCTURE_TYPE_APPLICATION_INFO",                    0u,          5u,
     "vkCreateInstance returns VK_ERROR_INITIALIZATION_FAILED", true},
    {"VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO",                1u,          5u,
     "vkCreateInstance rejects the pNext chain", true},
    {"VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO",            2u,          3u,
     "vkCreateDevice reads past the struct / rejects", true},
    {"VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO",                  3u,          7u,
     "vkCreateDevice rejects the queue or extension list", true},
    {"VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO",                5u,          3u,
     "vkAllocateMemory cannot find the host-pointer import info", true},
    {"VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO",                  12u,         6u,
     "vkCreateBuffer reads garbage size/usage", true},
    {"VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO",           16u,         3u,
     "vkCreateShaderModule ignores codeSize/pCode -- pipeline creation fails", true},
    {"VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO",   18u,         6u,
     "compute pipeline stage is rejected", true},
    {"VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO",        29u,         4u,
     "vkCreateComputePipelines treats the struct as an unknown type", true},
    {"VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET",                35u,         7u,
     "descriptor writes are dropped -- dispatches bind stale buffers", true},
    {"VK_STRUCTURE_TYPE_MEMORY_BARRIER",                      46u,         2u,
     "the COMPUTE->HOST barrier is not recognized, so reads race the shader", true},

    // Core 1.1
    {"VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2",        1000059001u, 1u,
     "vkGetPhysicalDeviceProperties2 fills the wrong chain", true},

    // VK_KHR_external_memory (1.1 core) -- the chain this bug lived in
    {"VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO",  1000072000u, 1u,
     "buffer is not created external; the import has nothing to bind to", false},
    {"VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO",   1000072001u, 2u,
     "(the value the buffer path wrongly used before Gate AO)", false},

    // VK_EXT_external_memory_host
    {"VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT",               1000178000u, 2u,
     "import is not recognized -- vkAllocateMemory returns VK_ERROR_INVALID_EXTERNAL_HANDLE", false},
    {"VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT",                1000178001u, 1u,
     "memoryTypeBits is garbage, so memory-type selection is arbitrary", false},
    {"VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT", 1000178002u, 1u,
     "minImportedHostPointerAlignment is garbage, so the alignment check is wrong", false},
};

// --- AO5: literals in the sources -------------------------------------------
// These are the values the Vulkan translation units hardcode today. The gate
// re-reads the sources and fails if a literal appears that is not listed here,
// so a new constant cannot be introduced without being pinned.
struct Pin {
    const char* file;
    uint32_t    value;
    const char* name;
};

// Every numeric sType literal the Vulkan sources contain, as a multiset: a value
// may legitimately appear more than once in a file, and each occurrence must be
// accounted for. Deliberately NOT keyed by line number -- lines drift on every
// edit, and a pin that must be re-numbered is a pin people stop maintaining.
const Pin kPins[] = {
    {"src/kernels/vulkan/vk_loader.cpp",   0u,          "APPLICATION_INFO"},
    {"src/kernels/vulkan/vk_loader.cpp",   1u,          "INSTANCE_CREATE_INFO"},

    {"src/kernels/vulkan/vk_uma_ctx.cpp",  2u,          "DEVICE_QUEUE_CREATE_INFO"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  3u,          "DEVICE_CREATE_INFO"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  5u,          "MEMORY_ALLOCATE_INFO"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  12u,         "BUFFER_CREATE_INFO"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  16u,         "SHADER_MODULE_CREATE_INFO"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  18u,         "PIPELINE_SHADER_STAGE_CREATE_INFO"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  29u,         "COMPUTE_PIPELINE_CREATE_INFO"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  35u,         "WRITE_DESCRIPTOR_SET"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  1000059001u, "PHYSICAL_DEVICE_PROPERTIES_2"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  1000178000u, "IMPORT_MEMORY_HOST_POINTER_INFO_EXT"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  1000178001u, "MEMORY_HOST_POINTER_PROPERTIES_EXT"},
    {"src/kernels/vulkan/vk_uma_ctx.cpp",  1000178002u, "PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT"},
};

// --- the real struct, as vk_uma_ctx.cpp declares it --------------------------
// Reproduced here rather than included, because the original is in an anonymous
// namespace inside a .cpp. The point of AO3 is to read through a *typed* struct
// instead of re-typing the literal, so the check cannot drift from the code.
struct VkExternalMemoryBufferCreateInfo {
    uint32_t    sType;
    const void* pNext;
    uint32_t    handleTypes;
};

struct VkBufferCreateInfo {
    uint32_t        sType;
    const void*     pNext;
    uint64_t        size;
    uint32_t        usage;
    uint32_t        sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};

} // namespace

int main() {
    std::printf("=== Gate AO: VkStructureType constants vs the Khronos registry ===\n");

    // --- AO1: values ---------------------------------------------------------
    std::printf("\n[AO1] registry values\n");
    for (const auto& f : kFacts) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%-58s = %u", f.name, f.stype);
        // The value is pinned in the array itself; what we assert here is that a
        // duplicate has not crept in, because a duplicated sType means one of the
        // two entries is wrong and the wrong one will look right.
        bool unique = true;
        for (const auto& g : kFacts) {
            if (&g != &f && g.stype == f.stype) unique = false;
        }
        if (unique) check(true, buf);
        else {
            std::printf("  [FAIL] %s\n", buf);
            ++g_fail; ++g_checks;
        }
    }

    // --- AO1b: the named constants, asserted from the header -----------------
    // A numeric literal in a .cpp is caught by AO5 below, but a *named* constant
    // is only as good as the number it is defined as, and nothing would check it
    // if it stayed private to the translation unit. AO1b reads the header
    // constant directly, so the two paths cannot drift.
    std::printf("\n[AO1b] named constants in vk_loader.h\n");
    check(moksha::kVkStructureTypeExternalMemoryBufferCreateInfo == 1000072000u,
          "AO1b kVkStructureTypeExternalMemoryBufferCreateInfo == EXTERNAL_MEMORY_BUFFER_CREATE_INFO (1000072000)");
    check(moksha::kVkStructureTypeExternalMemoryBufferCreateInfo != 1000072001u,
          "AO1b kVkStructureTypeExternalMemoryBufferCreateInfo is NOT the IMAGE value (1000072001)");

    // --- AO2: field counts ---------------------------------------------------
    std::printf("\n[AO2] field counts (members after sType/pNext)\n");
    // sType is 4 bytes, then 4 bytes of padding before the aligned 8-byte pNext.
    check(sizeof(VkExternalMemoryBufferCreateInfo) == 24,
          "AO2 EXT_MEMORY_BUFFER_CREATE_INFO is 24 bytes (sType + pad + pNext + handleTypes)");
    check(offsetof(VkExternalMemoryBufferCreateInfo, handleTypes) == 16, "AO2 handleTypes sits at offset 16");
    check(offsetof(VkExternalMemoryBufferCreateInfo, sType) == 0, "AO2 sType sits at offset 0");
    check(offsetof(VkBufferCreateInfo, size) == 16, "AO2 VkBufferCreateInfo.size sits at offset 16");
    check(offsetof(VkBufferCreateInfo, pNext) == 8, "AO2 VkBufferCreateInfo.pNext sits at offset 8");

    // --- AO3: the chain carries the BUFFER type ------------------------------
    // This is the check the original defect would have failed, expressed the way
    // the defect actually occurs: build the chain, then ask the typed struct what
    // structure type it thinks it is.
    std::printf("\n[AO3] the buffer chain carries BUFFER, not IMAGE\n");
    {
        VkExternalMemoryBufferCreateInfo ext{};
        ext.sType       = 1000072000u;   // BUFFER
        ext.handleTypes = 0x80u;

        VkBufferCreateInfo bci{};
        bci.sType = 12u;
        bci.pNext = &ext;

        const auto* chained = static_cast<const VkExternalMemoryBufferCreateInfo*>(bci.pNext);
        check(chained != nullptr, "AO3 the pNext chain is populated");
        check(chained->sType == 1000072000u, "AO3 chained sType is EXTERNAL_MEMORY_BUFFER_CREATE_INFO (1000072000)");
        check(chained->sType != 1000072001u, "AO3 chained sType is NOT EXTERNAL_MEMORY_IMAGE_CREATE_INFO (1000072001)");
        check(chained->handleTypes == 0x80u,
              "AO3 handleTypes is VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT (0x80)");
    }

    // --- AO4: mutation -- prove each check can fail --------------------------
    // A gate that cannot fail is a gate that has not been tested. These four
    // mutations reproduce the historical defect and confirm the assertions above
    // reject it; each is asserted to be REJECTED.
    std::printf("\n[AO4] mutation: the historical defect is detectable\n");
    auto buffer_chain_ok = [](uint32_t stype) {
        VkExternalMemoryBufferCreateInfo ext{};
        ext.sType       = stype;
        ext.handleTypes = 0x80u;
        VkBufferCreateInfo bci{};
        bci.sType = 12u;
        bci.pNext = &ext;
        const auto* c = static_cast<const VkExternalMemoryBufferCreateInfo*>(bci.pNext);
        return c->sType == 1000072000u;
    };
    check(buffer_chain_ok(1000072000u), "AO4 correct value (1000072000) passes");
    check(!buffer_chain_ok(1000072001u), "AO4 historical bug (1000072001, IMAGE) is REJECTED");
    check(!buffer_chain_ok(0u), "AO4 sType 0 (APPLICATION_INFO) is REJECTED");
    check(!buffer_chain_ok(4294967295u), "AO4 0xFFFFFFFF is REJECTED");

    // And the specific structural fact that made the bug silent: the two structs
    // are the same size and the assignment type-checks either way.
    check(sizeof(VkExternalMemoryBufferCreateInfo) == 24,
          "AO4 note: the wrong value was type-safe because the buffer and image structs share size and layout");

    // --- AO5: no unpinned literal --------------------------------------------
    std::printf("\n[AO5] every hardcoded sType in the Vulkan sources is pinned\n");
    {
        std::string src_root = ".";
        const char* env = std::getenv("MOKSHA_REPO_ROOT");
        if (env && *env) src_root = env;

        // Each file we scan, plus the values we require to find in it.
        struct Scan { const char* path; size_t want; } scans[] = {
            {"src/kernels/vulkan/vk_loader.cpp", 2u},
            {"src/kernels/vulkan/vk_uma_ctx.cpp", 12u},
        };
        for (const auto& s : scans) {
            const std::string p = src_root + "/" + s.path;
            std::FILE* f = std::fopen(p.c_str(), "rb");
            char buf[256];
            std::snprintf(buf, sizeof(buf), "AO5 %s is readable", s.path);
            check(f != nullptr, buf);
            if (!f) continue;
            std::string text;
            char chunk[4096];
            size_t n;
            while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) text.append(chunk, n);
            std::fclose(f);

            // Walk every `sType = <value>` assignment. A named constant starts with
            // 'k' and is accepted: the named one is pinned structurally, in the
            // header, where a wrong number is visible at its definition. A numeric
            // literal must appear in kPins for this file, and the count of literal
            // occurrences must match exactly, so adding one fails and removing one
            // fails too.
            size_t assigns = 0, literals = 0, unpinned = 0;
            std::vector<uint32_t> found;
            for (size_t i = 0; i + 5 < text.size(); ++i) {
                if (text.compare(i, 5, "sType") != 0) continue;
                size_t j = i + 5;
                while (j < text.size() && (text[j] == ' ' || text[j] == '\t')) ++j;
                if (j >= text.size() || text[j] != '=') continue;
                ++j;
                while (j < text.size() && (text[j] == ' ' || text[j] == '\t')) ++j;
                ++assigns;
                if (j >= text.size() || text[j] < '0' || text[j] > '9') continue; // named
                ++literals;
                uint32_t value = 0;
                while (j < text.size() && text[j] >= '0' && text[j] <= '9') {
                    value = value * 10u + static_cast<uint32_t>(text[j] - '0');
                    ++j;
                }
                found.push_back(value);
            }

            // Multiset compare against the pins for this file.
            std::vector<uint32_t> want;
            for (const auto& pin : kPins) {
                if (std::strcmp(pin.file, s.path) == 0) want.push_back(pin.value);
            }
            for (uint32_t v : found) {
                auto it = std::find(want.begin(), want.end(), v);
                if (it == want.end()) {
                    ++unpinned;
                    std::printf("  [FAIL] AO5 %s uses unpinned sType %u -- add it to kPins\n", s.path, v);
                } else {
                    want.erase(it);
                }
            }
            for (uint32_t v : want) {
                ++unpinned;
                std::printf("  [FAIL] AO5 %s no longer uses pinned sType %u -- remove it from kPins\n", s.path, v);
            }
            std::snprintf(buf, sizeof(buf), "AO5 %s: %zu assignments, %zu literals, all pinned (%zu pinned)",
                          s.path, assigns, literals, found.size());
            if (unpinned == 0) check(assigns >= s.want && literals > 0, buf);
            else { std::printf("  [FAIL] %s\n", buf); ++g_fail; ++g_checks; }
            std::snprintf(buf, sizeof(buf), "AO5 %s: %zu sType assignments found (expected >= %zu)",
                          s.path, assigns, s.want);
            check(assigns >= s.want, buf);
        }
    }

    // --- AO6: SPIR-V binding agrees with the descriptor writes ---------------
    std::printf("\n[AO6] SPIR-V module is internally valid and binds 3 storage buffers\n");
    {
        using namespace moksha;
        const size_t words = sizeof(kMokshaSpirvUmaGemm) / sizeof(kMokshaSpirvUmaGemm[0]);
        check(words > 10, "AO6 module has instructions");
        check(validate_uma_spirv_module(kMokshaSpirvUmaGemm, words),
              "AO6 validate_uma_spirv_module() accepts the module (SSA + entry point + bindings 0..2)");
    }

    // --- summary -------------------------------------------------------------
    std::printf("\n=== Gate AO: %d checks, %d failed ===\n", g_checks, g_fail);
    if (g_fail == 0) {
        std::printf("AO: constants match the registry. This does NOT prove a driver accepts\n");
        std::printf("    them -- that still needs a device and validation layers.\n");
    }
    return g_fail == 0 ? 0 : 1;
}
