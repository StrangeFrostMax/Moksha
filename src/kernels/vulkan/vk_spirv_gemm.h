#ifndef MOKSHA_VULKAN_SPIRV_GEMM_H
#define MOKSHA_VULKAN_SPIRV_GEMM_H

#include <cstddef>
#include <cstdint>

namespace moksha {

// ============================================================================
// Pre-Assembled Khronos SPIR-V 1.3 Compute Shader Module (Zero glslang/shaderc!)
// Implements Zero-Copy UMA Batched Prefill GEMM:
//   Y[tok_n * M + row_m] = sum_{k=0..K-1} W[row_m * K + k] * X[tok_n * K + k]
// Interface:
//   - ExecutionModel: GLCompute, LocalSize = (64, 1, 1)
//   - Capabilities: Shader (1), GroupNonUniform (61), GroupNonUniformArithmetic (63)
//   - DescriptorSet 0, Binding 0: StorageBuffer readonly W[] (float)
//   - DescriptorSet 0, Binding 1: StorageBuffer readonly X[] (float)
//   - DescriptorSet 0, Binding 2: StorageBuffer writeonly Y[] (float)
//   - PushConstant { uint32_t M; uint32_t N; uint32_t K; } (12 bytes)
// ============================================================================
#define MOKSHA_SPV_OP(wc, op) ((static_cast<uint32_t>(wc) << 16) | static_cast<uint32_t>(op))

alignas(16) inline constexpr uint32_t kMokshaSpirvUmaGemm[] = {
    // --- 5-Word SPIR-V 1.3 Header ---
    0x07230203u, // Magic
    0x00010300u, // Version 1.3 (Vulkan 1.1 / 1.3 Subgroup Core)
    0x00000000u, // Generator = 0 (Clean-room Moksha assembler)
    60u,         // Bound (strictly unique SSA IDs in [1 .. 59])
    0x00000000u, // Schema = 0

    // --- Capabilities & Memory Model ---
    MOKSHA_SPV_OP(2, 17), 1u,   // OpCapability Shader
    MOKSHA_SPV_OP(2, 17), 61u,  // OpCapability GroupNonUniform
    MOKSHA_SPV_OP(2, 17), 63u,  // OpCapability GroupNonUniformArithmetic
    MOKSHA_SPV_OP(3, 14), 0u, 1u, // OpMemoryModel Logical GLSL450

    // --- EntryPoint & ExecutionMode ---
    // OpEntryPoint GLCompute %1 "main" %8 (gl_GlobalInvocationID)
    MOKSHA_SPV_OP(6, 15), 5u, 1u, 0x6E69616Du, 0x00000000u, 8u,
    // OpExecutionMode %1 LocalSize 64 1 1
    MOKSHA_SPV_OP(6, 16), 1u, 17u, 64u, 1u, 1u,

    // --- Decorations ---
    MOKSHA_SPV_OP(4, 71), 8u, 11u, 28u,         // OpDecorate %8 BuiltIn GlobalInvocationId
    MOKSHA_SPV_OP(4, 71), 9u, 6u, 4u,           // OpDecorate %9 ArrayStride 4
    MOKSHA_SPV_OP(3, 71), 10u, 2u,              // OpDecorate %10 Block
    MOKSHA_SPV_OP(5, 72), 10u, 0u, 35u, 0u,     // OpMemberDecorate %10 0 Offset 0

    MOKSHA_SPV_OP(4, 71), 13u, 34u, 0u,         // OpDecorate %13 DescriptorSet 0
    MOKSHA_SPV_OP(4, 71), 13u, 33u, 0u,         // OpDecorate %13 Binding 0 (W)
    MOKSHA_SPV_OP(4, 71), 14u, 34u, 0u,         // OpDecorate %14 DescriptorSet 0
    MOKSHA_SPV_OP(4, 71), 14u, 33u, 1u,         // OpDecorate %14 Binding 1 (X)
    MOKSHA_SPV_OP(4, 71), 15u, 34u, 0u,         // OpDecorate %15 DescriptorSet 0
    MOKSHA_SPV_OP(4, 71), 15u, 33u, 2u,         // OpDecorate %15 Binding 2 (Y)

    MOKSHA_SPV_OP(3, 71), 16u, 2u,              // OpDecorate %16 Block (PushConstants)
    MOKSHA_SPV_OP(5, 72), 16u, 0u, 35u, 0u,     // OpMemberDecorate %16 0 Offset 0 (M)
    MOKSHA_SPV_OP(5, 72), 16u, 1u, 35u, 4u,     // OpMemberDecorate %16 1 Offset 4 (N)
    MOKSHA_SPV_OP(5, 72), 16u, 2u, 35u, 8u,     // OpMemberDecorate %16 2 Offset 8 (K)

    // --- Types, Global Variables & Constants (IDs %2 .. %25) ---
    MOKSHA_SPV_OP(2, 19), 2u,                   // %2  = OpTypeVoid
    MOKSHA_SPV_OP(3, 33), 3u, 2u,               // %3  = OpTypeFunction %2
    MOKSHA_SPV_OP(4, 21), 4u, 32u, 0u,          // %4  = OpTypeInt 32 0 (uint32)
    MOKSHA_SPV_OP(3, 22), 5u, 32u,              // %5  = OpTypeFloat 32 (float)
    MOKSHA_SPV_OP(4, 23), 6u, 4u, 3u,           // %6  = OpTypeVector %4 3 (uvec3)
    MOKSHA_SPV_OP(4, 32), 7u, 1u, 6u,           // %7  = OpTypePointer Input %6
    MOKSHA_SPV_OP(4, 59), 7u, 8u, 1u,           // %8  = OpVariable %7 Input (gl_GlobalInvocationID)

    MOKSHA_SPV_OP(3, 29), 9u, 5u,               // %9  = OpTypeRuntimeArray %5
    MOKSHA_SPV_OP(3, 30), 10u, 9u,              // %10 = OpTypeStruct %9
    MOKSHA_SPV_OP(4, 32), 11u, 12u, 10u,        // %11 = OpTypePointer StorageBuffer %10
    MOKSHA_SPV_OP(4, 32), 12u, 12u, 5u,         // %12 = OpTypePointer StorageBuffer %5
    MOKSHA_SPV_OP(4, 59), 11u, 13u, 12u,        // %13 = OpVariable %11 StorageBuffer (W)
    MOKSHA_SPV_OP(4, 59), 11u, 14u, 12u,        // %14 = OpVariable %11 StorageBuffer (X)
    MOKSHA_SPV_OP(4, 59), 11u, 15u, 12u,        // %15 = OpVariable %11 StorageBuffer (Y)

    MOKSHA_SPV_OP(5, 30), 16u, 4u, 4u, 4u,      // %16 = OpTypeStruct %4 %4 %4 ({M, N, K})
    MOKSHA_SPV_OP(4, 32), 17u, 9u, 16u,         // %17 = OpTypePointer PushConstant %16
    MOKSHA_SPV_OP(4, 32), 18u, 9u, 4u,          // %18 = OpTypePointer PushConstant %4
    MOKSHA_SPV_OP(4, 59), 17u, 19u, 9u,         // %19 = OpVariable %17 PushConstant

    MOKSHA_SPV_OP(2, 20), 20u,                  // %20 = OpTypeBool
    MOKSHA_SPV_OP(4, 32), 21u, 1u, 4u,          // %21 = OpTypePointer Input %4
    MOKSHA_SPV_OP(4, 43), 4u, 22u, 0u,          // %22 = OpConstant %4 0
    MOKSHA_SPV_OP(4, 43), 4u, 23u, 1u,          // %23 = OpConstant %4 1
    MOKSHA_SPV_OP(4, 43), 4u, 24u, 2u,          // %24 = OpConstant %4 2
    MOKSHA_SPV_OP(4, 43), 5u, 25u, 0x00000000u, // %25 = OpConstant %5 0.0f

    // --- Function %1: main() ---
    MOKSHA_SPV_OP(5, 54), 2u, 1u, 0u, 3u,       // %1  = OpFunction %2 None %3
    MOKSHA_SPV_OP(2, 248), 26u,                 // %26 = OpLabel (entry)

    // gid = gl_GlobalInvocationID.x; load M, N, K from PushConstants
    MOKSHA_SPV_OP(5, 65), 21u, 27u, 8u, 22u,    // %27 = OpAccessChain %21 %8 %22
    MOKSHA_SPV_OP(4, 61), 4u, 28u, 27u,         // %28 = OpLoad %4 %27 (gid)
    MOKSHA_SPV_OP(5, 65), 18u, 29u, 19u, 22u,   // %29 = OpAccessChain %18 %19 %22 (&M)
    MOKSHA_SPV_OP(4, 61), 4u, 30u, 29u,         // %30 = OpLoad %4 %29 (M)
    MOKSHA_SPV_OP(5, 65), 18u, 31u, 19u, 23u,   // %31 = OpAccessChain %18 %19 %23 (&N)
    MOKSHA_SPV_OP(4, 61), 4u, 32u, 31u,         // %32 = OpLoad %4 %31 (N)
    MOKSHA_SPV_OP(5, 65), 18u, 33u, 19u, 24u,   // %33 = OpAccessChain %18 %19 %24 (&K)
    MOKSHA_SPV_OP(4, 61), 4u, 34u, 33u,         // %34 = OpLoad %4 %33 (K)

    // row_m = gid % M; tok_n = gid / M; if (tok_n < N) compute dot product
    MOKSHA_SPV_OP(5, 139), 4u, 35u, 28u, 30u,   // %35 = OpUMod %4 %28 %30 (row_m)
    MOKSHA_SPV_OP(5, 135), 4u, 36u, 28u, 30u,   // %36 = OpUDiv %4 %28 %30 (tok_n)
    MOKSHA_SPV_OP(5, 176), 20u, 37u, 36u, 32u,  // %37 = OpULessThan %20 %36 %32
    MOKSHA_SPV_OP(3, 247), 59u, 0u,             // OpSelectionMerge %59 None
    MOKSHA_SPV_OP(4, 250), 37u, 38u, 59u,       // OpBranchConditional %37 %38 %59

    // %38: base_w = row_m * K; base_x = tok_n * K; jump to loop header %41
    MOKSHA_SPV_OP(2, 248), 38u,                 // %38 = OpLabel
    MOKSHA_SPV_OP(5, 132), 4u, 39u, 35u, 34u,   // %39 = OpIMul %4 %35 %34 (base_w)
    MOKSHA_SPV_OP(5, 132), 4u, 40u, 36u, 34u,   // %40 = OpIMul %4 %36 %34 (base_x)
    MOKSHA_SPV_OP(2, 249), 41u,                 // OpBranch %41

    // %41: loop header (phi k = %42, acc = %43)
    MOKSHA_SPV_OP(2, 248), 41u,                 // %41 = OpLabel
    MOKSHA_SPV_OP(7, 245), 4u, 42u, 22u, 38u, 53u, 45u, // %42 = OpPhi %4 (%22,%38) (%53,%45)
    MOKSHA_SPV_OP(7, 245), 5u, 43u, 25u, 38u, 52u, 45u, // %43 = OpPhi %5 (%25,%38) (%52,%45)
    MOKSHA_SPV_OP(5, 176), 20u, 44u, 42u, 34u,  // %44 = OpULessThan %20 %42 %34 (k < K)
    MOKSHA_SPV_OP(4, 246), 54u, 45u, 0u,        // OpLoopMerge %54 %45 None
    MOKSHA_SPV_OP(4, 250), 44u, 45u, 54u,       // OpBranchConditional %44 %45 %54

    // %45: loop body & continue target
    MOKSHA_SPV_OP(2, 248), 45u,                 // %45 = OpLabel
    MOKSHA_SPV_OP(5, 128), 4u, 46u, 39u, 42u,   // %46 = OpIAdd %4 %39 %42 (base_w + k)
    MOKSHA_SPV_OP(6, 65), 12u, 47u, 13u, 22u, 46u, // %47 = OpAccessChain %12 %13 %22 %46
    MOKSHA_SPV_OP(4, 61), 5u, 48u, 47u,         // %48 = OpLoad %5 %47 (w_val)

    MOKSHA_SPV_OP(5, 128), 4u, 49u, 40u, 42u,   // %49 = OpIAdd %4 %40 %42 (base_x + k)
    MOKSHA_SPV_OP(6, 65), 12u, 50u, 14u, 22u, 49u, // %50 = OpAccessChain %12 %14 %22 %49
    MOKSHA_SPV_OP(4, 61), 5u, 51u, 50u,         // %51 = OpLoad %5 %50 (x_val)

    MOKSHA_SPV_OP(5, 133), 5u, 55u, 48u, 51u,   // %55 = OpFMul %5 %48 %51 (w_val * x_val)
    MOKSHA_SPV_OP(5, 129), 5u, 52u, 43u, 55u,   // %52 = OpFAdd %5 %43 %55 (acc_next)
    MOKSHA_SPV_OP(5, 128), 4u, 53u, 42u, 23u,   // %53 = OpIAdd %4 %42 %23 (k + 1)
    MOKSHA_SPV_OP(2, 249), 41u,                 // OpBranch %41

    // %54: loop exit -> write Y[tok_n * M + row_m] = acc
    MOKSHA_SPV_OP(2, 248), 54u,                 // %54 = OpLabel
    MOKSHA_SPV_OP(5, 132), 4u, 56u, 36u, 30u,   // %56 = OpIMul %4 %36 %30 (tok_n * M)
    MOKSHA_SPV_OP(5, 128), 4u, 57u, 56u, 35u,   // %57 = OpIAdd %4 %56 %35 (tok_n * M + row_m)
    MOKSHA_SPV_OP(6, 65), 12u, 58u, 15u, 22u, 57u, // %58 = OpAccessChain %12 %15 %22 %57
    MOKSHA_SPV_OP(3, 62), 58u, 43u,             // OpStore %58 %43
    MOKSHA_SPV_OP(2, 249), 59u,                 // OpBranch %59

    // %59: selection merge & return
    MOKSHA_SPV_OP(2, 248), 59u,                 // %59 = OpLabel
    MOKSHA_SPV_OP(1, 253),                      // OpReturn
    MOKSHA_SPV_OP(1, 56)                        // OpFunctionEnd
};

#undef MOKSHA_SPV_OP

// Deterministic offline/CI SPIR-V 1.3 instruction-stream & SSA validator
inline bool validate_uma_spirv_module(const uint32_t* words, size_t n_words) noexcept {
    if (!words || n_words < 10) return false;
    if (words[0] != 0x07230203u) return false; // Magic
    if (words[1] != 0x00010300u) return false; // SPIR-V 1.3
    const uint32_t bound = words[3];
    if (bound == 0 || bound > 256 || words[4] != 0) return false;

    bool seen_id[256]      = {};
    bool has_subgroup_cap  = false;
    bool has_entry_point   = false;
    bool has_function_end  = false;
    uint32_t binding_mask  = 0;

    size_t pc = 5;
    while (pc < n_words) {
        const uint32_t inst = words[pc];
        const uint32_t wc   = inst >> 16;
        const uint32_t op   = inst & 0xFFFFu;
        if (wc == 0 || pc + wc > n_words) return false;

        if (op == 17 && wc == 2 && words[pc + 1] == 63u) has_subgroup_cap = true;
        if (op == 15 && wc >= 4 && words[pc + 1] == 5u) has_entry_point = true;
        if (op == 71 && wc == 4 && words[pc + 2] == 33u && words[pc + 3] < 32u) {
            binding_mask |= (1u << words[pc + 3]);
        }
        if (op == 56 && wc == 1) has_function_end = (pc + wc == n_words);

        // Verify strict Single Static Assignment (SSA) uniqueness on result-producing opcodes
        uint32_t res_id = 0;
        if (op == 19 || op == 20 || op == 21 || op == 22 || op == 23 || op == 29 ||
            op == 30 || op == 32 || op == 33 || op == 248) {
            res_id = words[pc + 1]; // Result ID at word[1]
        } else if (op == 43 || op == 54 || op == 59 || op == 61 || op == 65 || op == 128 ||
                   op == 129 || op == 132 || op == 133 || op == 135 || op == 139 ||
                   op == 176 || op == 245) {
            res_id = words[pc + 2]; // Result Type at word[1], Result ID at word[2]
        }

        if (res_id != 0) {
            if (res_id >= bound || seen_id[res_id]) return false;
            seen_id[res_id] = true;
        }
        pc += wc;
    }

    return (pc == n_words) && has_subgroup_cap && has_entry_point &&
           has_function_end && ((binding_mask & 0x7u) == 0x7u);
}

} // namespace moksha

#endif // MOKSHA_VULKAN_SPIRV_GEMM_H
