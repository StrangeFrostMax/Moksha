cmake_minimum_required(VERSION 3.20)
project(moksha VERSION 1.6.0 LANGUAGES CXX)

# Same provenance contract as the Makefile: the binary records the revision and the
# flags that built it, so a benchmark can name its own origin. Falls back to an
# explicit "unknown" rather than to a guess.
execute_process(COMMAND git rev-parse --short=12 HEAD
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                OUTPUT_VARIABLE MOKSHA_GIT_REVISION
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
if(NOT MOKSHA_GIT_REVISION)
  set(MOKSHA_GIT_REVISION "unknown (built outside git)")
endif()
add_compile_definitions(MOKSHA_GIT_REVISION="${MOKSHA_GIT_REVISION}")
add_compile_definitions(MOKSHA_BUILD_FLAGS="${CMAKE_BUILD_TYPE}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

option(MOKSHA_SANITIZE "Enable AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
set(MOKSHA_CPU_ARCH "" CACHE STRING "x86 CPU arch/tune for GCC/Clang (e.g. native, znver3, x86-64-v3). Empty = compiler default.")

if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00 _CRT_SECURE_NO_WARNINGS)
endif()

if(MSVC)
    string(REGEX REPLACE "/EH[a-zA-Z-]*" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    add_compile_options($<$<CONFIG:Release>:/O2> /GR- /W3 /wd4100 /wd4244 /wd4267 /wd4324 /wd4530)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|x64")
        add_compile_options(/arch:AVX2)
    endif()
else()
    add_compile_options($<$<CONFIG:Release>:-O3> -Wall -Wextra -Werror -Wno-unused-parameter)
    if(MOKSHA_CPU_ARCH)
        add_compile_options(-march=${MOKSHA_CPU_ARCH} -mtune=${MOKSHA_CPU_ARCH})
    endif()
    if(MOKSHA_SANITIZE)
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
        add_link_options(-fsanitize=address,undefined)
    endif()
endif()

set(MOKSHA_SRCS
    src/core/arena.cpp
    src/core/topology.cpp
    src/core/threadpool.cpp
    src/core/telemetry.cpp
    src/core/route_digest.cpp
    src/gguf/gguf_reader.cpp
    src/gguf/gguf_writer.cpp
    src/gguf/tokenizer_retarget.cpp
    src/config/binder.cpp
    src/gguf/arch_registry.cpp
    src/gguf/bitplane_pack.cpp
    src/tokenizer/tokenizer.cpp
    src/tokenizer/bpe_train.cpp
    src/tokenizer/eval_corpus.cpp
    src/tokenizer/sampler.cpp
    src/kernels/quant_act.cpp
    src/kernels/iq_quantize.cpp
    src/kernels/ref_scalar.cpp
    src/kernels/dispatch.cpp
    src/kernels/vulkan/vk_loader.cpp
    src/kernels/vulkan/vk_uma_ctx.cpp
    src/kernels/vulkan/vk_expert_affinity.cpp
    src/moe/expert_index.cpp
    src/moe/expert_policy.cpp
    src/moe/logical_cache.cpp
    src/moe/predictor.cpp
    src/moe/physical_store.cpp
    src/moe/dense_pingpong_store.cpp
    src/moe/moe_exec.cpp
    src/kv/turbo_roto_kv.cpp
    src/kv/kv_fetch.cpp
    src/kv/dual_band.cpp
    src/kv/kv_cache.cpp
    src/ard/ard_sketch.cpp
    src/ard/ard_directory.cpp
    src/vm/drafter_capture.cpp
    src/vm/bytecode.cpp
    src/vm/tensor_accounting.cpp
    src/vm/binding_spec.cpp
    src/vm/engine.cpp
    src/vm/layer_trace.cpp
)

if(WIN32)
    list(APPEND MOKSHA_SRCS src/pal/pal_windows.cpp)
elseif(ANDROID)
    list(APPEND MOKSHA_SRCS src/pal/pal_android.cpp)
else()
    list(APPEND MOKSHA_SRCS src/pal/pal_linux.cpp)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|x64")
    list(APPEND MOKSHA_SRCS
        src/kernels/x86_avx2_vnni/gemv_vnni.cpp
        src/kernels/x86_avx2_vnni/gemv_lut_pshufb.cpp
        src/kernels/x86_avx2_vnni/swiglu_fused.cpp
        src/kernels/x86_avx2_vnni/attn_avx2.cpp
    )
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64|arm64")
    list(APPEND MOKSHA_SRCS
        src/kernels/arm_neon/gemv_dotprod.cpp
        src/kernels/arm_neon/gemv_i8mm.cpp
        src/kernels/arm_neon/attn_neon.cpp
    )
    if(NOT MSVC)
        set_source_files_properties(src/kernels/arm_neon/gemv_dotprod.cpp
            PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
        set_source_files_properties(src/kernels/arm_neon/gemv_i8mm.cpp
            PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+i8mm")
    endif()
endif()

# OpenAI-compatible HTTP server.
if(WIN32)
    list(APPEND MOKSHA_SRCS
        src/server/json.cpp
        src/server/http_win32.cpp
        src/server/chat_template.cpp
        src/server/openai_server.cpp
    )
else()
    list(APPEND MOKSHA_SRCS
        src/server/json.cpp
        src/server/http.cpp
        src/server/chat_template.cpp
        src/server/openai_server.cpp
    )
endif()

add_library(moksha_lib STATIC ${MOKSHA_SRCS})
target_include_directories(moksha_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(MSVC)
    target_compile_options(moksha_lib PRIVATE /EHs-c-)
else()
    target_compile_options(moksha_lib PRIVATE -fno-exceptions -fno-rtti)
endif()

find_package(Threads REQUIRED)
target_link_libraries(moksha_lib PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(moksha_lib PUBLIC synchronization ws2_32)
endif()

add_executable(moksha tools/moksha_cli.cpp)
target_link_libraries(moksha PRIVATE moksha_lib)
if(MSVC)
    target_compile_options(moksha PRIVATE /EHs-c-)
else()
    target_compile_options(moksha PRIVATE -fno-exceptions -fno-rtti)
endif()

add_executable(moksha-bench tools/moksha_bench.cpp)
target_link_libraries(moksha-bench PRIVATE moksha_lib)
if(MSVC)
    target_compile_options(moksha-bench PRIVATE /EHsc)
endif()

# The Yardstick (P2): quality becomes measurable. Self-validates against two
# numbers already published, then measures ppl / top-1 / KL against a Q8_0
# reference derived from the candidate itself -- never downloaded.
add_executable(moksha-eval tools/moksha_eval.cpp)
target_link_libraries(moksha-eval PRIVATE moksha_lib)
if(MSVC)
    target_compile_options(moksha-eval PRIVATE /EHsc)
endif()

# Diagnostic: per-position predictions, ranks and margins. Asserts nothing; it exists
# so a suspicious perplexity can be read rather than guessed at.
add_executable(moksha-ppl-trace tools/moksha_ppl_trace.cpp)
target_link_libraries(moksha-ppl-trace PRIVATE moksha_lib)
if(MSVC)
    target_compile_options(moksha-ppl-trace PRIVATE /EHsc)
endif()

# Dynamic-depth measurement: logits agreement + wall clock, per threshold.
add_executable(moksha-ee-probe tools/moksha_ee_probe.cpp)
target_link_libraries(moksha-ee-probe PRIVATE moksha_lib)
if(MSVC)
    target_compile_options(moksha-ee-probe PRIVATE /EHsc)
endif()

# Dense locality probe: measures whether panel-granular FFN reuse exists at all.
# Builds on every platform so the CI matrix proves it, not just the Linux build.
add_executable(moksha-locality-probe tools/moksha_locality_probe.cpp)
target_link_libraries(moksha-locality-probe PRIVATE moksha_lib)
if(MSVC)
    target_compile_options(moksha-locality-probe PRIVATE /EHsc)
endif()

add_executable(moksha-pack tools/moksha_pack.cpp)
target_link_libraries(moksha-pack PRIVATE moksha_lib)
if(MSVC)
    target_compile_options(moksha-pack PRIVATE /EHs-c-)
else()
    target_compile_options(moksha-pack PRIVATE -fno-exceptions -fno-rtti)
endif()

# Kernel micro-harness: scalar vs AVX2/dispatch GEMV throughput per quant type.
add_executable(moksha-kernel-harness tools/moksha_kernel_harness.cpp)
target_link_libraries(moksha-kernel-harness PRIVATE moksha_lib)
if(MSVC)
    target_compile_options(moksha-kernel-harness PRIVATE /EHsc)
endif()

add_executable(moksha-serve tools/moksha_serve.cpp)
target_link_libraries(moksha-serve PRIVATE moksha_lib)
if(MSVC)
    target_compile_options(moksha-serve PRIVATE /EHsc)
else()
    target_compile_options(moksha-serve PRIVATE -fno-exceptions -fno-rtti)
endif()

enable_testing()

# Diagnostic tool: what the Vulkan driver exposes, and whether Moksha's zero-copy
# UMA gate would accept it. Built from one file with no Vulkan SDK and no
# libmoksha dependency, so it still builds (and still answers) on a machine where
# the engine itself does not -- that is the point of it. See AGENTS_VULKAN.md.
add_executable(moksha-describe tools/moksha_describe.cpp)
target_link_libraries(moksha-describe PRIVATE moksha_lib)

add_executable(moksha-vk-probe tools/moksha_vk_probe.cpp)
if(NOT WIN32)
    target_link_libraries(moksha-vk-probe PRIVATE ${CMAKE_DL_LIBS})
endif()

foreach(t
    test_gate0_tokenizer
    test_gateA_kernels
    test_iq_kernels
    test_gateB_determinism
    test_gateC_modern_moes
    test_gateD_phase2_tasks
    test_gateE_prism_qwen35
    test_kv_mrr
    test_gateF_hardening
    test_gateG_dense_streaming
    test_gateH_elastic_context
    test_gateI_openai_server
    test_gateJ_adaptive_policy
    test_gateK_vulkan_expert_affinity
    test_gateL_server_batching
    test_gateM_batched_moe
    test_gateN_expert_substitution
    test_gateO_policy_liveness
    test_gateP_dualband_wiring
    test_gateQ_sidecar_planes
    test_gateR_dynamic_depth
    test_gateS_checkpoint_contract
    test_gateT_forward_eviction
    test_gateU_per_head_kv
    test_gateV_loop_placement
    test_gateW_transition_prediction
    test_gateX_kv_axis
    test_gateY_lookahead_input
    test_gateZ_sealkv_block_mean
    test_gateAA_ram_budget
    test_gateAB_ring_depth
    test_gateAC_batch_width_fit
    test_gateAD_loader_strictness
    test_gateAE_bench_honesty
    test_gateAF_yardstick
    test_gateAG_binder
    test_gateAH_embed_stream
    test_gateAI_mamba2
    test_gateAJ_plan_honesty
    test_gateAK_zero_centered_rmsnorm
    test_gateAL_qwen_family
    test_gateAM_qwen_fused_layout
    test_gateAN_tensor_accounting
    test_gateAO_vulkan_struct_constants
)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE moksha_lib)
    # Gate AG compares the Binder manifest against tools/*.cpp and include/moksha.h.
    # ctest already sets WORKING_DIRECTORY to the source root, but defining the root
    # absolutely means the gate works however it is invoked -- from a bare relative
    # path, from another directory, or under a build layout it has never seen.
    target_compile_definitions(${t} PRIVATE MOKSHA_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    if(MSVC)
        target_compile_options(${t} PRIVATE /EHsc)
    endif()
    # Gate AA reads its own peak working set via K32GetProcessMemoryInfo. On current SDKs that
    # lives in kernel32, but psapi.lib is the documented home and is harmless to link either way.
    if(WIN32 AND (t STREQUAL "test_gateAA_ram_budget"))
        target_link_libraries(${t} PRIVATE psapi)
    endif()
    add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()

