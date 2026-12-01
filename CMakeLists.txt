cmake_minimum_required(VERSION 3.20)
project(moksha VERSION 1.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/O2 /GR- /EHs-c- /W4 /D_CRT_SECURE_NO_WARNINGS /wd4100 /wd4244 /wd4267 /wd4324)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        add_compile_options(/arch:AVX2)
    endif()
else()
    add_compile_options(-O3 -fno-exceptions -fno-rtti -Wall -Wextra -Wno-unused-parameter)
endif()

set(MOKSHA_SRCS
    src/core/arena.cpp
    src/core/topology.cpp
    src/core/threadpool.cpp
    src/core/telemetry.cpp
    src/gguf/gguf_reader.cpp
    src/gguf/arch_registry.cpp
    src/gguf/bitplane_pack.cpp
    src/tokenizer/tokenizer.cpp
    src/tokenizer/sampler.cpp
    src/kernels/quant_act.cpp
    src/kernels/ref_scalar.cpp
    src/kernels/dispatch.cpp
    src/kernels/vulkan/vk_loader.cpp
    src/kernels/vulkan/vk_uma_ctx.cpp
    src/moe/expert_index.cpp
    src/moe/logical_cache.cpp
    src/moe/predictor.cpp
    src/moe/physical_store.cpp
    src/moe/moe_exec.cpp
    src/kv/turbo_roto_kv.cpp
    src/kv/kv_fetch.cpp
    src/kv/kv_cache.cpp
    src/ard/ard_sketch.cpp
    src/ard/ard_directory.cpp
    src/vm/drafter_capture.cpp
    src/vm/bytecode.cpp
    src/vm/engine.cpp
)

if(WIN32)
    list(APPEND MOKSHA_SRCS src/pal/pal_windows.cpp)
elseif(ANDROID)
    list(APPEND MOKSHA_SRCS src/pal/pal_android.cpp)
else()
    list(APPEND MOKSHA_SRCS src/pal/pal_linux.cpp)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    list(APPEND MOKSHA_SRCS
        src/kernels/x86_avx2_vnni/gemv_vnni.cpp
        src/kernels/x86_avx2_vnni/gemv_lut_pshufb.cpp
        src/kernels/x86_avx2_vnni/swiglu_fused.cpp
        src/kernels/x86_avx2_vnni/attn_avx2.cpp
    )
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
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

add_library(moksha STATIC ${MOKSHA_SRCS})
target_include_directories(moksha PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

find_package(Threads REQUIRED)
target_link_libraries(moksha PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(moksha PUBLIC synchronization)
endif()

add_executable(moksha-cli tools/moksha_cli.cpp)
set_target_properties(moksha-cli PROPERTIES OUTPUT_NAME moksha)
target_link_libraries(moksha-cli PRIVATE moksha)

add_executable(moksha-bench tools/moksha_bench.cpp)
target_link_libraries(moksha-bench PRIVATE moksha)

add_executable(moksha-pack tools/moksha_pack.cpp)
target_link_libraries(moksha-pack PRIVATE moksha)

enable_testing()
foreach(t
    test_gate0_tokenizer
    test_gateA_kernels
    test_gateB_determinism
    test_gateC_modern_moes
    test_gateD_phase2_tasks
    test_kv_mrr
)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE moksha)
    add_test(NAME ${t} COMMAND ${t})
endforeach()
