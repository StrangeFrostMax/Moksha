# ============================================================================
# MOKSHA — Orthodox C++20 Zero-Dependency Build System (GNU Make)
# Strictly NO Python, NO external libs, NO exceptions, NO RTTI, NO AVX-512!
# ============================================================================

CXX            ?= g++
AR             ?= ar
OPT_FLAGS      ?= -O3
EXTRA_CXXFLAGS ?=
EXTRA_LDFLAGS  ?=
# The revision and the optimisation flags are compiled INTO the binary so a
# benchmark can say what produced it. A throughput number with no revision
# attached cannot be reproduced or compared, and "we ran it on main" is not a
# revision. GIT_REVISION is baked at build time; a build outside a git tree gets
# the literal "unknown (built outside git)" rather than a plausible-looking guess.
GIT_REVISION   ?= $(shell git rev-parse --short=12 HEAD 2>/dev/null || echo "unknown (built outside git)")
BUILD_FLAGS    ?= $(OPT_FLAGS)
PROVENANCE_DEFS = -DMOKSHA_GIT_REVISION='"$(GIT_REVISION)"' -DMOKSHA_BUILD_FLAGS='"$(BUILD_FLAGS)"'

CXXFLAGS       ?= -std=c++20 $(OPT_FLAGS) -fno-exceptions -fno-rtti -Wall -Wextra -Werror -Wno-unused-parameter -I. -pthread $(PROVENANCE_DEFS) $(EXTRA_CXXFLAGS)
LDFLAGS        ?= -pthread -ldl -lm $(EXTRA_LDFLAGS)

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

BUILD_DIR  ?= build
BIN_DIR    := $(BUILD_DIR)/bin
LIB_MOKSHA := $(BUILD_DIR)/libmoksha.a

CORE_SRCS := \
	src/core/arena.cpp \
	src/core/topology.cpp \
	src/core/threadpool.cpp \
	src/core/telemetry.cpp \
	src/core/route_digest.cpp \
	src/gguf/gguf_reader.cpp \
	src/gguf/gguf_writer.cpp \
	src/gguf/tokenizer_retarget.cpp \
	src/config/binder.cpp \
	src/gguf/arch_registry.cpp \
	src/gguf/bitplane_pack.cpp \
	src/tokenizer/tokenizer.cpp \
	src/tokenizer/bpe_train.cpp \
	src/tokenizer/eval_corpus.cpp \
	src/tokenizer/sampler.cpp \
	src/kernels/quant_act.cpp \
	src/kernels/ref_scalar.cpp \
	src/kernels/iq_quantize.cpp \
	src/kernels/dispatch.cpp \
	src/kernels/vulkan/vk_loader.cpp \
	src/kernels/vulkan/vk_uma_ctx.cpp \
	src/kernels/vulkan/vk_expert_affinity.cpp \
	src/moe/expert_index.cpp \
	src/moe/expert_policy.cpp \
	src/moe/logical_cache.cpp \
	src/moe/predictor.cpp \
	src/moe/physical_store.cpp \
	src/moe/dense_pingpong_store.cpp \
	src/moe/moe_exec.cpp \
	src/kv/turbo_roto_kv.cpp \
	src/kv/kv_fetch.cpp \
	src/kv/dual_band.cpp \
	src/kv/kv_cache.cpp \
	src/ard/ard_sketch.cpp \
	src/ard/ard_directory.cpp \
	src/vm/drafter_capture.cpp \
	src/vm/bytecode.cpp \
	src/vm/tensor_accounting.cpp \
	src/vm/binding_spec.cpp \
	src/vm/engine.cpp \
	src/vm/layer_trace.cpp

SERVER_SRCS := \
	src/server/json.cpp \
	src/server/http.cpp \
	src/server/chat_template.cpp \
	src/server/openai_server.cpp

# Linux is the primary target: it also builds the OpenAI-compatible server.
ifeq ($(UNAME_S),Linux)
    CORE_SRCS += src/pal/pal_linux.cpp
    CORE_SRCS += $(SERVER_SRCS)
else ifneq (,$(findstring MINGW,$(UNAME_S))$(findstring MSYS,$(UNAME_S))$(findstring CYGWIN,$(UNAME_S)))
    CORE_SRCS += src/pal/pal_windows.cpp
    LDFLAGS := -pthread -lsynchronization $(EXTRA_LDFLAGS)
endif

ifeq ($(UNAME_M),x86_64)
    CORE_SRCS += \
        src/kernels/x86_avx2_vnni/gemv_vnni.cpp \
        src/kernels/x86_avx2_vnni/gemv_lut_pshufb.cpp \
        src/kernels/x86_avx2_vnni/swiglu_fused.cpp \
        src/kernels/x86_avx2_vnni/attn_avx2.cpp
endif

ifneq (,$(filter $(UNAME_M),aarch64 arm64))
    CORE_SRCS += \
        src/kernels/arm_neon/gemv_dotprod.cpp \
        src/kernels/arm_neon/gemv_i8mm.cpp \
        src/kernels/arm_neon/attn_neon.cpp
$(BUILD_DIR)/src/kernels/arm_neon/gemv_dotprod.o: EXTRA_CXXFLAGS += -march=armv8.2-a+dotprod
$(BUILD_DIR)/src/kernels/arm_neon/gemv_i8mm.o: EXTRA_CXXFLAGS += -march=armv8.2-a+dotprod+i8mm
endif

CORE_OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(CORE_SRCS))
CORE_DEPS := $(CORE_OBJS:.o=.d)
# Every shipped header, so a header edit rebuilds the gates that include it.
HEADER_DEPS := $(shell find src include tests -name '*.h' -o -name '*.hpp' 2>/dev/null)

TOOLS := \
	$(BIN_DIR)/moksha \
	$(BIN_DIR)/moksha-bench \
	$(BIN_DIR)/moksha-pack \
	$(BIN_DIR)/moksha-genmodel \
	$(BIN_DIR)/moksha-locality-probe \
	$(BIN_DIR)/moksha-ee-probe \
	$(BIN_DIR)/moksha-batch-bench \
	$(BIN_DIR)/moksha-eval \
	$(BIN_DIR)/moksha-ppl-trace \
	$(BIN_DIR)/moksha-vk-probe \
	$(BIN_DIR)/moksha-describe

# The OpenAI-compatible server needs POSIX sockets + the Linux PAL.
ifeq ($(UNAME_S),Linux)
    TOOLS += $(BIN_DIR)/moksha-serve
endif

TESTS := \
	$(BIN_DIR)/test_gate0_tokenizer \
	$(BIN_DIR)/test_gateA_kernels \
	$(BIN_DIR)/test_gateB_determinism \
	$(BIN_DIR)/test_gateC_modern_moes \
	$(BIN_DIR)/test_gateD_phase2_tasks \
	$(BIN_DIR)/test_gateE_prism_qwen35 \
	$(BIN_DIR)/test_kv_mrr \
	$(BIN_DIR)/test_gateF_hardening \
	$(BIN_DIR)/test_gateG_dense_streaming \
	$(BIN_DIR)/test_gateH_elastic_context \
	$(BIN_DIR)/test_gateI_openai_server \
	$(BIN_DIR)/test_gateJ_adaptive_policy \
	$(BIN_DIR)/test_gateK_vulkan_expert_affinity \
	$(BIN_DIR)/test_gateL_server_batching \
	$(BIN_DIR)/test_gateM_batched_moe \
	$(BIN_DIR)/test_gateN_expert_substitution \
	$(BIN_DIR)/test_gateO_policy_liveness \
	$(BIN_DIR)/test_gateP_dualband_wiring \
	$(BIN_DIR)/test_gateQ_sidecar_planes \
	$(BIN_DIR)/test_gateR_dynamic_depth \
	$(BIN_DIR)/test_gateS_checkpoint_contract \
	$(BIN_DIR)/test_gateT_forward_eviction \
	$(BIN_DIR)/test_gateU_per_head_kv \
	$(BIN_DIR)/test_gateV_loop_placement \
	$(BIN_DIR)/test_gateW_transition_prediction \
	$(BIN_DIR)/test_gateX_kv_axis \
	$(BIN_DIR)/test_gateY_lookahead_input \
	$(BIN_DIR)/test_gateZ_sealkv_block_mean \
	$(BIN_DIR)/test_gateAA_ram_budget \
	$(BIN_DIR)/test_gateAB_ring_depth \
	$(BIN_DIR)/test_gateAC_batch_width_fit \
	$(BIN_DIR)/test_gateAD_loader_strictness \
	$(BIN_DIR)/test_gateAE_bench_honesty \
	$(BIN_DIR)/test_gateAF_yardstick \
	$(BIN_DIR)/test_gateAG_binder \
	$(BIN_DIR)/test_gateAH_embed_stream \
	$(BIN_DIR)/test_gateAI_mamba2 \
	$(BIN_DIR)/test_gateAJ_plan_honesty \
	$(BIN_DIR)/test_gateAK_zero_centered_rmsnorm \
	$(BIN_DIR)/test_gateAL_qwen_family \
	$(BIN_DIR)/test_gateAM_qwen_fused_layout \
	$(BIN_DIR)/test_gateAN_tensor_accounting \
	$(BIN_DIR)/test_gateAO_vulkan_struct_constants

# Job count for recursive builds. nproc on Linux, sysctl on macOS, 4 as a floor.
NPROC ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

# Run every recipe line under `bash -eu -o pipefail`.
#
#  -e        a multi-command line stops at the first failure rather than reporting
#            the status of its last command.
#  -o pipefail  stops `cmd | head` from masking a failure. That exact pattern has
#            already cost this project debugging time.
#  -u        an unset variable in a path becomes an error instead of an empty
#            string, so `$(BIN_DIR)/test_x` cannot degrade into `/test_x`.
#
# WHAT THIS DOES NOT FIX, stated plainly because the distinction matters: a lost
# line-continuation does not produce a command that fails. In the real case that
# motivated this block, the shell received
#
#     build/bin/test_gateAE_bench_honesty build/bin/test_gateAF_yardstick
#
# i.e. the second gate as an ARGUMENT to the first. Verified: "/bin/true \" +
# "/bin/false" on one line exits 0, because true ignores its arguments. In the
# actual Makefile the argument-less gate rejects the extra argv and the line fails,
# so the gate was reported rather than silently skipped -- but it still never RAN,
# and both a 34-suite count and a green `make check` were still wrong.
#
# That case is therefore caught statically, not at runtime: check 6 in
# scripts/check_doc_claims.sh requires every gate the Makefile builds to START its
# own command line in the expanded recipe. Confirmed able to fail by commenting a
# gate out of the recipe.
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

.PHONY: all tools tests check check-asan clean

all: $(LIB_MOKSHA) $(TOOLS) $(TESTS)

tools: $(TOOLS)

tests: $(TESTS)

$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(CORE_DEPS)

$(LIB_MOKSHA): $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(BIN_DIR)/moksha: tools/moksha_cli.cpp $(LIB_MOKSHA)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< $(LIB_MOKSHA) $(LDFLAGS) -o $@

$(BIN_DIR)/moksha-bench: tools/moksha_bench.cpp $(LIB_MOKSHA)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< $(LIB_MOKSHA) $(LDFLAGS) -o $@

$(BIN_DIR)/moksha-ee-probe: tools/moksha_ee_probe.cpp $(LIB_MOKSHA)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< $(LIB_MOKSHA) $(LDFLAGS) -o $@

$(BIN_DIR)/moksha-batch-bench: tools/moksha_batch_bench.cpp $(LIB_MOKSHA)
	$(CXX) $(CXXFLAGS) $(OPT_FLAGS) $(EXTRA_CXXFLAGS) -o $@ $< $(LIB_MOKSHA) $(LDFLAGS) $(EXTRA_LDFLAGS)

$(BIN_DIR)/moksha-ppl-trace: tools/moksha_ppl_trace.cpp $(LIB_MOKSHA)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< $(LIB_MOKSHA) $(LDFLAGS) -o $@

$(BIN_DIR)/moksha-eval: tools/moksha_eval.cpp $(LIB_MOKSHA)
	$(CXX) $(CXXFLAGS) $(OPT_FLAGS) $(EXTRA_CXXFLAGS) -o $@ $< $(LIB_MOKSHA) $(LDFLAGS) $(EXTRA_LDFLAGS)

$(BIN_DIR)/moksha-locality-probe: tools/moksha_locality_probe.cpp $(LIB_MOKSHA)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< $(LIB_MOKSHA) $(LDFLAGS) -o $@

$(BIN_DIR)/moksha-genmodel: tools/moksha_genmodel.cpp tests/synthetic_gguf.h $(LIB_MOKSHA)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -pthread $< $(LIB_MOKSHA) $(LDFLAGS) -o $@

$(BIN_DIR)/moksha-pack: tools/moksha_pack.cpp $(LIB_MOKSHA)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< $(LIB_MOKSHA) $(LDFLAGS) -o $@

# Reports what the Vulkan driver exposes and whether Moksha's zero-copy UMA gate
# would accept it. Deliberately links ONLY the loader headers, not libmoksha: it
# must stay usable on a machine where the library failed to build, because
# "does this box have a usable device" is the question that comes first. No
# Vulkan SDK is needed -- it dlopen()s the ICD loader itself.
$(BIN_DIR)/moksha-vk-probe: tools/moksha_vk_probe.cpp
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

# Prints what the engine decided a checkpoint IS, from the header alone. Links
# libmoksha because it needs the real parse_model_hparams -- a second copy of that
# logic would describe something other than what the engine runs.
$(BIN_DIR)/moksha-describe: tools/moksha_describe.cpp $(LIB_MOKSHA)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< $(LIB_MOKSHA) $(LDFLAGS) -o $@

# OpenAI-compatible HTTP server (POSIX sockets: Linux / Android).
$(BIN_DIR)/moksha-serve: tools/moksha_serve.cpp $(LIB_MOKSHA)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< $(LIB_MOKSHA) $(LDFLAGS) -o $@

# Every gate also carries an absolute repo root. Gate AG compares the Binder
# manifest against tools/*.cpp and include/moksha.h, and it must work no matter
# which directory it is launched from or which build tree produced it.
# $(HEADER_DEPS) is every header in the tree. A gate linking libmoksha.a does not
# otherwise recompile when a header it includes changes -- the .d files belong to
# libmoksha's objects, not to the gate. That cost a mutated-header run in Gate AH:
# the build reported success and the OLD binary ran, which is how a gate can look
# green while its subject is broken.
$(BIN_DIR)/test_%: tests/test_%.cpp tests/synthetic_gguf.h $(HEADER_DEPS) $(LIB_MOKSHA)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -DMOKSHA_REPO_ROOT='"$(CURDIR)"' $< $(LIB_MOKSHA) $(LDFLAGS) -o $@

# Gate P's P6 replaces global operator new to count heap allocations. No extra link
# flags are needed; the override lives in the test. (--wrap=malloc was tried first and
# does not work: GCC rebinds C++ std::malloc and never calls the wrapper.)

check: $(TOOLS) $(TESTS)
	$(BIN_DIR)/test_gate0_tokenizer
	$(BIN_DIR)/test_gateA_kernels
	$(BIN_DIR)/test_gateB_determinism
	$(BIN_DIR)/test_gateC_modern_moes
	$(BIN_DIR)/test_gateD_phase2_tasks
	$(BIN_DIR)/test_gateE_prism_qwen35
	$(BIN_DIR)/test_kv_mrr
	$(BIN_DIR)/test_gateF_hardening
	$(BIN_DIR)/test_gateG_dense_streaming
	$(BIN_DIR)/test_gateH_elastic_context
	$(BIN_DIR)/test_gateI_openai_server
	$(BIN_DIR)/test_gateJ_adaptive_policy
	$(BIN_DIR)/test_gateK_vulkan_expert_affinity
	$(BIN_DIR)/test_gateL_server_batching
	$(BIN_DIR)/test_gateM_batched_moe
	$(BIN_DIR)/test_gateN_expert_substitution
	$(BIN_DIR)/test_gateO_policy_liveness
	$(BIN_DIR)/test_gateP_dualband_wiring
	$(BIN_DIR)/test_gateQ_sidecar_planes
	$(BIN_DIR)/test_gateR_dynamic_depth
	$(BIN_DIR)/test_gateS_checkpoint_contract
	$(BIN_DIR)/test_gateT_forward_eviction
	$(BIN_DIR)/test_gateU_per_head_kv
	$(BIN_DIR)/test_gateV_loop_placement
	$(BIN_DIR)/test_gateW_transition_prediction
	$(BIN_DIR)/test_gateX_kv_axis
	$(BIN_DIR)/test_gateY_lookahead_input
	$(BIN_DIR)/test_gateZ_sealkv_block_mean
	$(BIN_DIR)/test_gateAA_ram_budget
	$(BIN_DIR)/test_gateAB_ring_depth
	$(BIN_DIR)/test_gateAC_batch_width_fit
	$(BIN_DIR)/test_gateAD_loader_strictness
	$(BIN_DIR)/test_gateAE_bench_honesty
	$(BIN_DIR)/test_gateAF_yardstick
	$(BIN_DIR)/test_gateAG_binder
	$(BIN_DIR)/test_gateAI_mamba2
	$(BIN_DIR)/test_gateAH_embed_stream
	$(BIN_DIR)/test_gateAJ_plan_honesty
	$(BIN_DIR)/test_gateAK_zero_centered_rmsnorm
	$(BIN_DIR)/test_gateAL_qwen_family
	$(BIN_DIR)/test_gateAM_qwen_fused_layout
	$(BIN_DIR)/test_gateAN_tensor_accounting
	$(BIN_DIR)/test_gateAO_vulkan_struct_constants
	@# T5: mechanical doc-vs-code consistency. Kept in `check` on purpose -- a doc
	@# claim can only rot silently while nothing runs it.
	./scripts/check_doc_claims.sh
	@# The memory-measurement harness, same principle. rss.sh exists because a REFUSED
	@# run has a LOWER peak RSS than a working one, so an unguarded "RSS vs budget"
	@# table silently means "the run died" -- docs/RAM_FLOOR_VS_STRATA.md published
	@# such a table. Its guard is asserted here, not trusted: see
	@# docs/MEMORY_ANALYSIS_10ROUNDS.md Round 11.
	./rss.sh --selftest

# -j is not a luxury here. This target rebuilds every gate binary in a separate
# tree, and the recursive make inherited NO job control, so 35 gates compiled one
# after another: measured at well over eight minutes of single-core compiling
# before the first gate even ran. It looked like a hang, and it was reported as
# one. Parallelism does not change what is built or what is asserted.
check-asan:
	$(MAKE) -j$(NPROC) BUILD_DIR=build-asan OPT_FLAGS="-O1 -g -fno-omit-frame-pointer" \
		EXTRA_CXXFLAGS="-fsanitize=address,undefined" \
		EXTRA_LDFLAGS="-fsanitize=address,undefined" check

clean:
	rm -rf build build-asan
