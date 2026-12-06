// Layer-tensor trace hooks. See src/vm/layer_trace.cpp for why this exists.
//
// Every function here is a no-op unless MOKSHA_TRACE_LAYER names a writable path,
// so call sites need no #ifdef and add one predictable branch.
#pragma once

#include "src/gguf/arch_registry.h"

#include <cstdint>

namespace moksha {
namespace trace {

void open(const ModelHParams& hp) noexcept;
void close() noexcept;

// Arm on one position. Called from prefill(); the argument is the seq_pos of the
// newest prompt token. Only the first call wins.
void arm(uint32_t position) noexcept;

// True only for the armed position while a trace is open.
bool wants(uint32_t seq_pos) noexcept;
bool enabled() noexcept;

void tensor(const char* name, uint32_t layer, const float* v, uint32_t n,
            uint64_t token) noexcept;

// Convenience for call sites inside a layer walk, where all tensors share the
// armed position and comparing them by token is meaningless.
inline void tensor_here(const char* name, uint32_t layer, const float* v, uint32_t n) noexcept {
    tensor(name, layer, v, n, 0);
}

} // namespace trace
} // namespace moksha
