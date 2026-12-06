// ============================================================================
// Tensor accounting -- name every tensor in the file that nothing read.
//
// WHY THIS EXISTS
//
// Every other open-time check in this engine proves that the tensors it WANTED were
// present and correctly shaped. None of them can notice a tensor it never asked for.
// That is the failure mode that produces a wrong answer instead of an error:
//
//   * a converter renames a projection, the binder falls back to an older spelling,
//     the file opens, and the model computes something that is not the model;
//   * an architecture revision adds a tensor (a sparse-attention indexer, an extra
//     norm, a router correction) and the loader -- which only knows the previous
//     revision's tensor set -- binds what it recognises and ignores the rest;
//   * a checkpoint spellings differ per publisher for the same architecture.
//
// A real example, before this file existed: `deepseek32` matched the DeepSeek V2/V3
// family by prefix, so its sparse-attention tensors were loaded into the arena and
// never read, and the run produced fluent, wrong text with no warning at all.
//
// HOW IT WORKS, AND WHY THIS WAY
//
// The audit does NOT keep a list of tensor names and compare it against the file. Such
// a list is a second parser: it drifts from the binder the moment a spelling changes,
// and it would have to be updated for every architecture -- exactly the maintenance
// that produced the silent cases above.
//
// Instead the GGUF index records which names were asked for (GgufReader::find_tensor
// sets a per-tensor flag), and this audit reports the tensors nobody asked about. The
// answer therefore comes from the loader's own behaviour: it cannot disagree with the
// loader, it needs no per-architecture knowledge, and it stays correct for
// architectures this engine has never heard of.
//
// What this deliberately does NOT catch: a tensor that is asked for and bound but
// whose value the forward pass then ignores. That is a different bug, and no
// name-based scheme can see it.
//
// WHAT IT DOES ABOUT IT
//
// It warns; it does not refuse. An unread tensor is not proof of a broken checkpoint
// (a file may legitimately carry a head this run does not enable), but naming it turns
// "silently wrong" into "loudly partial", which is the difference between a bug report
// and a wrong answer.
// ============================================================================
#ifndef MOKSHA_TENSOR_ACCOUNTING_H
#define MOKSHA_TENSOR_ACCOUNTING_H

#include <cstddef>
#include <cstdint>

#include "src/gguf/arch_registry.h"   // ModelHParams
#include "src/gguf/gguf_reader.h"

namespace moksha {

// Append one warning block to `out` (NUL-terminated, bounded, never allocates) naming
// the tensors in `gguf` that the binder never asked for. Returns how many were named.
//
// `hp` is used only to separate the main decoder stack from an inlined NextN/MTP block,
// which is reported as one line rather than per tensor: it is a whole feature being
// unused, not a stray weight.
uint32_t audit_tensor_consumption(const GgufReader& gguf, const ModelHParams& hp,
                                  const char* binding_err,
                                  char* out, size_t out_cap) noexcept;

} // namespace moksha

#endif // MOKSHA_TENSOR_ACCOUNTING_H
