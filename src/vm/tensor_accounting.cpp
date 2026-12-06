#include "src/vm/tensor_accounting.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "src/gguf/arch_registry.h"

namespace moksha {

namespace {

void append(char* out, size_t cap, size_t* used, const char* fmt, ...) noexcept {
    if (*used + 1 >= cap) return;
    va_list ap;
    va_start(ap, fmt);
    const int w = std::vsnprintf(out + *used, cap - *used, fmt, ap);
    va_end(ap);
    if (w > 0) {
        *used += static_cast<size_t>(w);
        if (*used >= cap) *used = cap - 1;
    }
}

// "blk.37.attn_gate.weight" -> 37. Returns false for anything else.
bool parse_layer(const char* name, uint32_t* out) noexcept {
    if (std::strncmp(name, "blk.", 4) != 0) return false;
    const char* p = name + 4;
    if (*p < '0' || *p > '9') return false;
    uint32_t v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10u + static_cast<uint32_t>(*p - '0');
        if (v > 4096u) return false;   // nonsense index, not a layer name
        ++p;
    }
    if (*p != '.') return false;
    *out = v;
    return true;
}

} // namespace

uint32_t audit_tensor_consumption(const GgufReader& gguf, const ModelHParams& hp,
                                  const char* binding_err,
                                  char* out, size_t out_cap) noexcept {
    if (out && out_cap) out[0] = '\0';

    const uint32_t n_main = (hp.n_main_layers > 0 && hp.n_main_layers <= hp.n_layers)
                                ? hp.n_main_layers : hp.n_layers;

    uint32_t n_unread     = 0;   // tensors named individually
    uint32_t n_block_mtp  = 0;   // tensors in a block past the decoder stack
    uint64_t bytes_unread = 0;
    uint64_t bytes_block  = 0;
    uint32_t shown        = 0;
    constexpr uint32_t kMaxShown = 8;
    size_t used = 0;

    for (uint32_t i = 0; i < gguf.n_tensors(); ++i) {
        const GgufTensorInfo& t = gguf.tensors()[i];
        if (gguf.tensor_was_asked(i)) continue;

        // The binder can decline a tensor it asked for. The clearest case is a MoE file
        // whose router it refused to bind: the layer then takes the dense path and every
        // expert tensor in that layer is loaded and never read. The binder names the
        // tensor in its error, and a name mentioned there was not overlooked -- it was
        // seen and rejected, and the error is the account of it. Counting it again would
        // report one fault twice and, worse, make the message the reason to look.
        if (binding_err && t.name[0] &&
            std::strstr(binding_err, t.name) != nullptr) {
            continue;
        }

        // A tensor that lives in a block beyond the decoder stack is not part of the
        // transformer this engine runs: it is the inlined NextN/MTP head, or a block the
        // file counts but the engine does not decode. Reporting fifteen of them one per
        // line buries the actual finding -- "a whole block is unused" -- so they are
        // counted and summarised instead. Same for a bare `mtp.*` spelling.
        uint32_t layer = 0;
        const bool in_tail_block = parse_layer(t.name, &layer) && layer >= n_main;
        const bool mtp_named     = !in_tail_block && std::strncmp(t.name, "mtp.", 4) == 0;
        if (in_tail_block || mtp_named) {
            ++n_block_mtp;
            bytes_block += t.byte_size;
            continue;
        }

        ++n_unread;
        bytes_unread += t.byte_size;
        if (out && shown < kMaxShown) {
            append(out, out_cap, &used, "unread tensor %s (%.1f MiB)\n", t.name,
                   static_cast<double>(t.byte_size) / (1024.0 * 1024.0));
            ++shown;
        }
    }

    if (out && n_unread > shown) {
        append(out, out_cap, &used, "...and %u more unread tensor(s)\n", n_unread - shown);
    }
    if (out && n_unread > 0) {
        append(out, out_cap, &used,
               "%u tensor(s), %.1f MiB, are in the file and nothing asked for them by name, "
               "so the forward pass never reads them. If this checkpoint is a newer revision "
               "of the architecture than this engine implements, the prediction is missing "
               "whatever they carry.\n",
               n_unread, static_cast<double>(bytes_unread) / (1024.0 * 1024.0));
    }
    if (out && n_block_mtp > 0) {
        // Two different facts wear the same shape here, and the reader needs to know
        // which one they are holding: a head this engine can load but this run disabled,
        // versus a block that nothing in the engine knows about at all. Naming the head
        // when there is no head would be a guess dressed as a diagnosis.
        if (hp.nextn_predict_layers > 0) {
            append(out, out_cap, &used,
                   "the inlined NextN/MTP head holds %u tensor(s), %.1f MiB, that this run "
                   "never read; the model runs without speculative self-drafting.\n",
                   n_block_mtp, static_cast<double>(bytes_block) / (1024.0 * 1024.0));
        } else {
            append(out, out_cap, &used,
                   "%u tensor(s), %.1f MiB, sit in block(s) at or beyond the %u-block "
                   "decoder stack and were never read; the file describes more layers than "
                   "this run computes.\n",
                   n_block_mtp, static_cast<double>(bytes_block) / (1024.0 * 1024.0), n_main);
        }
    }
    return n_unread;
}

} // namespace moksha
