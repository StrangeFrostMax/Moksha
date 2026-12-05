// ============================================================================
// GGUF writer -- see gguf_writer.cpp for why this exists and the design.
// ============================================================================

#ifndef MOKSHA_GGUF_WRITER_H
#define MOKSHA_GGUF_WRITER_H

#include "src/gguf/gguf_reader.h"

#include <cstdint>
#include <string>
#include <vector>

namespace moksha {

class GgufWriter {
public:
    // A metadata pair, with its value already encoded in GGUF's wire format
    // (strings length-prefixed, arrays element-type/count-prefixed).
    //
    // The bytes are copied verbatim from the reader, which is deliberate: the
    // reader has already validated and normalised every value it exposes, so
    // copying cannot introduce a type the reader would reject. Re-encoding from
    // a second table of value types would be a second thing to keep in sync.
    struct KvBytes {
        GgufStrView         key{};
        uint32_t            type = 0;      // GgufValType
        std::vector<uint8_t> value;
    };

    struct TensorBytes {
        const char* name   = nullptr;
        uint32_t    n_dims = 0;
        uint64_t    ne[4]  = {0, 0, 0, 0};
        GgmlType    type   = GgmlType::F32;
    };

    GgufWriter();

    void set_version(uint32_t v)     { info_.version = v; }
    void set_alignment(uint64_t a)   { info_.alignment = a; }

    void add_kv(const KvBytes& kv)      { info_.kv.push_back(kv); }

    // Table entry and payload are added together, never separately. Two parallel
    // vectors written by two call sites was the first design, and it produced a
    // "tensor table and payload list disagree in length" failure on the first real
    // file -- a bug that can only exist while the pair can be split.
    void add_tensor(const TensorBytes& t, std::vector<uint8_t>&& payload) {
        info_.tensors.push_back(t);
        payloads_.push_back(std::move(payload));
    }

    // Adds tokenizer.ggml.alignment if the metadata does not already carry it.
    // A GGUF that omits the key is legal (the reader defaults to 32), but a
    // reference file should not depend on a reader default.
    void ensure_alignment_kv(uint64_t align);

    bool write(const char* path, std::string* err) const;

    struct Info {
        uint32_t version   = 3;
        uint64_t alignment = 32;
        uint64_t data_offset = 0;
        std::vector<KvBytes>     kv;
        std::vector<TensorBytes> tensors;
    };
    const Info& info() const { return info_; }

private:
    Info info_;
    std::vector<std::vector<uint8_t>> payloads_;
};

// Re-encode one tensor's payload from `src_type` to `dst_type`.
//
// Supported today: identical types (a copy) and F32/F16/BF16 sources at any
// target ggml type. A quantised source being converted to a *different*
// quantised type is refused rather than guessed at -- see the implementation.
// Rebuild the encoded bytes of one metadata value. The reader exposes a value's
// pointer but not its length, so any round-trip has to re-derive the length from
// the type. Exposed rather than private because 'write a GGUF' is a legitimate
// library operation, not just an internal step of write_q8_reference.
std::vector<uint8_t> encode_value(GgufValType t, const uint8_t* p);

// As above, but with the element type and count the reader parsed for this entry.
// Needed for arrays: the reader relocates an unaligned numeric array into its own
// slab, so the 12-byte prefix is not reliably at p - 12.
std::vector<uint8_t> encode_value_ex(GgufValType t, const uint8_t* p,
                                     GgufValType elem, uint64_t count);

bool quantise_payload(GgmlType src_type, GgmlType dst_type,
                      const uint8_t* src, size_t src_len,
                      uint32_t rows, uint32_t k,
                      std::vector<uint8_t>* dst, std::string* err);

// What a re-quantisation actually did.
//
// n_requantised distinguishes a real precision change from a byte copy: when every
// re-quantisable tensor is already the destination type, the "reference" IS the
// candidate, and only this count can say so.
//
// src_bpw_sum / src_bpw_elems is the mean bits-per-weight of the SOURCE tensors that
// were replaced. It decides whether a nats/token delta is a precision effect the
// caller should expect (a 1.75 bpw ternary model against a Q8_0 reference) or a
// defect (a float model that should have matched to ~1e-9).
//
// transcode_worst_rel is the transcoder's OWN error: the worst relative RMS between
// the re-encoded float values and the dequantised source. A block-layout misread
// produces order-1 here, which is how a broken dequantiser is caught directly
// instead of as a slightly worse perplexity three steps downstream.
struct RequantStats {
    uint64_t n_requantised = 0;
    double   src_bpw_sum   = 0.0;    // bits/weight * elements, summed
    uint64_t src_bpw_elems = 0;      // elements, summed
    double   transcode_worst_rel = 0.0;
};

// Build a Q8_0 reference from `src_path` and write it to `dst_path`.
//
// Every 2-D matrix with an inner dimension of at least one block is re-encoded
// at Q8_0 through quantize_f32_to_ggml_row. 1-D tensors (norms, biases) keep
// their original type: re-encoding a norm would change the model rather than its
// precision, and a "reference" that differs in more than precision is not a
// reference.
//
// `out_requantised`, when given, receives the number of tensors whose type
// ACTUALLY changed. It is the honest answer to "is this reference a copy?", and
// the yardstick needs it: when every re-quantisable tensor is already Q8_0 the
// reference is byte-identical to the candidate, and only that count can say so.
// Reporting a disagreement against a copy as though it were a precision difference
// was a real reporting bug.
bool write_q8_reference(const char* src_path, const char* dst_path,
                        uint64_t* out_tensors, uint64_t* out_bytes, std::string* err,
                        RequantStats* out_stats = nullptr);

// The general form of the same operation: rewrite every re-quantisable 2-D matrix
// of `src_path` at `dst_type` and write the result to `dst_path`.
//
// write_q8_reference is this with dst_type = Q8_0, and is kept because the
// yardstick names its reference type explicitly. The general form exists so a test
// can produce a QUANTISED candidate -- run it with Q4_K or PTQ1_0 and feed the
// result back in -- which is the only way to prove the dequantise-then-requantise
// path without downloading a real checkpoint.
//
// Any source type the engine can dequantise is accepted, including already-
// quantised ones. A source type with no dequantiser is refused with a message
// naming it, never silently re-encoded.
bool requantise_model(const char* src_path, const char* dst_path, GgmlType dst_type,
                      uint64_t* out_tensors, uint64_t* out_bytes,
                      RequantStats* out_stats, std::string* err);

} // namespace moksha

#endif // MOKSHA_GGUF_WRITER_H
