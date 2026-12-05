// ============================================================================
// GGUF writer -- the inverse of GgufReader
//
// WHY THIS EXISTS
//
// moksha-eval needs a Q8_0 reference model to compare a candidate against. The
// protocol (docs/UNIFIED_ARCHITECTURE_V2.md §6.2) says the reference must be
// computed by the engine, not downloaded: that keeps the zero-external-dependency
// constraint and means the yardstick works on any GGUF, including ones nobody has
// hosted a Q8_0 of.
//
// Producing that reference means reading a checkpoint and writing a new one, and
// until now this repository had no writer at all -- only the synthetic one in
// tests/, which emits its own vocabulary and geometry rather than copying a
// source file.
//
// DESIGN: BYTE-FAITHFUL METADATA, RE-ENCODED TENSORS
//
// Metadata values are copied out of the reader's buffer verbatim. The reader has
// already parsed and bounds-checked every one, so re-emitting the bytes cannot
// produce a value it would reject -- and there is no second table of value types
// to drift out of sync with its parser.
//
// Tensor payloads are the one thing that changes, because re-quantising them is
// the whole point.
// ============================================================================

#include "src/gguf/gguf_writer.h"
#include "src/kernels/dispatch.h"

#include <cmath>

#include <cstdio>
#include <cstring>
#include <vector>

namespace moksha {

namespace {

// Size of one scalar value. Local mirror of the reader's table. Deliberately a
// separate copy rather than sharing the reader's: this is what a value's encoded
// length is derived from, and if GGUF ever gains a type, both copies must learn
// it. The round-trip test is what catches them disagreeing.
size_t scalar_bytes(GgufValType t) {
    switch (t) {
        case GgufValType::UINT8: case GgufValType::INT8: case GgufValType::BOOL:   return 1;
        case GgufValType::UINT16: case GgufValType::INT16:                         return 2;
        case GgufValType::UINT32: case GgufValType::INT32: case GgufValType::FLOAT32: return 4;
        case GgufValType::UINT64: case GgufValType::INT64: case GgufValType::FLOAT64: return 8;
        default:                                                                   return 0;
    }
}

// Serialiser for the header region.
struct Buffer {
    std::vector<uint8_t> bytes;

    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
    void raw(const void* p, size_t n) {
        const uint8_t* s = static_cast<const uint8_t*>(p);
        bytes.insert(bytes.end(), s, s + n);
    }
    void str(const GgufStrView& sv) {
        u64(sv.len);
        raw(sv.ptr, static_cast<size_t>(sv.len));
    }
    void pad_to(uint64_t align) {
        const uint64_t rem = bytes.size() % align;
        if (rem) bytes.insert(bytes.end(), static_cast<size_t>(align - rem), 0);
    }
};

} // namespace

// ---------------------------------------------------------------------------
// encode_value_ex: rebuild the encoded bytes of one metadata value.
//
// The reader exposes a pointer to a value but not its length, so the length has
// to be re-derived from the type. The pointer's convention is not uniform, which
// is the trap here:
//
//   scalar : points at the value itself
//   string : points at the 8-byte length prefix
//   array  : points PAST the 12-byte prefix, at the first element
//
// For an array the element type and count come from the reader's PARSED ENTRY,
// not from the bytes at p - 12. That is not a stylistic choice: the reader
// relocates an unaligned numeric array into a separate slab, so p - 12 points
// into an unrelated buffer for exactly the arrays (FLOAT32, FLOAT64) that need
// alignment. Assuming otherwise wrote zero bytes for tokenizer.ggml.scores and
// corrupted the output; because the file was still structurally parseable the
// rejection only appeared one key later, so the failure pointed at the wrong
// value. This is why the round-trip is verified by reopening rather than by
// trusting the encoder.
// ---------------------------------------------------------------------------
std::vector<uint8_t> encode_value(GgufValType t, const uint8_t* p) {
    return encode_value_ex(t, p, GgufValType::UINT8, 0);
}

std::vector<uint8_t> encode_value_ex(GgufValType t, const uint8_t* p,
                                     GgufValType elem, uint64_t count) {
    std::vector<uint8_t> out;
    if (!p) return out;

    if (t == GgufValType::STRING) {
        uint64_t n = 0;
        std::memcpy(&n, p, 8);
        out.resize(8 + static_cast<size_t>(n));
        std::memcpy(out.data(), p, out.size());
        return out;
    }

    if (t == GgufValType::ARRAY) {
        const uint32_t et_u32 = static_cast<uint32_t>(elem);
        out.reserve(12);
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>(et_u32 >> (8 * b)));
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>(count >> (8 * b)));

        const size_t esz = scalar_bytes(elem);
        if (esz > 0) {
            out.insert(out.end(), p, p + static_cast<size_t>(count) * esz);
            return out;
        }

        // Strings, or arrays of arrays. Nested non-scalar arrays are refused
        // rather than guessed at.
        const uint8_t* cur = p;
        for (uint64_t i = 0; i < count; ++i) {
            if (elem == GgufValType::STRING) {
                uint64_t n = 0;
                std::memcpy(&n, cur, 8);
                const size_t total = 8 + static_cast<size_t>(n);
                out.insert(out.end(), cur, cur + total);
                cur += total;
            } else if (elem == GgufValType::ARRAY) {
                uint32_t sub_et  = 0;
                uint64_t sub_cnt = 0;
                std::memcpy(&sub_et, cur, 4);
                std::memcpy(&sub_cnt, cur + 4, 8);
                const size_t sub_esz = scalar_bytes(static_cast<GgufValType>(sub_et));
                if (sub_esz == 0) return {};
                const size_t total = 12 + static_cast<size_t>(sub_cnt) * sub_esz;
                out.insert(out.end(), cur, cur + total);
                cur += total;
            } else {
                return {};
            }
        }
        return out;
    }

    const size_t sz = scalar_bytes(t);
    if (sz == 0) return out;
    out.assign(p, p + sz);
    return out;
}

// ---------------------------------------------------------------------------
// GgufWriter
// ---------------------------------------------------------------------------

GgufWriter::GgufWriter() { info_.alignment = 32; }

void GgufWriter::ensure_alignment_kv(uint64_t align) {
    for (const KvBytes& kv : info_.kv) {
        if (kv.key.len == 17 && std::memcmp(kv.key.ptr, "general.alignment", 17) == 0) return;
    }
    // The key is an internal literal with static storage, so the view stays valid
    // for the life of the writer.
    static const char* kKey = "general.alignment";
    KvBytes kv;
    kv.key  = GgufStrView{kKey, 17};
    kv.type = static_cast<uint32_t>(GgufValType::UINT32);
    kv.value.resize(4);
    const uint32_t a = static_cast<uint32_t>(align);
    std::memcpy(kv.value.data(), &a, 4);
    info_.kv.push_back(kv);
}

bool GgufWriter::write(const char* path, std::string* err) const {
    if (info_.tensors.size() != payloads_.size()) {
        if (err) *err = "tensor table and payload list disagree in length";
        return false;
    }
    if (info_.alignment < 8 || (info_.alignment & (info_.alignment - 1)) != 0) {
        if (err) *err = "alignment must be a power of two >= 8";
        return false;
    }

    const uint64_t align = info_.alignment;

    // Tensor offsets are relative to the data section and must be resolved before
    // they can be written into the table.
    std::vector<uint64_t> offsets;
    offsets.reserve(info_.tensors.size());
    uint64_t rel = 0;
    for (size_t i = 0; i < info_.tensors.size(); ++i) {
        offsets.push_back(rel);
        rel += payloads_[i].size();
        const uint64_t rem = rel % align;
        if (rem) rel += align - rem;
    }

    Buffer hdr;
    hdr.raw("GGUF", 4);
    hdr.u32(info_.version);
    hdr.u64(info_.tensors.size());
    hdr.u64(info_.kv.size());

    for (const KvBytes& kv : info_.kv) {
        hdr.str(kv.key);
        hdr.u32(kv.type);
        hdr.raw(kv.value.data(), kv.value.size());
    }

    for (size_t i = 0; i < info_.tensors.size(); ++i) {
        const TensorBytes& t = info_.tensors[i];
        hdr.str(GgufStrView{t.name, std::strlen(t.name)});
        hdr.u32(t.n_dims);
        for (uint32_t d = 0; d < t.n_dims; ++d) hdr.u64(t.ne[d]);
        hdr.u32(static_cast<uint32_t>(t.type));
        hdr.u64(offsets[i]);
    }
    hdr.pad_to(align);

    // Payloads are streamed, not concatenated: a real checkpoint is gigabytes and
    // the writer has no business holding a second copy in memory.
    std::FILE* f = std::fopen(path, "wb");
    if (!f) {
        if (err) *err = std::string("cannot open '") + path + "' for writing";
        return false;
    }

    bool ok = std::fwrite(hdr.bytes.data(), 1, hdr.bytes.size(), f) == hdr.bytes.size();
    for (size_t i = 0; ok && i < payloads_.size(); ++i) {
        const std::vector<uint8_t>& p = payloads_[i];
        if (!p.empty()) ok = std::fwrite(p.data(), 1, p.size(), f) == p.size();
        // GGUF's default alignment is 4096, so the pad can be up to 4095 bytes --
        // far past a 64-byte stack buffer. ASan caught exactly that as a
        // stack-buffer-overflow READ in fwrite; the release build silently wrote
        // whatever followed the array into the file, which parses fine and pads
        // with garbage. Write the pad in bounded chunks.
        const uint64_t rem = p.size() % align;
        if (ok && rem) {
            uint64_t left = align - rem;
            const uint8_t zeros[64] = {0};
            while (ok && left > 0) {
                const size_t n = (left < sizeof(zeros)) ? static_cast<size_t>(left) : sizeof(zeros);
                ok = std::fwrite(zeros, 1, n, f) == n;
                left -= n;
            }
        }
    }

    const int cl = std::fclose(f);
    if (!ok || cl != 0) {
        if (err) *err = std::string("short write to '") + path + "'";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// quantise_payload: re-encode one tensor's bytes at a target type.
//
// A source that is already the target type is copied. F32/F16/BF16 sources can be
// transcoded to any ggml type through quantize_f32_to_ggml_row. A quantised source
// going to a *different* quantised type is refused: dequantising it from raw bytes
// is possible, but silently treating it as F32 when it is not would produce a
// plausible-looking wrong file, which is worse than a refusal.
// ---------------------------------------------------------------------------
bool quantise_payload(GgmlType src_type, GgmlType dst_type,
                      const uint8_t* src, size_t src_len,
                      uint32_t rows, uint32_t k,
                      std::vector<uint8_t>* dst, std::string* err) {
    const size_t src_rb = ggml_row_bytes(src_type, k);
    const size_t dst_rb = ggml_row_bytes(dst_type, k);
    if (src_rb == 0 || dst_rb == 0) {
        if (err) *err = "unsupported type in quantise_payload";
        return false;
    }
    if (src_len < src_rb * static_cast<size_t>(rows)) {
        if (err) *err = "source payload is shorter than its declared geometry";
        return false;
    }

    if (src_type == dst_type) {
        dst->assign(src, src + dst_rb * static_cast<size_t>(rows));
        return true;
    }

    // A QUANTISED SOURCE IS DEQUANTISED, NOT REFUSED.
    //
    // This used to refuse anything that was not F32/F16/BF16, on the grounds that
    // "silently treating it as F32 when it is not would produce a plausible-looking
    // wrong file". That fear was correct; the conclusion was not. There is a third
    // option between refusing and guessing -- dequantise through the same scalar
    // kernel the engine already trusts for that type, then requantise from
    // validated float values.
    //
    // The old refusal made the yardstick unable to measure almost anything real.
    // Every distributed checkpoint is quantised (Q4_K_M, Q6_K, PTQ1_0, Q2_K...), so
    // --compare refused all of them and only a synthetic float model or an already-
    // Q8_0 file could be scored. A quality instrument that cannot be pointed at a
    // real quant is not an instrument.
    const bool src_is_float = (src_type == GgmlType::F32 || src_type == GgmlType::F16 ||
                               src_type == GgmlType::BF16);
    if (!src_is_float) {
        // The source must tile the row exactly: whole blocks, no remainder. A row
        // that is not a multiple of the source block size cannot be decoded by a
        // block-granular dequantiser at all, and the byte geometry below would
        // silently describe fewer elements than the tensor claims.
        const size_t src_bs = ggml_blck_size(src_type);
        if (src_bs == 0) {
            if (err) *err = "source type has no block geometry";
            return false;
        }
        if ((k % src_bs) != 0) {
            if (err) *err = "source inner dimension is not a multiple of its block size";
            return false;
        }
    }

    // ggml_row_bytes() TRUNCATES k/block_size, so a row whose inner dimension is
    // not a multiple of the target block size would produce a payload describing
    // fewer elements than the tensor claims. The quantisers assert on this;
    // checking here means the writer refuses cleanly instead of aborting.
    const size_t bs = ggml_blck_size(dst_type);
    if (bs == 0 || (k % bs) != 0) {
        if (err) *err = "inner dimension is not a multiple of the target block size";
        return false;
    }

    dst->resize(dst_rb * static_cast<size_t>(rows));
    std::vector<float> row_f32(k);
    const DequantRowFn dequant = get_scalar_kernels().dequant_row;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t* s = src + static_cast<size_t>(r) * src_rb;
        if (src_type == GgmlType::F32) {
            std::memcpy(row_f32.data(), s, k * sizeof(float));
        } else if (src_type == GgmlType::F16 || src_type == GgmlType::BF16) {
            uint16_t h = 0;
            for (uint32_t j = 0; j < k; ++j) {
                std::memcpy(&h, s + j * 2, 2);
                if (src_type == GgmlType::F16) {
                    row_f32[j] = fp16_to_fp32(h);
                } else {
                    // BF16: the low half of an F32 is zero, so shifting up is exact.
                    const uint32_t bits = static_cast<uint32_t>(h) << 16;
                    std::memcpy(&row_f32[j], &bits, 4);
                }
            }
        } else {
            // The engine's own scalar dequantiser for this type -- the same one the
            // reference kernels use in every comparison, not a second implementation
            // that could disagree with it.
            dequant(src_type, s, row_f32.data(), k);
        }
        quantize_f32_to_ggml_row(dst_type, row_f32.data(),
                                 dst->data() + static_cast<size_t>(r) * dst_rb, k);
    }
    return true;
}

// ---------------------------------------------------------------------------
// write_q8_reference
// ---------------------------------------------------------------------------
bool requantise_model(const char* src_path, const char* dst_path, GgmlType dst_type,
                      uint64_t* out_tensors, uint64_t* out_bytes,
                      RequantStats* out_stats, std::string* err) {
    GgufReader src;
    if (!src.open(src_path, /*enable_mmap=*/true, /*try_direct_io=*/false)) {
        if (err) *err = std::string("cannot open '") + src_path + "'";
        return false;
    }

    GgufWriter w;
    w.set_version(src.version());
    w.set_alignment(src.alignment());

    for (uint32_t i = 0; i < src.n_kv(); ++i) {
        const GgufKvEntry& e = src.kv_at(i);
        if (!e.key.ptr) continue;
        GgufWriter::KvBytes kv;
        kv.key   = e.key;
        kv.type  = static_cast<uint32_t>(e.type);
        kv.value = encode_value_ex(e.type, e.val_ptr, e.arr_elem_type, e.arr_count);
        // An empty encoding is legitimate only for a zero-length array.
        const bool allowed_empty = (e.type == GgufValType::ARRAY && e.arr_count == 0) ||
                                   (e.type == GgufValType::STRING && e.val_ptr != nullptr);
        if (kv.value.empty() && !allowed_empty) {
            if (err) *err = std::string("cannot re-encode metadata key '") +
                            std::string(e.key.ptr, static_cast<size_t>(e.key.len)) + "'";
            return false;
        }
        w.add_kv(kv);
    }
    // Always state the alignment explicitly: omitting it is legal (the reader
    // defaults to 32) but a reference file should not depend on that default.
    w.ensure_alignment_kv(src.alignment());

    const GgufTensorInfo* tis = src.tensors();
    const size_t dst_bs = ggml_blck_size(dst_type);
    uint64_t total = 0;
    RequantStats stats;

    for (uint32_t i = 0; i < src.n_tensors(); ++i) {
        const GgufTensorInfo& ti = tis[i];
        std::vector<uint8_t> raw(static_cast<size_t>(ti.byte_size));
        if (ti.byte_size > 0 && !src.read_tensor_bytes(&ti, raw.data())) {
            if (err) *err = std::string("cannot read tensor '") + ti.name + "'";
            return false;
        }

        GgufWriter::TensorBytes t;
        t.name  = ti.name;
        t.n_dims = ti.n_dims;
        for (uint32_t d = 0; d < 4; ++d) t.ne[d] = ti.ne[d];
        t.type  = ti.type;

        // Re-quantise only where Q8_0 can actually represent the row. A 1-D tensor
        // is a norm or a bias and keeps its type: re-encoding a norm would change
        // the model rather than its precision, and a "reference" that differs in
        // more than precision is not a reference.
        if (ti.n_dims == 2 && dst_bs != 0 && (ti.ne[0] % dst_bs) == 0) {
            std::vector<uint8_t> q8;
            std::string perr;
            if (!quantise_payload(ti.type, dst_type, raw.data(), raw.size(),
                                  static_cast<uint32_t>(ti.ne[1]),
                                  static_cast<uint32_t>(ti.ne[0]), &q8, &perr)) {
                if (err) *err = std::string("tensor '") + ti.name + "': " + perr;
                return false;
            }
            t.type = dst_type;
            total += q8.size();
            if (ti.type != dst_type) {
                ++stats.n_requantised;
                // Precision of the SOURCE this reference replaces, and how much
                // error the transcoding itself introduced. The caller needs both:
                // the first says whether a delta is expected, the second says
                // whether this writer is correct.
                const double elems = static_cast<double>(ti.ne[0]) * static_cast<double>(ti.ne[1]);
                const double src_bits = static_cast<double>(ggml_row_bytes(ti.type, static_cast<size_t>(ti.ne[0])) * 8);
                stats.src_bpw_sum   += (src_bits / static_cast<double>(ti.ne[0])) * elems;
                stats.src_bpw_elems += static_cast<uint64_t>(elems);

                // Relative RMS of (re-encoded - original dequantised), measured on
                // the float values rather than the bytes. A transcoder that read a
                // block layout wrongly shows up here as a large number, not as a
                // slightly worse perplexity three steps later.
                std::vector<float> orig_f32(static_cast<size_t>(elems));
                std::vector<float> new_f32(static_cast<size_t>(elems));
                const DequantRowFn dq = get_scalar_kernels().dequant_row;
                const size_t src_rb_row = ggml_row_bytes(ti.type, static_cast<size_t>(ti.ne[0]));
                const size_t dst_rb_row = ggml_row_bytes(dst_type, static_cast<size_t>(ti.ne[0]));
                double se = 0.0, ss = 0.0;
                for (uint64_t r = 0; r < ti.ne[1]; ++r) {
                    float* o = orig_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(ti.ne[0]);
                    float* n = new_f32.data()  + static_cast<size_t>(r) * static_cast<size_t>(ti.ne[0]);
                    dq(ti.type, raw.data() + r * src_rb_row, o, static_cast<size_t>(ti.ne[0]));
                    dq(dst_type, q8.data() + r * dst_rb_row,  n, static_cast<size_t>(ti.ne[0]));
                    for (uint64_t j = 0; j < ti.ne[0]; ++j) {
                        const double d = static_cast<double>(n[j]) - static_cast<double>(o[j]);
                        se += d * d;
                        ss += static_cast<double>(o[j]) * static_cast<double>(o[j]);
                    }
                }
                if (ss > 0.0) {
                    const double rel = std::sqrt(se / ss);
                    if (rel > stats.transcode_worst_rel) stats.transcode_worst_rel = rel;
                }
            }
            w.add_tensor(t, std::move(q8));
        } else {
            total += raw.size();
            w.add_tensor(t, std::move(raw));
        }
    }

    if (!w.write(dst_path, err)) return false;

    if (out_tensors) *out_tensors = src.n_tensors();
    if (out_bytes)   *out_bytes   = total;
    if (out_stats)   *out_stats   = stats;
    return true;
}

// The yardstick's reference: this general rewriter, pointed at Q8_0.
bool write_q8_reference(const char* src_path, const char* dst_path,
                        uint64_t* out_tensors, uint64_t* out_bytes, std::string* err,
                        RequantStats* out_stats) {
    return requantise_model(src_path, dst_path, GgmlType::Q8_0,
                            out_tensors, out_bytes, out_stats, err);
}

} // namespace moksha
