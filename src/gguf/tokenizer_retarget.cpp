// ============================================================================
// Tokenizer retargeting -- see the header for why there is no resizing here.
// ============================================================================

#include "src/gguf/tokenizer_retarget.h"

#include "src/gguf/gguf_reader.h"
#include "src/gguf/gguf_writer.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace moksha {

namespace {

// GGUF is little-endian on every host it supports, so the wire form is written a
// byte at a time rather than memcpy'd from the host representation. That also
// avoids feeding GCC a reinterpret_cast of a scalar into vector::insert, which it
// reports as a possible array-bounds overflow.
void put_u32(std::vector<uint8_t>* out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out->push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void put_u64(std::vector<uint8_t>* out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out->push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void put_u32_scalar(std::vector<uint8_t>* out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out->push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void put_str(std::vector<uint8_t>* out, const std::string& s) {
    put_u64(out, static_cast<uint64_t>(s.size()));
    out->insert(out->end(), s.begin(), s.end());
}

bool key_is(const GgufKvEntry& e, const char* name) {
    const size_t n = std::strlen(name);
    return e.key.ptr && e.key.len == n && std::memcmp(e.key.ptr, name, n) == 0;
}

} // namespace

void encode_token_array(const std::vector<std::string>& tokens, std::vector<uint8_t>* out) {
    out->clear();
    put_u32(out, static_cast<uint32_t>(GgufValType::STRING));
    put_u64(out, static_cast<uint64_t>(tokens.size()));
    for (const std::string& t : tokens) put_str(out, t);
}

void encode_merge_array(const bpetrain::BpeModel& vocab, std::vector<uint8_t>* out) {
    out->clear();
    put_u32(out, static_cast<uint32_t>(GgufValType::STRING));
    put_u64(out, static_cast<uint64_t>(vocab.merges.size()));
    // "<left> <right>", using the PRINTABLE TEXTS of the two ids, which is the
    // format the runtime tokenizer parses (split on the first space, then look
    // both halves up). A token that itself contains a space is fine: the split is
    // on the first space and the left half is looked up as its own exact text, so
    // the encoding is unambiguous as long as the left token never contains a
    // space. That is checked here rather than assumed, because a vocabulary that
    // violated it would produce a file that parses and tokenises wrongly.
    for (const bpetrain::Merge& m : vocab.merges) {
        const std::string& l = vocab.tokens[static_cast<size_t>(m.left)];
        const std::string& r = vocab.tokens[static_cast<size_t>(m.right)];
        std::string s = l;
        s += ' ';
        s += r;
        put_str(out, s);
    }
}

void encode_u32_array(const std::vector<uint32_t>& vals, std::vector<uint8_t>* out) {
    out->clear();
    put_u32(out, static_cast<uint32_t>(GgufValType::UINT32));
    put_u64(out, static_cast<uint64_t>(vals.size()));
    for (uint32_t v : vals) put_u32(out, v);
}

void encode_f32_array(const std::vector<float>& vals, std::vector<uint8_t>* out) {
    out->clear();
    put_u32(out, static_cast<uint32_t>(GgufValType::FLOAT32));
    put_u64(out, static_cast<uint64_t>(vals.size()));
    for (float f : vals) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        put_u32(out, bits);
    }
}

bool retarget_tokenizer(const char* src_path, const char* dst_path,
                        const bpetrain::BpeModel& vocab,
                        RetargetReport* report, std::string* err) {
    if (!src_path || !dst_path) {
        if (err) *err = "null path";
        return false;
    }

    GgufReader src;
    if (!src.open(src_path, /*enable_mmap=*/true, /*try_direct_io=*/false)) {
        if (err) *err = std::string("cannot open '") + src_path + "'";
        return false;
    }

    // The existing token count, from the reader rather than from the model's
    // hyper-parameters: this function has no access to those and the token table
    // is authoritative anyway (see tests/synthetic_gguf.h, which sizes embeddings
    // from the emitted table and not from a requested count).
    uint32_t existing = 0;
    for (uint32_t i = 0; i < src.n_kv(); ++i) {
        const GgufKvEntry& e = src.kv_at(i);
        if (key_is(e, "tokenizer.ggml.tokens") && e.type == GgufValType::ARRAY &&
            e.arr_elem_type == GgufValType::STRING) {
            existing = static_cast<uint32_t>(e.arr_count);
            break;
        }
    }
    if (existing == 0) {
        if (err) *err = "source has no tokenizer.ggml.tokens table to retarget";
        return false;
    }
    if (existing != static_cast<uint32_t>(vocab.tokens.size())) {
        // Refused, not padded or truncated. An embedding row the tokenizer cannot
        // produce is dead weight; an id past the table is a mis-measurement.
        char buf[224];
        std::snprintf(buf, sizeof(buf),
                      "vocabulary size mismatch: source has %u token rows, "
                      "the trained vocabulary has %u (train at the model's own size)",
                      existing, static_cast<uint32_t>(vocab.tokens.size()));
        if (err) *err = buf;
        return false;
    }
    if (vocab.merges.size() + vocab.n_bytes > vocab.tokens.size()) {
        if (err) *err = "vocabulary is inconsistent: more merges than non-byte slots";
        return false;
    }
    // The merge encoding requires the LEFT token to contain no space. See
    // encode_merge_array.
    for (const bpetrain::Merge& m : vocab.merges) {
        const std::string& l = vocab.tokens[static_cast<size_t>(m.left)];
        if (l.find(' ') != std::string::npos) {
            if (err) *err = "merge left-hand token contains a space; the merge encoding "
                            "would be ambiguous";
            return false;
        }
    }

    GgufWriter w;
    w.set_version(src.version());
    w.set_alignment(src.alignment());

    // --- metadata: copied, except the tokenizer keys ------------------------
    std::vector<uint8_t> tok_bytes, merge_bytes;
    encode_token_array(vocab.tokens, &tok_bytes);
    encode_merge_array(vocab, &merge_bytes);

    bool replaced_tokens = false, replaced_merges = false, replaced_types = false;
    bool replaced_scores  = false, replaced_bos = false;

    for (uint32_t i = 0; i < src.n_kv(); ++i) {
        const GgufKvEntry& e = src.kv_at(i);
        if (!e.key.ptr) continue;

        GgufWriter::KvBytes kv;
        kv.key  = e.key;
        kv.type = static_cast<uint32_t>(e.type);

        if (key_is(e, "tokenizer.ggml.tokens")) {
            kv.value = tok_bytes;
            replaced_tokens = true;
        } else if (key_is(e, "tokenizer.ggml.merges")) {
            kv.value = merge_bytes;
            replaced_merges = true;
        } else if (key_is(e, "tokenizer.ggml.token_type")) {
            // Every id is a normal token. There are no specials in a trained
            // vocabulary, which is what makes it a corpus vocabulary and not a
            // model's control set.
            std::vector<uint32_t> tt(vocab.tokens.size(), 1u);
            encode_u32_array(tt, &kv.value);
            replaced_types = true;
        } else if (key_is(e, "tokenizer.ggml.scores")) {
            // Byte-level BPE merges by rank, not by score. Zeros keep the array
            // length in step with the table without implying a unigram model.
            std::vector<float> sc(vocab.tokens.size(), 0.0f);
            encode_f32_array(sc, &kv.value);
            replaced_scores = true;
        } else if (key_is(e, "tokenizer.ggml.bos_token_id") ||
                   key_is(e, "tokenizer.ggml.eos_token_id")) {
            // NO SPECIAL IDS. The trained vocabulary has none, and leaving the
            // source's values here would point at arbitrary byte tokens: with an
            // inherited bos_token_id of 1, encoding with add_bos would prepend the
            // printable form of byte 0x01 and the model would be scored on a token
            // its vocabulary does not reserve. -1 means "none" to the tokenizer.
            // A SCALAR, not a one-element array. The source encodes these as
            // plain UINT32 values; emitting an array of one changes the key's type
            // and the reader rejected the whole file with "Invalid or unreadable
            // GGUF", which names the file and not the key. That cost a bisect.
            const uint32_t minus_one = 0xFFFFFFFFu;
            kv.value.clear();
            put_u32_scalar(&kv.value, minus_one);
            if (key_is(e, "tokenizer.ggml.bos_token_id")) replaced_bos = true;
        } else {
            kv.value = encode_value_ex(e.type, e.val_ptr, e.arr_elem_type, e.arr_count);
            const bool allowed_empty = (e.type == GgufValType::ARRAY && e.arr_count == 0) ||
                                       (e.type == GgufValType::STRING && e.val_ptr != nullptr);
            if (kv.value.empty() && !allowed_empty) {
                if (err) *err = std::string("cannot re-encode metadata key '") +
                                std::string(e.key.ptr, static_cast<size_t>(e.key.len)) + "'";
                return false;
            }
        }
        w.add_kv(kv);
    }

    // A source with no merges key is legal, but a retargeted file must carry one:
    // without it the runtime tokenizer has a token table and no merge rules, and
    // bytes would be passed through one at a time.
    if (!replaced_merges) {
        GgufWriter::KvBytes kv;
        static const char kMerges[] = "tokenizer.ggml.merges";
        kv.key = GgufStrView{kMerges, sizeof(kMerges) - 1};
        kv.type = static_cast<uint32_t>(GgufValType::ARRAY);
        kv.value = merge_bytes;
        w.add_kv(kv);
    }
    (void)replaced_tokens; (void)replaced_types; (void)replaced_scores; (void)replaced_bos;

    w.ensure_alignment_kv(src.alignment());

    // --- tensors: verbatim --------------------------------------------------
    // Not re-quantised. This operation is about the vocabulary, and a file that
    // changed precision as well could not be used to attribute a perplexity
    // difference to the tokenizer.
    const GgufTensorInfo* tis = src.tensors();
    for (uint32_t i = 0; i < src.n_tensors(); ++i) {
        const GgufTensorInfo& ti = tis[i];
        std::vector<uint8_t> raw(static_cast<size_t>(ti.byte_size));
        if (ti.byte_size > 0 && !src.read_tensor_bytes(&ti, raw.data())) {
            if (err) *err = std::string("cannot read tensor '") + ti.name + "'";
            return false;
        }
        GgufWriter::TensorBytes t;
        t.name   = ti.name;
        t.n_dims = ti.n_dims;
        for (uint32_t d = 0; d < 4; ++d) t.ne[d] = ti.ne[d];
        t.type   = ti.type;
        w.add_tensor(t, std::move(raw));
    }

    if (!w.write(dst_path, err)) return false;

    if (report) {
        RetargetReport r;
        r.n_tokens = static_cast<uint32_t>(vocab.tokens.size());
        r.n_merges = static_cast<uint32_t>(vocab.merges.size());
        r.n_byte   = vocab.n_bytes;
        for (const std::string& t : vocab.tokens) {
            if (t.size() > r.longest) r.longest = static_cast<uint32_t>(t.size());
        }
        std::FILE* f = std::fopen(dst_path, "rb");
        if (f) {
            std::fseek(f, 0, SEEK_END);
            const long sz = std::ftell(f);
            std::fclose(f);
            if (sz > 0) r.n_bytes = static_cast<uint64_t>(sz);
        }
        *report = r;
    }
    return true;
}

} // namespace moksha
