#ifndef MOKSHA_TESTS_SYNTHETIC_GGUF_H
#define MOKSHA_TESTS_SYNTHETIC_GGUF_H

#include "src/core/types.h"
#include "src/kernels/dispatch.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace moksha::test {

inline std::string temp_file_path(const char* leaf_name) {
#if defined(_WIN32)
    const char* td = std::getenv("TEMP");
    if (!td || !td[0]) td = std::getenv("TMP");
    if (td && td[0]) return std::string(td) + "\\" + leaf_name;
    return std::string(leaf_name);
#else
    return std::string("/tmp/") + leaf_name;
#endif
}

// ============================================================================
// Pure C++20 Zero-Dependency GGUF v3 Binary Synthesizer
// Generates valid, spec-compliant GGUF v3 files (dense, hybrid GDN/SWA, MoE,
// MTP-equipped) in any quantization format for deterministic gate verification.
// ============================================================================
class GgufBuilder {
public:
    void add_kv_str(const char* key, const char* val) {
        KvItem it{};
        it.key = key;
        it.type = 8; // STRING
        append_str(it.raw, val);
        kvs_.push_back(it);
    }

    void add_kv_u32(const char* key, uint32_t val) {
        KvItem it{};
        it.key = key;
        it.type = 4; // UINT32
        append_pod(it.raw, val);
        kvs_.push_back(it);
    }

    void add_kv_f32(const char* key, float val) {
        KvItem it{};
        it.key = key;
        it.type = 6; // FLOAT32
        append_pod(it.raw, val);
        kvs_.push_back(it);
    }

    void add_kv_bool(const char* key, bool val) {
        KvItem it{};
        it.key = key;
        it.type = 7; // BOOL
        const uint8_t b = val ? 1u : 0u;
        append_pod(it.raw, b);
        kvs_.push_back(it);
    }

    void add_kv_str_array(const char* key, const std::vector<std::string>& arr) {
        KvItem it{};
        it.key = key;
        it.type = 9; // ARRAY
        const uint32_t elem_t = 8; // STRING
        const uint64_t count  = arr.size();
        append_pod(it.raw, elem_t);
        append_pod(it.raw, count);
        for (const auto& s : arr) append_str(it.raw, s.c_str());
        kvs_.push_back(it);
    }

    void add_kv_f32_array(const char* key, const std::vector<float>& arr) {
        KvItem it{};
        it.key = key;
        it.type = 9;
        const uint32_t elem_t = 6; // FLOAT32
        const uint64_t count  = arr.size();
        append_pod(it.raw, elem_t);
        append_pod(it.raw, count);
        for (float v : arr) append_pod(it.raw, v);
        kvs_.push_back(it);
    }

    void add_kv_i32_array(const char* key, const std::vector<int32_t>& arr) {
        KvItem it{};
        it.key = key;
        it.type = 9;
        const uint32_t elem_t = 5; // INT32
        const uint64_t count  = arr.size();
        append_pod(it.raw, elem_t);
        append_pod(it.raw, count);
        for (int32_t v : arr) append_pod(it.raw, v);
        kvs_.push_back(it);
    }

    void add_tensor_1d_f32(const char* name, uint64_t ne0, const float* vals) {
        TensorItem t{};
        t.name   = name;
        t.n_dims = 1;
        t.ne[0]  = ne0;
        t.type   = GgmlType::F32;
        t.bytes.resize(ne0 * sizeof(float));
        std::memcpy(t.bytes.data(), vals, t.bytes.size());
        tensors_.push_back(std::move(t));
    }

    void add_tensor_2d(const char* name, uint64_t cols_ne0, uint64_t rows_ne1,
                       GgmlType qtype, const float* f32_rows) {
        // Mirror llama-quantize: fall back to Q8_0/F32 when cols_ne0 is not a multiple of block size!
        const size_t blck = ggml_blck_size(qtype);
        if (blck > 1 && (cols_ne0 % blck != 0)) {
            qtype = (cols_ne0 % QK8_0 == 0) ? GgmlType::Q8_0 : GgmlType::F32;
        }
        TensorItem t{};
        t.name   = name;
        t.n_dims = 2;
        t.ne[0]  = cols_ne0;
        t.ne[1]  = rows_ne1;
        t.type   = qtype;
        const size_t rb = ggml_row_bytes(qtype, static_cast<size_t>(cols_ne0));
        t.bytes.resize(static_cast<size_t>(rows_ne1) * rb);
        for (uint64_t r = 0; r < rows_ne1; ++r) {
            quantize_f32_to_ggml_row(qtype, f32_rows + r * cols_ne0,
                                     t.bytes.data() + r * rb, static_cast<size_t>(cols_ne0));
        }
        tensors_.push_back(std::move(t));
    }

    void add_tensor_3d_experts(const char* name, uint64_t cols_ne0, uint64_t rows_ne1,
                               uint64_t n_exp_ne2, GgmlType qtype, const float* f32_all) {
        TensorItem t{};
        t.name   = name;
        t.n_dims = 3;
        t.ne[0]  = cols_ne0;
        t.ne[1]  = rows_ne1;
        t.ne[2]  = n_exp_ne2;
        t.type   = qtype;
        const size_t rb         = ggml_row_bytes(qtype, static_cast<size_t>(cols_ne0));
        const size_t total_rows = static_cast<size_t>(rows_ne1 * n_exp_ne2);
        t.bytes.resize(total_rows * rb);
        for (size_t r = 0; r < total_rows; ++r) {
            quantize_f32_to_ggml_row(qtype, f32_all + r * cols_ne0,
                                     t.bytes.data() + r * rb, static_cast<size_t>(cols_ne0));
        }
        tensors_.push_back(std::move(t));
    }

    // ---- deliberate corruption, for the bad-input gate ------------------------
    // A validator can only be trusted if it has been shown to reject something. All
    // 31 pre-existing gates fed the engine a file produced by the code above, which
    // is exactly why nothing ever tested the refusal paths: there was no way to
    // produce a file the engine should refuse. These three methods are that way.
    //
    // They mutate the BUILDER, not the written bytes, so a corrupted fixture is as
    // well-formed a GGUF as the healthy one -- every offset, every length and the
    // alignment padding remain consistent. A file that is broken at the container
    // level proves nothing about a loader's semantic checks, because the container
    // reader rejects it first.

    // Remove a tensor entirely. The remaining tensors keep their offsets, so the
    // file is sparse but legal: this is what "a checkpoint missing one tensor"
    // actually looks like, not a truncated download.
    bool drop_tensor(const char* name) {
        for (size_t i = 0; i < tensors_.size(); ++i) {
            if (tensors_[i].name == name) {
                tensors_.erase(tensors_.begin() + static_cast<long>(i));
                return true;
            }
        }
        return false;
    }

    // Rename a tensor, keeping its bytes. Same length as the original is NOT
    // required -- the name field is written from the string, and the reader indexes
    // by content. Used to model a checkpoint that spells a tensor differently, which
    // is indistinguishable to the loader from one that omits it.
    bool rename_tensor(const char* from, const char* to) {
        for (auto& t : tensors_) {
            if (t.name == from) {
                t.name = to;
                return true;
            }
        }
        return false;
    }

    // Declare a different row count than the payload holds. The header advertises
    // `rows` and the reader derives byte_size from it, so a shrunk declaration leaves
    // trailing bytes unread -- a legal file whose geometry contradicts its
    // architecture block. This is the shape-confusion case: nothing is missing, every
    // tensor is present, and the extents disagree.
    bool set_tensor_rows(const char* name, uint64_t rows) {
        for (auto& t : tensors_) {
            if (t.name == name) {
                if (t.n_dims < 2) return false;
                t.ne[1] = rows;
                return true;
            }
        }
        return false;
    }

    bool write_to_file(const char* path, uint64_t alignment = 4096) const {
        std::vector<uint8_t> hdr;
        hdr.reserve(65536);

        // Magic "GGUF", version 3, tensor_count, kv_count
        hdr.push_back('G'); hdr.push_back('G'); hdr.push_back('U'); hdr.push_back('F');
        const uint32_t ver   = 3;
        const uint64_t n_ten = tensors_.size();
        const uint64_t n_kv  = kvs_.size() + 1; // + general.alignment
        append_pod(hdr, ver);
        append_pod(hdr, n_ten);
        append_pod(hdr, n_kv);

        // Emit general.alignment first
        append_str(hdr, "general.alignment");
        const uint32_t u32_type = 4;
        const uint32_t align32  = static_cast<uint32_t>(alignment);
        append_pod(hdr, u32_type);
        append_pod(hdr, align32);

        for (const auto& kv : kvs_) {
            append_str(hdr, kv.key.c_str());
            append_pod(hdr, kv.type);
            hdr.insert(hdr.end(), kv.raw.begin(), kv.raw.end());
        }

        // Compute aligned relative offsets for all tensors
        std::vector<uint64_t> rel_offs(tensors_.size(), 0);
        uint64_t cur_rel = 0;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            cur_rel     = align_up_u64(cur_rel, alignment);
            rel_offs[i] = cur_rel;
            cur_rel    += tensors_[i].bytes.size();
        }

        for (size_t i = 0; i < tensors_.size(); ++i) {
            const auto& t = tensors_[i];
            append_str(hdr, t.name.c_str());
            append_pod(hdr, t.n_dims);
            for (uint32_t d = 0; d < t.n_dims; ++d) append_pod(hdr, t.ne[d]);
            const uint32_t qt = static_cast<uint32_t>(t.type);
            append_pod(hdr, qt);
            append_pod(hdr, rel_offs[i]);
        }

        const uint64_t data_off = align_up_u64(hdr.size(), alignment);
        hdr.resize(static_cast<size_t>(data_off), 0);

        FILE* fp = std::fopen(path, "wb");
        if (!fp) return false;
        if (std::fwrite(hdr.data(), 1, hdr.size(), fp) != hdr.size()) {
            std::fclose(fp);
            return false;
        }

        uint64_t written_rel = 0;
        std::vector<uint8_t> pad(static_cast<size_t>(alignment > 4096 ? alignment : 4096), 0);
        for (size_t i = 0; i < tensors_.size(); ++i) {
            if (rel_offs[i] > written_rel) {
                const size_t gap = static_cast<size_t>(rel_offs[i] - written_rel);
                if (std::fwrite(pad.data(), 1, gap, fp) != gap) {
                    std::fclose(fp);
                    return false;
                }
                written_rel += gap;
            }
            const auto& b = tensors_[i].bytes;
            if (std::fwrite(b.data(), 1, b.size(), fp) != b.size()) {
                std::fclose(fp);
                return false;
            }
            written_rel += b.size();
        }
        // Pad final file size to 4096B sector boundary for O_DIRECT compatibility!
        const uint64_t end_aligned = align_up_u64(data_off + written_rel, 4096);
        const size_t tail_gap      = static_cast<size_t>(end_aligned - (data_off + written_rel));
        if (tail_gap > 0) {
            (void)std::fwrite(pad.data(), 1, tail_gap, fp);
        }
        std::fclose(fp);
        return true;
    }

private:
    struct KvItem {
        std::string          key;
        uint32_t             type;
        std::vector<uint8_t> raw;
    };
    struct TensorItem {
        std::string          name;
        uint32_t             n_dims;
        uint64_t             ne[4]{1, 1, 1, 1};
        GgmlType             type;
        std::vector<uint8_t> bytes;
    };

    template <typename T>
    static void append_pod(std::vector<uint8_t>& buf, const T& val) {
        const auto* p = reinterpret_cast<const uint8_t*>(&val);
        buf.insert(buf.end(), p, p + sizeof(T));
    }

    static void append_str(std::vector<uint8_t>& buf, const char* s) {
        const uint64_t len = std::strlen(s);
        append_pod(buf, len);
        buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(s),
                   reinterpret_cast<const uint8_t*>(s) + len);
    }

    std::vector<KvItem>     kvs_;
    std::vector<TensorItem> tensors_;
};

// Populate a realistic synthetic BPE vocabulary (256 byte tokens + common merges)
// Writes a byte-level BPE vocabulary. Returns the number of token ids ACTUALLY
// emitted, which is what the model's embedding table must have rows for.
//
// It is not always the requested count, and that was a real defect rather than a
// theoretical one. The table must cover every byte the tokenizer can produce, so it
// carries 3 specials + all 256 bytes and only THEN pads to the requested size:
// requesting 256 yields 259 ids. Callers asked for 256, then sized a 256-row
// embedding for a 259-id vocabulary, and until a shape check existed nothing
// compared the two -- a production token id of 256..258 indexed past the end of
// the table. The number is returned rather than silently clamped because clamping
// would hide the same class of mistake the next time.
inline uint32_t add_standard_bpe_vocab(GgufBuilder& b, uint32_t n_vocab = 320,
                               bool add_bos_token = true) {
    // Build GPT-2 byte->unicode table identically so every byte 0..255 is representable!
    uint16_t byte_to_cp[256];
    bool direct[256] = {};
    for (int c = 33; c <= 126; ++c) direct[c] = true;
    for (int c = 161; c <= 172; ++c) direct[c] = true;
    for (int c = 174; c <= 255; ++c) direct[c] = true;
    uint16_t extra = 256;
    for (int i = 0; i < 256; ++i) {
        byte_to_cp[i] = direct[i] ? static_cast<uint16_t>(i) : extra++;
    }
    auto encode_cp = [](uint16_t cp) -> std::string {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    };
    auto gpt2_str = [&](const char* raw) -> std::string {
        std::string out;
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw); *p; ++p) {
            out += encode_cp(byte_to_cp[*p]);
        }
        return out;
    };

    std::vector<std::string> tokens;
    std::vector<int32_t>     ttypes;
    std::vector<float>       scores;
    tokens.reserve(n_vocab);
    ttypes.reserve(n_vocab);
    scores.reserve(n_vocab);

    tokens.push_back("<unk>"); ttypes.push_back(2); scores.push_back(0.0f);
    tokens.push_back("<s>");   ttypes.push_back(3); scores.push_back(0.0f);
    tokens.push_back("</s>");  ttypes.push_back(3); scores.push_back(0.0f);

    for (int i = 0; i < 256; ++i) {
        tokens.push_back(encode_cp(byte_to_cp[i]));
        ttypes.push_back(1);
        scores.push_back(0.0f);
    }

    // Add merged BPE tokens and corresponding merge rules
    std::vector<std::string> merges;
    auto add_merge = [&](const char* left, const char* right) {
        if (tokens.size() >= n_vocab) return;
        std::string ls = gpt2_str(left);
        std::string rs = gpt2_str(right);
        tokens.push_back(ls + rs);
        ttypes.push_back(1);
        scores.push_back(0.0f);
        merges.push_back(ls + " " + rs);
    };

    add_merge("M", "o");
    add_merge("Mo", "k");
    add_merge("Mok", "s");
    add_merge("Moks", "h");
    add_merge("Moksh", "a");
    add_merge(" ", "i");
    add_merge(" i", "s");
    add_merge(" ", "f");
    add_merge(" f", "a");
    add_merge(" fa", "s");
    add_merge(" fas", "t");

    while (tokens.size() < n_vocab) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "tok_%zu", tokens.size());
        tokens.push_back(buf);
        ttypes.push_back(1);
        scores.push_back(0.0f);
    }

    b.add_kv_str("tokenizer.ggml.model", "gpt2");
    b.add_kv_str_array("tokenizer.ggml.tokens", tokens);
    b.add_kv_i32_array("tokenizer.ggml.token_type", ttypes);
    b.add_kv_f32_array("tokenizer.ggml.scores", scores);
    b.add_kv_str_array("tokenizer.ggml.merges", merges);
    b.add_kv_u32("tokenizer.ggml.bos_token_id", 1);
    b.add_kv_u32("tokenizer.ggml.eos_token_id", 2);
    b.add_kv_bool("tokenizer.ggml.add_bos_token", add_bos_token);
    return static_cast<uint32_t>(tokens.size());
}

inline void fill_deterministic_weights(std::vector<float>& buf, size_t n, uint64_t seed,
                                       float scale = 0.08f) {
    buf.resize(n);
    SplitMix64 rng(seed);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = (rng.next_f32_01() * 2.0f - 1.0f) * scale;
    }
}

// Duplicate the first half of an expert stack over the second half so experts 2k and
// 2k+1 hold identical weights. `per_expert` is the element count of one expert.
inline void twin_expert_stack(std::vector<float>& w, uint32_t n_experts, size_t per_expert) {
    if (n_experts < 2) return;
    for (uint32_t e = 0; e + 1 < n_experts; e += 2) {
        const float* src = w.data() + static_cast<size_t>(e) * per_expert;
        float*       dst = w.data() + static_cast<size_t>(e + 1) * per_expert;
        std::memcpy(dst, src, per_expert * sizeof(float));
    }
}

struct SynthModelSpec {
    const char* arch               = "qwen3moe";
    uint32_t    n_vocab            = 320;
    uint32_t    n_layers           = 3;
    uint32_t    d_model            = 256;
    uint32_t    n_heads            = 4;
    uint32_t    n_kv_heads         = 2;
    uint32_t    head_dim_override  = 0;
    uint32_t    v_head_dim         = 0;
    uint32_t    rope_dim           = 0;
    uint32_t    n_ff               = 512;
    uint32_t    n_ff_exp           = 256;
    uint32_t    n_experts          = 8;     // 0 for dense
    uint32_t    n_experts_used     = 2;
    uint32_t    n_shared_experts   = 1;
    uint32_t    n_dense_layers     = 0;
    uint32_t    gdn_stride         = 0;
    uint32_t    swa_window         = 0;
    uint32_t    irope_stride       = 0;
    // MLA fields (DeepSeek V4 / Kimi-K2)
    uint32_t    q_lora_rank        = 0;
    uint32_t    kv_lora_rank       = 0;
    uint32_t    qk_nope_head_dim   = 0;
    uint32_t    qk_rope_head_dim   = 0;
    // DeepSeek V4 / FLINT / Qwen 3.8 Flash advanced MoE & GDN fields
    uint32_t    n_expert_groups    = 0;
    uint32_t    n_group_used       = 0;
    bool        include_router_bias= false;
    bool        include_qk_norm    = false;
    bool        include_full_gdn   = false; // conv1d + alpha/beta + ssm_norm + attn_gate + shexp_gate
    // Emit the ROW-FUSED layout that llama.cpp's converter writes today instead of the
    // split names: attn_qkv_gate = [q|k|v|z] and ssm_beta_alpha = [beta|alpha], in place
    // of attn_q/k/v + attn_gate and ssm_alpha/ssm_beta. The rows are built from the SAME
    // deterministic weights the split layout uses, so a file written both ways must
    // produce identical logits -- which is the only way to prove the split is correct
    // rather than merely accepted.
    // Declare real ssm.* geometry and size the delta-rule projections with it
    // (group_count x state_size, time_step_rank x value dim) instead of reusing the
    // attention widths. OPT-IN because turning it on for every existing fixture changes
    // their bytes -- and it did: four unrelated gates (AF, G, H, J) started failing
    // because their GDN sub-cases silently began describing a different model. A
    // fixture flag that rewrites 40 gates' fixtures is not a fixture flag.
    bool        gdn_real_geometry  = false;
    bool        fused_gdn_layout   = false;
    // Emit a NextN/MTP block counted INSIDE block_count: block_count = n_layers + 1 with
    // nextn_predict_layers = 1, as unsloth / bartowski / lmstudio-community publish.
    bool        mtp_block_in_count = false;
    // Tri-state: -1 = do not write moksha.zero_centered_rmsnorm at all (the arch default
    // applies), 0 / 1 = write the override. The -1 default is load-bearing: if "absent"
    // behaved like 0, adding the override would turn the flag off on every arch that
    // needs it, and no existing fixture would notice.
    int         zc_override        = -1;
    // Real published checkpoints exist with NO pre-attention norm at all: the base of
    // mradermacher's Bitnet-SmolLM-135M GGUF declares 66,065,664 parameters, which is
    // embeddings + 6 layers of projections + SEVEN norm vectors (6 ffn_norm + 1
    // output_norm) and leaves no room for a trained attn_norm. Default true so every
    // existing fixture is byte-identical.
    bool        include_attn_norm  = true;
    // Mirrors <tokenizer.ggml.add_bos_token>. Default true, as every historical
    // checkpoint meant by omitting it.
    bool        add_bos_token      = true;
    uint32_t    n_null_experts     = 0;
    float       router_prob_thresh = 0.0f;
    float       router_top_p       = 0.0f;
    // Test-only fault injection: emit ffn_up_exps / ffn_down_exps with ne[] swapped
    // (a transposing arch). Used by Gate K10 to prove the geometry contract rejects it.
    bool        transpose_expert_tensors = false;

    // Test-only: make expert 2k and 2k+1 byte-identical (a "twin" pair). Real checkpoints
    // do not contain exact twins; this exists so resident substitution can be tested for
    // the one case where its answer is unambiguous -- if two experts ARE the same weights,
    // substituting one for the other must change nothing at all in the logits.
    bool        twin_experts       = false;

    bool        relu2_ffn          = false;
    bool        include_mtp        = false;

    // Test-only: extra tensors that are NOT part of any contract, written on top of a
    // complete, loadable model. They model the real case Gate AN exists for -- a newer
    // architecture revision, or a converter that emits a projection this engine has
    // never heard of. A file like this is not corrupt: every tensor the engine wants is
    // present and correctly shaped, so every requirement check passes and the run
    // silently computes without whatever the extra tensors carry.
    struct ExtraTensor {
        const char* name = nullptr;
        uint64_t    rows = 0;   // rows of length d_model
    };
    std::vector<ExtraTensor> extra_tensors;

    // Qwen v1's layout: ONE blk.N.attn_qkv.weight with [q | k | v] stacked on rows and a
    // single blk.N.attn_qkv.bias covering the same three bands, instead of attn_q/k/v and
    // their separate biases. The bands are built from the SAME deterministic weights the
    // split layout writes, so the two files describe the same function and a bit-exact
    // comparison between them is meaningful.
    bool        fused_qkv_layout   = false;
    // Qwen v1's attention projections carry biases. `fused_qkv_layout` writes them as ONE
    // braided blk.N.attn_qkv.bias; setting this with the split layout writes the same
    // values as three per-band vectors, so the two files still describe one function and
    // a bit-exact comparison between them is a test of the unstacking, not of a
    // difference in the fixtures.
    bool        qkv_bias           = false;

    // Qwen3-VL's text tower carries per-head QK norms; folding that into `arch` would
    // change the mapping for every existing fixture.
    bool        qwen3vl_stack      = false;

    // Test-only corruption, applied to the builder immediately before the file is
    // written. Empty for every pre-existing gate, so their fixtures are unchanged --
    // this is additive and cannot perturb a passing test.
    struct Fault {
        enum class Kind : uint8_t { DROP, RENAME, SHRINK_ROWS, RENAME_TENSOR };
        Kind        kind     = Kind::DROP;
        const char* name     = nullptr;
        const char* new_name = nullptr;   // RENAME only
        uint64_t    rows     = 0;         // SHRINK_ROWS only
    };
    std::vector<Fault> faults;
    GgmlType    weight_type        = GgmlType::Q4_K;
    GgmlType    expert_type        = GgmlType::Q4_0;
    uint64_t    file_alignment     = 4096;
};

inline bool write_synthetic_model_gguf(const char* path, const SynthModelSpec& s) {
    GgufBuilder b;
    b.add_kv_str("general.architecture", s.arch);
    // The vocabulary is authoritative for the embedding extent: see the comment on
    // add_standard_bpe_vocab. Everything downstream uses this number, not s.n_vocab.
    const uint32_t n_vocab = add_standard_bpe_vocab(b, s.n_vocab, s.add_bos_token);

    char key[128];
    auto k = [&](const char* suffix) -> const char* {
        std::snprintf(key, sizeof(key), "%s.%s", s.arch, suffix);
        return key;
    };

    const uint32_t is_mla = (s.kv_lora_rank > 0 && s.qk_nope_head_dim > 0) ? 1u : 0u;
    const uint32_t hd     = is_mla ? (s.qk_nope_head_dim + s.qk_rope_head_dim)
                                   : (s.head_dim_override ? s.head_dim_override : (s.d_model / s.n_heads));
    const uint32_t vd     = s.v_head_dim ? s.v_head_dim : hd;

    b.add_kv_u32(k("context_length"), 2048);
    b.add_kv_u32(k("embedding_length"), s.d_model);
    // An MTP block declared INSIDE block_count: the head occupies block N, so the file
    // says N + 1. Both spellings are in the wild (see arch_registry.cpp).
    b.add_kv_u32(k("block_count"), s.n_layers + (s.mtp_block_in_count ? 1u : 0u));
    if (s.mtp_block_in_count) b.add_kv_u32(k("nextn_predict_layers"), 1);
    b.add_kv_u32(k("attention.head_count"), s.n_heads);
    b.add_kv_u32(k("attention.head_count_kv"), s.n_kv_heads);
    b.add_kv_u32(k("attention.key_length"), hd);
    b.add_kv_u32(k("attention.value_length"), vd);
    b.add_kv_u32(k("feed_forward_length"), s.n_ff);
    b.add_kv_f32(k("attention.layer_norm_rms_epsilon"), 1e-5f);
    b.add_kv_f32(k("rope.freq_base"), 10000.0f);
    if (s.rope_dim > 0) b.add_kv_u32(k("rope.dimension_count"), s.rope_dim);
    if (s.swa_window > 0) b.add_kv_u32(k("attention.sliding_window"), s.swa_window);
    if (s.irope_stride > 0) b.add_kv_u32(k("no_rope_layer_step"), s.irope_stride);
    if (s.gdn_stride > 0) b.add_kv_u32("moksha.gdn_layer_stride", s.gdn_stride);
    // GDN geometry, declared the way a real converter declares it. Without it the engine
    // falls back to sizing q/k/v like attention, so a fused attn_qkv_gate file is then
    // indistinguishable from a mis-split one -- there is nothing to check the split
    // against. Emitted LAST and deliberately: this block sits after the attention key
    // block, and it is the last thing added before the tensor section.
    if (s.gdn_stride > 0 && s.include_full_gdn && s.gdn_real_geometry) {
        b.add_kv_u32(k("ssm.conv_kernel"), 4);
        b.add_kv_u32(k("ssm.state_size"), hd);
        b.add_kv_u32(k("ssm.inner_size"), static_cast<uint32_t>(s.n_heads) * vd);
        b.add_kv_u32(k("ssm.time_step_rank"), s.n_heads);
        b.add_kv_u32(k("ssm.group_count"), s.n_kv_heads);
    }
    if (s.n_dense_layers > 0) b.add_kv_u32(k("leading_dense_block_count"), s.n_dense_layers);
    if (s.relu2_ffn) b.add_kv_str("moksha.activation", "relu2");
    if (s.zc_override >= 0) {
        b.add_kv_u32("moksha.zero_centered_rmsnorm", s.zc_override ? 1u : 0u);
    }

    if (is_mla) {
        if (s.q_lora_rank > 0) b.add_kv_u32(k("attention.q_lora_rank"), s.q_lora_rank);
        b.add_kv_u32(k("attention.kv_lora_rank"), s.kv_lora_rank);
        b.add_kv_u32(k("attention.key_length_mla"), s.qk_nope_head_dim);
        b.add_kv_u32(k("attention.rope_dimension_count"), s.qk_rope_head_dim);
    }

    if (s.n_experts > 1) {
        b.add_kv_u32(k("expert_count"), s.n_experts);
        b.add_kv_u32(k("expert_used_count"), s.n_experts_used);
        b.add_kv_u32(k("expert_feed_forward_length"), s.n_ff_exp);
        if (s.n_shared_experts > 0) b.add_kv_u32(k("expert_shared_count"), s.n_shared_experts);
        if (s.n_expert_groups > 0) b.add_kv_u32(k("n_group"), s.n_expert_groups);
        if (s.n_group_used > 0) b.add_kv_u32(k("topk_group"), s.n_group_used);
        if (s.n_null_experts > 0) b.add_kv_u32("moksha.null_expert_count", s.n_null_experts);
        if (s.router_prob_thresh > 0.0f) b.add_kv_f32("moksha.router_prob_threshold", s.router_prob_thresh);
        if (s.router_top_p > 0.0f) b.add_kv_f32("moksha.router_top_p", s.router_top_p);
    }

    std::vector<float> w;
    std::vector<float> ones(s.d_model, 1.0f);
    std::vector<float> hd_ones(hd, 1.0f);
    std::vector<float> vd_ones(vd, 1.0f);

    fill_deterministic_weights(w, static_cast<size_t>(n_vocab) * s.d_model, 0x1001ULL, 0.12f);
    b.add_tensor_2d("token_embd.weight", s.d_model, n_vocab, GgmlType::Q8_0, w.data());
    b.add_tensor_1d_f32("output_norm.weight", s.d_model, ones.data());
    fill_deterministic_weights(w, static_cast<size_t>(n_vocab) * s.d_model, 0x1002ULL, 0.10f);
    b.add_tensor_2d("output.weight", s.d_model, n_vocab, s.weight_type, w.data());

    if (s.mtp_block_in_count) {
        // The MTP head as an inline block: eh_proj / enorm / hnorm on block n_layers.
        // Only the names matter here -- the point of the fixture is that a decoder layer
        // must NOT be planned for this block.
        std::vector<float> eh(static_cast<size_t>(s.d_model) * 2 * s.d_model);
        fill_deterministic_weights(eh, eh.size(), 0x7700ULL, 0.05f);
        char nname[96];
        std::snprintf(nname, sizeof(nname), "blk.%u.nextn.eh_proj.weight", s.n_layers);
        b.add_tensor_2d(nname, 2 * s.d_model, s.d_model, GgmlType::F32, eh.data());
        std::snprintf(nname, sizeof(nname), "blk.%u.nextn.enorm.weight", s.n_layers);
        b.add_tensor_1d_f32(nname, s.d_model, ones.data());
        std::snprintf(nname, sizeof(nname), "blk.%u.nextn.hnorm.weight", s.n_layers);
        b.add_tensor_1d_f32(nname, s.d_model, ones.data());
    }

    if (s.include_mtp) {
        fill_deterministic_weights(w, static_cast<size_t>(s.d_model) * s.d_model, 0x1003ULL, 0.09f);
        b.add_tensor_2d("mtp.proj.weight", s.d_model, s.d_model, s.weight_type, w.data());
        b.add_tensor_1d_f32("mtp.norm.weight", s.d_model, ones.data());
    }

    const uint32_t q_dim  = s.n_heads * hd;
    const uint32_t k_dim  = s.n_kv_heads * hd;
    const uint32_t v_dim  = s.n_kv_heads * vd;
    const uint32_t ao_dim = s.n_heads * vd;

    for (uint32_t l = 0; l < s.n_layers; ++l) {
        char tname[128];
        if (s.include_attn_norm) {
            std::snprintf(tname, sizeof(tname), "blk.%u.attn_norm.weight", l);
            b.add_tensor_1d_f32(tname, s.d_model, ones.data());
        }

        const bool layer_is_gdn = (s.gdn_stride > 0) && (((l + 1) % s.gdn_stride) != 0);

        if (is_mla) {
            if (s.q_lora_rank > 0) {
                std::vector<float> ql_ones(s.q_lora_rank, 1.0f);
                std::snprintf(tname, sizeof(tname), "blk.%u.attn_q_a.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(s.q_lora_rank) * s.d_model, 0x2010ULL + l, 0.08f);
                b.add_tensor_2d(tname, s.d_model, s.q_lora_rank, s.weight_type, w.data());

                std::snprintf(tname, sizeof(tname), "blk.%u.attn_q_a_norm.weight", l);
                b.add_tensor_1d_f32(tname, s.q_lora_rank, ql_ones.data());

                std::snprintf(tname, sizeof(tname), "blk.%u.attn_q_b.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(q_dim) * s.q_lora_rank, 0x2020ULL + l, 0.08f);
                b.add_tensor_2d(tname, s.q_lora_rank, q_dim, s.weight_type, w.data());
            } else {
                std::snprintf(tname, sizeof(tname), "blk.%u.attn_q.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(q_dim) * s.d_model, 0x2000ULL + l * 31, 0.08f);
                b.add_tensor_2d(tname, s.d_model, q_dim, s.weight_type, w.data());
            }

            const uint32_t kva_rows = s.kv_lora_rank + s.qk_rope_head_dim;
            std::vector<float> kvl_ones(s.kv_lora_rank, 1.0f);
            std::snprintf(tname, sizeof(tname), "blk.%u.attn_kv_a_mqa.weight", l);
            fill_deterministic_weights(w, static_cast<size_t>(kva_rows) * s.d_model, 0x3010ULL + l, 0.08f);
            b.add_tensor_2d(tname, s.d_model, kva_rows, s.weight_type, w.data());

            std::snprintf(tname, sizeof(tname), "blk.%u.attn_kv_a_norm.weight", l);
            b.add_tensor_1d_f32(tname, s.kv_lora_rank, kvl_ones.data());

            const uint32_t kvb_rows = s.n_kv_heads * (s.qk_nope_head_dim + vd);
            std::snprintf(tname, sizeof(tname), "blk.%u.attn_kv_b.weight", l);
            fill_deterministic_weights(w, static_cast<size_t>(kvb_rows) * s.kv_lora_rank, 0x4010ULL + l, 0.08f);
            b.add_tensor_2d(tname, s.kv_lora_rank, kvb_rows, s.weight_type, w.data());
        } else {
            if (s.include_qk_norm && !layer_is_gdn) {
                std::snprintf(tname, sizeof(tname), "blk.%u.attn_q_norm.weight", l);
                b.add_tensor_1d_f32(tname, hd, hd_ones.data());
                std::snprintf(tname, sizeof(tname), "blk.%u.attn_k_norm.weight", l);
                b.add_tensor_1d_f32(tname, hd, hd_ones.data());
            }

            // Fused linear-attention projections. Written INSTEAD of q/k/v, exactly as
            // the converter does, and stacked on rows in the documented order.
            const bool fuse_this = layer_is_gdn && s.include_full_gdn && s.fused_gdn_layout;
            // GDN widths on the declared ssm.* geometry, which is what the engine slices
            // a fused projection at (q/k = group_count x state_size, v/z = time_step_rank
            // x (inner_size / time_step_rank)). On a plain tiled fixture these equal
            // q_dim/k_dim/v_dim/ao_dim; writing the general form keeps the fixture honest
            // when the geometry is unequal.
            // Per LAYER, not per file: the same hybrid stack holds delta-rule layers
            // (group_count x state_size) and full-attention layers (n_heads x head_dim),
            // and their projection widths differ. A per-file flag emits one of them at
            // the wrong width, which the requirement check then reports as a misshapen
            // tensor on the layer that got the other treatment.
            const bool     gdn_geo   = layer_is_gdn && s.include_full_gdn && s.gdn_real_geometry;
            const uint32_t g_heads   = s.n_heads;
            // On a real-geometry GDN layer q and k are the SAME width (group_count x
            // state_size) but on an attention layer they are not (n_heads*hd vs
            // n_kv_heads*hd), so a single "qk" width is wrong for one of the two. It was:
            // every attention layer in every fixture got attn_k at the q width.
            const uint32_t g_q_rows  = gdn_geo ? (s.n_kv_heads * hd) : q_dim;
            const uint32_t g_k_rows  = gdn_geo ? (s.n_kv_heads * hd) : k_dim;
            const uint32_t g_v_rows  = gdn_geo ? (g_heads * vd) : v_dim;
            const uint32_t g_z_rows  = gdn_geo ? (g_heads * vd) : ao_dim;
            if (fuse_this) {
                const size_t rows_total = static_cast<size_t>(g_q_rows) + g_k_rows + g_v_rows + g_z_rows;
                std::vector<float> fw(rows_total * s.d_model);
                const size_t ko = static_cast<size_t>(g_q_rows);
                const size_t vo = ko + g_k_rows;
                const size_t zo = vo + g_v_rows;
                std::vector<float> h(static_cast<size_t>(s.d_model) * (rows_total > g_z_rows ? rows_total : g_z_rows));
                // Each band is the SAME deterministic weight set the split layout writes
                // for that projection, so the two files describe identical math.
                fill_deterministic_weights(h, static_cast<size_t>(g_q_rows) * s.d_model, 0x2000ULL + l * 31, 0.08f);
                std::memcpy(fw.data(), h.data(), static_cast<size_t>(g_q_rows) * s.d_model * sizeof(float));
                fill_deterministic_weights(h, static_cast<size_t>(g_k_rows) * s.d_model, 0x3000ULL + l * 31, 0.08f);
                std::memcpy(fw.data() + ko * s.d_model, h.data(), static_cast<size_t>(g_k_rows) * s.d_model * sizeof(float));
                fill_deterministic_weights(h, static_cast<size_t>(g_v_rows) * s.d_model, 0x4000ULL + l * 31, 0.08f);
                std::memcpy(fw.data() + vo * s.d_model, h.data(), static_cast<size_t>(g_v_rows) * s.d_model * sizeof(float));
                fill_deterministic_weights(h, static_cast<size_t>(g_z_rows) * s.d_model, 0x4400ULL + l, 0.08f);
                std::memcpy(fw.data() + zo * s.d_model, h.data(), static_cast<size_t>(g_z_rows) * s.d_model * sizeof(float));
                std::snprintf(tname, sizeof(tname), "blk.%u.attn_qkv_gate.weight", l);
                b.add_tensor_2d(tname, s.d_model, rows_total, s.weight_type, fw.data());
            }

            if (s.fused_qkv_layout && !layer_is_gdn) {
                // [q | k | v] on rows, one tensor. Same per-band weights as the split
                // layout below, in the same order the binder slices them back out.
                const size_t rows_total = static_cast<size_t>(q_dim) + k_dim + v_dim;
                std::vector<float> fw(rows_total * s.d_model);
                std::vector<float> hb(static_cast<size_t>(q_dim) * s.d_model);
                fill_deterministic_weights(hb, static_cast<size_t>(q_dim) * s.d_model, 0x2000ULL + l * 31, 0.08f);
                std::memcpy(fw.data(), hb.data(), hb.size() * sizeof(float));
                fill_deterministic_weights(hb, static_cast<size_t>(k_dim) * s.d_model, 0x3000ULL + l * 31, 0.08f);
                std::memcpy(fw.data() + static_cast<size_t>(q_dim) * s.d_model, hb.data(), hb.size() * sizeof(float));
                fill_deterministic_weights(hb, static_cast<size_t>(v_dim) * s.d_model, 0x4000ULL + l * 31, 0.08f);
                std::memcpy(fw.data() + static_cast<size_t>(q_dim + k_dim) * s.d_model, hb.data(), hb.size() * sizeof(float));
                std::snprintf(tname, sizeof(tname), "blk.%u.attn_qkv.weight", l);
                b.add_tensor_2d(tname, s.d_model, rows_total, s.weight_type, fw.data());

                if (s.qkv_bias) {
                std::vector<float> qkv_bias(rows_total);
                {
                    std::vector<float> bq(q_dim), bk(k_dim), bv(v_dim);
                    fill_deterministic_weights(bq, q_dim, 0x2100ULL + l, 0.10f);
                    fill_deterministic_weights(bk, k_dim, 0x3100ULL + l, 0.10f);
                    fill_deterministic_weights(bv, v_dim, 0x4100ULL + l, 0.10f);
                    std::memcpy(qkv_bias.data(), bq.data(), bq.size() * sizeof(float));
                    std::memcpy(qkv_bias.data() + q_dim, bk.data(), bk.size() * sizeof(float));
                    std::memcpy(qkv_bias.data() + q_dim + k_dim, bv.data(), bv.size() * sizeof(float));
                }
                std::snprintf(tname, sizeof(tname), "blk.%u.attn_qkv.bias", l);
                b.add_tensor_1d_f32(tname, rows_total, qkv_bias.data());
                }
                // The per-band biases the split layout writes would make this file say
                // two different things about the same projection, so they are replaced
                // by the braided vector above, exactly as a Qwen1 converter emits.
            }

            if (!fuse_this && !(s.fused_qkv_layout && !layer_is_gdn)) {
                // On a GDN layer the engine slices q/k/v in GDN geometry (group_count x
                // state_size and time_step_rank x value dim), because the delta rule
                // wants its own head split -- NOT the attention head count. Emitting the
                // attention widths here described a different model from the fused
                // fixture, which is what made a bit-exact comparison fail. The fused
                // bands use the same widths, so both layouts now say the same thing.
                std::snprintf(tname, sizeof(tname), "blk.%u.attn_q.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(g_q_rows) * s.d_model, 0x2000ULL + l * 31, 0.08f);
                b.add_tensor_2d(tname, s.d_model, g_q_rows, s.weight_type, w.data());

                std::snprintf(tname, sizeof(tname), "blk.%u.attn_k.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(g_k_rows) * s.d_model, 0x3000ULL + l * 31, 0.08f);
                b.add_tensor_2d(tname, s.d_model, g_k_rows, s.weight_type, w.data());

                std::snprintf(tname, sizeof(tname), "blk.%u.attn_v.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(g_v_rows) * s.d_model, 0x4000ULL + l * 31, 0.08f);
                b.add_tensor_2d(tname, s.d_model, g_v_rows, s.weight_type, w.data());

                if (s.qkv_bias && !layer_is_gdn) {
                    // Same values the fused layout braids into one vector, so a file in
                    // either layout describes the same model.
                    std::vector<float> bq(q_dim), bk(k_dim), bv(v_dim);
                    fill_deterministic_weights(bq, q_dim, 0x2100ULL + l, 0.10f);
                    fill_deterministic_weights(bk, k_dim, 0x3100ULL + l, 0.10f);
                    fill_deterministic_weights(bv, v_dim, 0x4100ULL + l, 0.10f);
                    std::snprintf(tname, sizeof(tname), "blk.%u.attn_q.bias", l);
                    b.add_tensor_1d_f32(tname, q_dim, bq.data());
                    std::snprintf(tname, sizeof(tname), "blk.%u.attn_k.bias", l);
                    b.add_tensor_1d_f32(tname, k_dim, bk.data());
                    std::snprintf(tname, sizeof(tname), "blk.%u.attn_v.bias", l);
                    b.add_tensor_1d_f32(tname, v_dim, bv.data());
                }
            }

            if (layer_is_gdn && s.include_full_gdn) {
                const uint32_t conv_ch = q_dim + k_dim + v_dim;
                std::snprintf(tname, sizeof(tname), "blk.%u.ssm_conv1d.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(conv_ch) * 4, 0x4200ULL + l, 0.25f);
                b.add_tensor_2d(tname, 4, conv_ch, GgmlType::F32, w.data());

                std::snprintf(tname, sizeof(tname), "blk.%u.ssm_conv1d.bias", l);
                fill_deterministic_weights(w, conv_ch, 0x4210ULL + l, 0.05f);
                b.add_tensor_1d_f32(tname, conv_ch, w.data());

                if (fuse_this) {
                    // [beta | alpha] stacked on rows; same two weight sets as below.
                    // 2 x VALUE heads, not 2 x key heads: alpha and beta are per
                    // value head (time_step_rank), which is the count the forward pass
                    // reads. Writing 2 x n_kv made each half too short and the GEMV
                    // read past the half into its neighbour's rows.
                    const size_t hh = s.gdn_real_geometry ? s.n_heads : s.n_kv_heads;
                    std::vector<float> ba(2 * hh * s.d_model);
                    std::vector<float> hb(static_cast<size_t>(hh) * s.d_model);
                    fill_deterministic_weights(hb, static_cast<size_t>(hh) * s.d_model, 0x4310ULL + l, 0.1f);
                    std::memcpy(ba.data(), hb.data(), hb.size() * sizeof(float));
                    fill_deterministic_weights(hb, static_cast<size_t>(hh) * s.d_model, 0x4300ULL + l, 0.1f);
                    std::memcpy(ba.data() + hh * s.d_model, hb.data(), hb.size() * sizeof(float));
                    std::snprintf(tname, sizeof(tname), "blk.%u.ssm_beta_alpha.weight", l);
                    b.add_tensor_2d(tname, s.d_model, 2 * hh, GgmlType::F32, ba.data());
                } else {
                    // One row per VALUE head, matching the fused tensor's halves and the
                    // count the forward pass reads (ssm_heads). At 2 x n_kv the tensor was
                    // half the width the GDN step consumes.
                    const size_t ba_rows = s.gdn_real_geometry ? s.n_heads : s.n_kv_heads;
                    std::snprintf(tname, sizeof(tname), "blk.%u.ssm_alpha.weight", l);
                    fill_deterministic_weights(w, ba_rows * s.d_model, 0x4300ULL + l, 0.1f);
                    b.add_tensor_2d(tname, s.d_model, ba_rows, GgmlType::F32, w.data());

                    std::snprintf(tname, sizeof(tname), "blk.%u.ssm_beta.weight", l);
                    fill_deterministic_weights(w, ba_rows * s.d_model, 0x4310ULL + l, 0.1f);
                    b.add_tensor_2d(tname, s.d_model, ba_rows, GgmlType::F32, w.data());
                }

                std::vector<float> a_log(s.n_kv_heads, -1.5f);
                std::vector<float> dt_b(s.n_kv_heads, 0.2f);
                std::snprintf(tname, sizeof(tname), "blk.%u.ssm_a", l);
                b.add_tensor_1d_f32(tname, s.n_kv_heads, a_log.data());
                std::snprintf(tname, sizeof(tname), "blk.%u.ssm_dt_bias", l);
                b.add_tensor_1d_f32(tname, s.n_kv_heads, dt_b.data());

                std::snprintf(tname, sizeof(tname), "blk.%u.ssm_norm.weight", l);
                b.add_tensor_1d_f32(tname, vd, vd_ones.data());

                if (!fuse_this) {
                    // Emitted at the width the ENGINE slices z at (g_zdim), and the fused
                    // fixture's z band uses the same width, so the two layouts describe
                    // the same computation. A real converter writes ao_dim here -- see
                    // the note on fused_gdn_layout; a fixture that claimed a gate width
                    // the forward pass never reads would not be comparable at all.
                    std::snprintf(tname, sizeof(tname), "blk.%u.attn_gate.weight", l);
                    fill_deterministic_weights(w, static_cast<size_t>(g_z_rows) * s.d_model, 0x4400ULL + l, 0.08f);
                    b.add_tensor_2d(tname, s.d_model, g_z_rows, s.weight_type, w.data());
                }
            }
        }

        std::snprintf(tname, sizeof(tname), "blk.%u.attn_output.weight", l);
        fill_deterministic_weights(w, static_cast<size_t>(s.d_model) * ao_dim, 0x5000ULL + l * 31, 0.08f);
        b.add_tensor_2d(tname, ao_dim, s.d_model, s.weight_type, w.data());

        std::snprintf(tname, sizeof(tname), "blk.%u.ffn_norm.weight", l);
        b.add_tensor_1d_f32(tname, s.d_model, ones.data());

        const bool layer_is_moe = (s.n_experts > 1) && (l >= s.n_dense_layers);

        if (layer_is_moe) {
            const uint32_t n_router_rows = s.n_experts + s.n_null_experts;
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_inp.weight", l);
            fill_deterministic_weights(w, static_cast<size_t>(n_router_rows) * s.d_model, 0x6000ULL + l * 31, 0.25f);
            // Bias null experts slightly positive when testing FLINT null-expert skipping!
            if (s.n_null_experts > 0) {
                for (uint32_t ne = 0; ne < s.n_null_experts; ++ne) {
                    const size_t r = s.n_experts + ne;
                    for (uint32_t c = 0; c < s.d_model; ++c) w[r * s.d_model + c] *= 2.5f;
                }
            }
            b.add_tensor_2d(tname, s.d_model, n_router_rows, GgmlType::F32, w.data());

            if (s.include_router_bias) {
                std::snprintf(tname, sizeof(tname), "blk.%u.exp_probs_b.bias", l);
                fill_deterministic_weights(w, s.n_experts, 0x6050ULL + l, 0.15f);
                b.add_tensor_1d_f32(tname, s.n_experts, w.data());
            }

            if (s.n_shared_experts > 0) {
                if (!s.relu2_ffn) {
                    std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_shexp.weight", l);
                    fill_deterministic_weights(w, static_cast<size_t>(s.n_ff) * s.d_model, 0x6100ULL + l, 0.06f);
                    b.add_tensor_2d(tname, s.d_model, s.n_ff, s.weight_type, w.data());
                }
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up_shexp.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(s.n_ff) * s.d_model, 0x6200ULL + l, 0.06f);
                b.add_tensor_2d(tname, s.d_model, s.n_ff, s.weight_type, w.data());

                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_down_shexp.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(s.d_model) * s.n_ff, 0x6300ULL + l, 0.06f);
                b.add_tensor_2d(tname, s.n_ff, s.d_model, s.weight_type, w.data());

                if (s.include_full_gdn) {
                    std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_inp_shexp.weight", l);
                    fill_deterministic_weights(w, s.d_model, 0x6350ULL + l, 0.12f);
                    b.add_tensor_2d(tname, s.d_model, 1, GgmlType::F32, w.data());
                }
            }

            if (!s.relu2_ffn) {
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_exps.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(s.n_experts) * s.n_ff_exp * s.d_model, 0x7000ULL + l, 0.08f);
                if (s.twin_experts) twin_expert_stack(w, s.n_experts, static_cast<size_t>(s.n_ff_exp) * s.d_model);
                b.add_tensor_3d_experts(tname, s.d_model, s.n_ff_exp, s.n_experts, s.expert_type, w.data());
            }
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up_exps.weight", l);
            fill_deterministic_weights(w, static_cast<size_t>(s.n_experts) * s.n_ff_exp * s.d_model, 0x8000ULL + l, 0.08f);
            if (s.twin_experts) twin_expert_stack(w, s.n_experts, static_cast<size_t>(s.n_ff_exp) * s.d_model);
            b.add_tensor_3d_experts(tname,
                                    s.transpose_expert_tensors ? s.n_ff_exp : s.d_model,
                                    s.transpose_expert_tensors ? s.d_model : s.n_ff_exp,
                                    s.n_experts, s.expert_type, w.data());

            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_down_exps.weight", l);
            fill_deterministic_weights(w, static_cast<size_t>(s.n_experts) * s.d_model * s.n_ff_exp, 0x9000ULL + l, 0.08f);
            if (s.twin_experts) twin_expert_stack(w, s.n_experts, static_cast<size_t>(s.d_model) * s.n_ff_exp);
            b.add_tensor_3d_experts(tname,
                                    s.transpose_expert_tensors ? s.d_model : s.n_ff_exp,
                                    s.transpose_expert_tensors ? s.n_ff_exp : s.d_model,
                                    s.n_experts, s.expert_type, w.data());
        } else {
            if (!s.relu2_ffn) {
                std::snprintf(tname, sizeof(tname), "blk.%u.ffn_gate.weight", l);
                fill_deterministic_weights(w, static_cast<size_t>(s.n_ff) * s.d_model, 0x7100ULL + l, 0.08f);
                b.add_tensor_2d(tname, s.d_model, s.n_ff, s.weight_type, w.data());
            }
            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_up.weight", l);
            fill_deterministic_weights(w, static_cast<size_t>(s.n_ff) * s.d_model, 0x8100ULL + l, 0.08f);
            if (s.relu2_ffn && s.n_ff >= 512) {
                for (size_t r = 0; r < 256; ++r) {
                    for (size_t c = 0; c < s.d_model; ++c) w[r * s.d_model + c] = -0.25f;
                }
            }
            b.add_tensor_2d(tname, s.d_model, s.n_ff, s.weight_type, w.data());

            std::snprintf(tname, sizeof(tname), "blk.%u.ffn_down.weight", l);
            fill_deterministic_weights(w, static_cast<size_t>(s.d_model) * s.n_ff, 0x9100ULL + l, 0.08f);
            b.add_tensor_2d(tname, s.n_ff, s.d_model, s.weight_type, w.data());
        }
    }

    for (const auto& x : s.extra_tensors) {
        if (!x.name || x.rows == 0) continue;
        std::vector<float> xw(static_cast<size_t>(x.rows) * s.d_model);
        fill_deterministic_weights(xw, xw.size(), 0x7F00ULL, 0.05f);
        b.add_tensor_2d(x.name, s.d_model, x.rows, GgmlType::F32, xw.data());
    }

    using FaultKind = SynthModelSpec::Fault::Kind;
    for (const auto& f : s.faults) {
        bool ok = false;
        switch (f.kind) {
            case FaultKind::DROP:        ok = b.drop_tensor(f.name); break;
            case FaultKind::RENAME:      ok = b.rename_tensor(f.name, f.new_name); break;
            case FaultKind::SHRINK_ROWS: ok = b.set_tensor_rows(f.name, f.rows); break;
            // RENAME is a bound name moved away from the binder; RENAME_TENSOR is the
            // same operation used to model a CONVERTER rename -- a tensor that the file
            // has and the engine never asks about. They are the same mutation; the two
            // names exist so a gate can say which failure it is testing.
            case FaultKind::RENAME_TENSOR: ok = b.rename_tensor(f.name, f.new_name); break;
        }
        // A fault naming a tensor the fixture does not contain would make the gate
        // test nothing while reporting a pass. Refuse to write instead.
        if (!ok) return false;
    }

    return b.write_to_file(path, s.file_alignment ? s.file_alignment : 4096);
}

} // namespace moksha::test

#endif // MOKSHA_TESTS_SYNTHETIC_GGUF_H
