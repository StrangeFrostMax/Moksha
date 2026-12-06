#include "src/vm/bytecode.h"

#include <new>
#include "src/pal/pal.h"
#include <cstdio>
#include <cstring>

namespace moksha {

namespace {

bool str_ends_with(const char* s, const char* suffix) noexcept {
    if (!s || !suffix) return false;
    const size_t ls = std::strlen(s);
    const size_t lf = std::strlen(suffix);
    return (ls >= lf) && (std::memcmp(s + (ls - lf), suffix, lf) == 0);
}

// Append one tolerated-declaration line to a bounded, caller-owned buffer.
// Bounded because the buffer lives in MokshaEngine and open() must not allocate;
// silently truncated rather than overflowing. Each line names the LAYER, because a
// 40-layer model can tolerate this on some layers and not others and "the model
// has no decay projections" would be the wrong summary of that.
void warn_layer(char* buf, size_t cap, uint32_t layer, const char* what) noexcept {
    if (!buf || cap == 0) return;
    const size_t used = std::strlen(buf);
    if (used + 1 >= cap) return;
    std::snprintf(buf + used, cap - used, "layer %u: %s\n", layer, what);
}

} // namespace

bool bind_streamed_tensor_meta(const GgufReader& gguf, const ModelHParams& hp,
                               const char* name, TensorBinding* out) noexcept {
    const GgufTensorInfo* ti = gguf.find_tensor(name);
    if (!ti || ti->byte_size == 0) return false;

    out->ptr           = nullptr;
    out->type          = ti->type;
    out->cols          = static_cast<uint32_t>(ti->ne[0]);
    out->rows          = static_cast<uint32_t>((ti->n_dims >= 2) ? ti->ne[1] : 1);
    out->hadamard_fwd  = hp.hadamard.enabled && gguf.str_array_contains(hp.hadamard.weight_names_kv, name);
    out->gdn_v_grouped = out->hadamard_fwd && hp.hadamard.gdn_v_grouped && str_ends_with(name, "ssm_out.weight");
    return true;
}

// R1: when `defer_copy` is non-null, a tensor that would be COPIED into the arena is
// instead left unbound and recorded in `*defer_copy`. The caller decides later
// whether it can be served row-by-row; this function only reports the opportunity,
// so a caller that declines leaves behaviour byte-identical.
bool bind_resident_tensor(const GgufReader& gguf, const ModelHParams& hp, const char* name,
                          StaticArena& arena, TensorBinding* out,
                          const char* defer_name = nullptr,
                          TensorBinding* defer_copy = nullptr) noexcept {
    const GgufTensorInfo* ti = gguf.find_tensor(name);
    if (!ti || ti->byte_size == 0) return false;

    out->type          = ti->type;
    out->cols          = static_cast<uint32_t>(ti->ne[0]);
    out->rows          = static_cast<uint32_t>((ti->n_dims >= 2) ? ti->ne[1] : 1);
    out->hadamard_fwd  = hp.hadamard.enabled && gguf.str_array_contains(hp.hadamard.weight_names_kv, name);
    out->gdn_v_grouped = out->hadamard_fwd && hp.hadamard.gdn_v_grouped && str_ends_with(name, "ssm_out.weight");

    if (gguf.file().mapped_base != nullptr) {
        out->ptr = static_cast<const uint8_t*>(gguf.file().mapped_base) + ti->abs_offset;
        return true;
    }

    // A copy is about to be made. If the caller named this tensor as one it may be
    // able to stream, hand back the metadata and let it decide. `abs_offset` is
    // recorded in cols/rows' place? No -- the caller re-reads it from the index.
    if (defer_name != nullptr && defer_copy != nullptr && std::strcmp(name, defer_name) == 0) {
        *defer_copy = *out;
        out->ptr = nullptr;
        return true;
    }

    void* buf = arena.alloc(static_cast<size_t>(ti->byte_size), kCacheLine);
    if (!buf) return false;
    if (!gguf.read_tensor_bytes(ti, buf)) return false;
    out->ptr = buf;
    return true;
}

// Take `n_rows` rows starting at `first_row` out of an already-bound tensor, as a view.
//
// No copy, no dequantisation, no arena: GGUF stores a 2-D tensor as
// [ne[1]] contiguous rows of ggml_row_bytes(ne[0]) each, so a row range is a byte range
// and a fused tensor's halves are two views of one buffer. That property is why the
// fused layouts cost nothing at load time -- only bookkeeping.
//
// Guards, in order of what actually goes wrong:
//   - out of range: the split point came from a wrong derivation, refuse rather than
//     read past the tensor into the next one (which is resident and valid-owned memory,
//     so an over-read would NOT fault -- it would quietly compute from another tensor).
//   - type mismatch: the fused tensor is quantised as one block row, so both halves
//     share one type. A caller expecting a different type means the layout is not what
//     we think it is.
// Returns false and leaves `out` untouched when the range is not satisfiable.
bool split_rows(const TensorBinding& src, uint32_t first_row, uint32_t n_rows,
                TensorBinding* out) noexcept {
    if (out == nullptr) return false;
    if (src.ptr == nullptr) return false;
    if (n_rows == 0) return false;
    if (first_row >= src.rows) return false;
    if (n_rows > src.rows - first_row) return false;

    TensorBinding v         = src;
    const size_t   row_bytes = ggml_row_bytes(src.type, src.cols);
    if (row_bytes == 0) return false;
    v.ptr  = static_cast<const uint8_t*>(src.ptr) + static_cast<size_t>(first_row) * row_bytes;
    v.rows = n_rows;
    // A row-range view is a plain matrix: the per-tensor Hadamard/permutation metadata
    // belongs to the whole fused tensor, not to one half, and applying it twice (once on
    // each half) is not the transform the checkpoint describes.
    v.hadamard_fwd  = false;
    v.gdn_v_grouped = false;
    *out = v;
    return true;
}

namespace {

const float* bind_vec_f32(const GgufReader& gguf, const ModelHParams& hp, const KernelTable& kernels,
                          const char* name, uint32_t expected_elems, StaticArena& arena) noexcept {
    const GgufTensorInfo* ti = gguf.find_tensor(name);
    if (!ti || ti->byte_size == 0) return nullptr;
    const uint64_t total_elems = ti->ne[0] * ((ti->n_dims >= 2) ? ti->ne[1] : 1ULL);
    if (expected_elems > 0 && total_elems < expected_elems) return nullptr;

    TensorBinding tb;
    if (!bind_resident_tensor(gguf, hp, name, arena, &tb)) return nullptr;
    if (tb.type == GgmlType::F32) {
        return static_cast<const float*>(tb.ptr);
    }
    float* dst = arena.alloc_array<float>(static_cast<size_t>(total_elems));
    if (!dst) return nullptr;
    if (tb.rows <= 1) {
        kernels.dequant_row(tb.type, tb.ptr, dst, static_cast<size_t>(total_elems));
    } else {
        const size_t rb = ggml_row_bytes(tb.type, tb.cols);
        for (uint32_t r = 0; r < tb.rows; ++r) {
            kernels.dequant_row(tb.type, static_cast<const uint8_t*>(tb.ptr) + r * rb,
                                dst + static_cast<size_t>(r) * tb.cols, tb.cols);
        }
    }
    return dst;
}

// Qwen v1's one bias vector for [q | k | v]. The forward pass adds a bias to each of
// the three projections separately, so the bands are unstacked into separate F32 copies
// at load time rather than teaching three loops about a braided layout. F32 because a
// bias is a vector: there is nothing to quantise and the arena cost is one d_model.
//
// `total` is the whole vector as the file declares it; each band must fit inside it or
// this refuses (returns false) rather than reading a neighbour's values.
bool split_bias3(const float* src, uint32_t total, uint32_t nq, uint32_t nk, uint32_t nv,
                 StaticArena& arena, const float** out_q, const float** out_k,
                 const float** out_v) noexcept {
    if (src == nullptr || nq == 0 || nk == 0 || nv == 0) return false;
    if (static_cast<uint64_t>(nq) + nk + nv > total) return false;
    float* q = arena.alloc_array<float>(nq);
    float* k = arena.alloc_array<float>(nk);
    float* v = arena.alloc_array<float>(nv);
    if (!q || !k || !v) return false;
    std::memcpy(q, src, sizeof(float) * nq);
    std::memcpy(k, src + nq, sizeof(float) * nk);
    std::memcpy(v, src + nq + nk, sizeof(float) * nv);
    *out_q = q;
    *out_k = k;
    *out_v = v;
    return true;
}

bool compile_single_layer(uint32_t l, bool force_full_attn, bool stream_dense_ffn,
                          const GgufReader& gguf, const ModelHParams& hp,
                          const KernelTable& kernels, moksha_ard_mode_t ard_mode,
                          StaticArena& arena, LayerBindings* out_lb,
                          char* err_buf, size_t err_cap,
                          char* warn_buf, size_t warn_cap) noexcept {
    LayerBindings& lb = *out_lb;
    lb                = LayerBindings{};
    lb.layer_idx      = l;
    lb.is_gdn         = (!force_full_attn) && hp.layer_is_gdn(l);
    // Falcon-H1: this layer is BOTH a full-attention layer and a Mamba-2 layer. is_gdn stays
    // false on purpose -- the delta-rule kernels implement different math and must not be
    // selected here.
    lb.has_mamba2     = (!force_full_attn) && hp.layer_is_mamba2(l);
    lb.is_mla         = (!force_full_attn) && hp.layer_is_mla(l);
    lb.use_rope       = force_full_attn ? true : ((l < hp.n_layers) ? hp.layers[l].use_rope : true);

    char name[128];
    std::snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
    lb.attn_norm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.d_model, arena);
    if (!lb.attn_norm_f32) {
        // ---------------------------------------------------------------------
        // Reconstructable pre-attention norm (Bitnet-SmolLM-135M and friends).
        //
        // This was a hard refusal until a published checkpoint proved it wrong. The
        // evidence that the absent gain is reconstructable, rather than lost:
        //
        //  * ighoshsubho/Bitnet-SmolLM-135M declares 66,065,664 parameters, which is
        //    EXACTLY embeddings (49152x768, tied) + 6 layers of {q,k,v,o at 768^2 and
        //    gate,up,down at 768x1024} + SEVEN 768-wide norm vectors. Seven, not
        //    thirteen: those seven are the six ffn_norm plus output_norm. A
        //    pre-attention gain was never trained, so there is no value to restore.
        //  * Measured in the published Q3_K_M: ffn_norm sits at mean 1.0006, std 0.0075
        //    -- four hundredths of drift from its 1.0 initialisation. output_norm, which
        //    does real work, is at 1.24. The layer gains never meaningfully moved.
        //
        // So 1.0 IS the value, not a stand-in for a missing one. RMSNorm with a constant
        // unit gain is exactly x/rms(x)*1, which the kernel evaluates natively -- no
        // separate code path and no numerical special case.
        //
        // Not silent: the substitution is reported through the same warning channel as
        // the tolerated GDN fallbacks above, because "this file omits a gain that some
        // checkpoints do train" is something a caller deserves to know.
        float* unit = arena.alloc_array<float>(hp.d_model);
        if (!unit) {
            if (err_buf && err_cap) {
                std::snprintf(err_buf, err_cap, "Out of arena allocating a unit norm for %s", name);
            }
            return false;
        }
        for (uint32_t i = 0; i < hp.d_model; ++i) unit[i] = 1.0f;
        lb.attn_norm_f32 = unit;
        warn_layer(warn_buf, warn_cap, l,
                   "no attn_norm.weight; pre-attention gain reconstructed as 1.0 "
                   "(the file's declared parameter count leaves no room for a trained one)");
    }

    std::snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
    lb.q_norm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.head_dim, arena);
    std::snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
    lb.k_norm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.head_dim, arena);

    if (lb.is_mla) {
        if (hp.q_lora_rank > 0) {
            std::snprintf(name, sizeof(name), "blk.%u.attn_q_a.weight", l);
            if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wq_a)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
            std::snprintf(name, sizeof(name), "blk.%u.attn_q_a_norm.weight", l);
            lb.q_a_norm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.q_lora_rank, arena);

            std::snprintf(name, sizeof(name), "blk.%u.attn_q_b.weight", l);
            if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wq_b)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
        } else {
            std::snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
            if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wq)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
        }

        std::snprintf(name, sizeof(name), "blk.%u.attn_kv_a_mqa.weight", l);
        if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wkv_a_mqa)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }
        std::snprintf(name, sizeof(name), "blk.%u.attn_kv_a_norm.weight", l);
        lb.kv_a_norm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.kv_lora_rank, arena);

        std::snprintf(name, sizeof(name), "blk.%u.attn_kv_b.weight", l);
        if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wkv_b)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }

        std::snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
        if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wo)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }
    } else {
        std::snprintf(name, sizeof(name), "blk.%u.ssm_in.weight", l);
        bool has_fused_ssm = lb.is_gdn && bind_resident_tensor(gguf, hp, name, arena, &lb.ssm_in);

        // Qwen3-Next spelling: attn_qkvz is [q | k | v | z] in one tensor. Bound
        // straight into ssm_in, because the fused-projection path already slices
        // q/k/v/z out of it -- the gate is not separate here and must NOT be looked up.
        if (!has_fused_ssm && lb.is_gdn) {
            std::snprintf(name, sizeof(name), "blk.%u.attn_qkvz.weight", l);
            if (bind_resident_tensor(gguf, hp, name, arena, &lb.ssm_in)) {
                has_fused_ssm         = true;
                lb.ssm_in_has_z_inside = true;
            }
        }

        // Fused [q | k | v] with the gate SEPARATE: Qwen v1 on an attention layer, and
        // any GDN file that keeps its z-gate in attn_gate. The three q/k/v bands are
        // sliced off here rather than being handed to the forward pass whole, because a
        // whole fused tensor stored in `ssm_in` would be read as Qwen3-Next's qkvz and
        // its trailing rows taken for a gate that does not exist in this file.
        TensorBinding qkv_fused;
        bool           qkv_fused_ok = false;
        if (!has_fused_ssm && lb.is_gdn) {
            std::snprintf(name, sizeof(name), "blk.%u.attn_qkv.weight", l);
            if (bind_resident_tensor(gguf, hp, name, arena, &qkv_fused)) {
                qkv_fused_ok           = true;
                has_fused_ssm          = true;
                lb.ssm_in_is_qkv_only  = true;
            }
        }

        // qwen35 / qwen35moe spelling: attn_qkv_gate is [attn_qkv | attn_gate] stacked
        // on rows. Two views of one buffer; the split point was derived and validated
        // in parse_model_hparams (hp.gdn_fused_qkv_split()), so a 0 here means the
        // geometry did not confirm the split and the split names must be used instead.
        if (!has_fused_ssm && lb.is_gdn && hp.gdn_fused_qkv_rows > 0) {
            const uint32_t split = hp.gdn_fused_qkv_split();
            TensorBinding  fused;
            std::snprintf(name, sizeof(name), "blk.%u.attn_qkv_gate.weight", l);
            if (split > 0 && bind_resident_tensor(gguf, hp, name, arena, &fused)) {
                // The gate half must be exactly the v-side width, or the row range
                // covers the wrong heads. split_rows() re-checks bounds; this check is
                // the semantic one.
                const uint32_t z_rows = hp.gdn_n_v_heads() * hp.gdn_v_head_dim();
                if (fused.rows == split + z_rows &&
                    split_rows(fused, 0, split, &lb.ssm_in) &&
                    split_rows(fused, split, z_rows, &lb.attn_gate)) {
                    has_fused_ssm         = true;
                    lb.ssm_in_is_qkv_only = true; // q/k/v only; z came from the gate view
                } else {
                    warn_layer(warn_buf, warn_cap, l,
                               "attn_qkv_gate.weight has unexpected row count; using split names");
                }
            }
        }

        // A fused [q|k|v] whose gate is a SEPARATE tensor. The gate is bound later (in
        // the GDN block below, from attn_gate/ssm_z), so slicing is unconditional here:
        // the widths come from the same GDN geometry the forward pass reads, and the
        // alternative -- leaving the fused tensor in ssm_in -- is the reading that would
        // silently treat q/k/v rows as a gate. If the geometry does not confirm the
        // split, fall back to the whole-tensor reading, which is the previous behaviour.
        if (qkv_fused_ok) {
            const uint32_t nq   = lb.is_gdn ? (hp.ssm_dt_rank > 0 ? hp.gdn_n_k_heads() * hp.gdn_k_head_dim()
                                                                  : hp.n_heads * hp.head_dim)
                                            : hp.n_heads * hp.head_dim;
            const uint32_t nk   = lb.is_gdn ? (hp.ssm_dt_rank > 0 ? hp.gdn_n_k_heads() * hp.gdn_k_head_dim()
                                                                  : hp.n_kv_heads * hp.head_dim)
                                            : hp.n_kv_heads * hp.head_dim;
            const uint32_t nv   = lb.is_gdn ? (hp.ssm_dt_rank > 0 ? hp.gdn_n_v_heads() * hp.gdn_v_head_dim()
                                                                  : hp.n_kv_heads * hp.eff_v_head_dim())
                                            : hp.n_kv_heads * hp.eff_v_head_dim();
            const uint32_t base = nq + nk + nv;
            if (qkv_fused.rows == base || (lb.is_gdn && qkv_fused.rows > base)) {
                // >base on a GDN layer means the tail is z (qkvz written as attn_qkv);
                // ==base means the gate is separate or absent. Either way q/k/v are the
                // first `base` rows and the tail is not ours to guess at here.
                if (split_rows(qkv_fused, 0, nq, &lb.ssm_in)) {
                    // leave the tail to the z logic below, which reads ssm_in's rows.
                }
            }
            if (!lb.ssm_in.ptr) lb.ssm_in = qkv_fused;
        }

        if (!has_fused_ssm) {
            // Qwen v1 (`arch = qwen`) has ONE attention projection, [q | k | v] stacked
            // on rows, and one matching bias vector. Nothing else in the engine knows
            // that layout, so it is unstacked HERE, at load: three row views of one
            // buffer and three F32 bias bands. The forward pass then runs unchanged.
            //
            // Tried only when the split names are absent, so a file that has both keeps
            // using attn_q/k/v and the fused tensor is reported as unread by the audit
            // rather than silently preferred.
            bool bound_qkv = false;
            if (!lb.is_gdn) {
                char fused_name[96];
                std::snprintf(fused_name, sizeof(fused_name), "blk.%u.attn_qkv.weight", l);
                TensorBinding fused;
                if (bind_resident_tensor(gguf, hp, fused_name, arena, &fused) && fused.rows > 0) {
                    const uint32_t nq = hp.n_heads * hp.head_dim;
                    const uint32_t nk = hp.n_kv_heads * hp.head_dim;
                    const uint32_t nv = hp.n_kv_heads * hp.eff_v_head_dim();
                    bound_qkv = (fused.rows == nq + nk + nv) &&
                                split_rows(fused, 0, nq, &lb.wq) &&
                                split_rows(fused, nq, nk, &lb.wk) &&
                                split_rows(fused, nq + nk, nv, &lb.wv);
                    if (!bound_qkv) {
                        // Shape disagreement is not a layout variant: it means the file's
                        // fused projection is not [q|k|v] at this model's geometry, and
                        // slicing it at a derived split would compute from another
                        // tensor's rows. Say so and stop.
                        if (err_buf && err_cap) {
                            std::snprintf(err_buf, err_cap,
                                          "%s has %u rows; [q|k|v] at the declared geometry "
                                          "is %u", fused_name, fused.rows, nq + nk + nv);
                        }
                        return false;
                    }
                    lb.wq_is_fused_qkv = true;
                }
            }
            if (!bound_qkv) {
                std::snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
                if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wq)) {
                    if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                    return false;
                }
                if (!lb.is_gdn && (lb.wq.rows == 2 * hp.n_heads * hp.head_dim)) {
                    lb.wq_has_interleaved_gate = true;
                }
                std::snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
                if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wk)) {
                    if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                    return false;
                }
                std::snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
                if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wv)) {
                    if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                    return false;
                }
            }

            if (lb.wq_is_fused_qkv) {
                // ONE bias for the three bands, in the same order the rows are stacked.
                std::snprintf(name, sizeof(name), "blk.%u.attn_qkv.bias", l);
                const float* qkv_bias = bind_vec_f32(gguf, hp, kernels, name, 0, arena);
                if (qkv_bias) {
                    const uint32_t nq = hp.n_heads * hp.head_dim;
                    const uint32_t nk = hp.n_kv_heads * hp.head_dim;
                    const uint32_t nv = hp.n_kv_heads * hp.eff_v_head_dim();
                    const GgufTensorInfo* bi = gguf.find_tensor(name);
                    const uint32_t total = (bi && bi->ne[0] > 0) ? static_cast<uint32_t>(bi->ne[0]) : 0;
                    (void)split_bias3(qkv_bias, total, nq, nk, nv, arena,
                                      &lb.q_bias_f32, &lb.k_bias_f32, &lb.v_bias_f32);
                }
            }
            std::snprintf(name, sizeof(name), "blk.%u.attn_q.bias", l);
            if (!lb.q_bias_f32) lb.q_bias_f32 = bind_vec_f32(gguf, hp, kernels, name, lb.wq.rows, arena);
            std::snprintf(name, sizeof(name), "blk.%u.attn_k.bias", l);
            if (!lb.k_bias_f32) lb.k_bias_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.n_kv_heads * hp.head_dim, arena);
            std::snprintf(name, sizeof(name), "blk.%u.attn_v.bias", l);
            if (!lb.v_bias_f32) lb.v_bias_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.n_kv_heads * hp.eff_v_head_dim(), arena);
        }

        if (lb.has_mamba2) {
            // Bound ALONGSIDE attn_q/k/v/output, not instead of them. The rename fallbacks
            // elsewhere in this function exist because GDN layers reuse the attention slot
            // names; on a parallel hybrid that reuse would silently discard one half.
            char m2name[96];
            std::snprintf(m2name, sizeof(m2name), "blk.%u.ssm_in.weight", l);
            if (!bind_resident_tensor(gguf, hp, m2name, arena, &lb.ssm_in_m2)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", m2name);
                return false;
            }
            std::snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.weight", l);
            lb.ssm_conv1d_m2 = bind_vec_f32(gguf, hp, kernels, name, 0, arena);
            std::snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.bias", l);
            lb.ssm_conv1d_b_m2 = bind_vec_f32(gguf, hp, kernels, name, 0, arena);
            std::snprintf(name, sizeof(name), "blk.%u.ssm_dt.bias", l);
            lb.ssm_dt_bias_m2 = bind_vec_f32(gguf, hp, kernels, name, hp.mamba2_n_head, arena);
            std::snprintf(name, sizeof(name), "blk.%u.ssm_a", l);
            lb.ssm_a_m2 = bind_vec_f32(gguf, hp, kernels, name, hp.mamba2_n_head, arena);
            std::snprintf(name, sizeof(name), "blk.%u.ssm_d", l);
            lb.ssm_d_m2 = bind_vec_f32(gguf, hp, kernels, name, hp.mamba2_n_head, arena);
            // Optional upstream (TENSOR_NOT_REQUIRED); absent means "ungrouped norm".
            std::snprintf(name, sizeof(name), "blk.%u.ssm_norm.weight", l);
            lb.ssm_norm_m2 = bind_vec_f32(gguf, hp, kernels, name, 0, arena);
            std::snprintf(name, sizeof(name), "blk.%u.ssm_out.weight", l);
            if (!bind_resident_tensor(gguf, hp, name, arena, &lb.ssm_out_m2)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
        }

        if (lb.is_gdn) {
            // GDN variants, declared TOLERATED in binding_spec.cpp and reported as
            // warnings at open. The binder's original comment calls these "fallbacks"
            // and they are: a GDN layer without alpha/beta runs the documented
            // constant-decay recurrence, and a layer without a z-gate runs ungated.
            // That is a DIFFERENT computation, not a missing one, so it is not a
            // refusal -- but it was silent, and a user could not tell a Qwen3-Next
            // export missing its decay projections from one that omits them by design.
            // Warnings are collected in kv_include and surfaced by
            // moksha_open_warnings().
            // Already bound when this layer came from a fused attn_qkv_gate (or when
            // attn_qkvz carried z inside ssm_in, where there is correctly no gate
            // tensor at all). Re-probing would log a missing-gate warning for a file
            // that has one.
            if (lb.ssm_in_has_z_inside) {
                // z is inside ssm_in: no attn_gate on disk by construction.
            } else if (lb.attn_gate.ptr == nullptr) {
                std::snprintf(name, sizeof(name), "blk.%u.attn_gate.weight", l);
                if (!bind_resident_tensor(gguf, hp, name, arena, &lb.attn_gate)) {
                    std::snprintf(name, sizeof(name), "blk.%u.ssm_z.weight", l);
                    if (!bind_resident_tensor(gguf, hp, name, arena, &lb.attn_gate)) {
                        warn_layer(warn_buf, warn_cap, l,
                                   "no attn_gate.weight or ssm_z.weight; the output gate "
                                   "is omitted (ungated DeltaNet)");
                    }
                }
            }
            std::snprintf(name, sizeof(name), "blk.%u.ssm_alpha.weight", l);
            bool bound_alpha = bind_resident_tensor(gguf, hp, name, arena, &lb.ssm_alpha);
            std::snprintf(name, sizeof(name), "blk.%u.ssm_beta.weight", l);
            bool bound_beta = bind_resident_tensor(gguf, hp, name, arena, &lb.ssm_beta);

            // Fused beta/alpha, two different layouts, neither interchangeable:
            //
            //   ssm_beta_alpha  [ssm_beta | ssm_alpha]  contiguous HALVES.
            //   ssm_ba          [beta_0..beta_g | alpha_0..alpha_g | beta_g.. | ...]
            //                   interleaved per K GROUP (Qwen3-Next).
            //
            // Reading the interleaved one as halves would give each gate head the decay
            // of a different head -- shaped right, numerically wrong, no error. So the
            // two are separate branches and the interleaved layout is refused (with a
            // warning) rather than approximated when the geometry does not divide.
            if ((!bound_alpha || !bound_beta) && hp.gdn_fused_ba_rows > 0) {
                TensorBinding fused;
                std::snprintf(name, sizeof(name), "blk.%u.ssm_beta_alpha.weight", l);
                if (bind_resident_tensor(gguf, hp, name, arena, &fused)) {
                    const uint32_t half = fused.rows / 2;
                    if ((fused.rows % 2) == 0 && half > 0 &&
                        split_rows(fused, 0, half, &lb.ssm_beta) &&
                        split_rows(fused, half, half, &lb.ssm_alpha)) {
                        bound_beta  = true;
                        bound_alpha = true;
                    } else {
                        warn_layer(warn_buf, warn_cap, l,
                                   "ssm_beta_alpha.weight has an odd row count; not split");
                    }
                }
            }
            if ((!bound_alpha || !bound_beta) && hp.gdn_ba_interleaved_rows > 0) {
                // Refused deliberately: see the paragraph above. The exact layout needs
                // per-K-group strides, and a wrong split here is invisible in the output
                // shape. Better a warning naming the tensor than a silently wrong decay.
                warn_layer(warn_buf, warn_cap, l,
                           "ssm_ba.weight is group-interleaved and not yet split; "
                           "beta/alpha fall back to the constant defaults");
            }
            if (!bound_alpha) {
                warn_layer(warn_buf, warn_cap, l,
                           "no ssm_alpha.weight; decay falls back to the constant default");
            }
            if (!bound_beta) {
                warn_layer(warn_buf, warn_cap, l,
                           "no ssm_beta.weight; write rate falls back to the constant default");
            }

            std::snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.weight", l);
            lb.ssm_conv1d_w_f32 = bind_vec_f32(gguf, hp, kernels, name, 0, arena);
            std::snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.bias", l);
            lb.ssm_conv1d_b_f32 = bind_vec_f32(gguf, hp, kernels, name, 0, arena);

            const uint32_t ssm_heads = (hp.ssm_dt_rank > 0) ? hp.gdn_n_v_heads() : hp.n_kv_heads;
            const uint32_t ssm_vdim  = (hp.ssm_dt_rank > 0) ? hp.gdn_v_head_dim() : hp.eff_v_head_dim();
            std::snprintf(name, sizeof(name), "blk.%u.ssm_a", l);
            lb.ssm_a_f32 = bind_vec_f32(gguf, hp, kernels, name, ssm_heads, arena);

            std::snprintf(name, sizeof(name), "blk.%u.ssm_dt.bias", l);
            lb.ssm_dt_bias_f32 = bind_vec_f32(gguf, hp, kernels, name, ssm_heads, arena);
            if (lb.ssm_dt_bias_f32) {
                lb.gdn_a_is_neg_exp = true;
            } else {
                std::snprintf(name, sizeof(name), "blk.%u.ssm_dt_bias", l);
                lb.ssm_dt_bias_f32 = bind_vec_f32(gguf, hp, kernels, name, ssm_heads, arena);
            }
            if (hp.family == ArchFamily::QWEN35 || hp.family == ArchFamily::QWEN35_MOE) {
                lb.gdn_a_is_neg_exp = true;
            }

            std::snprintf(name, sizeof(name), "blk.%u.ssm_norm.weight", l);
            lb.ssm_norm_f32 = bind_vec_f32(gguf, hp, kernels, name, ssm_vdim, arena);
        }

        std::snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
        if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wo)) {
            std::snprintf(name, sizeof(name), "blk.%u.ssm_out.weight", l);
            if (!bind_resident_tensor(gguf, hp, name, arena, &lb.wo)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing attn_output/ssm_out on layer %u", l);
                return false;
            }
        }
        std::snprintf(name, sizeof(name), "blk.%u.attn_output.bias", l);
        lb.o_bias_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.d_model, arena);
    }

    // Three spellings are in circulation for the same vector. The bare `blk.N.ffn_norm`
    // form is not a typo we are tolerating: it is what the Falcon-H1 GGUFs actually
    // contain, while every sibling tensor in those files does carry `.weight`
    // (`attn_norm.weight`, `ssm_conv1d.weight`, `ssm_dt.bias`). Requiring the suffix
    // rejected an otherwise well-formed hybrid checkpoint over a naming inconsistency.
    std::snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
    lb.ffn_norm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.d_model, arena);
    if (!lb.ffn_norm_f32) {
        std::snprintf(name, sizeof(name), "blk.%u.post_attention_norm.weight", l);
        lb.ffn_norm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.d_model, arena);
    }
    if (!lb.ffn_norm_f32) {
        std::snprintf(name, sizeof(name), "blk.%u.ffn_norm", l);
        lb.ffn_norm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.d_model, arena);
    }
    if (!lb.ffn_norm_f32) {
        if (err_buf && err_cap) {
            std::snprintf(err_buf, err_cap,
                          "Missing ffn_norm.weight / post_attention_norm.weight / ffn_norm "
                          "on layer %u", l);
        }
        return false;
    }

    std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", l);
    const bool allow_moe = (l < hp.n_layers) ? hp.layer_is_moe(l) : hp.is_moe();
    if (allow_moe && bind_resident_tensor(gguf, hp, name, arena, &lb.w_router)) {
        lb.is_moe = true;
        if (hp.hadamard.enabled) {
            std::snprintf(name, sizeof(name), "blk.%u.ffn_up_exps.weight", l);
            bool in_had = gguf.str_array_contains(hp.hadamard.weight_names_kv, name);
            if (!in_had) {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_exps.weight", l);
                in_had = gguf.str_array_contains(hp.hadamard.weight_names_kv, name);
            }
            if (!in_had) {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_up.0.weight", l);
                in_had = gguf.str_array_contains(hp.hadamard.weight_names_kv, name);
            }
            lb.ffn_exps_in_hadamard = in_had;

            std::snprintf(name, sizeof(name), "blk.%u.ffn_down_exps.weight", l);
            bool dn_had = gguf.str_array_contains(hp.hadamard.weight_names_kv, name);
            if (!dn_had) {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_down.0.weight", l);
                dn_had = gguf.str_array_contains(hp.hadamard.weight_names_kv, name);
            }
            lb.ffn_exps_down_hadamard = dn_had;
        }

        std::snprintf(name, sizeof(name), "blk.%u.exp_probs_b.bias", l);
        lb.router_bias_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.n_experts, arena);
        if (!lb.router_bias_f32) {
            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.bias", l);
            lb.router_bias_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.n_experts, arena);
        }

        // The shared expert is the term the forward pass adds to EVERY token on this
        // layer (engine.cpp:2290). It used to be bound with the result discarded, so a
        // file that declares <arch>.expert_shared_count = 1 and does not carry these
        // tensors opened, prefilled and decoded with the term silently omitted --
        // execute_shared_expert() starts with `if (!lb.w_up.ptr) return;`. Declared in
        // binding_spec.cpp as REQUIRED and enforced here; a missing one is a refusal.
        //
        // The gate is genuinely optional (RELU2 checkpoints have no gate matrix and
        // the forward pass branches on w_gate.ptr); up/down are not.
        if (hp.n_shared_experts > 0) {
            if (hp.act_kind != ActKind::RELU2) {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_shexp.weight", l);
                if (!bind_resident_tensor(gguf, hp, name, arena, &lb.w_gate)) {
                    if (err_buf && err_cap) {
                        std::snprintf(err_buf, err_cap,
                                      "Missing %s (declared shared expert on layer %u)", name, l);
                    }
                    return false;
                }
            }
            std::snprintf(name, sizeof(name), "blk.%u.ffn_up_shexp.weight", l);
            if (!bind_resident_tensor(gguf, hp, name, arena, &lb.w_up)) {
                if (err_buf && err_cap) {
                    std::snprintf(err_buf, err_cap,
                                  "Missing %s (declared shared expert on layer %u)", name, l);
                }
                return false;
            }
            std::snprintf(name, sizeof(name), "blk.%u.ffn_down_shexp.weight", l);
            if (!bind_resident_tensor(gguf, hp, name, arena, &lb.w_down)) {
                if (err_buf && err_cap) {
                    std::snprintf(err_buf, err_cap,
                                  "Missing %s (declared shared expert on layer %u)", name, l);
                }
                return false;
            }
        }
        std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp_shexp.weight", l);
        (void)bind_resident_tensor(gguf, hp, name, arena, &lb.w_shexp_gate_inp);
    } else {
        lb.is_moe = false;
        if (stream_dense_ffn) {
            if (hp.act_kind != ActKind::RELU2) {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
                if (!bind_streamed_tensor_meta(gguf, hp, name, &lb.w_gate)) {
                    if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                    return false;
                }
            }
            std::snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
            if (!bind_streamed_tensor_meta(gguf, hp, name, &lb.w_up)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
            std::snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
            if (!bind_streamed_tensor_meta(gguf, hp, name, &lb.w_down)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }

    const bool need_ard_meta    = (ard_mode == MOKSHA_ARD_CERT_FROBENIUS ||
                                   ard_mode == MOKSHA_ARD_STATELESS_GATE ||
                                   ard_mode == MOKSHA_ARD_STATEFUL_UCB);
    const bool build_ard_track_c = (ard_mode == MOKSHA_ARD_STATEFUL_UCB);

            if ((lb.w_up.rows % 256 == 0) && !lb.w_up.hadamard_fwd && !lb.w_down.hadamard_fwd) {
                lb.ard_meta.n_panels = lb.w_up.rows / 256;
                lb.ard_meta.d_model  = hp.d_model;
                if (need_ard_meta) {
                    std::snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
                    const GgufTensorInfo* tg = gguf.find_tensor(name);
                    std::snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
                    const GgufTensorInfo* tu = gguf.find_tensor(name);
                    std::snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
                    const GgufTensorInfo* td = gguf.find_tensor(name);
                    if (tu && td) {
                        const size_t sg  = tg ? static_cast<size_t>(tg->byte_size) : 0u;
                        const size_t su  = static_cast<size_t>(tu->byte_size);
                        const size_t sd  = static_cast<size_t>(td->byte_size);
                        const size_t tot = sg + su + sd;
                        uint8_t* tmp = static_cast<uint8_t*>(pal::vm_alloc(tot));
                        if (tmp) {
                            const void* pg = nullptr;
                            if (tg && sg > 0 && gguf.read_tensor_bytes(tg, tmp)) pg = tmp;
                            if (gguf.read_tensor_bytes(tu, tmp + sg) &&
                                gguf.read_tensor_bytes(td, tmp + sg + su)) {
                                (void)build_ard_layer_meta(kernels, lb.w_gate.type, pg,
                                                           lb.w_up.type, tmp + sg,
                                                           lb.w_down.type, tmp + sg + su,
                                                           hp.d_model, lb.w_up.rows,
                                                           build_ard_track_c, arena, &lb.ard_meta);
                            }
                            pal::vm_free(tmp, tot);
                        }
                    }
                }
            }
        } else {
            // The dense gate was the sibling nobody checked: `up` and `down` on the
            // next two lines returned false, this one was cast to void. Its absence
            // is not a missing matrix but a different network -- execute_dense_ffn()
            // branches on `lb.w_gate.ptr` to choose the activation (engine.cpp:1778),
            // so a gated FFN silently became an ungated one. Measured in
            // docs/N1_N3_REPRODUCTION.md R2: same prompt, different continuation, both
            // exit 0, no warning.
            //
            // RELU2 checkpoints are gate-less by architecture; there the requirement is
            // correctly absent rather than waived.
            if (hp.act_kind != ActKind::RELU2) {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
                if (!bind_resident_tensor(gguf, hp, name, arena, &lb.w_gate)) {
                    if (err_buf && err_cap) {
                        std::snprintf(err_buf, err_cap, "Missing %s (dense FFN gate on layer %u)", name, l);
                    }
                    return false;
                }
            }
            std::snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
            if (!bind_resident_tensor(gguf, hp, name, arena, &lb.w_up)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
            std::snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
            if (!bind_resident_tensor(gguf, hp, name, arena, &lb.w_down)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
        }
    }

    if (lb.w_up.ptr && lb.w_down.ptr && (lb.w_up.rows % 256 == 0) &&
        !lb.w_up.hadamard_fwd && !lb.w_down.hadamard_fwd) {
        lb.ard_meta.n_panels = lb.w_up.rows / 256;
        lb.ard_meta.d_model  = hp.d_model;
        if (ard_mode == MOKSHA_ARD_CERT_FROBENIUS ||
            ard_mode == MOKSHA_ARD_STATELESS_GATE ||
            ard_mode == MOKSHA_ARD_STATEFUL_UCB) {
            (void)build_ard_layer_meta(kernels, lb.w_gate.type, lb.w_gate.ptr,
                                       lb.w_up.type, lb.w_up.ptr, lb.w_down.type, lb.w_down.ptr,
                                       hp.d_model, lb.w_up.rows,
                                       ard_mode == MOKSHA_ARD_STATEFUL_UCB, arena, &lb.ard_meta);
        }
    }
    return true;
}

} // namespace

bool compile_model_bytecode(const GgufReader& gguf, const ModelHParams& hp,
                            const KernelTable& kernels, moksha_ard_mode_t ard_mode,
                            StaticArena& arena, ModelBindings* out_bindings,
                            char* err_buf, size_t err_cap,
                            const bool* stream_dense_ffn,
                            const LoopConfig* loop_cfg,
                            char* warn_buf, size_t warn_cap) noexcept {
    if (!out_bindings) return false;
    // Construct in place rather than assigning a fresh ModelBindings: the struct
    // now owns an EmbedRowStream, which is deliberately non-copyable AND
    // non-movable so an arena-backed ring cannot be duplicated by accident.
    out_bindings->~ModelBindings();
    new (out_bindings) ModelBindings{};

    // token_embd is the one tensor worth streaming: it is looked up one row at a
    // time and its size scales with the vocabulary, not with the model. Ask the
    // binder to defer its arena copy and decide below.
    // Deferring the copy is only safe when the embedding has no second reader. On a
    // TIED model `output.weight` is absent and output_lm_head aliases tok_embd, so a
    // null ptr would leave the logits projection with no source at all -- measured:
    // a tied fixture crashed open with "output projection does not have its own
    // binding". Tied models therefore keep the copy. That is a scope limit, not a
    // silent failure: they lose the saving, they do not lose correctness.
    const bool embd_tied = gguf.find_tensor("output.weight") == nullptr;
    TensorBinding deferred_embd{};
    const char* defer_name = embd_tied ? nullptr : "token_embd.weight";
    TensorBinding* defer_out = embd_tied ? nullptr : &deferred_embd;
    if (!bind_resident_tensor(gguf, hp, "token_embd.weight", arena, &out_bindings->tok_embd,
                              defer_name, defer_out)) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing token_embd.weight");
        return false;
    }
    if (out_bindings->tok_embd.ptr == nullptr) {
        // The copy was deferred. Try to serve rows from the ring; if that is not
        // possible, pay for the copy as before, so a declined opportunity is
        // indistinguishable from the old behaviour rather than a broken model.
        const GgufTensorInfo* embd_ti = gguf.find_tensor("token_embd.weight");
        const size_t row_bytes = embd_ti ? ggml_row_bytes(deferred_embd.type, deferred_embd.cols)
                                         : 0;
        const size_t table_bytes = row_bytes * static_cast<size_t>(deferred_embd.rows);
        const size_t ring_bytes =
            static_cast<size_t>(EmbedRowStream::kDefaultRows) * hp.d_model * sizeof(float);
        // Only where the copy is worth avoiding: a table several times the ring.
        if (embd_ti && row_bytes > 0 && table_bytes > 2u * ring_bytes &&
            out_bindings->emb_stream.init(arena, hp.d_model, EmbedRowStream::kDefaultRows,
                                          deferred_embd.type)) {
            out_bindings->emb_stream.set_file_source(&gguf.file(), embd_ti->abs_offset);
            out_bindings->emb_streamed = true;
            out_bindings->emb_stream_bytes = table_bytes;
            out_bindings->tok_embd = deferred_embd;   // metadata only; ptr stays null
        } else {
            void* buf = arena.alloc(table_bytes, kCacheLine);
            if (!buf || !gguf.read_tensor_bytes(embd_ti, buf)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "token_embd copy failed");
                return false;
            }
            out_bindings->tok_embd = deferred_embd;
            out_bindings->tok_embd.ptr = buf;
        }
    }
    out_bindings->tok_embd_hadamard_inv =
        hp.hadamard.enabled &&
        (gguf.str_array_contains(hp.hadamard.inverse_weight_names_kv, "token_embd.weight") ||
         hp.hadamard.tied_output);

    out_bindings->output_norm_f32 = bind_vec_f32(gguf, hp, kernels, "output_norm.weight", hp.d_model, arena);
    if (!out_bindings->output_norm_f32) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing output_norm.weight");
        return false;
    }
    if (!bind_resident_tensor(gguf, hp, "output.weight", arena, &out_bindings->output_lm_head)) {
        out_bindings->output_lm_head = out_bindings->tok_embd;
        if (hp.hadamard.enabled && hp.hadamard.tied_output) {
            out_bindings->output_lm_head.hadamard_fwd = true;
        }
    }

    if (!bind_resident_tensor(gguf, hp, "mtp.proj.weight", arena, &out_bindings->mtp_proj)) {
        (void)bind_resident_tensor(gguf, hp, "mtp_proj.weight", arena, &out_bindings->mtp_proj);
    }
    out_bindings->mtp_norm_f32 = bind_vec_f32(gguf, hp, kernels, "mtp.norm.weight", hp.d_model, arena);
    if (!out_bindings->mtp_norm_f32) {
        out_bindings->mtp_norm_f32 = bind_vec_f32(gguf, hp, kernels, "mtp_norm.weight", hp.d_model, arena);
    }

    out_bindings->layers = arena.alloc_array<LayerBindings>(hp.n_layers);
    if (!out_bindings->layers) return false;

    // ------------------------------------------------------------------------
    // Looped-Transformer plan (depth recurrence over shared physical layers).
    //   loop_count   : number of passes over the spanned block stack
    //   loop_span    : physical layers per pass (whole stack unless loop_mid_layers > 0)
    //   Parameter RAM and disk bytes are unchanged: only the instruction tape grows.
    // ------------------------------------------------------------------------
    uint32_t loop_count = (loop_cfg && loop_cfg->loop_count > 1u) ? loop_cfg->loop_count : 1u;

    // Recurrence window [w0, w1] inclusive. Three accepted spellings, in priority order:
    //   loop_start/loop_end   explicit window (middle-stack / middle-layer looping)
    //   loop_mid_layers > 0   legacy prefix spelling (window = [0, N-1], which is all it
    //                         could ever express: the trailing layers always ran once)
    //   neither               whole stack
    // The decoder stack is n_main_layers, which equals n_layers unless the file counts
    // an inline NextN/MTP block in block_count. Using n_layers here would plan block N
    // as a decoder layer: it has no attn_* / ffn_* tensors, and the bind failure looked
    // exactly like a corrupt checkpoint.
    const uint32_t n_main = (hp.n_main_layers > 0 && hp.n_main_layers <= hp.n_layers)
                                ? hp.n_main_layers : hp.n_layers;
    uint32_t w0 = 0, w1 = n_main ? (n_main - 1u) : 0u;
    if (loop_cfg && (loop_cfg->loop_start > 0u || loop_cfg->loop_end > 0u)) {
        w0 = loop_cfg->loop_start;
        w1 = (loop_cfg->loop_end > 0u) ? (loop_cfg->loop_end - 1u)   // end is inclusive
                                       : (n_main ? (n_main - 1u) : 0u);
    } else if (loop_cfg && loop_cfg->loop_mid_layers > 0u) {
        w0 = 0;
        w1 = (loop_cfg->loop_mid_layers >= n_main) ? (n_main ? n_main - 1u : 0u)
                                                   : (loop_cfg->loop_mid_layers - 1u);
    }
    if (w1 >= n_main) w1 = n_main ? (n_main - 1u) : 0u;
    if (w0 > w1) { w0 = 0; w1 = n_main ? (n_main - 1u) : 0u; }
    if (w0 >= n_main) { w0 = 0; w1 = n_main ? (n_main - 1u) : 0u; }
    const uint32_t loop_span = (w1 - w0) + 1u;
    if (loop_span == 0) {
        loop_count = 1;
    }
    const uint32_t loop_mode = (loop_cfg != nullptr) ? loop_cfg->loop_layer_mode : 0u;
    // A single-layer stack cannot be "recurred" meaningfully past the tape budget
    if (hp.n_layers == 0) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Model has zero layers");
        return false;
    }

    out_bindings->loop_count      = loop_count;
    out_bindings->loop_span       = loop_span;
    out_bindings->loop_first      = w0;
    out_bindings->loop_last       = w1;
    out_bindings->loop_layer_mode = loop_mode;
    out_bindings->loop_renorm     = (loop_cfg != nullptr) && loop_cfg->loop_renorm;

    // A loop-scale tensor the caller explicitly named must exist with the right shape.
    // Silently ignoring it would run loop_count passes with unmodified residuals while
    // the user believes they enabled loop scaling -- a wrong answer, not a degraded one.
    // The diagnostic distinguishes the two failure modes and states the expected size.
    auto bind_loop_modifier = [&](const char* name, const char* which,
                                  const float** out_ptr) -> bool {
        const GgufTensorInfo* ti = gguf.find_tensor(name);
        if (!ti || ti->byte_size == 0) {
            if (err_buf && err_cap) {
                std::snprintf(err_buf, err_cap,
                              "Loop %s modifier tensor '%s' not found in GGUF", which, name);
            }
            return false;
        }
        const uint64_t elems = ti->ne[0] * ((ti->n_dims >= 2) ? ti->ne[1] : 1ULL);
        if (elems < static_cast<uint64_t>(hp.d_model)) {
            if (err_buf && err_cap) {
                std::snprintf(err_buf, err_cap,
                              "Loop %s modifier tensor '%s' has %llu elements, expected at least "
                              "d_model=%u", which, name, static_cast<unsigned long long>(elems),
                              hp.d_model);
            }
            return false;
        }
        *out_ptr = bind_vec_f32(gguf, hp, kernels, name, hp.d_model, arena);
        if (!*out_ptr) {
            if (err_buf && err_cap) {
                std::snprintf(err_buf, err_cap,
                              "Loop %s modifier tensor '%s' could not be bound (unsupported type "
                              "or arena exhausted)", which, name);
            }
            return false;
        }
        return true;
    };

    if (loop_cfg && loop_cfg->loop_last_weight_name && loop_cfg->loop_last_weight_name[0]) {
        if (!bind_loop_modifier(loop_cfg->loop_last_weight_name, "final",
                                &out_bindings->loop_final_w_f32)) {
            return false;
        }
    }
    if (loop_cfg && loop_cfg->loop_mid_weight_name && loop_cfg->loop_mid_weight_name[0]) {
        if (!bind_loop_modifier(loop_cfg->loop_mid_weight_name, "mid",
                                &out_bindings->loop_mid_w_f32)) {
            return false;
        }
    }

    // ------------------------------------------------------------------------
    // Execution order. One list, built once here, consumed by every path:
    //
    //   block mode   layers [0..w0) once, then [w0..w1] taken as a unit K times,
    //                then (w1..n_layers) once.
    //   layer mode   layers [0..w0) once, then for each l in [w0..w1]: l applied K
    //                times, then (w1..n_layers) once.
    //
    // The window is a contiguous middle band, not necessarily a prefix: `layer_order`
    // is what makes that possible, because the bytecode walk previously assumed the
    // looped segment started at layer 0.
    // ------------------------------------------------------------------------
    const uint32_t n_win = loop_span;
    // ONE entry per layer execution -- not per instruction. (An off-by-two here is not a
    // crash: the consumers walk this list by index, so an inflated count silently
    // re-executes the first layers of the model and every non-looped run changes its
    // numbers. Gate V's V1b exists to catch exactly that.)
    out_bindings->n_layer_order = n_win * loop_count + (n_main - loop_span);
    // Program: 2 instructions per execution, plus EMBED_LOOKUP, FINAL_LOGITS, HALT.
    // (The NextN tail is appended below and was always covered by the "+ 1" slack.)
    const uint32_t max_insts = 4 + out_bindings->n_layer_order * 2;
    out_bindings->program     = arena.alloc_array<BytecodeInst>(max_insts);
    out_bindings->layer_order = arena.alloc_array<uint16_t>(out_bindings->n_layer_order);
    out_bindings->layer_pass  = arena.alloc_array<uint16_t>(out_bindings->n_layer_order);
    if (!out_bindings->program || !out_bindings->layer_order || !out_bindings->layer_pass) {
        return false;
    }

    uint32_t pc = 0;
    out_bindings->program[pc++] = BytecodeInst{OpCode::EMBED_LOOKUP, 0, 0, 0, 0};

    // The loop flags live on the FFN instruction, but the attention instruction is the
    // one that decides whether to re-read or rewrite K/V, so the walk needs them there
    // too. Kept in a parallel array rather than re-derived from the program so there is
    // exactly one place that decides what a pass is.
    uint16_t* execution_flags = arena.alloc_array<uint16_t>(out_bindings->n_layer_order);
    if (!execution_flags) return false;
    out_bindings->layer_flags = execution_flags;

    uint32_t oi = 0;
    auto emit = [&](uint32_t l, uint32_t pass, uint16_t extra_flags) -> bool {
        LayerBindings& lb = out_bindings->layers[l];
        if (pass == 0) {
            const bool stream_l = (stream_dense_ffn != nullptr) && stream_dense_ffn[l];
            if (!compile_single_layer(l, /*force_full_attn=*/false, stream_l, gguf, hp, kernels,
                                      ard_mode, arena, &lb, err_buf, err_cap,
                                      warn_buf, warn_cap)) {
                return false;
            }
        }
        // A pass is "final" when nothing else will re-enter the window after it. For a
        // mid-band window the trailing layers still run, so the boundary is not the end
        // of the model -- `kInstFlagFinalLoop` therefore marks the last pass of the
        // WINDOW, and the decode walk uses it to apply the final-loop scale before the
        // suffix runs.
        const bool last_pass = (loop_count > 1u) && (pass + 1u == loop_count);
        // Block mode: the boundary is after the window's LAST layer. Layer mode: the
        // window is never exited as a unit (each layer is iterated in place), so there is
        // no block boundary to fire; the per-layer loop applies its own damping between
        // iterations of the same layer.
        const bool block_boundary = (loop_mode == 0u) && (l == w1);
        uint16_t loop_flags = extra_flags;
        if (loop_count > 1u) loop_flags |= last_pass ? kInstFlagFinalLoop : kInstFlagMidLoop;
        if (block_boundary) loop_flags |= kInstFlagLoopBoundary;
        out_bindings->layer_order[oi] = static_cast<uint16_t>(l);
        out_bindings->layer_pass[oi]  = static_cast<uint16_t>(pass);
        execution_flags[oi]           = loop_flags;
        oi++;
        out_bindings->program[pc++] = BytecodeInst{
            OpCode::LAYER_ATTN_BLOCK,
            static_cast<uint16_t>((lb.is_gdn ? kInstFlagGdn : 0u) |
                                  (lb.is_mla ? kInstFlagMla : 0u) | loop_flags),
            static_cast<uint16_t>(l),
            static_cast<uint16_t>(pass),
            0
        };
        out_bindings->program[pc++] = BytecodeInst{
            lb.is_moe ? OpCode::LAYER_MOE_FFN : OpCode::LAYER_DENSE_FFN,
            loop_flags,
            static_cast<uint16_t>(l),
            static_cast<uint16_t>(pass),
            0
        };
        return true;
    };

    // Prefix: layers before the window run exactly once.
    for (uint32_t l = 0; l < w0; ++l) {
        if (!emit(l, 0, 0)) return false;
    }
    if (loop_mode == 1u) {
        // Per-layer: each window layer is iterated to convergence individually.
        for (uint32_t l = w0; l <= w1; ++l) {
            for (uint32_t pass = 0; pass < loop_count; ++pass) {
                if (!emit(l, pass, 0)) return false;
            }
        }
    } else {
        for (uint32_t pass = 0; pass < loop_count; ++pass) {
            for (uint32_t l = w0; l <= w1; ++l) {
                if (!emit(l, pass, 0)) return false;
            }
        }
    }
    // Suffix: layers after the window run exactly once, on the looped output.
    for (uint32_t l = w1 + 1u; l < n_main; ++l) {
        if (!emit(l, 0, 0)) return false;
    }

    // Optional Qwen 3.5 / DeepSeek V3 / GLM-5 NextN Multi-Token Prediction (MTP) decoder layer (il = n_layers)
    if (hp.nextn_predict_layers > 0) {
        // The MTP head occupies block n_main. Two spellings are published: as a separate
        // mtp-*.gguf with block_count = N (head at blk.N), and inline with
        // block_count = N + 1 (head at blk.N but N counted as the head itself). Both
        // place the tensors at n_main, because n_main is the decoder count in both.
        const uint32_t il = n_main;
        char name[128];
        NextNBindings& nx = out_bindings->nextn;
        nx.layer_idx      = il;

        std::snprintf(name, sizeof(name), "blk.%u.nextn.eh_proj.weight", il);
        const bool has_eh = bind_resident_tensor(gguf, hp, name, arena, &nx.eh_proj);
        std::snprintf(name, sizeof(name), "blk.%u.nextn.enorm.weight", il);
        nx.enorm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.d_model, arena);
        std::snprintf(name, sizeof(name), "blk.%u.nextn.hnorm.weight", il);
        nx.hnorm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.d_model, arena);

        if (has_eh && nx.enorm_f32 && nx.hnorm_f32 &&
            compile_single_layer(il, /*force_full_attn=*/true, /*stream_dense_ffn=*/false,
                                 gguf, hp, kernels, MOKSHA_ARD_OFF, arena, &nx.block, nullptr, 0,
                                 warn_buf, warn_cap)) {
            std::snprintf(name, sizeof(name), "blk.%u.nextn.embed_tokens.weight", il);
            if (!bind_resident_tensor(gguf, hp, name, arena, &nx.embed_tokens)) {
                nx.embed_tokens       = out_bindings->tok_embd;
                nx.embed_hadamard_inv = out_bindings->tok_embd_hadamard_inv;
            } else {
                nx.embed_hadamard_inv =
                    hp.hadamard.enabled &&
                    gguf.str_array_contains(hp.hadamard.inverse_weight_names_kv, name);
            }

            std::snprintf(name, sizeof(name), "blk.%u.nextn.shared_head_norm.weight", il);
            nx.shared_head_norm_f32 = bind_vec_f32(gguf, hp, kernels, name, hp.d_model, arena);
            if (!nx.shared_head_norm_f32) {
                nx.shared_head_norm_f32 = out_bindings->output_norm_f32;
            }

            std::snprintf(name, sizeof(name), "blk.%u.nextn.shared_head_head.weight", il);
            if (!bind_resident_tensor(gguf, hp, name, arena, &nx.shared_head_head)) {
                nx.shared_head_head = out_bindings->output_lm_head;
            }
            nx.enabled = true;
        }
    }

    out_bindings->program[pc++] = BytecodeInst{OpCode::FINAL_LOGITS, 0, 0, 0, 0};
    out_bindings->program[pc++] = BytecodeInst{OpCode::HALT, 0, 0, 0, 0};
    out_bindings->n_insts       = pc;
    return true;
}

} // namespace moksha
