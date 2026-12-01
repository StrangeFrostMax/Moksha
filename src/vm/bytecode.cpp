#include "src/vm/bytecode.h"
#include <cstdio>

namespace moksha {

namespace {

bool bind_resident_tensor(const GgufReader& gguf, const char* name, StaticArena& arena,
                          TensorBinding* out) noexcept {
    const GgufTensorInfo* ti = gguf.find_tensor(name);
    if (!ti || ti->byte_size == 0) return false;

    out->type = ti->type;
    out->cols = static_cast<uint32_t>(ti->ne[0]);
    out->rows = static_cast<uint32_t>((ti->n_dims >= 2) ? ti->ne[1] : 1);

    if (gguf.file().mapped_base != nullptr) {
        out->ptr = static_cast<const uint8_t*>(gguf.file().mapped_base) + ti->abs_offset;
        return true;
    }

    void* buf = arena.alloc(static_cast<size_t>(ti->byte_size), kCacheLine);
    if (!buf) return false;
    if (!gguf.read_tensor_bytes(ti, buf)) return false;
    out->ptr = buf;
    return true;
}

const float* bind_norm_f32(const GgufReader& gguf, const KernelTable& kernels,
                           const char* name, uint32_t dim, StaticArena& arena) noexcept {
    TensorBinding tb;
    if (!bind_resident_tensor(gguf, name, arena, &tb)) return nullptr;
    if (tb.type == GgmlType::F32) {
        return static_cast<const float*>(tb.ptr);
    }
    float* dst = arena.alloc_array<float>(dim);
    if (!dst) return nullptr;
    kernels.dequant_row(tb.type, tb.ptr, dst, dim);
    return dst;
}

} // namespace

bool compile_model_bytecode(const GgufReader& gguf, const ModelHParams& hp,
                            const KernelTable& kernels, bool build_ard_track_c,
                            StaticArena& arena, ModelBindings* out_bindings,
                            char* err_buf, size_t err_cap) noexcept {
    if (!out_bindings) return false;
    *out_bindings = ModelBindings{};

    if (!bind_resident_tensor(gguf, "token_embd.weight", arena, &out_bindings->tok_embd)) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing token_embd.weight");
        return false;
    }
    out_bindings->output_norm_f32 = bind_norm_f32(gguf, kernels, "output_norm.weight", hp.d_model, arena);
    if (!out_bindings->output_norm_f32) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing output_norm.weight");
        return false;
    }
    if (!bind_resident_tensor(gguf, "output.weight", arena, &out_bindings->output_lm_head)) {
        out_bindings->output_lm_head = out_bindings->tok_embd; // Tied embeddings
    }
    (void)bind_resident_tensor(gguf, "mtp.proj.weight", arena, &out_bindings->mtp_proj);
    out_bindings->mtp_norm_f32 = bind_norm_f32(gguf, kernels, "mtp.norm.weight", hp.d_model, arena);

    out_bindings->layers = arena.alloc_array<LayerBindings>(hp.n_layers);
    if (!out_bindings->layers) return false;

    const uint32_t max_insts = 2 + hp.n_layers * 2 + 1;
    out_bindings->program    = arena.alloc_array<BytecodeInst>(max_insts);
    if (!out_bindings->program) return false;

    uint32_t pc = 0;
    out_bindings->program[pc++] = BytecodeInst{OpCode::EMBED_LOOKUP, 0, 0};

    char name[128];
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        LayerBindings& lb = out_bindings->layers[l];
        lb = LayerBindings{};
        lb.layer_idx = l;
        lb.is_gdn    = (hp.gdn_layer_stride > 0) && (((l + 1) % hp.gdn_layer_stride) != 0);

        std::snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
        lb.attn_norm_f32 = bind_norm_f32(gguf, kernels, name, hp.d_model, arena);
        if (!lb.attn_norm_f32) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }
        std::snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
        if (!bind_resident_tensor(gguf, name, arena, &lb.wq)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }
        std::snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
        if (!bind_resident_tensor(gguf, name, arena, &lb.wk)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }
        std::snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
        if (!bind_resident_tensor(gguf, name, arena, &lb.wv)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }
        std::snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
        if (!bind_resident_tensor(gguf, name, arena, &lb.wo)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }

        std::snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
        lb.ffn_norm_f32 = bind_norm_f32(gguf, kernels, name, hp.d_model, arena);
        if (!lb.ffn_norm_f32) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }

        std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", l);
        if (hp.layer_is_moe(l) && bind_resident_tensor(gguf, name, arena, &lb.w_router)) {
            lb.is_moe = true;
            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_shexp.weight", l);
            (void)bind_resident_tensor(gguf, name, arena, &lb.w_gate);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_up_shexp.weight", l);
            (void)bind_resident_tensor(gguf, name, arena, &lb.w_up);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_down_shexp.weight", l);
            (void)bind_resident_tensor(gguf, name, arena, &lb.w_down);
        } else {
            lb.is_moe = false;
            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
            (void)bind_resident_tensor(gguf, name, arena, &lb.w_gate);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
            if (!bind_resident_tensor(gguf, name, arena, &lb.w_up)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
            std::snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
            if (!bind_resident_tensor(gguf, name, arena, &lb.w_down)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
        }

        if (lb.w_up.ptr && lb.w_down.ptr && (lb.w_up.rows % 256 == 0)) {
            (void)build_ard_layer_meta(kernels, lb.w_gate.type, lb.w_gate.ptr,
                                       lb.w_up.type, lb.w_up.ptr, lb.w_down.type, lb.w_down.ptr,
                                       hp.d_model, lb.w_up.rows, build_ard_track_c, arena, &lb.ard_meta);
        }

        out_bindings->program[pc++] = BytecodeInst{OpCode::LAYER_ATTN_BLOCK, lb.is_gdn ? uint16_t(1) : uint16_t(0), l};
        out_bindings->program[pc++] = BytecodeInst{lb.is_moe ? OpCode::LAYER_MOE_FFN : OpCode::LAYER_DENSE_FFN, 0, l};
    }

    out_bindings->program[pc++] = BytecodeInst{OpCode::FINAL_LOGITS, 0, 0};
    out_bindings->program[pc++] = BytecodeInst{OpCode::HALT, 0, 0};
    out_bindings->n_insts       = pc;
    return true;
}

} // namespace moksha
