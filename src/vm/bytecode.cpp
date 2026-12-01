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

const float* bind_vec_f32(const GgufReader& gguf, const KernelTable& kernels,
                          const char* name, uint32_t expected_elems, StaticArena& arena) noexcept {
    const GgufTensorInfo* ti = gguf.find_tensor(name);
    if (!ti || ti->byte_size == 0) return nullptr;
    const uint64_t total_elems = ti->ne[0] * ((ti->n_dims >= 2) ? ti->ne[1] : 1ULL);
    if (expected_elems > 0 && total_elems < expected_elems) return nullptr;

    TensorBinding tb;
    if (!bind_resident_tensor(gguf, name, arena, &tb)) return nullptr;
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
    out_bindings->output_norm_f32 = bind_vec_f32(gguf, kernels, "output_norm.weight", hp.d_model, arena);
    if (!out_bindings->output_norm_f32) {
        if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing output_norm.weight");
        return false;
    }
    if (!bind_resident_tensor(gguf, "output.weight", arena, &out_bindings->output_lm_head)) {
        out_bindings->output_lm_head = out_bindings->tok_embd;
    }

    if (!bind_resident_tensor(gguf, "mtp.proj.weight", arena, &out_bindings->mtp_proj)) {
        (void)bind_resident_tensor(gguf, "mtp_proj.weight", arena, &out_bindings->mtp_proj);
    }
    out_bindings->mtp_norm_f32 = bind_vec_f32(gguf, kernels, "mtp.norm.weight", hp.d_model, arena);
    if (!out_bindings->mtp_norm_f32) {
        out_bindings->mtp_norm_f32 = bind_vec_f32(gguf, kernels, "mtp_norm.weight", hp.d_model, arena);
    }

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
        lb           = LayerBindings{};
        lb.layer_idx = l;
        lb.is_gdn    = hp.layer_is_gdn(l);
        lb.is_mla    = hp.layer_is_mla(l);
        lb.use_rope  = hp.layers[l].use_rope;

        std::snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
        lb.attn_norm_f32 = bind_vec_f32(gguf, kernels, name, hp.d_model, arena);
        if (!lb.attn_norm_f32) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }

        // Optional QK-RMSNorm (Qwen3 / Qwen 3.8 Flash / GLM-4.5/5 / FLINT)
        std::snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
        lb.q_norm_f32 = bind_vec_f32(gguf, kernels, name, hp.head_dim, arena);
        std::snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
        lb.k_norm_f32 = bind_vec_f32(gguf, kernels, name, hp.head_dim, arena);

        if (lb.is_mla) {
            // DeepSeek V2/V3/V4/V4.1 & Kimi-K2 Multi-Head Latent Attention (MLA)
            if (hp.q_lora_rank > 0) {
                std::snprintf(name, sizeof(name), "blk.%u.attn_q_a.weight", l);
                if (!bind_resident_tensor(gguf, name, arena, &lb.wq_a)) {
                    if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                    return false;
                }
                std::snprintf(name, sizeof(name), "blk.%u.attn_q_a_norm.weight", l);
                lb.q_a_norm_f32 = bind_vec_f32(gguf, kernels, name, hp.q_lora_rank, arena);

                std::snprintf(name, sizeof(name), "blk.%u.attn_q_b.weight", l);
                if (!bind_resident_tensor(gguf, name, arena, &lb.wq_b)) {
                    if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                    return false;
                }
            } else {
                std::snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
                if (!bind_resident_tensor(gguf, name, arena, &lb.wq)) {
                    if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                    return false;
                }
            }

            std::snprintf(name, sizeof(name), "blk.%u.attn_kv_a_mqa.weight", l);
            if (!bind_resident_tensor(gguf, name, arena, &lb.wkv_a_mqa)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
            std::snprintf(name, sizeof(name), "blk.%u.attn_kv_a_norm.weight", l);
            lb.kv_a_norm_f32 = bind_vec_f32(gguf, kernels, name, hp.kv_lora_rank, arena);

            std::snprintf(name, sizeof(name), "blk.%u.attn_kv_b.weight", l);
            if (!bind_resident_tensor(gguf, name, arena, &lb.wkv_b)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }

            std::snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
            if (!bind_resident_tensor(gguf, name, arena, &lb.wo)) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
                return false;
            }
        } else {
            // Standard Attention or Qwen 3.8 Flash / Qwen3-Next Gated DeltaNet
            std::snprintf(name, sizeof(name), "blk.%u.ssm_in.weight", l);
            const bool has_fused_ssm = lb.is_gdn && bind_resident_tensor(gguf, name, arena, &lb.ssm_in);

            if (!has_fused_ssm) {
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
                std::snprintf(name, sizeof(name), "blk.%u.attn_q.bias", l);
                lb.q_bias_f32 = bind_vec_f32(gguf, kernels, name, hp.n_heads * hp.head_dim, arena);
                std::snprintf(name, sizeof(name), "blk.%u.attn_k.bias", l);
                lb.k_bias_f32 = bind_vec_f32(gguf, kernels, name, hp.n_kv_heads * hp.head_dim, arena);
                std::snprintf(name, sizeof(name), "blk.%u.attn_v.bias", l);
                lb.v_bias_f32 = bind_vec_f32(gguf, kernels, name, hp.n_kv_heads * hp.eff_v_head_dim(), arena);
            }

            if (lb.is_gdn) {
                std::snprintf(name, sizeof(name), "blk.%u.attn_gate.weight", l);
                if (!bind_resident_tensor(gguf, name, arena, &lb.attn_gate)) {
                    std::snprintf(name, sizeof(name), "blk.%u.ssm_z.weight", l);
                    (void)bind_resident_tensor(gguf, name, arena, &lb.attn_gate);
                }
                std::snprintf(name, sizeof(name), "blk.%u.ssm_alpha.weight", l);
                (void)bind_resident_tensor(gguf, name, arena, &lb.ssm_alpha);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_beta.weight", l);
                (void)bind_resident_tensor(gguf, name, arena, &lb.ssm_beta);

                std::snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.weight", l);
                lb.ssm_conv1d_w_f32 = bind_vec_f32(gguf, kernels, name, 0, arena);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.bias", l);
                lb.ssm_conv1d_b_f32 = bind_vec_f32(gguf, kernels, name, 0, arena);

                std::snprintf(name, sizeof(name), "blk.%u.ssm_a", l);
                lb.ssm_a_f32 = bind_vec_f32(gguf, kernels, name, hp.n_kv_heads, arena);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_dt_bias", l);
                lb.ssm_dt_bias_f32 = bind_vec_f32(gguf, kernels, name, hp.n_kv_heads, arena);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_norm.weight", l);
                lb.ssm_norm_f32 = bind_vec_f32(gguf, kernels, name, hp.eff_v_head_dim(), arena);
            }

            std::snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
            if (!bind_resident_tensor(gguf, name, arena, &lb.wo)) {
                std::snprintf(name, sizeof(name), "blk.%u.ssm_out.weight", l);
                if (!bind_resident_tensor(gguf, name, arena, &lb.wo)) {
                    if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing attn_output/ssm_out on layer %u", l);
                    return false;
                }
            }
            std::snprintf(name, sizeof(name), "blk.%u.attn_output.bias", l);
            lb.o_bias_f32 = bind_vec_f32(gguf, kernels, name, hp.d_model, arena);
        }

        std::snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
        lb.ffn_norm_f32 = bind_vec_f32(gguf, kernels, name, hp.d_model, arena);
        if (!lb.ffn_norm_f32) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing %s", name);
            return false;
        }

        std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", l);
        if (hp.layer_is_moe(l) && bind_resident_tensor(gguf, name, arena, &lb.w_router)) {
            lb.is_moe = true;
            // Optional DeepSeek V3/V4 / GLM-5 / Kimi-K2 Aux-Loss-Free router bias!
            std::snprintf(name, sizeof(name), "blk.%u.exp_probs_b.bias", l);
            lb.router_bias_f32 = bind_vec_f32(gguf, kernels, name, hp.n_experts, arena);
            if (!lb.router_bias_f32) {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.bias", l);
                lb.router_bias_f32 = bind_vec_f32(gguf, kernels, name, hp.n_experts, arena);
            }

            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_shexp.weight", l);
            (void)bind_resident_tensor(gguf, name, arena, &lb.w_gate);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_up_shexp.weight", l);
            (void)bind_resident_tensor(gguf, name, arena, &lb.w_up);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_down_shexp.weight", l);
            (void)bind_resident_tensor(gguf, name, arena, &lb.w_down);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp_shexp.weight", l);
            (void)bind_resident_tensor(gguf, name, arena, &lb.w_shexp_gate_inp);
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

        out_bindings->program[pc++] = BytecodeInst{
            OpCode::LAYER_ATTN_BLOCK,
            static_cast<uint16_t>((lb.is_gdn ? 1u : 0u) | (lb.is_mla ? 2u : 0u)),
            l
        };
        out_bindings->program[pc++] = BytecodeInst{
            lb.is_moe ? OpCode::LAYER_MOE_FFN : OpCode::LAYER_DENSE_FFN, 0, l
        };
    }

    out_bindings->program[pc++] = BytecodeInst{OpCode::FINAL_LOGITS, 0, 0};
    out_bindings->program[pc++] = BytecodeInst{OpCode::HALT, 0, 0};
    out_bindings->n_insts       = pc;
    return true;
}

} // namespace moksha
