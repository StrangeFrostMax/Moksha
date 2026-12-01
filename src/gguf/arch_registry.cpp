#include "src/gguf/arch_registry.h"
#include <cstdio>
#include <cstring>

namespace moksha {

namespace {

bool get_arch_u32(const GgufReader& g, const char* arch, const char* suffix, uint32_t* out) noexcept {
    char key[128];
    std::snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    return g.get_u32(key, out);
}

bool get_arch_f32(const GgufReader& g, const char* arch, const char* suffix, float* out) noexcept {
    char key[128];
    std::snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    return g.get_f32(key, out);
}

bool get_arch_bool(const GgufReader& g, const char* arch, const char* suffix, bool* out) noexcept {
    char key[128];
    std::snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    return g.get_bool(key, out);
}

} // namespace

bool parse_model_hparams(const GgufReader& gguf, ModelHParams* out_hp) noexcept {
    if (!out_hp) return false;
    std::memset(out_hp, 0, sizeof(ModelHParams));

    GgufStrView arch_sv{};
    if (!gguf.get_str("general.architecture", &arch_sv) || arch_sv.len == 0 || arch_sv.len >= 31) {
        return false;
    }
    std::memcpy(out_hp->arch, arch_sv.ptr, static_cast<size_t>(arch_sv.len));
    out_hp->arch[arch_sv.len] = '\0';
    const char* a = out_hp->arch;

    if (!get_arch_u32(gguf, a, "block_count", &out_hp->n_layers) ||
        !get_arch_u32(gguf, a, "embedding_length", &out_hp->d_model) ||
        !get_arch_u32(gguf, a, "attention.head_count", &out_hp->n_heads)) {
        return false;
    }

    if (!get_arch_u32(gguf, a, "attention.head_count_kv", &out_hp->n_kv_heads)) {
        out_hp->n_kv_heads = out_hp->n_heads;
    }
    if (!get_arch_u32(gguf, a, "attention.key_length", &out_hp->head_dim)) {
        out_hp->head_dim = out_hp->d_model / out_hp->n_heads;
    }

    (void)get_arch_u32(gguf, a, "feed_forward_length", &out_hp->n_ff);
    (void)get_arch_u32(gguf, a, "expert_feed_forward_length", &out_hp->n_ff_exp);
    (void)get_arch_u32(gguf, a, "expert_count", &out_hp->n_experts);
    (void)get_arch_u32(gguf, a, "expert_used_count", &out_hp->n_experts_used);
    (void)get_arch_u32(gguf, a, "expert_shared_count", &out_hp->n_shared_experts);
    (void)get_arch_u32(gguf, a, "leading_dense_block_count", &out_hp->n_dense_lead_layers);
    (void)get_arch_u32(gguf, a, "attention.sliding_window", &out_hp->swa_window);
    (void)get_arch_u32(gguf, a, "ssm.gdn_layer_stride", &out_hp->gdn_layer_stride);

    if (out_hp->is_moe() && out_hp->n_ff_exp == 0) {
        out_hp->n_ff_exp = out_hp->n_ff;
    }

    out_hp->rms_eps = 1e-5f;
    (void)get_arch_f32(gguf, a, "attention.layer_norm_rms_epsilon", &out_hp->rms_eps);
    out_hp->rope_freq_base = 10000.0f;
    (void)get_arch_f32(gguf, a, "rope.freq_base", &out_hp->rope_freq_base);
    out_hp->router_weight_scale = 1.0f;
    (void)get_arch_f32(gguf, a, "expert_weights_scale", &out_hp->router_weight_scale);

    out_hp->router_norm_topk = true;
    (void)get_arch_bool(gguf, a, "expert_weights_norm", &out_hp->router_norm_topk);

    // Architecture-specific defaults
    const bool is_qwen     = (std::strncmp(a, "qwen", 4) == 0);
    const bool is_deepseek = (std::strncmp(a, "deepseek", 8) == 0);
    const bool is_nemotron = (std::strncmp(a, "nemotron", 8) == 0);
    const bool is_gemma    = (std::strncmp(a, "gemma", 5) == 0);

    out_hp->rope_neox = is_qwen || is_nemotron;
    (void)get_arch_bool(gguf, a, "rope.neox_style", &out_hp->rope_neox);

    out_hp->act_kind = is_nemotron ? ActKind::RELU2 : (is_gemma ? ActKind::GELU : ActKind::SWIGLU);
    uint32_t act_override = 0;
    if (get_arch_u32(gguf, a, "ffn.activation", &act_override) && act_override <= 2) {
        out_hp->act_kind = static_cast<ActKind>(act_override);
    }

    out_hp->router_func = is_deepseek ? RouterFunc::SIGMOID : RouterFunc::SOFTMAX;
    uint32_t gfunc = 0;
    if (get_arch_u32(gguf, a, "expert_gating_func", &gfunc)) {
        out_hp->router_func = (gfunc == 2) ? RouterFunc::SIGMOID : RouterFunc::SOFTMAX;
    }

    // Determine n_vocab from token_embd.weight or tokenizer.ggml.tokens
    const GgufTensorInfo* embd = gguf.find_tensor("token_embd.weight");
    if (!embd) return false;
    out_hp->n_vocab = static_cast<uint32_t>(embd->ne[1]);
    (void)get_arch_u32(gguf, a, "vocab_size", &out_hp->n_vocab);

    out_hp->tie_word_embeddings = (gguf.find_tensor("output.weight") == nullptr);
    out_hp->has_mtp_head        = (gguf.find_tensor("mtp.proj.weight") != nullptr);

    return (out_hp->n_vocab > 0 && out_hp->d_model > 0 && out_hp->n_heads > 0 &&
            out_hp->n_kv_heads > 0 && (out_hp->n_heads % out_hp->n_kv_heads == 0));
}

} // namespace moksha
