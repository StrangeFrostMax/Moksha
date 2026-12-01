#ifndef MOKSHA_GGUF_ARCH_REGISTRY_H
#define MOKSHA_GGUF_ARCH_REGISTRY_H

#include "src/gguf/gguf_reader.h"

namespace moksha {

enum class ActKind : uint8_t {
    SWIGLU = 0, // silu(gate) * up
    RELU2  = 1, // max(0, up)^2 (e.g. Nemotron-H / ReluLLaMA — exact-zero friendly!)
    GELU   = 2  // gelu(gate) * up (e.g. Gemma2)
};

enum class RouterFunc : uint8_t {
    SOFTMAX = 0,
    SIGMOID = 1
};

struct ModelHParams {
    char       arch[32];
    uint32_t   n_vocab;
    uint32_t   n_layers;
    uint32_t   d_model;
    uint32_t   n_heads;
    uint32_t   n_kv_heads;
    uint32_t   head_dim;
    uint32_t   n_ff;                // Dense / shared-expert FFN intermediate width
    uint32_t   n_ff_exp;            // Per-routed-expert FFN intermediate width
    uint32_t   n_experts;           // 0 for dense models
    uint32_t   n_experts_used;      // top_k routed experts per token
    uint32_t   n_shared_experts;    // Always-on shared experts
    uint32_t   n_dense_lead_layers; // Leading dense MLP layers before MoE starts (e.g. DeepSeek)
    uint32_t   swa_window;          // 0 = full causal attention; >0 = Sliding Window Attention
    uint32_t   gdn_layer_stride;    // 0 = none; e.g. 4 = every 4th layer uses Gated DeltaNet state
    float      rms_eps;
    float      rope_freq_base;
    float      router_weight_scale;
    bool       router_norm_topk;
    bool       rope_neox;
    bool       tie_word_embeddings;
    bool       has_mtp_head;
    ActKind    act_kind;
    RouterFunc router_func;

    bool is_moe() const noexcept { return n_experts > 1 && n_experts_used > 0; }
    bool layer_is_moe(uint32_t l) const noexcept {
        return is_moe() && (l >= n_dense_lead_layers);
    }
};

bool parse_model_hparams(const GgufReader& gguf, ModelHParams* out_hp) noexcept;

} // namespace moksha

#endif // MOKSHA_GGUF_ARCH_REGISTRY_H
