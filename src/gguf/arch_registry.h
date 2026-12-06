#ifndef MOKSHA_GGUF_ARCH_REGISTRY_H
#define MOKSHA_GGUF_ARCH_REGISTRY_H

#include "src/gguf/gguf_reader.h"

namespace moksha {

enum class ActKind : uint8_t {
    SWIGLU     = 0, // silu(gate) * up
    RELU2      = 1, // max(0, up)^2 (Nemotron-H / FLINT MoE — exact-zero Track A friendly!)
    GELU       = 2, // gelu(gate) * up (Gemma 2 / 3 / 4)
    SWIGLU_OAI = 3  // clamped SwiGLU (GPT-OSS)
};

enum class RouterFunc : uint8_t {
    SOFTMAX = 0,
    SIGMOID = 1
};

// ArchFamily is a NAMING label for logs, telemetry and chat-template selection.
//
// It is NOT a dispatch key, and it was read as one: `grep -c 'family'` showed 20
// assignments and zero reads outside this file, so a reader (and an earlier review of
// mine) reasonably concluded Qwen3.8 had dedicated handling. It has a dedicated LABEL.
// Behaviour comes from the flags set beside each assignment -- rope_neox, has_qk_norm,
// gdn_layer_stride, gdn_tiled_kv_heads, zero_centered_rmsnorm -- and a family member
// with no flags behind it is a name, not support.
//
// Adding a member here does NOT make an architecture work. test_gateAL_family_is_not_dispatch
// asserts this property: an arch may be registered without gaining behaviour, and the
// flags are what a gate must pin.
enum class ArchFamily : uint8_t {
    UNKNOWN         = 0,
    LLAMA_DENSE     = 1,
    MIXTRAL         = 2,
    QWEN2_MOE       = 3,
    QWEN3_MOE       = 4,
    QWEN3_NEXT      = 5,  // Qwen3-Next / Qwen3.5-MoE hybrid Gated DeltaNet + MoE
    QWEN3_8_FLASH   = 6,  // Qwen 3.8 Flash: 3:1 Gated DeltaNet + causal conv1d + QK-Norm/Partial-RoPE + MoE
    DEEPSEEK_V2_3   = 7,  // DeepSeek-V2 / V3 / R1 (MLA + Aux-Loss-Free Bias MoE)
    DEEPSEEK_V4     = 8,  // DeepSeek-V4 / V4.1 (Enhanced MLA + Group-Limited Bias MoE + Native MTP)
    FLINT_MOE       = 9,  // FLINT MoE (Null-Expert / Confidence-Threshold / Top-P Adaptive-K + ReLU2/SwiGLU)
    LLAMA4_MOE      = 10, // Llama-4 Scout / Maverick (iRoPE NoPE stride + Sigmoid MoE)
    KIMI_K2         = 11, // Moonshot Kimi-K2 (MLA + Ultra-Sparse Bias MoE)
    GLM_MOE         = 12, // GLM-4.5 / GLM-5 MoE (Partial RoPE + QK-Norm + Sigmoid Bias MoE + MTP)
    MINIMAX_MOE     = 13, // MiniMax-M1 / M2 (7:1 Hybrid Linear GDN + Full Attention MoE)
    GPT_OSS         = 14, // GPT-OSS 20B / 120B (SWA + Clamped SwiGLU MoE)
    NEMOTRON_H      = 15, // Nemotron-H Hybrid SSM/GDN + ReLU2 MoE
    GEMMA3_4        = 16, // Gemma 2 / 3 / 4 (Interleaved SWA + Global RoPE + GeGLU)
    INTELLIGENT_MOE = 17, // Step-3.5-Flash, Dots.llm1, Hunyuan-MoE, Ernie-4.5-MoE, MiMo-MoE, OLMoE, Granite-MoE
    QWEN35          = 18, // Qwen 3.5 Dense Hybrid (3:1 Gated DeltaNet + Full Attention + Bonsai Hadamard + NextN MTP)
    QWEN35_MOE      = 19, // Qwen 3.5 MoE Hybrid (3:1 Gated DeltaNet + Full Attention + Sparse MoE + NextN MTP)
    FALCON_H1       = 20  // Falcon-H1 / parallel attention + Mamba-2 hybrid
};

enum class LayerAttnKind : uint8_t {
    FULL_ATTENTION = 0,
    SLIDING_WINDOW = 1,
    GATED_DELTANET = 2, // Qwen 3.8 Flash / Qwen3-Next / MiniMax / Nemotron linear delta-rule state
    MLA_ATTENTION  = 3, // DeepSeek V2/V3/V4/V4.1 & Kimi-K2 Multi-Head Latent Attention
    // Falcon-H1 / Nemotron-H style PARALLEL hybrid: this layer runs full attention AND a
    // Mamba-2 selective scan, and ADDS the two outputs before the shared FFN. Unlike
    // GATED_DELTANET this is not alternative-to-attention -- it is in addition to it, so
    // the layer binds both tensor sets and no tensor-name fallback between them applies.
    ATTN_AND_MAMBA2 = 4
};

struct LayerSpec {
    LayerAttnKind attn_kind      = LayerAttnKind::FULL_ATTENTION;
    bool          is_moe         = false;
    bool          use_rope       = true; // False on GDN layers and Llama-4 iRoPE global NoPE layers
    // Parallel hybrid companion. A layer is Mamba-2 iff attn_kind == ATTN_AND_MAMBA2; this
    // flag exists separately so the SSM geometry can be carried without implying the
    // layer REPLACES attention, which is what GATED_DELTANET means.
    bool          has_mamba2     = false;
    uint32_t      sliding_window = 0;    // 0 = full causal attention
    // Row count of this layer's attn_qkv (q+k+v) projection, as declared by
    // <arch>.attention.key_length / value_length or the head counts. Populated by every
    // arch that publishes those keys and used ONLY to cross-check the split point of a
    // fused attn_qkv_gate tensor -- 0 means "not declared", and code that only needs
    // the split then refuses rather than assumes. See gdn_fused_qkv_split().
    uint32_t      qkv_rows       = 0;
};

// PrismML Bonsai online Sylvester Walsh-Hadamard rotation metadata (v1 / v2)
struct PrismHadamardSpec {
    static constexpr uint32_t kMaxSignWidths = 16;

    bool               enabled                 = false;
    uint32_t           version                 = 0;     // 1 or 2
    bool               tied_output             = false; // true iff version == 2
    uint32_t           block_size              = 0;     // Power-of-2 Sylvester block width (e.g. 128, 256, 512)
    bool               explicit_signs          = false; // false = "identity", true = "explicit"
    bool               gdn_v_grouped           = false; // Permute tiled -> grouped V heads before ssm_out FWHT
    uint32_t           n_sign_widths           = 0;
    uint32_t           sign_widths[kMaxSignWidths]{};
    const int32_t*     sign_ptrs[kMaxSignWidths]{};     // Points into immutable GGUF header sign_values array
    const GgufKvEntry* weight_names_kv         = nullptr;
    const GgufKvEntry* inverse_weight_names_kv = nullptr;

    const int32_t* find_signs(uint32_t width) const noexcept {
        if (!enabled || !explicit_signs) return nullptr;
        for (uint32_t i = 0; i < n_sign_widths; ++i) {
            if (sign_widths[i] == width) return sign_ptrs[i];
        }
        return nullptr;
    }
};

struct ModelHParams {
    static constexpr uint32_t kMaxLayers = 256;

    // A LABEL, not a dispatch key -- see the note above the enum. 20 assignments, 0 reads
    // outside arch_registry.cpp. Never branch on this to decide behaviour; use the flags.
    ArchFamily family              = ArchFamily::UNKNOWN;
    char       arch[48]            = {0};
    // Filled in when parse_model_hparams() rejects a file for a STRUCTURAL reason
    // (a half-populated block, or an architecture this engine does not implement).
    // Empty on success. The engine copies this into its own last_error so the caller
    // learns *which* tensor is missing instead of just "unsupported".
    char       contract_error[352] = {0};
    char       model_name[96]      = {0};  // <general.name>, for refuse-message detail
    uint32_t   n_vocab             = 0;
    uint32_t   n_ctx_train         = 4096;
    // <tokenizer.ggml.add_bos_token>. Defaults TRUE because that is what every
    // checkpoint that omits the key has meant historically. It is NOT always true:
    // Bitnet-SmolLM-135M declares false, and its bos_token_id is 1 = <|im_start|>, a
    // CHAT marker. Prepending that to a raw completion prompt conditions the model on
    // a conversational turn it was not asked for, and it changed the output completely.
    // Nothing read this key before, so the CLI always prepended.
    bool       add_bos_token       = true;
    uint32_t   n_layers            = 0;
    uint32_t   d_model             = 0;
    uint32_t   n_heads             = 0;
    uint32_t   n_kv_heads          = 0;
    uint32_t   head_dim            = 0; // Q/K head dim (or qk_nope_head_dim + qk_rope_head_dim for MLA)
    uint32_t   v_head_dim          = 0; // V head dim (defaults to head_dim; e.g. 128 vs 192 in DeepSeek V4 MLA!)
    uint32_t   rope_dim            = 0; // Partial RoPE dims <= head_dim (e.g. 64 on Qwen 3.8 Flash / GLM-4.5)
    uint32_t   n_ff                = 0; // Dense / shared-expert FFN intermediate width
    uint32_t   n_ff_exp            = 0; // Per-routed-expert FFN intermediate width

    // Multi-Head Latent Attention (MLA: DeepSeek V2/V3/V4/V4.1, Kimi-K2)
    bool       use_mla             = false;
    uint32_t   q_lora_rank         = 0; // 0 = direct Q projection
    uint32_t   kv_lora_rank        = 0; // e.g. 512 on DeepSeek V3/V4
    uint32_t   qk_nope_head_dim    = 0; // e.g. 128
    uint32_t   qk_rope_head_dim    = 0; // e.g. 64

    // Gated DeltaNet (Qwen 3.8 Flash / Qwen 3.5 / Qwen3-Next / MiniMax)
    uint32_t   gdn_layer_stride    = 0; // e.g. 4 => 3 GDN layers + 1 Full Attention layer (0 = none)
    uint32_t   gdn_conv_kernel     = 4; // Causal short conv1d width (default 4)
    uint32_t   ssm_d_inner         = 0; // <arch>.ssm.inner_size
    uint32_t   ssm_d_state         = 0; // <arch>.ssm.state_size
    uint32_t   ssm_dt_rank         = 0; // <arch>.ssm.time_step_rank (V-head count in Qwen 3.5 / Qwen3-Next)
    uint32_t   ssm_n_group         = 0; // <arch>.ssm.group_count (QK-head count in Qwen 3.5 / Qwen3-Next)
    bool       gdn_tiled_kv_heads  = false; // true on Qwen 3.5 / Qwen 3.5 MoE: kv_h = v_h % n_k
    uint32_t   nextn_predict_layers = 0;    // Native Qwen 3.5 / DeepSeek NextN MTP block count
    // Decoder layers, EXCLUDING any NextN/MTP block that block_count counts in. Equal
    // to n_layers unless the file declares nextn_predict_layers, in which case
    // block_count is N + nextn and only this many blocks carry decoder weights.
    // Everything that iterates layers wants n_layers; anything that must not plan a
    // layer for the MTP head wants this.
    uint32_t   n_main_layers        = 0;

    // ------------------------------------------------------------------------
    // FUSED (row-stacked) GDN projections.
    //
    // llama.cpp's convert_hf_to_gguf.py merges same-input matmuls on every linear
    // attention layer before writing (_SHARED_INPUT_MERGES in conversion/qwen.py):
    //
    //   blk.N.attn_qkv_gate.weight = [attn_qkv | attn_gate]   rows = q+k+v+z
    //   blk.N.ssm_beta_alpha.weight = [ssm_beta | ssm_alpha]  rows = 2 x n_v
    //   blk.N.attn_qkvz.weight      = [q | k | v | z]         (Qwen3-Next)
    //   blk.N.ssm_ba.weight         = [beta | alpha]          (Qwen3-Next, per-K-group)
    //
    // A converter merge, not a format feature: GGUF blocks never straddle a row, so
    // each fused tensor is exactly its halves concatenated and can be taken apart as
    // row ranges of ONE buffer with no copy and no dequantisation. Files converted
    // before the merge, and re-quantisations of them, keep the split names -- so both
    // layouts must load, and neither is "the newer one".
    //
    // These hold the ROW COUNT of each half; 0 means the tensor was not found and the
    // split names are expected instead. attn_qkv_gate splits at gdn_fused_qkv_rows;
    // ssm_beta_alpha is half each.
    uint32_t   gdn_fused_qkv_rows  = 0; // [0, n) is attn_qkv, [n, end) is attn_gate
    uint32_t   gdn_fused_ba_rows   = 0; // beta then alpha, half each -- contiguous
    uint32_t   gdn_ba_interleaved_rows = 0; // ssm_ba: beta/alpha interleaved per K group
    bool       gdn_has_fused_ssm_in = false; // ssm_in already spans q|k|v|z in one tensor

    // Zero-centered RMSNorm: the stored weight is a RESIDUAL, so the effective gain is
    // (1 + w) rather than w. Qwen3.8-Next states this is used on every RMSNorm in the
    // model ("Following Qwen3-Next, we adopt zero-centered RMSNorm to constrain the
    // growth of RMSNorm weights", arXiv:2608.30320 Sec. 2.1.1).
    //
    // Getting this wrong does not crash and does not produce garbage: a checkpoint
    // trained with (1 + w) and evaluated with w produces a smooth, plausible, WRONG
    // model -- the same failure mode as the Falcon-H1 attn_norm gain. It therefore has
    // to be an explicit, asserted property rather than an assumption either way.
    bool       zero_centered_rmsnorm = false;

    // Which RMSNorm sites the flag applies to. The paper says "all", but the GDN
    // internal ssm_norm and the MLA latent norms are separate code paths, so the
    // in-model norm (pre-attention, pre-FFN, output) and the per-head QK norms are
    // switched independently and can be enabled from a checkpoint's evidence.
    bool       zcr_apply_block_norm = true;  // pre-attention / pre-FFN / final output norm
    bool       zcr_apply_qk_norm    = true;  // per-head QK norms

    // Mamba-2 selective scan (Falcon-H1, Nemotron-H). Distinct from the GDN delta rule
    // above: this is S_t = exp(softplus(dt_t) * A) * S_{t-1} + dt_t * x_t (x) B_t with a
    // read-out y_t = <S_t, C_t> + D * x_t -- a decay/add model, not a rank-1 correction.
    // The GDN kernels cannot stand in for it, which is why it has its own state.
    uint32_t   mamba2_d_inner       = 0; // <arch>.ssm.inner_size
    uint32_t   mamba2_d_state       = 0; // <arch>.ssm.state_size
    uint32_t   mamba2_n_head        = 0; // <arch>.ssm.time_step_rank
    uint32_t   mamba2_n_group       = 0; // <arch>.ssm.group_count
    uint32_t   mamba2_d_conv        = 4; // <arch>.ssm.conv_kernel
    float      mamba2_norm_eps      = 0.0f; // <arch>.ssm.norm_eps (0 = use rms_eps)

    // MoE geometry & next-gen intelligent routing
    uint32_t   n_experts           = 0; // Real routed experts per MoE layer (0 for dense)
    uint32_t   n_experts_used      = 0; // Max top_k routed experts per token
    uint32_t   n_shared_experts    = 0; // Always-on shared experts
    uint32_t   n_dense_lead_layers = 0; // Leading dense MLP layers before MoE starts (DeepSeek V3/V4, GLM-5)
    uint32_t   n_expert_groups     = 1; // DeepSeek V3/V4 group/node-limited top-K routing
    uint32_t   topk_group          = 1; // Number of active expert groups per token

    // FLINT MoE & adaptive variable-K routing
    uint32_t   n_null_experts        = 0;    // Zero-compute sink experts (FLINT MoE)
    float      router_prob_threshold = 0.0f; // Minimum expert probability to execute (adaptive K <= top_k)
    float      router_top_p          = 1.0f; // Nucleus top-p expert routing cutoff (< 1.0 => adaptive K)

    // Looped Transformer (depth recurrence over shared physical layers)
    uint32_t   loop_count          = 1; // 1 = standard; N>1 = run the stack N times over same weights
    uint32_t   loop_mid_layers     = 0; // 0 = whole stack; >0 = loop only the first N layers

    // Attention & activation controls
    uint32_t   swa_window          = 0; // 0 = full causal attention; >0 = Sliding Window Attention
    uint32_t   no_rope_stride      = 0; // Llama-4 iRoPE: every Nth layer skips RoPE (NoPE)
    float      rms_eps             = 1e-5f;
    float      rope_freq_base      = 10000.0f;
    float      rope_freq_scale     = 1.0f;
    float      router_weight_scale = 1.0f;
    float      swiglu_limit        = 7.0f;
    bool       router_norm_topk    = true;
    bool       rope_neox           = false;
    bool       has_qk_norm         = false;
    bool       shared_expert_gated = false; // Qwen 3.8 Flash / Qwen3-Next sigmoid gate on shared expert
    bool       tie_word_embeddings = false;
    bool       has_mtp_head        = false;
    ActKind    act_kind            = ActKind::SWIGLU;
    RouterFunc router_func         = RouterFunc::SOFTMAX;
    PrismHadamardSpec hadamard{};

    LayerSpec  layers[kMaxLayers]{};

    bool is_moe() const noexcept { return n_experts > 1 && n_experts_used > 0; }
    bool layer_is_moe(uint32_t l) const noexcept {
        return (l < n_layers) ? layers[l].is_moe : (is_moe() && (l >= n_dense_lead_layers));
    }
    bool layer_is_gdn(uint32_t l) const noexcept {
        return (l < n_layers) && (layers[l].attn_kind == LayerAttnKind::GATED_DELTANET);
    }
    bool layer_is_mamba2(uint32_t l) const noexcept {
        return (l < n_layers) && layers[l].has_mamba2;
    }
    bool layer_is_mla(uint32_t l) const noexcept {
        return (l < n_layers) && (layers[l].attn_kind == LayerAttnKind::MLA_ATTENTION);
    }
    uint32_t eff_v_head_dim() const noexcept { return v_head_dim ? v_head_dim : head_dim; }
    uint32_t gdn_n_k_heads() const noexcept { return ssm_n_group ? ssm_n_group : n_kv_heads; }
    uint32_t gdn_n_v_heads() const noexcept { return ssm_dt_rank ? ssm_dt_rank : n_heads; }
    uint32_t gdn_k_head_dim() const noexcept { return ssm_d_state ? ssm_d_state : head_dim; }
    uint32_t gdn_v_head_dim() const noexcept {
        if (ssm_d_inner && ssm_dt_rank) return ssm_d_inner / ssm_dt_rank;
        return ssm_d_state ? ssm_d_state : eff_v_head_dim();
    }

    // End of the attn_qkv half inside a fused attn_qkv_gate tensor, in ROWS.
    //
    // This has to be derived rather than assumed: the fused row count alone does not
    // say where the boundary is. q+k+v+z and (q+k+v)+z are both self-consistent
    // readings of the same number, and they differ -- picking the wrong one gives a
    // correctly-shaped gate built from q rows. So the declaration is cross-checked:
    // llm.cpp knows the q/k/v widths of its own attention layers, and every one of
    // them must agree. Returns 0 when they do not, which makes the caller fall back
    // to the split names instead of guessing.
    uint32_t gdn_fused_qkv_split() const noexcept {
        if (gdn_fused_qkv_rows == 0) return 0;
        uint32_t qkv = 0;
        bool seen = false;
        for (uint32_t l = 0; l < n_layers; ++l) {
            if (!layer_is_gdn(l)) continue;
            const uint32_t width = layers[l].qkv_rows;
            if (width == 0) return 0;              // undeclared -> cannot confirm
            if (seen && width != qkv) return 0;    // layers disagree -> heterogeneous
            qkv  = width;
            seen = true;
        }
        if (!seen) return 0;
        if (qkv >= gdn_fused_qkv_rows) return 0;
        // The remainder must be exactly the gate width, or this is not that layout.
        if (gdn_fused_qkv_rows - qkv != gdn_n_v_heads() * gdn_v_head_dim()) return 0;
        return qkv;
    }
};

bool parse_model_hparams(const GgufReader& gguf, ModelHParams* out_hp) noexcept;

} // namespace moksha

#endif // MOKSHA_GGUF_ARCH_REGISTRY_H
