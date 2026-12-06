#include "src/gguf/arch_registry.h"
#include <cstdio>
#include <cstring>

namespace moksha {

namespace {

bool str_eq(const char* a, const char* b) noexcept {
    return std::strcmp(a, b) == 0;
}

bool str_starts(const char* s, const char* prefix) noexcept {
    return std::strncmp(s, prefix, std::strlen(prefix)) == 0;
}

bool str_contains(const char* s, const char* needle) noexcept {
    return std::strstr(s, needle) != nullptr;
}

void make_key(char* dst, size_t cap, const char* arch, const char* suffix) noexcept {
    std::snprintf(dst, cap, "%s.%s", arch, suffix);
}

uint32_t get_u32_or(const GgufReader& gguf, const char* key, uint32_t def_val) noexcept {
    uint32_t v = 0;
    return gguf.get_u32(key, &v) ? v : def_val;
}

float get_f32_or(const GgufReader& gguf, const char* key, float def_val) noexcept {
    float v = 0.0f;
    return gguf.get_f32(key, &v) ? v : def_val;
}

bool get_bool_or(const GgufReader& gguf, const char* key, bool def_val) noexcept {
    bool v = false;
    return gguf.get_bool(key, &v) ? v : def_val;
}

bool layer_tensor_exists(const GgufReader& gguf, uint32_t l, const char* suffix) noexcept {
    char name[96];
    std::snprintf(name, sizeof(name), "blk.%u.%s", l, suffix);
    return gguf.find_tensor(name) != nullptr;
}

// ----------------------------------------------------------------------------
// Layer tensor contracts: "if you have THIS, you must also have THESE".
//
// WHY THIS EXISTS
//
// A checkpoint that is missing one tensor of a block used to fail with a clear
// message, because the binder asks for that tensor by name. The dangerous case is
// the mirror image: a checkpoint carrying a whole *sub-block* that the selected
// architecture never executes. Nothing asks for those tensors, so nothing fails --
// they are simply bound into the arena and ignored, and the model answers with
// half its layers' sequence mixing removed.
//
// Measured case: a `falcon-h1` file (not a registered architecture) fell through to
// the MIXTRAL default. `layer_is_gdn()` was therefore false on all 24 layers, so the
// 168 `ssm_*` tensors its hybrid blocks need were never executed, and `ssm_out` was
// used as the attention output projection. The run was fluent and fast, and produced
// BYTE-IDENTICAL output with all 168 SSM payloads zeroed. No existing check could
// see it.
//
// The rule below is architecture-independent on purpose. It does not need to know
// what a model is called: it only needs to notice that a block presents part of an
// attention layer (or part of a recurrent layer) and ask for the rest of that block.
// ----------------------------------------------------------------------------
struct TensorContract {
    const char*            trigger;    // present  =>  ...
    const char* const*     required;   // ...all of these must be present too
    uint32_t               n_required;
    const char*            why;
};

// NOTE: `attn_norm.weight` was in this list and has been REMOVED. It was wrong.
//
// ighoshsubho/Bitnet-SmolLM-135M (the base of mradermacher's Bitnet-SmolLM-135M GGUFs)
// declares exactly 66,065,664 parameters: embeddings + 6 layers of attention and FFN
// projections + SEVEN 768-wide norm vectors, which are the six ffn_norm and one
// output_norm. There is no pre-attention gain in the checkpoint at all -- it was never
// trained -- so demanding one rejected a file whose publisher shipped it complete.
//
// Reconstructing that gain as 1.0 is not a guess: the measured ffn_norm values sit at
// mean 1.0006 / std 0.0075, i.e. essentially their initialisation, while output_norm is
// at 1.24. The absent gains never moved, so 1.0 is their value. The binder substitutes
// it and warns; see compile_single_layer in vm/bytecode.cpp.
//
// What this list still has to mean is "no block may be half-populated in a way that
// cannot be evaluated". A constant unit gain can be evaluated exactly, so it is no
// longer a contract violation. Output projections and FFN stacks cannot, and remain
// checked by the contracts below and by the binder.
// Only `attn_output.weight` is universal. `attn_v.weight` is NOT: MLA architectures
// (DeepSeek V2/V3/V4, Kimi-K2) compress V into the latent, so demanding it rejected a
// valid Kimi-K2 file. That was caught by Gate C within one run -- which is the argument
// for keeping this list scoped to what is genuinely unevaluable when absent.
static const char* const kAttnRequires[]   = {"attn_output.weight"};
// Deliberately excludes `ssm_alpha.weight` and `ssm_norm.weight`: both are TENSOR_NOT_REQUIRED
// in upstream llama.cpp's falcon-h1 loader, and this exact checkpoint (which upstream runs
// and answers with) has neither. Demanding them rejected a valid file. What remains is the
// set without which a recurrent block genuinely cannot be evaluated at all.
static const char* const kSsmRequires[]    = {"ssm_conv1d.weight", "ssm_a", "ssm_out.weight"};

// The same recurrent contract written in the FUSED spellings, where attn_qkv is not a
// separate tensor at all but the first band of attn_qkv_gate / attn_qkvz.
//
// This is load-bearing, not tidiness: the contract above TRIGGERS on "ssm_in.weight",
// which a fused file does not have, so a fused layer skipped the check entirely -- and
// the fused layout is the one current converters write. Leaving it out would mean the
// structural check silently covers the older layout only.
//
// `ssm_out.weight` is genuinely absent from qwen35 files (the GDN output projection is
// spelled attn_output there, and the binder already accepts either), so it is NOT
// required in the fused contract. Requiring it would reject every real Qwen3.5/3.8
// checkpoint -- the same mistake the comment above kSsmRequires records for ssm_alpha.
static const char* const kSsmFusedRequires[] = {"ssm_conv1d.weight", "ssm_a"};

static const TensorContract kLayerContracts[] = {
    // Attention without its pre-norm cannot be computed: the residual stream entering
    // Q/K/V would be un-normalised. No implemented architecture does this.
    {"attn_q.weight", kAttnRequires, 1,
     "attention present without its value or output projection"},
    // A recurrent (SSM/GDN) block needs its convolution, decay, state, norm and output
    // projection together. Any subset means the layer is structurally incomplete.
    //
    // NOTE: this does not by itself prove a registered architecture actually *runs* the
    // SSM path -- that is a property of the selected family. It does guarantee the file
    // is not silently half-populated.
    {"ssm_in.weight", kSsmRequires, 3,
     "recurrent block present but incomplete"},
    {"attn_qkv_gate.weight", kSsmFusedRequires, 2,
     "recurrent block present but incomplete (fused layout)"},
    {"attn_qkvz.weight", kSsmFusedRequires, 2,
     "recurrent block present but incomplete (fused layout)"},
};

} // namespace

bool parse_model_hparams(const GgufReader& gguf, ModelHParams* out_hp) noexcept {
    if (!out_hp) return false;
    *out_hp = ModelHParams{};

    GgufStrView arch_sv{};
    if (!gguf.get_str("general.architecture", &arch_sv) || !arch_sv.ptr ||
        arch_sv.len == 0 || arch_sv.len >= sizeof(out_hp->arch) - 1) {
        return false;
    }
    std::memcpy(out_hp->arch, arch_sv.ptr, static_cast<size_t>(arch_sv.len));
    out_hp->arch[arch_sv.len] = '\0';
    const char* arch = out_hp->arch;

    char model_name[96] = {0};
    GgufStrView name_sv{};
    if (gguf.get_str("general.name", &name_sv) && name_sv.ptr && name_sv.len > 0) {
        const size_t n = (name_sv.len < 95) ? static_cast<size_t>(name_sv.len) : 95;
        std::memcpy(model_name, name_sv.ptr, n);
        model_name[n] = '\0';
    }

    // ------------------------------------------------------------------------
    // Architecture Family Classification
    // ------------------------------------------------------------------------
    if (str_eq(arch, "qwen3_8_flash") || str_eq(arch, "qwen38flash") || str_eq(arch, "qwen3_8") ||
        (str_starts(arch, "qwen3") && (str_contains(model_name, "3.8") || str_contains(model_name, "Flash")))) {
        out_hp->family           = ArchFamily::QWEN3_8_FLASH;
        out_hp->rope_neox        = true;
        out_hp->has_qk_norm      = true;
        out_hp->gdn_layer_stride = 4; // 3 Gated DeltaNet layers : 1 Full Attention layer
        out_hp->rope_freq_base   = 1000000.0f;
        // "Following Qwen3-Next, we adopt zero-centered RMSNorm to constrain the growth of
        // RMSNorm weights. The same formulation is consistently applied to all other
        // RMSNorm layers used throughout the model." (arXiv:2608.30320, Sec. 2.1.1)
        //
        // Applied to the block norms and the per-head QK norms. NOT applied to the GDN
        // internal ssm_norm or the MLA latent norms: the paper's sentence covers the
        // transformer's RMSNorm layers, and those two are separate recurrences whose
        // normalisation the paper does not discuss. Left non-zc deliberately rather than
        // extrapolated -- if a checkpoint says otherwise, zcr_apply_* switches them.
        out_hp->zero_centered_rmsnorm = true;
        out_hp->zcr_apply_block_norm  = true;
        out_hp->zcr_apply_qk_norm     = true;
    } else if (str_eq(arch, "qwen35") || str_eq(arch, "qwen3_5")) {
        out_hp->family             = ArchFamily::QWEN35;
        out_hp->rope_neox          = true;
        out_hp->has_qk_norm        = true;
        out_hp->gdn_layer_stride   = 4;
        out_hp->gdn_tiled_kv_heads = true;
        out_hp->rope_freq_base     = 1000000.0f;
        // Zero-centered RMSNorm, same argument as the QWEN3_8_FLASH block above and
        // the same paper reference (Sec. 2.1.1 says "consistently applied to all other
        // RMSNorm layers used throughout the model").
        //
        // WHY HERE AND NOT ONLY ON qwen3_8_flash: `qwen35` is the architecture string
        // that every published Qwen3.5 AND Qwen3.8-27B GGUF actually declares -- the
        // Qwen3.8-27B census reports general.architecture = qwen35, 64 blocks. The
        // literal string "qwen3_8_flash" is not emitted by any converter. Setting this
        // flag only on the invented name meant the flag never fired on a real file and
        // the gates could not notice, because they build their own arch strings.
        //
        // `moksha.zero_centered_rmsnorm` overrides either way (0 or 1), so a checkpoint
        // that disagrees can be run without a rebuild.
        out_hp->zero_centered_rmsnorm = true;
        out_hp->zcr_apply_block_norm  = true;
        out_hp->zcr_apply_qk_norm     = true;
    } else if (str_eq(arch, "qwen35moe") || str_eq(arch, "qwen3_5_moe")) {
        out_hp->family             = ArchFamily::QWEN35_MOE;
        out_hp->rope_neox          = true;
        out_hp->has_qk_norm        = true;
        out_hp->gdn_layer_stride   = 4;
        out_hp->gdn_tiled_kv_heads = true;
        out_hp->rope_freq_base     = 1000000.0f;
        // Same family, same statement, same paper reference as the qwen35 block above.
        out_hp->zero_centered_rmsnorm = true;
        out_hp->zcr_apply_block_norm  = true;
        out_hp->zcr_apply_qk_norm     = true;
    } else if (str_eq(arch, "qwen3next")) {
        out_hp->family           = ArchFamily::QWEN3_NEXT;
        out_hp->rope_neox        = true;
        out_hp->has_qk_norm      = true;
        out_hp->gdn_layer_stride = 4;
        out_hp->rope_freq_base   = 1000000.0f;
    } else if (str_eq(arch, "qwen2vl")) {
        // The TEXT tower of the Qwen2-VL / Qwen2.5-VL checkpoint. The vision encoder is a
        // separate mmproj file, so what this engine evaluates is an ordinary Qwen2 stack:
        // same tensors, same rope. Refusing it made every published Qwen2.5-VL text
        // conversion unusable for no reason.
        out_hp->family         = ArchFamily::QWEN2_MOE;
        out_hp->rope_neox      = true;
        out_hp->rope_freq_base = 1000000.0f;
    } else if (str_eq(arch, "qwen3vl") || str_eq(arch, "qwen3vlmoe")) {
        // Qwen3-VL text tower, dense and MoE. Qwen3's attention with per-head QK norms;
        // the MoE variant routes experts exactly like qwen3moe.
        //
        // `deepstack` is the one thing here with no counterpart in the dense Qwen3 file:
        // the image embeddings are injected into the residual stream at the first N
        // layers. Those tensors live in the mmproj file, not this one, so their absence
        // costs nothing for text -- and any `deepstack` tensor that IS present in this
        // file would be reported by the tensor audit rather than silently dropped.
        out_hp->family         = ArchFamily::QWEN3_MOE;
        out_hp->rope_neox      = true;
        out_hp->has_qk_norm    = true;
        out_hp->rope_freq_base = 1000000.0f;
    } else if (str_eq(arch, "qwen3moe") || str_eq(arch, "qwen3")) {
        out_hp->family         = ArchFamily::QWEN3_MOE;
        out_hp->rope_neox      = true;
        out_hp->has_qk_norm    = true;
        out_hp->rope_freq_base = 1000000.0f;
    } else if (str_eq(arch, "qwen")) {
        // Qwen v1. The tag is REAL (`LLM_ARCH_QWEN` in llama-arch.cpp) and was missing
        // here, so every Qwen1 checkpoint -- Qwen-7B/14B, the first llama.cpp conversion
        // this project would ever be handed -- was REFUSED as an unknown architecture.
        //
        // What it needs that no other Qwen does: ONE projection, blk.N.attn_qkv.weight,
        // with [q | k | v] stacked on rows and a matching single bias vector. The binder
        // slices it into three row views at load (bytecode.cpp, wq_is_fused_qkv), so the
        // forward pass is the ordinary attention path.
        //
        // Deliberately NOT sharing the qwen2 branch: qwen2 sets rope_freq_base = 1e6,
        // which is a Qwen2 property. Qwen v1 uses the 10000 default, and silently
        // importing the neighbour's value would rotate every position differently.
        out_hp->family         = ArchFamily::QWEN2_MOE;  // plain attention + dense FFN
        out_hp->rope_neox      = true;
        out_hp->rope_freq_base = 10000.0f;
    } else if (str_eq(arch, "qwen2moe") || str_eq(arch, "qwen2")) {
        out_hp->family         = ArchFamily::QWEN2_MOE;
        out_hp->rope_neox      = true;
        out_hp->rope_freq_base = 1000000.0f;
    } else if (str_eq(arch, "deepseek_v4") || str_eq(arch, "deepseek_v4_1") || str_eq(arch, "deepseek4") ||
               (str_starts(arch, "deepseek") && (str_contains(model_name, "V4") || str_contains(model_name, "v4")))) {
        out_hp->family      = ArchFamily::DEEPSEEK_V4;
        out_hp->router_func = RouterFunc::SIGMOID;
    } else if (str_eq(arch, "deepseek32") || str_eq(arch, "deepseek41")) {
        // ------------------------------------------------------------------
        // LASER / sparse attention: REFUSE, do not approximate.
        //
        // `deepseek32` is DeepSeek-V3.2-Exp, and `deepseek41` is V4.1. Both are
        // MLA + MoE whose attention is *sparse by construction*: a lightning indexer
        // scores every past position and only the top-k are attended to. The tensors
        // that implement it are NOT optional decoration:
        //
        //   blk.N.indexer_proj.weight       [n_embd,   indexer_n_head]
        //   blk.N.indexer_attn_k.weight     [n_embd,   indexer_head_size]
        //   blk.N.indexer_attn_q_b.weight   [q_lora,   indexer_n_head*head_size]
        //   blk.N.indexer_k_norm.weight     [indexer_head_size]
        //   blk.N.indexer_k_norm.bias       [indexer_head_size]
        //
        // This engine has no indexer and no sparse KV selection. Before this branch it
        // also had no case for either tag, so BOTH fell into the `deepseek2` prefix
        // match, loaded as an ordinary MLA model, and ran FULL attention over a
        // checkpoint trained to run top-k attention. That is not a slower answer, it is
        // a different function: the model would attend to positions it has learned to
        // ignore, using a KV cache the indexer was supposed to prune.
        //
        // The tensor audit (Gate AN) would name those five tensors per layer, which is
        // why this is visible at all -- but a warning is the wrong instrument for a
        // known-wrong computation. A refused load is recoverable; a confident wrong
        // answer is not. This is the same judgement as `falcon-h1`, made before the file
        // runs rather than after.
        //
        // V4 (no `.1`) is a different architecture and is handled above, not here.
        std::snprintf(out_hp->contract_error, sizeof(out_hp->contract_error),
                      "architecture '%s' uses a lightning indexer to select sparse KV "
                      "(blk.N.indexer_*); this engine computes full attention only, so "
                      "running it would attend to positions the model was trained to "
                      "ignore. Refused rather than approximated -- use llama.cpp for this "
                      "checkpoint", arch);
        return false;
    } else if (str_starts(arch, "deepseek2") || str_starts(arch, "deepseek3") ||
               str_eq(arch, "deepseek")) {
        // V2, V3 and the (invented but harmless) `deepseek3` alias: MLA with FULL
        // attention. V3.2 drops the full attention for an indexer, which is why the two
        // tags that do are refused by the branch above instead of being matched here by
        // prefix -- the prefix match is exactly how `deepseek32` used to run wrong.
        out_hp->family = ArchFamily::DEEPSEEK_V2_3;
        if (str_starts(arch, "deepseek3")) out_hp->router_func = RouterFunc::SIGMOID;
    } else if (str_eq(arch, "flint") || str_eq(arch, "flint_moe") || str_starts(arch, "flint")) {
        out_hp->family      = ArchFamily::FLINT_MOE;
        out_hp->rope_neox   = true;
        out_hp->has_qk_norm = true;
    } else if (str_eq(arch, "llama4")) {
        out_hp->family         = ArchFamily::LLAMA4_MOE;
        out_hp->router_func    = RouterFunc::SIGMOID;
        out_hp->no_rope_stride = 4; // iRoPE: every 4th layer is global NoPE
        out_hp->swa_window     = 8192;
    } else if (str_eq(arch, "kimi_k2") || str_starts(arch, "kimi")) {
        out_hp->family      = ArchFamily::KIMI_K2;
        out_hp->router_func = RouterFunc::SIGMOID;
    } else if (str_eq(arch, "glm4_moe") || str_eq(arch, "glm5_moe") || str_starts(arch, "glm4moe") ||
               str_starts(arch, "glm5")) {
        out_hp->family      = ArchFamily::GLM_MOE;
        out_hp->router_func = RouterFunc::SIGMOID;
        out_hp->has_qk_norm = true;
    } else if (str_starts(arch, "minimax")) {
        out_hp->family           = ArchFamily::MINIMAX_MOE;
        out_hp->rope_neox        = true;
        out_hp->gdn_layer_stride = 8; // MiniMax-M1/M2: 7 linear GDN : 1 Full Attention
    } else if (str_eq(arch, "gpt-oss") || str_eq(arch, "gpt_oss")) {
        out_hp->family       = ArchFamily::GPT_OSS;
        out_hp->act_kind     = ActKind::SWIGLU_OAI;
        out_hp->swiglu_limit = 7.0f;
        out_hp->rope_neox    = true;
    } else if (str_starts(arch, "nemotron")) {
        out_hp->family   = ArchFamily::NEMOTRON_H;
        out_hp->act_kind = ActKind::RELU2;
    } else if (str_starts(arch, "gemma")) {
        out_hp->family    = ArchFamily::GEMMA3_4;
        out_hp->act_kind  = ActKind::GELU;
        out_hp->rope_neox = true;
    } else if (str_eq(arch, "step3_5_flash") || str_starts(arch, "step3") ||
               str_eq(arch, "dots1") || str_starts(arch, "hunyuan") ||
               str_starts(arch, "ernie4_5") || str_starts(arch, "granitemoe") ||
               str_starts(arch, "mimo") || str_starts(arch, "olmoe") || str_starts(arch, "arctic")) {
        out_hp->family    = ArchFamily::INTELLIGENT_MOE;
        out_hp->rope_neox = true;
        if (str_eq(arch, "dots1")) out_hp->router_func = RouterFunc::SIGMOID;
    } else if (str_eq(arch, "falcon-h1") || str_eq(arch, "falcon_h1")) {
        // PARALLEL hybrid: every block runs full attention AND a Mamba-2 selective scan and
        // adds the results. Verified against upstream llama.cpp, which loads this exact
        // checkpoint and answers "The capital of France is Paris." -- so the file is valid
        // and the earlier refusal was ours, not the file's.
        //
        // This is registered only because the Mamba-2 path below actually executes. A name
        // in this chain without a working scan would be precisely the silent-wrong-answer
        // case this function's comment warns about.
        out_hp->family    = ArchFamily::FALCON_H1;
        out_hp->act_kind  = ActKind::SWIGLU; // Falcon-H1 FFN is gate/up/down + SiLU
        out_hp->rope_neox = true;  // "pairs of head values are offset by n_rot/2" (llama-model.cpp)
    } else if (str_eq(arch, "llama") || str_eq(arch, "mistral")) {
        out_hp->family = ArchFamily::LLAMA_DENSE;
    } else if (str_eq(arch, "mixtral")) {
        // Named explicitly. It used to be reached only via the fallthrough below, which
        // meant any unrecognised architecture was silently given Mixtral's layout.
        out_hp->family = ArchFamily::MIXTRAL;
    } else {
        // ------------------------------------------------------------------
        // Unknown architecture: REFUSE.
        //
        // This used to default to ArchFamily::MIXTRAL and carry on. That turned an
        // unreadable checkpoint into a wrong answer rather than an error: `falcon-h1`
        // (a hybrid Mamba2/attention model) fell through here, was treated as
        // MIXTRAL, and therefore had `layer_is_gdn() == false` on every layer. Its
        // 168 `ssm_*` tensors were bound into the arena and never executed, and its
        // SSM output projection was fed into the attention path as `wo`. The run
        // looked completely normal -- fluent text at full speed -- and produced
        // byte-identical output with all 168 SSM tensors' payloads zeroed.
        //
        // A refused load is recoverable. A confident wrong answer is not.
        //
        // Adding an architecture here means asserting that its block structure is the
        // one this engine implements. For a hybrid stack that also means the SSM path
        // has to actually execute -- a name in this chain is not enough on its own.
        //
        // Say WHICH architecture was refused. The CLI printed a bare "Unsupported GGUF
        // architecture", which is indistinguishable from a malformed file; a measured
        // `falcon-h1` checkpoint is refused because this engine has no parallel
        // attention+SSM layer (see the note on LayerAttnKind), not because it is
        // damaged. Those are different problems for the reader to act on.
        std::snprintf(out_hp->contract_error, sizeof(out_hp->contract_error),
                      "architecture '%s' is not implemented by this engine (no tensor contract "
                      "applies: the file's layout was never reached)", arch);
        return false;
    }

    char key[128];
    make_key(key, sizeof(key), arch, "embedding_length");
    if (!gguf.get_u32(key, &out_hp->d_model) || out_hp->d_model == 0) return false;

    make_key(key, sizeof(key), arch, "block_count");
    if (!gguf.get_u32(key, &out_hp->n_layers) || out_hp->n_layers == 0 ||
        out_hp->n_layers > ModelHParams::kMaxLayers) {
        return false;
    }

    make_key(key, sizeof(key), arch, "attention.head_count");
    if (!gguf.get_u32(key, &out_hp->n_heads) || out_hp->n_heads == 0) return false;

    make_key(key, sizeof(key), arch, "attention.head_count_kv");
    out_hp->n_kv_heads = get_u32_or(gguf, key, out_hp->n_heads);
    if (out_hp->n_kv_heads == 0 || (out_hp->n_heads % out_hp->n_kv_heads) != 0) {
        out_hp->n_kv_heads = out_hp->n_heads;
    }

    make_key(key, sizeof(key), arch, "attention.key_length");
    out_hp->head_dim = get_u32_or(gguf, key, out_hp->d_model / out_hp->n_heads);
    if (out_hp->head_dim == 0 || out_hp->head_dim > 1024) return false;

    make_key(key, sizeof(key), arch, "attention.value_length");
    out_hp->v_head_dim = get_u32_or(gguf, key, out_hp->head_dim);
    if (out_hp->v_head_dim == 0 || out_hp->v_head_dim > 1024) out_hp->v_head_dim = out_hp->head_dim;

    // Multi-Head Latent Attention (MLA: DeepSeek V2/V3/V4/V4.1 & Kimi-K2)
    make_key(key, sizeof(key), arch, "attention.q_lora_rank");
    out_hp->q_lora_rank = get_u32_or(gguf, key, 0);

    make_key(key, sizeof(key), arch, "attention.kv_lora_rank");
    out_hp->kv_lora_rank = get_u32_or(gguf, key, 0);

    make_key(key, sizeof(key), arch, "attention.qk_nope_head_dim");
    out_hp->qk_nope_head_dim = get_u32_or(gguf, key, 0);
    if (out_hp->qk_nope_head_dim == 0) {
        make_key(key, sizeof(key), arch, "attention.key_length_mla");
        out_hp->qk_nope_head_dim = get_u32_or(gguf, key, 0);
    }

    make_key(key, sizeof(key), arch, "attention.qk_rope_head_dim");
    out_hp->qk_rope_head_dim = get_u32_or(gguf, key, 0);
    if (out_hp->qk_rope_head_dim == 0) {
        make_key(key, sizeof(key), arch, "attention.rope_dimension_count");
        out_hp->qk_rope_head_dim = get_u32_or(gguf, key, 0);
    }

    if (out_hp->kv_lora_rank > 0 || layer_tensor_exists(gguf, 0, "attn_kv_a_mqa.weight")) {
        out_hp->use_mla = true;
        if (out_hp->qk_rope_head_dim == 0) {
            make_key(key, sizeof(key), arch, "rope.dimension_count");
            out_hp->qk_rope_head_dim = get_u32_or(gguf, key, 64);
        }
        if (out_hp->qk_nope_head_dim == 0) {
            out_hp->qk_nope_head_dim = (out_hp->head_dim > out_hp->qk_rope_head_dim)
                                           ? (out_hp->head_dim - out_hp->qk_rope_head_dim)
                                           : 128;
        }
        out_hp->head_dim = out_hp->qk_nope_head_dim + out_hp->qk_rope_head_dim;
        if (out_hp->v_head_dim == 0) out_hp->v_head_dim = out_hp->qk_nope_head_dim;
        out_hp->rope_dim = out_hp->qk_rope_head_dim;
    }

    make_key(key, sizeof(key), arch, "rope.dimension_count");
    out_hp->rope_dim = get_u32_or(gguf, key, out_hp->rope_dim ? out_hp->rope_dim : out_hp->head_dim);
    if (out_hp->rope_dim == 0 || out_hp->rope_dim > out_hp->head_dim) {
        out_hp->rope_dim = out_hp->head_dim;
    }

    make_key(key, sizeof(key), arch, "context_length");
    out_hp->n_ctx_train = get_u32_or(gguf, key, 4096);

    // Tokenizer-side key: it lives under `tokenizer.ggml.`, not under <arch>.
    {
        bool add_bos = true;
        if (gguf.get_bool("tokenizer.ggml.add_bos_token", &add_bos)) {
            out_hp->add_bos_token = add_bos;
        }
    }

    // Keep the declared model name. It is the cheapest cross-check available: a file that
    // calls itself "SmolLM 135M Instruct" while declaring 6 layers x 768 is not SmolLM-135M
    // (30 x 576), and saying so in a refusal is more useful than the tensor name alone.
    if (model_name[0] != '\0') {
        std::snprintf(out_hp->model_name, sizeof(out_hp->model_name), "%s", model_name);
    }

    make_key(key, sizeof(key), arch, "feed_forward_length");
    out_hp->n_ff = get_u32_or(gguf, key, out_hp->d_model * 4);

    // Gated DeltaNet / SSM parameters
    make_key(key, sizeof(key), arch, "ssm.conv_kernel");
    out_hp->gdn_conv_kernel = get_u32_or(gguf, key, 4);
    if (out_hp->gdn_conv_kernel < 2 || out_hp->gdn_conv_kernel > 8) out_hp->gdn_conv_kernel = 4;

    make_key(key, sizeof(key), arch, "ssm.inner_size");
    out_hp->ssm_d_inner = get_u32_or(gguf, key, 0);

    make_key(key, sizeof(key), arch, "ssm.state_size");
    out_hp->ssm_d_state = get_u32_or(gguf, key, 0);

    make_key(key, sizeof(key), arch, "ssm.time_step_rank");
    out_hp->ssm_dt_rank = get_u32_or(gguf, key, 0);

    make_key(key, sizeof(key), arch, "ssm.group_count");
    out_hp->ssm_n_group = get_u32_or(gguf, key, 0);

    // Mamba-2 geometry, kept separate from the GDN fields above. On Falcon-H1 the same
    // key names carry Mamba-2 meaning, and reusing the GDN accessors would silently
    // reinterpret them (ssm_dt_rank there is a V-head count, here a scan-head count).
    if (out_hp->family == ArchFamily::FALCON_H1) {
        out_hp->mamba2_d_inner = out_hp->ssm_d_inner;
        out_hp->mamba2_d_state = out_hp->ssm_d_state;
        out_hp->mamba2_n_head  = out_hp->ssm_dt_rank;
        out_hp->mamba2_n_group = out_hp->ssm_n_group ? out_hp->ssm_n_group : 1u;
        out_hp->mamba2_d_conv  = out_hp->gdn_conv_kernel;
        make_key(key, sizeof(key), arch, "ssm.norm_eps");
        out_hp->mamba2_norm_eps = get_f32_or(gguf, key, 0.0f);
        // The GDN path keys off ssm_dt_rank being non-zero; leaving it set would route
        // this model into the delta-rule kernels, which compute something else entirely.
        out_hp->ssm_dt_rank = 0;
        out_hp->ssm_d_inner = 0;
        out_hp->ssm_d_state = 0;
        out_hp->gdn_layer_stride = 0;
    }

    make_key(key, sizeof(key), arch, "nextn_predict_layers");
    out_hp->nextn_predict_layers = get_u32_or(gguf, key, 0);

    make_key(key, sizeof(key), arch, "full_attention_interval");
    out_hp->gdn_layer_stride = get_u32_or(gguf, key, out_hp->gdn_layer_stride);
    out_hp->gdn_layer_stride = get_u32_or(gguf, "moksha.gdn_layer_stride", out_hp->gdn_layer_stride);

    // ------------------------------------------------------------------------
    // Fused GDN projections: discover which layout this file is in.
    //
    // A file carries one layout or the other, never both, because the converter
    // merges unconditionally. Probing layer 0 is therefore enough, and probing only
    // layer 0 keeps this off the 866-tensor path for every non-GDN model.
    //
    // Nothing is decided about WHERE the fused tensor splits -- only that a fused
    // tensor is there. The split point is derived in gdn_fused_qkv_split(), from
    // declared head geometry, and validated against the row count. A file whose
    // geometry does not confirm the split is left alone rather than guessed at.
    // ------------------------------------------------------------------------
    {
        const GgufTensorInfo* f_qkv_gate = gguf.find_tensor("blk.0.attn_qkv_gate.weight");
        const GgufTensorInfo* f_ba       = gguf.find_tensor("blk.0.ssm_beta_alpha.weight");
        // Qwen3-Next spellings. attn_qkvz is [q|k|v|z] in one tensor and is bound
        // straight into ssm_in -- the engine already knows how to slice a fused
        // q/k/v/z projection, so this one needs no split point at all.
        const GgufTensorInfo* f_qkvz     = gguf.find_tensor("blk.0.attn_qkvz.weight");
        const GgufTensorInfo* f_ba_n     = gguf.find_tensor("blk.0.ssm_ba.weight");

        if (f_qkv_gate != nullptr) {
            out_hp->gdn_fused_qkv_rows = static_cast<uint32_t>((f_qkv_gate->n_dims >= 2) ? f_qkv_gate->ne[1] : 0);
        }
        if (f_ba != nullptr) {
            out_hp->gdn_fused_ba_rows = static_cast<uint32_t>((f_ba->n_dims >= 2) ? f_ba->ne[1] : 0);
        }
        if (f_qkvz != nullptr) {
            out_hp->gdn_has_fused_ssm_in = true;
        }
        // ssm_ba is beta/alpha fused but NOT splittable by row count: llama.cpp stores
        // it interleaved per K group (n_v/n_k rows of beta, then n_v/n_k of alpha,
        // repeating per group), so the halves are strided spans of one buffer and a
        // contiguous half/half read would build each head's decay from the wrong
        // heads' rows. Kept as its own field so the binder can never mistake it for
        // the contiguous ssm_beta_alpha case.
        if (f_ba_n != nullptr) {
            out_hp->gdn_ba_interleaved_rows = static_cast<uint32_t>((f_ba_n->n_dims >= 2) ? f_ba_n->ne[1] : 0);
        }
    }

    // MoE parameters
    make_key(key, sizeof(key), arch, "expert_count");
    out_hp->n_experts = get_u32_or(gguf, key, 0);

    make_key(key, sizeof(key), arch, "expert_used_count");
    out_hp->n_experts_used = get_u32_or(gguf, key, out_hp->n_experts > 1 ? 2u : 0u);

    make_key(key, sizeof(key), arch, "expert_shared_count");
    out_hp->n_shared_experts = get_u32_or(gguf, key, 0);

    make_key(key, sizeof(key), arch, "leading_dense_block_count");
    out_hp->n_dense_lead_layers = get_u32_or(gguf, key, 0);

    make_key(key, sizeof(key), arch, "expert_feed_forward_length");
    out_hp->n_ff_exp = get_u32_or(gguf, key, out_hp->n_ff);

    make_key(key, sizeof(key), arch, "expert_shared_feed_forward_length");
    uint32_t shared_ff = 0;
    if (gguf.get_u32(key, &shared_ff) && shared_ff > 0 && out_hp->n_shared_experts > 0) {
        out_hp->n_ff = shared_ff;
    }

    make_key(key, sizeof(key), arch, "expert_gating_func");
    uint32_t gating_id = 99;
    if (gguf.get_u32(key, &gating_id)) {
        if (gating_id == 2) out_hp->router_func = RouterFunc::SIGMOID;
        else if (gating_id == 1) out_hp->router_func = RouterFunc::SOFTMAX;
    }

    make_key(key, sizeof(key), arch, "expert_weights_scale");
    out_hp->router_weight_scale = get_f32_or(gguf, key, out_hp->router_weight_scale);

    make_key(key, sizeof(key), arch, "expert_weights_norm");
    out_hp->router_norm_topk = get_bool_or(gguf, key, out_hp->router_norm_topk);

    make_key(key, sizeof(key), arch, "n_group");
    out_hp->n_expert_groups = get_u32_or(gguf, key, 1);
    make_key(key, sizeof(key), arch, "expert_group_count");
    out_hp->n_expert_groups = get_u32_or(gguf, key, out_hp->n_expert_groups);
    if (out_hp->n_expert_groups == 0) out_hp->n_expert_groups = 1;

    make_key(key, sizeof(key), arch, "topk_group");
    out_hp->topk_group = get_u32_or(gguf, key, out_hp->n_expert_groups);
    make_key(key, sizeof(key), arch, "expert_group_used_count");
    out_hp->topk_group = get_u32_or(gguf, key, out_hp->topk_group);
    if (out_hp->topk_group == 0 || out_hp->topk_group > out_hp->n_expert_groups) {
        out_hp->topk_group = out_hp->n_expert_groups;
    }

    // ------------------------------------------------------------------------
    // Zero-centered RMSNorm override.
    //
    // The arch default above is a CLAIM about the checkpoint, and it is the kind of
    // claim that fails silently: evaluating (1 + w) as w gives a smooth, plausible,
    // wrong model, not an error. It also cannot be read off a tensor -- the stored
    // vector looks identical either way, which is exactly why the published configs
    // do not carry a flag for it.
    //
    // So it is overridable in the file, and the value is printed by the open-time
    // warning list when it differs from the arch default. A user diffing logits
    // against llama.cpp can settle it in one run per file:
    //
    //   --set moksha.zero_centered_rmsnorm=0     (or 1)
    //
    // Absent means "use the arch default", which is NOT the same as 0 -- an absent key
    // must not silently disable the flag on the archs that need it.
    // ------------------------------------------------------------------------
    // Accepts BOOL or U32: the CLI's --set writes whichever type it is told, and a
    // reader that only accepts BOOL silently ignores an override a user just set -- the
    // exact "I changed it and nothing happened" failure this override exists to avoid.
    {
        bool     zc_bool = false;
        uint32_t zc_u32  = 0;
        int      zc_val  = -1;
        if (gguf.get_bool("moksha.zero_centered_rmsnorm", &zc_bool)) {
            zc_val = zc_bool ? 1 : 0;
        } else if (gguf.get_u32("moksha.zero_centered_rmsnorm", &zc_u32)) {
            zc_val = (zc_u32 != 0) ? 1 : 0;
        }
        if (zc_val >= 0) {
            out_hp->zero_centered_rmsnorm = (zc_val == 1);
            out_hp->zcr_apply_block_norm  = (zc_val == 1);
            out_hp->zcr_apply_qk_norm     = (zc_val == 1);
        }
    }

    // FLINT MoE & adaptive variable-K parameters
    make_key(key, sizeof(key), arch, "expert_null_count");
    out_hp->n_null_experts = get_u32_or(gguf, key, 0);
    out_hp->n_null_experts = get_u32_or(gguf, "moksha.null_expert_count", out_hp->n_null_experts);

    make_key(key, sizeof(key), arch, "expert_prob_threshold");
    out_hp->router_prob_threshold = get_f32_or(gguf, key, 0.0f);
    out_hp->router_prob_threshold = get_f32_or(gguf, "moksha.router_prob_threshold", out_hp->router_prob_threshold);

    make_key(key, sizeof(key), arch, "expert_top_p");
    out_hp->router_top_p = get_f32_or(gguf, key, 1.0f);
    out_hp->router_top_p = get_f32_or(gguf, "moksha.router_top_p", out_hp->router_top_p);

    // Activation override (moksha.activation string OR <arch>.ffn_activation enum)
    GgufStrView act_sv{};
    if (gguf.get_str("moksha.activation", &act_sv) && act_sv.ptr) {
        if (act_sv.len == 5 && std::memcmp(act_sv.ptr, "relu2", 5) == 0) {
            out_hp->act_kind = ActKind::RELU2;
        } else if (act_sv.len == 4 && std::memcmp(act_sv.ptr, "gelu", 4) == 0) {
            out_hp->act_kind = ActKind::GELU;
        }
    }
    make_key(key, sizeof(key), arch, "ffn_activation");
    uint32_t act_id = 99;
    if (gguf.get_u32(key, &act_id)) {
        if (act_id == 1) out_hp->act_kind = ActKind::RELU2;
        else if (act_id == 2) out_hp->act_kind = ActKind::GELU;
        else if (act_id == 3) out_hp->act_kind = ActKind::SWIGLU_OAI;
    }

    // Norms, RoPE, SWA, iRoPE
    make_key(key, sizeof(key), arch, "attention.layer_norm_rms_epsilon");
    out_hp->rms_eps = get_f32_or(gguf, key, 1e-5f);

    make_key(key, sizeof(key), arch, "rope.freq_base");
    out_hp->rope_freq_base = get_f32_or(gguf, key, out_hp->rope_freq_base);

    make_key(key, sizeof(key), arch, "rope.scaling.factor");
    float rope_factor = 0.0f;
    if (gguf.get_f32(key, &rope_factor) && rope_factor > 0.0f) {
        out_hp->rope_freq_scale = 1.0f / rope_factor;
    }
    make_key(key, sizeof(key), arch, "rope.freq_scale");
    float rope_fscale = 0.0f;
    if (gguf.get_f32(key, &rope_fscale) && rope_fscale > 0.0f) {
        out_hp->rope_freq_scale = rope_fscale;
    }

    make_key(key, sizeof(key), arch, "attention.sliding_window");
    out_hp->swa_window = get_u32_or(gguf, key, out_hp->swa_window);

    make_key(key, sizeof(key), arch, "no_rope_interval");
    out_hp->no_rope_stride = get_u32_or(gguf, key, out_hp->no_rope_stride);
    make_key(key, sizeof(key), arch, "no_rope_layer_step");
    out_hp->no_rope_stride = get_u32_or(gguf, key, out_hp->no_rope_stride);

    for (uint32_t l = 0; l < out_hp->n_layers; ++l) {
        if (layer_tensor_exists(gguf, l, "attn_q_norm.weight")) {
            out_hp->has_qk_norm = true;
            break;
        }
    }
    for (uint32_t l = 0; l < out_hp->n_layers; ++l) {
        if (layer_tensor_exists(gguf, l, "ffn_gate_inp_shexp.weight")) {
            out_hp->shared_expert_gated = true;
            break;
        }
    }

    // Vocab size
    make_key(key, sizeof(key), arch, "vocab_size");
    out_hp->n_vocab = get_u32_or(gguf, key, 0);
    if (out_hp->n_vocab == 0) {
        if (const GgufKvEntry* tk = gguf.find_kv("tokenizer.ggml.tokens")) {
            if (tk->type == GgufValType::ARRAY) {
                out_hp->n_vocab = static_cast<uint32_t>(tk->arr_count);
            }
        }
    }
    if (out_hp->n_vocab == 0) {
        if (const auto* tok_embd = gguf.find_tensor("token_embd.weight")) {
            out_hp->n_vocab = static_cast<uint32_t>(tok_embd->ne[1]);
        }
    }
    if (out_hp->n_vocab == 0) return false;

    out_hp->tie_word_embeddings = (gguf.find_tensor("output.weight") == nullptr);

    // ------------------------------------------------------------------------
    // NextN / MTP block: derive the MAIN layer count from the declared MTP count.
    //
    // A file may declare block_count = N + 1 with nextn_predict_layers = 1, where
    // block N is the MTP head rather than a decoder layer (ggml-org ships the head as
    // a separate mtp-*.gguf and declares block_count = N; unsloth, bartowski and
    // lmstudio-community inline it and declare N + 1). Both must load, and both must
    // expose the same N decoder layers.
    //
    // Getting this wrong is silent rather than fatal: with block_count = 25 and 24 real
    // layers, layer 24 is planned as a decoder layer, every one of its tensors is
    // missing, and the failure surfaces as a confusing "missing blk.24.attn_qkv" rather
    // than "this file has an MTP block". So it is resolved here, once, and the count of
    // real layers is recorded separately for everything downstream.
    //
    // The old detection below looked for blk.<n_layers>.nextn.eh_proj -- i.e. one block
    // PAST the declared count -- so it could never fire on a file whose count already
    // included the block. It only worked for files that declared N and used N+1.
    // ------------------------------------------------------------------------
    out_hp->n_main_layers = out_hp->n_layers;
    if (out_hp->nextn_predict_layers > 0 && out_hp->nextn_predict_layers < out_hp->n_layers) {
        out_hp->n_main_layers = out_hp->n_layers - out_hp->nextn_predict_layers;
    }

    char nextn_name[96];
    // Probe both readings: the block just past the declared count (file declares N),
    // and the last declared block (file declares N + 1).
    std::snprintf(nextn_name, sizeof(nextn_name), "blk.%u.nextn.enorm.weight", out_hp->n_main_layers);
    if (gguf.find_tensor(nextn_name) != nullptr && out_hp->nextn_predict_layers == 0) {
        out_hp->nextn_predict_layers = 1;
        out_hp->n_main_layers        = out_hp->n_layers;
    }
    std::snprintf(nextn_name, sizeof(nextn_name), "blk.%u.nextn.eh_proj.weight", out_hp->n_layers);
    if (gguf.find_tensor(nextn_name) != nullptr && out_hp->nextn_predict_layers == 0) {
        out_hp->nextn_predict_layers = 1;
    }
    out_hp->has_mtp_head = (out_hp->nextn_predict_layers > 0 ||
                            gguf.find_tensor("mtp.proj.weight") != nullptr ||
                            gguf.find_tensor("mtp_proj.weight") != nullptr ||
                            gguf.find_tensor("mtp.0.eh_proj.weight") != nullptr);

    // ------------------------------------------------------------------------
    // PrismML Bonsai Walsh-Hadamard Metadata (v1 / v2)
    // ------------------------------------------------------------------------
    uint32_t had_ver = 0;
    if (gguf.get_u32("prism.hadamard.version", &had_ver)) {
        if (had_ver != 1 && had_ver != 2) return false;
        PrismHadamardSpec& hs = out_hp->hadamard;
        hs.enabled     = true;
        hs.version     = had_ver;
        hs.tied_output = get_bool_or(gguf, "prism.hadamard.tied_output", false);
        if ((hs.version == 2) != hs.tied_output) return false;
        if (hs.tied_output) {
            out_hp->tie_word_embeddings = true;
        }

        if (!gguf.get_u32("prism.hadamard.block_size", &hs.block_size) ||
            hs.block_size == 0 || (hs.block_size & (hs.block_size - 1)) != 0) {
            return false;
        }

        GgufStrView tr_sv{}, ax_sv{}, sm_sv{};
        if (!gguf.get_str("prism.hadamard.transform", &tr_sv) || !tr_sv.ptr ||
            tr_sv.len != 35 || std::memcmp(tr_sv.ptr, "normalized-sylvester-walsh-hadamard", 35) != 0) {
            return false;
        }
        if (!gguf.get_str("prism.hadamard.axis", &ax_sv) || !ax_sv.ptr ||
            ax_sv.len != 20 || std::memcmp(ax_sv.ptr, "input-last-dimension", 20) != 0) {
            return false;
        }
        if (!gguf.get_str("prism.hadamard.sign_mode", &sm_sv) || !sm_sv.ptr) {
            return false;
        }
        if (sm_sv.len == 8 && std::memcmp(sm_sv.ptr, "identity", 8) == 0) {
            hs.explicit_signs = false;
        } else if (sm_sv.len == 8 && std::memcmp(sm_sv.ptr, "explicit", 8) == 0) {
            hs.explicit_signs = true;
            const int32_t* widths = nullptr;
            const int32_t* vals   = nullptr;
            uint64_t n_w = 0, n_v = 0;
            if (!gguf.get_arr_i32("prism.hadamard.sign_widths", &widths, &n_w) ||
                !gguf.get_arr_i32("prism.hadamard.sign_values", &vals, &n_v) ||
                n_w == 0 || n_w > PrismHadamardSpec::kMaxSignWidths) {
                return false;
            }
            uint64_t off = 0;
            for (uint64_t i = 0; i < n_w; ++i) {
                if (widths[i] <= 0) return false;
                const uint32_t w = static_cast<uint32_t>(widths[i]);
                if ((w % hs.block_size) != 0 || off + w > n_v) return false;
                for (uint32_t j = 0; j < w; ++j) {
                    const int32_t sv = vals[off + j];
                    if (sv != 1 && sv != -1) return false;
                }
                hs.sign_widths[i] = w;
                hs.sign_ptrs[i]   = vals + off;
                off += w;
            }
            if (off != n_v) return false;
            hs.n_sign_widths = static_cast<uint32_t>(n_w);
        } else {
            return false;
        }

        hs.gdn_v_grouped = get_bool_or(gguf, "prism.hadamard.gdn_v_grouped", false);
        hs.weight_names_kv = gguf.find_kv("prism.hadamard.weight_names");
        if (!hs.weight_names_kv || hs.weight_names_kv->type != GgufValType::ARRAY ||
            hs.weight_names_kv->arr_elem_type != GgufValType::STRING) {
            return false;
        }
        hs.inverse_weight_names_kv = gguf.find_kv("prism.hadamard.inverse_weight_names");
        if (hs.inverse_weight_names_kv &&
            (hs.inverse_weight_names_kv->type != GgufValType::ARRAY ||
             hs.inverse_weight_names_kv->arr_elem_type != GgufValType::STRING)) {
            return false;
        }
    }

    // Build exact per-layer schedule (GDN, MLA, iRoPE, SWA, Leading Dense + MoE).
    //
    // Stops at n_main_layers: when a file declares block_count = N + 1 with an inline
    // MTP head, block N holds nextn.* tensors and no decoder weights. Scheduling it as
    // a decoder layer would ask for attn_norm/ffn_* that do not exist, and every
    // downstream stage -- the contract below, the requirement check, the binder -- would
    // report a missing tensor for a block that is not a layer.
    for (uint32_t l = 0; l < out_hp->n_main_layers; ++l) {
        LayerSpec& ls     = out_hp->layers[l];
        ls.attn_kind      = out_hp->use_mla ? LayerAttnKind::MLA_ATTENTION : LayerAttnKind::FULL_ATTENTION;
        ls.sliding_window = 0;
        ls.use_rope       = true;
        ls.is_moe         = out_hp->is_moe() && (l >= out_hp->n_dense_lead_layers);

        if (ls.is_moe && !layer_tensor_exists(gguf, l, "ffn_gate_inp.weight")) {
            ls.is_moe = false;
        }

        // Llama-4 iRoPE: every Nth layer skips RoPE (NoPE global attention)
        if (out_hp->no_rope_stride > 0) {
            if (((l + 1) % out_hp->no_rope_stride) == 0) {
                ls.use_rope       = false;
                ls.sliding_window = 0;
            } else if (out_hp->swa_window > 0) {
                ls.attn_kind      = LayerAttnKind::SLIDING_WINDOW;
                ls.sliding_window = out_hp->swa_window;
            }
        }

        // Falcon-H1: attention and Mamba-2 coexist in every block. This must be decided
        // BEFORE the GDN test below, which would otherwise claim the layer (it triggers on
        // ssm_in.weight) and drop attention on the floor.
        if (out_hp->family == ArchFamily::FALCON_H1 && layer_tensor_exists(gguf, l, "ssm_in.weight")) {
            ls.attn_kind  = LayerAttnKind::ATTN_AND_MAMBA2;
            ls.has_mamba2 = true;
            ls.use_rope   = true; // the attention half still uses RoPE
            continue;
        }

        // A GDN layer is recognised by ANY of its tensor spellings, and the fused
        // layouts must be probed here too. Before this, a file carrying only
        // ssm_beta_alpha / attn_qkv_gate matched none of the three tests below and the
        // layer was classified FULL_ATTENTION -- so the whole hybrid stack was planned
        // as 64 attention layers, with no error at open. That is a silent structural
        // misread, not a missing tensor.
        const bool has_gdn_tensors =
            layer_tensor_exists(gguf, l, "ssm_conv1d.weight") ||
            layer_tensor_exists(gguf, l, "ssm_alpha.weight") ||
            layer_tensor_exists(gguf, l, "ssm_beta_alpha.weight") ||
            layer_tensor_exists(gguf, l, "ssm_ba.weight") ||
            layer_tensor_exists(gguf, l, "ssm_in.weight") ||
            layer_tensor_exists(gguf, l, "attn_qkvz.weight");

        if (has_gdn_tensors || (!out_hp->use_mla && out_hp->gdn_layer_stride > 1 &&
                                (((l + 1) % out_hp->gdn_layer_stride) != 0))) {
            ls.attn_kind = LayerAttnKind::GATED_DELTANET;
            ls.use_rope  = false;
        } else if (out_hp->swa_window > 0 && out_hp->no_rope_stride == 0 && !out_hp->use_mla) {
            ls.attn_kind      = LayerAttnKind::SLIDING_WINDOW;
            ls.sliding_window = out_hp->swa_window;
        }
    }

    // Declared q/k/v width per layer, used only to cross-check the split point of a
    // fused attn_qkv_gate tensor (see gdn_fused_qkv_split()).
    //
    // GDN layers get the DELTA-RULE width, not the attention width: a GDN layer's q/k
    // are sized by the SSM key-head geometry and its v by the value-head geometry,
    // which is a different number from the full-attention layers sharing the same
    // hybrid stack. The formula below is the one engine.cpp uses to slice the fused
    // projection (g_qdim/g_kdim/g_vdim at src/vm/engine.cpp:1767), repeated here rather
    // than shared because the registry must not depend on the engine to be parseable.
    //
    // The point of filling this in at all is that the split point is then CORROBORATED:
    // the row count of the fused tensor has to equal this width plus the gate width, in
    // every GDN layer, or the split is refused. Reading the fused row count as
    // (q+k+v)+z instead of q+k+v+z is otherwise an equally self-consistent guess.
    for (uint32_t l = 0; l < out_hp->n_main_layers; ++l) {
        LayerSpec& ls = out_hp->layers[l];
        uint64_t rows = 0;
        if (ls.attn_kind == LayerAttnKind::GATED_DELTANET) {
            // Mirrors g_qdim/g_kdim/g_vdim in engine.cpp exactly, INCLUDING the
            // fallback for a GDN file that declares no ssm.* geometry -- those files are
            // supported and size q/k/v like attention. Keeping the two expressions in
            // lockstep is the point: if this returns a width the engine does not slice
            // at, the row-count validation below fails and the split is refused.
            if (out_hp->ssm_dt_rank > 0) {
                const uint64_t nk = out_hp->gdn_n_k_heads();
                const uint64_t nv = out_hp->gdn_n_v_heads();
                const uint64_t dk = out_hp->gdn_k_head_dim();
                const uint64_t dv = out_hp->gdn_v_head_dim();
                rows = 2 * nk * dk + nv * dv; // q + k + v  (z is the gate, not here)
            } else {
                const uint64_t qd = static_cast<uint64_t>(out_hp->n_heads) * out_hp->head_dim;
                const uint64_t kd = static_cast<uint64_t>(out_hp->n_kv_heads) * out_hp->head_dim;
                const uint64_t vd = static_cast<uint64_t>(out_hp->n_kv_heads) * out_hp->eff_v_head_dim();
                rows = qd + kd + vd;
            }
        } else {
            const uint64_t k_len = out_hp->qk_nope_head_dim ? out_hp->qk_nope_head_dim : out_hp->head_dim;
            const uint64_t v_len = out_hp->eff_v_head_dim();
            rows = static_cast<uint64_t>(out_hp->n_heads) * k_len +
                   static_cast<uint64_t>(out_hp->n_kv_heads) * k_len +
                   static_cast<uint64_t>(out_hp->n_kv_heads) * v_len;
        }
        ls.qkv_rows = (rows > 0 && rows < (1u << 31)) ? static_cast<uint32_t>(rows) : 0;
    }

    // ------------------------------------------------------------------------
    // Structural contract: no block may be half-populated.
    // See the comment on kLayerContracts for the failure this catches. Checked on
    // every layer rather than a sample, because a converter that drops a tensor
    // usually drops it everywhere and a single index proves nothing.
    // ------------------------------------------------------------------------
    for (uint32_t l = 0; l < out_hp->n_main_layers; ++l) {
        for (const TensorContract& tc : kLayerContracts) {
            char trigger[96];
            std::snprintf(trigger, sizeof(trigger), "blk.%u.%s", l, tc.trigger);
            if (gguf.find_tensor(trigger) == nullptr) continue;
            for (uint32_t r = 0; r < tc.n_required; ++r) {
                char need[96];
                std::snprintf(need, sizeof(need), "blk.%u.%s", l, tc.required[r]);
                if (gguf.find_tensor(need) == nullptr) {
                    // Reported through the same channel the binder uses, so the CLI and
                    // the C ABI surface it unchanged.
                    if (out_hp->contract_error[0] == '\0') {
                        // Name the architecture as well as the tensor. Without it, a
                        // `falcon-h1` file whose SSM block is genuinely incomplete is
                        // refused with the same sentence a loader bug would produce --
                        // and "Unsupported GGUF architecture" sent me looking for a
                        // missing registry entry when the refusal was correct all along.
                        // Say what this most often MEANS, not just which tensor is absent.
                        // Measured cost of not doing so: a 46.6 MB file whose published
                        // size is 46,639,392 bytes arrived here at 46,639,104 -- 288 bytes
                        // short -- and the refusal named one missing tensor. That reads as
                        // "the loader wants a tensor this checkpoint does not use", and it
                        // sent a diagnosis chasing the loader for three rounds when the
                        // artifact was a damaged download. A missing attention norm is
                        // nearly always either a converter bug or truncation, so say it.
                        std::snprintf(out_hp->contract_error, sizeof(out_hp->contract_error),
                                      "architecture '%s': layer %u: %s (missing %s). The file is "
                                      "internally incomplete -- a fault in the checkpoint or its "
                                      "conversion, not a loader limitation", arch, l, tc.why, need);
                    }
                    return false;
                }
            }
        }
    }

    return true;
}

} // namespace moksha
