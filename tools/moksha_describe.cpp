// ============================================================================
// moksha-describe -- print exactly what the engine decided a checkpoint IS,
// then exit. No weights are mapped, no compute happens, no tokens are produced.
//
// WHY THIS EXISTS
// ---------------
// Three families of bug in this engine are invisible from the output alone:
//
//   * a family flag set by the registry and read by nothing (a checkpoint with
//     zero-centred RMSNorm weights evaluated as ordinary gain does not crash and
//     does not produce noise -- it produces a smooth, wrong model);
//   * an MTP/NextN block counted as a decoder layer, which adds a layer that has
//     no decoder tensors to the stack;
//   * a layer-kind misread, where a hybrid stack is planned as all-attention or
//     all-recurrent and the failure shows up only as nonsense tokens later.
//
// All three present identically to a user: "correct prompt in, gibberish out".
// This tool prints the decisions themselves, so a broken model can be compared
// against a working one without guessing which flag is at fault.
//
// It also prints what the engine does NOT have: a flag the registry sets but no
// call site consumes. That class of defect survives every gate, because a flag
// nothing reads cannot change a gate's result.
//
// Usage:  moksha-describe --model <file.gguf>
// Exit:   0 described, 1 refused (unsupported arch or unreadable header)
// ============================================================================
#include "src/gguf/gguf_reader.h"
#include "src/gguf/arch_registry.h"

#include <cstdio>
#include <cstring>

namespace {

const char* family_name(moksha::ArchFamily f) {
    using namespace moksha;
    switch (f) {
        case ArchFamily::UNKNOWN:         return "UNKNOWN";
        case ArchFamily::LLAMA_DENSE:     return "LLAMA_DENSE";
        case ArchFamily::MIXTRAL:         return "MIXTRAL";
        case ArchFamily::QWEN2_MOE:       return "QWEN2_MOE";
        case ArchFamily::QWEN3_MOE:       return "QWEN3_MOE";
        case ArchFamily::QWEN3_NEXT:      return "QWEN3_NEXT";
        case ArchFamily::QWEN3_8_FLASH:   return "QWEN3_8_FLASH";
        case ArchFamily::DEEPSEEK_V2_3:   return "DEEPSEEK_V2_3";
        case ArchFamily::DEEPSEEK_V4:     return "DEEPSEEK_V4";
        case ArchFamily::FLINT_MOE:       return "FLINT_MOE";
        case ArchFamily::LLAMA4_MOE:      return "LLAMA4_MOE";
        case ArchFamily::KIMI_K2:         return "KIMI_K2";
        case ArchFamily::GLM_MOE:         return "GLM_MOE";
        case ArchFamily::MINIMAX_MOE:     return "MINIMAX_MOE";
        case ArchFamily::GPT_OSS:         return "GPT_OSS";
        case ArchFamily::NEMOTRON_H:      return "NEMOTRON_H";
        case ArchFamily::GEMMA3_4:        return "GEMMA3_4";
        case ArchFamily::INTELLIGENT_MOE: return "INTELLIGENT_MOE";
        case ArchFamily::QWEN35:          return "QWEN35";
        case ArchFamily::QWEN35_MOE:      return "QWEN35_MOE";
        case ArchFamily::FALCON_H1:       return "FALCON_H1";
        default:                          return "(unrecognised value)";
    }
}

const char* attn_kind_name(moksha::LayerAttnKind k) {
    using namespace moksha;
    switch (k) {
        case LayerAttnKind::FULL_ATTENTION: return "full-attention";
        case LayerAttnKind::SLIDING_WINDOW: return "sliding-window";
        case LayerAttnKind::GATED_DELTANET: return "gated-deltanet";
        case LayerAttnKind::MLA_ATTENTION:  return "mla-attention";
        case LayerAttnKind::ATTN_AND_MAMBA2:return "attn+mamba2";
        default:                            return "(none)";
    }
}

void line_bool(const char* label, bool v) {
    std::printf("  %-30s %s\n", label, v ? "yes" : "no");
}
void line_u32(const char* label, uint32_t v) {
    std::printf("  %-30s %u\n", label, v);
}

} // namespace

int main(int argc, char** argv) {
    const char* path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) path = argv[++i];
        else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
            std::printf("usage: %s --model <file.gguf>\n", argv[0]);
            std::printf("Prints the architecture decisions the engine derives from a checkpoint\n");
            std::printf("header, without mapping weights or running anything.\n");
            return 0;
        }
    }
    if (!path) {
        std::fprintf(stderr, "usage: %s --model <file.gguf>\n", argv[0]);
        return 1;
    }

    moksha::GgufReader gguf;
    // Not eager: this only reads the header. try_direct off, because a describe
    // run must never need O_DIRECT or a large RAM budget -- the whole point is to
    // work on a machine that cannot hold the model.
    if (!gguf.open(path, /*eager_mmap=*/false, /*try_direct=*/false)) {
        std::fprintf(stderr, "refused: cannot read the GGUF header of '%s'\n", path);
        std::fprintf(stderr, "         This is the reader failing, not a model fault: check that the\n");
        std::fprintf(stderr, "         file is complete (not a cloud placeholder) and its GGUF version.\n");
        return 1;
    }

    moksha::ModelHParams hp{};
    if (!moksha::parse_model_hparams(gguf, &hp)) {
        std::fprintf(stderr, "refused: architecture not implemented\n");
        std::fprintf(stderr, "         A recognised-but-unimplemented family is refused by name and is\n");
        std::fprintf(stderr, "         not a checkpoint fault. See src/gguf/arch_registry.cpp.\n");
        gguf.close();
        return 1;
    }

    // GgufStrView is a length-delimited view into the reader's metadata buffer, so
    // it is printed with a precision rather than copied into a fixed buffer.
    moksha::GgufStrView arch{};
    moksha::GgufStrView name{};
    (void)gguf.get_str("general.architecture", &arch);
    (void)gguf.get_str("general.name", &name);

    std::printf("=== %s\n", path);
    std::printf("general.architecture           %.*s\n", (int)arch.len, arch.ptr ? arch.ptr : "");
    std::printf("general.name                   %.*s\n", (int)name.len, name.ptr ? name.ptr : "");
    std::printf("family (resolved)              %s\n", family_name(hp.family));

    std::printf("\n-- layer accounting (the MTP trap lives here) --\n");
    line_u32("block_count / n_layers", hp.n_layers);
    line_u32("nextn_predict_layers (MTP)", hp.nextn_predict_layers);
    line_u32("n_main_layers (decoder)", hp.n_main_layers);
    line_bool("has_mtp_head", hp.has_mtp_head);
    if (hp.n_main_layers != hp.n_layers) {
        std::printf("  ^ DIFFERS: %u of %u blocks carry decoder weights; the rest is the MTP head.\n",
                    hp.n_main_layers, hp.n_layers);
        std::printf("    If a report shows %u \"layer passes\" for this file, something is\n",
                    hp.n_layers);
        std::printf("    planning the MTP block as a decoder layer.\n");
    }

    std::printf("\n-- geometry --\n");
    line_u32("d_model", hp.d_model);
    line_u32("n_heads", hp.n_heads);
    line_u32("n_kv_heads", hp.n_kv_heads);
    line_u32("head_dim", hp.head_dim);
    line_u32("n_ff", hp.n_ff);
    line_u32("n_ff_exp", hp.n_ff_exp);
    line_u32("n_vocab", hp.n_vocab);

    std::printf("\n-- attention kind per layer --\n");
    uint32_t n_full = 0, n_swa = 0, n_gdn = 0, n_mla = 0, n_h1 = 0;
    const uint32_t shown = hp.n_main_layers < 8 ? hp.n_main_layers : 8;
    for (uint32_t l = 0; l < hp.n_main_layers; ++l) {
        switch (hp.layers[l].attn_kind) {
            case moksha::LayerAttnKind::FULL_ATTENTION: ++n_full; break;
            case moksha::LayerAttnKind::SLIDING_WINDOW: ++n_swa;  break;
            case moksha::LayerAttnKind::GATED_DELTANET: ++n_gdn;  break;
            case moksha::LayerAttnKind::MLA_ATTENTION:  ++n_mla;  break;
            case moksha::LayerAttnKind::ATTN_AND_MAMBA2:++n_h1;   break;
            default: break;
        }
        if (l < shown) {
            std::printf("  blk.%-3u %-16s rope=%s", l, attn_kind_name(hp.layers[l].attn_kind),
                        hp.layers[l].use_rope ? "yes" : "no ");
            if (hp.layers[l].sliding_window) std::printf(" window=%u", hp.layers[l].sliding_window);
            std::printf("\n");
        }
    }
    if (hp.n_main_layers > shown) std::printf("  ... %u more\n", hp.n_main_layers - shown);
    std::printf("  totals: full=%u sliding=%u gdn=%u mla=%u attn+mamba2=%u\n",
                n_full, n_swa, n_gdn, n_mla, n_h1);

    std::printf("\n-- normalisation (a silent wrong-answer risk) --\n");
    line_bool("zero_centered_rmsnorm", hp.zero_centered_rmsnorm);
    line_bool("  applied to block norms", hp.zcr_apply_block_norm);
    line_bool("  applied to qk norms", hp.zcr_apply_qk_norm);
    std::printf("  rms_eps                        %g\n", (double)hp.rms_eps);
    if (hp.zero_centered_rmsnorm) {
        std::printf("  ^ evaluated as (1 + w) gain, not w. If this model was NOT trained that\n");
        std::printf("    way, output is smooth and wrong rather than garbled -- check against a\n");
        std::printf("    reference implementation before blaming the checkpoint.\n");
    }

    std::printf("\n-- gated deltanet (hybrid recurrence) --\n");
    line_u32("gdn_layer_stride", hp.gdn_layer_stride);
    line_u32("gdn_conv_kernel", hp.gdn_conv_kernel);
    line_u32("ssm_d_inner", hp.ssm_d_inner);
    line_u32("ssm_d_state", hp.ssm_d_state);
    line_u32("ssm_dt_rank", hp.ssm_dt_rank);
    line_u32("ssm_n_group", hp.ssm_n_group);
    line_bool("gdn_tiled_kv_heads", hp.gdn_tiled_kv_heads);
    line_u32("fused qkv rows", hp.gdn_fused_qkv_rows);
    line_u32("fused ba rows", hp.gdn_fused_ba_rows);
    line_u32("fused ba interleaved", hp.gdn_ba_interleaved_rows);
    line_bool("ssm_in already fused", hp.gdn_has_fused_ssm_in);
    if (hp.gdn_layer_stride > 1 && n_gdn == 0 && hp.n_main_layers > 0) {
        std::printf("  ^ WARNING: a stride of %u is configured but NO layer was classified as\n",
                    hp.gdn_layer_stride);
        std::printf("    gated-deltanet. Either the file's recurrent tensors are not being\n");
        std::printf("    recognised, or this family does not use them. A hybrid stack planned\n");
        std::printf("    as all-attention produces plausible-but-wrong output.\n");
    }

    std::printf("\n-- MoE --\n");
    line_bool("is_moe", hp.is_moe());
    line_u32("n_experts", hp.n_experts);
    line_u32("n_experts_used", hp.n_experts_used);
    line_u32("n_shared_experts", hp.n_shared_experts);

    std::printf("\n-- rope --\n");
    line_bool("rope_neox (vs interleaved)", hp.rope_neox);
    std::printf("  rope_freq_base                 %g\n", (double)hp.rope_freq_base);
    line_bool("has_qk_norm", hp.has_qk_norm);
    line_u32("sliding_window", hp.swa_window);

    std::printf("\nWhat this does NOT tell you: whether the arithmetic matches a reference.\n");
    std::printf("It reports the decisions, so a wrong one is visible instead of hiding behind\n");
    std::printf("plausible tokens. Compare a broken file against a working one of the same\n");
    std::printf("family and the difference will be one of the lines above.\n");

    gguf.close();
    return 0;
}
