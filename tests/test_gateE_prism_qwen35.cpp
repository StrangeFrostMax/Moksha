#include "include/moksha.h"
#include "src/ard/ard_sketch.h"
#include "src/core/arena.h"
#include "src/core/telemetry.h"
#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

float cosine_similarity(const float* a, const float* b, size_t n, float* out_max_abs = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_diff) max_diff = d;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (out_max_abs) *out_max_abs = max_diff;
    return static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
}

// Rotate each row r of W [rows, cols] by the orthogonal matrix (H_B * D) so that:
//   <W_rot[r], H_B(D * x)> == <W[r], x>
// For v2 tied_output token_embd, E_rot[tok] = H_B(D * E[tok]), so inverse lookup
// D * H_B(E_rot[tok]) == E[tok] AND forward LM head <E_rot[v], H_B(D * h)> == <E[v], h>!
void rotate_rows_forward(const std::vector<float>& src, std::vector<float>& dst,
                         uint32_t rows, uint32_t cols, uint32_t block_size,
                         const std::vector<int32_t>& signs,
                         uint32_t perm_nk = 0, uint32_t perm_nv = 0) {
    dst.resize(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        moksha::prism_fwht_forward(src.data() + static_cast<size_t>(r) * cols,
                                   dst.data() + static_cast<size_t>(r) * cols,
                                   cols, block_size, signs.data(), perm_nk, perm_nv);
    }
}

void add_test_tokenizer(moksha::test::GgufBuilder& b, uint32_t n_vocab) {
    std::vector<std::string> tokens(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    tokens[0] = "<unk>";
    tokens[1] = "<s>";
    tokens[2] = "</s>";
    for (uint32_t i = 3; i < n_vocab; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "tok_%u", i);
        tokens[i] = buf;
    }
    b.add_kv_str("tokenizer.ggml.model", "gpt2");
    b.add_kv_str_array("tokenizer.ggml.tokens", tokens);
    b.add_kv_f32_array("tokenizer.ggml.scores", scores);
    b.add_kv_u32("tokenizer.ggml.bos_token_id", 1);
    b.add_kv_u32("tokenizer.ggml.eos_token_id", 2);
}

// Build either an unrotated FP32 qwen35 model OR a PrismML Hadamard v2 + Bonsai quantized qwen35 model!
bool write_qwen35_or_prism_gguf(const char* path, moksha::GgmlType wtype, bool apply_hadamard,
                                bool include_nextn) {
    using namespace moksha;
    constexpr uint32_t n_vocab = 256;
    constexpr uint32_t d_model = 128;
    constexpr uint32_t n_heads = 4;
    constexpr uint32_t n_kv    = 2;
    constexpr uint32_t kd      = 32;
    constexpr uint32_t n_ff    = 256;
    constexpr uint32_t n_lay   = 2; // Layer 0: Qwen3.5 GDN (nk=2, nv=4, dk=32, dv=32); Layer 1: Full Gated QG Attn
    constexpr uint32_t g_nk    = 2;
    constexpr uint32_t g_nv    = 4;
    constexpr uint32_t g_dk    = 32;
    constexpr uint32_t g_dv    = 32;
    constexpr uint32_t had_bs  = 64;

    test::GgufBuilder b;
    b.add_kv_str("general.architecture", "qwen35");
    b.add_kv_u32("qwen35.context_length", 512);
    b.add_kv_u32("qwen35.embedding_length", d_model);
    b.add_kv_u32("qwen35.block_count", n_lay);
    b.add_kv_u32("qwen35.feed_forward_length", n_ff);
    b.add_kv_u32("qwen35.attention.head_count", n_heads);
    b.add_kv_u32("qwen35.attention.head_count_kv", n_kv);
    b.add_kv_u32("qwen35.attention.key_length", kd);
    b.add_kv_u32("qwen35.attention.value_length", kd);
    b.add_kv_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    b.add_kv_u32("qwen35.rope.dimension_count", 16); // Partial RoPE + scaled freq!
    b.add_kv_f32("qwen35.rope.freq_base", 100000.0f);
    b.add_kv_f32("qwen35.rope.scaling.factor", 2.0f);
    b.add_kv_u32("qwen35.full_attention_interval", 2); // l=0 GDN, l=1 Full Attn!
    b.add_kv_u32("qwen35.ssm.conv_kernel", 4);
    b.add_kv_u32("qwen35.ssm.state_size", g_dk);
    b.add_kv_u32("qwen35.ssm.group_count", g_nk);
    b.add_kv_u32("qwen35.ssm.time_step_rank", g_nv);
    b.add_kv_u32("qwen35.ssm.inner_size", g_nv * g_dv);
    if (include_nextn) {
        b.add_kv_u32("qwen35.nextn_predict_layers", 1);
    }
    add_test_tokenizer(b, n_vocab);

    std::vector<int32_t> signs_128(128), signs_256(256);
    for (uint32_t i = 0; i < 128; ++i) signs_128[i] = ((i * 11 + 5) & 1) ? 1 : -1;
    for (uint32_t i = 0; i < 256; ++i) signs_256[i] = ((i * 13 + 3) & 1) ? 1 : -1;

    std::vector<std::string> had_weights;
    std::vector<std::string> had_inv_weights;

    std::vector<float> emb_f32, emb_w;
    test::fill_deterministic_weights(emb_f32, n_vocab * d_model, 0x1001ULL, 0.35f);
    if (apply_hadamard) {
        rotate_rows_forward(emb_f32, emb_w, n_vocab, d_model, had_bs, signs_128);
        had_inv_weights.push_back("token_embd.weight");
    } else {
        emb_w = emb_f32;
    }
    // v2 tied_output: omit output.weight so token_embd serves as BOTH inverse lookup and forward LM head!
    b.add_tensor_2d("token_embd.weight", d_model, n_vocab, wtype, emb_w.data());

    std::vector<float> ones_d(d_model, 1.0f), ones_k(kd, 1.0f);
    b.add_tensor_1d_f32("output_norm.weight", d_model, ones_d.data());

    auto add_maybe_rot = [&](const char* tname, uint32_t cols, uint32_t rows, GgmlType qt,
                             uint64_t seed, bool gdn_v_grp = false) {
        std::vector<float> raw, rot;
        test::fill_deterministic_weights(raw, static_cast<size_t>(rows) * cols, seed, 0.25f);
        if (apply_hadamard) {
            const auto& sg = (cols == 256) ? signs_256 : signs_128;
            rotate_rows_forward(raw, rot, rows, cols, had_bs, sg,
                                gdn_v_grp ? g_nk : 0u, gdn_v_grp ? g_nv : 0u);
            had_weights.push_back(tname);
            b.add_tensor_2d(tname, cols, rows, qt, rot.data());
        } else {
            b.add_tensor_2d(tname, cols, rows, qt, raw.data());
        }
    };

    // Layer 0: Qwen 3.5 Gated DeltaNet (attn_qkv + attn_gate + ssm_conv1d + ssm_alpha/beta + ssm_dt.bias + ssm_out)
    {
        const uint32_t qkv_rows = 2 * g_nk * g_dk + g_nv * g_dv; // 2*64 + 128 = 256
        b.add_tensor_1d_f32("blk.0.attn_norm.weight", d_model, ones_d.data());
        b.add_tensor_1d_f32("blk.0.post_attention_norm.weight", d_model, ones_d.data()); // Qwen3.5 post_attention_norm!

        add_maybe_rot("blk.0.attn_qkv.weight", d_model, qkv_rows, wtype, 0x2001ULL);
        add_maybe_rot("blk.0.attn_gate.weight", d_model, g_nv * g_dv, wtype, 0x2002ULL);
        add_maybe_rot("blk.0.ssm_alpha.weight", d_model, g_nv, GgmlType::F32, 0x2003ULL);
        add_maybe_rot("blk.0.ssm_beta.weight",  d_model, g_nv, GgmlType::F32, 0x2004ULL);
        add_maybe_rot("blk.0.ssm_out.weight", g_nv * g_dv, d_model, wtype, 0x2005ULL, /*gdn_v_grp=*/true);

        std::vector<float> conv_w(qkv_rows * 4, 0.15f), ssm_a(g_nv, -0.35f), dt_b(g_nv, 0.10f), ssm_n(g_dv, 1.0f);
        b.add_tensor_1d_f32("blk.0.ssm_conv1d.weight", qkv_rows * 4, conv_w.data());
        b.add_tensor_1d_f32("blk.0.ssm_a", g_nv, ssm_a.data());
        b.add_tensor_1d_f32("blk.0.ssm_dt.bias", g_nv, dt_b.data());
        b.add_tensor_1d_f32("blk.0.ssm_norm.weight", g_dv, ssm_n.data());

        add_maybe_rot("blk.0.ffn_gate.weight", d_model, n_ff, wtype, 0x2010ULL);
        add_maybe_rot("blk.0.ffn_up.weight",   d_model, n_ff, wtype, 0x2011ULL);
        add_maybe_rot("blk.0.ffn_down.weight", n_ff, d_model, wtype, 0x2012ULL);
    }

    // Layer 1: Qwen 3.5 Full Attention with Interleaved Q+Gate [2 * n_heads * kd, d_model] + QK-Norm!
    {
        b.add_tensor_1d_f32("blk.1.attn_norm.weight", d_model, ones_d.data());
        b.add_tensor_1d_f32("blk.1.attn_q_norm.weight", kd, ones_k.data());
        b.add_tensor_1d_f32("blk.1.attn_k_norm.weight", kd, ones_k.data());
        b.add_tensor_1d_f32("blk.1.post_attention_norm.weight", d_model, ones_d.data());

        add_maybe_rot("blk.1.attn_q.weight",      d_model, 2 * n_heads * kd, wtype, 0x3001ULL);
        add_maybe_rot("blk.1.attn_k.weight",      d_model, n_kv * kd,        wtype, 0x3002ULL);
        add_maybe_rot("blk.1.attn_v.weight",      d_model, n_kv * kd,        wtype, 0x3003ULL);
        add_maybe_rot("blk.1.attn_output.weight", n_heads * kd, d_model,     wtype, 0x3004ULL);

        add_maybe_rot("blk.1.ffn_gate.weight", d_model, n_ff, wtype, 0x3010ULL);
        add_maybe_rot("blk.1.ffn_up.weight",   d_model, n_ff, wtype, 0x3011ULL);
        add_maybe_rot("blk.1.ffn_down.weight", n_ff, d_model, wtype, 0x3012ULL);
    }

    // Optional Layer 2 (il = n_lay): Native NextN Multi-Token Prediction Decoder Layer!
    if (include_nextn) {
        b.add_tensor_1d_f32("blk.2.nextn.enorm.weight", d_model, ones_d.data());
        b.add_tensor_1d_f32("blk.2.nextn.hnorm.weight", d_model, ones_d.data());
        b.add_tensor_1d_f32("blk.2.nextn.shared_head_norm.weight", d_model, ones_d.data());
        add_maybe_rot("blk.2.nextn.eh_proj.weight", 2 * d_model, d_model, wtype, 0x4000ULL);

        b.add_tensor_1d_f32("blk.2.attn_norm.weight", d_model, ones_d.data());
        b.add_tensor_1d_f32("blk.2.attn_q_norm.weight", kd, ones_k.data());
        b.add_tensor_1d_f32("blk.2.attn_k_norm.weight", kd, ones_k.data());
        b.add_tensor_1d_f32("blk.2.post_attention_norm.weight", d_model, ones_d.data());

        add_maybe_rot("blk.2.attn_q.weight",      d_model, 2 * n_heads * kd, wtype, 0x4001ULL);
        add_maybe_rot("blk.2.attn_k.weight",      d_model, n_kv * kd,        wtype, 0x4002ULL);
        add_maybe_rot("blk.2.attn_v.weight",      d_model, n_kv * kd,        wtype, 0x4003ULL);
        add_maybe_rot("blk.2.attn_output.weight", n_heads * kd, d_model,     wtype, 0x4004ULL);

        add_maybe_rot("blk.2.ffn_gate.weight", d_model, n_ff, wtype, 0x4010ULL);
        add_maybe_rot("blk.2.ffn_up.weight",   d_model, n_ff, wtype, 0x4011ULL);
        add_maybe_rot("blk.2.ffn_down.weight", n_ff, d_model, wtype, 0x4012ULL);
    }

    if (apply_hadamard) {
        std::vector<int32_t> sign_widths = {128, 256};
        std::vector<int32_t> sign_vals;
        sign_vals.insert(sign_vals.end(), signs_128.begin(), signs_128.end());
        sign_vals.insert(sign_vals.end(), signs_256.begin(), signs_256.end());

        b.add_kv_u32("prism.hadamard.version", 2);
        b.add_kv_u32("prism.hadamard.block_size", had_bs);
        b.add_kv_str("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
        b.add_kv_str("prism.hadamard.axis", "input-last-dimension");
        b.add_kv_str("prism.hadamard.sign_mode", "explicit");
        b.add_kv_bool("prism.hadamard.tied_output", true);
        b.add_kv_bool("prism.hadamard.gdn_v_grouped", true);
        b.add_kv_i32_array("prism.hadamard.sign_widths", sign_widths);
        b.add_kv_i32_array("prism.hadamard.sign_values", sign_vals);
        b.add_kv_str_array("prism.hadamard.weight_names", had_weights);
        b.add_kv_str_array("prism.hadamard.inverse_weight_names", had_inv_weights);
    }

    return b.write_to_file(path);
}

bool write_qwen35moe_gguf(const char* path) {
    using namespace moksha;
    constexpr uint32_t n_vocab = 256;
    constexpr uint32_t d_model = 128;
    constexpr uint32_t n_heads = 4;
    constexpr uint32_t n_kv    = 2;
    constexpr uint32_t kd      = 32;
    constexpr uint32_t n_ff    = 128;
    constexpr uint32_t n_exp   = 4;
    constexpr uint32_t top_k   = 2;

    test::GgufBuilder b;
    b.add_kv_str("general.architecture", "qwen35moe");
    b.add_kv_u32("qwen35moe.context_length", 256);
    b.add_kv_u32("qwen35moe.embedding_length", d_model);
    b.add_kv_u32("qwen35moe.block_count", 2);
    b.add_kv_u32("qwen35moe.feed_forward_length", n_ff);
    b.add_kv_u32("qwen35moe.expert_feed_forward_length", n_ff);
    b.add_kv_u32("qwen35moe.expert_count", n_exp);
    b.add_kv_u32("qwen35moe.expert_used_count", top_k);
    b.add_kv_u32("qwen35moe.attention.head_count", n_heads);
    b.add_kv_u32("qwen35moe.attention.head_count_kv", n_kv);
    b.add_kv_u32("qwen35moe.attention.key_length", kd);
    b.add_kv_u32("qwen35moe.attention.value_length", kd);
    b.add_kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    b.add_kv_u32("qwen35moe.full_attention_interval", 2);
    b.add_kv_u32("qwen35moe.ssm.conv_kernel", 4);
    b.add_kv_u32("qwen35moe.ssm.state_size", 32);
    b.add_kv_u32("qwen35moe.ssm.group_count", 2);
    b.add_kv_u32("qwen35moe.ssm.time_step_rank", 4);
    b.add_kv_u32("qwen35moe.ssm.inner_size", 128);
    add_test_tokenizer(b, n_vocab);

    std::vector<float> emb, ones_d(d_model, 1.0f), ones_k(kd, 1.0f);
    test::fill_deterministic_weights(emb, n_vocab * d_model, 0x5001ULL, 0.3f);
    b.add_tensor_2d("token_embd.weight", d_model, n_vocab, GgmlType::PQ2_0, emb.data());
    b.add_tensor_1d_f32("output_norm.weight", d_model, ones_d.data());

    for (uint32_t l = 0; l < 2; ++l) {
        char nm[96];
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
        b.add_tensor_1d_f32(nm, d_model, ones_d.data());
        std::snprintf(nm, sizeof(nm), "blk.%u.post_attention_norm.weight", l);
        b.add_tensor_1d_f32(nm, d_model, ones_d.data());

        if (l == 0) {
            std::vector<float> qkv, gate, al, bt, out;
            test::fill_deterministic_weights(qkv,  256 * d_model, 0x5101ULL, 0.2f);
            test::fill_deterministic_weights(gate, 128 * d_model, 0x5102ULL, 0.2f);
            test::fill_deterministic_weights(al,   4 * d_model,   0x5103ULL, 0.2f);
            test::fill_deterministic_weights(bt,   4 * d_model,   0x5104ULL, 0.2f);
            test::fill_deterministic_weights(out,  d_model * 128, 0x5105ULL, 0.2f);
            b.add_tensor_2d("blk.0.attn_qkv.weight",  d_model, 256, GgmlType::PQ2_0, qkv.data());
            b.add_tensor_2d("blk.0.attn_gate.weight", d_model, 128, GgmlType::PQ2_0, gate.data());
            b.add_tensor_2d("blk.0.ssm_alpha.weight", d_model, 4,   GgmlType::F32,   al.data());
            b.add_tensor_2d("blk.0.ssm_beta.weight",  d_model, 4,   GgmlType::F32,   bt.data());
            b.add_tensor_2d("blk.0.ssm_out.weight",   128, d_model, GgmlType::PQ2_0, out.data());
            std::vector<float> cw(256 * 4, 0.1f), sa(4, -0.4f), db(4, 0.05f), sn(32, 1.0f);
            b.add_tensor_1d_f32("blk.0.ssm_conv1d.weight", 256 * 4, cw.data());
            b.add_tensor_1d_f32("blk.0.ssm_a", 4, sa.data());
            b.add_tensor_1d_f32("blk.0.ssm_dt.bias", 4, db.data());
            b.add_tensor_1d_f32("blk.0.ssm_norm.weight", 32, sn.data());
        } else {
            b.add_tensor_1d_f32("blk.1.attn_q_norm.weight", kd, ones_k.data());
            b.add_tensor_1d_f32("blk.1.attn_k_norm.weight", kd, ones_k.data());
            std::vector<float> wq, wk, wv, wo;
            test::fill_deterministic_weights(wq, 2 * n_heads * kd * d_model, 0x5201ULL, 0.2f);
            test::fill_deterministic_weights(wk, n_kv * kd * d_model,        0x5202ULL, 0.2f);
            test::fill_deterministic_weights(wv, n_kv * kd * d_model,        0x5203ULL, 0.2f);
            test::fill_deterministic_weights(wo, d_model * n_heads * kd,     0x5204ULL, 0.2f);
            b.add_tensor_2d("blk.1.attn_q.weight",      d_model, 2 * n_heads * kd, GgmlType::PQ2_0, wq.data());
            b.add_tensor_2d("blk.1.attn_k.weight",      d_model, n_kv * kd,        GgmlType::PQ2_0, wk.data());
            b.add_tensor_2d("blk.1.attn_v.weight",      d_model, n_kv * kd,        GgmlType::PQ2_0, wv.data());
            b.add_tensor_2d("blk.1.attn_output.weight", n_heads * kd, d_model,     GgmlType::PQ2_0, wo.data());
        }

        std::vector<float> rt, eg, eu, ed, sg, su, sd, sgi;
        test::fill_deterministic_weights(rt,  n_exp * d_model,        0x5300ULL + l, 0.3f);
        test::fill_deterministic_weights(eg,  n_exp * n_ff * d_model, 0x5310ULL + l, 0.2f);
        test::fill_deterministic_weights(eu,  n_exp * n_ff * d_model, 0x5320ULL + l, 0.2f);
        test::fill_deterministic_weights(ed,  n_exp * d_model * n_ff, 0x5330ULL + l, 0.2f);
        test::fill_deterministic_weights(sg,  n_ff * d_model,         0x5340ULL + l, 0.2f);
        test::fill_deterministic_weights(su,  n_ff * d_model,         0x5350ULL + l, 0.2f);
        test::fill_deterministic_weights(sd,  d_model * n_ff,         0x5360ULL + l, 0.2f);
        test::fill_deterministic_weights(sgi, d_model,                0x5370ULL + l, 0.2f);

        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", l);
        b.add_tensor_2d(nm, d_model, n_exp, GgmlType::F32, rt.data());
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_exps.weight", l);
        b.add_tensor_3d_experts(nm, d_model, n_ff, n_exp, GgmlType::PTQ1_0, eg.data());
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_up_exps.weight", l);
        b.add_tensor_3d_experts(nm, d_model, n_ff, n_exp, GgmlType::PTQ1_0, eu.data());
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", l);
        b.add_tensor_3d_experts(nm, n_ff, d_model, n_exp, GgmlType::PTQ1_0, ed.data());

        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_shexp.weight", l);
        b.add_tensor_2d(nm, d_model, n_ff, GgmlType::Q1_0, sg.data());
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", l);
        b.add_tensor_2d(nm, d_model, n_ff, GgmlType::Q1_0, su.data());
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", l);
        b.add_tensor_2d(nm, n_ff, d_model, GgmlType::Q1_0, sd.data());
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp_shexp.weight", l);
        b.add_tensor_2d(nm, d_model, 1, GgmlType::F32, sgi.data());
    }

    return b.write_to_file(path);
}

} // namespace

int main() {
    std::printf("=== [Gate E] PrismML Bonsai 1-Bit/Ternary/2-Bit + Hadamard v2 + Qwen 3.5 & NextN ===\n");

    const int32_t prompt[20] = {1, 11, 22, 33, 44, 55, 66, 77, 88, 99,
                                12, 23, 34, 45, 56, 67, 78, 89, 90, 101};

    // 1. Verify exact mathematical equivalence: FP32 unrotated Qwen3.5 == FP32 Hadamard-v2 rotated Qwen3.5!
    {
        const std::string p_plain = moksha::test::temp_file_path("moksha_gateE_q35_plain.gguf");
        const std::string p_had   = moksha::test::temp_file_path("moksha_gateE_q35_had_v2.gguf");
        CHECK(write_qwen35_or_prism_gguf(p_plain.c_str(), moksha::GgmlType::F32, false, false), "write plain qwen35");
        CHECK(write_qwen35_or_prism_gguf(p_had.c_str(),   moksha::GgmlType::F32, true,  false), "write had_v2 qwen35");

        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.kv_mode            = MOKSHA_KV_FP16;
        cfg.enable_speculative = false;

        moksha_context_t *c0 = nullptr, *c1 = nullptr;
        CHECK(moksha_open(p_plain.c_str(), &cfg, &c0) == MOKSHA_OK, "open plain qwen35");
        CHECK(moksha_open(p_had.c_str(),   &cfg, &c1) == MOKSHA_OK, "open had_v2 qwen35");

        std::vector<float> l0(256), l1(256);
        CHECK(moksha_prefill(c0, prompt, 20, l0.data()) == MOKSHA_OK, "prefill plain");
        CHECK(moksha_prefill(c1, prompt, 20, l1.data()) == MOKSHA_OK, "prefill had_v2");
        CHECK(moksha_decode_step(c0, 105, l0.data()) == MOKSHA_OK, "decode plain");
        CHECK(moksha_decode_step(c1, 105, l1.data()) == MOKSHA_OK, "decode had_v2");

        float max_diff = 0.0f;
        const float cos_sim = cosine_similarity(l0.data(), l1.data(), 256, &max_diff);
        moksha_close(c0);
        moksha_close(c1);
        (void)std::remove(p_plain.c_str());
        (void)std::remove(p_had.c_str());

        CHECK(cos_sim > 0.99999f && max_diff < 1e-3f,
              "Online Hadamard v2 (tied_output + gdn_v_grouped) diverged from unrotated FP32 Qwen3.5!");
        std::printf("  [PASS] PrismML Hadamard v2 (tied_output + gdn_v_grouped) == Unrotated Qwen3.5 (cos=%.7f, err=%.2e)\n",
                    cos_sim, max_diff);
    }

    // 2. Verify all 5 PrismML Bonsai Quantization Formats end-to-end + Batched Prefill == Single-Step Prefill!
    {
        const moksha::GgmlType bonsai_types[] = {
            moksha::GgmlType::Q1_0,  moksha::GgmlType::PQ1_0, moksha::GgmlType::Q2_0,
            moksha::GgmlType::PQ2_0, moksha::GgmlType::PTQ1_0
        };
        const char* names[] = {"Q1_0", "PQ1_0", "Q2_0", "PQ2_0", "PTQ1_0"};

        for (size_t i = 0; i < 5; ++i) {
            const std::string gpath = moksha::test::temp_file_path("moksha_gateE_bonsai.gguf");
            CHECK(write_qwen35_or_prism_gguf(gpath.c_str(), bonsai_types[i], true, false), "write bonsai gguf");

            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.kv_mode            = MOKSHA_KV_ROTO4;
            cfg.enable_speculative = false;

            moksha_context_t* ctx = nullptr;
            CHECK(moksha_open(gpath.c_str(), &cfg, &ctx) == MOKSHA_OK, "open bonsai gguf");

            std::vector<float> l_batch(256), l_single(256);
            CHECK(moksha_prefill(ctx, prompt, 20, l_batch.data()) == MOKSHA_OK, "batched prefill bonsai");
            moksha_reset_kv(ctx);
            for (int t = 0; t < 20; ++t) {
                CHECK(moksha_prefill(ctx, &prompt[t], 1, l_single.data()) == MOKSHA_OK, "single prefill bonsai");
            }
            float max_err = 0.0f;
            const float cos_bs = cosine_similarity(l_batch.data(), l_single.data(), 256, &max_err);
            CHECK(cos_bs > 0.999999f && max_err < 1e-5f,
                  "Batched layer-major prefill diverged from single-token prefill on Bonsai Hadamard model!");

            moksha_close(ctx);
            (void)std::remove(gpath.c_str());
            (void)names;
        }
        std::printf("  [PASS] All 5 PrismML Bonsai Formats (Q1_0, PQ1_0, Q2_0, PQ2_0, PTQ1_0) + Batched Prefill Exact!\n");
    }

    // 3. Verify Qwen 3.5 MoE (PQ2_0 + PTQ1_0 + Q1_0) Dual-Regime RESIDENT vs PAGED_ASYNC 0-Byte Diff!
    {
        const std::string moe_p = moksha::test::temp_file_path("moksha_gateE_q35moe.gguf");
        CHECK(write_qwen35moe_gguf(moe_p.c_str()), "write qwen35moe gguf");

        auto run_moe = [&](moksha_io_regime_t reg, float frac, std::vector<float>& out_l) -> bool {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.io_regime            = reg;
            cfg.expert_slot_fraction = frac;
            cfg.enable_speculative   = false;
            moksha_context_t* c      = nullptr;
            if (moksha_open(moe_p.c_str(), &cfg, &c) != MOKSHA_OK) return false;
            out_l.resize(256);
            if (moksha_prefill(c, prompt, 18, out_l.data()) != MOKSHA_OK) { moksha_close(c); return false; }
            if (moksha_decode_step(c, 55, out_l.data()) != MOKSHA_OK) { moksha_close(c); return false; }
            moksha_close(c);
            return true;
        };

        std::vector<float> l_res, l_pag;
        CHECK(run_moe(MOKSHA_IO_RESIDENT, 1.0f, l_res), "qwen35moe RESIDENT failed");
        CHECK(run_moe(MOKSHA_IO_PAGED_ASYNC, 0.35f, l_pag), "qwen35moe PAGED_ASYNC failed");
        CHECK(std::memcmp(l_res.data(), l_pag.data(), 256 * sizeof(float)) == 0,
              "qwen35moe RESIDENT vs PAGED_ASYNC 0-byte logit diff violated!");
        (void)std::remove(moe_p.c_str());
        std::printf("  [PASS] Qwen 3.5 MoE (PTQ1_0 Experts + Q1_0 Shared + PQ2_0 Trunk): 0-BYTE DIFF RESIDENT vs PAGED_ASYNC!\n");
    }

    // 4. Verify Native NextN Multi-Token Prediction (il = n_layers) Lossless Speculative Decoding!
    {
        const std::string nx_p = moksha::test::temp_file_path("moksha_gateE_nextn.gguf");
        CHECK(write_qwen35_or_prism_gguf(nx_p.c_str(), moksha::GgmlType::PQ2_0, true, true), "write nextn gguf");

        moksha_sample_params_t sp;
        moksha_default_sample_params(&sp);
        sp.temperature = 0.0f;

        // Baseline greedy single-step trajectory
        std::vector<int32_t> ref_toks;
        {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.enable_speculative = false;
            moksha_context_t* c    = nullptr;
            CHECK(moksha_open(nx_p.c_str(), &cfg, &c) == MOKSHA_OK, "open nextn baseline");
            std::vector<float> lgt(256);
            CHECK(moksha_prefill(c, prompt, 12, lgt.data()) == MOKSHA_OK, "prefill nextn baseline");
            int32_t cur = moksha_sample(c, lgt.data(), &sp, nullptr, 0);
            ref_toks.push_back(cur);
            for (int s = 0; s < 12; ++s) {
                CHECK(moksha_decode_step(c, cur, lgt.data()) == MOKSHA_OK, "decode nextn baseline");
                cur = moksha_sample(c, lgt.data(), &sp, nullptr, 0);
                ref_toks.push_back(cur);
            }
            moksha_close(c);
        }

        // NextN Speculative Decoding trajectory (with GDN checkpoint/rollback!)
        std::vector<int32_t> spec_toks;
        moksha_stats_t st{};
        {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.enable_speculative = true;
            cfg.max_draft_tokens   = 3;
            moksha_context_t* c    = nullptr;
            CHECK(moksha_open(nx_p.c_str(), &cfg, &c) == MOKSHA_OK, "open nextn speculative");
            std::vector<float> lgt(256);
            CHECK(moksha_prefill(c, prompt, 12, lgt.data()) == MOKSHA_OK, "prefill nextn speculative");
            int32_t cur = moksha_sample(c, lgt.data(), &sp, nullptr, 0);
            spec_toks.push_back(cur);
            while (spec_toks.size() < ref_toks.size()) {
                int32_t acc[8];
                const int32_t n_acc = moksha_decode_speculative(c, cur, &sp, acc, 8);
                CHECK(n_acc >= 1, "NextN decode_speculative failed");
                for (int32_t i = 0; i < n_acc && spec_toks.size() < ref_toks.size(); ++i) {
                    cur = acc[i];
                    spec_toks.push_back(cur);
                }
            }
            moksha_get_stats(c, &st);
            moksha_close(c);
        }

        (void)std::remove(nx_p.c_str());
        CHECK(spec_toks == ref_toks && st.spec_verify_steps > 0,
              "NextN MTP speculative trajectory diverged from exact greedy target!");
        std::printf("  [PASS] NextN MTP Decoder Block (il=n_layers): 100%% exact target tokens across %llu verify steps!\n",
                    static_cast<unsigned long long>(st.spec_verify_steps));
    }

    // 5. Verify Audit Hardening: ARD >256-panel dynamic scratch + Telemetry JSON escaping!
    {
        const moksha::KernelTable& sk = moksha::get_scalar_kernels();
        constexpr uint32_t big_d  = 32;
        constexpr uint32_t big_ff = 260 * 256; // 260 panels (> old 256 stack cap!)
        std::vector<float> wu(static_cast<size_t>(big_ff) * big_d, 0.01f);
        std::vector<float> wd(static_cast<size_t>(big_d) * big_ff, 0.01f);
        moksha::StaticArena ar;
        CHECK(ar.init(16ULL << 20), "init arena for >256 ARD test");
        moksha::ArdLayerWeightsMeta meta{};
        CHECK(moksha::build_ard_layer_meta(sk, moksha::GgmlType::F32, nullptr,
                                           moksha::GgmlType::F32, wu.data(),
                                           moksha::GgmlType::F32, wd.data(),
                                           big_d, big_ff, false, ar, &meta),
              "build_ard_layer_meta failed for 260 panels");
        CHECK(meta.n_panels == 260 && meta.down_frob_norm[259] > 0.0f, "260-panel ARD norm invalid");
        ar.release();

        const std::string jpath = moksha::test::temp_file_path("moksha_gateE_telemetry.jsonl");
        moksha::TelemetryLogger tlog;
        CHECK(tlog.open(jpath.c_str()), "open telemetry logger");
        moksha::CpuFeatures cpu = moksha::detect_cpu_features();
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        tlog.log_open_event("C:\\models\\\"tricky\"\nmodel.gguf", cpu, cfg, 1024, false);
        tlog.close();

        FILE* fp = std::fopen(jpath.c_str(), "rb");
        CHECK(fp != nullptr, "reopen telemetry jsonl");
        char buf[1024] = {};
        const size_t nr = std::fread(buf, 1, sizeof(buf) - 1, fp);
        std::fclose(fp);
        (void)std::remove(jpath.c_str());
        CHECK(nr > 0 && std::strstr(buf, "C:\\\\models\\\\\\\"tricky\\\"\\nmodel.gguf") != nullptr,
              "TelemetryLogger failed to JSON-escape quotes/backslashes/newlines!");
        std::printf("  [PASS] Audit Hardening: 260-Panel ARD Dynamic Scratch + JSONL Path Escaping Verified!\n");
    }

    std::printf("=== ALL GATE E PRISMML, QWEN 3.5, NEXTN & HARDENING TESTS PASSED ===\n");
    return 0;
}
