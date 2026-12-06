#include "src/vm/binding_spec.h"

#include <cstdio>
#include <cstring>

namespace moksha {

namespace {

// One row of a tensor: the GGUF geometry the binder will use. Kept in one place so
// the declaration and the binder cannot disagree about orientation -- cols is ne[0],
// rows is ne[1] (or 1 for a 1-D tensor). Note that this matches TensorBinding and is
// the TRANSPOSE of the way the quantized weights are written in a GGUF: a linear
// layer [out, in] stores cols = in, rows = out.
bool check_one(const GgufReader& gguf, const TensorRequirement& r,
               ResolvedRequirement* out) noexcept {
    out->req = r;
    const GgufTensorInfo* ti = gguf.find_tensor(r.name);
    if (!ti || ti->byte_size == 0) {
        out->present  = false;
        out->shape_ok = false;
        out->detail   = "absent from the file index";
        return false;
    }
    out->present     = true;
    out->actual_cols = static_cast<uint32_t>(ti->ne[0]);
    out->actual_rows = static_cast<uint32_t>((ti->n_dims >= 2) ? ti->ne[1] : 1);

    // A declared 0 means "not checked" -- used where the true extent is derived from
    // another bound tensor rather than from a hyper-parameter.
    const bool cols_ok = (r.want_cols == 0) || (r.want_cols == out->actual_cols);
    const bool rows_ok = (r.want_rows == 0) || (r.want_rows == out->actual_rows) ||
                         (r.want_rows_alt != 0 && r.want_rows_alt == out->actual_rows);

    // A tensor declared 2-D must actually be 2-D: a 1-D tensor of the right element
    // count would satisfy the extents and then be dereferenced as a matrix. This is
    // the check that a transposing arch fails, and it is why the declaration carries
    // n_dims information implicitly through want_rows != 1.
    const bool dims_ok = (r.want_rows == 0) || (r.want_rows == 1) || (ti->n_dims >= 2);

    out->shape_ok = cols_ok && rows_ok && dims_ok;
    out->detail   = out->shape_ok ? nullptr : "declared shape does not match the file";
    return out->shape_ok;
}

void copy_name(char* dst, std::size_t cap, const char* src) noexcept {
    std::size_t i = 0;
    if (src) {
        for (; src[i] && i + 1 < cap; ++i) dst[i] = src[i];
    }
    dst[i] = '\0';
}

// Shared accumulator state for the two array-filling sinks.
struct FillState {
    BindingSpec* spec = nullptr;
    bool         ok   = true;
};

void fill_on_tensor(void* ctx, const TensorRequirement& r) noexcept {
    FillState* st = static_cast<FillState*>(ctx);
    if (!st->ok || !st->spec) return;
    BindingSpec& s = *st->spec;
    if (r.layer == 0xFF) {
        if (s.n_model < BindingSpec::kMaxPerLayer) s.model[s.n_model++] = r;
        else st->ok = false;
    } else {
        const uint32_t l = r.layer;
        if (l < ModelHParams::kMaxLayers && s.n_layers[l] < BindingSpec::kMaxPerLayer) {
            s.layers[l][s.n_layers[l]++] = r;
        } else {
            st->ok = false;
        }
    }
}

void fill_on_group(void* ctx, const AnyOfGroup& g) noexcept {
    FillState* st = static_cast<FillState*>(ctx);
    if (!st->ok || !st->spec) return;
    if (st->spec->n_groups >= BindingSpec::kMaxGroups) { st->ok = false; return; }
    st->spec->groups[st->spec->n_groups++] = g;
}

// Streaming check for check_required_tensors(): no array, no allocation.
struct StreamState {
    const GgufReader* gguf  = nullptr;
    uint32_t          n_bad = 0;
    RequiredFailure*  first = nullptr;
};

void stream_on_tensor(void* ctx, const TensorRequirement& r) noexcept {
    StreamState* st = static_cast<StreamState*>(ctx);
    if (r.severity != Severity::REQUIRED) return;
    ResolvedRequirement rr{};
    if (check_one(*st->gguf, r, &rr)) return;
    ++st->n_bad;
    if (st->first && st->first->name[0] == '\0') {
        copy_name(st->first->name, sizeof(st->first->name), r.name);
        st->first->role    = r.role;
        st->first->present = rr.present;
    }
}

void stream_on_group(void* ctx, const AnyOfGroup& g) noexcept {
    StreamState* st = static_cast<StreamState*>(ctx);
    if (g.severity != Severity::REQUIRED) return;
    // Any spelling present AND shaped right satisfies the group. The per-tensor
    // visitor above already checks whichever one exists, so this only has to decide
    // whether ANY of them exists at all -- but it must still verify the shape, or a
    // layer whose Q projection is the wrong size would satisfy the group while
    // failing its own (OPTIONAL) entry, which is exactly the hole Gate AD6 found.
    const char* blame = g.name[0];
    bool any = false;
    for (uint32_t i = 0; i < g.n; ++i) {
        TensorRequirement r{};
        copy_name(r.name, sizeof(r.name), g.name[i]);
        r.want_cols     = g.cols[i];
        r.want_rows     = g.rows[i];
        r.want_rows_alt = g.rows_alt[i];
        ResolvedRequirement rr{};
        const bool ok = check_one(*st->gguf, r, &rr);
        if (rr.present) blame = g.name[i];
        if (ok) { any = true; break; }
    }
    if (any) return;
    ++st->n_bad;
    if (st->first && st->first->name[0] == '\0') {
        copy_name(st->first->name, sizeof(st->first->name), blame);
        st->first->role    = TensorRole::Q_PROJ;
        st->first->present = true;
    }
}

} // namespace

const char* role_name(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::TOKEN_EMBD:        return "token embedding table";
        case TensorRole::OUTPUT_NORM:       return "final RMSNorm";
        case TensorRole::OUTPUT_HEAD:       return "output projection";
        case TensorRole::ATTN_NORM:         return "attention pre-norm";
        case TensorRole::Q_PROJ:            return "query projection";
        case TensorRole::K_PROJ:            return "key projection";
        case TensorRole::V_PROJ:            return "value projection";
        case TensorRole::QKV_PROJ:          return "fused QKV projection";
        case TensorRole::O_PROJ:            return "attention output projection";
        case TensorRole::Q_NORM:            return "per-head query norm";
        case TensorRole::K_NORM:            return "per-head key norm";
        case TensorRole::Q_A_PROJ:          return "MLA query up-projection";
        case TensorRole::Q_A_NORM:          return "MLA query latent norm";
        case TensorRole::Q_B_PROJ:          return "MLA query down-projection";
        case TensorRole::KV_A_PROJ:         return "MLA KV down-projection";
        case TensorRole::KV_A_NORM:         return "MLA KV latent norm";
        case TensorRole::KV_B_PROJ:         return "MLA KV up-projection";
        case TensorRole::FFN_NORM:          return "FFN pre-norm";
        case TensorRole::FFN_GATE:          return "FFN gate (selects the activation)";
        case TensorRole::FFN_UP:            return "FFN up-projection";
        case TensorRole::FFN_DOWN:          return "FFN down-projection";
        case TensorRole::FFN_ROUTER:        return "MoE router";
        case TensorRole::FFN_GATE_INP_SHEXP:return "shared-expert sigmoid gate";
        case TensorRole::GDN_IN:            return "fused GDN input projection";
        case TensorRole::GDN_GATE:          return "GDN output gate";
        case TensorRole::GDN_ALPHA:         return "GDN decay projection";
        case TensorRole::GDN_BETA:          return "GDN write-rate projection";
        case TensorRole::GDN_CONV_W:        return "GDN short-conv weights";
        case TensorRole::GDN_CONV_B:        return "GDN short-conv bias";
        case TensorRole::GDN_A_LOG:         return "GDN state decay (A_log)";
        case TensorRole::GDN_DT_BIAS:       return "GDN timestep bias";
        case TensorRole::GDN_NORM:          return "GDN output norm";
        default:                            return "tensor";
    }
}

bool enumerate_binding_requirements(const GgufReader& gguf, const ModelHParams& hp,
                                    bool stream_dense_ffn,
                                    const RequirementSink& sink) noexcept {
    const uint32_t dm = hp.d_model;
    if (dm == 0 || hp.n_layers == 0) return false;

    auto add = [&](const char* name, TensorRole role, Severity sev,
                   uint32_t cols, uint32_t rows, uint8_t layer) noexcept -> bool {
        if (!sink.on_tensor) return true;
        TensorRequirement r{};
        copy_name(r.name, sizeof(r.name), name);
        r.role    = role;
        r.severity = sev;
        r.want_cols = cols;
        r.want_rows = rows;
        r.layer     = layer;
        sink.on_tensor(sink.ctx, r);
        return true;
    };

    // ---- model level ---------------------------------------------------------
    // The embedding table is [n_vocab, d_model] as a linear layer: rows = n_vocab.
    // n_vocab itself is derived FROM this tensor when the arch block omits it
    // (arch_registry.cpp), so it is checked on cols only and the rows check is done
    // against the resolved hp.n_vocab -- which is the value the forward pass indexes
    // with. A file whose token_embd has fewer rows than the tokenizer has ids would
    // otherwise read past the end of the table on a high token id.
    add("token_embd.weight", TensorRole::TOKEN_EMBD, Severity::REQUIRED, dm, hp.n_vocab, 0xFF);
    add("output_norm.weight", TensorRole::OUTPUT_NORM, Severity::REQUIRED, dm, 1, 0xFF);
    // The head is either its own tensor or tied to the embedding. Both are legal; the
    // binder falls back, so the requirement is conditional on the tensor existing.
    if (gguf.find_tensor("output.weight") == nullptr) {
        // tied: nothing to require
    } else {
        add("output.weight", TensorRole::OUTPUT_HEAD, Severity::REQUIRED, dm, hp.n_vocab, 0xFF);
    }

    // ---- per layer -----------------------------------------------------------
    const uint32_t hd    = hp.head_dim;
    const uint32_t q_dim = hp.n_heads * hd;
    const uint32_t k_dim = hp.n_kv_heads * hd;
    const uint32_t v_dim = hp.n_kv_heads * hp.eff_v_head_dim();
    const uint32_t ao_dim = hp.n_heads * hp.eff_v_head_dim();

    // GDN layers do not have attention geometry. Their q/k/v projections are sized by
    // the delta-rule head split -- group_count x state_size for q and k, time_step_rank
    // x (inner_size / time_step_rank) for v -- and the forward pass slices them that way
    // (src/vm/engine.cpp, g_qdim/g_kdim/g_vdim). Declaring the ATTENTION widths here was
    // a live false refusal: a split-name GDN file that declares its ssm.* geometry
    // (which is what every real converter writes) failed the shape check on every
    // linear-attention layer. It escaped notice because no fixture declared ssm
    // geometry at all, so both sides defaulted to attention widths and agreed.
    //
    // Same fallback as the engine when a GDN file declares no ssm geometry: attention
    // widths. That is a real, supported layout, not a guess.
    const bool     gdn_geo  = hp.ssm_dt_rank > 0;
    const uint32_t g_qk_dim = gdn_geo ? (hp.gdn_n_k_heads() * hp.gdn_k_head_dim()) : q_dim;
    const uint32_t g_v_dim  = gdn_geo ? (hp.gdn_n_v_heads() * hp.gdn_v_head_dim()) : v_dim;
    const uint32_t g_z_dim  = gdn_geo ? (hp.gdn_n_v_heads() * hp.gdn_v_head_dim()) : ao_dim;

    char name[96];
    // n_main_layers, not n_layers: an inline MTP block is declared inside block_count
    // and holds no decoder tensors. Requiring attn_qkv on it rejects every file that
    // ships its MTP head inline (unsloth / bartowski / lmstudio-community all do).
    for (uint32_t l = 0; l < hp.n_main_layers && l < ModelHParams::kMaxLayers; ++l) {
        const bool is_gdn = hp.layer_is_gdn(l);
        const bool is_mla = hp.layer_is_mla(l);
        const uint8_t li  = static_cast<uint8_t>(l);

        auto ladd = [&](const char* suffix, TensorRole role, Severity sev,
                        uint32_t cols, uint32_t rows) noexcept {
            std::snprintf(name, sizeof(name), "blk.%u.%s", l, suffix);
            add(name, role, sev, cols, rows, li);
        };
        // Same, but with the alternates a gated-attention Q projection may have.
        // `want_q_rows` defaults to the attention width and is overridden on a GDN
        // layer, where attn_q is the delta-rule Q projection (group_count x state_size)
        // rather than n_heads x head_dim. The doubled-row alternate below stays tied to
        // the same width, because a gated Q packs its gate beside its own projection.
        auto ladd_q = [&](const char* suffix, Severity sev,
                          uint32_t want_q_rows) noexcept {
            std::snprintf(name, sizeof(name), "blk.%u.%s", l, suffix);
            add(name, TensorRole::Q_PROJ, sev, dm, want_q_rows, li);
            // Gated-attention architectures (Qwen 3.5 / Next) pack the output gate
            // into the same matrix, doubling its row count. The binder already
            // detects this (`wq_has_interleaved_gate`); the declaration has to allow
            // it, or it rejects a checkpoint the forward pass handles correctly.
            //
            // Patched onto the entry just emitted rather than emitted twice: two
            // entries for one tensor would be checked twice, reported twice on
            // failure, and would make the array and streaming paths disagree about
            // the entry count.
            if (sink.on_tensor) {
                TensorRequirement r{};
                copy_name(r.name, sizeof(r.name), name);
                r.role = TensorRole::Q_PROJ;
                r.severity = sev;
                r.want_cols = dm;
                r.want_rows = want_q_rows;
                r.want_rows_alt = 2u * want_q_rows;
                r.layer = li;
                sink.on_tensor(sink.ctx, r);
            }
        };

        // TOLERATED, not required. See the long note on kAttnRequires in
        // gguf/arch_registry.cpp: published checkpoints exist whose parameter count leaves
        // no room for a trained pre-attention gain (ighoshsubho/Bitnet-SmolLM-135M carries
        // 7 norm vectors -- 6 ffn_norm + 1 output_norm -- and nothing else). The binder
        // reconstructs the gain as the constant 1.0, which is exact for RMSNorm, and warns.
        // Promoting this back to REQUIRED rejects files the publisher shipped complete.
        ladd("attn_norm.weight", TensorRole::ATTN_NORM, Severity::OPTIONAL, dm, 1);
        ladd("ffn_norm.weight", TensorRole::FFN_NORM, Severity::OPTIONAL, dm, 1);

        if (is_mla) {
            if (hp.q_lora_rank > 0) {
                ladd("attn_q_a.weight", TensorRole::Q_A_PROJ, Severity::REQUIRED, dm, hp.q_lora_rank);
                ladd("attn_q_b.weight", TensorRole::Q_B_PROJ, Severity::REQUIRED,
                     hp.q_lora_rank, q_dim);
            } else {
                ladd_q("attn_q.weight", Severity::REQUIRED, q_dim);
            }
            ladd("attn_kv_a_mqa.weight", TensorRole::KV_A_PROJ, Severity::REQUIRED,
                 dm, hp.kv_lora_rank + hp.qk_rope_head_dim);
            ladd("attn_kv_b.weight", TensorRole::KV_B_PROJ, Severity::REQUIRED,
                 hp.kv_lora_rank, hp.n_kv_heads * (hp.qk_nope_head_dim + hp.eff_v_head_dim()));
            ladd("attn_output.weight", TensorRole::O_PROJ, Severity::REQUIRED, ao_dim, dm);
        } else {
            // The input projection is written three ways across exporters and the
            // binder accepts all three (fused ssm_in, fused attn_qkv, separate q/k/v).
            // Naming any one of them REQUIRED would reject checkpoints this engine
            // currently loads and runs; naming them all OPTIONAL and stopping there
            // would accept a file with NONE of them, which is a silently zero-input
            // attention layer. So: each is OPTIONAL on its own, and one any-of group
            // requires that at least one spelling is actually there.
            ladd("ssm_in.weight", TensorRole::GDN_IN, Severity::OPTIONAL, dm, 0);
            ladd("attn_qkv.weight", TensorRole::QKV_PROJ, Severity::OPTIONAL, dm,
                 is_gdn ? 0u : (q_dim + k_dim + v_dim));
            ladd_q("attn_q.weight", Severity::OPTIONAL, is_gdn ? g_qk_dim : q_dim);
            // Fused layouts: current converters write these INSTEAD of the split names.
            // They are members of the same any-of group -- declaring them outside it
            // would make a fused file fail the group ("no ssm_in, no attn_qkv, no
            // attn_q") even though its fused tensor supplies all of them. Extent 0 in
            // both columns because the two layouts have different row counts
            // (q+k+v+z for qkvz, q+k+v and a separate gate for qkv_gate) and this
            // declaration does not know which arch it is looking at.
            ladd("attn_qkvz.weight", TensorRole::QKV_PROJ, Severity::OPTIONAL, 0, 0);
            ladd("attn_qkv_gate.weight", TensorRole::QKV_PROJ, Severity::OPTIONAL, 0, 0);
            // GDN layers carry delta-rule geometry here, attention layers carry attention
            // geometry. See the note on g_qk_dim above: declaring the attention widths
            // for both was a live false refusal on every split-name GDN file that
            // declares its ssm.* metadata, which is what real converters write.
            ladd("attn_k.weight", TensorRole::K_PROJ, Severity::OPTIONAL, dm,
                 is_gdn ? g_qk_dim : k_dim);
            ladd("attn_v.weight", TensorRole::V_PROJ, Severity::OPTIONAL, dm,
                 is_gdn ? g_v_dim : v_dim);
            if (sink.on_group) {
                AnyOfGroup g{};
                std::snprintf(g.name[0], sizeof(g.name[0]), "blk.%u.ssm_in.weight", l);
                std::snprintf(g.name[1], sizeof(g.name[1]), "blk.%u.attn_qkv.weight", l);
                std::snprintf(g.name[2], sizeof(g.name[2]), "blk.%u.attn_q.weight", l);
                std::snprintf(g.name[3], sizeof(g.name[3]), "blk.%u.attn_qkvz.weight", l);
                std::snprintf(g.name[4], sizeof(g.name[4]), "blk.%u.attn_qkv_gate.weight", l);
                g.cols[0] = dm;     g.rows[0] = 0;          // fused width unknown here
                g.cols[1] = dm;     g.rows[1] = 0;
                g.cols[2] = dm;     g.rows[2] = is_gdn ? g_qk_dim : q_dim;
                g.cols[3] = dm;     g.rows[3] = 0;
                g.cols[4] = dm;     g.rows[4] = 0;
                g.rows_alt[2] = 2u * (is_gdn ? g_qk_dim : q_dim);
                // attn_qkv on a NON-GDN layer is Qwen v1's fused [q|k|v] projection, and
                // it exists INSTEAD of attn_q. Leaving it at rows 0 (the "fused width
                // unknown" escape meant for the GDN layouts) whitelisted any row count,
                // so it was neither a usable declaration nor a check. Its width is known:
                // n_heads*head_dim + n_kv_heads*head_dim(+v_dim).
                g.rows[1] = is_gdn ? 0u : (q_dim + k_dim + v_dim);
                g.n = 5;
                g.layer = li;
                g.severity = Severity::REQUIRED;
                sink.on_group(sink.ctx, g);
            }

            if (is_gdn) {
                // TOLERATED, not REQUIRED. The binder's own comment calls these
                // tolerated variants, and a GDN layer without alpha/beta runs a
                // documented constant-decay recurrence rather than a broken one.
                // The change here is that the tolerance is now DECLARED and REPORTED
                // instead of silent -- it appears in the open-time warning list.
                ladd("ssm_alpha.weight", TensorRole::GDN_ALPHA, Severity::TOLERATED, dm, 0);
                ladd("ssm_beta.weight", TensorRole::GDN_BETA, Severity::TOLERATED, dm, 0);
                ladd("ssm_conv1d.weight", TensorRole::GDN_CONV_W, Severity::TOLERATED, 0, 0);
                ladd("ssm_a", TensorRole::GDN_A_LOG, Severity::TOLERATED, 0, 0);
                ladd("ssm_norm.weight", TensorRole::GDN_NORM, Severity::TOLERATED, 0, 0);
                // The output gate, at the width the forward pass consumes (g_zdim), and
                // in each of the three layouts a converter can write: a separate
                // attn_gate, a row range of attn_qkv_gate, or the z band of attn_qkvz.
                // Declaring only the first made a fused checkpoint look incomplete.
                ladd("attn_gate.weight", TensorRole::GDN_GATE, Severity::TOLERATED, dm, g_z_dim);
                ladd("ssm_beta_alpha.weight", TensorRole::GDN_BETA, Severity::TOLERATED, dm, 0);
                ladd("ssm_ba.weight", TensorRole::GDN_BETA, Severity::TOLERATED, dm, 0);
            }
            // O projection: attn_output, or ssm_out on a GDN-only stack.
            ladd("attn_output.weight", TensorRole::O_PROJ, Severity::OPTIONAL, ao_dim, dm);
        }

        if (hp.layer_is_moe(l)) {
            ladd("ffn_gate_inp.weight", TensorRole::FFN_ROUTER, Severity::REQUIRED,
                 dm, hp.n_experts + hp.n_null_experts);
            // THE TENSORS THIS WHOLE CHANGE IS ABOUT. Declared REQUIRED: the
            // architecture file says this layer has a shared expert, so the forward
            // pass will add one to every token's residual stream. Binding it to
            // nullptr silently omits a term instead.
            if (hp.n_shared_experts > 0 && hp.act_kind != ActKind::RELU2) {
                ladd("ffn_gate_shexp.weight", TensorRole::FFN_GATE, Severity::REQUIRED,
                     dm, hp.n_ff);
            }
            if (hp.n_shared_experts > 0) {
                ladd("ffn_up_shexp.weight", TensorRole::FFN_UP, Severity::REQUIRED, dm, hp.n_ff);
                ladd("ffn_down_shexp.weight", TensorRole::FFN_DOWN, Severity::REQUIRED, hp.n_ff, dm);
            }
            // A scalar sigmoid gate; only present on the models that use it, and the
            // forward pass multiplies by 1.0 when it is absent.
            ladd("ffn_gate_inp_shexp.weight", TensorRole::FFN_GATE_INP_SHEXP,
                 Severity::OPTIONAL, dm, 1);
        } else {
            // THE OTHER ONE. ffn_up and ffn_down were already checked; ffn_gate was
            // not, and its absence changes the activation (engine.cpp:1778 branches on
            // w_gate.ptr). A dense layer whose gate is missing is a dense layer with a
            // different nonlinearity, which is why it must be refused rather than
            // defaulted. stream_dense_ffn changes only WHERE the bytes come from, not
            // whether the tensor must exist, so the requirement is identical either
            // way -- this check never reads tensor bytes.
            if (hp.act_kind != ActKind::RELU2) {
                ladd("ffn_gate.weight", TensorRole::FFN_GATE, Severity::REQUIRED, dm, hp.n_ff);
            }
            ladd("ffn_up.weight", TensorRole::FFN_UP, Severity::REQUIRED, dm, hp.n_ff);
            ladd("ffn_down.weight", TensorRole::FFN_DOWN, Severity::REQUIRED, hp.n_ff, dm);
        }
        (void)stream_dense_ffn;
    }
    return true;
}

bool build_binding_spec(const GgufReader& gguf, const ModelHParams& hp,
                        bool stream_dense_ffn, BindingSpec* out) noexcept {
    if (!out) return false;
    // reset(), not "*out = BindingSpec{}" -- see the comment on reset(). The spec is
    // ~1 MiB and the caller owns it; building a second one here to copy from is what
    // made this function's frame 115 KiB and crashed the Windows runner.
    out->reset();
    FillState st{out, true};
    RequirementSink sink{fill_on_tensor, fill_on_group, &st};
    if (!enumerate_binding_requirements(gguf, hp, stream_dense_ffn, sink)) return false;
    return st.ok;
}

uint32_t check_binding_spec(const GgufReader& gguf, const BindingSpec& spec,
                            ResolvedRequirement* out, uint32_t out_cap,
                            const char** first_detail) noexcept {
    if (first_detail) *first_detail = nullptr;
    uint32_t n_out = 0;
    uint32_t n_required_fail = 0;

    auto visit = [&](const TensorRequirement& r) noexcept {
        if (n_out >= out_cap) return;
        ResolvedRequirement& rr = out[n_out++];
        check_one(gguf, r, &rr);
        if (rr.req.severity == Severity::REQUIRED && !rr.shape_ok) {
            ++n_required_fail;
            if (first_detail && !*first_detail) *first_detail = rr.detail;
        }
    };

    for (uint32_t i = 0; i < spec.n_model; ++i) visit(spec.model[i]);
    for (uint32_t l = 0; l < ModelHParams::kMaxLayers; ++l) {
        for (uint32_t i = 0; i < spec.n_layers[l]; ++i) visit(spec.layers[l][i]);
    }

    // Any-of groups: at least one spelling must be present AND shaped right. The
    // per-spelling entries above are OPTIONAL, so they do not fail on their own --
    // which is why a group that only checked presence would let a wrongly-sized Q
    // projection through. Gate AD6 found exactly that.
    const uint32_t n_flat = n_out;
    for (uint32_t gi = 0; gi < spec.n_groups; ++gi) {
        const AnyOfGroup& g = spec.groups[gi];
        // Delegates to the same per-member decision the streaming path uses, so the
        // two forms cannot disagree about whether a file satisfies a group.
        bool any = false;
        const char* blame = g.name[0];
        for (uint32_t i = 0; i < g.n && !any; ++i) {
            TensorRequirement r{};
            copy_name(r.name, sizeof(r.name), g.name[i]);
            r.want_cols     = g.cols[i];
            r.want_rows     = g.rows[i];
            r.want_rows_alt = g.rows_alt[i];
            ResolvedRequirement rr{};
            const bool ok = check_one(gguf, r, &rr);
            if (rr.present) blame = g.name[i];
            if (ok) any = true;
        }
        (void)n_flat;
        if (any) continue;
        if (g.severity == Severity::REQUIRED) {
            ++n_required_fail;
            if (first_detail && !*first_detail) {
                *first_detail = "no input projection under any accepted spelling";
            }
        }
        if (n_out < out_cap) {
            ResolvedRequirement& rr = out[n_out++];
            // Name the spelling that is actually present but malformed, when there is
            // one. "no input projection" is the wrong message for a layer that has one
            // of the wrong shape: the user's fix is different and so is the diagnosis.
            copy_name(rr.req.name, sizeof(rr.req.name), blame);
            rr.req.role     = TensorRole::Q_PROJ;
            rr.req.severity = g.severity;
            rr.req.layer    = g.layer;
            rr.present      = false;
            rr.shape_ok     = false;
            rr.detail       = any ? nullptr : "none of the accepted spellings are present";
        }
    }
    return n_required_fail;
}

uint32_t check_required_tensors(const GgufReader& gguf, const ModelHParams& hp,
                                bool stream_dense_ffn,
                                RequiredFailure* first) noexcept {
    if (first) *first = RequiredFailure{};
    StreamState st{&gguf, 0, first};
    RequirementSink sink{stream_on_tensor, stream_on_group, &st};
    if (!enumerate_binding_requirements(gguf, hp, stream_dense_ffn, sink)) {
        // Unusable hyper-parameters: report one failure rather than zero, because
        // "nothing is wrong" and "nothing could be checked" must not be the same
        // answer.
        if (first) copy_name(first->name, sizeof(first->name), "(model hyper-parameters)");
        return 1;
    }
    return st.n_bad;
}

} // namespace moksha
