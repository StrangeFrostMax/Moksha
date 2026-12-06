// ============================================================================
// Gate AM -- the layouts that current Qwen checkpoints actually ship in.
//
// WHY THIS GATE EXISTS
//
// Gate AL loads every Qwen architecture string and reports 12/12. It nevertheless
// could not have caught the thing that matters, because it builds its own fixtures in
// the layout this engine already understood. Two facts about the published files were
// not represented anywhere in the test suite:
//
//   1  llama.cpp's converter stacks same-input projections on ROWS before writing:
//      blk.N.attn_qkv_gate = [attn_qkv | attn_gate] and blk.N.ssm_beta_alpha =
//      [ssm_beta | ssm_alpha]. Files converted before that change keep the split
//      names, so BOTH layouts are in circulation and both must load.
//
//   2  Files that inline the NextN/MTP head declare block_count = N + 1 with
//      nextn_predict_layers = 1, so the last declared block is not a decoder layer.
//
// Both were fixed, and both fixed the same way a fixture can prove: write the same
// weights in both layouts and require the logits to be IDENTICAL. Acceptance alone
// would pass on a split at the wrong boundary, which is the failure this is really
// guarding against -- a gate built from q rows has exactly the right shape.
//
// WHAT THIS GATE DOES NOT PROVE
//   It does not prove a real GGUF loads. The fixtures are this engine's own writer, so
//   they cannot show that a converter's tensor set is complete. What they do prove is
//   that the row arithmetic is right, that the layouts are interchangeable, and that
//   the arch string a real Qwen3.8-27B file declares takes the zero-centered path.
// ============================================================================
#include "include/moksha.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"
#include "tests/synthetic_gguf.h"

static int g_checks = 0;
static int g_fail   = 0;

static void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fail;
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
}

// A hybrid qwen35 shaped like the real thing: 3 GDN layers per attention layer, GDN
// geometry declared the way a converter declares it (key heads != value heads, because
// a tiled-head fixture would not exercise the split at all).
static moksha::test::SynthModelSpec base_spec() {
    moksha::test::SynthModelSpec s{};
    s.arch             = "qwen35";
    s.n_vocab          = 320;
    s.n_layers         = 4;      // 3 GDN + 1 attention (stride 4)
    s.d_model          = 128;
    s.n_heads          = 4;
    s.n_kv_heads       = 2;
    s.n_ff             = 256;
    s.gdn_stride       = 4;
    s.include_qk_norm  = true;
    s.include_full_gdn = true;
    return s;
}

struct Run {
    bool               ok = false;
    std::vector<float> logits;
    const char*        why = "";
};

static Run run_model(const std::string& path, uint32_t n_vocab) {
    Run r{};
    const int32_t prompt[6] = {1, 42, 87, 123, 42, 87};

    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.n_compute_threads = 2;
    cfg.n_io_threads      = 2;
    cfg.max_seq_len       = 128;

    moksha_context_t* ctx = nullptr;
    const moksha_status_t st = moksha_open(path.c_str(), &cfg, &ctx);
    if (st != MOKSHA_OK) {
        r.why = moksha_status_string(st);
        return r;
    }
    r.logits.resize(n_vocab);
    if (moksha_prefill(ctx, prompt, 6, r.logits.data()) != MOKSHA_OK) {
        r.why = "prefill failed";
        moksha_close(ctx);
        return r;
    }
    moksha_close(ctx);
    r.ok = true;
    return r;
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    std::printf("Gate AM -- fused GDN layouts and the MTP block\n");

    const uint32_t n_vocab = 320;

    // ------------------------------------------------------------------ AM1 --
    // Baseline: the split layout the engine has always understood.
    const std::string p_split = moksha::test::temp_file_path("gateAM_split.gguf");
    {
        moksha::test::SynthModelSpec s = base_spec();
        check(moksha::test::write_synthetic_model_gguf(p_split.c_str(), s),
              "AM1 split-layout fixture written");
    }

    // ------------------------------------------------------------------ AM2 --
    // The fused layout, same weights. Parse level first: the fused names have to be
    // DISCOVERED, because the binder's decision depends on them.
    const std::string p_fused = moksha::test::temp_file_path("gateAM_fused.gguf");
    {
        moksha::test::SynthModelSpec s = base_spec();
        s.fused_gdn_layout = true;
        check(moksha::test::write_synthetic_model_gguf(p_fused.c_str(), s),
              "AM2 fused-layout fixture written");
    }

    moksha::ModelHParams hp_split{}, hp_fused{};
    {
        moksha::GgufReader r;
        if (r.open(p_split.c_str(), false, true)) {
            moksha::parse_model_hparams(r, &hp_split);
            r.close();
        }
        if (r.open(p_fused.c_str(), false, true)) {
            moksha::parse_model_hparams(r, &hp_fused);
            r.close();
        }
    }

    check(hp_split.gdn_fused_qkv_rows == 0, "AM2 split file reports no fused attn_qkv_gate");
    check(hp_fused.gdn_fused_qkv_rows > 0,  "AM2 fused file reports attn_qkv_gate rows");
    check(hp_fused.gdn_fused_ba_rows > 0,   "AM2 fused file reports ssm_beta_alpha rows");

    // ------------------------------------------------------------------ AM3 --
    // The layer SCHEDULE must be identical between the two layouts. This is the check
    // that catches a fused file being read as a stack of full-attention layers: the GDN
    // probe looks for split names only, and on a fused file it finds none of them.
    {
        bool same = (hp_split.n_layers == hp_fused.n_layers);
        uint32_t gdn_split = 0, gdn_fused = 0;
        for (uint32_t l = 0; l < hp_split.n_layers && same; ++l) {
            if (hp_split.layer_is_gdn(l) != hp_fused.layer_is_gdn(l)) same = false;
        }
        for (uint32_t l = 0; l < hp_split.n_layers; ++l) {
            if (hp_split.layer_is_gdn(l)) ++gdn_split;
            if (hp_fused.layer_is_gdn(l)) ++gdn_fused;
        }
        check(same,       "AM3 both layouts classify the same layers as GDN");
        check(gdn_split == 3 && gdn_fused == 3,
              "AM3 the hybrid stack is 3 GDN + 1 attention in both layouts");
    }

    // ------------------------------------------------------------------ AM4 --
    // The split point is DERIVED and CORROBORATED, not assumed. 4 heads x 32 = 128 q,
    // 2 x 32 = 64 k, 2 x 32 = 64 v -> 256; gate is 4 x 32 = 128; fused = 384.
    {
        const uint32_t split = hp_fused.gdn_fused_qkv_split();
        check(split == 256, "AM4 fused attn_qkv_gate splits at q+k+v = 256 rows");
        check(hp_fused.gdn_fused_qkv_rows == 384, "AM4 fused tensor is 256 + 128 rows");
    }

    // ------------------------------------------------------------------ AM5 --
    // The whole point: identical weights, identical logits. Bit-exact, because both
    // layouts reach the same arena bytes -- anything but equality means a row boundary
    // is off, not that quantisation differs.
    const Run rs = run_model(p_split, n_vocab);
    const Run rf = run_model(p_fused, n_vocab);

    if (!rs.ok) std::printf("  [diag] split failed to open/run: %s\n", rs.why);
    if (!rf.ok) std::printf("  [diag] fused failed to open/run: %s\n", rf.why);
    check(rs.ok, "AM5 split layout opens and prefills");
    check(rf.ok, "AM5 fused layout opens and prefills");

    if (rs.ok && rf.ok) {
        size_t first_diff = rs.logits.size();
        double max_abs    = 0.0;
        for (size_t i = 0; i < rs.logits.size(); ++i) {
            const double d = std::fabs(static_cast<double>(rs.logits[i]) - rf.logits[i]);
            if (d > 0.0 && first_diff == rs.logits.size()) first_diff = i;
            if (d > max_abs) max_abs = d;
        }
        char label[256];
        std::snprintf(label, sizeof label,
                      "AM5 fused layout is BIT-EXACT against split (max |d| = %.3g at %zu)",
                      max_abs, first_diff);
        check(max_abs == 0.0, label);
    }

    // ------------------------------------------------------------------ AM6 --
    // The NextN block. A file declaring block_count = N + 1 with
    // nextn_predict_layers = 1 must expose exactly N decoder layers -- otherwise block
    // N is planned as a decoder layer whose tensors do not exist.
    const std::string p_mtp = moksha::test::temp_file_path("gateAM_mtp.gguf");
    {
        moksha::test::SynthModelSpec s = base_spec();
        s.mtp_block_in_count = true;
        check(moksha::test::write_synthetic_model_gguf(p_mtp.c_str(), s),
              "AM6 MTP-in-block_count fixture written (block_count = 5)");
    }
    moksha::ModelHParams hp_mtp{};
    {
        moksha::GgufReader r;
        if (r.open(p_mtp.c_str(), false, true)) {
            moksha::parse_model_hparams(r, &hp_mtp);
            r.close();
        }
    }
    check(hp_mtp.n_layers == 5,                         "AM6 block_count is read as declared (5)");
    check(hp_mtp.nextn_predict_layers == 1,             "AM6 nextn_predict_layers is 1");
    check(hp_mtp.n_main_layers == 4,                    "AM6 main layers exclude the MTP block (4)");
    check(hp_mtp.layer_is_gdn(3) == false,              "AM6 block 3 is the attention layer (stride 4)");

    // AM6b: the PLANNED and REPORTED depth must exclude the MTP block.
    //
    // This is the assertion that was missing. Until 2026-12-06 the forward pass
    // correctly executed n_main_layers while plan.loop_unroll and the CLI's
    // "layer passes/token" line reported n_layers, so a 24-layer Qwen3.5 with an
    // inline MTP head printed 25. Every gate passed, because no gate compared the
    // number that is PRINTED against the number that is EVALUATED -- the forward
    // loop was right and only the statement about it was wrong.
    {
        moksha::GgufReader r;
        moksha::test::SynthModelSpec s = base_spec();
        s.mtp_block_in_count = true;
        if (r.open(p_mtp.c_str(), false, true)) {
            moksha::ModelHParams hp{};
            if (moksha::parse_model_hparams(r, &hp)) {
                moksha_mem_plan_t plan{};
                moksha_config_t cfg;
                moksha_default_config(&cfg);
                cfg.max_seq_len = 128;
                const moksha_status_t st = moksha_plan_memory(p_mtp.c_str(), &cfg, &plan);
                check(st == MOKSHA_OK, "AM6b the MTP fixture still plans");
                if (st == MOKSHA_OK) {
                    check(plan.loop_unroll == hp.n_main_layers,
                          "AM6b plan.loop_unroll is the DECODER layer count (4), not block_count (5)");
                    check(plan.loop_unroll != hp.n_layers,
                          "AM6b plan.loop_unroll does not report the MTP block as a decoder layer");
                }
            }
            r.close();
        }
    }

    // And it must still run: the MTP block must not be planned as a decoder layer.
    const Run rm = run_model(p_mtp, n_vocab);
    if (!rm.ok) std::printf("  [diag] mtp failed to open/run: %s\n", rm.why);
    check(rm.ok, "AM6 a file with an inline MTP block opens and prefills");

    // ------------------------------------------------------------------ AM7 --
    // The arch string real Qwen3.8-27B files declare. The census on the published
    // 27B GGUF reports general.architecture = qwen35, 64 blocks -- NOT qwen3_8. The
    // zero-centered flag was set on the literal string "qwen3_8", which no converter
    // emits, so it never fired on a real file.
    {
        auto zc_of = [](const char* arch) -> int {
            moksha::test::SynthModelSpec s{};
            s.arch = arch; s.n_layers = 2; s.d_model = 128; s.n_heads = 4;
            s.n_kv_heads = 2; s.n_ff = 256;
            const std::string p = moksha::test::temp_file_path(
                (std::string("gateAM_zc_") + arch + ".gguf").c_str());
            if (!moksha::test::write_synthetic_model_gguf(p.c_str(), s)) return -1;
            moksha::GgufReader r;
            if (!r.open(p.c_str(), false, true)) return -1;
            moksha::ModelHParams hp{};
            const bool ok = moksha::parse_model_hparams(r, &hp);
            r.close();
            if (!ok) return -1;
            return hp.zero_centered_rmsnorm ? 1 : 0;
        };
        check(zc_of("qwen35")    == 1, "AM7 qwen35 (what Qwen3.8-27B declares) is zero-centered");
        check(zc_of("qwen35moe") == 1, "AM7 qwen35moe is zero-centered");
        check(zc_of("qwen3")     == 0, "AM7 qwen3 is NOT zero-centered (the flag is not ambient)");
        check(zc_of("qwen2")     == 0, "AM7 qwen2 is NOT zero-centered");
        check(zc_of("qwen3next") == 0, "AM7 qwen3next is NOT zero-centered");
    }

    // ------------------------------------------------------------------ AM8 --
    // The override, so a checkpoint that disagrees with the arch default can be run
    // without a rebuild. Two directions, both meaningful:
    //   absent      -> arch default (1 for qwen35)
    //   explicit 0  -> off, and the QK-norm site turns off with it
    //   explicit 1  -> on for an arch whose default is off
    {
        auto zc_with_override = [](const char* arch, int ov) -> int {
            moksha::test::SynthModelSpec s{};
            s.arch = arch; s.n_layers = 2; s.d_model = 128; s.n_heads = 4;
            s.n_kv_heads = 2; s.n_ff = 256;
            s.zc_override = ov;
            const std::string p = moksha::test::temp_file_path(
                (std::string("gateAM_ov_") + arch + "_" + (ov ? "on" : "off") + ".gguf").c_str());
            if (!moksha::test::write_synthetic_model_gguf(p.c_str(), s)) return -1;
            moksha::GgufReader r;
            if (!r.open(p.c_str(), false, true)) return -1;
            moksha::ModelHParams hp{};
            const bool ok = moksha::parse_model_hparams(r, &hp);
            r.close();
            if (!ok) return -1;
            // Both the flag and the per-site switches: a flag that says off while the
            // block norm still runs zero-centered is the worst outcome, because the
            // warning list would report the opposite of what the engine does.
            return hp.zero_centered_rmsnorm ? 1 : 0;
        };
        check(zc_with_override("qwen35", 0) == 0, "AM8 override 0 turns qwen35 zero-centering OFF");
        check(zc_with_override("qwen3",  1) == 1, "AM8 override 1 turns it ON for an arch that defaults off");
        check(zc_with_override("qwen35", 1) == 1, "AM8 override 1 agrees with the qwen35 default");

        // And the site switches follow the flag, not the arch.
        moksha::test::SynthModelSpec s{};
        s.arch = "qwen35"; s.n_layers = 2; s.d_model = 128; s.n_heads = 4;
        s.n_kv_heads = 2; s.n_ff = 256; s.zc_override = 0;
        const std::string p = moksha::test::temp_file_path("gateAM_ov_sites.gguf");
        moksha::test::write_synthetic_model_gguf(p.c_str(), s);
        moksha::GgufReader r;
        moksha::ModelHParams hp{};
        bool ok = false;
        if (r.open(p.c_str(), false, true)) {
            ok = moksha::parse_model_hparams(r, &hp);
            r.close();
        }
        check(ok && !hp.zcr_apply_block_norm && !hp.zcr_apply_qk_norm,
              "AM8 an override off also clears zcr_apply_block_norm / zcr_apply_qk_norm");
    }

    std::printf("\nGate AM: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
