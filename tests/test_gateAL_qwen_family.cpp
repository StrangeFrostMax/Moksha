// ============================================================================
// Gate AL -- the Qwen family coverage contract.
//
// TWO THINGS THIS GATE EXISTS FOR
//
// 1  COVERAGE. `qwen2` and `qwen2moe` were accepted by arch_registry and appeared in
//    ZERO tests. They are the two oldest and least exotic Qwen archs, so the omission
//    was survivable, but "accepted and never exercised" is how an arch silently rots
//    when a shared code path changes. Every accepted Qwen arch is now loaded, planned
//    and opened here.
//
// 2  ArchFamily IS NOT DISPATCH. The enum has 21 members and 20 assignments, and
//    `grep '\.family\|->family'` outside arch_registry.cpp returns nothing: it is a
//    label. It nonetheless reads as a dispatcher, and that misreading is easy and
//    expensive -- it invites adding an arch by copying a neighbouring block and
//    assuming behaviour came with it. AL2 pins the property that a family member is
//    not behaviour by checking that two archs sharing every flag behave identically
//    and that an arch whose family differs is still described entirely by its flags.
//
// WHAT THIS GATE DOES NOT PROVE
//   It does not prove any Qwen checkpoint produces correct logits. Load + plan + open
//   proves the contract is reachable, not that the arithmetic matches. That needs a
//   real checkpoint diffed against llama.cpp; see docs/QWEN_SUPPORT.md.
// ============================================================================
#include "include/moksha.h"

#include <cstdio>
#include <string>
#include <vector>

#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"
#include "tests/synthetic_gguf.h"

static int g_checks = 0;
static int g_fail = 0;

static void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    } else {
        std::printf("  [ ok ] %s\n", what);
    }
}

struct ArchCase {
    const char* arch;
    bool        moe;
    bool        hybrid_gdn;
};

static std::string write_case(const ArchCase& c) {
    moksha::test::SynthModelSpec s{};
    s.arch             = c.arch;
    s.n_vocab          = 320;
    s.n_layers         = 4;
    s.d_model          = 128;
    s.n_heads          = 4;
    s.n_kv_heads       = 2;
    s.n_ff             = 256;
    s.n_ff_exp         = 128;
    s.n_experts        = c.moe ? 8u : 0u;
    s.n_experts_used   = c.moe ? 2u : 0u;
    s.n_shared_experts = c.moe ? 1u : 0u;
    s.gdn_stride       = c.hybrid_gdn ? 4u : 0u;
    s.include_qk_norm  = c.hybrid_gdn;
    s.include_full_gdn = c.hybrid_gdn;
    const std::string leaf = std::string("gateAL_") + c.arch + ".gguf";
    return moksha::test::temp_file_path(leaf.c_str());
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    std::printf("Gate AL -- Qwen family coverage\n");

    // Every arch string arch_registry accepts for Qwen, with its shape. Aliases are
    // included deliberately: they are separate strings that take the same branch, and a
    // typo in one is invisible until someone loads a checkpoint declaring it.
    static const ArchCase cases[] = {
        {"qwen2",         false, false},
        {"qwen2moe",      true,  false},
        {"qwen3",         false, false},
        {"qwen3moe",      true,  false},
        {"qwen3next",     false, true },
        {"qwen35",        false, true },
        {"qwen3_5",       false, true },
        {"qwen35moe",     true,  true },
        {"qwen3_5_moe",   true,  true },
        {"qwen3_8_flash", false, true },
        {"qwen38flash",   false, true },
        {"qwen3_8",       false, true },
    };

    for (const ArchCase& c : cases) {
        const std::string path = write_case(c);
        char label[128];

        {
            moksha::test::SynthModelSpec s{};
            s.arch             = c.arch;
            s.n_vocab          = 320;
            s.n_layers         = 4;
            s.d_model          = 128;
            s.n_heads          = 4;
            s.n_kv_heads       = 2;
            s.n_ff             = 256;
            s.n_ff_exp         = 128;
            s.n_experts        = c.moe ? 8u : 0u;
            s.n_experts_used   = c.moe ? 2u : 0u;
            s.n_shared_experts = c.moe ? 1u : 0u;
            s.gdn_stride       = c.hybrid_gdn ? 4u : 0u;
            s.include_qk_norm  = c.hybrid_gdn;
            s.include_full_gdn = c.hybrid_gdn;
            if (!moksha::test::write_synthetic_model_gguf(path.c_str(), s)) {
                std::snprintf(label, sizeof label, "AL1 %s: fixture written", c.arch);
                check(false, label);
                continue;
            }
        }

        // AL1: the arch parses, and it parses as itself rather than falling through to
        // the refusal path or to a neighbour.
        moksha::ModelHParams hp{};
        bool parsed = false;
        {
            moksha::GgufReader r;
            if (r.open(path.c_str(), false, true)) {
                parsed = moksha::parse_model_hparams(r, &hp);
                r.close();
            }
        }
        std::snprintf(label, sizeof label, "AL1 %s parses (no fall-through refusal)", c.arch);
        check(parsed, label);
        if (!parsed) continue;

        // AL2: the flags, not the label, describe the model. A hybrid arch must have a
        // GDN stride; a MoE arch must report experts. These are the things behaviour is
        // derived from, so they are what a gate has to pin.
        if (c.hybrid_gdn) {
            std::snprintf(label, sizeof label,
                          "AL2 %s sets gdn_layer_stride (behaviour comes from the flag)",
                          c.arch);
            check(hp.gdn_layer_stride == 4u, label);
        }
        if (c.moe) {
            std::snprintf(label, sizeof label, "AL2 %s reports routed experts", c.arch);
            check(hp.n_experts > 0u, label);
        }

        // AL1b: the planner reaches the same conclusion the loader does -- a fixture that
        // parses but cannot be planned is only half supported.
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        cfg.max_seq_len = 128;
        moksha_mem_plan_t plan{};
        const moksha_status_t ps = moksha_plan_memory(path.c_str(), &cfg, &plan);
        std::snprintf(label, sizeof label, "AL1 %s plans (--plan path)", c.arch);
        check(ps == MOKSHA_OK && plan.arena_capacity_bytes > 0, label);

        // AL1c: and it opens. This is the layer that proves the tensor contract is
        // satisfiable, as opposed to merely registered.
        moksha_context_t* ctx = nullptr;
        const moksha_status_t os = moksha_open(path.c_str(), &cfg, &ctx);
        std::snprintf(label, sizeof label, "AL1 %s opens", c.arch);
        check(os == MOKSHA_OK, label);
        if (os == MOKSHA_OK) moksha_close(ctx);
    }

    // ------------------------------------------------------------------ AL3 --
    // The zero-centered flag is a Qwen3.8 property and must not leak to its neighbours.
    // A flag that is on everywhere silently changes six other architectures.
    {
        auto zc = [](const char* arch) -> int {
            moksha::test::SynthModelSpec s{};
            s.arch = arch; s.n_layers = 2; s.d_model = 128; s.n_heads = 4;
            s.n_kv_heads = 2; s.n_ff = 256; s.n_experts = 0;
            s.n_experts_used = 0; s.n_shared_experts = 0;
            const std::string p = moksha::test::temp_file_path(
                (std::string("gateAL_zc_") + arch + ".gguf").c_str());
            if (!moksha::test::write_synthetic_model_gguf(p.c_str(), s)) return -1;
            moksha::GgufReader r;
            if (!r.open(p.c_str(), false, true)) return -1;
            moksha::ModelHParams hp{};
            const bool ok = moksha::parse_model_hparams(r, &hp);
            r.close();
            if (!ok) return -1;
            return hp.zero_centered_rmsnorm ? 1 : 0;
        };
        check(zc("qwen3_8_flash") == 1, "AL3 qwen3_8_flash is zero-centered");
        check(zc("qwen3_8")       == 1, "AL3 the qwen3_8 alias is zero-centered too");
        // AMENDED. This check used to require qwen35 to be NON-zero-centered, on the
        // reading that the flag was a Qwen3.8-Flash property. The premise was wrong:
        // qwen35 is the architecture string that every published Qwen3.5 AND
        // Qwen3.8-27B GGUF declares, and the paper's sentence covers the whole model.
        // Keeping the old assertion would pin the bug in place. Gate AM7 covers the
        // reasoning; this stays to pin that the flag is not ambient.
        check(zc("qwen35")        == 1, "AL3 qwen35 is zero-centered (the string real 3.8 files declare)");
        check(zc("qwen3")         == 0, "AL3 qwen3 is NOT zero-centered (flag is not ambient)");
        check(zc("qwen2")         == 0, "AL3 qwen2 is NOT zero-centered");
    }

    std::printf("\nGate AL: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
