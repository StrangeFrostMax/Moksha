// ============================================================================
// Gate AD -- the loader must refuse what it cannot run, and say why
//
// THE BUG THIS EXISTS FOR. Seven bindings were made and their return values
// discarded with `(void)`:
//
//   bytecode.cpp  ffn_{gate,up,down}_shexp   the shared expert, added to every
//                                            token on the layer
//   bytecode.cpp  ffn_gate          (dense)  the matrix that selects the activation
//   bytecode.cpp  ffn_gate          (streamed, same hole)
//   bytecode.cpp  attn_gate, ssm_alpha, ssm_beta   on a GDN layer
//
// Each of them bound to nullptr and open() returned MOKSHA_OK. The forward pass
// treats a null binding as "this model does not have one of those", which is a
// legitimate state for an OPTIONAL tensor and never a legitimate state for one the
// architecture block promises. Measured with the CLI, before the fix
// (docs/N1_N3_REPRODUCTION.md R1/R2): a MoE fixture with its three shared-expert
// tensors renamed emitted the same tokens as the healthy file, and a dense fixture
// with one layer's gate renamed emitted a different continuation -- both with exit
// code 0 and nothing on any stream. The token-level symptom being invisible in R1 is
// the reason this gate asserts on the OPEN STATUS and not on the output.
//
// WHY NO EXISTING GATE CAUGHT IT, AND WHY THIS ONE IS BUILT DIFFERENTLY. 28 of the
// 31 gates obtain their model from write_synthetic_model_gguf(), which by
// construction emits a complete, consistent file. There was no way to hand the
// engine a file it should refuse, so the refusal paths were the only code in the
// project with zero coverage -- and they are the first code to touch unverified
// bytes from the network. `SynthModelSpec::faults` now lets a gate name the corruption,
// so each case below is a mutation of THE SAME good fixture rather than a separately
// hand-built bad one. That matters: if the healthy and corrupted fixtures differed in
// any other way, a refusal could not be attributed to the corruption.
//
// WHAT IS ASSERTED
//   AD1  the healthy fixture opens, and reports no warnings        (the control)
//   AD2  dropping any ONE of the three shared-expert tensors is refused
//   AD3  renaming a shared-expert tensor is refused                (same bytes, other name)
//   AD4  dropping the dense FFN gate is refused
//   AD5  dropping the dense FFN up-projection is refused           (regression guard)
//   AD6  a present tensor with a contradictory row count is refused (shape, not presence)
//   AD7  every refusal carries a non-empty error naming the tensor  (a refusal must
//        be explicable; refusing without saying which tensor is a worse bug report
//        than the silent accept was)
//   AD8  a GDN layer missing its decay/beta projections OPENS, with a warning --
//        the tolerated case, asserted so it can never silently become either a hard
//        failure or a silent tolerance again
//   AD9  a file with a 2-row expert stack where 8 are declared is refused
//  AD13  a refusal names the ARCHITECTURE as well as the tensor, on both refusal
//        paths (tensor contract, and unknown architecture)
//  AD14  a structurally incomplete file is reported as incomplete (with the file's own
//        declared identity), not as an unsupported architecture
//  AD15  an absent pre-attention gain is reconstructed as 1.0 with a warning, and the
//        softening is SCOPED -- an absent attn_output is still refused
//  AD16  <tokenizer.ggml.add_bos_token> is honoured rather than assumed true
//  AD10  the refusal happens before any tensor bytes are read: an open on a corrupted
//        file must not populate the arena, which is checked by timing? No -- timing is
//        not a contract. Checked instead by asserting the error text names the tensor,
//        which means the check ran on the index rather than during the bind.
// ============================================================================

#include "include/moksha.h"
#include "src/vm/binding_spec.h"
#include "tests/synthetic_gguf.h"

#include <cstdio>
#include <cstring>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <memory>
#include <string>
#include <vector>

namespace {

int g_fail   = 0;
int g_checks = 0;

// Flushed per line, not left to exit(). A gate that crashes must still say which
// check it died on: stdout is block-buffered when redirected to a pipe, so a
// segfault discards everything written since the last flush and ctest reports the
// crash with no preceding output at all. That is exactly what happened on the
// Windows runner -- the gate segfaulted and the eleven assertions before it were
// lost, so the failure named nothing.
// Also written to stderr with a monotonic sequence number. stdout is block-buffered
// when redirected and a crash discards it; stderr is not and survives. The sequence
// number matters because the annotations arrive OUT OF ORDER -- the same section
// marker appeared twice in one dump -- so "the last line" is ambiguous but "the
// highest number" is not.
void check(bool cond, const char* what) {
    ++g_checks;
    if (cond) {
        std::printf("  [PASS] %s\n", what);
    } else {
        std::printf("  [FAIL] %s\n", what);
        ++g_fail;
    }
    std::fflush(stdout);
    std::fprintf(stderr, "  [%03d] %s %s\n", g_checks, cond ? "PASS" : "FAIL", what);
}

moksha::test::SynthModelSpec moe_spec() {
    moksha::test::SynthModelSpec s{};
    s.arch             = "qwen3moe";
    s.n_layers         = 3;
    s.d_model          = 128;
    s.n_heads          = 4;
    s.n_kv_heads       = 2;
    s.n_ff             = 128;
    s.n_ff_exp         = 128;
    s.n_vocab          = 256;
    s.n_experts        = 8;
    s.n_experts_used   = 2;
    s.n_shared_experts = 1;
    s.weight_type      = moksha::GgmlType::Q4_K;
    s.expert_type      = moksha::GgmlType::Q4_0;
    return s;
}

moksha::test::SynthModelSpec dense_spec() {
    moksha::test::SynthModelSpec s{};
    s.arch             = "llama";
    s.n_layers         = 3;
    s.d_model          = 128;
    s.n_heads          = 4;
    s.n_kv_heads       = 2;
    s.n_ff             = 256;
    s.n_vocab          = 256;
    s.n_experts        = 0;
    s.n_shared_experts = 0;
    s.weight_type      = moksha::GgmlType::Q4_K;
    return s;
}

moksha_config_t open_cfg() {
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.io_regime         = MOKSHA_IO_RESIDENT;
    cfg.max_seq_len       = 512;
    cfg.n_compute_threads = 1;
    cfg.enable_speculative = false;
    return cfg;
}

struct OpenResult {
    moksha_status_t st = MOKSHA_OK;
    std::string     err;
    std::string     warn;
    bool opened = false;
    bool add_bos = true;   // what the file declared, captured before the context closes
};

// Open, capture the error and the warnings, and close. Nothing here asserts; the
// caller decides what the outcome should have been, so a wrong value is reported as
// a readable [FAIL] rather than a crash.
OpenResult try_open(const char* path) {
    OpenResult r;
    moksha_config_t cfg = open_cfg();
    moksha_context_t* ctx = nullptr;
    r.st = moksha_open(path, &cfg, &ctx);
    if (r.st == MOKSHA_OK) {
        const char* w = moksha_open_warnings(ctx);
        r.warn = (w && w[0]) ? w : "";
        r.opened = true;
        r.add_bos = moksha_add_bos_token(ctx);
        // A file that opens must also be usable: a validator that passes something
        // the forward pass then faults on has moved the bug rather than fixed it.
        std::vector<int32_t> ids = {moksha_bos_token(ctx), 20, 35};
        std::vector<float> logits(moksha_vocab_size(ctx));
        (void)moksha_prefill(ctx, ids.data(), static_cast<uint32_t>(ids.size()), logits.data());
        moksha_close(ctx);
    } else {
        const char* e = moksha_last_error(nullptr);
        r.err = (e && e[0]) ? e : "";
    }
    return r;
}

// Write a fixture with one fault applied, under a distinct path.
bool write_faulted(const char* leaf, const moksha::test::SynthModelSpec& s,
                   moksha::test::SynthModelSpec::Fault::Kind kind, const char* name,
                   const char* new_name, uint64_t rows, std::string* out_path) {
    moksha::test::SynthModelSpec f = s;
    moksha::test::SynthModelSpec::Fault fault{};
    fault.kind     = kind;
    fault.name     = name;
    fault.new_name = new_name;
    fault.rows     = rows;
    f.faults.push_back(fault);
    *out_path = moksha::test::temp_file_path(leaf);
    return moksha::test::write_synthetic_model_gguf(out_path->c_str(), f);
}

// A refusal is only useful if it says what is wrong. This asserts the shape of the
// message, not its wording: it must name the tensor and must not be the generic
// "Corrupt or incomplete GGUF" with no detail, which is what a refusal produced by
// the container reader looks like.
void check_refusal(const char* label, const OpenResult& r, const char* expect_name) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s -- refused with MOKSHA_ERR_BAD_GGUF", label);
    check(r.st == MOKSHA_ERR_BAD_GGUF, buf);

    std::snprintf(buf, sizeof(buf), "%s -- the error names %s", label, expect_name);
    check(!r.err.empty() && r.err.find(expect_name) != std::string::npos, buf);
}

// Announce a section on stdout AND stderr, flushed. A crash takes the buffered
// stdout with it; stderr is unbuffered, so the last section printed here is the one
// that faulted. This exists because a Windows-only crash in this gate arrived at CI
// as a bare "(SEGFAULT)" with no preceding output at all, and narrowing it by
// re-running the whole pipeline is a five-minute experiment per hypothesis.
void section(const char* what) {
    std::printf("  --- %s\n", what);
    std::fflush(stdout);
    std::fprintf(stderr, "  --- %s\n", what);
}

void check_accepts(const char* label, const OpenResult& r) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s -- opens and prefills", label);
    check(r.opened, buf);
}

} // namespace

int main() {
    using Kind = moksha::test::SynthModelSpec::Fault::Kind;
    std::printf("Gate AD -- loader refusal on mutated fixtures\n");
    std::fflush(stdout);
    std::fprintf(stderr, "Gate AD -- loader refusal on mutated fixtures\n");

    // ------------------------------------------------------------------ AD1 control
    section("AD1 control: an unmutated fixture must open");
    // If the control does not pass, every refusal below is meaningless: a loader that
    // rejects everything would satisfy AD2..AD9. This is the single most important
    // assertion in the file.
    {
        const std::string p = moksha::test::temp_file_path("gateAD_healthy_moe.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), moe_spec()),
              "AD1 fixture written");
        const OpenResult r = try_open(p.c_str());
        check_accepts("AD1 healthy MoE", r);
        check(r.warn.empty(), "AD1 healthy MoE -- no warnings on a complete file");
    }
    {
        const std::string p = moksha::test::temp_file_path("gateAD_healthy_dense.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), dense_spec()),
              "AD1 dense fixture written");
        const OpenResult r = try_open(p.c_str());
        check_accepts("AD1 healthy dense", r);
        check(r.warn.empty(), "AD1 healthy dense -- no warnings on a complete file");
    }

    // ------------------------------------------------- AD2/AD3 shared expert, by name
    section("AD2/AD3 shared expert: dropped and renamed");
    // R1 reproduced through the CLI by renaming these three names in a real file.
    // Here they are dropped and renamed, because those are two different questions:
    // "is the tensor missing" and "is the tensor there under another name". A loader
    // that only checks the count would fail the second.
    const char* shexp[] = {"ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"};
    for (const char* leaf : shexp) {
        moksha::test::SynthModelSpec s = moe_spec();
        // Tensor names carry the layer index in the writer; build the real one.
        char full[96];
        std::snprintf(full, sizeof(full), "blk.0.%s.weight", leaf);
        std::string p;
        if (!write_faulted("gateAD_drop_shexp.gguf", s, Kind::DROP, full, nullptr, 0, &p)) {
            check(false, "AD2 fixture written (drop shared expert)");
            continue;
        }
        char label[128];
        std::snprintf(label, sizeof(label), "AD2 drop %s", full);
        check_refusal(label, try_open(p.c_str()), full);

        std::snprintf(full, sizeof(full), "blk.1.%s.weight", leaf);
        std::snprintf(label, sizeof(label), "AD3 rename %s", full);
        char renamed[96];
        std::snprintf(renamed, sizeof(renamed), "blk.1.%s_ALT.weight", leaf);
        if (!write_faulted("gateAD_rename_shexp.gguf", s, Kind::RENAME, full, renamed, 0, &p)) {
            check(false, "AD3 fixture written (rename shared expert)");
            continue;
        }
        check_refusal(label, try_open(p.c_str()), full);
    }

    // ------------------------------------------------------------- AD4/AD5 dense FFN
    section("AD4/AD5 dense FFN: gate, up, down");
    // R2 is AD4. AD5 is the guard that AD4's fix did not weaken its neighbours: those
    // two bindings were already checked, and the gate asserts they still are.
    {
        std::string p;
        check(write_faulted("gateAD_drop_gate.gguf", dense_spec(), Kind::DROP,
                            "blk.1.ffn_gate.weight", nullptr, 0, &p),
              "AD4 fixture written");
        check_refusal("AD4 drop dense ffn_gate", try_open(p.c_str()), "blk.1.ffn_gate.weight");

        check(write_faulted("gateAD_drop_up.gguf", dense_spec(), Kind::DROP,
                            "blk.2.ffn_up.weight", nullptr, 0, &p),
              "AD5 fixture written");
        check_refusal("AD5 drop dense ffn_up", try_open(p.c_str()), "blk.2.ffn_up.weight");

        check(write_faulted("gateAD_drop_down.gguf", dense_spec(), Kind::DROP,
                            "blk.0.ffn_down.weight", nullptr, 0, &p),
              "AD5 fixture written");
        check_refusal("AD5 drop dense ffn_down", try_open(p.c_str()), "blk.0.ffn_down.weight");
    }

    // ------------------------------------------------------------------- AD6/AD9 shape
    section("AD6/AD9 contradictory row counts");
    // Presence is not correctness. AD6 shrinks a declared row count so the extents
    // contradict the architecture block while every tensor is still there; AD9 does it
    // to a 3-D expert stack, where the row count is the per-expert FFN width.
    {
        std::string p;
        check(write_faulted("gateAD_shrink_q.gguf", dense_spec(), Kind::SHRINK_ROWS,
                            "blk.0.attn_q.weight", nullptr, 3, &p),
              "AD6 fixture written");
        const OpenResult r = try_open(p.c_str());
        check(r.st == MOKSHA_ERR_BAD_GGUF, "AD6 a Q projection with the wrong row count is refused");
        check(!r.err.empty() && r.err.find("blk.0.attn_q.weight") != std::string::npos,
              "AD6 the error names blk.0.attn_q.weight");

        check(write_faulted("gateAD_shrink_exps.gguf", moe_spec(), Kind::SHRINK_ROWS,
                            "blk.1.ffn_up_exps.weight", nullptr, 2, &p),
              "AD9 fixture written");
        check(try_open(p.c_str()).st == MOKSHA_ERR_BAD_GGUF,
              "AD9 an expert stack with 2 rows where 8 experts x n_ff_exp are declared is refused");
    }

    // ------------------------------------------------------------------------ AD8
    section("AD8 tolerated GDN fallbacks");
    // The tolerated case. A GDN layer without ssm_alpha/ssm_beta runs the documented
    // constant-decay recurrence instead of a missing one, so the file loads -- but the
    // absence must be REPORTED, because before this change it was indistinguishable
    // from a fully specified load.
    {
        moksha::test::SynthModelSpec s = moe_spec();
        s.gdn_stride = 2;          // half the layers become GDN
        s.include_full_gdn = false; // ... and the writer omits the GDN extras
        const std::string p = moksha::test::temp_file_path("gateAD_gdn_partial.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), s), "AD8 fixture written");
        const OpenResult r = try_open(p.c_str());
        check_accepts("AD8 GDN layer without decay projections still opens", r);
        check(!r.warn.empty(),
              "AD8 the tolerated absence is reported as a warning, not a silent success");
        check(r.warn.find("ssm_alpha") != std::string::npos,
              "AD8 the warning names ssm_alpha");
        check(r.warn.find("ssm_beta") != std::string::npos,
              "AD8 the warning names ssm_beta");
        check(r.warn.find("layer ") != std::string::npos,
              "AD8 the warning names the layer, not just the model");
    }

    // ----------------------------------------------------------------------- AD11
    section("AD11 the complete hybrid file must still open");
    // The gate must not be TOO strict. This is the half that is easy to get wrong:
    // a validator that rejects a good file is worse than no validator, because it
    // breaks working deployments. Adding the declaration above initially rejected
    // Gate E's hybrid Qwen3.5 fixture, because its query projection carries an
    // interleaved output gate and therefore has twice the rows the plain formula
    // predicts. That is a legitimate architecture, not a corrupt file, and the
    // binder already handled it (`wq_has_interleaved_gate`); only the new declaration
    // did not know. Recorded here as an assertion so the next tightening of the
    // spec has to answer for it.
    {
        moksha::test::SynthModelSpec s = moe_spec();
        s.gdn_stride = 2;
        s.include_full_gdn = true;              // a complete hybrid GDN file
        const std::string p = moksha::test::temp_file_path("gateAD_gdn_complete.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), s),
              "AD11 complete hybrid GDN fixture written");
        const OpenResult r = try_open(p.c_str());
        check_accepts("AD11 a complete hybrid GDN file still opens", r);
        check(r.warn.empty(), "AD11 ... and produces no warnings");
    }

    // ------------------------------------------------------------------------ AD7
    section("AD7 container-truncated file");
    // A refusal on a file that is corrupt at the CONTAINER level must still be a
    // refusal, and it need not name a tensor -- the container is rejected before any
    // tensor is consulted. This separates the two rejection layers so a future change
    // cannot pass AD2..AD9 by making every error generic.
    {
        const std::string p = moksha::test::temp_file_path("gateAD_truncated.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), dense_spec()),
              "AD7 fixture written");
        // Truncate the data section: every tensor still has an index entry and an
        // offset, and the file is shorter than the offsets claim.
        FILE* fp = std::fopen(p.c_str(), "rb");
        bool ok = (fp != nullptr);
        long size = 0;
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            size = std::ftell(fp);
            std::fclose(fp);
        }
        check(ok && size > 0, "AD7 measured the fixture size");
        bool truncated = false;
        if (ok && size > 0) {
#if defined(_WIN32)
            // Win32 has no truncate(2). Skip rather than pretend: a check that cannot
            // run must never look like a check that passed.
            std::printf("  [skip] AD7 truncation is POSIX-only\n");
#else
            // Cut 1 MiB off the end (or half the file if it is smaller). The index
            // still points past the new end, so this is a container-level corruption
            // rather than a semantic one -- a different rejection layer from AD2..AD9.
            //
            // Declared INSIDE the POSIX branch. It was above the #if, so on Win32 it
            // was computed and never used: MSVC tolerates that, MinGW does not
            // (-Werror=unused-variable), and the MinGW job is how it was found.
            const long keep = (size > (1L << 20)) ? (size - (1L << 20)) : (size / 2);
            // The return value is CHECKED, not discarded. This is the whole subject of
            // the bug this gate exists for, so discarding it here would have been
            // doubly wrong: the assertion below would then test a file that was never
            // truncated and report a pass for a check that did not run. GCC 13 flags
            // exactly that (`warn_unused_result` on truncate), which is how this was
            // caught -- GCC 12 does not warn, so the local build was clean and three
            // CI targets were not.
            truncated = (truncate(p.c_str(), keep) == 0);
            check(truncated, "AD7 the fixture was actually truncated");
#endif
        }
        if (truncated) {
            const OpenResult r = try_open(p.c_str());
            check(r.st != MOKSHA_OK, "AD7 a file truncated inside its data section is refused");
            check(!r.opened, "AD7 the truncated file does not produce a usable context");
        }
    }

    // ------------------------------------------------------------------------ AD10
    section("AD10 the declaration itself");
    // The declaration itself: it must mention every tensor that the four `(void)`
    // sites used to bind silently. This is the assertion that survives a future
    // refactor of the binder -- if someone re-introduces a tolerated bind, the spec
    // no longer declares the tensor and this fails even if the file happens to load.
    {
        const std::string p = moksha::test::temp_file_path("gateAD_spec.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), moe_spec()), "AD10 fixture written");
        moksha::GgufReader g;
        check(g.open(p.c_str(), true, false), "AD10 reader opens the fixture");
        moksha::ModelHParams hp{};
        check(moksha::parse_model_hparams(g, &hp), "AD10 hyper-parameters parse");
        auto spec_ptr = std::make_unique<moksha::BindingSpec>();
        moksha::BindingSpec& spec = *spec_ptr;
        check(moksha::build_binding_spec(g, hp, /*stream_dense_ffn=*/false, &spec),
              "AD10 a declaration is derived from the hyper-parameters");

        auto declares_required = [&](const char* name) -> bool {
            for (uint32_t i = 0; i < spec.n_model; ++i) {
                if (std::strcmp(spec.model[i].name, name) == 0 &&
                    spec.model[i].severity == moksha::Severity::REQUIRED) return true;
            }
            for (uint32_t l = 0; l < moksha::ModelHParams::kMaxLayers; ++l) {
                for (uint32_t i = 0; i < spec.n_layers[l]; ++i) {
                    if (std::strcmp(spec.layers[l][i].name, name) == 0 &&
                        spec.layers[l][i].severity == moksha::Severity::REQUIRED) return true;
                }
            }
            return false;
        };
        check(declares_required("blk.0.ffn_gate_shexp.weight") &&
              declares_required("blk.0.ffn_up_shexp.weight") &&
              declares_required("blk.0.ffn_down_shexp.weight"),
              "AD10 the shared-expert triple is declared REQUIRED, not tolerated");

        const std::string pd = moksha::test::temp_file_path("gateAD_spec_dense.gguf");
        check(moksha::test::write_synthetic_model_gguf(pd.c_str(), dense_spec()), "AD10 dense fixture written");
        moksha::GgufReader gd;
        moksha::ModelHParams hpd{};
        auto sd_ptr = std::make_unique<moksha::BindingSpec>();
        moksha::BindingSpec& sd = *sd_ptr;
        check(gd.open(pd.c_str(), true, false) && moksha::parse_model_hparams(gd, &hpd) &&
              moksha::build_binding_spec(gd, hpd, false, &sd),
              "AD10 dense declaration built");
        bool gate_required = false;
        for (uint32_t l = 0; l < moksha::ModelHParams::kMaxLayers; ++l) {
            for (uint32_t i = 0; i < sd.n_layers[l]; ++i) {
                if (std::strcmp(sd.layers[l][i].name, "blk.0.ffn_gate.weight") == 0 &&
                    sd.layers[l][i].severity == moksha::Severity::REQUIRED) gate_required = true;
            }
        }
        check(gate_required, "AD10 the dense FFN gate is declared REQUIRED");
    }

    // ------------------------------------------------------------------------ AD12
    section("AD12 array and streaming checkers agree");
    // The two checker forms must agree. check_binding_spec() materialises the
    // declaration and check_required_tensors() streams it; open() uses the streaming
    // one so it carries no 1 MiB object, and Gate AD uses the array one so it can see
    // every outcome at once. If they disagree, this gate would be validating a code
    // path nobody runs.
    //
    // This was not hypothetical: the first streaming implementation of the any-of
    // group checked presence only, while the array form checked presence AND shape,
    // and AD6 failed only after the refactor. Two implementations of one rule is
    // precisely the shape of the original bug, so they are compared rather than
    // trusted.
    {
        struct Case { const char* leaf; moksha::test::SynthModelSpec s;
                      moksha::test::SynthModelSpec::Fault::Kind kind;
                      const char* name; const char* new_name; uint64_t rows; };
        const Case cases[] = {
            {"gateAD_agree_healthy.gguf", moe_spec(), Kind::DROP, "nonexistent", nullptr, 0},
            {"gateAD_agree_shexp.gguf",  moe_spec(), Kind::DROP, "blk.0.ffn_up_shexp.weight", nullptr, 0},
            {"gateAD_agree_q.gguf",      dense_spec(), Kind::SHRINK_ROWS, "blk.0.attn_q.weight", nullptr, 3},
            {"gateAD_agree_gate.gguf",   dense_spec(), Kind::DROP, "blk.1.ffn_gate.weight", nullptr, 0},
        };
        for (const Case& c : cases) {
            moksha::test::SynthModelSpec f = c.s;
            // A DROP naming a tensor the fixture does not have is how the healthy
            // case is expressed: the writer refuses to apply it, so fall back to an
            // unfaulted write.
            moksha::test::SynthModelSpec::Fault fault{};
            fault.kind = c.kind; fault.name = c.name; fault.new_name = c.new_name; fault.rows = c.rows;
            f.faults.push_back(fault);
            const std::string p = moksha::test::temp_file_path(c.leaf);
            bool wrote = moksha::test::write_synthetic_model_gguf(p.c_str(), f);
            if (!wrote) {
                f.faults.clear();
                wrote = moksha::test::write_synthetic_model_gguf(p.c_str(), f);
            }
            if (!wrote) { check(false, "AD12 fixture written"); continue; }

            moksha::GgufReader g;
            moksha::ModelHParams hp{};
            auto spec_ptr = std::make_unique<moksha::BindingSpec>();
            moksha::BindingSpec& spec = *spec_ptr;
            const bool built = g.open(p.c_str(), true, false) &&
                               moksha::parse_model_hparams(g, &hp) &&
                               moksha::build_binding_spec(g, hp, false, &spec);
            if (!built) { check(false, "AD12 declaration built"); continue; }

            // Heap, not static or stack: 8000 * ~120 B. This gate is run under
            // sanitizers on a 1 MiB thread stack in CI.
            auto res_buf = std::make_unique<moksha::ResolvedRequirement[]>(8000);
            moksha::ResolvedRequirement* res = res_buf.get();
            const char* detail = nullptr;
            const uint32_t array_bad = moksha::check_binding_spec(g, spec, res, 8000, &detail);
            moksha::RequiredFailure first{};
            const uint32_t stream_bad = moksha::check_required_tensors(g, hp, false, &first);

            char label[160];
            std::snprintf(label, sizeof(label),
                          "AD12 %s -- array and streaming checkers agree (%u vs %u)",
                          c.leaf, array_bad, stream_bad);
            check(array_bad == stream_bad, label);
        }
    }

    // ----------------------------------------------------------------- AD13
    section("AD13 a refusal names the architecture, not just the tensor");
    // Measured: two real checkpoints were refused with messages that could not be
    // acted on. The Bitnet/SmolLM file (arch `llama`, no `attn_norm` on any of its
    // six layers) produced a refusal that named the tensor but not the architecture;
    // the Falcon-H1 file (arch `falcon-h1`) produced a bare "Unsupported GGUF
    // architecture", which is indistinguishable from a corrupt download and sent me
    // looking for a missing registry entry when the refusal was correct.
    //
    // A refusal that cannot be attributed is only marginally better than a silent
    // accept -- both leave the reader to guess. So this asserts the arch name is
    // present in BOTH refusal paths, and that each still refuses.
    {
        // (a) the tensor-contract path. This used to drop blk.0.attn_norm.weight, which
        // is no longer refusable (AD15 reconstructs it), so the trigger is now the
        // structural one that still holds: a recurrent block with no output projection.
        // Kept on a llama-shaped file so the arch name is still what is being asserted.
        std::string p;
        check(write_faulted("gateAD_ad13_noout.gguf", dense_spec(), Kind::DROP,
                            "blk.0.attn_output.weight", nullptr, 0, &p),
              "AD13 fixture written (llama, blk.0.attn_output.weight dropped)");
        const OpenResult r = try_open(p.c_str());
        check(!r.opened, "AD13 a llama file with no attention output projection is refused");
        check(r.err.find("llama") != std::string::npos,
              "AD13 ... and the error names the architecture ('llama')");
        check(r.err.find("attn_output") != std::string::npos,
              "AD13 ... and still names the missing tensor");
    }
    {
        // (b) the unknown-architecture path: correct refusal, previously anonymous
        moksha::test::SynthModelSpec s = dense_spec();
        s.arch = "definitely-not-an-arch";
        const std::string p = moksha::test::temp_file_path("gateAD_ad13_unknownarch.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), s),
              "AD13 unknown-architecture fixture written");
        const OpenResult r = try_open(p.c_str());
        check(!r.opened, "AD13 an unregistered architecture is still refused");
        check(r.err.find("definitely-not-an-arch") != std::string::npos,
              "AD13 ... and the error names the architecture it refused");
        check(r.err.find("not implemented") != std::string::npos,
              "AD13 ... and says the layout was never reached, not that the file is corrupt");
    }

    // ----------------------------------------------------------------- AD14
    section("AD14 an incomplete file is named as incomplete, not as unsupported");
    // Measured cost: a 46,639,104-byte copy of a file published at 46,639,392 bytes was
    // refused with only "attention present without attn_norm.weight". That reads as "this
    // loader wants a tensor that checkpoint does not use", and it sent a diagnosis after
    // the loader for three rounds when the artifact was 288 bytes short of the published
    // one. A refusal that names the tensor but not the *class* of fault is a false lead.
    //
    // AD14 used to drop attn_norm, which is no longer refusable (see AD15). A missing
    // FFN stack is still unevaluable, so the message contract is pinned on that instead:
    // the wording must survive, whichever tensor triggers it.
    {
        std::string p;
        check(write_faulted("gateAD_ad14_nodown.gguf", dense_spec(), Kind::DROP,
                            "blk.0.ffn_down.weight", nullptr, 0, &p),
              "AD14 fixture written (dense llama file with blk.0.ffn_down.weight dropped)");
        const OpenResult r = try_open(p.c_str());
        check(!r.opened, "AD14 the incomplete file is refused");
        check(r.err.find("cannot be evaluated as declared") != std::string::npos ||
              r.err.find("internally incomplete") != std::string::npos,
              "AD14 ... and says the FILE cannot be evaluated, not that the architecture is unsupported");
        check(r.err.find("not a loader limitation") != std::string::npos,
              "AD14 ... and says it is not a loader limitation");
        check(r.err.find("declares") != std::string::npos,
              "AD14 ... and reports what the file declares about itself");
    }

    // ----------------------------------------------------------------- AD15
    section("AD15 the absent pre-attention gain is reconstructed, loudly");
    // This is the Bitnet-SmolLM-135M case, and the reasoning is in kAttnRequires. The
    // important part for a future reader: this is NOT a "tolerate anything" softening.
    // attn_v and attn_output are still refused when absent (AD2/AD3 prove the general
    // machinery); only the one tensor whose trained value is demonstrably 1.0 is rebuilt.
    {
        moksha::test::SynthModelSpec s = dense_spec();
        s.include_attn_norm = false;
        const std::string p = moksha::test::temp_file_path("gateAD_ad15_nonorm.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), s), "AD15 fixture written");
        const OpenResult r = try_open(p.c_str());
        check_accepts("AD15 a file with no attn_norm at all still opens", r);
        check(!r.warn.empty(), "AD15 ... but it is NOT a silent success");
        check(r.warn.find("attn_norm") != std::string::npos,
              "AD15 ... the warning names attn_norm");
        check(r.warn.find("1.0") != std::string::npos,
              "AD15 ... and says the reconstructed value is 1.0");
        check(r.warn.find("layer ") != std::string::npos,
              "AD15 ... and names the layer");

        // The contraction is real, not a blanket: a file whose EVERY attention block is
        // missing its output projection must still be refused.
        std::string q;
        check(write_faulted("gateAD_ad15_noout.gguf", dense_spec(), Kind::DROP,
                            "blk.0.attn_output.weight", nullptr, 0, &q),
              "AD15 second fixture written");
        check(!try_open(q.c_str()).opened,
              "AD15 an absent attn_output is still refused -- the softening is scoped, not blanket");
    }

    // ----------------------------------------------------------------- AD16
    section("AD16 add_bos_token is honoured, not assumed");
    // Nothing read <tokenizer.ggml.add_bos_token> before this. The CLI passed `true`
    // unconditionally, and for Bitnet-SmolLM-135M -- bos_token_id 1 == <|im_start|> --
    // that opened a raw completion prompt with a CHAT marker. It changed the output from
    // the reference's "a major state of the United States" to unrelated text.
    {
        moksha::test::SynthModelSpec s = dense_spec();
        s.add_bos_token = false;
        const std::string p = moksha::test::temp_file_path("gateAD_ad16_nobos.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), s), "AD16 fixture written");
        OpenResult r = try_open(p.c_str());
        check_accepts("AD16 a file declaring add_bos_token=false opens", r);
        check(r.opened && !r.add_bos,
              "AD16 ... and moksha_add_bos_token reports false");

        moksha::test::SynthModelSpec d = dense_spec();
        d.add_bos_token = true;
        const std::string q = moksha::test::temp_file_path("gateAD_ad16_bos.gguf");
        check(moksha::test::write_synthetic_model_gguf(q.c_str(), d), "AD16 default fixture written");
        OpenResult r2 = try_open(q.c_str());
        check_accepts("AD16 a file declaring add_bos_token=true opens", r2);
        check(r2.opened && r2.add_bos,
              "AD16 ... and moksha_add_bos_token reports true");
    }

    // Print the failure count BEFORE returning either way, and flush. A gate that
    // exits non-zero with no summary is the pattern this suite is trying to eliminate:
    // "Gate AC: all checks passed" on the success path only means a failure arrives
    // as a bare exit status.
    std::printf("\nGate AD: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
