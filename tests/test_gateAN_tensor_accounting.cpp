// ============================================================================
// Gate AN -- a file that loads is not the same as a file that was fully read.
//
// WHY THIS GATE EXISTS
//
// Every other loader gate asks "will it refuse what it cannot run". This one asks the
// opposite question: "will it SAY when it ran something incomplete". Those are
// different bugs, and the second one has no error path to hang a test on -- the run
// succeeds, returns fluent tokens, and is quietly a different model.
//
// The concrete case, from the architecture registry: `deepseek32` matched the DeepSeek
// V2/V3 family by prefix. Its sparse-attention indexer tensors were bound into the
// arena and never read. The engine printed nothing. Fixing that one tag would fix one
// architecture; the audit under test here fixes the CLASS -- anything in the file that
// no code asked for by name is reported, whatever it is called and whatever the
// architecture string says.
//
// WHAT IS ASSERTED
//   AN1  control -- a complete fixture produces an EMPTY warning string. If a correct
//        checkpoint ever starts producing output here, every assertion below becomes
//        worthless, so the control is asserted first.
//   AN2  an extra tensor nothing knows about is named, with its byte size
//   AN3  the file still LOADS: the audit reports, it does not refuse
//   AN4  the tensors that WERE read are not named (no false positives on the same file)
//   AN5  a converter rename -- identical bytes, unknown name, everything the engine
//        wants still present -- is reported, and the run still succeeds. This is the
//        mutation that no presence/shape check can see; before the audit the file
//        loaded with no warning whatsoever.
//   AN6  a healthy MoE file reports NOTHING. Expert stacks are read through the expert
//        index by byte range, not by name; an audit that ran before that stage reported
//        every expert tensor in every MoE checkpoint as unread. This gate is what caught
//        that, so it is asserted rather than assumed.
//   AN7  an inlined NextN/MTP block is reported as ONE line, not once per tensor -- the
//        finding is "the whole head is unused", and fifteen lines bury it
//
// HOW TO KNOW THE GATE WOULD FAIL WITHOUT THE FIX
//   Mutation, actually run: (a) make the audit return 0 without writing anything --
//   AN2/AN5/AN7 fail; (b) move the audit call back above the expert-index stage --
//   AN6 fails, on a healthy file; (c) drop the byte total from the message -- AN2 fails
//   on the size assertion. Each was applied and reverted; the numbers below are from the
//   passing run.
//
// WHAT THIS GATE CANNOT PROVE
//   It cannot show that a reported tensor MATTERS. A file with an extra norm and a file
//   with a sparse-attention indexer produce the same warning. Distinguishing them needs
//   per-architecture knowledge, which is exactly what this mechanism deliberately does
//   not have -- so the warning says "nothing read this", which is true, and not "this
//   checkpoint needs X", which the engine does not know.
// ============================================================================
#include "include/moksha.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "tests/synthetic_gguf.h"

namespace {

int g_checks = 0;
int g_fail   = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fail;
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
    std::fflush(stdout);
}

struct OpenResult {
    bool        opened = false;
    std::string err;
    std::string warn;
};

OpenResult try_open(const char* path) {
    OpenResult r{};
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.io_regime          = MOKSHA_IO_RESIDENT;
    cfg.max_seq_len        = 512;
    cfg.n_compute_threads  = 1;
    cfg.enable_speculative = false;

    moksha_context_t* ctx = nullptr;
    const moksha_status_t st = moksha_open(path, &cfg, &ctx);
    if (st == MOKSHA_OK && ctx) {
        r.opened = true;
        const char* w = moksha_open_warnings(ctx);
        r.warn = (w && w[0]) ? w : "";
        // Opening is not enough: the warning has to survive a forward pass, i.e. the
        // model has to be usable while it says so.
        const int32_t prompt[3] = {1, 7, 42};
        std::vector<float> logits(moksha_vocab_size(ctx));
        r.opened = (moksha_prefill(ctx, prompt, 3, logits.data()) == MOKSHA_OK);
    } else {
        const char* e = moksha_last_error(nullptr);
        r.err = (e && e[0]) ? e : "";
    }
    if (ctx) moksha_close(ctx);
    return r;
}

bool contains(const std::string& hay, const char* needle) {
    return hay.find(needle) != std::string::npos;
}

moksha::test::SynthModelSpec dense_spec() {
    moksha::test::SynthModelSpec s{};
    s.arch             = "llama";
    s.n_layers         = 2;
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

moksha::test::SynthModelSpec moe_spec() {
    moksha::test::SynthModelSpec s{};
    s.arch             = "qwen3moe";
    s.n_layers         = 2;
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

} // namespace

int main() {
    std::printf("Gate AN -- tensors in the file that nothing read\n");

    // ------------------------------------------------------------------ AN1 control
    // The assertion that has to hold before any of the others mean anything: a complete
    // file must be silent. A warning on a correct checkpoint trains the user to ignore
    // the channel, which is strictly worse than not having it.
    {
        const std::string p = moksha::test::temp_file_path("gateAN_control.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), dense_spec()),
              "AN1 fixture written");
        const OpenResult r = try_open(p.c_str());
        check(r.opened, "AN1 a complete dense file opens and prefills");
        if (!r.opened) std::printf("      reason: %s\n", r.err.c_str());
        check(r.warn.empty(), "AN1 a complete file reports no unread tensors");
        if (!r.warn.empty()) std::printf("      warning was: %s\n", r.warn.c_str());
    }

    // ------------------------------------------------- AN2/AN3/AN4 an unknown tensor
    {
        moksha::test::SynthModelSpec s = dense_spec();
        s.extra_tensors.push_back({"blk.1.attn_indexer.weight", 32});
        const std::string p = moksha::test::temp_file_path("gateAN_extra.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), s), "AN2 fixture written");

        const OpenResult r = try_open(p.c_str());
        check(r.opened, "AN3 a file with an unread tensor still loads and runs");
        check(contains(r.warn, "blk.1.attn_indexer.weight"),
              "AN2 the warning names the tensor nothing read");
        // The size has to be on the TENSOR's line, not merely somewhere in the message:
        // "3 tensors, 4.2 MiB" tells a reader nothing about which one to look at.
        check(contains(r.warn, "attn_indexer.weight ("),
              "AN2 ... and its size on that tensor's own line, so the reader can judge it");
        check(contains(r.warn, "1 tensor(s)"), "AN2 ... and says how many there were");
        check(!contains(r.warn, "blk.0.attn_q.weight"),
              "AN4 the projections that WERE read are not named");
        check(!contains(r.warn, "token_embd"), "AN4 ... nor the embedding");
    }

    // -------------------------------------------- AN5 a converter rename (same bytes)
    // The engine wants `output.weight`. The file carries the same bytes under a name the
    // binder never asks for, and `output.weight` itself is gone -- the exact shape of a
    // converter that renames a projection. The binding layer does not require
    // `output.weight` (a tied model legitimately has none), so the file opens, and the
    // forward pass falls back to the embedding as the lm_head. That fallback is the
    // wrong-model case in miniature: every check passed, and the logits come from
    // something other than the checkpoint's own head.
    //
    // A rename of a REQUIRED name is a refusal (Gate AD3 already covers that); nothing
    // needs to be said about it here, and saying it twice would be one fault reported
    // twice. This case is the one no contract can see.
    {
        moksha::test::SynthModelSpec s = dense_spec();
        moksha::test::SynthModelSpec::Fault f{};
        f.kind     = moksha::test::SynthModelSpec::Fault::Kind::RENAME_TENSOR;
        f.name     = "output.weight";
        f.new_name = "output_proj.weight";
        s.faults.push_back(f);
        const std::string p = moksha::test::temp_file_path("gateAN_renamed.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), s), "AN5 fixture written");

        const OpenResult r = try_open(p.c_str());
        check(r.opened,
              "AN5 a renamed head still loads -- nothing in the contract requires it");
        check(contains(r.warn, "output_proj.weight"),
              "AN5 ... and the rename is reported as an unread tensor");
        if (!contains(r.warn, "output_proj.weight")) {
            std::printf("      THIS IS THE BUG: the file loaded, ran, and said nothing.\n");
        }
    }

    // ------------------------------------------------------- AN6 a healthy MoE file
    // Expert tensors are read through the expert index, by byte range, never through the
    // name index. An audit that ran before ExpertIndex::init() reported every expert
    // stack in every MoE checkpoint as unread -- a false alarm on correct files.
    {
        const std::string p = moksha::test::temp_file_path("gateAN_moe.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), moe_spec()),
              "AN6 fixture written");
        const OpenResult r = try_open(p.c_str());
        check(r.opened, "AN6 a complete MoE file opens and prefills");
        check(r.warn.empty(), "AN6 a complete MoE file reports no unread tensors");
        if (!r.warn.empty()) std::printf("      warning was: %s\n", r.warn.c_str());
    }

    // ------------------------------------------------ AN7 a whole unused block
    // Published Qwen3.5 files either keep the MTP head in a separate file or inline it as
    // block N. When the head loads, its tensors were all asked for and nothing is
    // reported -- that is AN7's control, and it is the case a per-tensor report would get
    // wrong loudest (six tensors, all bound, nothing to say).
    //
    // The block that IS reported is the block past the decoder stack with no head to
    // explain it: the file counts one more layer than the engine decodes. That is a
    // whole block's worth of weights -- an entire head, or a layer the architecture
    // revision added -- and it is summarised as one finding, because fifteen tensor names
    // bury the fact that a block is missing from the computation.
    {
        moksha::test::SynthModelSpec s = dense_spec();
        s.mtp_block_in_count = true;   // the head, inline, at blk.2
        const std::string p = moksha::test::temp_file_path("gateAN_mtp_inline.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), s), "AN7 fixture written");
        const OpenResult r = try_open(p.c_str());
        check(r.opened, "AN7 a file with an inlined NextN head opens and prefills");
        check(!contains(r.warn, "unread tensor"),
              "AN7 a head that IS loaded is not reported as unread");
    }
    {
        moksha::test::SynthModelSpec s = dense_spec();
        // Decoder blocks 0..1 plus a block 2 of ordinary layer tensors that no decoder
        // layer will ever run, and no nextn_predict_layers to account for it.
        s.extra_tensors.push_back({"blk.2.attn_q.weight", 128});
        s.extra_tensors.push_back({"blk.2.ffn_down.weight", 256});
        const std::string p = moksha::test::temp_file_path("gateAN_extra_block.gguf");
        check(moksha::test::write_synthetic_model_gguf(p.c_str(), s), "AN7 block fixture written");
        const OpenResult r = try_open(p.c_str());
        check(r.opened, "AN7 a file with a block past the stack still opens");
        check(contains(r.warn, "decoder stack"),
              "AN7 ... and the unused block is reported as a block, not tensor by tensor");
        check(contains(r.warn, "2 tensor(s)"), "AN7 ... with the number of tensors in it");
        check(!contains(r.warn, "blk.2.attn_q.weight"),
              "AN7 ... and without listing its individual tensors");
    }

    std::printf("\nGate AN: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
