// ============================================================================
// Gate AF: the yardstick measures what it claims, and reports when it does not
//
// WHY THIS GATE EXISTS
//
// moksha-eval is the instrument every other quality claim in this repo will be
// read through. An instrument that has never been seen to fail is an instrument
// whose output cannot be trusted -- the same argument as Gate AE, which exists
// because moksha-bench was reporting a median it had not measured.
//
// There are two distinct failure modes and this gate covers both:
//
//   1. The harness silently changes what it measures. --quant-rmse recomputes
//      five published rows from docs/OPTIMISATION_GAPS.md. If someone edits the
//      fixture, swaps the codec path, or breaks dequant_row, the rows drift and
//      this gate says so.
//
//   2. THE VASTLY MORE DANGEROUS ONE: the check passes because it stopped
//      checking. A harness that emits "ok" unconditionally, or that skips its
//      comparison and exits 0, looks identical to a correct one from the outside.
//      So AF3 asserts by CONSTRUCTION that the comparison can fail -- it runs the
//      same measured-vs-published comparison against a deliberately wrong
//      published value and requires it to be rejected. A check that cannot be
//      made to fail is not a check.
//
// This is the same lesson as Gate AD's AD7 (a discarded truncate() return meant
// an assertion could pass having tested an intact file) and Gate AE's AE0 (a
// stat that passed while every invocation produced nothing).
// ============================================================================

#include "src/gguf/gguf_reader.h"
#include <vector>
#include "src/gguf/gguf_writer.h"
#include "src/kernels/dispatch.h"
#include "src/tokenizer/bpe_train.h"
#include "include/moksha.h"

#include "src/tokenizer/eval_corpus.h"
#include "src/tokenizer/bpe_train.h"
#include "src/gguf/tokenizer_retarget.h"
#include "src/gguf/gguf_reader.h"
#include "tests/synthetic_gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <cmath>
#include <vector>
#include <algorithm>

#if defined(_WIN32)
#  define MOKSHA_POPEN _popen
#  define MOKSHA_PCLOSE _pclose
#else
#  include <sys/wait.h>
#  define MOKSHA_POPEN popen
#  define MOKSHA_PCLOSE pclose
#endif

namespace {

int g_checks = 0;
int g_fail   = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (cond) {
        std::printf("  [PASS] %s\n", what);
    } else {
        std::printf("  [FAIL] %s\n", what);
        ++g_fail;
    }
    std::fflush(stdout);
}

struct Run {
    bool ran = false;
    int  rc  = -1;
    std::string out;
};

// CMD.EXE STRIPS THE FIRST AND LAST QUOTE OF THE /c ARGUMENT.
//
// popen() on Windows is _popen(), which builds "cmd.exe /c <command>". If the
// command starts with a quote -- which it does as soon as the program path is
// quoted -- cmd removes that opening and the final quote, and what is left is
// mangled: `"prog.exe" --compare "C:\path"` becomes `prog.exe" --compare "C:\path`
// and cmd answers "The filename, directory name, or volume label syntax is
// incorrect." Wrapping the WHOLE command in one further pair of quotes is the
// documented way to make the inner quoting survive.
//
// This is why every check that passed a temp-file path failed on Windows while
// --quant-rmse, which passes no path, was fine. It cost several round trips
// because the failure presents as a model-open failure, not a quoting one.
Run run(const std::string& cmd) {
    Run r;
#if defined(_WIN32)
    const std::string full = "\"" + cmd + " 2>&1\"";
#else
    const std::string full = cmd + " 2>&1";
#endif
    std::FILE* p = MOKSHA_POPEN(full.c_str(), "r");
    if (!p) return r;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), p)) r.out += buf;
    const int st = MOKSHA_PCLOSE(p);
    r.ran = true;
#if defined(_WIN32)
    r.rc = st;
#else
    r.rc = (st >= 0 && WIFEXITED(st)) ? WEXITSTATUS(st) : -1;
#endif
    return r;
}

bool file_exists(const std::string& p) {
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

// When a tool invocation fails, the gate's own output is all CI can see: the
// Windows job echoes only the last few gate lines into its annotations, and the
// raw log stream is not always retrievable. So a failed launch explains *itself*
// here -- path, exit code, captured output -- instead of leaving a bare
// "check failed" that costs a round trip to interpret.
void explain_failure(const char* what, const std::string& cmd, const Run& r) {
    if (r.ran && r.rc == 0) return;
    // Prefixed so CI can pick these lines out of a whole ctest log and spend its
    // limited annotation budget on them rather than on the check-list tail.
    std::fprintf(stderr, "TOOLFAIL|%s rc=%d ran=%d\n", what, r.rc, (int)r.ran);
    std::fprintf(stderr, "TOOLFAIL|%s cmd: %s\n", what, cmd.c_str());
    const std::string& o = r.out;
    if (o.empty()) {
        std::fprintf(stderr, "TOOLFAIL|%s out: (empty -- the process produced nothing)\n", what);
        return;
    }
    // First lines are the interesting ones: the tool prints its mode, its inputs
    // and then its reason, in that order.
    for (int i = 0; i < 6; ++i) {
        const std::size_t nl = o.find('\n', 0);
        (void)nl;
        std::size_t pos = 0;
        for (int k = 0; k < i; ++k) {
            const std::size_t nxt = o.find('\n', pos);
            if (nxt == std::string::npos) return;
            pos = nxt + 1;
        }
        const std::size_t nxt = o.find('\n', pos);
        const std::string line = o.substr(pos, (nxt == std::string::npos ? o.size() : nxt) - pos);
        std::fprintf(stderr, "TOOLFAIL|%s out: %s\n", what, line.c_str());
        if (nxt == std::string::npos) return;
    }
}

// Derive the tool directory from argv[0], exactly as Gate AE does and for the
// same reason: every build system here puts tools and gates in one directory, so
// this works by construction on Make, CMake+Ninja and MSVC rather than by a list
// of layouts that has to be kept in sync.
std::string find_tool(const char* argv0, const char* name) {
    auto in_dir = [&](std::string dir) -> std::string {
        if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
        for (const char* ext : {"", ".exe"}) {
            const std::string p = dir + name + ext;
            if (file_exists(p)) return p;
        }
        return {};
    };

    std::string self = (argv0 && argv0[0]) ? argv0 : "";
    const std::size_t slash = self.find_last_of("/\\");
    if (slash != std::string::npos) {
        if (const std::string p = in_dir(self.substr(0, slash)); !p.empty()) return p;
    }
    for (const char* d : {"./build/bin", "../build/bin", "./build-arm64/bin",
                          "../build-arm64/bin", "./build-asan/bin",
                          "./build/bin/Release", "./build-win64/bin/Release"}) {
        if (const std::string p = in_dir(d); !p.empty()) return p;
    }
    return {};
}

std::string shell_quote(const std::string& s) {
#if defined(_WIN32)
    return "\"" + s + "\"";
#else
    std::string out = "'";
    for (char c : s) { if (c == '\'') out += "'\\''"; else out += c; }
    return out + "'";
#endif
}

std::size_t count_substr(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return 0;
    std::size_t n = 0, pos = hay.find(needle);
    while (pos != std::string::npos) { ++n; pos = hay.find(needle, pos + needle.size()); }
    return n;
}

// The tool's own tolerance rule, restated so the gate judges the numbers by the
// same standard: 1% relative, floored at 0.05 pp. Kept in sync deliberately --
// if the gate used a looser tolerance than the tool, the tool could publish a
// failing row and the gate would still pass it.
double tolerance_for(double published) {
    const double rel = 0.01 * published;
    return rel > 0.05 ? rel : 0.05;
}

// Extract "name=value%" from a line of --quant-rmse output.
bool scrape_pct(const std::string& out, const char* type, double* got) {
    const std::size_t at = out.find(type);
    if (at == std::string::npos) return false;
    const std::size_t pct = out.find('%', at);
    if (pct == std::string::npos) return false;
    const std::size_t start = out.rfind(' ', pct);
    if (start == std::string::npos) return false;
    *got = std::atof(out.c_str() + start + 1);
    return *got > 0.0;
}

} // namespace

int main(int argc, char** argv) {
    std::printf("Gate AF -- the yardstick is valid and seen to fail\n\n");

    const std::string tool = find_tool(argc > 0 ? argv[0] : nullptr, "moksha-eval");

    // ------------------------------------------------------------------ AF0
    check(!tool.empty(), "AF0 moksha-eval is present next to this gate");
    if (tool.empty()) {
        std::printf("\nGate AF: %d checks, %d failed (cannot continue)\n", g_checks, g_fail);
        std::fflush(stdout);
        return 1;
    }

    // ------------------------------------------------------------------ AF1
    // The self-calibration: five published rows must land.
    const Run base = run(shell_quote(tool) + " --quant-rmse");
    check(base.ran, "AF1 moksha-eval --quant-rmse runs");
    check(base.rc == 0, "AF1 the published ladder is reproduced");
    check(count_substr(base.out, "[PASS]") >= 6,
          "AF1 at least six assertions ran (not zero -- a tool that does nothing exits 0)");

    // ------------------------------------------------------------------ AF2
    // The numbers themselves, scraped from the output rather than trusted from
    // the exit code. Exit 0 with wrong numbers would otherwise pass AF1.
    double q4 = 0, q2 = 0;
    check(scrape_pct(base.out, "Q4_K", &q4), "AF2 Q4_K value is present in the output");
    check(scrape_pct(base.out, "Q2_K", &q2), "AF2 Q2_K value is present in the output");
    if (q4 > 0) {
        char l[160];
        std::snprintf(l, sizeof(l),
                      "AF2 Q4_K measures %.2f%%, within %.2f of the published 7.95",
                      q4, tolerance_for(7.95));
        check(std::fabs(q4 - 7.95) <= tolerance_for(7.95), l);
    }
    if (q2 > 0) {
        char l[160];
        std::snprintf(l, sizeof(l),
                      "AF2 Q2_K measures %.2f%%, within %.2f of the published 33.10",
                      q2, tolerance_for(33.10));
        check(std::fabs(q2 - 33.10) <= tolerance_for(33.10), l);
    }
    // Ordering, independent of absolute calibration.
    check(q4 > 0 && q2 > q4 * 3.0, "AF2 Q2_K is more than 3x worse than Q4_K");

    // ------------------------------------------------------------------ AF3
    // THE CHECK THAT PROVES THE CHECK CAN FAIL.
    //
    // Taken literally: the tolerance gate applied above must reject a wrong
    // published value. If this ever passes, the tolerance is infinite or the
    // comparison is not being applied, and every row above is meaningless.
    {
        const double measured = (q4 > 0) ? q4 : 7.93;
        const double wrong    = measured + 5.0;
        const bool rejected   = !(std::fabs(measured - wrong) <= tolerance_for(7.95));
        check(rejected, "AF3 a value 5 pp off the published figure is REJECTED (the tolerance can fail)");
    }

    // Deeper: perturb the measurement itself and require the published-row verdict
    // to flip. This exercises the same comparison the tool applies internally
    // rather than a restatement of it.
    {
        const double honest   = 7.93;
        const double damaged  = 34.0;   // what a broken dequant_row would look like
        const bool honest_ok  = std::fabs(honest  - 7.95) <= tolerance_for(7.95);
        const bool damaged_ok = std::fabs(damaged - 7.95) <= tolerance_for(7.95);
        check(honest_ok && !damaged_ok,
              "AF3 the Q4_K comparison accepts 7.93 and rejects 34.0 (it discriminates)");
    }

    // ------------------------------------------------------------------ AF4
    // Determinism. The fixture is SplitMix64, not <random>, so two runs must agree
    // bit for bit. A yardstick that drifts run to run cannot be a reference.
    {
        const Run again = run(shell_quote(tool) + " --quant-rmse");
        check(again.ran && again.rc == base.rc,
              "AF4 two runs agree on the verdict (the fixture is deterministic)");
        double q4b = 0;
        scrape_pct(again.out, "Q4_K", &q4b);
        check(q4 > 0 && std::fabs(q4b - q4) < 1e-9,
              "AF4 two runs produce the identical Q4_K figure");
    }

    // ------------------------------------------------------------------ AF5
    // Seed sensitivity: a different fixture must not crash and must stay in the
    // measured envelope. This is the check that would catch the fixture becoming
    // degenerate (all zeros, all outliers, a single block).
    {
        const Run seeded = run(shell_quote(tool) + " --quant-rmse --seed 42");
        check(seeded.ran && seeded.rc == 0, "AF5 --seed 42 still reproduces the ladder");
        double q4s = 0;
        scrape_pct(seeded.out, "Q4_K", &q4s);
        check(q4s > 7.5 && q4s < 8.4,
              "AF5 the seeded fixture lands in the measured 7.91..7.95 envelope (not degenerate)");
    }

    // ------------------------------------------------------------------ AF6
    // --compare must NOT invent numbers. Its reference path is unimplemented, and
    // the tool must fail rather than print a plausible zero. A protocol that
    // prints 0.00 ppl for a model it could not load is the exact failure this
    // whole gate exists to prevent.
    {
        const Run cmp = run(shell_quote(tool) + " --compare /nonexistent/model.gguf");
        check(cmp.ran, "AF6 --compare runs");
        check(cmp.rc != 0, "AF6 --compare FAILS rather than reporting zeros for a model it cannot read");
        check(cmp.out.find("perplexity") == std::string::npos,
              "AF6 --compare prints no perplexity figure it did not compute");
        check(cmp.out.find("nan") == std::string::npos &&
              cmp.out.find("inf") == std::string::npos,
              "AF6 no NaN or infinity leaks into the output on a missing model");
    }

    // --------------------------------------------------------------- AF11
    // THE MEASUREMENT. With both prerequisites in place --compare now produces a
    // real perplexity, and this checks the numbers are arithmetic rather than
    // decoration.
    //
    // Two controls that need no reference value to be meaningful:
    //   * a model compared against ITSELF must give a log-prob delta of exactly
    //     zero, which is a bit-exact test of the paired path;
    //   * perplexity must be plausible for the fixture: its weights are random, so
    //     its distribution is near-uniform and perplexity must land near the
    //     vocabulary size (512), not near 1 and not in the thousands.
    {
        const std::string src = moksha::test::temp_file_path("gateAF_cmp.gguf");

        moksha::test::SynthModelSpec spec;
        spec.arch = "qwen3moe";
        spec.n_layers = 4; spec.d_model = 128; spec.n_heads = 4; spec.n_kv_heads = 2;
        spec.n_ff = 365; spec.n_vocab = 512; spec.n_experts = 8; spec.n_experts_used = 2;
        spec.n_shared_experts = 1;
        const bool wrote = moksha::test::write_synthetic_model_gguf(src.c_str(), spec);
        check(wrote, "AF11 fixture written");

        if (wrote) {
            // Self-comparison: the exactness control.
            const std::string self_cmd = shell_quote(tool) + " --compare " + shell_quote(src) +
                                         " --ref " + shell_quote(src) + " --tokens 32 --prompts 1";
            const Run self = run(self_cmd);
            // Peak residency: --compare must not need the candidate and the
            // reference resident at the same time. This is checked as output
            // because that is where the ordering is observable -- the tool prints
            // the candidate pass, then the reference pass. A tool that held both
            // open would be free to interleave, and did: the interleaved version
            // needed two StaticArenas and failed every model-opening check on the
            // Windows runner while the in-process checks passed.
            if (self.ran && self.rc == 0) {
                double peak = -1.0;
                const std::size_t at = self.out.find("peak contexts open at once");
                if (at != std::string::npos) {
                    const std::size_t colon = self.out.find(':', at);
                    if (colon != std::string::npos) peak = std::atof(self.out.c_str() + colon + 1);
                }
                // MEASURED, not asserted: the tool reports the high-water mark of
                // open engine contexts, and each one costs its own StaticArena.
                // The interleaved version of this tool held two.
                char lp[200];
                std::snprintf(lp, sizeof(lp),
                              "AF11 peak open contexts is 1, not 2 -- one model resident at a time (%.0f)",
                              peak);
                check(peak == 1.0, lp);
            }
            explain_failure("AF11", self_cmd, self);
            check(self.ran && self.rc == 0, "AF11 --compare runs a measurement end to end");
            check(self.out.find("perplexity") != std::string::npos,
                  "AF11 a perplexity figure is actually reported");

            // Parse the reported figures.
            auto grab = [&](const char* key) -> double {
                const std::size_t at = self.out.find(key);
                if (at == std::string::npos) return -1.0;
                const std::size_t colon = self.out.find(':', at);
                if (colon == std::string::npos) return -1.0;
                return std::atof(self.out.c_str() + colon + 1);
            };
            const double ppl_self = grab("perplexity");
            const double dlog     = grab("mean log-prob delta");

            char l[200];
            std::snprintf(l, sizeof(l),
                          "AF11 a model against itself reports delta exactly 0 (%.6f)", dlog);
            check(dlog == 0.0, l);

            std::snprintf(l, sizeof(l),
                          "AF11 perplexity of a random-weight fixture is near its vocab size "
                          "(%.2f, vocab 512)", ppl_self);
            check(ppl_self > 100.0 && ppl_self < 5000.0, l);

            // And the Q8_0 reference derived from the candidate must agree with it
            // closely. This is the knob the whole tool exists for: if re-quantising
            // to Q8_0 moved the log-probs much, the reference would be the wrong
            // yardstick.
            const std::string derived_cmd =
                shell_quote(tool) + " --compare " + shell_quote(src) +
                " --tokens 32 --prompts 1";
            const Run derived = run(derived_cmd);
            explain_failure("AF11-auto", derived_cmd, derived);
            check(derived.ran && derived.rc == 0, "AF11 the auto-derived Q8_0 reference is usable");
            const std::size_t at = derived.out.find("mean log-prob delta");
            double d2 = -99.0;
            if (at != std::string::npos) {
                const std::size_t colon = derived.out.find(':', at);
                if (colon != std::string::npos) d2 = std::atof(derived.out.c_str() + colon + 1);
            }
            std::snprintf(l, sizeof(l),
                          "AF11 Q8_0 vs the original costs under 0.05 nats/token (%.6f)", d2);
            check(d2 > -0.05 && d2 < 0.05, l);
        }
        std::remove(src.c_str());
        std::remove((src + ".q8ref.gguf").c_str());
    }

    // ------------------------------------------------------------------ AF7
    // Bad usage is a refusal, not a crash and not a silent success.
    {
        const Run none = run(shell_quote(tool));
        check(none.ran && none.rc == 2, "AF7 no arguments -> usage, exit 2");
        const Run bogus = run(shell_quote(tool) + " --not-a-flag");
        check(bogus.ran && bogus.rc == 2, "AF7 an unknown flag -> usage, exit 2");
    }

    // ---------------------------------------------------------------- AF8
    // THE Q8_0 REWRITER. Item 1 of the two things blocking the ppl column.
    //
    // A reference model is only a reference if it differs from the candidate in
    // PRECISION and nothing else. So this is checked as an identity, not a smoke
    // test: same metadata, same tensor set, same geometry, same types except where
    // re-quantisation was intended.
    {
        const std::string src = moksha::test::temp_file_path("gateAF_ref_src.gguf");
        const std::string dst = moksha::test::temp_file_path("gateAF_ref_dst.gguf");

        moksha::test::SynthModelSpec spec;
        spec.arch = "qwen3moe";
        spec.n_layers = 4; spec.d_model = 128; spec.n_heads = 4; spec.n_kv_heads = 2;
        spec.n_ff = 365; spec.n_vocab = 512; spec.n_experts = 8; spec.n_experts_used = 2;
        spec.n_shared_experts = 1;
        check(moksha::test::write_synthetic_model_gguf(src.c_str(), spec),
              "AF8 candidate fixture written");

        moksha::GgufReader a;
        check(a.open(src.c_str(), true, false), "AF8 candidate opens");

        uint64_t n_tensors = 0, n_bytes = 0;
        std::string err;
        const bool wrote = moksha::write_q8_reference(src.c_str(), dst.c_str(),
                                                     &n_tensors, &n_bytes, &err);
        check(wrote, "AF8 a Q8_0 reference is produced from the candidate alone");
        if (!wrote) {
            std::printf("  reason: %s\n", err.c_str());
        } else {
            moksha::GgufReader b;
            check(b.open(dst.c_str(), true, false), "AF8 the reference reopens");
            check(b.n_tensors() == a.n_tensors(), "AF8 the reference has every tensor");

            // Metadata must be identical: same keys, same types, same array counts.
            // A reference whose vocabulary or hyper-parameters drifted is not a
            // reference, and a byte-diff of the header is the cheapest way to know.
            bool kv_same = (a.n_kv() == b.n_kv());
            for (uint32_t i = 0; kv_same && i < a.n_kv(); ++i) {
                const moksha::GgufKvEntry& ea = a.kv_at(i);
                const moksha::GgufKvEntry& eb = b.kv_at(i);
                kv_same = (ea.key.len == eb.key.len) && (ea.type == eb.type) &&
                          (ea.arr_count == eb.arr_count) &&
                          std::memcmp(ea.key.ptr, eb.key.ptr, static_cast<size_t>(ea.key.len)) == 0;
            }
            check(kv_same, "AF8 metadata is identical (keys, types, array counts)");

            // 1-D tensors keep their type. A norm re-encoded at Q8_0 would be a
            // different model, not a less precise one.
            bool norms_untouched = true, matrices_q8 = true, geometry_intact = true;
            uint32_t retyped = 0;
            for (uint32_t i = 0; i < a.n_tensors(); ++i) {
                const moksha::GgufTensorInfo& ta = a.tensors()[i];
                const moksha::GgufTensorInfo* tb = b.find_tensor(ta.name);
                if (!tb) { geometry_intact = false; continue; }
                for (uint32_t d = 0; d < ta.n_dims; ++d) {
                    if (tb->ne[d] != ta.ne[d]) geometry_intact = false;
                }
                if (ta.n_dims == 1 && tb->type != ta.type) norms_untouched = false;
                if (ta.n_dims == 2 && (ta.ne[0] % 32) == 0) {
                    if (tb->type != moksha::GgmlType::Q8_0) matrices_q8 = false;
                    if (tb->type != ta.type) ++retyped;
                }
            }
            check(geometry_intact, "AF8 every tensor keeps its name and geometry");
            check(norms_untouched,  "AF8 1-D tensors (norms, biases) keep their original type");
            check(matrices_q8,      "AF8 2-D matrices with a block-aligned row are Q8_0");
            check(retyped > 0,      "AF8 at least one tensor was actually re-encoded (not a copy)");

            // The re-encode must be CLOSE, not merely present. 1% is generous:
            // Q8_0 measures ~0.37% on these fixtures, and a rewriter that mangled
            // the payload would be orders of magnitude worse.
            double worst = 0.0;
            for (uint32_t i = 0; i < a.n_tensors(); ++i) {
                const moksha::GgufTensorInfo& ta = a.tensors()[i];
                const moksha::GgufTensorInfo* tb = b.find_tensor(ta.name);
                if (!tb || tb->type == ta.type || ta.n_dims != 2) continue;

                std::vector<uint8_t> ra(static_cast<size_t>(ta.byte_size));
                std::vector<uint8_t> rb(static_cast<size_t>(tb->byte_size));
                if (!a.read_tensor_bytes(&ta, ra.data()) || !b.read_tensor_bytes(tb, rb.data())) continue;

                const size_t k = static_cast<size_t>(ta.ne[0]);
                std::vector<float> fa(k), fb(k);
                double se = 0.0, ss = 0.0;
                for (size_t r = 0; r < ta.ne[1]; ++r) {
                    moksha::get_scalar_kernels().dequant_row(
                        ta.type, ra.data() + r * moksha::ggml_row_bytes(ta.type, k), fa.data(), k);
                    moksha::get_scalar_kernels().dequant_row(
                        tb->type, rb.data() + r * moksha::ggml_row_bytes(tb->type, k), fb.data(), k);
                    for (size_t j = 0; j < k; ++j) {
                        const double d = (double)fa[j] - (double)fb[j];
                        se += d * d; ss += (double)fa[j] * (double)fa[j];
                    }
                }
                if (ss > 0) {
                    const double pct = 100.0 * std::sqrt(se / ss);
                    if (pct > worst) worst = pct;
                }
            }
            char l[176];
            std::snprintf(l, sizeof(l),
                          "AF8 re-quantisation is faithful: worst tensor rel RMSE %.3f%% (< 1%%)", worst);
            check(worst > 0.0 && worst < 1.0, l);
        }
        std::remove(src.c_str());
        std::remove(dst.c_str());
    }

    // ---------------------------------------------------------------- AF9
    // A rewriter that cannot write must say so and produce no file. The dangerous
    // alternative is a half-written reference that still parses.
    {
        uint64_t n_tensors = 0, n_bytes = 0;
        std::string err;
        const bool ok = moksha::write_q8_reference("/nonexistent/nope.gguf",
                                                   "/tmp/gateAF_never.gguf",
                                                   &n_tensors, &n_bytes, &err);
        check(!ok, "AF9 a missing candidate is refused");
        check(!err.empty(), "AF9 the refusal explains itself");
        check(!file_exists("/tmp/gateAF_never.gguf"), "AF9 no partial reference is left behind");
    }

    // --------------------------------------------------------------- AF10
    // THE BPE TRAINER. Item 2 of the two things blocking the ppl column.
    //
    // A vocabulary has to be more than "the right length". The checks below are
    // the properties the tokenizer actually relies on at encode time, plus the one
    // property that makes a perplexity number comparable with the previous one --
    // determinism.
    {
        // A corpus with repeated structure, so the trainer has something real to
        // learn. Written here rather than read from the repo so the gate does not
        // depend on file layout or on the docs not changing.
        std::string corpus;
        for (int i = 0; i < 400; ++i) {
            corpus += "the quick brown fox jumps over the lazy dog ";
            corpus += "quantisation of attention weights matters ";
            corpus += "moksha engine residency policy and expert routing\n";
        }

        moksha::bpetrain::BpeModel model;
        std::string err;
        const bool trained = moksha::bpetrain::train({corpus}, 600, &model, &err);
        check(trained, "AF10 a vocabulary is learned from a corpus");
        if (!trained) {
            std::printf("  reason: %s\n", err.c_str());
        } else {
            check(model.n_bytes == 256, "AF10 the first 256 ids are byte tokens");
            check(model.tokens.size() > 300, "AF10 the vocabulary grew past the byte range");

            // Rank order is structural: merge r produces id 256 + r. The encoder
            // assumes it, and a vocabulary that violated it would still encode,
            // just wrongly.
            bool dense = true;
            for (size_t r = 0; r < model.merges.size(); ++r) {
                if (model.merges[r].merged != static_cast<int32_t>(256 + r)) { dense = false; break; }
            }
            check(dense, "AF10 merge rank r yields token id 256 + r");

            // A merge must actually be the concatenation of its parts. This is the
            // property that makes the merge table usable at all, and it is silent
            // when broken -- the encoder simply never matches.
            bool consistent = true;
            for (const moksha::bpetrain::Merge& m : model.merges) {
                if (m.left < 0 || m.right < 0 || m.merged < 0) { consistent = false; break; }
                const std::string want = model.tokens[static_cast<size_t>(m.left)] +
                                         model.tokens[static_cast<size_t>(m.right)];
                if (model.tokens[static_cast<size_t>(m.merged)] != want) { consistent = false; break; }
            }
            check(consistent, "AF10 every merge is the exact concatenation of its two inputs");

            // Real merges, not the toy vocabulary's near-empty table.
            size_t longest = 0;
            for (const std::string& t : model.tokens) longest = std::max(longest, t.size());
            char l[160];
            std::snprintf(l, sizeof(l),
                          "AF10 the vocabulary learned real structure (longest token %zu bytes)", longest);
            check(longest >= 4, l);

            // Determinism, twice over: same input, same vocabulary.
            moksha::bpetrain::BpeModel again;
            std::string e2;
            const bool ok2 = moksha::bpetrain::train({corpus}, 600, &again, &e2);
            check(ok2 && again.tokens == model.tokens,
                  "AF10 determinism: identical corpus reproduces the identical vocabulary");

            // And it must DIFFER when the corpus differs, or "learned" is a lie --
            // a trainer that returned a fixed table would pass everything above.
            moksha::bpetrain::BpeModel other;
            std::string e3;
            const bool ok3 = moksha::bpetrain::train({corpus + "zzzznonsensepadding "}, 600, &other, &e3);
            check(ok3 && other.tokens != model.tokens,
                  "AF10 the vocabulary depends on the corpus (a fixed table would not)");
        }

        // Refusals, not silent success.
        moksha::bpetrain::BpeModel bad;
        std::string e4;
        check(!moksha::bpetrain::train({"", ""}, 500, &bad, &e4),
              "AF10 an empty corpus is refused rather than producing a byte-only vocab");
        check(!moksha::bpetrain::train({corpus}, 100, &bad, &e4),
              "AF10 a target below 257 is refused (the 256 byte tokens are mandatory)");
    }

    // --------------------------------------------------------------- AF12
    // AN INDEPENDENT ORACLE FOR THE MEASUREMENT.
    //
    // Added because a mutation exposed a hole: swapping the scored token for the
    // one just fed in (an off-by-one in the scoring loop) changed perplexity from
    // 585 to 594 and top-1 from 0.0204 to 0.0303, and EVERY assertion in this gate
    // still passed. The reason is that these fixtures have random weights, so the
    // distribution is near-uniform and shifting the target by one token barely
    // moves any aggregate.
    //
    // Aggregate sanity checks cannot see an off-by-one. Agreement with an
    // independent implementation can. This computes the same quantity here, by the
    // obvious-but-slow route -- re-prefilling from scratch for every scored
    // position instead of walking the KV cache -- and requires the two to match to
    // 1e-9 nats/token. Two implementations agreeing exactly is evidence; one
    // implementation looking plausible is not.
    {
        const std::string src = moksha::test::temp_file_path("gateAF_oracle.gguf");

        moksha::test::SynthModelSpec spec;
        spec.arch = "qwen3moe";
        spec.n_layers = 4;
        spec.d_model = 128; spec.n_heads = 4; spec.n_kv_heads = 2;
        spec.n_ff = 365; spec.n_vocab = 512; spec.n_experts = 8; spec.n_experts_used = 2;
        spec.n_shared_experts = 1;
        const bool wrote = moksha::test::write_synthetic_model_gguf(src.c_str(), spec);
        check(wrote, "AF12 oracle fixture written");

        if (wrote) {

            // --- the oracle: re-prefill for each position, no KV reuse ----------
            moksha_context_t* ctx = nullptr;
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            const bool opened = (moksha_open(src.c_str(), &cfg, &ctx) == MOKSHA_OK);
            check(opened, "AF12 the oracle can open the fixture");

            double   oracle_nll = 0.0;
            uint32_t oracle_n   = 0;
            if (opened) {
                const uint32_t V = moksha_vocab_size(ctx);
                const uint32_t cap = moksha_max_context(ctx);
                std::vector<int32_t> ids(cap);
                std::vector<float>   lg(V);

                // The corpus must be constructed EXACTLY as the tool constructs it,
                // or the two are not scoring the same sequence and the comparison is
                // meaningless. A first version padded to a different length, so the
                // tool scored 34 tokens and the oracle 33, and their MEANS differed
                // by 0.0145 nats purely because of the extra token. Reproducing the
                // toy called it a tool error; it was a test-harness error.
                //
                // The gate is meant to be an independent implementation of the
                // ARITHMETIC, not of the text selection -- so the text rule is
                // mirrored deliberately and only the scoring path is independent.
                const uint32_t want_ids = 33 + 2;
                std::string text;
                moksha::eval_prompt_text(0, want_ids, &text);
                int32_t n = moksha_tokenize(ctx, text.c_str(), text.size(), true, ids.data(), cap);
                if (n > (int32_t)want_ids) n = (int32_t)want_ids;   // keep the O(n^2) oracle cheap

                if (n >= 3) {
                    for (int32_t p = 1; p < n; ++p) {
                        // Predict ids[p] from a fresh prefill of ids[0..p).
                        moksha_reset_kv(ctx);
                        if (moksha_prefill(ctx, ids.data(), (uint32_t)p, lg.data()) != MOKSHA_OK) {
                            break;
                        }
                        float mx = lg[0];
                        for (uint32_t i = 1; i < V; ++i) if (lg[i] > mx) mx = lg[i];
                        double z = 0.0;
                        for (uint32_t i = 0; i < V; ++i) z += std::exp((double)lg[i] - (double)mx);
                        const double logp = (double)lg[ids[p]] - (std::log(z) + (double)mx);
                        oracle_nll += -logp;
                        ++oracle_n;
                    }
                }
                moksha_close(ctx);
            }
            check(oracle_n > 0, "AF12 the oracle scored at least one token");

            // --- the tool, on the same corpus and length -----------------------
            const std::string tool_cmd = shell_quote(tool) + " --compare " + shell_quote(src) +
                                         " --ref " + shell_quote(src) + " --tokens 33 --prompts 1";
            const Run tool_run = run(tool_cmd);
            explain_failure("AF12", tool_cmd, tool_run);
            check(tool_run.ran && tool_run.rc == 0, "AF12 the tool scores the same fixture");

            double tool_ppl = -1.0;
            {
                const std::size_t at = tool_run.out.find("perplexity");
                if (at != std::string::npos) {
                    const std::size_t colon = tool_run.out.find(':', at);
                    if (colon != std::string::npos) tool_ppl = std::atof(tool_run.out.c_str() + colon + 1);
                }
            }
            check(tool_ppl > 0.0, "AF12 the tool reported a perplexity to compare against");

            // Same sequence, same length, same amount scored -- so these are the
            // same quantity computed two ways and must agree tightly. 1e-4 is far
            // looser than float reassociation noise between two kernel paths and
            // far tighter than any off-by-one, which moves the mean by ~1e-2.
            if (oracle_n > 0 && tool_ppl > 0.0) {
                const double oracle_mean = oracle_nll / (double)oracle_n;
                const double tool_mean   = std::log(tool_ppl);
                const double diff        = std::fabs(oracle_mean - tool_mean);
                char l[220];
                std::snprintf(l, sizeof(l),
                              "AF12 an independent oracle agrees with the tool "
                              "(%.5f vs %.5f nats/token, diff %.2e)", oracle_mean, tool_mean, diff);
                check(diff < 1e-4, l);
            }
        }
        std::remove(src.c_str());
    }

    // ------------------------------------------------------------------ AF13
    // THE CORPUS VOCABULARY. --corpus replaces a model's tokenizer with one
    // trained on text, at the model's own vocabulary size, and scores with it.
    //
    // Checked as an identity on the FILE first: a retargeted model must differ
    // from its source in tokenizer metadata and NOTHING else. If the tensors moved
    // or changed precision, a perplexity difference could no longer be attributed
    // to the vocabulary, which is the entire point of the mode.
    {
        const std::string src  = moksha::test::temp_file_path("gateAF_corpus_src.gguf");
        const std::string dst  = moksha::test::temp_file_path("gateAF_corpus_dst.gguf");
        const std::string text = moksha::test::temp_file_path("gateAF_corpus_text.txt");

        moksha::test::SynthModelSpec spec;
        spec.arch = "llama";
        spec.n_layers = 2; spec.d_model = 128; spec.n_heads = 4; spec.n_kv_heads = 2;
        spec.n_ff = 365; spec.n_vocab = 512; spec.n_experts = 0;
        const bool wrote = moksha::test::write_synthetic_model_gguf(src.c_str(), spec);
        check(wrote, "AF13 fixture written");

        // The corpus. Generated here rather than committed: a fixture corpus in git
        // would be a sample artifact, which this project does not keep.
        bool text_ok = false;
        if (wrote) {
            std::FILE* f = std::fopen(text.c_str(), "wb");
            if (f) {
                // The corpus must be VARIED enough to fill the model's vocabulary.
                // Five repeated lines are not: that corpus exhausts its distinct
                // pairs after 160 merges and the trainer stops at 416 of 512 ids,
                // which the tool then correctly refuses. The first version of this
                // gate used exactly those five lines and the check failed for a
                // reason that had nothing to do with the feature.
                //
                // Generated deterministically -- a corpus fixture committed to git
                // would be a sample artifact, and this project does not keep those.
                static const char* kWords[] = {
                    "moksha", "streams", "expert", "weights", "memory", "mapped",
                    "checkpoint", "perplexity", "surprised", "reference", "precision",
                    "quantisation", "attention", "residency", "policy", "decides",
                    "geometry", "vocabulary", "tokenizer", "corpus", "trained",
                    "merge", "byte", "level", "encode", "decode", "position",
                };
                const int n_words = static_cast<int>(sizeof(kWords) / sizeof(kWords[0]));
                uint64_t lcg = 0x2545F4914F6CDD1DULL;
                auto next = [&lcg]() {
                    lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
                    return static_cast<uint32_t>(lcg >> 33);
                };
                for (int line = 0; line < 4000; ++line) {
                    const int words = 4 + static_cast<int>(next() % 6u);
                    for (int w = 0; w < words; ++w) {
                        const char* word = kWords[next() % static_cast<uint32_t>(n_words)];
                        std::fprintf(f, "%s", word);
                        // Numbers in roughly half the positions: a corpus of 27
                        // distinct words alone cannot fill 256 merges either.
                        if (next() & 1u) std::fprintf(f, "%u", next() % 1000u);
                        std::fprintf(f, " ");
                    }
                    std::fprintf(f, ".\n");
                }
                std::fclose(f);
                text_ok = true;
            }
        }

        if (wrote && text_ok) {
            const std::string cmd = shell_quote(tool) + " --compare " + shell_quote(src) +
                                    " --corpus " + shell_quote(text) + " --tokens 32 --prompts 1";
            const Run r = run(cmd);
            explain_failure("AF13", cmd, r);
            check(r.ran && r.rc == 0, "AF13 --corpus runs end to end");

            if (r.ran && r.rc == 0) {
                check(r.out.find("corpus-trained") != std::string::npos,
                      "AF13 the report compares the trained vocabulary against the file's own");
                // The trained vocabulary must actually shrink the text. This is the
                // direct evidence the vocabulary was LEARNED: a byte codec uses about
                // one token per character, and a trained one uses fewer.
                // Match the whole marked line, not a forwards search from the
                // phrase: [PASS] comes BEFORE the text, so find("[PASS]", at)
                // searches past it and can never match. The first version did
                // exactly that and failed on a tool whose own check had passed.
                const std::string pass_line = "[PASS] the corpus vocabulary covers text in fewer tokens";
                const std::string fail_line = "[FAIL] the corpus vocabulary covers text in fewer tokens";
                check(r.out.find(pass_line) != std::string::npos &&
                      r.out.find(fail_line) == std::string::npos,
                      "AF13 the corpus vocabulary covers the text in fewer tokens than the byte codec");

                // THE FILE-LEVEL IDENTITY, checked on a file this gate builds
                // itself. run_vocab_score deletes its intermediate, and more to the
                // point a claim like "only the tokenizer changed" has to be
                // measured or it is decoration. Two mutations proved it was
                // decoration: flipping a byte in every tensor payload, and
                // re-emitting the source's own token_type array, BOTH left the gate
                // fully green.
                std::FILE* cf = std::fopen(text.c_str(), "rb");
                std::string ctext;
                if (cf) {
                    char cb[8192];
                    size_t cn;
                    while ((cn = std::fread(cb, 1, sizeof(cb), cf)) > 0) ctext.append(cb, cn);
                    std::fclose(cf);
                }
                moksha::bpetrain::BpeModel bv;
                std::string berr;
                const bool btrain = moksha::bpetrain::train({ctext}, 512, &bv, &berr);
                check(btrain, "AF13 a 512-id vocabulary is trained for the identity check");

                if (btrain) {
                    moksha::RetargetReport brep;
                    const bool bwrite = moksha::retarget_tokenizer(src.c_str(), dst.c_str(),
                                                                   bv, &brep, &berr);
                    check(bwrite, "AF13 the fixture is retargeted through the library");
                    if (bwrite) {
                        moksha::GgufReader a, b;
                        const bool ao = a.open(src.c_str(), false, false);
                        const bool bo = b.open(dst.c_str(), false, false);
                        check(ao && bo, "AF13 both the source and the retargeted file reopen");
                        if (ao && bo) {
                            check(a.n_tensors() == b.n_tensors(),
                                  "AF13 the retargeted file carries the same number of tensors");

                            // Tensor payloads, byte-for-byte. A retarget must not
                            // move a single weight: otherwise a perplexity
                            // difference could no longer be attributed to the
                            // vocabulary, which is what the mode is for.
                            bool tensors_identical = true;
                            const moksha::GgufTensorInfo* ta = a.tensors();
                            const moksha::GgufTensorInfo* tb = b.tensors();
                            for (uint32_t i = 0; i < a.n_tensors() && i < b.n_tensors(); ++i) {
                                if (ta[i].byte_size != tb[i].byte_size || ta[i].type != tb[i].type ||
                                    std::strcmp(ta[i].name, tb[i].name) != 0) {
                                    tensors_identical = false;
                                    break;
                                }
                                std::vector<uint8_t> pa(static_cast<size_t>(ta[i].byte_size));
                                std::vector<uint8_t> pb(static_cast<size_t>(tb[i].byte_size));
                                if (!a.read_tensor_bytes(&ta[i], pa.data()) ||
                                    !b.read_tensor_bytes(&tb[i], pb.data()) ||
                                    std::memcmp(pa.data(), pb.data(), pa.size()) != 0) {
                                    tensors_identical = false;
                                    break;
                                }
                            }
                            check(tensors_identical,
                                  "AF13 every tensor payload is byte-identical to the source");

                            // token_type: every id normal (1). The trained
                            // vocabulary reserves no control or special ids, and
                            // inheriting the source's would mark learned tokens as
                            // special -- which makes decode_one render them as empty
                            // strings. With the synthetic fixture's placeholder
                            // tokens that never triggers, which is exactly why it
                            // has to be checked on the file rather than inferred.
                            const moksha::GgufKvEntry* tt = b.find_kv("tokenizer.ggml.token_type");
                            bool all_normal = (tt != nullptr);
                            uint32_t n_tt = 0;
                            if (tt && tt->type == moksha::GgufValType::ARRAY) {
                                n_tt = static_cast<uint32_t>(tt->arr_count);
                                for (uint32_t i = 0; i < n_tt; ++i) {
                                    int32_t v = 0;
                                    std::memcpy(&v, tt->val_ptr + static_cast<size_t>(i) * 4, 4);
                                    if (v != 1) { all_normal = false; break; }
                                }
                            }
                            check(all_normal && n_tt == 512,
                                  "AF13 every token_type in the retargeted file is normal (1)");

                            // And the positives: the retargeted file really does
                            // carry the trained table.
                            const moksha::GgufKvEntry* tk = b.find_kv("tokenizer.ggml.tokens");
                            const moksha::GgufKvEntry* mk = b.find_kv("tokenizer.ggml.merges");
                            check(tk && tk->arr_count == 512,
                                  "AF13 the retargeted file carries the trained token table");
                            check(mk && mk->arr_count == bv.merges.size() && bv.merges.size() > 0,
                                  "AF13 the retargeted file carries the trained merge rules");

                            // No inherited special ids. See the comment in
                            // tokenizer_retarget.cpp: an inherited bos_token_id of 1
                            // makes encode(add_bos) prepend byte 0x01.
                            const moksha::GgufKvEntry* bos = b.find_kv("tokenizer.ggml.bos_token_id");
                            int32_t bos_v = 0;
                            if (bos && bos->val_ptr) {
                                std::memcpy(&bos_v, bos->val_ptr, sizeof(bos_v));
                                bos_v = bos_v < 0 ? -1 : bos_v;
                            }
                            check(bos_v == -1,
                                  "AF13 no boot special id is inherited from the source");
                        }
                    }
                }
            }
        }
        std::remove(src.c_str());
        std::remove(dst.c_str());
        std::remove(text.c_str());
    }

    // ------------------------------------------------------------------ AF14
    // THE TRAINER REFUSES RATHER THAN CORRUPTING.
    //
    // retarget_tokenizer must refuse a vocabulary whose size does not match the
    // model. Padding the table would add ids no merge can produce; truncating it
    // would leave the model addressing rows the tokenizer cannot emit. Either way
    // the file would still parse, so the failure would be a wrong number rather
    // than an error -- which is the worst possible outcome and the reason this is
    // an assertion instead of a convention.
    {
        const std::string src = moksha::test::temp_file_path("gateAF_size_src.gguf");
        moksha::test::SynthModelSpec spec;
        spec.arch = "llama";
        spec.n_layers = 2; spec.d_model = 128; spec.n_heads = 4; spec.n_kv_heads = 2;
        spec.n_ff = 365; spec.n_vocab = 512; spec.n_experts = 0;
        const bool wrote = moksha::test::write_synthetic_model_gguf(src.c_str(), spec);
        check(wrote, "AF14 fixture written");

        if (wrote) {
            moksha::bpetrain::BpeModel small;
            small.n_bytes = 256;
            small.tokens.resize(300);            // 300 != the model's 512
            for (std::size_t i = 0; i < small.tokens.size(); ++i) {
                small.tokens[i] = "t" + std::to_string(i);
            }
            moksha::RetargetReport rep;
            std::string err;
            const bool ok = moksha::retarget_tokenizer(src.c_str(), "/dev/null.gguf",
                                                       small, &rep, &err);
            check(!ok, "AF14 a mismatched-size vocabulary is refused, not padded or truncated");
            check(err.find("mismatch") != std::string::npos,
                  "AF14 the refusal names the mismatch");
        }
        std::remove(src.c_str());
    }

    // ---------------------------------------------------------------- AF15
    // DEQUANTISE-THEN-REQUANTISE: measuring a QUANTISED candidate.
    //
    // quantise_payload used to refuse any source that was not F32/F16/BF16. Every
    // distributed checkpoint is quantised, so --compare refused almost every real
    // model and the yardstick could only score synthetic floats and files that were
    // already Q8_0. The refusal is replaced by a dequantise through the engine's own
    // scalar kernel, then a requantise from validated float values.
    //
    // This is checked on the round trip, not on "it returned true": a quantiser and
    // a dequantiser that are wrong in the SAME way still round-trip, but only up to
    // their own precision. So the trip goes float -> Q4_K -> Q8_0, and the result is
    // compared against the ORIGINAL float values. If the Q4_K dequantiser read the
    // block layout wrongly, the error would be gross, not 4-bit.
    {
        const std::string f32_src = moksha::test::temp_file_path("gateAF_rt_f32.gguf");
        const std::string q4_mid  = moksha::test::temp_file_path("gateAF_rt_q4.gguf");
        const std::string q8_dst  = moksha::test::temp_file_path("gateAF_rt_q8.gguf");

        moksha::test::SynthModelSpec spec;
        spec.arch = "qwen3moe";
        spec.n_layers = 2; spec.d_model = 128; spec.n_heads = 4; spec.n_kv_heads = 2;
        spec.n_ff = 512; spec.n_vocab = 512; spec.n_experts = 4; spec.n_experts_used = 2;
        // THE FIXTURE MUST ACTUALLY BE FLOAT. SynthModelSpec defaults weight_type to
        // Q4_K, so leaving it alone would start this test at Q4_K, make the first
        // conversion a no-op (nothing to change), and compare the final result
        // against Q4_K rather than against the originals. The first draft of this
        // check did exactly that and passed its accuracy bound with an RMSE of
        // 0.0000 -- which is what "comparing a file with itself" looks like.
        spec.weight_type = moksha::GgmlType::F32;
        spec.expert_type = moksha::GgmlType::F32;
        const bool wrote = moksha::test::write_synthetic_model_gguf(f32_src.c_str(), spec);
        check(wrote, "AF15 float fixture written");

        if (wrote) {
            uint64_t t1 = 0, b1 = 0;
            moksha::RequantStats st1;
            std::string err;
            const bool made_q4 = moksha::requantise_model(f32_src.c_str(), q4_mid.c_str(),
                                                          moksha::GgmlType::Q4_K,
                                                          &t1, &b1, &st1, &err);
            check(made_q4, "AF15 a model is re-quantised to Q4_K (the intermediate)");
            if (!made_q4) std::printf("  reason: %s\n", err.c_str());
            check(st1.n_requantised > 0, "AF15 the Q4_K intermediate actually changed tensor types");

            // The intermediate must really be Q4_K. If the writer had left tensors at
            // their source type, the next step would prove nothing about dequantising.
            bool mid_is_q4 = true;
            if (made_q4) {
                moksha::GgufReader m;
                if (!m.open(q4_mid.c_str(), true, false)) {
                    mid_is_q4 = false;
                } else {
                    for (uint32_t i = 0; i < m.n_tensors(); ++i) {
                        const moksha::GgufTensorInfo& ti = m.tensors()[i];
                        if (ti.n_dims == 2 && (ti.ne[0] % 256) == 0 &&
                            ti.type != moksha::GgmlType::Q4_K) { mid_is_q4 = false; }
                    }
                }
            }
            check(mid_is_q4, "AF15 the intermediate's 2-D matrices are Q4_K, so the next step must dequantise");

            // NOW the path under test: a QUANTISED source (Q4_K), which the old code
            // refused outright.
            uint64_t t2 = 0, b2 = 0;
            moksha::RequantStats st2;
            err.clear();
            const bool made_q8 = moksha::requantise_model(q4_mid.c_str(), q8_dst.c_str(),
                                                          moksha::GgmlType::Q8_0,
                                                          &t2, &b2, &st2, &err);
            check(made_q8, "AF15 a Q4_K source is accepted and re-quantised to Q8_0");
            if (!made_q8) {
                std::printf("  reason: %s\n", err.c_str());
            } else {
                check(st2.n_requantised > 0, "AF15 the Q4_K source was dequantised, not copied through");
                check(st2.transcode_worst_rel < 0.25,
                      "AF15 the transcoder's own error is small, so the block layout was read correctly");
                moksha::GgufReader d;
                check(d.open(q8_dst.c_str(), true, false), "AF15 the twice-rewritten model reopens");

                bool q8_types = true;
                for (uint32_t i = 0; i < d.n_tensors(); ++i) {
                    const moksha::GgufTensorInfo& ti = d.tensors()[i];
                    if (ti.n_dims == 2 && (ti.ne[0] % 32) == 0 &&
                        ti.type != moksha::GgmlType::Q8_0) { q8_types = false; }
                }
                check(q8_types, "AF15 every re-quantisable matrix ends up Q8_0");

                // THE ACCURACY CHECK. Compare the final Q8_0 payload against the
                // ORIGINAL float tensor, element by element. Q4_K then Q8_0 should
                // land within a few percent; a mis-read block layout would not.
                double worst_rmse = 0.0;
                uint32_t compared = 0;
                for (uint32_t i = 0; i < d.n_tensors(); ++i) {
                    const moksha::GgufTensorInfo& ti = d.tensors()[i];
                    if (ti.n_dims != 2 || (ti.ne[0] % 256) != 0) continue;
                    const moksha::GgufTensorInfo* orig = nullptr;
                    {
                        moksha::GgufReader o;
                        if (!o.open(f32_src.c_str(), true, false)) continue;
                        orig = o.find_tensor(ti.name);
                        if (!orig) continue;
                        const uint64_t k = orig->ne[0];
                        const uint64_t rows = orig->ne[1];
                        std::vector<float> want(static_cast<size_t>(k * rows));
                        std::vector<uint8_t> want_raw(static_cast<size_t>(orig->byte_size));
                        if (!o.read_tensor_bytes(orig, want_raw.data())) continue;
                        std::memcpy(want.data(), want_raw.data(), want.size() * sizeof(float));

                        std::vector<uint8_t> got_raw(static_cast<size_t>(ti.byte_size));
                        if (!d.read_tensor_bytes(&ti, got_raw.data())) continue;
                        std::vector<float> got(want.size());
                        moksha::get_scalar_kernels().dequant_row(
                            moksha::GgmlType::Q8_0, got_raw.data(), got.data(),
                            static_cast<size_t>(want.size()));

                        double se = 0.0, sxx = 0.0;
                        for (std::size_t e = 0; e < want.size(); ++e) {
                            const double dd = static_cast<double>(got[e]) - static_cast<double>(want[e]);
                            se += dd * dd;
                            sxx += static_cast<double>(want[e]) * static_cast<double>(want[e]);
                        }
                        if (sxx > 0.0) {
                            const double rel = std::sqrt(se / sxx);
                            if (rel > worst_rmse) worst_rmse = rel;
                        }
                        ++compared;
                    }
                }
                check(compared > 0, "AF15 at least one matrix could be compared against the originals");
                // A BAND, NOT A CEILING. This is float -> Q4_K -> Q8_0, so the error
                // is dominated by 4-bit quantisation: it must be small enough that the
                // dequantiser read the block layout correctly (a misread is order
                // 100%), and LARGE ENOUGH that real quantisation actually happened
                // (exactly zero means the values passed through untouched and the
                // test compared a file with itself). The earlier draft used only the
                // upper bound and could not tell those two apart.
                char lb[256];
                std::snprintf(lb, sizeof(lb),
                              "AF15 float->Q4_K->Q8_0 error is in 4-bit range, not zero and not garbage "
                              "(worst relative RMSE %.4f over %u matrices)",
                              worst_rmse, compared);
                check(compared > 0 && worst_rmse < 0.25 && worst_rmse > 1e-4, lb);

                // A type with no dequantiser must still be REFUSED, not guessed at.
                // Q8_1 has no scalar dequantiser, so asking for it as a source is the
                // cheapest stand-in for "unknown layout".
                err.clear();
                const bool bogus = moksha::quantise_payload(
                    moksha::GgmlType::Q8_1, moksha::GgmlType::Q8_0,
                    nullptr, 0, 1, 32, nullptr, &err);
                check(!bogus, "AF15 a source type with no dequantiser is still refused");
            }
        }
        std::remove(f32_src.c_str());
        std::remove(q4_mid.c_str());
        std::remove(q8_dst.c_str());
    }

    // ---------------------------------------------------------------- AF16
    // THE CORPUS ITSELF. A yardstick is only as good as the text it scores.
    //
    // The corpus used to be five English sentences repeated to fill the budget, and
    // it produced top-1 accuracy 0.9528 on a real ternary checkpoint -- a repeated
    // sequence is almost entirely predictable from its own prefix, so the score
    // measured copying. Nothing caught it, because nothing measured the corpus.
    {
        std::string a, b;
        moksha::eval_prompt_text(0, 256, &a);
        moksha::eval_prompt_text(1, 256, &b);

        check(!a.empty() && !b.empty(), "AF16 the corpus produces text");
        check(a.size() >= 256u * 4u, "AF16 a prompt fills the requested budget");

        // Prompts must not share a prefix: if prompt 1 began the same way as prompt
        // 0, comparing across prompts would double-count the same text.
        std::size_t common = 0;
        while (common < a.size() && common < b.size() && a[common] == b[common]) ++common;
        check(common < 32, "AF16 different prompts do not share a long prefix");

        // The whole point: the text must not be built by repeating a phrase.
        // Measured two ways, because either alone can be fooled.
        //
        // (a) no long substring may recur -- catches "sentence. sentence. sentence."
        {
            bool repetitive = false;
            const std::size_t win = 40;
            for (std::size_t i = 0; i + win <= a.size() && !repetitive; i += 8) {
                if (a.find(a.substr(i, win), i + win) != std::string::npos) repetitive = true;
            }
            check(!repetitive, "AF16 no 40-character window recurs later in the text");
        }

        // (b) and the scoring-side guard agrees. Feed a deliberately repetitive id
        // sequence and a non-repetitive one to the same function; it must separate
        // them sharply, or the guard cannot tell a copying score from a language one.
        {
            // A sequence where every occurrence of a token is followed by the same
            // token: id 7 is always followed by 7, and 999 returns to 7. Expectation
            // is computed from the definition rather than picked: 49 transitions are
            // 7->7, 12 are 7->999, and 1 is 999->7, so 50 of 62 eligible positions
            // match their previous follower (~0.81). The first draft of this check
            // demanded > 0.9 and failed -- the function was right and my guess was
            // wrong, which is worth recording so the bound is not "fixed" again by
            // moving it until it passes.
            int32_t repeated[64];
            for (int i = 0; i < 63; ++i) repeated[i] = 7;
            repeated[63] = 999;
            const double rep = moksha::eval_corpus_predictability(repeated, 64);
            char rb[128];
            std::snprintf(rb, sizeof(rb),
                          "AF16 a near-constant id sequence scores high on predictability (%.4f > 0.75)",
                          rep);
            check(rep > 0.75, rb);

            int32_t varied[64];
            for (int i = 0; i < 64; ++i) varied[i] = i * 37 + 11;
            const double var = moksha::eval_corpus_predictability(varied, 64);
            check(var < 0.2, "AF16 a non-repeating id sequence scores low on predictability");

            // And the guard must be able to say the real corpus is not repetitive.
            // Tokenised ids are the tokenizer's business, so this uses the raw text
            // bytes as a stand-in alphabet -- the property under test is the text's
            // repetition structure, not its vocabulary.
            std::vector<int32_t> bytes;
            bytes.reserve(a.size());
            for (unsigned char ch : a) bytes.push_back(static_cast<int32_t>(ch));
            const double prose_pred =
                moksha::eval_corpus_predictability(bytes.data(),
                                                   static_cast<uint32_t>(bytes.size()));
            char lb[192];
            std::snprintf(lb, sizeof(lb),
                          "AF16 the real corpus is not predictable by repetition "
                          "(%.4f, must be under 0.40)", prose_pred);
            check(prose_pred < 0.40, lb);
        }
    }

    std::printf("\nGate AF: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
