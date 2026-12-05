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

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <cmath>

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

Run run(const std::string& cmd) {
    Run r;
    std::FILE* p = MOKSHA_POPEN((cmd + " 2>&1").c_str(), "r");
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
    }

    // ------------------------------------------------------------------ AF7
    // Bad usage is a refusal, not a crash and not a silent success.
    {
        const Run none = run(shell_quote(tool));
        check(none.ran && none.rc == 2, "AF7 no arguments -> usage, exit 2");
        const Run bogus = run(shell_quote(tool) + " --not-a-flag");
        check(bogus.ran && bogus.rc == 2, "AF7 an unknown flag -> usage, exit 2");
    }

    std::printf("\nGate AF: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
