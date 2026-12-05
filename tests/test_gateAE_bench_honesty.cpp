// ============================================================================
// Gate AE -- moksha-bench must not accept an argument it does not implement
//
// THE BUG THIS EXISTS FOR. The tool parsed ten flags and then fell off the end of
// the parse chain, so every other argument was silently ignored:
//
//   $ ./build/bin/moksha-bench --nonsense-flag     -> ran a full benchmark, exit 0
//   $ ./build/bin/moksha-bench --threads 4         -> ran a full benchmark, exit 0
//   $ ./build/bin/moksha-bench --slot-frac 0.5     -> ran a full benchmark, exit 0
//
// None of --threads, --regime, --slot-frac or --ram-mb existed. They were ACCEPTED
// and DISCARDED. During the adversarial analysis this produced two false results
// that were written up before being caught:
//
//   * three --slot-frac values were read as an experiment showing "budget does not
//     affect residency" -- they were three runs of the same command, and it was the
//     tg32 column varying between them that made it look like an experiment
//   * a loose --threads 1/2/4 loop produced an apparent 5.7x anomaly that was
//     pure run-to-run noise
//
// A dead argument is not harmless. It manufactures evidence. The fix is not "add
// the flags" -- it is that an unknown argument must FAIL, so the next person finds
// out at the command line instead of in a conclusion.
//
// This gate drives the real binary. That is unusual for this suite -- the 31
// pre-existing gates are all in-process against libmoksha -- and it is necessary
// here: the defect was in argument parsing, which lives in main() above the point
// any in-process test can reach. The binary is located relative to the build
// directory, and if it is absent the gate FAILS rather than skipping: a test that
// cannot run must never look like a test that passed.
//
//   AE1  an unknown flag exits non-zero and names the flag on stderr
//   AE2  an option with a missing value exits non-zero
//   AE3  --help exits 0 and lists the options that exist
//   AE4  every documented option is accepted (no over-rejection)
//   AE5  --repeat is honoured and --regime restricts the regimes measured
//   AE6  the reported statistics include a median and a dispersion, and the
//        single-sample case says so instead of printing a fake interval
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#define MOKSHA_POPEN _popen
#define MOKSHA_PCLOSE _pclose
#else
#include <sys/wait.h>
#define MOKSHA_POPEN popen
#define MOKSHA_PCLOSE pclose
#endif

namespace {

int g_fail   = 0;
int g_checks = 0;

// Flushed per line, not left to exit(). A gate that crashes must still say which
// check it died on: stdout is block-buffered when redirected to a pipe, so a
// segfault discards everything written since the last flush and ctest reports the
// crash with no preceding output at all. That is exactly what happened on the
// Windows runner -- the gate segfaulted and the eleven assertions before it were
// lost, so the failure named nothing.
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
    int         rc       = -1;   // exit status, or -1 if it could not be run
    bool        ran      = false;
    std::string out;             // stdout and stderr, interleaved
};

// Run a command, capture combined output, return the exit status. `popen` reports
// the status through pclose, which on a shell pipeline yields the SHELL's status
// unless the child's is propagated -- so the command is wrapped in nothing and the
// status of the last command in `cmd` is what comes back, which is what we want.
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

// A signal death leaves WIFEXITED false; -1 then means "did not exit normally",
// which every assertion below treats as a failure rather than as a pass.

bool file_exists(const std::string& p) {
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

// Locate moksha-bench.
//
// THE ONE PLACE WHERE THIS IS ALLOWED TO LOOK IS NEXT TO THE GATE ITSELF. A first
// version hardcoded "./build/bin/moksha-bench", which is the Make layout only: the
// CMake builds put tools in <build>/bin and MSVC adds a Release/ subdirectory and a
// .exe extension. That version failed on three of the five CI targets, and it failed
// as "AE0 the binary is present" -- a gate reporting a missing artifact when the
// artifact was there, which is worse than no gate, because it trains people to
// ignore the message.
//
// Every build system in this repository puts the tools and the gates in the SAME
// directory, so deriving the directory from argv[0] works for all of them by
// construction rather than by a list that has to be kept in sync.
std::string find_bench(const char* argv0) {
    const char* kName = "moksha-bench";

    auto in_dir = [&](std::string dir) -> std::string {
        if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
        for (const char* ext : {"", ".exe"}) {
            const std::string p = dir + kName + ext;
            if (file_exists(p)) return p;
        }
        return {};
    };

    // 1. The directory holding this executable.
    std::string self = (argv0 && argv0[0]) ? argv0 : "";
    const std::size_t slash = self.find_last_of("/\\");
    if (slash != std::string::npos) {
        if (const std::string p = in_dir(self.substr(0, slash)); !p.empty()) return p;
    }

    // 2. Fall back to the layouts the build systems use, for the case where the
    //    harness runs a gate from a copied location.
    for (const char* d : {"./build/bin", "../build/bin", "./build-arm64/bin",
                          "../build-arm64/bin", "./build-asan/bin",
                          "./build/bin/Release", "./build-win64/bin/Release",
                          "../build-win64/bin/Release"}) {
        if (const std::string p = in_dir(d); !p.empty()) return p;
    }
    return {};
}

// Quote a path for the shell that popen() will actually use.
//
// THE TWO SHELLS DO NOT AGREE. POSIX sh uses single quotes and the '\'' dance to
// embed one; cmd.exe has no single-quote syntax at all -- it treats ' as an ordinary
// character, so a single-quoted path is a program name starting with an apostrophe
// and the launch fails. The first version of this gate emitted POSIX quoting
// unconditionally, so on Windows every invocation returned empty output and
// non-zero status: AE1..AE3 all failed while AE0 (which only stats the file) passed.
// That pattern -- "the tool is there but produces nothing" -- was the clue.
std::string shell_quote(const std::string& s) {
#if defined(_WIN32)
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";   // cmd has no escape for " other than "
        else out += c;
    }
    return out + "\"";
#else
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    return out + "'";
#endif
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    std::printf("Gate AE -- moksha-bench argument handling and result honesty\n");

    const std::string bench = find_bench(argv[0]);
    check(!bench.empty(), "AE0 the moksha-bench binary is present next to the gates");
    if (bench.empty()) {
        std::printf("\nGate AE: the binary was not found, so nothing below could run.\n"
                    "  This is a FAILURE, not a skip: the defect this gate covers is in\n"
                    "  argument parsing, which no in-process test can reach.\n");
        return 1;
    }
    const std::string B = shell_quote(bench);

    // ------------------------------------------------------ AE1 unknown argument
    // The single most important assertion in this file. Before N3 this command ran
    // a complete two-regime benchmark and exited 0.
    {
        const Run r = run(B + " --nonsense-flag");
        check(r.ran, "AE1 the tool ran");
        check(r.rc != 0, "AE1 an unrecognized option exits non-zero");
        check(r.out.find("--nonsense-flag") != std::string::npos,
              "AE1 the message names the offending option");
        check(r.out.find("tok/s") == std::string::npos,
              "AE1 no benchmark output was produced before the refusal");
    }
    // Each flag that used to be accepted-and-discarded must now be real. Verified by
    // AE4 below; verified here in the negative direction by a near-miss spelling,
    // which catches a parser that accepts any prefix.
    {
        const Run r = run(B + " --threds 4");
        check(r.rc != 0, "AE1 a misspelled option is refused, not fuzzy-matched");
    }

    // -------------------------------------------------------- AE2 missing value
    {
        const Run r = run(B + " --threads");
        check(r.rc != 0, "AE2 an option given without its value exits non-zero");
        check(r.out.find("requires a value") != std::string::npos,
              "AE2 the message distinguishes a missing value from an unknown option");
    }

    // ---------------------------------------------------------------- AE3 --help
    {
        const Run r = run(B + " --help");
        check(r.rc == 0, "AE3 --help exits 0");
        for (const char* opt : {"--model", "--repeat", "--regime", "--threads",
                                "--slot-frac", "--ram-mb", "--pp", "--tg"}) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "AE3 --help documents %s", opt);
            check(r.out.find(opt) != std::string::npos, buf);
        }
    }

    // -------------------------------------------- AE4 no over-rejection, and effect
    // A parser that rejected everything would satisfy AE1 and AE2. This runs the
    // real thing with every option at once and requires a clean exit.
    //
    // --regime resident keeps this to one regime and --repeat 2 to three passes, so
    // the cost is small; the synthetic fixture keeps it independent of any file on
    // disk.
    const std::string full = B + " --synthetic --pp 4 --tg 4 --ctx 512 --repeat 2 "
                                 "--regime resident --threads 1 --slot-frac 0.5 --ram-mb 1024";
    Run full_run;
    {
        full_run = run(full);
        check(full_run.ran, "AE4 the tool ran with every option supplied");
        check(full_run.rc == 0, "AE4 every documented option is accepted together");
        check(full_run.out.find("RESIDENT") != std::string::npos,
              "AE5 --regime resident measured the resident regime");
        check(full_run.out.find("PAGED_ASYNC") == std::string::npos,
              "AE5 --regime resident did not also measure the paged regime");
        check(full_run.out.find("slot-frac=0.50") != std::string::npos,
              "AE4 --slot-frac 0.5 reached the config that was used");
        check(full_run.out.find("threads=1") != std::string::npos,
              "AE4 --threads 1 reached the config that was used");
    }

    // ------------------------------------------------------------ AE6 dispersion
    // The claim under test is that the tool reports an estimate with a width, not a
    // single number. Before N3 it printed one pass and nothing else.
    {
        const Run r3 = run(B + " --synthetic --pp 4 --tg 4 --ctx 512 "
                                      "--repeat 3 --regime resident");
        check(r3.out.find("median") != std::string::npos,
              "AE6 a multi-repeat run reports a median");
        check(r3.out.find("p25") != std::string::npos &&
              r3.out.find("p75") != std::string::npos,
              "AE6 a multi-repeat run reports the interquartile range");
        check(r3.out.find("n=2") != std::string::npos,
              "AE6 the report states how many samples survived the warm-up discard");

        const Run r1 = run(B + " --synthetic --pp 4 --tg 4 --ctx 512 "
                                      "--repeat 1 --regime resident");
        check(r1.out.find("single sample") != std::string::npos,
              "AE6 --repeat 1 says it is a single sample instead of printing a fake interval");
        check(r1.out.find("p25") == std::string::npos,
              "AE6 --repeat 1 does not print quartiles it did not measure");
    }

    // --repeat 0 is not a request for zero passes; it is a mistake, and the tool
    // should not silently treat it as 1.
    {
        const Run r = run(B + " --repeat 0");
        check(r.rc != 0, "AE6 --repeat 0 is refused rather than silently clamped");
    }

    std::printf("\nGate AE: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
