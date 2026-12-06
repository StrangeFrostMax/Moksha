// ============================================================================
// Gate AA -- the RAM budget must actually buy something.
//
// This exists because `--ram-mb` used to be a cap and nothing else. The plan
// clamped `arena_cap` to the budget, but the expert slot fraction was a
// hardcoded 0.25 whatever the budget said, so a smaller budget produced an
// identical residency claim plus the word "does not fit". Measured before the
// fix, on the fixture below:
//
//     budget   fits  resident   streamed
//      512 MiB   1    528.25 MiB     0.00 MiB
//       16 MiB   0    528.25 MiB     0.00 MiB     <- 32x less RAM, same claim
//
// The claim being asserted here is that the fraction now follows the budget.
// AA4 additionally records the physical truth so a future reader cannot mistake
// "we planned a small arena" for "we used a small amount of RAM".
// ============================================================================
#include "include/moksha.h"
#include "tests/synthetic_gguf.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>

// Gate AA needs two things the standard library does not offer portably: a way to read the
// process's own peak RSS, and a way to run a case in a fresh process. The first version of this
// file included <unistd.h> unconditionally, which broke the Windows CI leg outright
// (C1083: cannot open include file 'unistd.h'). Both are behind _WIN32 here, matching the
// convention already used by Gate B and Gate I.
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#include <sys/wait.h>
#endif

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        ++g_failures;
    } else {
        std::printf("[PASS] %s\n", what);
    }
}

// Peak RSS in KiB, or -1 where the platform has no equivalent.
//
// POSIX-only on purpose, and the reason is worth keeping: the only caller is the
// fork()-based measurement loop below, which Win32 cannot run (no fork). The
// Windows arm of hwm_kb() read K32GetProcessMemoryInfo and nothing ever called it
// -- dead code that MSVC tolerates and MinGW rejects under -Werror=unused-function,
// which is how the MinGW job found it. The Windows body is deleted rather than
// #ifdef'd out so the next reader cannot conclude this gate measures peak RSS on
// Windows. It does not; the gate skips there and says so.
#if !defined(_WIN32)
void reset_hwm() {
    // VmHWM never falls, so a baseline taken after other work already includes that work's peak.
    FILE* f = std::fopen("/proc/self/clear_refs", "w");
    if (f) { std::fputs("5", f); std::fclose(f); }
}

long hwm_kb() {
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (!std::strncmp(line, "VmHWM:", 6)) { v = std::atol(line + 6); break; }
    }
    std::fclose(f);
    return v;
}
#endif  // !_WIN32 -- see the note above: there is no measurement loop on Win32

struct Row {
    unsigned budget_mb;
    bool     fits;
    float    frac;
    double   arena_mb;
    double   resident_mb;
    double   streamed_mb;
};

Row plan_for(const char* path, unsigned budget_mb, float explicit_frac = 0.0f) {
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.max_seq_len          = 128;
    cfg.io_regime            = MOKSHA_IO_AUTO;
    cfg.expert_slot_fraction = explicit_frac;
    cfg.ram_budget_bytes     = static_cast<uint64_t>(budget_mb) << 20;
    moksha_mem_plan_t pl{};
    Row r{budget_mb, false, 0.0f, 0.0, 0.0, 0.0};
    if (moksha_plan_memory(path, &cfg, &pl) != MOKSHA_OK) return r;
    r.fits        = pl.fits;
    r.frac        = pl.expert_slot_fraction_used;
    r.arena_mb    = pl.arena_capacity_bytes / 1048576.0;
    r.resident_mb = pl.resident_weight_bytes / 1048576.0;
    r.streamed_mb = pl.streamed_weight_bytes / 1048576.0;
    return r;
}

}  // namespace

int main() {
    using namespace moksha::test;

    SynthModelSpec s;
    s.n_layers       = 12;
    s.d_model        = 512;
    s.n_ff_exp       = 1024;
    s.n_experts      = 32;
    s.n_experts_used = 4;
    s.n_vocab        = 320;

    // temp_file_path, not a literal "/tmp/..." -- Windows has no /tmp, which is exactly how the
    // first version of this gate failed the MSVC leg at runtime ("could not build the fixture")
    // immediately after being fixed to compile there.
    const std::string path_s = temp_file_path("gateAA_ram_budget.gguf");
    const char* path = path_s.c_str();
    if (!write_synthetic_model_gguf(path, s)) {
        std::printf("[FAIL] could not build the fixture\n");
        return 1;
    }

    std::printf("=== [Gate AA] the RAM budget buys residency ===\n");
    std::printf("  budget_MiB   fits   frac   arena_MiB  resident_MiB  streamed_MiB\n");

    const unsigned budgets[] = {32, 64, 128, 256, 512, 1024};
    Row rows[6];
    for (int i = 0; i < 6; ++i) {
        rows[i] = plan_for(path, budgets[i]);
        std::printf("  %10u   %4d  %5.3f  %9.2f  %12.2f  %12.2f\n", rows[i].budget_mb,
                    static_cast<int>(rows[i].fits), rows[i].frac, rows[i].arena_mb,
                    rows[i].resident_mb, rows[i].streamed_mb);
    }

    // AA1: residency must not be the same number at every budget. This is the exact
    // regression that was measured: 528.25 MiB claimed for both 512 and 16 MiB.
    bool distinct = false;
    for (int i = 1; i < 6; ++i) {
        if (rows[i].resident_mb != rows[0].resident_mb) distinct = true;
    }
    check(distinct, "AA1 resident footprint varies with the budget (the pre-fix bug: it did not)");

    // AA2: monotone. A bigger budget may never hold FEWER experts.
    bool monotone = true;
    for (int i = 1; i < 6; ++i) {
        if (rows[i].frac < rows[i - 1].frac - 1e-6f) monotone = false;
    }
    check(monotone, "AA2 the expert fraction is monotone non-decreasing in the budget");

    // AA3: the smallest budget still plans a legal pool -- at or above the store's own
    // floor of (n_experts_used*2+4) slots, because a pool that cannot hold one layer's
    // top-k is not a smaller cache, it is a broken one.
    const double floor_frac = static_cast<double>(s.n_experts_used * 2u + 4u) /
                              static_cast<double>(s.n_layers * s.n_experts);
    check(rows[0].frac >= floor_frac - 1e-6f,
          "AA3 the tightest budget still clears the store's allocation floor");

    // AA4: an explicit --slot-frac wins and is echoed back untouched.
    Row pinned = plan_for(path, 256, 0.75f);
    check(pinned.frac > 0.749f && pinned.frac < 0.751f,
          "AA4 an explicit slot fraction is honoured and reported");

    // AA5: the physical claim, recorded rather than asserted loosely. The arena is
    // RESERVED at the budget -- plan_peak tracks it exactly -- but the process only
    // commits pages it actually touches, so peak RSS is far below the reservation and
    // does not grow with it. Both halves are printed because the honest statement is
    // "we reserve the budget and touch a fraction of it", not "we use the budget".
    std::printf("\n  [AA5] reserved vs touched (fresh process per budget)\n");
    std::printf("    budget_MiB  plan_peak_MiB  open_HWM_MiB\n");
    for (int i = 0; i < 6; ++i) {
        const unsigned b = budgets[i];
        // Flush BEFORE forking. A child inherits the parent's stdio buffer, and the child's
        // fflush then re-emits every line the parent has printed so far -- the first version
        // of this gate printed the whole table six times for exactly that reason. The child
        // writes to stderr only and _exit()s without flushing.
        std::fflush(stdout);
#if defined(_WIN32)
        // No fork on Windows. The measurement is only reported here, never asserted, so not
        // running it costs the platform nothing but a printed number.
        std::fprintf(stderr, "    %10u  %13.1f  %12s\n", b, 0.0, "(no fork on Windows)");
        continue;
#else
        const pid_t pid = fork();
        if (pid == 0) {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.max_seq_len      = 128;
            cfg.io_regime        = MOKSHA_IO_AUTO;
            cfg.n_compute_threads = 2;
            cfg.ram_budget_bytes = static_cast<uint64_t>(b) << 20;
            moksha_mem_plan_t pl{};
            moksha_plan_memory(path, &cfg, &pl);
            reset_hwm();
            const long base = hwm_kb();
            moksha_context_t* ctx = nullptr;
            const moksha_status_t st = moksha_open(path, &cfg, &ctx);
            const long peak = hwm_kb();
            std::fprintf(stderr, "    %10u  %13.1f  %12.1f%s\n", b,
                         pl.peak_budget_bytes / 1048576.0,
                         (peak > 0 ? (peak - base) / 1024.0 : -1.0),
                         st == MOKSHA_OK ? "" : "   (open refused)");
            if (st == MOKSHA_OK) moksha_close(ctx);
            _exit(0);   // no flush: see the note above
        }
        int status = 0;
        waitpid(pid, &status, 0);
#endif
    }

    if (g_failures == 0) {
        std::printf("\n=== [Gate AA] RAM budget: ALL CHECKS PASSED ===\n");
        return 0;
    }
    std::printf("\n=== [Gate AA] RAM budget: %d FAILED ===\n", g_failures);
    return 1;
}
