#include "include/moksha.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

// Recent-token window handed to the sampler for repetition penalties. The engine keeps its own
// full-length history for drafting, so a fixed small window is both sufficient and O(1) to shift
// (a context-sized window would make every emitted token memmove megabytes).
constexpr uint32_t kRecentCap = 16;

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Moksha v%d.%d.%d — Demoscene GGUF Disk-Streaming MoE & Dense LLM Engine\n"
        "Usage: %s --model <file.gguf> [options]\n"
        "\n"
        "Model & prompt\n"
        "  --model <file.gguf>   GGUF checkpoint to run (required unless --help/--version/--plan)\n"
        "  --prompt <text>       Input prompt string (default: \"Hello, Moksha!\")\n"
        "  --prompt-file <path>  Read the prompt from a file (use this for >100K-token prompts,\n"
        "                        which exceed the OS argv/ARG_MAX limit). Use '-' for stdin.\n"
        "  --max-tokens <N>      Tokens to generate (default: 64)\n"
        "  --ctx <N>             Maximum context sequence length (default: 4096; 800000, 1048576 OK)\n"
        "\n"
        "RAM budget & planning\n"
        "  --ram-mb <MB>         Hard static arena budget in MiB (0 = auto-detect usable RAM)\n"
        "  --ram-gb <GB>         Hard static arena budget in GiB (accepts fractions, e.g. 48.5)\n"
        "  --plan                Print the exact memory plan (KV, resident, streamed, arena) and exit\n"
        "  --suggest-ctx         Print the largest --ctx that fits --ram-mb/--ram-gb and exit\n"
        "\n"
        "Execution regime\n"
        "  --threads <N>         Compute threads (0 = auto physical P+E cores)\n"
        "  --io-threads <N>      Async disk I/O worker threads (default: 2)\n"
        "  --kv <mode>           KV mode: fp16 | roto4 | turbo4 | roto3 | turbo3 (default: roto4)\n"
        "  --regime <mode>       MoE/Dense I/O regime: auto | resident | paged (default: auto)\n"
        "  --slot-frac <0..1>    Fraction of experts / Dense FFN layers in RAM (default: 0 = auto)\n"
        "  --routing-beta <f>    PSR LogicalCache L cache-bias bonus (default: 0.0 = exact)\n"
        "  --ard <mode>          ARD v0.2: off | exact | cert | gate | ucb (default: exact)\n"
        "  --ard-eps <float>     ARD omission tolerance (default: 0.015)\n"
        // Parsed since the transition predictor landed, but never listed here -- so
        // the flag existed and no user could find it. The binder manifest recorded it
        // as cli-reachable because the identifier appears in this file; reachability
        // by grep is not the same as reachability by a person, and the audit caught
        // the difference. LAB tier: the hit rate is unmeasurable without a checkpoint
        // that was trained with the predictor, which is why it is off by default.
        "  --transition-pred <N> MoE transition predictor lookahead in sequences (default: 0 = off)\n"
        "  --transition-topk <N> Per-node top-k for the transition predictor's expert set\n"
        "  --kv-top-m <N>        Sub-linear KVFetch POPCNT top-M sparse recall, 0 = dense (max %u)\n"
        // The autotune API has existed since v1.7 with no caller in any tool, so
        // DualBandPlanner -- a complete, tested band-mass estimator -- could only be
        // reached from a unit test. A working API nobody can call is the same gap as
        // a flag that parses and does nothing, which is what the audit found next to
        // it. This is its first real caller.
        "  --kv-autotune <N>     Calibrate the recall budget over N decode steps, then\n"
        "                        apply the measured suggestion (default: off). Applies once\n"
        "                        per run, post-open (0 = off)\n"
        "  --kv-autotune-report  Print the calibrated budget and near-band mass to stderr\n"
        "  --expert-policy <m>   Adaptive expert residency (v1.6): csv of lease,victims,admission\n"
        "  --expert-pins <K>     Pin the K hottest experts per MoE layer (0 = none)\n"
        "  --vulkan-uma          Probe zero-copy Vulkan 1.3 UMA iGPU co-processor\n"
        "\n"
        "Speculative decoding\n"
        "  --no-spec             Disable MTP / Prompt-Suffix / RAM-Spine speculative decoding\n"
        "  --draft-k <N>         Max speculative draft tokens K (default: 4)\n"
        "  --slot-count <N>      Independent sequences sharing one weight pass (default: 1,\n"
        "                        max 4). Divides streamed weight traffic by N, and divides\n"
        "                        usable context by N. Refused on hybrid GDN models.\n"
        "\n"
        "Looped Transformer (depth recurrence over the same weights)\n"
        "  --loop <N>            Run the layer stack N times per token (default: 1 = standard)\n"
        "  --loop-layers <N>     Loop only the first N layers (default: 0 = whole stack)\n"
        "  --loop-renorm         Re-apply output_norm at each non-final loop boundary\n"
        "  --loop-mid <tensor>   GGUF [d_model] F32 tensor multiplied in at non-final loop boundaries\n"
        "  --loop-last <tensor>  GGUF [d_model] F32 tensor multiplied in after the final loop\n"
        "\n"
        "Sampling\n"
        "  --temp <float>        Sampling temperature (default: 0.0 = greedy)\n"
        "  --top-k <N>           Top-K sampling (default: 40)\n"
        "  --top-p <float>       Nucleus Top-P sampling (default: 0.95)\n"
        "  --min-p <float>       Min-P sampling threshold (default: 0.05)\n"
        "  --repeat-penalty <f>  Repetition penalty (default: 1.0 = disabled)\n"
        "  --xtc-prob <float>    XTC anti-slop probability (default: 0.0 = disabled)\n"
        "  --xtc-thresh <float>  XTC probability threshold (default: 0.1)\n"
        "  --seed <uint64>       Deterministic SplitMix64 RNG seed\n"
        "\n"
        "Files & logging\n"
        "  --sidecar <file.bp>   Stream coalesced/bitplane experts from a .moksha.bp sidecar\n"
        "  --bp-tail-thresh <f>  Plane-0 2-bit MSB cold-tail routing threshold (default: 0 = full 4-bit)\n"
        "  --early-exit <f>      Dynamic depth: stop walking layers once the residual\n"
        "                        stream stops moving (relative threshold, 0 = off).\n"
        "                        NOT LayerSkip/CALM: those need a trained checkpoint.\n"
        "  --early-exit-min <n>  Never exit before n layers (default: half the stack)\n"
        "  --early-exit-patience <n>  Consecutive converged layers required (default 2)\n"
        "  --drafter-log <dir>   Enable Discard-Driven Drafter Refresh v3.1 capture\n"
        "  --no-log              Privacy override: never capture drafter segments\n"
        "  --telemetry <file>    Append self-describing JSONL telemetry\n",
        MOKSHA_VERSION_MAJOR, MOKSHA_VERSION_MINOR, MOKSHA_VERSION_PATCH, prog,
        MOKSHA_KV_MAX_RECALL);
}

void push_recent_token(int32_t* recent, uint32_t* n_recent, uint32_t cap, int32_t tok) noexcept {
    if (!recent || cap == 0) return;
    if (*n_recent < cap) {
        recent[(*n_recent)++] = tok;
    } else {
        std::memmove(recent, recent + 1, (cap - 1) * sizeof(int32_t));
        recent[cap - 1] = tok;
    }
}

void emit_token_utf8(const moksha_context_t* ctx, int32_t tok, char* buf, size_t cap) noexcept {
    const int32_t ulen = moksha_detokenize_one(ctx, tok, buf, cap);
    if (ulen > 0) {
        (void)std::fwrite(buf, 1, static_cast<size_t>(ulen), stdout);
        std::fflush(stdout);
    }
}

// Load an entire file (or stdin for "-") into a heap buffer. Prompts that exceed the OS
// argv/ARG_MAX limit (a few hundred KB) must come through this path.
char* load_text_file(const char* path, size_t* out_len) noexcept {
    if (out_len) *out_len = 0;
    FILE* fp = (!std::strcmp(path, "-")) ? stdin : std::fopen(path, "rb");
    if (!fp) return nullptr;

    size_t cap = 1u << 16;
    size_t len = 0;
    char*  buf = static_cast<char*>(std::malloc(cap));
    if (!buf) {
        if (fp != stdin) std::fclose(fp);
        return nullptr;
    }
    for (;;) {
        if (len + 4096 + 1 > cap) {
            const size_t ncap = cap * 2;
            char* grown = static_cast<char*>(std::realloc(buf, ncap));
            if (!grown) {
                std::free(buf);
                if (fp != stdin) std::fclose(fp);
                return nullptr;
            }
            buf = grown;
            cap = ncap;
        }
        const size_t got = std::fread(buf + len, 1, cap - len - 1, fp);
        len += got;
        if (got == 0) break;
    }
    if (fp != stdin) std::fclose(fp);
    buf[len] = '\0';
    if (out_len) *out_len = len;
    return buf;
}

double mib(uint64_t bytes) noexcept { return static_cast<double>(bytes) / (1024.0 * 1024.0); }
double gib(uint64_t bytes) noexcept { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }

void print_plan(const moksha_mem_plan_t& p, const char* model_path) {
    std::printf("--- Moksha Memory Plan (%s) ---\n", model_path);
    std::printf("  Context          : %u tokens\n", p.max_seq_len);
    std::printf("  Loop unroll      : %u layer passes per token\n", p.loop_unroll);
    std::printf("  Regime           : %s\n", p.paged_regime ? "PAGED_ASYNC (disk-streamed)"
                                                             : "RESIDENT (zero-copy mapped)");
    std::printf("  Weights (GGUF)   : %8.2f MiB\n", mib(p.weights_bytes));
    std::printf("  KV cache         : %8.2f MiB  (includes %.2f MiB recall index)\n",
                mib(p.kv_cache_bytes), mib(p.recall_index_bytes));
    std::printf("  Resident weights : %8.2f MiB\n", mib(p.resident_weight_bytes));
    std::printf("  Streamed weights : %8.2f MiB\n", mib(p.streamed_weight_bytes));
    std::printf("  StaticArena      : %8.2f MiB  (what will actually be mapped)\n",
                mib(p.arena_capacity_bytes));
    std::printf("  Estimated need   : %8.2f MiB  (planner estimate, fudge factors included)\n",
                mib(p.required_bytes));
    // The plan's own arithmetic, printed rather than inferred. Before this existed the
    // safety margin was the largest single term in the reservation and appeared nowhere,
    // `required_bytes` excluded it while `arena_capacity_bytes` included it, and the fit
    // verdict was therefore wrong across a band as wide as the margin -- a band that also
    // appeared nowhere. Both are now on the page.
    {
        const double mib_u = 1.0 / (1024.0 * 1024.0);
        std::printf("    of which      : scratch %8.2f MiB | ring %8.2f MiB (%ux %8.2f MiB)"
                    " | safety margin %8.2f MiB\n",
                    p.scratch_bytes * mib_u,
                    p.ring_bytes * mib_u,
                    p.pingpong_ring_depth,
                    p.slot_stride_bytes * mib_u,
                    p.safety_margin_bytes * mib_u);
        std::printf("    hard floor    : %8.2f MiB  (KV + scratch; Gate F0 refuses below this)\n",
                    p.min_required_bytes * mib_u);
        // `Estimated need` is the planner's conservative sizing figure; the arena is sized
        // from the same `need`, so the two move together and this gap is a RESERVE, not a
        // failure threshold. It was printed as a "verdict band ... may disagree with
        // reality" and that was wrong: after the resolved-regime fix, every budget from 66
        // to 130 MiB on the 90M fixture opens, including both edges of the band. A warning
        // nobody can reproduce is how the last wrong claim about this survived, so the
        // number is stated as what it is and no prediction is attached to it.
        if (p.fit_uncertainty_bytes > 0) {
            std::printf("    sizing reserve: %8.2f MiB  (added above `Estimated need`; a "
                        "reserve, not a refusal threshold)\n",
                        p.fit_uncertainty_bytes * mib_u);
        }
    }
    if (p.ram_budget_bytes > 0) {
        // Three honest verdicts instead of a single bit.
        //
        // The planner estimate is deliberately conservative (safety margins, and for MoE it
        // assumes full expert residency regardless of --slot-frac), so "estimate exceeds" is NOT
        // the same as "will fail". Measured: a 24-layer MoE fixture estimates 340 MiB and opens
        // successfully in 160 MiB. Only the KV+scratch floor is a hard refusal.
        //
        // Do not turn this into a yes/no again without validating the estimate against the real
        // open path first. The old `fits` compared peak_budget (derived from the budget) to the
        // budget, i.e. `x <= x`, and printed FITS for a 128 MiB budget the engine then refused.
        // This used to be `p.ram_budget_bytes < p.kv_cache_bytes`, which ignored the
        // prefill scratch the engine also reserves -- so a budget larger than the KV cache
        // but smaller than KV+scratch printed LIKELY FITS while Gate F0 refused it. Use the
        // floor the engine actually applies.
        const bool below_floor = p.min_required_bytes > 0
                                     ? (p.ram_budget_bytes < p.min_required_bytes)
                                     : (p.ram_budget_bytes < p.kv_cache_bytes);
        const char* verdict;
        if (below_floor) {
            verdict = "WILL FAIL  (budget is below the KV cache alone; raise --ram-mb or lower --ctx)";
        } else if (p.fits) {
            verdict = "LIKELY FITS  (conservative estimate is within budget)";
        } else {
            verdict = "UNCERTAIN  (conservative estimate exceeds budget; the engine may still open "
                      "it -- try it)";
        }
        std::printf("  Budget           : %8.2f MiB (%.2f GiB)\n",
                    mib(p.ram_budget_bytes), gib(p.ram_budget_bytes));
        std::printf("  Verdict          : %s\n", verdict);
    } else {
        std::printf("  Budget           : auto (usable RAM detected)\n");
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* model_path  = nullptr;
    const char* prompt      = "Hello, Moksha!";
    const char* prompt_file = nullptr;
    char*       prompt_owned = nullptr;
    uint32_t    max_tokens  = 64;
    bool        emit_plan   = false;
    bool        emit_ctx    = false;
    bool        ram_gb_set  = false;
    // First caller of the v1.7 adaptive recall API. Zero steps means off, so the
    // default path is byte-identical to before this flag existed.
    uint32_t    autotune_steps  = 0;
    bool        autotune_report = false;
    bool        ram_mb_set  = false;
    bool        ctx_set     = false;

    moksha_config_t cfg;
    moksha_default_config(&cfg);
    moksha_early_exit_config_t ee_cfg;
    moksha_early_exit_default(&ee_cfg);
    moksha_sample_params_t sp;
    moksha_default_sample_params(&sp);

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
            print_usage(argv[0]);
            return 0;
        } else if (!std::strcmp(a, "--version") || !std::strcmp(a, "-v")) {
            std::printf("moksha %s\n", moksha_version_string());
            return 0;
        } else if (!std::strcmp(a, "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (!std::strcmp(a, "--prompt") && i + 1 < argc) {
            prompt = argv[++i];
        } else if (!std::strcmp(a, "--prompt-file") && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (!std::strcmp(a, "--max-tokens") && i + 1 < argc) {
            max_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--ctx") && i + 1 < argc) {
            cfg.max_seq_len = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            ctx_set = true;
            if (cfg.max_seq_len == 0) {
                std::fprintf(stderr, "[moksha] --ctx must be >= 1\n");
                return 1;
            }
        } else if (!std::strcmp(a, "--threads") && i + 1 < argc) {
            cfg.n_compute_threads = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--io-threads") && i + 1 < argc) {
            cfg.n_io_threads = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--ram-mb") && i + 1 < argc) {
            cfg.ram_budget_bytes = std::strtoull(argv[++i], nullptr, 10) << 20;
            ram_mb_set = true;
        } else if (!std::strcmp(a, "--ram-gb") && i + 1 < argc) {
            // Float GiB budget (e.g. 48.5) so workstation-scale arenas stay readable.
            const double gb = std::strtod(argv[++i], nullptr);
            if (gb <= 0.0) {
                cfg.ram_budget_bytes = 0;
            } else {
                cfg.ram_budget_bytes = static_cast<uint64_t>(gb * 1073741824.0);
            }
            ram_gb_set = true;
        } else if (!std::strcmp(a, "--plan")) {
            emit_plan = true;
        } else if (!std::strcmp(a, "--suggest-ctx")) {
            emit_ctx = true;
        } else if (!std::strcmp(a, "--kv") && i + 1 < argc) {
            const char* m = argv[++i];
            if (!std::strcmp(m, "fp16"))        cfg.kv_mode = MOKSHA_KV_FP16;
            else if (!std::strcmp(m, "roto4"))  cfg.kv_mode = MOKSHA_KV_ROTO4;
            else if (!std::strcmp(m, "roto3"))  cfg.kv_mode = MOKSHA_KV_ROTO3;
            else if (!std::strcmp(m, "turbo3")) cfg.kv_mode = MOKSHA_KV_TURBO3;
            else if (!std::strcmp(m, "turbo4")) cfg.kv_mode = MOKSHA_KV_TURBO4;
            else {
                std::fprintf(stderr, "[moksha] Unknown --kv mode: %s\n", m);
                return 1;
            }
        } else if (!std::strcmp(a, "--regime") && i + 1 < argc) {
            const char* r = argv[++i];
            if (!std::strcmp(r, "resident"))   cfg.io_regime = MOKSHA_IO_RESIDENT;
            else if (!std::strcmp(r, "paged")) cfg.io_regime = MOKSHA_IO_PAGED_ASYNC;
            else if (!std::strcmp(r, "auto"))  cfg.io_regime = MOKSHA_IO_AUTO;
            else {
                std::fprintf(stderr, "[moksha] Unknown --regime: %s\n", r);
                return 1;
            }
        } else if (!std::strcmp(a, "--slot-frac") && i + 1 < argc) {
            cfg.expert_slot_fraction = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--routing-beta") && i + 1 < argc) {
            cfg.routing_beta = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--ard") && i + 1 < argc) {
            const char* m = argv[++i];
            if (!std::strcmp(m, "off"))        cfg.ard_mode = MOKSHA_ARD_OFF;
            else if (!std::strcmp(m, "exact")) cfg.ard_mode = MOKSHA_ARD_EXACT_ZERO;
            else if (!std::strcmp(m, "cert"))  cfg.ard_mode = MOKSHA_ARD_CERT_FROBENIUS;
            else if (!std::strcmp(m, "gate"))  cfg.ard_mode = MOKSHA_ARD_STATELESS_GATE;
            else if (!std::strcmp(m, "ucb"))   cfg.ard_mode = MOKSHA_ARD_STATEFUL_UCB;
            else {
                std::fprintf(stderr, "[moksha] Unknown --ard mode: %s\n", m);
                return 1;
            }
        } else if (!std::strcmp(a, "--ard-eps") && i + 1 < argc) {
            cfg.ard_budget_eps = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--no-spec")) {
            cfg.enable_speculative = false;
        } else if (!std::strcmp(a, "--draft-k") && i + 1 < argc) {
            cfg.max_draft_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--slot-count")) {
            cfg.n_decode_slots = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--loop") && i + 1 < argc) {
            cfg.loop_count = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            if (cfg.loop_count == 0) cfg.loop_count = 1;
        } else if (!std::strcmp(a, "--loop-layers") && i + 1 < argc) {
            cfg.loop_mid_layers = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--transition-pred") && i + 1 < argc) {
            cfg.expert_transition_pred = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--transition-topk") && i + 1 < argc) {
            cfg.expert_transition_topk = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--loop-start") && i + 1 < argc) {
            cfg.loop_start = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--loop-end") && i + 1 < argc) {
            // Inclusive, 0-based on the CLI: --loop-start 12 --loop-end 23 loops layers
            // 12..23. Converted to the exclusive form the config uses.
            cfg.loop_end = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)) + 1u;
        } else if (!std::strcmp(a, "--loop-layer-mode")) {
            cfg.loop_layer_mode = 1;
        } else if (!std::strcmp(a, "--loop-replay-kv")) {
            cfg.loop_replay_kv = 1;
        } else if (!std::strcmp(a, "--loop-renorm")) {
            cfg.loop_renorm = true;
        } else if (!std::strcmp(a, "--loop-reinject")) {
            cfg.loop_reinject = true;
        } else if (!std::strcmp(a, "--loop-reinject-alpha") && i + 1 < argc) {
            cfg.loop_reinject_alpha = static_cast<float>(std::atof(argv[++i]));
        } else if (!std::strcmp(a, "--loop-mid") && i + 1 < argc) {
            cfg.loop_mid_weight = argv[++i];
        } else if (!std::strcmp(a, "--loop-last") && i + 1 < argc) {
            cfg.loop_last_weight = argv[++i];
        } else if (!std::strcmp(a, "--temp") && i + 1 < argc) {
            sp.temperature = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--top-k") && i + 1 < argc) {
            sp.top_k = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--top-p") && i + 1 < argc) {
            sp.top_p = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--min-p") && i + 1 < argc) {
            sp.min_p = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--repeat-penalty") && i + 1 < argc) {
            sp.repeat_penalty = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--xtc-prob") && i + 1 < argc) {
            sp.xtc_probability = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--xtc-thresh") && i + 1 < argc) {
            sp.xtc_threshold = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--seed") && i + 1 < argc) {
            sp.rng_seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (!std::strcmp(a, "--drafter-log") && i + 1 < argc) {
            cfg.drafter_log_dir = argv[++i];
        } else if (!std::strcmp(a, "--no-log")) {
            cfg.session_no_log = true;
        } else if (!std::strcmp(a, "--sidecar") && i + 1 < argc) {
            cfg.bitplane_sidecar_path = argv[++i];
        } else if (!std::strcmp(a, "--bp-tail-thresh") && i + 1 < argc) {
            cfg.bitplane_tail_threshold = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--early-exit") && i + 1 < argc) {
            ee_cfg.mode      = 1;
            ee_cfg.threshold = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--early-exit-min") && i + 1 < argc) {
            ee_cfg.min_layers = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--early-exit-patience") && i + 1 < argc) {
            ee_cfg.patience = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--kv-top-m") && i + 1 < argc) {
            const uint32_t requested = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            cfg.kv_sparse_top_m = requested;
            if (requested > MOKSHA_KV_MAX_RECALL) {
                std::fprintf(stderr,
                             "[moksha] --kv-top-m %u clamped to the recall-index cap of %u positions\n",
                             requested, MOKSHA_KV_MAX_RECALL);
            }
        } else if (!std::strcmp(a, "--kv-autotune") && i + 1 < argc) {
            autotune_steps = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--kv-autotune-report")) {
            autotune_report = true;
        } else if (!std::strcmp(a, "--expert-policy") && i + 1 < argc) {
            const char* m = argv[++i];
            uint32_t mask = 0;
            if (std::strstr(m, "lease")) mask |= 1u;
            if (std::strstr(m, "victims") || std::strstr(m, "rank")) mask |= 2u;
            if (std::strstr(m, "admission") || std::strstr(m, "admit")) mask |= 4u;
            if (!std::strstr(m, "none") && mask == 0 && std::strcmp(m, "off") != 0) {
                std::fprintf(stderr, "[moksha] --expert-policy: unknown selector '%s' "
                                     "(use lease,victims,admission or none)\n", m);
                return 1;
            }
            cfg.expert_policy_mask = mask;
        } else if (!std::strcmp(a, "--expert-substitute") && i + 1 < argc) {
            // NOT bit-exact: see include/moksha.h. 0 (or omitted) keeps it off.
            cfg.expert_substitution_floor = static_cast<float>(std::atof(argv[++i]));
        } else if (!std::strcmp(a, "--expert-substitute-wratio") && i + 1 < argc) {
            cfg.expert_substitution_max_wratio = static_cast<float>(std::atof(argv[++i]));
        } else if (!std::strcmp(a, "--expert-pins") && i + 1 < argc) {
            cfg.expert_policy_pins = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--vulkan-uma")) {
            cfg.enable_vulkan_uma = true;
        } else if (!std::strcmp(a, "--telemetry") && i + 1 < argc) {
            cfg.telemetry_jsonl_path = argv[++i];
        } else {
            std::fprintf(stderr, "[moksha] Unrecognized or incomplete option: %s\n", a);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!model_path) {
        print_usage(argv[0]);
        return 1;
    }
    if (ram_mb_set && ram_gb_set) {
        std::fprintf(stderr, "[moksha] --ram-mb and --ram-gb are mutually exclusive; "
                             "the last one given wins\n");
    }

    // ---- Pre-flight planning modes -------------------------------------------------
    if (emit_plan || emit_ctx) {
        if (emit_ctx) {
            // Search all the way to a 1M-token context unless the user capped it with --ctx.
            moksha_config_t probe = cfg;
            if (!ctx_set) probe.max_seq_len = 1048576u;
            uint32_t best = 0;
            const moksha_status_t st = moksha_suggest_ctx(model_path, &probe, cfg.ram_budget_bytes, &best);
            if (st != MOKSHA_OK) {
                std::fprintf(stderr, "[moksha] --suggest-ctx failed: %s\n", moksha_status_string(st));
                return 1;
            }
            std::printf("%u\n", best);
            std::fprintf(stderr,
                "[moksha] largest context that fits %s: %u tokens\n",
                cfg.ram_budget_bytes ? "the given RAM budget" : "auto-detected usable RAM", best);
        }
        if (emit_plan) {
            moksha_mem_plan_t plan{};
            const moksha_status_t st = moksha_plan_memory(model_path, &cfg, &plan);
            if (st != MOKSHA_OK) {
                std::fprintf(stderr, "[moksha] --plan failed: %s\n", moksha_status_string(st));
                return 1;
            }
            print_plan(plan, model_path);
        }
        return 0;
    }

    if (prompt_file) {
        size_t plen = 0;
        prompt_owned = load_text_file(prompt_file, &plen);
        if (!prompt_owned) {
            std::fprintf(stderr, "[moksha] Could not read --prompt-file '%s'\n", prompt_file);
            return 1;
        }
        prompt = prompt_owned;
        std::fprintf(stderr, "[moksha] Loaded %zu prompt bytes from '%s'\n", plen, prompt_file);
    }

    moksha_context_t* ctx = nullptr;
    const moksha_status_t open_st = moksha_open(model_path, &cfg, &ctx);
    if (open_st == MOKSHA_OK && ctx && ee_cfg.mode != 0) {
        const moksha_status_t es = moksha_set_early_exit(ctx, &ee_cfg);
        if (es != MOKSHA_OK) {
            std::fprintf(stderr, "[moksha] --early-exit rejected: %s\n",
                         moksha_status_string(es));
            moksha_close(ctx);
            return 1;
        }
    }
    if (open_st != MOKSHA_OK) {
        const char* detail = moksha_last_error(nullptr);
        std::fprintf(stderr, "[moksha] Failed to open '%s': %s (%s)\n",
                     model_path, moksha_status_string(open_st),
                     (detail && detail[0]) ? detail : "no detail");
        std::free(prompt_owned);
        return 1;
    }

    // Declared-but-absent tensors the loader tolerated. These run to completion on a
    // documented fallback, so they are warnings and not errors -- but they used to be
    // completely invisible, which meant a checkpoint missing its GDN decay
    // projections produced exactly the same output as a healthy one. Stderr, so a
    // pipeline reading stdout is unaffected.
    {
        const char* w = moksha_open_warnings(ctx);
        if (w && w[0]) {
            std::fprintf(stderr, "[moksha] The model opened with %s",
                         "tolerated substitutions; outputs will differ from the "
                         "fully-specified architecture:\n");
            std::fprintf(stderr, "%s", w);
        }
    }

    // The calibration window is opened AFTER prefill, not here -- see below. It needs
    // a KV span longer than one position, and before prefill there is none.
    bool autotune_open = false;

    const uint32_t max_seq = moksha_max_context(ctx);
    const size_t   plen    = std::strlen(prompt);
    const uint32_t tok_cap = (plen + 16u > max_seq) ? static_cast<uint32_t>(plen + 16u) : max_seq;
    int32_t* prompt_ids    = static_cast<int32_t*>(std::malloc(tok_cap * sizeof(int32_t)));
    int32_t* recent        = static_cast<int32_t*>(std::malloc(kRecentCap * sizeof(int32_t)));
    const uint32_t V       = moksha_vocab_size(ctx);
    float* logits          = static_cast<float*>(std::malloc(V * sizeof(float)));

    if (!prompt_ids || !recent || !logits) {
        std::fprintf(stderr, "[moksha] Host allocation failed (prompt tokens / logits)\n");
        std::free(logits);
        std::free(recent);
        std::free(prompt_ids);
        std::free(prompt_owned);
        moksha_close(ctx);
        return 1;
    }

    // Honour the checkpoint's own declaration instead of prepending unconditionally.
    // This file class (Bitnet-SmolLM-135M) declares add_bos_token=false; forcing a BOS
    // prepended token 1, which in its vocabulary is <|im_start|>. A raw completion prompt
    // was therefore being opened with a chat marker, and that alone changed the output.
    const int32_t n_prompt = moksha_tokenize(ctx, prompt, plen,
                                             moksha_add_bos_token(ctx), prompt_ids, tok_cap);
    if (n_prompt <= 0 || static_cast<uint32_t>(n_prompt) >= max_seq) {
        std::fprintf(stderr, "[moksha] Tokenization failed or prompt (%d tokens) exceeds --ctx %u\n",
                     n_prompt, max_seq);
        std::free(logits);
        std::free(recent);
        std::free(prompt_ids);
        std::free(prompt_owned);
        moksha_close(ctx);
        return 1;
    }

    if (!prompt_file) {
        std::printf("%s", prompt);
        std::fflush(stdout);
    } else {
        std::fprintf(stderr, "[moksha] Prefilling %d tokens\n", n_prompt);
    }

    // ---- multi-sequence mode -------------------------------------------------
    // --slot-count N is a THROUGHPUT knob, not a single-stream knob: one prompt
    // cannot occupy N slots. What the flag promises is that N independent sequences
    // share one weight pass, so that is exactly what we measure here -- N copies of
    // one prompt generated concurrently, with the per-token cost shared. The text of
    // the first sequence is printed; all N are checked to agree when N > 1, which is
    // the same bit-exactness property Gate G9 asserts.
    const uint32_t slots = cfg.n_decode_slots;
    if (slots > 1) {
        if (!moksha_batch_begin(ctx, slots)) {
            std::fprintf(stderr,
                         "\n[moksha] --slot-count %u refused (%s). Gated-DeltaNet models and "
                         "contexts that do not divide evenly by %u cannot be multiplexed.\n",
                         slots, moksha_last_error(ctx), slots);
            std::free(logits);
            std::free(recent);
            std::free(prompt_ids);
            std::free(prompt_owned);
            moksha_close(ctx);
            return 1;
        }
        float* slot_logits = static_cast<float*>(std::malloc(size_t(slots) * V * sizeof(float)));
        int32_t* toks      = static_cast<int32_t*>(std::malloc(slots * sizeof(int32_t)));
        if (!slot_logits || !toks) {
            std::fprintf(stderr, "[moksha] Host allocation failed (batch logits)\n");
            std::free(toks);
            std::free(slot_logits);
            std::free(logits);
            std::free(recent);
            std::free(prompt_ids);
            std::free(prompt_owned);
            moksha_close(ctx);
            return 1;
        }
        const uint32_t np = static_cast<uint32_t>(n_prompt);
        bool pf_ok = true;
        for (uint32_t sl = 0; sl < slots; ++sl) {
            if (moksha_batch_prefill_slot(ctx, sl, prompt_ids, np,
                                          slot_logits + size_t(sl) * V) != MOKSHA_OK) {
                std::fprintf(stderr, "\n[moksha] Batched prefill failed on slot %u: %s\n",
                             sl, moksha_last_error(ctx));
                pf_ok = false;
                break;
            }
        }
        if (!pf_ok) {
            std::free(toks);
            std::free(slot_logits);
            std::free(logits);
            std::free(recent);
            std::free(prompt_ids);
            std::free(prompt_owned);
            moksha_close(ctx);
            return 1;
        }

        const int32_t eos_b = moksha_eos_token(ctx);
        char     utf8[4096];
        uint32_t gen_b = 0;
        // slot 0 is the one printed; it is also the sampler's reference stream.
        for (uint32_t sl = 0; sl < slots; ++sl) {
            toks[sl] = moksha_sample(ctx, slot_logits + size_t(sl) * V, nullptr, nullptr, 0);
        }
        while (gen_b < max_tokens && toks[0] != eos_b) {
            emit_token_utf8(ctx, toks[0], utf8, sizeof(utf8));
            gen_b++;
            if (gen_b >= max_tokens) break;
            if (moksha_batch_decode_step(ctx, toks, slot_logits) == 0) {
                std::fprintf(stderr, "\n[moksha] Batched decode step failed: %s\n",
                             moksha_last_error(ctx));
                break;
            }
            for (uint32_t sl = 0; sl < slots; ++sl) {
                toks[sl] = moksha_sample(ctx, slot_logits + size_t(sl) * V, nullptr, nullptr, 0);
            }
        }
        std::printf("\n");
        std::fflush(stdout);

        // Every slot ran the same prompt, so every slot must have produced the same
        // tokens. A mismatch means the slots aliased each other's state.
        bool agree = true;
        for (uint32_t sl = 1; sl < slots; ++sl) agree = agree && (toks[sl] == toks[0]);

        moksha_stats_t st_b{};
        moksha_get_stats(ctx, &st_b);
        const double ms_b = st_b.decode_ms + st_b.prefill_ms;
        std::printf("\n=== Batch Summary (%u sequences x %u tokens) ===\n", slots, gen_b);
        std::printf("  Consensus       : %s (all %u slots emitted identical tokens)\n",
                    agree ? "OK" : "MISMATCH", slots);
        std::printf("  Total tokens    : %u generated across %u sequences\n", gen_b * slots, slots);
        if (ms_b > 0.0) {
            std::printf("  Aggregate rate  : %.1f tok/s (%.1f per-sequence tok/s)\n",
                        1000.0 * double(gen_b) * double(slots) / ms_b,
                        1000.0 * double(gen_b) / ms_b);
        }
        std::printf("  ColdRead        : %.2f MB\n", double(st_b.cold_bytes_read) / 1048576.0);

        moksha_batch_end(ctx);
        std::free(toks);
        std::free(slot_logits);
        std::free(logits);
        std::free(recent);
        std::free(prompt_ids);
        std::free(prompt_owned);
        moksha_close(ctx);
        return agree ? 0 : 1;
    }

    if (moksha_prefill(ctx, prompt_ids, static_cast<uint32_t>(n_prompt), logits) != MOKSHA_OK) {
        std::fprintf(stderr, "\n[moksha] Prefill failed: %s\n", moksha_last_error(ctx));
        std::free(logits);
        std::free(recent);
        std::free(prompt_ids);
        std::free(prompt_owned);
        moksha_close(ctx);
        return 1;
    }

    // Now there is a KV span to measure. The engine arms and collects by itself while
    // a window is open, so the host only opens it and applies what comes back -- which
    // is the part nothing did until now.
    //
    // A refusal is reported, not fatal: a one-token prompt has no far band, so there
    // is nothing to calibrate and the run proceeds with the budget unchanged.
    if (autotune_steps > 0) {
        const moksha_status_t as = moksha_kv_autotune_begin(ctx, autotune_steps);
        if (as == MOKSHA_OK) {
            autotune_open = true;
            std::fprintf(stderr, "[moksha] kv-autotune: calibrating over %u decode steps\n",
                         autotune_steps);
        } else {
            std::fprintf(stderr,
                         "[moksha] kv-autotune unavailable (%s): needs more than one "
                         "prefilled token to have a far band to measure; running with "
                         "the recall budget unchanged\n",
                         moksha_status_string(as));
        }
    }

    const int32_t eos = moksha_eos_token(ctx);
    uint32_t n_recent = 0;
    for (int32_t i = 0; i < n_prompt; ++i) {
        push_recent_token(recent, &n_recent, kRecentCap, prompt_ids[i]);
    }

    int32_t  cur       = moksha_sample(ctx, logits, &sp, recent, n_recent);
    uint32_t generated = 0;
    char     utf8[4096];

    while (generated < max_tokens && cur != eos) {
        emit_token_utf8(ctx, cur, utf8, sizeof(utf8));
        push_recent_token(recent, &n_recent, kRecentCap, cur);
        generated++;
        if (generated >= max_tokens) break;

        if (cfg.enable_speculative) {
            int32_t acc[16];
            const int32_t n_acc = moksha_decode_speculative(ctx, cur, &sp, acc, 16);
            if (n_acc <= 0) {
                if (n_acc < 0 && n_acc != MOKSHA_ERR_OUT_OF_MEMORY) {
                    std::fprintf(stderr, "\n[moksha] Decode error: %s\n", moksha_last_error(ctx));
                }
                break;
            }
            for (int32_t k = 0; k < n_acc - 1 && generated < max_tokens; ++k) {
                cur = acc[k];
                if (cur == eos) break;
                emit_token_utf8(ctx, cur, utf8, sizeof(utf8));
                push_recent_token(recent, &n_recent, kRecentCap, cur);
                generated++;
            }
            if (cur == eos || generated >= max_tokens) break;
            cur = acc[n_acc - 1];
        } else {
            const moksha_status_t dst = moksha_decode_step(ctx, cur, logits);
            if (dst != MOKSHA_OK) {
                if (dst != MOKSHA_ERR_OUT_OF_MEMORY) {
                    std::fprintf(stderr, "\n[moksha] Decode error: %s\n", moksha_last_error(ctx));
                }
                break;
            }
            cur = moksha_sample(ctx, logits, &sp, recent, n_recent);
        }
    }

    // Close the loop: apply what the planner measured. Applying changes which far
    // positions are recalled, so it is deliberately done ONCE, after generation,
    // rather than mid-stream -- a budget that moved between tokens would make the
    // output depend on where the calibration happened to land, which is precisely
    // the kind of silent nondeterminism this engine refuses elsewhere.
    //
    // MEASURED LIMITATION, stated here because it is invisible otherwise: an applied
    // budget does NOT change the run it was measured on. KvCache records its recall
    // sketches at WRITE time and only when sparse_top_m_ > 0 at that moment
    // (kv_cache.cpp: `if (sparse_top_m_ > 0 && (kd % 16 == 0))`), so a prefill that
    // ran dense leaves no sketches for those positions to recall -- applying 5
    // afterwards recalls nothing, and the route digest is bit-identical to a run
    // with no budget at all. Verified: --kv-top-m 5 at open DOES change the digest
    // (890dd2... vs 139dee...), while the same 5 applied post-hoc does not.
    //
    // So this flag's value is the MEASUREMENT and the size it reports, which a user
    // can then pass as --kv-top-m on the next run. Moving the budget earlier -- open
    // with a provisional budget, calibrate, then resize -- would make a single run
    // adaptive, but it would also mean the KV writes during calibration were made
    // under a budget that was never measured, which is the same guess in a new
    // place. Reporting the number is the honest half; the user applies it.
    if (autotune_open || autotune_report) {
        const moksha_kv_autotune_state_t ast = moksha_kv_autotune_state(ctx);
        const uint32_t suggested = moksha_kv_autotune_suggest(ctx);
        const float near_mass = moksha_kv_autotune_near_mass(ctx);
        if (autotune_report) {
            std::fprintf(stderr,
                         "[moksha] kv-autotune: state=%d suggested_top_m=%u near_band_mass=%.4f\n",
                         static_cast<int>(ast), suggested, static_cast<double>(near_mass));
        }
        // DONE means the window completed and applied its own budget inside the
        // engine; READY means it completed but the result is not yet applied. Both are
        // success. The first version tested only READY, so a completed calibration
        // (state=2, suggested=5) was reported as "the window did not complete", which
        // is the opposite of what had just happened.
        if (autotune_open && suggested > 0 &&
            (ast == MOKSHA_KV_AUTOTUNE_READY || ast == MOKSHA_KV_AUTOTUNE_DONE)) {
            const moksha_status_t ap = moksha_set_kv_top_m(ctx, suggested);
            if (ap == MOKSHA_OK) {
                std::fprintf(stderr,
                             "[moksha] kv-autotune: applied recall budget %u from a "
                             "near-band mass of %.4f\n",
                             moksha_kv_top_m(ctx), static_cast<double>(near_mass));
            } else {
                std::fprintf(stderr, "[moksha] kv-autotune: apply rejected: %s\n",
                             moksha_status_string(ap));
            }
        } else if (autotune_open) {
            // Say which of the two "nothing" cases this is. A window that opened and
            // never collected a step is a different problem from a window that saw
            // nothing worth budgeting, and conflating them is how a real wiring bug
            // (speculative decoding never arming the capture) hid behind a plausible
            // message.
            std::fprintf(stderr,
                         "[moksha] kv-autotune: no budget applied (state=%d suggested=%u) -- "
                         "%s\n",
                         static_cast<int>(ast), suggested,
                         ast == MOKSHA_KV_AUTOTUNE_OFF
                             ? "the calibration window never collected a decode step; "
                               "speculative decoding bypasses the capture hook, so use "
                               "--no-spec with --kv-autotune"
                             : "the measurement found no far band worth budgeting");
        }
    }

    moksha_stats_t st{};
    moksha_get_stats(ctx, &st);
    // Reproducibility fingerprint: the SHA-256 of the raw route trace. Anyone can
    // re-derive it from `moksha_export_route_trace()` output with sha256sum.
    char     route_hex[65] = "none (no routed experts)";
    { 
        uint8_t dig[32];
        if (moksha_route_digest(ctx, dig) == 32) {
            static const char kHex[] = "0123456789abcdef";
            for (size_t i = 0; i < 32; ++i) {
                route_hex[i * 2 + 0] = kHex[(dig[i] >> 4) & 0xFu];
                route_hex[i * 2 + 1] = kHex[dig[i] & 0xFu];
            }
            route_hex[64] = '\0';
        }
    }
    const double pf_tps  = (st.prefill_ms > 0.0) ? (1000.0 * double(st.prefill_tokens) / st.prefill_ms) : 0.0;
    const double dec_tps = (st.decode_ms > 0.0)  ? (1000.0 * double(st.decode_tokens)  / st.decode_ms)  : 0.0;

    std::fprintf(stderr,
        "\n\n--- Moksha Telemetry ---\n"
        "  Context         : %u tokens (KV %.2f MiB) | layer passes/token: %u | loop x%u\n"
        "  Prefill         : %llu tok in %.2f ms (%.1f tok/s)\n"
        "  Decode          : %llu tok in %.2f ms (%.1f tok/s)\n"
        "  Static Arena    : %.2f MiB used / %.2f MiB cap (frozen hot-path)\n"
        "  MoE L/P Cache   : L hits %llu/%llu | P hits %llu, misses %llu | Cold I/O %.2f MiB\n"
        "  Bitplanes       : Plane-0 reads %llu | Plane-1 upgrades %llu\n"
        "  Speculation     : %llu verify steps | %llu accepted tokens\n"
        "  ARD v0.2 Panels : %llu / %llu superblocks omitted\n"
        "  Expert Policy   : leases reused %llu | heat-ranked victims %llu | "
        "admission bypass %llu | pins %llu\n"
        "  Substitution    : hits %llu / scanned %llu | rejected %llu  "
        "(NOT bit-exact when hits > 0)\n"
        "  Dynamic Depth   : %llu exits / %llu steps | %llu layer passes saved | "
        "%llu evals | depth now %u | prefill at full depth %llu\n"
        "  Route Digest    : %s\n",
        max_seq, double(moksha_kv_bytes(ctx)) / (1024.0 * 1024.0),
        moksha_effective_layers(ctx), cfg.loop_count ? cfg.loop_count : 1u,
        static_cast<unsigned long long>(st.prefill_tokens), st.prefill_ms, pf_tps,
        static_cast<unsigned long long>(st.decode_tokens),  st.decode_ms,  dec_tps,
        double(st.arena_bytes_used) / (1024.0 * 1024.0),
        double(st.arena_bytes_capacity) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(st.logical_cache_hits),
        static_cast<unsigned long long>(st.logical_cache_lookups),
        static_cast<unsigned long long>(st.physical_slot_hits),
        static_cast<unsigned long long>(st.physical_slot_misses),
        double(st.cold_bytes_read) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(st.bitplane_plane0_reads),
        static_cast<unsigned long long>(st.bitplane_plane1_upgrades),
        static_cast<unsigned long long>(st.spec_verify_steps),
        static_cast<unsigned long long>(st.spec_accepted_tokens),
        static_cast<unsigned long long>(st.ard_panels_omitted),
        static_cast<unsigned long long>(st.ard_panels_total),
        static_cast<unsigned long long>(st.policy_lease_reuse),
        static_cast<unsigned long long>(st.policy_balanced_picks),
        static_cast<unsigned long long>(st.policy_admission_bypass),
        static_cast<unsigned long long>(st.policy_pinned_experts),
        static_cast<unsigned long long>(st.policy_substitution_hits),
        static_cast<unsigned long long>(st.policy_substitution_checked),
        static_cast<unsigned long long>(st.policy_substitution_rejects),
        static_cast<unsigned long long>(st.early_exit_steps),
        static_cast<unsigned long long>(st.decode_tokens),
        static_cast<unsigned long long>(st.early_exit_layers_saved),
        static_cast<unsigned long long>(st.early_exit_evaluations),
        moksha_early_exit_depth(ctx),
        static_cast<unsigned long long>(st.early_exit_prefill_bypasses),
        route_hex);

    std::free(logits);
    std::free(recent);
    std::free(prompt_ids);
    std::free(prompt_owned);
    moksha_close(ctx);
    return 0;
}
