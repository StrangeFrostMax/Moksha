// ============================================================================
// moksha-ee-probe -- measure what dynamic depth actually costs
//
// WHAT THIS IS FOR
//
// LayerSkip and CALM report large wins because the model was TRAINED for shallow
// exit: intermediate layers are optimised to be independently predictive and the
// early-exit heads are trained to read them. This engine runs stock GGUF
// checkpoints, which have neither. So the only honest question is not "does it
// save time" but "how much does it change the answer, and does it save time".
//
// Both halves are measured here, and the comparison is made in LOGITS, not token
// streams. Two runs can emit the same token ids while their distributions differ
// substantially, and a token-stream comparison cannot see that; conversely a
// single argmax flip changes every later token and makes the streams look wildly
// different when the per-step distribution barely moved. Logits are the readout.
//
// Report per step:
//   * max |dlogit|        -- worst absolute change anywhere in the vocab
//   * cosine similarity   -- direction agreement of the whole distribution
//   * top-1 agreement     -- does the greedy choice survive
// and in aggregate:
//   * layers run / token  -- from moksha_early_exit_depth(), the layers that
//                            actually changed the residual, not the config's
//   * layer passes        -- full layer passes executed, counted in the loop
//   * decode tok/s        -- the wall-clock answer, which decides whether any of
//                            this is a speed optimisation at all
//
// Usage:
//   moksha-ee-probe --model M [--steps N] [--prompt-file F]
//                   [--threshold T]... [--kv fp16|roto4|roto3]
// ============================================================================
#include "include/moksha.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct RunResult {
    std::vector<std::vector<float>> logits;   // per step
    std::vector<int32_t>            argmax;   // per step
    moksha_stats_t                  stats{};
    std::vector<uint32_t>           depth;    // per step
    double                          decode_ms = 0.0;
    uint64_t                        decode_tokens = 0;
};

bool open_model(const char* path, const char* kv, uint32_t ctx, moksha_context_t** out) {
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.ram_budget_bytes = 0;             // auto
    if (ctx) cfg.max_seq_len = ctx;
    if (std::strcmp(kv, "roto4") == 0) cfg.kv_mode = MOKSHA_KV_ROTO4;
    if (std::strcmp(kv, "roto3") == 0) cfg.kv_mode = MOKSHA_KV_ROTO3;
    return moksha_open(path, &cfg, out) == MOKSHA_OK && *out != nullptr;
}

// Greedy decode driven by the *reference* run's argmax, so both runs see exactly
// the same token sequence. Letting each run pick its own next token would make
// step k's logits incomparable the moment step k-1 disagreed, and the divergence
// would swamp the per-step measurement this tool exists to make.
bool run(const char* model, const char* kv, const std::vector<int32_t>& prompt,
         const std::vector<int32_t>& feed, bool enable, float threshold, uint32_t patience,
         uint32_t ctx_len, RunResult* out) {
    moksha_context_t* ctx = nullptr;
    if (!open_model(model, kv, ctx_len, &ctx)) return false;

    if (enable) {
        moksha_early_exit_config_t ee;
        moksha_early_exit_default(&ee);
        ee.mode      = 1;
        ee.threshold = threshold;
        ee.patience  = patience;
        if (moksha_set_early_exit(ctx, &ee) != MOKSHA_OK) {
            moksha_close(ctx);
            return false;
        }
    }

    if (moksha_prefill(ctx, prompt.data(), (uint32_t)prompt.size(), nullptr) != MOKSHA_OK) {
        moksha_close(ctx);
        return false;
    }

    const size_t vocab = (size_t)moksha_vocab_size(ctx);
    for (size_t i = 0; i < feed.size(); ++i) {
        std::vector<float> lg(vocab, 0.0f);
        if (moksha_decode_step(ctx, feed[i], lg.data()) != MOKSHA_OK) {
            // Context is full (or the step failed for another reason). Stop here rather
            // than failing the whole comparison: the runs that matter are the ones that
            // completed, and the caller compares only the common prefix. A hard failure
            // would make "steps too large for --ctx" look like a broken engine.
            const char* why = moksha_last_error(ctx);
            std::fprintf(stderr, "[ee-probe] step %zu stopped: %s (%s)\n", i,
                         moksha_status_string(MOKSHA_ERR_OUT_OF_MEMORY), why ? why : "");
            break;
        }
        out->logits.push_back(std::move(lg));
        out->depth.push_back(moksha_early_exit_depth(ctx));
    }
    if (out->logits.empty()) {
        moksha_close(ctx);
        return false;
    }
    moksha_get_stats(ctx, &out->stats);
    out->decode_ms     = out->stats.decode_ms;
    out->decode_tokens = out->stats.decode_tokens;
    moksha_close(ctx);
    return true;
}

int argmax_of(const std::vector<float>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[(size_t)best]) best = (int)i;
    }
    return best;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

}  // namespace

int main(int argc, char** argv) {
    const char*  model   = nullptr;
    const char*  kv      = "fp16";
    const char*  pf      = nullptr;
    uint32_t     steps   = 64;
    uint32_t     ctx_len = 0;
    uint32_t     patience = 2;
    std::vector<float> thresholds;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (!std::strcmp(a, "--model"))       model = next("--model");
        else if (!std::strcmp(a, "--kv"))     kv = next("--kv");
        else if (!std::strcmp(a, "--prompt-file")) pf = next("--prompt-file");
        else if (!std::strcmp(a, "--steps"))  steps = (uint32_t)std::strtoul(next("--steps"), nullptr, 10);
        else if (!std::strcmp(a, "--ctx"))    ctx_len = (uint32_t)std::strtoul(next("--ctx"), nullptr, 10);
        else if (!std::strcmp(a, "--patience")) patience = (uint32_t)std::strtoul(next("--patience"), nullptr, 10);
        else if (!std::strcmp(a, "--threshold")) thresholds.push_back((float)std::atof(next("--threshold")));
        else {
            std::fprintf(stderr, "unknown arg: %s\n", a);
            return 2;
        }
    }
    if (!model) {
        std::fprintf(stderr, "usage: %s --model M [--steps N] [--threshold T]...\n", argv[0]);
        return 2;
    }
    if (thresholds.empty()) thresholds = {0.02f, 0.05f, 0.1f, 0.2f, 0.5f};

    // A fixed, deterministic prompt. If a file is given every byte becomes a
    // token id mod vocab so the tool works on any tokenizer.
    std::vector<int32_t> prompt;
    if (pf) {
        std::FILE* f = std::fopen(pf, "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", pf); return 2; }
        int c;
        while ((c = std::fgetc(f)) != EOF) prompt.push_back((int32_t)c % 97 + 1);
        std::fclose(f);
    } else {
        for (int32_t i = 0; i < 48; ++i) prompt.push_back((i * 37 + 11) % 512 + 1);
    }

    // Reference: full depth. Its argmax sequence is the token feed for everyone.
    RunResult ref;
    if (!run(model, kv, prompt, std::vector<int32_t>(steps, 1), false, 0.0f, patience, ctx_len, &ref)) {
        // The feed must be known before the run, so start from token 1 and let the
        // reference tell us what it really was -- then re-run with that exact feed.
        std::fprintf(stderr, "reference run failed\n");
        return 1;
    }
    std::vector<int32_t> feed;
    for (size_t i = 0; i < ref.logits.size(); ++i) feed.push_back(ref.argmax.empty()
                                                                     ? 1
                                                                     : argmax_of(ref.logits[i]));
    // Re-run the reference so both it and the candidates consume the same feed.
    ref = RunResult{};
    if (!run(model, kv, prompt, feed, false, 0.0f, patience, ctx_len, &ref)) {
        std::fprintf(stderr, "reference re-run failed\n");
        return 1;
    }
    for (size_t i = 0; i < ref.logits.size(); ++i) ref.argmax.push_back(argmax_of(ref.logits[i]));

    const double ref_tps = (ref.decode_ms > 0.0)
                               ? 1000.0 * (double)ref.decode_tokens / ref.decode_ms
                               : 0.0;
    const uint32_t n_layers = (uint32_t)ref.logits.size() ? 0u : 0u;
    (void)n_layers;

    std::printf("model=%s kv=%s steps=%zu patience=%u\n", model, kv, feed.size(), patience);
    std::printf("\n== reference (full depth) ==\n");
    std::printf("  decode %.1f ms / %llu tok = %.2f tok/s | layer passes %llu\n",
                ref.decode_ms, (unsigned long long)ref.decode_tokens, ref_tps,
                (unsigned long long)ref.stats.layer_passes_executed);

    // cos_mean next to cos_min: the pair distinguishes "a few steps went bad" from
    // "every step degraded a little", which a single number cannot show.
    std::printf("\n%-7s %10s %10s %10s %8s %8s %10s %10s %9s\n",
                "thr", "exits", "mean|dL|", "max|dL|", "cos_min", "cos_mean",
                "top1_agr", "depth/tok", "tok/s");
    std::printf("%s\n", std::string(93, '-').c_str());

    for (float t : thresholds) {
        RunResult r;
        if (!run(model, kv, prompt, feed, true, t, patience, ctx_len, &r)) {
            std::fprintf(stderr, "run at threshold %g failed\n", (double)t);
            continue;
        }
        double sum_max = 0.0, worst = 0.0, cos_min = 1.0, cos_sum = 0.0;
        uint32_t top1_hits = 0;
        uint64_t depth_sum = 0;
        const size_t n = std::min(ref.logits.size(), r.logits.size());
        for (size_t i = 0; i < n; ++i) {
            double mx = 0.0;
            for (size_t v = 0; v < ref.logits[i].size(); ++v) {
                const double d = std::fabs((double)ref.logits[i][v] - (double)r.logits[i][v]);
                if (d > mx) mx = d;
            }
            const double cs = cosine(ref.logits[i], r.logits[i]);
            sum_max += mx;
            if (mx > worst) worst = mx;
            if (cs < cos_min) cos_min = cs;
            cos_sum += cs;
            if (i < r.depth.size()) depth_sum += r.depth[i];
            if (i < r.logits.size() && argmax_of(r.logits[i]) == argmax_of(ref.logits[i])) top1_hits++;
        }
        const double tps = (r.decode_ms > 0.0)
                               ? 1000.0 * (double)r.decode_tokens / r.decode_ms
                               : 0.0;
        std::printf("%-7.3g %10llu %10.4f %10.4f %8.5f %8.5f %9.1f%% %10.2f %9.2f\n",
                    (double)t,
                    (unsigned long long)r.stats.early_exit_steps,
                    n ? sum_max / (double)n : 0.0, worst, cos_min,
                    n ? cos_sum / (double)n : 0.0,
                    n ? 100.0 * (double)top1_hits / (double)n : 0.0,
                    n ? (double)depth_sum / (double)n : 0.0, tps);
        std::printf("        layer passes %llu (%.1f%% of full) | saved %llu\n",
                    (unsigned long long)r.stats.layer_passes_executed,
                    ref.stats.layer_passes_executed
                        ? 100.0 * (double)r.stats.layer_passes_executed /
                              (double)ref.stats.layer_passes_executed
                        : 0.0,
                    (unsigned long long)r.stats.early_exit_layers_saved);
    }
    return 0;
}
