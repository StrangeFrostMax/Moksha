// ============================================================================
// moksha-ppl-trace -- what --compare aggregates away
//
// WHY THIS EXISTS
//
// --compare reports perplexity, top-1 accuracy and a delta against a reference.
// Those are the right numbers to track and the wrong numbers to debug with. When a
// 2-2B ternary checkpoint reported perplexity 155 -- far worse than its compression
// should cost -- the aggregate could not say whether the model was poor, whether
// the corpus did not suit it, or whether the loader had quietly misread a tensor.
//
// A single number cannot distinguish those. The per-position distribution can: the
// rank of the true token among the model's predictions, the probability mass it
// assigned it, and the margin between the top two candidates. A broken forward pass
// looks nothing like a weak model. A broken pass produces near-uniform logits, so
// the true token lands at rank ~V/2 and every margin is ~0. A weak-but-working model
// produces confident, wrong predictions: large margins, consistent vocabulary,
// plausible-looking text that simply is not the right text.
//
// THE CONTROL
//
// Run it on a random-weight fixture first. That is the only way to know the tracer
// itself reports what it claims: random weights must give rank ~V/2 and near-zero
// margins. Without that control, "rank 40 out of 150k" and "rank 75,000 out of 150k"
// are both just numbers.
//
// NOT WIRED INTO ANY GATE. It is a diagnostic. It asserts nothing and its output is
// for a human deciding what to measure next.
// ============================================================================

#include "include/moksha.h"
#include "src/tokenizer/eval_corpus.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

struct Config {
    const char* model   = nullptr;
    uint32_t    tokens  = 64;
    uint32_t    prompts = 1;
    uint32_t    every   = 1;      // print every Nth scored position
    uint32_t    topk    = 5;
    bool        quiet   = false;  // summary only
};

void usage() {
    std::fprintf(stderr,
        "usage: moksha-ppl-trace <model.gguf> [options]\n\n"
        "  --tokens N    tokens per prompt (default 64)\n"
        "  --prompts N   prompts from the eval corpus (default 1)\n"
        "  --every N     print every Nth scored position (default 1)\n"
        "  --topk N      predictions to show per position (default 5)\n"
        "  --summary     summary only, no per-position lines\n\n"
        "Prints, per scored position: the true token, its rank among all vocabulary\n"
        "entries, the top1-top2 margin, and the top-k predictions with their\n"
        "log-probability deficits. Random weights must produce rank ~ vocab/2 and\n"
        "near-zero margins; that is the control that validates the tracer.\n");
}

// Render a token for display without letting control characters wreck the table.
//
// RETURNS A FIXED BUFFER, NOT A std::string, and the reason is worth recording.
// Building an std::string from the detokenizer's output trips GCC 12's
// -Werror=restrict inside char_traits::copy: the warning is a libstdc++ false
// positive, but it survived clamping the length, avoiding the const-char* overloads,
// and re-deriving the count with strnlen. Rather than disable a warning class for the
// whole file, this returns a plain char array -- which is all a display helper needs.
// No libstdc++ string machinery, no warning, and the bound is visible in the type.
struct Shown {
    char   b[40];
    size_t n;
    const char* c_str() const { return b; }
};

Shown show(const moksha_context_t* ctx, int32_t id, size_t max_len = 14) {
    Shown out{};
    char raw_buf[128];
    const int raw = moksha_detokenize_one(ctx, id, raw_buf, sizeof(raw_buf));

    size_t len = 0;
    if (raw > 0) {
        // Bound the copy by the destination, not by a length the compiler cannot see
        // across the library boundary.
        len = static_cast<size_t>(raw);
        if (len >= sizeof(raw_buf)) len = sizeof(raw_buf) - 1;
        if (len > max_len) len = max_len;
        for (size_t i = 0; i < len; ++i) {
            const unsigned char u = static_cast<unsigned char>(raw_buf[i]);
            out.b[i] = (u < 0x20 || u == 0x7F) ? '.' : raw_buf[i];
        }
        out.n = len;
        if (static_cast<size_t>(raw) > max_len) {
            if (out.n + 1 < sizeof(out.b)) out.b[out.n++] = '~';
        }
    } else {
        const int w = std::snprintf(out.b, sizeof(out.b), "<%d>", id);
        out.n = (w > 0 && static_cast<size_t>(w) < sizeof(out.b)) ? static_cast<size_t>(w) : 0;
    }
    out.b[out.n < sizeof(out.b) ? out.n : sizeof(out.b) - 1] = '\0';
    return out;
}

} // namespace

int main(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if      (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) { usage(); return 0; }
        else if (!std::strcmp(a, "--tokens")  && i + 1 < argc) cfg.tokens  = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(a, "--prompts") && i + 1 < argc) cfg.prompts = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(a, "--every")   && i + 1 < argc) cfg.every   = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(a, "--topk")    && i + 1 < argc) cfg.topk    = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(a, "--summary")) cfg.quiet = true;
        else if (a[0] != '-') cfg.model = a;
        else { std::fprintf(stderr, "unknown option: %s\n", a); usage(); return 2; }
    }
    if (!cfg.model) { usage(); return 2; }
    if (cfg.every == 0) cfg.every = 1;
    if (cfg.prompts == 0) cfg.prompts = 1;

    moksha_config_t c;
    moksha_default_config(&c);
    // The same regime --compare scores in. A trace taken under a different scheduler
    // would describe a different measurement.
    c.enable_speculative = false;
    c.n_decode_slots     = 1;

    moksha_context_t* ctx = nullptr;
    std::printf("opening %s ...\n", cfg.model);
    std::fflush(stdout);
    if (moksha_open(cfg.model, &c, &ctx) != MOKSHA_OK) {
        std::fprintf(stderr, "cannot open '%s': %s\n", cfg.model,
                     ctx ? moksha_last_error(ctx) : "open failed");
        return 1;
    }

    const uint32_t V    = moksha_vocab_size(ctx);
    const uint32_t maxc = moksha_max_context(ctx);
    std::printf("model   : %s\n", cfg.model);
    std::printf("vocab   : %u   max context: %u\n", V, maxc);
    std::printf("protocol: %u prompts x %u tokens, the eval corpus --compare scores\n\n",
                cfg.prompts, cfg.tokens);

    std::vector<float>   logits(V);
    std::vector<int32_t> ids(maxc);
    std::vector<int32_t> order(V);

    // Aggregate over every scored position, printed at the end. These are the
    // headline facts a single perplexity number hides.
    uint64_t n_positions = 0;
    uint64_t rank_hist[6] = {0, 0, 0, 0, 0, 0};   // rank 0, <5, <10, <100, <1000, rest
    double   margin_sum = 0.0, margin_min = 1e9, margin_max = 0.0;
    double   top1_prob_sum = 0.0;
    std::vector<int32_t> last_top1;
    std::vector<uint32_t> top1_counts(1024, 0);   // hash-free: id mod 1024
    double   true_prob_sum = 0.0;
    double   rank_sum = 0.0;

    for (uint32_t p = 0; p < cfg.prompts; ++p) {
        std::string text;
        const uint32_t want = (cfg.tokens + 2 < maxc) ? cfg.tokens + 2 : maxc;
        moksha::eval_prompt_text(p, want, &text);
        int32_t n = moksha_tokenize(ctx, text.c_str(), text.size(), true,
                                    ids.data(), static_cast<uint32_t>(ids.size()));
        if (n < 2) {
            // Say WHICH failure this is. A bare "skipped" is indistinguishable from a
            // tokenizer error, and if every prompt skips the tool exits 1 having
            // printed nothing that explains why.
            std::printf("prompt %u tokenised to %d ids (error=%s), skipped\n", p, n,
                        n < 0 ? moksha_last_error(ctx) : "none");
            continue;
        }
        if (static_cast<uint32_t>(n) > want) n = static_cast<int32_t>(want);

        std::printf("=== prompt %u: %d tokens ===\n", p, n);

        moksha_reset_kv(ctx);
        if (moksha_prefill(ctx, ids.data(), 1, logits.data()) != MOKSHA_OK) {
            std::fprintf(stderr, "prefill failed: %s\n", moksha_last_error(ctx));
            return 1;
        }

        for (int32_t q = 1; q < n; ++q) {
            const int32_t target = ids[q];

            // log-sum-exp over the full vocabulary, so a "probability" here means the
            // same thing it means in the perplexity calculation.
            float maxv = logits[0];
            for (uint32_t i = 1; i < V; ++i) if (logits[i] > maxv) maxv = logits[i];
            double sum = 0.0;
            for (uint32_t i = 0; i < V; ++i) sum += std::exp((double)logits[i] - (double)maxv);
            const double logZ = std::log(sum) + (double)maxv;
            const double true_lp = (double)logits[target] - logZ;
            const double top1_lp = (double)maxv - logZ;

            // Rank of the true token: how many entries beat it.
            uint32_t rank = 0;
            for (uint32_t i = 0; i < V; ++i) if (logits[i] > logits[target]) ++rank;

            std::iota(order.begin(), order.end(), 0);
            const uint32_t k = (cfg.topk < V) ? cfg.topk : V;
            std::partial_sort(order.begin(), order.begin() + k, order.end(),
                              [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
            const double margin = (double)logits[order[0]] - (double)logits[order[1]];

            ++n_positions;
            rank_sum += (double)rank;
            if      (rank == 0) ++rank_hist[0];
            else if (rank < 5)  ++rank_hist[1];
            else if (rank < 10) ++rank_hist[2];
            else if (rank < 100)++rank_hist[3];
            else if (rank < 1000)++rank_hist[4];
            else                ++rank_hist[5];
            margin_sum += margin;
            if (margin < margin_min) margin_min = margin;
            if (margin > margin_max) margin_max = margin;
            top1_prob_sum += std::exp(top1_lp);
            true_prob_sum += std::exp(true_lp);
            ++top1_counts[static_cast<uint32_t>(order[0]) % top1_counts.size()];
            last_top1.push_back(order[0]);

            if (!cfg.quiet && ((q - 1) % cfg.every) == 0) {
                std::printf("  q=%-4d true=#%-7d[%s] rank=%-7u p=%.2e margin=%.3f |",
                            q, target, show(ctx, target).c_str(), rank,
                            std::exp(true_lp), margin);
                for (uint32_t j = 0; j < k; ++j) {
                    const int32_t id = order[j];
                    std::printf(" %d:(%+.2f)%s", id,
                                (double)logits[id] - (double)maxv,
                                show(ctx, id).c_str());
                }
                std::printf("\n");
            }

            // Keep KV and logits in step: the logits above describe position q, so
            // feeding ids[q] moves to position q+1.
            if (q + 1 < n) {
                if (moksha_decode_step(ctx, ids[q], logits.data()) != MOKSHA_OK) {
                    std::fprintf(stderr, "decode failed at %d: %s\n", q, moksha_last_error(ctx));
                    return 1;
                }
            }
        }
        std::printf("\n");
    }

    if (n_positions == 0) {
        std::printf("no positions were scored -- every prompt was skipped before scoring;\n"
                    "see the per-prompt 'tokenised to N ids' lines above for the reason\n");
        moksha_close(ctx);
        return 1;
    }

    // How concentrated the top-1 choice is. A working model on prose repeats common
    // tokens; a broken one either repeats one token forever (max bucket >> mean) or
    // scatters uniformly across the vocabulary (all buckets near mean).
    uint32_t max_bucket = 0;
    for (uint32_t c : top1_counts) if (c > max_bucket) max_bucket = c;

    std::printf("--- summary over %llu scored positions ---\n",
                (unsigned long long)n_positions);
    std::printf("  true-token rank: #1 %llu | <5 %llu | <10 %llu | <100 %llu | <1000 %llu | else %llu\n",
                (unsigned long long)rank_hist[0], (unsigned long long)rank_hist[1],
                (unsigned long long)rank_hist[2], (unsigned long long)rank_hist[3],
                (unsigned long long)rank_hist[4], (unsigned long long)rank_hist[5]);
    const double mean_rank = rank_sum / (double)n_positions;
    std::printf("  mean rank of the true token: %.1f of %u  (%.4f of the vocabulary;\n"
                "    uniform guessing would give %.1f, i.e. 0.5 of the vocabulary)\n",
                mean_rank, V, mean_rank / (double)V, (double)V / 2.0);
    std::printf("  top1-top2 margin: mean %.3f  min %.3f  max %.3f\n",
                margin_sum / (double)n_positions, margin_min, margin_max);
    std::printf("  probability on the top-1 token: mean %.4f\n",
                top1_prob_sum / (double)n_positions);
    std::printf("  probability on the TRUE token:  mean %.4f\n",
                true_prob_sum / (double)n_positions);
    std::printf("  most frequent top-1 id appears at %.1f%% of positions\n",
                100.0 * (double)max_bucket / (double)n_positions);

    // INTERPRETATION, printed rather than asserted. This tool is a diagnostic and
    // the thresholds below are heuristics, not gates -- saying so here is the
    // difference between a reading aid and a fake oracle.
    const double mean_margin = margin_sum / (double)n_positions;
    const double rank_frac   = mean_rank / (double)V;
    std::printf("\n  reading (heuristic, not a gate):\n");
    // MEAN RANK AS A FRACTION OF THE VOCABULARY is the discriminator, because it has
    // a known chance level. A uniform distribution puts the true token at rank V/2 on
    // average, i.e. 0.5; a working model puts it far below that. Top-k counts alone
    // do not work: a random fixture can land a few tokens inside the top 10 out of
    // 512 by luck, and the first version of this reading did exactly that and called
    // random weights "working".
    if (rank_frac > 0.25 && mean_margin < 0.25) {
        std::printf("    near-chance ranking with small margins -- the forward pass is\n"
                    "    producing close to a uniform distribution. That is a broken or\n"
                    "    degenerate pass, not a weak model.\n");
    } else if (rank_frac > 0.05) {
        std::printf("    better than chance but far from confident -- consistent with a\n"
                    "    weak model, a degenerate fixture, or a corpus the model was not\n"
                    "    trained on.\n");
    } else if (rank_hist[0] + rank_hist[1] + rank_hist[2] < n_positions / 4) {
        std::printf("    confident but usually wrong -- large margins, true token rarely in\n"
                    "    the top 10. Consistent with a genuine quality gap or a\n"
                    "    tokeniser/corpus mismatch, not with a broken forward pass.\n");
    } else {
        std::printf("    ranking is far below chance and the true token is often among the\n"
                    "    top predictions -- the forward pass is working on this corpus.\n");
    }

    moksha_close(ctx);
    return 0;
}
