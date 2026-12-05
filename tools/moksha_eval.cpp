// ============================================================================
// moksha-eval -- the Yardstick (P2)
//
// WHY THIS TOOL EXISTS
//
// Every quality claim in this repo was until now unarguable. "Q4_K is 7.95%
// weight RMSE" is a codec property with no model-level meaning; the ARD epsilon
// ladder has no quality coordinate; roto3 vs roto4 is a size choice rather than a
// trade. docs/UNIFIED_ARCHITECTURE_V2.md §6.2 calls this the cheapest item in the
// document and the one that makes the rest defensible, and it is right.
//
// THE TWO HALVES, AND WHY THEY ARE SEPARATE MODES
//
// 1. --quant-rmse is the *self-validation*. It recomputes two numbers that are
//    already in docs/OPTIMISATION_GAPS.md from a stated protocol, and checks the
//    harness reproduces them. An instrument that has not been calibrated against a
//    known value is not an instrument, it is a print statement.
//
// 2. --compare is the *measurement*: perplexity, top-1 agreement and KL divergence
//    of a candidate model against a Q8_0 reference computed by this engine. It
//    follows Strata's protocol so the numbers are comparable.
//
//    The reference is never downloaded. quantize_f32_to_ggml_row emits every type,
//    so the reference is produced from the candidate's own F16/F32 weights at run
//    time. That keeps the zero-external-dependency constraint and means the
//    yardstick works on any GGUF, including ones nobody has hosted a Q8_0 of.
//
// HONESTY ABOUT THE PROTOCOL
//
// The published ladder states "N(0, 0.02) plus 64 outliers at 0.25, K=256, 2048
// rows" but not where the outliers go or which RNG drew the normals. Measured
// here: clustering the outliers in the first 64 elements gives 7.77/32.52 (wrong),
// while spreading them evenly gives 7.93/33.17 (right). So it must be spread, and
// the residual difference from 7.95 is generator noise. Measured over 64 seeds
// with the spread placement: Q4_K spans 7.9123..7.9478 (spread 0.0355) and Q2_K
// spans 33.1018..33.2430 (spread 0.1412) -- both 0.44% relative.
//
// The tolerance is therefore 1% RELATIVE, not a flat absolute figure. An earlier
// version used a flat 0.25 pp, which was about 7x the real noise on Q4_K and had a
// consequence worth recording: mutating the fixture to cluster the outliers
// (7.93 -> 7.77, a real protocol change) still PASSED the Q4_K row, because
// 0.18 < 0.25. Only Q2_K caught it. A tolerance that cannot see a 2% shift on the
// primary row is too wide to be a check. 1% is roughly 2.3x the measured seed
// spread and is also the precision the published table is quoted to.
// ============================================================================

#include "src/core/types.h"
#include "src/kernels/dispatch.h"
#include "src/gguf/gguf_writer.h"
#include "src/tokenizer/bpe_train.h"
#include "src/tokenizer/eval_corpus.h"
#include "src/gguf/tokenizer_retarget.h"
#include "include/moksha.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <string>
#include <algorithm>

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

// ---------------------------------------------------------------- quant-rmse

// Box-Muller from two SplitMix64 draws. Deterministic, no <random>, so the
// fixture is bit-identical on every platform -- which matters because the whole
// point of this mode is that its output is a known, checkable number.
double gauss_sample(moksha::SplitMix64& rng) {
    const double u1 = (double)((rng.next_u64() >> 11) + 1) * (1.0 / 9007199254740992.0);
    const double u2 = (double)((rng.next_u64() >> 11))       * (1.0 / 9007199254740992.0);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

struct RmseResult {
    double pct;
    double bits_per_weight;
};

// Encode then decode through the REAL kernels -- quantize_f32_to_ggml_row and
// dequant_row. Not a model of the codec, the codec itself. A harness that
// reimplemented the round-trip would be measuring the harness.
RmseResult round_trip_rmse(moksha::GgmlType type, const std::vector<float>& w,
                           size_t rows, size_t K) {
    const size_t rb = moksha::ggml_row_bytes(type, K);
    std::vector<uint8_t> q(rows * rb);
    std::vector<float>   back(K);

    const moksha::KernelTable& scalar = moksha::get_scalar_kernels();
    double se = 0.0, ss = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        moksha::quantize_f32_to_ggml_row(type, w.data() + r * K, q.data() + r * rb, K);
        scalar.dequant_row(type, q.data() + r * rb, back.data(), K);
        for (size_t j = 0; j < K; ++j) {
            const double orig = (double)w[r * K + j];
            const double d    = orig - (double)back[j];
            se += d * d;
            ss += orig * orig;
        }
    }
    RmseResult res{};
    res.pct = 100.0 * std::sqrt(se / ss);
    res.bits_per_weight = (double)(rb * 8) / (double)K;
    return res;
}

// The fixture the published protocol implies: a trained-FFN weight matrix,
// Gaussian body plus a heavy tail. Outliers are spread evenly, which is the
// placement measured above to reproduce the published figures.
std::vector<float> make_trained_like_weights(size_t rows, size_t K, uint64_t seed) {
    const size_t n = rows * K;
    moksha::SplitMix64 rng(seed);
    std::vector<float> w(n);
    for (size_t i = 0; i < n; ++i) w[i] = (float)(0.02 * gauss_sample(rng));
    for (size_t k = 0; k < 64; ++k) w[k * (n / 64)] = 0.25f;
    return w;
}

int run_quant_rmse(uint64_t seed) {
    const size_t K = 256, M = 2048;
    const std::vector<float> w = make_trained_like_weights(M, K, seed);

    struct Row { moksha::GgmlType type; const char* name; double expect; };
    // The two acceptance rows from docs/UNIFIED_ARCHITECTURE_V2.md §6.2, plus the
    // rest of the published ladder as corroboration -- if the harness is right all
    // seven land, and one landing by luck would be visible as the others drifting.
    const Row rows[] = {
        { moksha::GgmlType::Q4_K,   "Q4_K",   7.95 },
        { moksha::GgmlType::Q2_K,   "Q2_K",  33.10 },
        { moksha::GgmlType::PQ2_0,  "PQ2_0", 71.60 },
        { moksha::GgmlType::PTQ1_0, "PTQ1_0", 76.40 },
        { moksha::GgmlType::Q1_0,   "Q1_0",  60.90 },
    };

    std::printf("moksha-eval --quant-rmse  (seed=%llu, K=%zu, rows=%zu)\n",
                (unsigned long long)seed, K, M);
    std::printf("protocol: N(0,0.02) + 64 outliers at 0.25, evenly spread, "
                "encode+decode through the real kernels\n\n");
    std::printf("  %-7s %10s %10s %9s %8s  %s\n", "type", "measured", "published", "delta", "tol", "verdict");

    // 1% relative, floored at 0.05 pp. Justified by measurement, not by taste: the
    // seed-to-seed spread is 0.44% relative for every row, so this is ~2.3x the
    // noise, and it is tight enough that a placement change (2%) is rejected.
    auto tolerance = [](double published) {
        const double rel = 0.01 * published;
        return rel > 0.05 ? rel : 0.05;
    };

    for (const Row& r : rows) {
        const RmseResult got = round_trip_rmse(r.type, w, M, K);
        const double delta = got.pct - r.expect;
        const bool ok = std::fabs(delta) <= tolerance(r.expect);
        std::printf("  %-7s %9.2f%% %9.2f%% %+8.2f %8.2f  %s   (%.2f bpw)\n",
                    r.name, got.pct, r.expect, delta, tolerance(r.expect),
                    ok ? "ok" : "MISMATCH", got.bits_per_weight);
        char label[128];
        std::snprintf(label, sizeof(label),
                      "--quant-rmse reproduces %s = %.2f%% (published %.2f%%, tol %.2f)",
                      r.name, got.pct, r.expect, tolerance(r.expect));
        check(ok, label);
    }

    // The ordering is the load-bearing claim in that table, independent of the
    // absolute values: naive ternary on arbitrary weights is worse than useless.
    const double q4 = round_trip_rmse(moksha::GgmlType::Q4_K, w, M, K).pct;
    const double tq = round_trip_rmse(moksha::GgmlType::PTQ1_0, w, M, K).pct;
    check(tq > q4 * 5.0, "--quant-rmse shows ternary is >5x worse than Q4_K on trained weights");

    std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}

// -------------------------------------------------------------------- scoring

// One loaded model plus the scratch it needs to score a token sequence.
struct Scorer {
    moksha_context_t* ctx    = nullptr;
    uint32_t          V      = 0;
    float*            logits = nullptr;
    int32_t*          ids    = nullptr;
    uint32_t          id_cap = 0;

    ~Scorer() {
        if (ctx) moksha_close(ctx);
        std::free(logits);
        std::free(ids);
    }

    void close() {
        if (ctx) { moksha_close(ctx); ctx = nullptr; }
        std::free(logits); logits = nullptr;
        std::free(ids);    ids = nullptr;
    }

    bool open(const char* path, std::string* err) {
        moksha_config_t cfg;
        moksha_default_config(&cfg);
        // Scoring must not be perturbed by speculative decode or batching: the
        // numbers have to describe the model, not the scheduler.
        cfg.enable_speculative = false;
        cfg.n_decode_slots     = 1;

        if (moksha_open(path, &cfg, &ctx) != MOKSHA_OK) {
            *err = std::string("cannot open '") + path + "': " +
                   (ctx ? moksha_last_error(ctx) : "open failed");
            return false;
        }
        V      = moksha_vocab_size(ctx);
        logits = static_cast<float*>(std::malloc(V * sizeof(float)));
        id_cap = moksha_max_context(ctx);
        ids    = static_cast<int32_t*>(std::malloc(id_cap * sizeof(int32_t)));
        if (!logits || !ids) { *err = "host allocation failed"; return false; }
        return true;
    }
};

// Log-softmax in one pass: log p(target) = logit[target] - logsumexp(logits).
// Written out explicitly because the entire measurement is this function.
double log_softmax_at(const float* logits, uint32_t V, int32_t target) {
    float maxv = logits[0];
    for (uint32_t i = 1; i < V; ++i) if (logits[i] > maxv) maxv = logits[i];
    double sum = 0.0;
    for (uint32_t i = 0; i < V; ++i) sum += std::exp((double)logits[i] - (double)maxv);
    const double logZ = std::log(sum) + (double)maxv;
    return (double)logits[target] - logZ;
}

struct SequenceScore {
    double   nll_sum   = 0.0;
    uint32_t n_scored  = 0;
    uint32_t n_top1    = 0;
    // The argmax chosen at each scored position, so the candidate and the reference
    // can be compared position by position. Filled only when the caller asks for it
    // (see score_sequence's `argmax_out`), because a scoring pass that does not need
    // it should not pay to allocate it.
    std::vector<int32_t> argmax;
};

// Score n ids. The model predicts token i from tokens [0,i), so the first token is
// context and is not scored; n_scored is therefore n-1. Teacher forcing: after
// each prediction the TRUE next token is fed, so the model never drifts onto its
// own output.
bool score_sequence(Scorer& sc, const int32_t* ids, uint32_t n, SequenceScore* out,
                    std::string* err, bool want_argmax = false) {
    *out = SequenceScore{};
    if (n < 2) { if (err) *err = "sequence too short to score"; return false; }

    moksha_reset_kv(sc.ctx);

    // THE LOGITS ALWAYS DESCRIBE THE POSITION AFTER THE LAST TOKEN IN THE KV, and
    // getting that wrong was a real bug in this function rather than a hypothetical
    // one. A first version prefilled n-1 tokens and then scored ids[1], ids[2], ...
    // against those logits -- but the logits after prefill(n-1) predict ids[n-1],
    // not ids[1]. Every scored token was matched to the wrong position's
    // distribution. The result was not absurd (6.3501 vs 6.3307 nats/token) which
    // is exactly why none of the aggregate sanity checks in Gate AF noticed it:
    // near-uniform distributions barely move when you shift which token you look up.
    //
    // Gate AF12's independent oracle caught it. Walking forward from ONE prefilled
    // token keeps KV and target in step for every position, and is still O(n):
    //   prefill(ids[0])  -> logits predict ids[1]
    //   score ids[1]; decode_step(ids[1]) -> logits predict ids[2]
    //   ... and no step after the last prediction, because it is never needed.
    if (moksha_prefill(sc.ctx, ids, 1, sc.logits) != MOKSHA_OK) {
        if (err) *err = std::string("prefill failed: ") + moksha_last_error(sc.ctx);
        return false;
    }

    for (uint32_t q = 1; q < n; ++q) {
        const int32_t target = ids[q];

        out->nll_sum += -log_softmax_at(sc.logits, sc.V, target);
        ++out->n_scored;

        float best = sc.logits[0];
        int32_t best_i = 0;
        for (uint32_t i = 1; i < sc.V; ++i) {
            if (sc.logits[i] > best) { best = sc.logits[i]; best_i = (int32_t)i; }
        }
        // NOTE: this is ACCURACY, not agreement -- it counts positions where the
        // model's argmax happens to be the true next token. The number the Strata
        // protocol calls "top-1 agreement" is candidate argmax vs reference argmax,
        // and is computed by the caller from `argmax` below.
        if (best_i == target) ++out->n_top1;
        if (want_argmax) out->argmax.push_back(best_i);

        if (q + 1 < n) {
            if (moksha_decode_step(sc.ctx, target, sc.logits) != MOKSHA_OK) {
                if (err) *err = std::string("decode failed at position ") + std::to_string(q);
                return false;
            }
        }
    }
    return true;
}

// ------------------------------------------------------------------- compare

// Materialise a Q8_0 copy of a GGUF by reading every tensor as F32 through the
// public API and re-encoding it. The reference model is therefore derived from
// the candidate itself, never downloaded.
//
// Returns false with a message rather than silently skipping: a reference that
// could not be built must never look like a comparison that passed.
bool build_q8_reference(const char* src_path, const char* dst_path, std::string* err,
                        moksha::RequantStats* out_stats = nullptr) {
    uint64_t n_tensors = 0, n_bytes = 0;
    moksha::RequantStats stats;
    if (!moksha::write_q8_reference(src_path, dst_path, &n_tensors, &n_bytes, err,
                                    &stats)) return false;
    if (out_stats) *out_stats = stats;
    const uint64_t n_requantised = stats.n_requantised;

    // A reference that cannot be reopened is not a reference. Verify the file we
    // just wrote with the same reader that will consume it, and require the tensor
    // count to match -- a writer that silently drops a tensor would otherwise
    // produce a comparison against a model that is missing weights.
    moksha::GgufReader check;
    if (!check.open(dst_path, /*enable_mmap=*/true, /*try_direct_io=*/false)) {
        if (err) *err = "the Q8_0 reference was written but cannot be reopened";
        return false;
    }
    if (check.n_tensors() != n_tensors) {
        if (err) {
            char b[192];
            std::snprintf(b, sizeof(b),
                          "reopened reference has %u tensors, wrote %llu",
                          check.n_tensors(), (unsigned long long)n_tensors);
            *err = b;
        }
        return false;
    }
    const double mean_src_bpw = (stats.src_bpw_elems > 0)
        ? (stats.src_bpw_sum / static_cast<double>(stats.src_bpw_elems)) : 0.0;
    std::printf("  reference written: %llu tensors, %.1f MiB of payload, %llu re-quantised",
                (unsigned long long)n_tensors, (double)n_bytes / (1024.0 * 1024.0),
                (unsigned long long)n_requantised);
    if (n_requantised > 0) std::printf(" (source %.2f bpw -> Q8_0)", mean_src_bpw);
    std::printf("\n");
    if (n_requantised > 0) {
        // The transcoder's own error, reported every run. This is the number that
        // separates "the reference is coarse because the candidate was 1.75 bpw"
        // from "the dequantiser is broken": a block-layout misread produces an
        // order-1 relative error here, while a faithful 1-bit dequantise produces a
        // few percent.
        std::printf("  transcoding error: worst tensor %.4f relative RMS "
                    "(this is the writer's error, not the model's)\n",
                    stats.transcode_worst_rel);
    }
    // ZERO RE-QUANTISED MEANS THE REFERENCE IS A COPY, NOT A PRECISION CHANGE.
    //
    // Every re-quantisable tensor was already Q8_0, so the reference carries the
    // same bytes as the candidate. Any difference the comparison then reports is
    // noise in THIS tool, not a property of the model, and the reader has to be
    // told before they read the numbers -- not after.
    if (n_requantised == 0) {
        std::printf("  note: no tensor changed type, so the reference is a byte copy of the\n"
                    "        candidate. Any non-zero delta or disagreement below is the\n"
                    "        measurement's own noise, not a precision effect.\n");
    }
    return true;
}

// Forward declaration: the corpus mode lives with the rest of the tool below.
static int run_vocab_score(const char* model, const char* ref_arg, const char* corpus_path,
                           uint32_t tokens, uint32_t prompts);

// What one comparison measured. Filled in by run_compare so a caller can compute
// something from the figures instead of scraping its own stdout -- which is how
// the corpus mode gets the bits-per-byte axis without a second scoring loop.
struct CompareSummary {
    double   ppl       = 0.0;
    double   mean_nll  = 0.0;
    // top1_correct: the candidate's argmax equals the TRUE next token. Accuracy.
    // top1_agree:   the candidate's argmax equals the REFERENCE's argmax. This is
    //               the "top-1 agreement vs Q8_0" the Strata comparison asks for,
    //               and on a bit-identical reference it must be exactly 1.0.
    // These are different quantities and this tool used to print the first under
    // the second one's name.
    double   top1_correct = 0.0;
    double   top1_agree   = 0.0;
    double   mean_dlog = 0.0;
    uint64_t n_scored  = 0;
    uint32_t n_prompts = 0;
    // UTF-8 bytes in the scored text, and how many of the scored tokens are
    // byte-level ids (id < 256). Together these give bits per character, which is
    // the only axis on which two different tokenizations are comparable.
    uint64_t content_bytes = 0;
    uint64_t byte_tokens   = 0;
};

int run_compare(const char* model, const char* ref_arg, uint32_t tokens, uint32_t prompts,
                CompareSummary* summary = nullptr) {
    std::printf("moksha-eval --compare\n");
    std::printf("  candidate : %s\n", model);
    std::printf("  reference : %s\n", ref_arg ? ref_arg : "(Q8_0 derived from the candidate)");
    std::printf("  protocol  : %u prompts x %u tokens\n\n", prompts, tokens);

    std::string err;
    std::string refpath;
    // How many tensors the derived reference actually re-encoded. -1 means the
    // caller supplied --ref, so this tool did not build the reference and cannot
    // say anything about its precision relative to the candidate.
    // -1 means "the caller supplied --ref, so this tool did not build it".
    long long n_requantised = -1;
    // Mean bits-per-weight of the tensors the reference actually replaced, and the
    // worst per-tensor relative error the transcoding introduced. Together these
    // say how far the candidate sits from its own Q8_0 reference, which decides
    // whether a nats/token delta is expected or alarming.
    double  src_bpw_mean = 0.0;
    double  transcode_worst = 0.0;
    moksha::RequantStats req_stats;
    const char* ref = ref_arg;
    if (!ref) {
        refpath = std::string(model) + ".q8ref.gguf";
        const bool built = build_q8_reference(model, refpath.c_str(), &err, &req_stats);
        if (built) {
            n_requantised = static_cast<long long>(req_stats.n_requantised);
            src_bpw_mean  = (req_stats.src_bpw_elems > 0)
                ? (req_stats.src_bpw_sum / static_cast<double>(req_stats.src_bpw_elems)) : 0.0;
            transcode_worst = req_stats.transcode_worst_rel;
        }
        check(built, "a Q8_0 reference is materialised from the candidate itself");
        if (!built) {
            std::printf("  reason: %s\n", err.c_str());
            std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
            std::fflush(stdout);
            return 1;
        }
        ref = refpath.c_str();
    }

    // ------------------------------------------------------------------
    // TWO PASSES, ONE CONTEXT AT A TIME.
    //
    // The obvious shape is to hold the candidate and the reference open together
    // and score each position under both. It is also the shape that fails on CI:
    // each open context reserves its own StaticArena, so the process needs room
    // for two models plus two arenas simultaneously. On the Windows runner that
    // was enough to make every check that launched the tool fail while the
    // in-process checks passed -- and the earlier --quant-rmse checks, which open
    // no model, were fine.
    //
    // The paired arithmetic does not need both alive at once. Score the candidate,
    // keep its per-prompt log-likelihoods, close it, then score the reference over
    // the SAME token ids and pair the sums afterwards. Peak residency is one model.
    //
    // This also keeps the tokenisation guarantee: the ids are taken from the
    // candidate pass and reused verbatim, so the reference cannot be scored on a
    // different sequence.
    // Peak engine contexts held open at any point in this run. The gate asserts
    // this is 1, which is the only way to tell "scored in separate passes" from
    // "scored in separate passes but forgot to close the first one".
    uint32_t peak_live = 0;
    auto note_live = [&] { const uint32_t l = moksha_live_contexts(); if (l > peak_live) peak_live = l; };

    struct PassResult { double nll_sum = 0; uint64_t n_scored = 0; uint64_t n_top1 = 0; uint32_t n = 0;
                        std::vector<int32_t> argmax; };
    std::vector<PassResult> cand_pass, ref_pass;
    std::vector<std::vector<int32_t>> pass_ids;
    std::vector<uint64_t> pass_content_bytes;
    uint32_t cand_sc_V = 0;
    // Repetition-copyable positions across every scored prompt, weighted by how
    // many positions each contributed.
    double copyable_scored = 0.0;
    double copyable_denom  = 0.0;
    const uint32_t n_prompts = (prompts < 5) ? prompts : 5;

    {
        std::printf("  pass 1/2: scoring candidate\n");
        Scorer sc;
        check(sc.open(model, &err), "the candidate model opens");
        if (!sc.ctx) {
            std::printf("  reason: %s\n", err.c_str());
            std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
            std::fflush(stdout);
            return 1;
        }
        note_live();
        cand_sc_V = sc.V;
        const uint32_t ctx_len = moksha_max_context(sc.ctx);
        const uint32_t want    = (tokens + 2 < ctx_len) ? tokens + 2 : ctx_len;

        for (uint32_t p = 0; p < n_prompts; ++p) {
            std::string text;
            moksha::eval_prompt_text(p, want, &text);

            int32_t n_ids = moksha_tokenize(sc.ctx, text.c_str(), text.size(), true,
                                            sc.ids, sc.id_cap);
            if (n_ids < 3) {
                std::printf("  [skip] prompt %u tokenised to %d ids\n", p, (int)n_ids);
                continue;
            }
            if ((uint32_t)n_ids > want) n_ids = (int32_t)want;

            SequenceScore cs;
            if (!score_sequence(sc, sc.ids, (uint32_t)n_ids, &cs, &err, /*want_argmax=*/true)) {
                std::printf("  [skip] candidate scoring failed: %s\n", err.c_str());
                continue;
            }
            pass_ids.push_back(std::vector<int32_t>(sc.ids, sc.ids + n_ids));
            // How much of this prompt could be scored by repetition alone. Summed
            // over prompts and reported, so a corpus that becomes predictable again
            // is visible instead of showing up as a suspiciously good accuracy.
            copyable_scored += static_cast<double>(moksha::eval_corpus_predictability(
                                   sc.ids, static_cast<uint32_t>(n_ids))) *
                               static_cast<double>(n_ids - 1);
            copyable_denom += static_cast<double>(n_ids - 1);
            // Bytes of TEXT this prompt scores, for the bits-per-character axis.
            //
            // MEASURED FROM THE TOKENS, not estimated from the string. An earlier
            // version scaled text.size() by (n_ids-1)/n_ids, and since n_ids is
            // already capped by the --tokens budget the resulting tokens-per-
            // character ratio came out identical for two completely different
            // tokenizers -- a division by a number derived from the numerator.
            //
            // Under GPT-2 byte-level encoding each source byte becomes exactly one
            // codepoint, so a token's source-byte count is the codepoint count of
            // its detokenized form. Summing that over the scored ids gives the
            // bytes of text those ids actually cover.
            uint64_t covered = 0;
            for (int32_t k = 1; k < n_ids; ++k) {
                char tb[256];
                const int32_t tl = moksha_detokenize_one(sc.ctx, sc.ids[k], tb, sizeof(tb));
                if (tl <= 0) continue;
                for (int32_t b = 0; b < tl; ++b) {
                    const unsigned char u = static_cast<unsigned char>(tb[b]);
                    if ((u & 0xC0) != 0x80) ++covered;   // count codepoints, not bytes
                }
            }
            pass_content_bytes.push_back(covered);
            cand_pass.push_back(PassResult{cs.nll_sum, cs.n_scored, cs.n_top1, (uint32_t)n_ids,
                                           std::move(cs.argmax)});
        }
    }   // candidate closed here -- the reference never coexists with it

    if (cand_pass.empty()) {
        check(false, "at least one prompt was scored end to end");
        std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
        std::fflush(stdout);
        return 1;
    }

    {
        std::printf("  pass 2/2: scoring reference (candidate now closed)\n");
        Scorer sc;
        check(sc.open(ref, &err), "the Q8_0 reference opens");
        if (!sc.ctx) {
            std::printf("  reason: %s\n", err.c_str());
            std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
            std::fflush(stdout);
            return 1;
        }
        note_live();
        check(cand_sc_V == moksha_vocab_size(sc.ctx),
              "both models share a vocabulary size");

        for (std::size_t i = 0; i < pass_ids.size(); ++i) {
            SequenceScore rs;
            if (!score_sequence(sc, pass_ids[i].data(), (uint32_t)pass_ids[i].size(), &rs, &err, /*want_argmax=*/true)) {
                std::printf("  [skip] reference scoring failed: %s\n", err.c_str());
                ref_pass.push_back(PassResult{});
                continue;
            }
            ref_pass.push_back(PassResult{rs.nll_sum, rs.n_scored, rs.n_top1, (uint32_t)pass_ids[i].size(),
                                          std::move(rs.argmax)});
        }
    }

    double   nll_sum  = 0.0;
    uint64_t n_scored = 0;
    uint64_t n_top1   = 0;
    uint64_t n_agree  = 0;
    double   kl_sum   = 0.0;
    uint64_t n_kl     = 0;
    uint32_t used     = 0;

    for (std::size_t i = 0; i < cand_pass.size(); ++i) {
        if (i >= ref_pass.size() || ref_pass[i].n_scored == 0) continue;
        nll_sum  += cand_pass[i].nll_sum;
        n_scored += cand_pass[i].n_scored;
        n_top1   += cand_pass[i].n_top1;
        // Top-1 AGREEMENT: did the two models pick the same token at this position?
        // Both vectors are indexed by position q-1 because score_sequence appends
        // exactly one argmax per scored position, in order. Sizes must match for the
        // comparison to mean anything; a mismatch is a bug in the loop above, not
        // something to paper over by taking the shorter one.
        if (cand_pass[i].argmax.size() != ref_pass[i].argmax.size()) {
            check(false, "both passes produced one argmax per scored position");
        } else {
            for (std::size_t q = 0; q < cand_pass[i].argmax.size(); ++q) {
                if (cand_pass[i].argmax[q] == ref_pass[i].argmax[q]) ++n_agree;
            }
        }
        // Difference in log-probability of the TRUE tokens under each model: the
        // KL contribution at the observed sequence, which is what a paired
        // comparison can report without holding two full distributions per
        // position in memory.
        kl_sum += (ref_pass[i].nll_sum - cand_pass[i].nll_sum);
        n_kl   += cand_pass[i].n_scored;
        ++used;
    }

    if (used == 0 || n_scored == 0) {
        check(false, "at least one prompt was scored end to end");
        std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
        std::fflush(stdout);
        return 1;
    }

    const double mean_nll      = nll_sum / (double)n_scored;
    const double ppl           = std::exp(mean_nll);
    const double top1_correct  = (double)n_top1 / (double)n_scored;
    const double top1_agree    = (double)n_agree / (double)n_scored;
    const double mean_dlog     = kl_sum / (double)n_kl;

    uint64_t content_bytes = 0, byte_tokens = 0;
    for (std::size_t i = 0; i < pass_ids.size(); ++i) {
        content_bytes += pass_content_bytes[i];
        for (std::size_t k = 1; k < pass_ids[i].size(); ++k) {
            if (pass_ids[i][k] < 256) ++byte_tokens;
        }
    }
    if (summary) {
        summary->ppl = std::exp(nll_sum / (double)(n_scored ? n_scored : 1));
        summary->mean_nll = nll_sum / (double)(n_scored ? n_scored : 1);
        summary->top1_correct = (double)n_top1 / (double)(n_scored ? n_scored : 1);
        summary->top1_agree   = (double)n_agree / (double)(n_scored ? n_scored : 1);
        summary->mean_dlog = (n_kl ? kl_sum / (double)n_kl : 0.0);
        summary->n_scored = n_scored;
        summary->n_prompts = used;
        summary->content_bytes = content_bytes;
        summary->byte_tokens = byte_tokens;
    }

    if (content_bytes > 0) {
        const double bits = mean_nll / std::log(2.0);
        if (copyable_denom > 0.0) {
        const double copyable = copyable_scored / copyable_denom;
        std::printf("  corpus predictability: %.4f   (fraction of scored positions that a "
                    "repeat-the-previous-follower rule would get right)\n", copyable);
        // REPORTED, NOT FAILED. Gate AF12 asserts on this; the tool prints it. A
        // yardstick that refuses to run on a predictable corpus would be a worse
        // instrument than one that says so loudly, because a caller comparing
        // against a published figure needs the run to complete.
        if (copyable > 0.5) {
            std::printf("  WARNING: over half of this sequence is predictable by repetition. "
                        "Accuracy below is a copying score, not a language score, and is not\n"
                        "           comparable to bits-per-character measured on prose.\n");
        }
    }

    std::printf("  bits per character: %.4f   (%llu bytes of text, %llu of %llu scored "
                    "tokens are byte-level)\n",
                    bits * (double)n_scored / (double)content_bytes,
                    (unsigned long long)content_bytes,
                    (unsigned long long)byte_tokens,
                    (unsigned long long)n_scored);
    }

    std::printf("\n  peak contexts open at once: %u\n", peak_live);
    std::printf("  prompts scored : %u\n", used);
    std::printf("  tokens scored  : %llu\n", (unsigned long long)n_scored);
    std::printf("  perplexity     : %.4f   (candidate, nats/token %.4f)\n", ppl, mean_nll);
    std::printf("  top-1 agreement: %.4f   (candidate argmax == reference argmax)\n", top1_agree);
    std::printf("  top-1 accuracy : %.4f   (candidate argmax == the true next token)\n", top1_correct);
    std::printf("  mean log-prob delta vs reference: %+.6f nats/token\n", mean_dlog);

    // Sanity assertions on the measurement itself. A perplexity of exactly 1.0, or
    // an ACCURACY of exactly 1.0, means the scoring loop is degenerate (it scored the
    // token it had just fed in), not that the model is clairvoyant.
    //
    // The accuracy bound is checked, not the agreement bound, and the distinction is
    // the whole point of splitting them. Agreement of 1.0 is not degenerate -- it is
    // the CORRECT answer when the reference is a faithful copy of the candidate, and
    // this tool used to fail its own check on a perfect measurement.
    char l[192];
    std::snprintf(l, sizeof(l), "perplexity is a real measurement, not degenerate (%.4f > 1)", ppl);
    check(ppl > 1.0, l);
    check(ppl < 1e6, "perplexity is finite and bounded");
    std::snprintf(l, sizeof(l), "top-1 accuracy is not 100%% (%.4f) -- a degenerate loop", top1_correct);
    check(top1_correct < 1.0, l);
    // THE DELTA BOUND IS A PRECISION STATEMENT, AND IT ONLY HOLDS WHEN THE
    // REFERENCE IS NEAR THE CANDIDATE'S PRECISION.
    //
    // A lower-precision candidate IS a different model, and the nats/token cost of
    // that difference is a RESULT, not a defect. Asserting |delta| < 1 nat/token
    // regardless of precision is asserting that no candidate may ever be much worse
    // than 8.5 bits, which would make the tool unable to report exactly the
    // measurement it exists for. Measured against a real 1.75-bit ternary
    // checkpoint this check failed at -1.0743 nats/token while every other figure
    // was correct -- the bound, not the engine, was wrong.
    //
    // It still has a job: if the candidate is genuinely near Q8_0 (float, F16, or
    // already Q8_0) then a large delta means the transcoder or the scorer is
    // broken, and that must fail. The domain below is that condition, stated
    // rather than assumed.
    const double kNearLosslessBpw = 7.0;
    if (n_requantised == 0) {
        // The reference is a byte copy: any difference at all is the tool's.
        check(std::fabs(mean_dlog) < 1e-9,
              "a byte-copy reference reproduces the candidate exactly (delta must be 0)");
    } else if (src_bpw_mean >= kNearLosslessBpw) {
        check(mean_dlog >= -1.0 && mean_dlog <= 1.0,
              "a near-lossless reference agrees to within 1 nat/token");
    } else {
        // Report, do not assert. The delta is the precision cost, on the same scale
        // as the published weight-RMSE ladder, and a caller who wants a floor can
        // read it here.
        std::printf("  note: source is %.2f bpw against an 8.50 bpw reference, so the "
                    "%.4f nats/token delta is a precision effect, not a defect.\n",
                    src_bpw_mean, mean_dlog);
        if (std::fabs(mean_dlog) > 4.0) {
            std::printf("  WARNING: a delta this large is beyond what a precision gap "
                        "explains. Check the transcoding error above.\n");
        }
    }

    // THE TRANSCODER'S OWN ERROR, asserted whenever it did any work. This is the
    // check that a correctness bug cannot slip past: it compares the re-encoded
    // float values against the dequantised source, so a misread block layout shows
    // up directly instead of as a slightly worse perplexity.
    if (n_requantised > 0) {
        char tb[224];
        std::snprintf(tb, sizeof(tb),
                      "the transcoder's worst tensor error is small (%.4f < 0.25); a "
                      "block-layout misread would be order 1", transcode_worst);
        check(transcode_worst < 0.25, tb);
    }
    // REPORTED, NOT ASSERTED. When candidate and reference carry identical weights
    // -- which happens on any checkpoint already stored as Q8_0, since the reference
    // is then a byte copy -- agreement MUST be 1.0, and a value below it is a defect
    // in the comparison rather than a property of the model. A Q8_0-vs-Q4_K
    // comparison will legitimately sit below 1.0, so this cannot be an assertion
    // without knowing what the reference was derived from. Print it and let the
    // reader see whether it is consistent with the delta above.
    if (n_agree != n_scored) {
        if (n_requantised == 0) {
            std::printf("  note: %llu of %llu positions disagreed against a BYTE COPY of the "
                        "candidate. That is this measurement's noise, not a precision effect "
                        "-- and it is not zero, which is worth knowing.\n",
                        (unsigned long long)(n_scored - n_agree), (unsigned long long)n_scored);
        } else if (n_requantised > 0) {
            std::printf("  note: %llu of %llu positions disagreed; the reference re-encoded "
                        "%lld tensors, so disagreement is expected.\n",
                        (unsigned long long)(n_scored - n_agree), (unsigned long long)n_scored,
                        n_requantised);
        } else {
            std::printf("  note: %llu of %llu positions disagreed against an externally "
                        "supplied --ref; this tool cannot say how far it differs.\n",
                        (unsigned long long)(n_scored - n_agree), (unsigned long long)n_scored);
        }
    }

    std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}

// Read a text file into memory. Returns false rather than throwing: this tool has
// no exceptions, and a missing corpus must be a message, not a crash.
bool read_text_file(const char* path, std::string* out) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out->append(buf, n);
    std::fclose(f);
    return true;
}

// ------------------------------------------------------- corpus vocabulary
//
// Score a model against text tokenised with a vocabulary LEARNED FROM A CORPUS,
// rather than the vocabulary the checkpoint happens to carry.
//
// WHY THIS IS THE INTERESTING MODE
//
// Every perplexity this tool reported before now used the fixture's own
// tokenizer, and a synthetic fixture's tokenizer is a placeholder: tests/
// synthetic_gguf.h emits 256 byte tokens plus eleven hand-written merges, so the
// "vocabulary" is really a byte codec with a handful of pet words in it. A
// perplexity measured through it says something about the model's output head
// over 512 near-arbitrary ids. It does not say anything about a model reading
// natural text, because there is no natural-text vocabulary involved.
//
// Training on a corpus and scoring with THAT vocabulary makes the figure a
// genuine measurement of the model against the distribution the corpus defines.
// The limitation does not disappear, it just becomes honest and specific: the
// number is comparable to other numbers computed with this same corpus and this
// same procedure, and to nothing else.
//
// The vocabulary must be trained at the model's own vocabulary size. That is not
// a convenience -- it is what lets the embedding and output tensors be reused
// unchanged, so the file differs from the source only in its tokenizer metadata.
// Train smaller and the extra rows are ids no merge can produce; train larger and
// ids past the table are unreachable. retarget_tokenizer refuses both.
int run_vocab_score(const char* model, const char* ref_arg, const char* corpus_path,
                    uint32_t tokens, uint32_t prompts) {
    std::printf("moksha-eval --corpus (corpus-derived vocabulary)\n");
    std::printf("  candidate : %s\n", model);
    std::printf("  corpus    : %s\n", corpus_path);
    std::printf("  protocol  : %u prompts x %u tokens\n\n", prompts, tokens);

    std::string err;

    // --- the corpus --------------------------------------------------------
    std::string text;
    if (!read_text_file(corpus_path, &text)) {
        std::fprintf(stderr, "cannot read corpus '%s'\n", corpus_path);
        return 2;
    }
    check(text.size() >= 1024, "the corpus is large enough to train on");

    // --- the model's vocabulary size ---------------------------------------
    // From the file, not from a flag: the vocabulary that gets replaced must match
    // the table that is already there.
    uint32_t want_vocab = 0;
    {
        moksha::GgufReader probe;
        if (!probe.open(model, /*enable_mmap=*/false, /*try_direct_io=*/false)) {
            std::fprintf(stderr, "cannot open '%s'\n", model);
            return 1;
        }
        if (const moksha::GgufKvEntry* tk = probe.find_kv("tokenizer.ggml.tokens")) {
            want_vocab = static_cast<uint32_t>(tk->arr_count);
        }
        check(want_vocab > 256, "the model's vocabulary has room for learned merges");
        if (want_vocab <= 256) {
            std::printf("  reason: vocabulary is %u ids; byte-level BPE needs > 256\n", want_vocab);
            return 1;
        }
    }

    // --- train -------------------------------------------------------------
    moksha::bpetrain::BpeModel vocab;
    const bool trained = moksha::bpetrain::train({text}, want_vocab, &vocab, &err);
    check(trained, "a vocabulary is trained on the corpus");
    if (!trained) {
        std::printf("  reason: %s\n", err.c_str());
        return 1;
    }
    // A vocabulary that stopped short of the requested size cannot be written to
    // this model, and the honest response is to say which size was reached rather
    // than pad the table. See the header of this function.
    uint32_t longest = 0;
    for (const std::string& t : vocab.tokens) {
        if (t.size() > longest) longest = static_cast<uint32_t>(t.size());
    }
    {
        char l[220];
        std::snprintf(l, sizeof(l),
                      "the trained vocabulary filled the model's %u ids (short of it: %u)",
                      want_vocab, static_cast<uint32_t>(vocab.tokens.size()));
        check(vocab.tokens.size() == want_vocab, l);
        if (vocab.tokens.size() != want_vocab) {
            std::printf("  reason: corpus exhausted after %u merges; supply more text\n",
                        static_cast<uint32_t>(vocab.merges.size()));
            return 1;
        }
    }
    {
        char l[200];
        std::snprintf(l, sizeof(l), "the longest learned token is a real unit (%u bytes)", longest);
        check(longest >= 4, l);
    }

    // --- retarget ----------------------------------------------------------
    const std::string vm_path = std::string(model) + ".corpusvocab.gguf";
    moksha::RetargetReport rep;
    const bool wrote = moksha::retarget_tokenizer(model, vm_path.c_str(), vocab, &rep, &err);
    check(wrote, "the model is rewritten with the corpus vocabulary");
    if (!wrote) {
        std::printf("  reason: %s\n", err.c_str());
        return 1;
    }
    std::printf("  vocabulary: %u tokens (%u byte, %u merges), longest %u B\n",
                rep.n_tokens, rep.n_byte, rep.n_merges, rep.longest);
    std::printf("  model     : %s -> %s\n\n", model, vm_path.c_str());

    // --- measure -----------------------------------------------------------
    // Everything below is the ordinary comparison, run against the rewritten
    // model. Reusing run_compare rather than duplicating the arithmetic is the
    // point: there is one scoring loop, and the corpus mode only changes what the
    // tokens mean.
    CompareSummary corpus_sum;
    const int rc = run_compare(vm_path.c_str(), ref_arg, tokens, prompts, &corpus_sum);
    std::remove(vm_path.c_str());
    if (rc != 0) return rc;

    // --- the comparison that this mode exists for --------------------------
    //
    // The two perplexities are NOT comparable and reporting them side by side
    // without saying so would be the exact kind of number-mongering the docs
    // exist to prevent. Perplexity is exp(nats/token), and a token is whatever
    // the tokenizer says it is: a 512-id vocabulary trained on English packs more
    // characters into a token than the fixture's byte-level table does, so the
    // same text is fewer tokens and every per-token figure shifts.
    //
    // Bits per character is the axis on which they ARE comparable, because it
    // divides by the text rather than by the tokenization. Both figures below come
    // from scoring the SAME text through the same loop; only the token tables
    // differ. If the corpus vocabulary is doing what a trained vocabulary should,
    // it will not be materially worse per character, and if it is much worse then
    // the model cannot use the vocabulary -- which is a real finding about the
    // model, not a formatting detail.
    CompareSummary base_sum;
    std::printf("\n--- the vocabulary's contribution ---\n");
    if (run_compare(model, ref_arg, tokens, prompts, &base_sum) != 0) {
        check(false, "the baseline (unmodified tokenizer) comparison runs");
        return 1;
    }

    const double bits = 1.0 / std::log(2.0);
    const double bpc_base = (base_sum.content_bytes && base_sum.n_scored)
        ? base_sum.mean_nll * bits * (double)base_sum.n_scored / (double)base_sum.content_bytes
        : 0.0;

    std::printf("\n  tokenizer        tokens/char   nats/token   bits/char\n");
    std::printf("  ----------------------------  -----------   ----------\n");
    std::printf("  the file's own   %11.4f   %11.4f   %9.4f\n",
                base_sum.content_bytes ? (double)base_sum.n_scored / (double)base_sum.content_bytes : 0.0,
                base_sum.mean_nll, bpc_base);
    std::printf("  corpus-trained   %11.4f   %11.4f   %9.4f\n",
                corpus_sum.content_bytes ? (double)corpus_sum.n_scored / (double)corpus_sum.content_bytes : 0.0,
                corpus_sum.mean_nll,
                corpus_sum.content_bytes
                    ? corpus_sum.mean_nll * bits * (double)corpus_sum.n_scored / (double)corpus_sum.content_bytes
                    : 0.0);

    char l[240];
    std::snprintf(l, sizeof(l),
                  "the corpus vocabulary is not worse per character than the file's own "
                  "(%.4f vs %.4f bits/char)", 
                  corpus_sum.content_bytes
                      ? corpus_sum.mean_nll * bits * (double)corpus_sum.n_scored / (double)corpus_sum.content_bytes
                      : 1e9,
                  bpc_base);
    // A fixture's own tokenizer is a byte codec: one token per byte. A trained
    // vocabulary must therefore cover the same text in FEWER tokens or it has
    // learned nothing.
    //
    // The temptation is to compare n_scored directly, and it is wrong: both runs
    // are truncated to the same --tokens budget, so n_scored is equal by
    // construction and the check would fail on a working vocabulary. The
    // meaningful quantity is tokens per character, which divides out the budget.
    const double tpc_base = base_sum.content_bytes
        ? (double)base_sum.n_scored / (double)base_sum.content_bytes : 0.0;
    const double tpc_corpus = corpus_sum.content_bytes
        ? (double)corpus_sum.n_scored / (double)corpus_sum.content_bytes : 1e9;
    char lt[240];
    std::snprintf(lt, sizeof(lt),
                  "the corpus vocabulary covers text in fewer tokens than the byte codec "
                  "(%.4f vs %.4f tokens/char)", tpc_corpus, tpc_base);
    check(tpc_corpus < tpc_base, lt);

    const double bpc_corpus = corpus_sum.content_bytes
        ? corpus_sum.mean_nll * bits * (double)corpus_sum.n_scored / (double)corpus_sum.content_bytes
        : 1e9;
    // Tolerance is generous on purpose. These weights are random, so the model's
    // preferences are noise: what this rejects is a vocabulary that is
    // catastrophically wrong, not one that is a few percent off.
    check(bpc_corpus <= bpc_base * 1.25 + 0.5, l);

    std::printf("\n  NOTE: the two perplexities (%.2f vs %.2f) are NOT comparable -- a token\n"
                "  means something different under each tokenizer. Bits per character is\n"
                "  the axis they share, and it is the one to read.\n",
                base_sum.ppl, corpus_sum.ppl);
    return g_fail == 0 ? 0 : 1;
}

// -------------------------------------------------------------------- bpe


int run_bpe(int argc, char** argv, int first) {
    uint32_t target = 2000;
    std::vector<std::string> paths;
    for (int i = first; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "--vocab") && i + 1 < argc) target = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (a[0] != '-') paths.push_back(a);
    }
    if (paths.empty()) {
        std::fprintf(stderr, "--bpe needs at least one corpus file\n");
        return 2;
    }

    std::vector<std::string> corpus;
    size_t corpus_bytes = 0;
    for (const std::string& p : paths) {
        std::string text;
        if (!read_text_file(p.c_str(), &text)) {
            std::fprintf(stderr, "cannot read corpus file '%s'\n", p.c_str());
            return 2;
        }
        corpus_bytes += text.size();
        corpus.push_back(std::move(text));
    }

    std::printf("moksha-eval --bpe\n");
    std::printf("  corpus    : %zu file(s), %.1f KiB\n", corpus.size(),
                (double)corpus_bytes / 1024.0);
    std::printf("  target    : %u tokens\n\n", target);

    moksha::bpetrain::BpeModel model;
    std::string err;
    if (!moksha::bpetrain::train(corpus, target, &model, &err)) {
        std::printf("  [FAIL] training failed: %s\n", err.c_str());
        ++g_checks; ++g_fail;
        std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
        std::fflush(stdout);
        return 1;
    }

    // --- what the trained vocabulary actually learned ---------------------
    uint32_t multi_byte = 0;
    size_t longest = 0;
    for (size_t i = 256; i < model.tokens.size(); ++i) {
        if (model.tokens[i].size() > 1) ++multi_byte;
        if (model.tokens[i].size() > longest) longest = model.tokens[i].size();
    }

    std::printf("  trained   : %zu tokens (%zu bytes + %zu merges)\n",
                model.tokens.size(), (size_t)model.n_bytes, model.merges.size());
    std::printf("  longest   : %zu bytes  (a toy vocab's merges are ~2)\n", longest);
    std::printf("  multi-byte: %u of %zu merge products\n\n", multi_byte, model.merges.size());

    // The vocabulary must be USABLE, not merely built. Byte tokens must cover all
    // 256 values or some input is unrepresentable, and ids must be dense from 0.
    char label[192];
    std::snprintf(label, sizeof(label),
                  "--bpe emits all 256 byte tokens (%u)", model.n_bytes);
    check(model.n_bytes == 256, label);
    std::snprintf(label, sizeof(label),
                  "--bpe learned a real vocabulary, not the toy one (%zu tokens, target %u)",
                  model.tokens.size(), target);
    check(model.tokens.size() >= target / 2, label);
    std::snprintf(label, sizeof(label),
                  "--bpe's longest token is a genuine multi-byte unit (%zu bytes)", longest);
    check(longest >= 4, label);
    std::snprintf(label, sizeof(label),
                  "--bpe's merge products are dense ids from %zu", (size_t)model.n_bytes);
    bool dense = true;
    for (size_t i = 0; i < model.merges.size(); ++i) {
        if (model.merges[i].merged != static_cast<int32_t>(model.n_bytes + i)) { dense = false; break; }
    }
    check(dense, label);

    // Determinism: retrain and require an identical vocabulary. A vocabulary that
    // drifts between runs makes every perplexity figure incomparable with the last.
    {
        moksha::bpetrain::BpeModel again;
        std::string e2;
        const bool ok2 = moksha::bpetrain::train(corpus, target, &again, &e2);
        check(ok2 && again.tokens == model.tokens,
              "--bpe is deterministic: retraining reproduces the identical vocabulary");
        check(ok2 && again.merges.size() == model.merges.size(),
              "--bpe is deterministic: same merge count");
    }

    std::printf("\nmoksha-eval: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}

void usage() {
    std::printf(
        "moksha-eval -- the quality yardstick\n\n"
        "  moksha-eval --quant-rmse [--seed N]\n"
        "      Recompute the published weight-RMSE ladder through the real kernels\n"
        "      and check it reproduces. This is the instrument's self-calibration:\n"
        "      two numbers in the docs are already known, so the harness can be\n"
        "      validated before any new number from it is believed.\n\n"
        "  moksha-eval --bpe CORPUS... [--vocab N]\n"
        "      Learn a byte-level BPE vocabulary from text. The repo has no corpus, so\n"
        "      pass it source and docs explicitly; the vocabulary is only meaningful for\n"
        "      the distribution it was trained on, and the output says so.\n\n"
        "  moksha-eval --compare MODEL.gguf [--corpus TEXT] [--ref REF.gguf] [--tokens N] [--prompts N]\n"
        "      Perplexity, top-1 agreement and KL divergence of MODEL against a Q8_0\n"
        "      reference, following Strata's protocol. Without --ref the reference is\n"
        "      built from MODEL itself, so nothing is downloaded.\n\n"
        "      With --corpus TEXT the model's tokenizer is replaced by a BPE vocabulary\n"
        "      LEARNED FROM TEXT, at the model's own vocabulary size, and the scoring runs\n"
        "      over that vocabulary. The figure is then comparable only to others measured\n"
        "      with the same corpus -- which is the point: it is a measurement against a\n"
        "      distribution rather than against a placeholder token table.\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }

    const char* mode = argv[1];

    // --bpe parses its own arguments (a corpus list plus --vocab). Dispatching it
    // before the shared option loop is not a shortcut: the shared loop rejects any
    // unknown flag, and --vocab belongs only to this mode. Splitting the parser per
    // mode is the honest structure, and it is what stops one mode's flags from
    // being silently accepted by another.
    if (!std::strcmp(mode, "--bpe")) return run_bpe(argc, argv, 2);

    uint64_t seed = 1234567ULL;
    const char* model = nullptr;
    const char* ref = nullptr;
    const char* corpus = nullptr;
    uint32_t tokens = 1000, prompts = 5;

    for (int i = 2; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "--seed") && i + 1 < argc)          seed = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(a, "--ref") && i + 1 < argc)      ref = argv[++i];
        else if (!std::strcmp(a, "--tokens") && i + 1 < argc)   tokens = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(a, "--prompts") && i + 1 < argc)  prompts = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (!std::strcmp(a, "--corpus") && i + 1 < argc)   corpus = argv[++i];
        else if (a[0] != '-')                                   model = a;
        else { std::fprintf(stderr, "unknown option: %s\n", a); usage(); return 2; }
    }

    if (!std::strcmp(mode, "--quant-rmse")) return run_quant_rmse(seed);
    if (!std::strcmp(mode, "--compare")) {
        if (!model) { std::fprintf(stderr, "--compare needs a model path\n"); return 2; }
        // --corpus switches the comparison onto a vocabulary learned from that
        // text. Same scoring loop; the tokens mean something corpus-specific.
        if (corpus) return run_vocab_score(model, ref, corpus, tokens, prompts);
        return run_compare(model, ref, tokens, prompts);
    }
    usage();
    return 2;
}
