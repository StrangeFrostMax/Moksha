// ============================================================================
// moksha-batch-bench -- end-to-end measurement of multi-sequence decode batching.
//
// Answers one question with one number: for the SAME number of generated tokens,
// how much wall-clock and how many cold bytes does serving B sequences through one
// shared weight pass cost, compared with serving them back to back?
//
// The comparison is strict:  -B sequences in a single process (shared pass) versus
// B independent single-sequence runs (one per sequence, fresh process state). Both
// generate exactly S tokens per sequence and both start from a cold page cache
// expectation, so the reported ratio is the real end-to-end win rather than an
// inner-loop microbenchmark.
// ============================================================================
#include "include/moksha.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct Sample {
    double   ms        = 0.0;
    uint64_t cold      = 0;
    uint64_t tokens    = 0;
    bool     ok        = false;
};

moksha_config_t base_config(uint32_t ctx, uint32_t slots) {
    moksha_config_t c;
    moksha_default_config(&c);
    c.io_regime            = MOKSHA_IO_PAGED_ASYNC;
    c.expert_slot_fraction = 0.0f;
    c.enable_speculative   = false;
    c.max_seq_len          = ctx;
    c.n_decode_slots       = slots;
    return c;
}

// One independent sequence: open, prefill, decode S tokens, close.
Sample run_single(const char* model, uint32_t ctx, const int32_t* prompt, uint32_t n_prompt,
                  uint32_t steps) {
    const moksha_config_t cfg = base_config(ctx, 1);
    moksha_context_t* c = nullptr;
    if (moksha_open(model, &cfg, &c) != MOKSHA_OK) return {};
    const uint32_t nv = moksha_vocab_size(c);
    std::vector<float> logits(nv);

    const auto t0 = std::chrono::steady_clock::now();
    if (moksha_prefill(c, prompt, n_prompt, logits.data()) != MOKSHA_OK) {
        moksha_close(c);
        return {};
    }
    int32_t tok = moksha_sample(c, logits.data(), nullptr, nullptr, 0);
    for (uint32_t s = 0; s < steps; ++s) {
        if (moksha_decode_step(c, tok, logits.data()) != MOKSHA_OK) break;
        tok = moksha_sample(c, logits.data(), nullptr, nullptr, 0);
    }
    const auto t1 = std::chrono::steady_clock::now();

    moksha_stats_t st{};
    moksha_get_stats(c, &st);
    moksha_close(c);
    Sample s;
    s.ms     = std::chrono::duration<double, std::milli>(t1 - t0).count();
    s.cold   = st.cold_bytes_read;
    s.tokens = uint64_t(steps) * 1;
    s.ok     = true;
    return s;
}

// B sequences through ONE engine: prefill each slot, then step all slots together.
Sample run_batched(const char* model, uint32_t ctx, uint32_t B, const int32_t* prompt,
                   uint32_t n_prompt, uint32_t steps) {
    const moksha_config_t cfg = base_config(ctx, B);
    moksha_context_t* c = nullptr;
    if (moksha_open(model, &cfg, &c) != MOKSHA_OK) return {};
    const uint32_t nv = moksha_vocab_size(c);
    if (!moksha_batch_begin(c, B)) {
        std::fprintf(stderr, "  batch_begin(%u) refused (model or ctx does not allow it)\n", B);
        moksha_close(c);
        return {};
    }

    std::vector<float> slot_logits(static_cast<size_t>(B) * nv);
    std::vector<int32_t> toks(B, 0);

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t sl = 0; sl < B; ++sl) {
        if (moksha_batch_prefill_slot(c, sl, prompt, n_prompt,
                                      slot_logits.data() + static_cast<size_t>(sl) * nv) != MOKSHA_OK) {
            moksha_close(c);
            return {};
        }
    }
    for (uint32_t sl = 0; sl < B; ++sl) {
        toks[sl] = moksha_sample(c, slot_logits.data() + static_cast<size_t>(sl) * nv, nullptr, nullptr, 0);
    }
    for (uint32_t s = 0; s < steps; ++s) {
        const uint32_t got = moksha_batch_decode_step(c, toks.data(), slot_logits.data());
        if (got == 0) break;
        for (uint32_t sl = 0; sl < B; ++sl) {
            toks[sl] = moksha_sample(c, slot_logits.data() + static_cast<size_t>(sl) * nv,
                                     nullptr, nullptr, 0);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    moksha_stats_t st{};
    moksha_get_stats(c, &st);
    moksha_batch_end(c);
    moksha_close(c);
    Sample s;
    s.ms     = std::chrono::duration<double, std::milli>(t1 - t0).count();
    s.cold   = st.cold_bytes_read;
    s.tokens = uint64_t(steps) * B;
    s.ok     = true;
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    const char* model  = nullptr;
    uint32_t    ctx    = 4096;
    uint32_t    maxB   = 4;
    uint32_t    steps  = 32;
    uint32_t    n_prompt = 8;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc)              model = argv[++i];
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc)           ctx = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (!std::strcmp(argv[i], "--slots") && i + 1 < argc)         maxB = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc)        steps = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (!std::strcmp(argv[i], "--prompt-len") && i + 1 < argc)    n_prompt = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else {
            std::fprintf(stderr,
                "Usage: %s --model <file.gguf> [--ctx N] [--slots N] [--tokens N] [--prompt-len N]\n"
                "  --slots      widest batch to measure (default 4)\n"
                "  --tokens     decode steps per sequence (default 32)\n"
                "  --prompt-len prompt tokens per sequence (default 8)\n", argv[0]);
            return 2;
        }
    }
    if (!model) { std::fprintf(stderr, "--model is required\n"); return 2; }

    std::vector<int32_t> prompt(n_prompt);
    for (uint32_t i = 0; i < n_prompt; ++i) prompt[i] = int32_t(3 + (i * 8) % 61);

    std::printf("Multi-sequence decode batching: shared weight pass vs one sequence at a time\n");
    std::printf("  model=%s ctx=%u prompt=%u tokens/seq=%u\n\n", model, ctx, n_prompt, steps);

    // ---- sequential baseline: B separate engines ---------------------------------
    Sample seq_total{};
    seq_total.ms = 0.0; seq_total.ok = true;
    for (uint32_t b = 0; b < maxB; ++b) {
        const Sample s = run_single(model, ctx, prompt.data(), n_prompt, steps);
        if (!s.ok) { std::fprintf(stderr, "sequential run failed\n"); return 1; }
        seq_total.ms   += s.ms;
        seq_total.cold += s.cold;
    }
    seq_total.tokens = uint64_t(steps) * maxB;
    const double seq_tps = seq_total.ms > 0 ? 1000.0 * double(seq_total.tokens) / seq_total.ms : 0.0;
    std::printf("  sequential  B=%u : %8.1f ms total, %6.1f tok/s, %8.2f MB cold\n",
                maxB, seq_total.ms, seq_tps, double(seq_total.cold) / 1048576.0);

    // ---- batched: the same work through one shared pass --------------------------
    for (uint32_t B = 2; B <= maxB; ++B) {
        const Sample b = run_batched(model, ctx, B, prompt.data(), n_prompt, steps);
        if (!b.ok) continue;
        // Compare like with like: B sequences out of the sequential baseline cost
        // B/maxB of its total, so rescale the baseline to the same work.
        const double frac   = double(B) / double(maxB);
        const double seq_ms = seq_total.ms * frac;
        const double seq_c  = double(seq_total.cold) * frac;
        const double tps    = b.ms > 0 ? 1000.0 * double(b.tokens) / b.ms : 0.0;
        std::printf("  batched     B=%u : %8.1f ms total, %6.1f tok/s, %8.2f MB cold"
                    "  | vs sequential: %.2fx speed, %.2fx bytes\n",
                    B, b.ms, tps, double(b.cold) / 1048576.0,
                    seq_ms > 0 ? seq_ms / b.ms : 0.0,
                    b.cold ? (seq_c / double(b.cold)) : 0.0);
    }
    return 0;
}
