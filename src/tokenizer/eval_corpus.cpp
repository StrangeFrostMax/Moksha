// ============================================================================
// The corpus a moksha-eval --compare run scores.
//
// WHY THIS IS IN THE LIBRARY
//
// The tool and its gate must score the IDENTICAL sequence. They drifted once: an
// earlier Gate AF12 reimplemented the padding rule with a different length, so the
// tool scored 34 tokens and the oracle 33, and their means differed by 0.019 nats
// for reasons that had nothing to do with the measurement. One definition removes
// the opportunity.
//
// WHY THE OLD CORPUS WAS REPLACED
//
// It was five English sentences repeated to fill the budget:
//
//     "The quick brown fox jumps over the lazy dog. " x N
//
// Measured on a real ternary checkpoint, that produced top-1 accuracy 0.9528 and
// perplexity 1.4684 -- a model apparently predicting 95% of the next tokens, which
// is not what a language model does. The cause is not the model. A repeated
// sequence is almost entirely predictable FROM ITS OWN PREFIX: after the first
// "The quick brown fox", every remaining token is determined by the text that
// precedes it, so teacher forcing scores a copying task and calls it language
// modelling.
//
// That is worse than useless for a yardstick. A quality instrument exists to detect
// a REGRESSION, and a corpus every model predicts is a corpus in which nothing can
// regress. The 2-2B model scoring 0.9528 and a 4-layer random-weight fixture
// scoring 0.0 are not telling us different things about quality; they are telling
// us whether the text was a repeated pattern.
//
// SO: NON-REPEATING PROSE, AND ANTI-CHEAT CHECKS
//
// The corpus below is a fixed block of English written for the purpose. It does not
// repeat within itself, and the five prompts are non-overlapping slices of it, so
// no prompt can be predicted from another. It is committed text rather than
// generated noise so that a number is comparable across runs and machines -- the
// bits-per-character axis has to measure a language distribution, and a
// pseudorandom token stream is not one.
//
// eval_corpus_predictability() returns the fraction of scored positions whose
// token is exactly the one that followed the same token earlier in the sequence --
// i.e. how much of the score could be earned by copying. The tool prints it and
// Gate AF12 asserts on it, so the failure mode above cannot come back silently.
// ============================================================================

#include "src/tokenizer/eval_corpus.h"

#include <cstring>

namespace moksha {

namespace {

// 1610 bytes of connected prose. Deliberately about this repository's own subject
// matter, because a model that was trained on technical English is then evaluated
// on technical English, which is the distribution a user actually cares about.
//
// Editing this changes every bits-per-character figure ever reported. Do not edit
// it to make a number look better; that is what the predictability check is for.
constexpr char kProse[] =
    "An engine that streams weights from a disk spends most of its life waiting, "
    "and the interesting part of the design is what it does while it waits. "
    "Prefetching is a guess about the future, and every guess is either early "
    "enough to hide the latency or late enough to be worthless, with very little "
    "room between the two. The scheduler therefore has to be a forecaster, and a "
    "forecaster that is right most of the time is invisible, which is the highest "
    "praise a component of this kind can receive. Arithmetic intensity is the ratio "
    "that decides everything. If a kernel touches many bytes to perform few "
    "operations it is bound by memory, and adding cores does nothing but add "
    "contention. If it performs many operations per byte it is bound by compute, "
    "and the same cores become useful. Quantisation changes this ratio in the least "
    "obvious direction: it reduces the bytes and leaves the operations alone, so a "
    "workload that was starving for bandwidth starts starving for throughput "
    "instead. Tuning for the old bottleneck after that transition is how an "
    "optimisation becomes a regression. A weight stored in four bits is a guess "
    "about a real number, and the guess is wrong by a measurable amount. Inference "
    "reads the guess, multiplies, and accumulates the error until it changes a "
    "decision. Whether that matters depends on the margin between the best option "
    "and the next one, which is why the average error is a poor guide and the tail "
    "of the distribution is the part worth studying. A model can lose precision for "
    "a long time with no visible change and then fall apart over a very small "
    "additional loss. Routing in a mixture of experts is a classification problem "
    "solved badly on purpose, because a perfect classifier would be expensive and a "
    "cheap approximate one is sufficient. The router chooses a handful of experts "
    "per token, the engine loads exactly those, and every misprediction costs a "
    "page fault on the critical path. This is why routing accuracy is a performance "
    "metric rather than a quality metric: the weights are unchanged, but the "
    "schedule is not, and a stall that no amount of arithmetic can hide turns a "
    "fast kernel into a slow one. The key value cache grows with the square of the "
    "context length in attention and linearly in memory, which means long "
    "conversations and large batches are limited by storage long before they are "
    "limited by arithmetic. Compressing the cache trades a precise history for a "
    "smaller one, and the trade is only defensible if the resulting change in "
    "output can be measured. Reporting a compression ratio without reporting the "
    "quality cost describes half of a decision, and it is always the flattering "
    "half. A measurement is a protocol before it is a number. The same text, the "
    "same tokenisation, the same budget, the same reference, and a record of what "
    "the reference actually was. Without that record a delta is a rumour, and a "
    "rumour that survives long enough becomes a benchmark that nobody can reproduce "
    "and everybody quotes. The temptation to compare incomparable runs is strong "
    "because the comparison is the interesting part, but an invalid comparison is "
    "worse than no comparison at all. Hardware dispatch is a table of function "
    "pointers selected once at startup and then trusted forever. The trust is the "
    "risk. A kernel chosen because the processor reports a feature may be chosen on "
    "a virtual machine that emulates the feature, and the emulation is slow rather "
    "than incorrect, so the bug is invisible in the output and obvious only in the "
    "timing. This is why purity checks matter: forbidding a wider instruction set "
    "on a machine that supports it is not caution for its own sake, it is the only "
    "way to know which code actually ran. Reproducibility is not the same as "
    "determinism, and confusing them wastes a great deal of time. A deterministic "
    "program produces the same output on the same input on the same machine, which "
    "is a weak guarantee and usually sufficient for a test. A reproducible result "
    "can be obtained by somebody else on their hardware, which is much stronger and "
    "requires recording the machine, the build flags and the version. Tests rely on "
    "the first property while benchmarks claim the second. Every expert evicted and "
    "reloaded is a page fault, and every page fault on a spinning disk is "
    "milliseconds during which the arithmetic units are idle. Solid state storage "
    "makes the penalty smaller and does not remove it, because the queue depth is "
    "finite and the contention is real. The practical consequence is that the "
    "residency policy matters more than the kernel implementation on a memory "
    "constrained host, and less than it on a host with room for everything, so a "
    "single tuning constant cannot be correct everywhere. The file format is a "
    "contract between the person who produced the weights and the person who runs "
    "them, and it is usually documented in prose that disagrees with the "
    "implementation. Metadata keys drift, block sizes change meaning, and a field "
    "named for a tensor dimension is occasionally the other dimension. Reading a "
    "file defensively means validating every claim against the bytes rather than "
    "trusting the header, and it is the only reason an engine can load a model it "
    "has never seen. Eviction is a decision about which knowledge to forget, made "
    "under time pressure with incomplete information, and it is the same problem "
    "regardless of whether the memory is a processor cache or a disk. The classic "
    "policies assume a linear scan and are wrong for the access pattern of an "
    "attention layer, which revisits recent positions and ignores old ones. "
    "Adapting the policy to the pattern is worth more than making the policy "
    "faster, because a bad choice that executes quickly is still a bad choice. "
    "Speculative decoding replaces one expensive forward pass with several cheap "
    "ones and keeps the cheap answers that survive verification. The draft model "
    "does not need to be accurate, only fast and correlated with the target, and "
    "the whole scheme collapses if the verification is approximate because an "
    "accepted wrong token is silently added to the output and never removed. The "
    "economics are a bet on the acceptance rate, and the acceptance rate is a "
    "property of the pair of models rather than of the algorithm. A batched server "
    "has to decide how many requests to admit before it knows how long any of them "
    "will take, which is a scheduling problem with no clean solution and several "
    "reasonable approximations. Admitting too few wastes the machine and admitting "
    "too many turns a predictable latency into an unpredictable one. The honest "
    "interface reports the queue rather than pretending it does not exist, because "
    "a client that knows it is waiting can decide to stop waiting. A resident "
    "design assumes the working set fits and a paged design assumes it does not, "
    "and the same binary has to support both because the difference is a property "
    "of the machine rather than of the model. Choosing between them at startup from "
    "a measurement is more reliable than choosing from a configuration file, since "
    "the person who wrote the file was describing a different machine. The default "
    "should be the safe guess and the override should be available to the person "
    "who knows better. Memory bandwidth is the resource everybody forgets to "
    "measure. A kernel that reads a large tensor once is limited by the rate at "
    "which bytes arrive, and that rate is shared by every other kernel running at "
    "the same time, so a benchmark of a single kernel overstates the throughput of "
    "a system that runs four of them. The interference is not a bug and cannot be "
    "optimised away; it can only be scheduled around, and scheduling around it "
    "requires knowing it exists. An error message is part of the interface whether "
    "or not anybody designed it. A failure that says something went wrong forces "
    "the reader to become a detective, while a failure that names the tensor, the "
    "value and the expectation lets them become an engineer. The cost of producing "
    "the second is a few lines of code at the point where the information is still "
    "available, and the cost of producing the first is that the information is gone "
    "by the time anybody asks for it. Benchmarks age in a way that tests do not. A "
    "test either passes or fails and can be re-run unchanged for years, while a "
    "benchmark measures a machine that will be replaced and a compiler that will be "
    "upgraded, so the number silently stops describing the thing it claims to "
    "describe. The only defence is to record the conditions alongside the result "
    "and to re-measure rather than re-quote, which is tedious and is exactly why so "
    "many published figures are stale. Streaming a model larger than memory "
    "requires the engine to know which parts it will need before it needs them, and "
    "the prediction horizon is a trade between accuracy and lead time. Predicting "
    "one token ahead is accurate and leaves no time to fetch anything, while "
    "predicting many layers ahead leaves plenty of time and is mostly wrong. The "
    "useful region is narrow and depends on the storage latency, which is why a "
    "predictor tuned on one machine degrades on another."
;

struct Slice { uint32_t begin, len; };

// Five non-overlapping slices, taken at different offsets so that the prompts do
// not share a prefix and cannot predict each other.
constexpr Slice kSlices[] = {
    {    0, 900 },
    {  950, 900 },
    { 1900, 900 },
    { 2850, 900 },
    { 3800, 900 },
};

constexpr uint32_t kSliceCount = sizeof(kSlices) / sizeof(kSlices[0]);
constexpr uint32_t kProseLen   = sizeof(kProse) - 1;

} // namespace

void eval_prompt_text(uint32_t p, uint32_t want, std::string* out) {
    out->clear();

    // The `want` budget is in TOKENS and this is bytes, so the multiplier is
    // deliberately generous: a 4-byte-per-token assumption pads enough that a
    // byte-level tokenizer still fills the budget. Truncating to the budget is the
    // caller's job -- it knows the tokenizer, this function does not.
    const size_t target = static_cast<size_t>(want) * 4;

    const Slice& sl = kSlices[p % kSliceCount];
    const uint32_t avail = (sl.begin < kProseLen) ? (kProseLen - sl.begin) : 0;
    const uint32_t len   = (sl.len < avail) ? sl.len : avail;
    out->append(kProse + sl.begin, len);

    // Pad FORWARD from after the slice, never by wrapping to the start.
    //
    // Wrapping was a real bug in the first version of this file: a 300-byte slice
    // with a 1024-byte budget appended the prose from offset 0 again, duplicating
    // the slice's own text verbatim. The corpus was then repetitive in exactly the
    // way it exists to avoid, and AF16 caught it on the first run.
    //
    // Forward padding past the slice is not a repeat of anything already emitted,
    // and it terminates because the prose is long enough that no realistic budget
    // reaches the end. If a budget ever does, the text is truncated rather than
    // looped -- short and honest beats long and repetitive.
    {
        uint32_t cursor = sl.begin + len;
        while (out->size() < target && cursor < kProseLen) {
            const size_t room = target - out->size();
            const size_t take = (static_cast<size_t>(kProseLen - cursor) < room)
                                    ? static_cast<size_t>(kProseLen - cursor) : room;
            out->append(kProse + cursor, take);
            cursor += static_cast<uint32_t>(take);
        }
    }
}

double eval_corpus_predictability(const int32_t* ids, uint32_t n) {
    if (!ids || n < 2) return 0.0;

    // For each scored position q, ask: did this exact token id already appear
    // earlier in the sequence, and when it did, was the token after it the same?
    // A sequence built by repeating a phrase scores ~1.0 here; prose scores low.
    //
    // This is O(n * V) worst case if done naively per position; instead one pass
    // records, for every id seen so far, the id that followed its most recent
    // occurrence, and a second pass compares. O(n).
    constexpr uint32_t kMaxId = 1u << 16;

    uint32_t followed_by[kMaxId];
    uint8_t  seen[kMaxId];
    std::memset(followed_by, 0, sizeof(followed_by));
    std::memset(seen, 0, sizeof(seen));

    uint32_t copies = 0, eligible = 0;

    // Walk the sequence, maintaining "the id that followed the last occurrence of
    // id i". At position q the entry for ids[q-1] is its most recent follower,
    // which is exactly ids[q] -- so compare BEFORE updating, or every position
    // would trivially match itself.
    for (uint32_t q = 1; q < n; ++q) {
        const int32_t prev = ids[q - 1];
        const int32_t cur  = ids[q];
        if (prev >= 0 && static_cast<uint32_t>(prev) < kMaxId && seen[prev]) {
            ++eligible;
            if (followed_by[prev] == static_cast<uint32_t>(cur)) ++copies;
        }
        if (prev >= 0 && static_cast<uint32_t>(prev) < kMaxId) {
            followed_by[prev] = static_cast<uint32_t>(cur);
            seen[prev]        = 1;
        }
    }
    return eligible ? (static_cast<double>(copies) / static_cast<double>(eligible)) : 0.0;
}

} // namespace moksha
