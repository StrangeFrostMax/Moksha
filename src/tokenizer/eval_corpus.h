// ============================================================================
// The corpus a moksha-eval --compare run scores.
//
// Lives in the library rather than in the tool because the tool and its gate must
// score the IDENTICAL sequence. They drifted once: an earlier Gate AF12
// reimplemented this padding rule with a different length, so the tool scored 34
// tokens and the oracle 33, and their means differed by 0.019 nats for reasons
// that had nothing to do with the measurement. One definition removes the
// opportunity.
// ============================================================================

#ifndef MOKSHA_EVAL_CORPUS_H
#define MOKSHA_EVAL_CORPUS_H

#include <cstdint>
#include <string>

namespace moksha {

// Build prompt `p`'s text, padded until it is at least want*4 bytes so that a
// --tokens budget actually controls how much is scored.
//
// The text is non-repeating prose, and the prompts are non-overlapping slices of
// it. It used to be five English sentences repeated to fill the budget, which
// produced 95% top-1 accuracy on a real checkpoint -- a repeated sequence is almost
// entirely predictable from its own prefix, so the score measured copying rather
// than language modelling. A corpus every model predicts cannot detect a
// regression. See the block comment in eval_corpus.cpp.
void eval_prompt_text(uint32_t p, uint32_t want, std::string* out);

// The fraction of scored positions whose token is exactly the token that followed
// the same id at its previous occurrence -- i.e. how much of the score could be
// earned by copying rather than predicting.
//
// REPEATED TEXT SCORES NEAR 1.0. Prose scores low. This is not a quality metric; it
// is a guard against the corpus above quietly becoming repetitive again, which is
// exactly what happened before and went unnoticed because nothing measured it.
double eval_corpus_predictability(const int32_t* ids, uint32_t n);

} // namespace moksha

#endif // MOKSHA_EVAL_CORPUS_H
