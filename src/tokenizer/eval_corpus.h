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
void eval_prompt_text(uint32_t p, uint32_t want, std::string* out);

} // namespace moksha

#endif // MOKSHA_EVAL_CORPUS_H
