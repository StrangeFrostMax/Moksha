// ============================================================================
// The Binder manifest -- one table that knows about every engine knob.
//
// WHY THIS EXISTS
//
// Ten-plus knobs have shipped reachable from `moksha-cli` and unreachable from
// `moksha-serve`: `--early-exit`, `--transition-pred`, `--ard-eps`, the loop
// placement family, `--routing-beta`, `--logical-experts`. Nobody decided that.
// Each was added to the tool it was being developed in, the other tool was not
// touched, and nothing compared the two. The audit calls this finding F1 and has
// now recorded it three times in different subsystems.
//
// The defect is not any one flag. It is that a knob can exist in the engine and
// in one entry point while the other entry point has no way to know it should.
// A flag-parity test written against today's flags would have caught today's gap
// and nothing else, so this table is the list, and the gate is what keeps the
// list equal to reality.
//
// THE THREE CHANNELS, WHICH IS THE PART EASY TO GET WRONG
//
// A knob reaches the engine through one of three paths, and a parity test that
// only knows about the first would miss two thirds of the surface:
//
//   CONFIG   a field in moksha_config_t, set before moksha_open.
//   MUTATOR  a post-open call: moksha_set_early_exit, moksha_set_kv_top_m,
//            moksha_kv_autotune_begin. Not a config field at all -- early exit is
//            the whole of moksha_early_exit_config_t, a second struct with its
//            own setter. A field-parity test cannot see it, and `--early-exit`
//            being CLI-only today proves that.
//   COMPILE  a build-time choice. Not addressable at runtime by design.
//
// TIERS, SO "MISSING" AND "DECIDED" STOP LOOKING THE SAME
//
// A gap and a decision are indistinguishable in a codebase unless one is written
// down. Every knob declares a tier and, for each entry point, whether it is
// exposed there. LAB and EXPERIMENT knobs may be deliberately CLI-only; that is
// a decision, recorded, and the gate enforces that every one of them IS recorded.
// What the gate refuses is an unlisted knob, or a listed knob whose declared
// reachability disagrees with the source.
// ============================================================================

#ifndef MOKSHA_BINDER_H
#define MOKSHA_BINDER_H

#include <cstdint>

namespace moksha {
namespace binder {

// Which entry point exposes a knob.
struct Reach {
    bool cli;
    bool serve;
    // True only when the entry point can reach the knob *and* a gate exercises
    // that path. Declared reachability without a gate is a hope.
    bool gated;
};

enum class Channel : uint8_t { CONFIG, MUTATOR, COMPILE };

enum class Tier : uint8_t {
    CORE,        // changes correctness or quality; always compiled
    PERF,        // changes speed at equal quality
    EXPERIMENT,  // unverified, may regress; off by default
    LAB,         // needs a fixture or hardware we do not have; CLI only by decision
};

const char* channel_name(Channel c);
const char* tier_name(Tier t);

struct Knob {
    // The moksha_config_t field name, or for MUTATOR the API function name, or
    // for COMPILE a short identifier. This is the key the gate matches source
    // against, so it must be the literal identifier.
    const char* name;
    Channel     channel;
    Tier        tier;
    // The CLI flag that reaches it, or nullptr when the knob has no flag.
    const char* flag;
    Reach       reach;
    // Why the reachability looks the way it does. Required for any knob that is
    // not reachable from both entry points: the gate rejects an unexplained gap,
    // which is the entire mechanism by which "accidental" stops being possible.
    const char* rationale;
};

// The table. Populated in binder.cpp so the header stays readable.
const Knob* knobs();
uint32_t    knob_count();

} // namespace binder
} // namespace moksha

#endif // MOKSHA_BINDER_H
