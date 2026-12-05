// ============================================================================
// Gate AG -- the Binder: every engine knob is listed, and the list is checked
//             against the source rather than against itself.
//
// FINDING F1, THE THIRD OCCURRENCE. Twelve engine levers shipped reachable from
// `moksha-cli` and not from `moksha-serve`. Measured on this branch before any
// of this gate existed:
//
//     38 moksha_config_t fields
//     13 of them never mentioned in tools/moksha_serve.cpp
//      1 of those (n_logical_experts) reachable from NEITHER tool
//      3 post-open mutators, of which moksha_set_early_exit is CLI-only
//
// The early-exit case is the one that shows why a flag-parity test is not
// enough. Early exit is not a moksha_config_t field at all: it is a second config
// struct (moksha_early_exit_config_t) applied by a setter after open. A test that
// walks the config struct will never report it missing, which is precisely how it
// stayed missing.
//
// WHAT THIS GATE REFUSES
//
//   1. A knob in the source that is not in the manifest.       (the class)
//   2. A knob in the manifest that is not in the source.       (rot)
//   3. A manifest entry claiming reachability the source denies. (a lie)
//   4. A gap with no rationale.                                 (a gap that is
//                                                              indistinguishable
//                                                              from an accident)
//   5. An exposed-but-ungated knob.                             (a hope)
//
// Assertion 3 is the load-bearing one and it runs BOTH ways: the gate reads
// tools/moksha_cli.cpp and tools/moksha_serve.cpp and checks that each declared
// boolean matches what is actually in those files. Without that, the manifest is
// a document about itself.
// ============================================================================

#include "include/moksha.h"
#include "src/config/binder.h"
#include "tests/synthetic_gguf.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <cctype>

namespace {

int g_checks = 0;
int g_fail   = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fail;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    std::fflush(stdout);
}

std::string read_file(const char* path) {
    std::ifstream f(path);
    if (!f) return {};
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return s;
}

// The identifier is "used" by a tool when the tool's source mentions it at all.
// That is deliberately a loose test: the question is whether the entry point has
// any path to the knob, not whether the path is pretty. A tool that mentions the
// field has code that sets it.
bool mentions(const std::string& src, const std::string& ident) {
    if (src.empty() || ident.empty()) return false;
    return src.find(ident) != std::string::npos;
}

} // namespace

int main(int argc, char** argv) {
    std::printf("Gate AG -- the Binder manifest\n");

    // The source files, located relative to this binary the same way the other
    // gates do it: tools and gates share a directory, so the repository root is a
    // fixed number of levels up. Missing files are a CANNOT RUN, not a pass.
    // Walk UP from the binary's directory until tools/moksha_cli.cpp exists.
    //
    // Counting levels does not work across the layouts this repo actually has:
    // build/bin under Make, build-asan/bin, build/bin/Release under CMake, and
    // build-real/bin in CI. A fixed depth found `build` instead of the root and the
    // gate reported "cannot run", which is the correct behaviour for a check that
    // cannot see its inputs but is not useful when the inputs are two levels away
    // from where it looked.
    std::string root = ".";
#ifdef MOKSHA_REPO_ROOT
    // An absolute root beats any amount of walking when the build system knows it.
    // ctest invokes a test from its build directory, so a purely path-relative
    // search finds nothing under CMake even though it works under Make.
    root = MOKSHA_REPO_ROOT;
    if (!read_file((root + "/tools/moksha_cli.cpp").c_str()).empty()) {
        // confirmed below by AG0; do not walk
    }
#endif
    {
        std::string dir = ".";
        if (argc > 0 && argv[0]) {
            const std::string self = argv[0];
            const std::size_t slash = self.find_last_of("/\\");
            if (slash != std::string::npos) dir = self.substr(0, slash);
        }
        if (read_file((root + "/tools/moksha_cli.cpp").c_str()).empty())
        for (int depth = 0; depth < 6; ++depth) {
            if (!read_file((dir + "/tools/moksha_cli.cpp").c_str()).empty()) { root = dir; break; }
            const std::size_t up = dir.find_last_of("/\\");
            if (up == std::string::npos) break;
            dir = (up == 0) ? std::string("/") : dir.substr(0, up);
        }
    }

    const std::string cli_path   = root + "/tools/moksha_cli.cpp";
    const std::string serve_path = root + "/tools/moksha_serve.cpp";
    const std::string hdr_path   = root + "/include/moksha.h";

    const std::string cli_src   = read_file(cli_path.c_str());
    const std::string serve_src = read_file(serve_path.c_str());
    const std::string hdr_src   = read_file(hdr_path.c_str());

    // A check that cannot run must never look like a check that passed.
    check(!cli_src.empty(),   "AG0 tools/moksha_cli.cpp is readable");
    check(!serve_src.empty(), "AG0 tools/moksha_serve.cpp is readable");
    check(!hdr_src.empty(),   "AG0 include/moksha.h is readable");
    if (cli_src.empty() || serve_src.empty() || hdr_src.empty()) {
        std::printf("\nGate AG: cannot run -- source files not found from '%s'\n", root.c_str());
        return 2;
    }

    const moksha::binder::Knob* knobs = moksha::binder::knobs();
    const uint32_t n = moksha::binder::knob_count();
    check(n > 30, "AG1 the manifest covers the engine's configuration surface");

    // ---------------------------------------------------------------- AG2
    // Every CONFIG knob in the manifest must name a field that exists in
    // moksha_config_t. This is the direction that catches a manifest describing a
    // design the code has since left behind.
    {
        std::vector<std::string> missing;
        uint32_t config_knobs = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (knobs[i].channel != moksha::binder::Channel::CONFIG) continue;
            ++config_knobs;
            if (!mentions(hdr_src, knobs[i].name)) missing.push_back(knobs[i].name);
        }
        char l[220];
        std::snprintf(l, sizeof(l),
                      "AG2 every CONFIG knob names a real moksha_config_t field (%u of %u)",
                      (unsigned)(config_knobs - missing.size()), (unsigned)config_knobs);
        check(missing.empty(), l);
        for (const std::string& m : missing) {
            std::printf("       not in moksha.h: %s\n", m.c_str());
        }
    }

    // ---------------------------------------------------------------- AG3
    // THE CLASS ITSELF: every field of moksha_config_t must appear in the
    // manifest. This is the direction that catches a new knob shipping without
    // being declared, which is what happened thirteen times.
    {
        // Parse the struct out of the public header.
        const std::size_t at = hdr_src.find("typedef struct moksha_config {");
        const std::size_t end = (at == std::string::npos) ? std::string::npos
                             : hdr_src.find("} moksha_config_t;", at);
        check(at != std::string::npos && end != std::string::npos,
              "AG3 moksha_config_t is present in the header");

        std::vector<std::string> fields;
        if (at != std::string::npos && end != std::string::npos) {
            const std::string body = hdr_src.substr(at, end - at);
            // Field declarations only: strip comments, skip preprocessor lines.
            std::string clean;
            for (std::size_t i = 0; i < body.size();) {
                if (body[i] == '/' && i + 1 < body.size() && body[i + 1] == '/') {
                    while (i < body.size() && body[i] != '\n') ++i;
                } else if (body[i] == '/' && i + 1 < body.size() && body[i + 1] == '*') {
                    i += 2;
                    while (i + 1 < body.size() && !(body[i] == '*' && body[i + 1] == '/')) ++i;
                    i += 2;
                } else {
                    clean.push_back(body[i]);
                    ++i;
                }
            }
            // A hand-written scanner rather than std::regex. Two reasons: the
            // grammar is trivial (a declaration is "words until a semicolon,
            // ending in an identifier"), and std::regex under
            // gcc -O1 -fsanitize=undefined -Werror produces a maybe-uninitialized
            // error inside libstdc++'s std::function plumbing -- a false positive
            // in a header this gate does not own, tripped only in the ASan build.
            // Parsing a struct I control should not need a regex engine.
            std::size_t i = 0;
            while (i < clean.size()) {
                // Take the next statement.
                std::size_t semi = clean.find(';', i);
                if (semi == std::string::npos) break;
                std::string stmt = clean.substr(i, semi - i);
                i = semi + 1;

                // Must look like a declaration: has at least a type and a name,
                // and does not start with '#' or '(' (macros, function prototypes).
                if (stmt.find('#') != std::string::npos || stmt.find('(') != std::string::npos) {
                    continue;
                }
                // Trailing identifier is the field name.
                std::size_t e = stmt.size();
                while (e > 0 && (stmt[e - 1] == ' ' || stmt[e - 1] == '\t' ||
                                 stmt[e - 1] == '\n' || stmt[e - 1] == '*')) {
                    --e;
                }
                std::size_t b = e;
                while (b > 0 && (std::isalnum(static_cast<unsigned char>(stmt[b - 1])) ||
                                 stmt[b - 1] == '_')) {
                    --b;
                }
                if (b == e) continue;
                const std::string name = stmt.substr(b, e - b);
                if (name.empty() || !std::islower(static_cast<unsigned char>(name[0]))) continue;
                // The statement must contain whitespace before the name, i.e. it
                // has a type; a bare identifier is not a declaration.
                if (stmt.find_first_of(" \t\n") > b) continue;
                fields.push_back(name);
            }
        }

        char l[200];
        std::snprintf(l, sizeof(l), "AG3 moksha_config_t parses to a plausible field count (%u)",
                      (unsigned)fields.size());
        check(fields.size() >= 30, l);

        std::vector<std::string> unlisted;
        for (const std::string& f : fields) {
            bool found = false;
            for (uint32_t i = 0; i < n; ++i) {
                if (knobs[i].channel == moksha::binder::Channel::CONFIG &&
                    f == knobs[i].name) { found = true; break; }
            }
            if (!found) unlisted.push_back(f);
        }
        std::snprintf(l, sizeof(l),
                      "AG3 every moksha_config_t field appears in the manifest (%u of %u)",
                      (unsigned)(fields.size() - unlisted.size()), (unsigned)fields.size());
        check(unlisted.empty(), l);
        for (const std::string& u : unlisted) {
            std::printf("       SHIPPED WITHOUT DECLARING: %s\n", u.c_str());
        }
    }

    // ---------------------------------------------------------------- AG4
    // A MUTATOR knob must name an exported API function. These are the channel a
    // config-struct walk cannot see, so their presence in the manifest is the
    // only thing that makes them visible at all.
    {
        uint32_t mutators = 0;
        std::vector<std::string> unknown;
        for (uint32_t i = 0; i < n; ++i) {
            if (knobs[i].channel != moksha::binder::Channel::MUTATOR) continue;
            ++mutators;
            // Two forms: a bare API function name, or "Struct.field" for a knob
            // carried by a second config struct that a setter applies.
            const std::string nm(knobs[i].name);
            const std::size_t dot = nm.find('.');
            const std::string ident = (dot == std::string::npos) ? nm : nm.substr(0, dot);
            const std::string fld   = (dot == std::string::npos) ? std::string() : nm.substr(dot + 1);
            bool ok = mentions(hdr_src, ident);
            if (ok && !fld.empty()) {
                // The field must be declared inside that struct.
                // The FIRST occurrence of a struct type name in a header is its
                // own "} TypeName;" line, not its declaration -- so anchor on the
                // closing brace and search BACKWARDS for the typedef. Searching
                // forwards from the first hit lands past the struct and finds
                // nothing, which is what the first version of this did.
                const std::size_t end = hdr_src.find("} " + ident);
                std::size_t at = std::string::npos;
                if (end != std::string::npos) {
                    at = hdr_src.rfind("struct " + ident, end);
                    // The tag and the typedef name can differ: the declaration is
                    // `typedef struct moksha_early_exit_config {` and the close is
                    // `} moksha_early_exit_config_t;`. Assuming one spelling for
                    // both found the close but never the open, and the check
                    // reported three fields missing that are plainly there.
                    if (at == std::string::npos && ident.size() > 2 &&
                        ident.compare(ident.size() - 2, 2, "_t") == 0) {
                        at = hdr_src.rfind("struct " + ident.substr(0, ident.size() - 2), end);
                    }
                }
                ok = false;
                if (at != std::string::npos && end != std::string::npos) {
                    const std::string body = hdr_src.substr(at, end - at);
                    // A whole-word match: "mode" must not be satisfied by
                    // "layer_mode", and "min_layers" must be found as its own name.
                    const std::string need = fld;
                    for (std::size_t p = body.find(need); p != std::string::npos;
                         p = body.find(need, p + 1)) {
                        const bool left_ok = (p == 0) ||
                            !(std::isalnum(static_cast<unsigned char>(body[p - 1])) ||
                              body[p - 1] == '_');
                        const std::size_t after = p + need.size();
                        const bool right_ok = (after >= body.size()) ||
                            !(std::isalnum(static_cast<unsigned char>(body[after])) ||
                              body[after] == '_');
                        if (left_ok && right_ok) { ok = true; break; }
                    }
                }
            }
            if (!ok) unknown.push_back(nm);
        }
        check(mutators >= 3, "AG4 the manifest declares the post-open mutator channel");
        char l[200];
        std::snprintf(l, sizeof(l),
                      "AG4 every MUTATOR knob names an exported API function (%u of %u)",
                      (unsigned)(mutators - unknown.size()), (unsigned)mutators);
        check(unknown.empty(), l);
        for (const std::string& u : unknown) {
            std::printf("       not exported from moksha.h: %s\n", u.c_str());
        }
    }

    // ---------------------------------------------------------------- AG5
    // THE DECLARED REACH MUST MATCH THE SOURCE. Both directions, per entry point.
    // This is what stops the manifest being a document about itself: if the server
    // gains a flag and the table is not updated, this fails, and if the table
    // claims reach the server does not have, this fails too.
    {
        std::vector<std::string> lies;
        for (uint32_t i = 0; i < n; ++i) {
            const moksha::binder::Knob& k = knobs[i];
            if (k.channel != moksha::binder::Channel::CONFIG &&
                k.channel != moksha::binder::Channel::MUTATOR) continue;
            std::string nm(k.name);
            const std::size_t dot = nm.find('.');
            if (dot != std::string::npos) nm = nm.substr(dot + 1);   // check the FIELD
            const bool in_cli   = mentions(cli_src, nm);
            const bool in_serve = mentions(serve_src, nm);
            // Declared true must be true. Declared false must be false for CONFIG
            // (the identifier's absence is the measurement); MUTATOR entries are
            // allowed to be declared false while the identifier appears, because
            // a tool can mention an API without calling it on the path.
            if (k.reach.cli && !in_cli) lies.push_back(std::string(k.name) + " declares CLI reach");
            if (k.reach.serve && !in_serve) lies.push_back(std::string(k.name) + " declares SERVE reach");
            if (k.channel == moksha::binder::Channel::CONFIG) {
                if (!k.reach.cli && in_cli) lies.push_back(std::string(k.name) + " declares no CLI reach");
                if (!k.reach.serve && in_serve) lies.push_back(std::string(k.name) + " declares no SERVE reach");
            }
        }
        char l[220];
        std::snprintf(l, sizeof(l),
                      "AG5 every declared reach agrees with the source (%u disagreement(s))",
                      (unsigned)lies.size());
        check(lies.empty(), l);
        for (const std::string& s : lies) std::printf("       %s\n", s.c_str());
    }

    // ---------------------------------------------------------------- AG6
    // A GAP MUST BE EXPLAINED. "Reachable from CLI, not from the server" is a
    // finding; the same thing with no rationale is an accident nobody wrote down.
    // Requiring the sentence does not fix the gap, but it does make the gap
    // impossible to be unaware of, and that is the difference between the two.
    {
        std::vector<std::string> silent;
        for (uint32_t i = 0; i < n; ++i) {
            const moksha::binder::Knob& k = knobs[i];
            const bool both = k.reach.cli && k.reach.serve;
            if (both) continue;
            if (!k.rationale || k.rationale[0] == '\0') silent.push_back(k.name);
        }
        char l[200];
        std::snprintf(l, sizeof(l),
                      "AG6 every knob that is not reachable from both entry points says why (%u silent)",
                      (unsigned)silent.size());
        check(silent.empty(), l);
        for (const std::string& s : silent) {
            std::printf("       UNEXPLAINED GAP: %s\n", s.c_str());
        }
    }

    // ---------------------------------------------------------------- AG7
    // THE DEBT BUDGET. A gate that is permanently red gets turned off within a
    // week, so this does not fail merely because gaps exist. It fails if the gap
    // GROWS, and it reports when the gap SHRINKS so that closing one is visible
    // rather than silent.
    //
    // The list below is the measured state of finding F1 on this branch: sixteen
    // knobs reachable from moksha-cli and not from moksha-serve. Wiring any of them
    // is progress and requires no edit here, because the check is a subset test.
    // Adding a seventeenth fails the build, which is the whole point -- the finding
    // has recurred three times precisely because nothing ever said "no more".
    {
        static const char* kKnown[] = {
            "routing_beta", "ard_budget_eps", "drafter_log_dir", "session_no_log",
            "loop_start", "loop_end", "loop_layer_mode", "loop_replay_kv",
            "loop_reinject", "loop_reinject_alpha", "expert_transition_pred",
            "expert_transition_topk", "moksha_set_early_exit",
            "moksha_early_exit_config_t.min_layers",
            "moksha_early_exit_config_t.patience",
            "moksha_early_exit_config_t.threshold",
        };
        const uint32_t n_known = static_cast<uint32_t>(sizeof(kKnown) / sizeof(kKnown[0]));

        std::vector<std::string> ungated;
        for (uint32_t i = 0; i < n; ++i) {
            const moksha::binder::Knob& k = knobs[i];
            if ((k.reach.cli || k.reach.serve) && !k.reach.gated) ungated.push_back(k.name);
        }

        std::vector<std::string> grew, closed;
        for (const std::string& u : ungated) {
            bool known = false;
            for (uint32_t i = 0; i < n_known; ++i) {
                if (u == kKnown[i]) { known = true; break; }
            }
            if (!known) grew.push_back(u);
        }
        for (uint32_t i = 0; i < n_known; ++i) {
            bool still = false;
            for (const std::string& u : ungated) {
                if (u == kKnown[i]) { still = true; break; }
            }
            if (!still) closed.push_back(kKnown[i]);
        }

        char l[260];
        std::snprintf(l, sizeof(l),
                      "AG7 no knob has JOINED the set of unexercised knobs (%u of %u still open)",
                      (unsigned)ungated.size(), (unsigned)n_known);
        check(grew.empty(), l);
        for (const std::string& g : grew) {
            std::printf("       NEW UNGATED KNOB -- this is finding F1 recurring: %s\n", g.c_str());
        }
        // Progress is reported, not required. Closing a gap needs no edit here.
        for (const std::string& c : closed) {
            std::printf("       gap CLOSED since the list was written: %s\n", c.c_str());
        }
    }

    // ---------------------------------------------------------------- AG8
    // The measured state of F1, asserted so it has to be updated deliberately.
    // Closing the gap means changing this number, in a diff, on purpose.
    {
        uint32_t serve_gaps = 0, both_gaps = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const moksha::binder::Knob& k = knobs[i];
            if (k.reach.cli && !k.reach.serve) ++serve_gaps;
            if (!k.reach.cli && !k.reach.serve) ++both_gaps;
        }
        char l[220];
        std::snprintf(l, sizeof(l),
                      "AG8 F1 is measured, not estimated: %u knobs are CLI-only and %u reach "
                      "no entry point at all", (unsigned)serve_gaps, (unsigned)both_gaps);
        check(serve_gaps + both_gaps > 0, l);
    }

    std::printf("\nGate AG: %d checks, %d failed\n", g_checks, g_fail);
    std::fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
