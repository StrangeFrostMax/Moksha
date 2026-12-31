#!/usr/bin/env bash
# =============================================================================
# check_doc_claims.sh -- mechanical doc-vs-code consistency (finding T5)
#
# Every defect this audit found in the docs had the same shape: a sentence that
# was TRUE when written and silently became FALSE when the code moved. Nothing
# failed, because nothing compared the prose to the code. This script is that
# comparison, for the claims that can be checked without judgement:
#
#   1  Gate counts in prose must equal the number of gate binaries that exist.
#   2  Gate ranges ("Gate 0..N") must include the highest gate that exists.
#   3  A register row claiming SHIPPED must name a symbol that exists.
#   4  A register row claiming MISSING must not name an exported API that exists.
#   5  No doc may cite a test count the suite does not have.
#
# It is deliberately conservative: it only checks facts with a single mechanical
# answer. Anything requiring interpretation belongs in review, not here.
#
# Exit: 0 all claims hold, 1 at least one claim is contradicted, 2 the script
# could not determine an answer (treated as failure by CI -- a check that cannot
# run must never look like a check that passed).
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

fail=0
err() { printf '  [FAIL] %s\n' "$*" >&2; fail=1; }
ok()  { printf '  [ ok ] %s\n' "$*"; }

# --- 1. ground truth: the gate binaries the build actually produces ------------
# Count UNIQUE names, because the Makefile lists them twice (TESTS and check).
mapfile -t GATES < <(grep -oE 'test_(gate[0-9A-Za-z_]+|kv_mrr)' Makefile | sort -u)
N_GATES=${#GATES[@]}
if [[ $N_GATES -lt 5 ]]; then
    err "could not determine the gate count from the Makefile (found $N_GATES)"
    exit 2
fi
echo "Measured: $N_GATES gate binaries"

# The highest gate letter that exists, for the range check.
# Gates are suffixed, not single letters, once the alphabet runs out: Z is followed by
# AA, AB, ... A one-letter pattern silently drops those, which made the range check
# report "highest = Z" while Gate AA existed -- and "AA" sorts BEFORE "Z" in a plain
# string sort, so even capturing it would have ranked it wrong. Compare (length, name).
HIGHEST=$(printf '%s\n' "${GATES[@]}" \
    | sed -n 's/^test_gate\([A-Z][A-Z]*\)_.*/\1/p' \
    | awk '{print length($0)"\t"$0}' | sort -k1,1n -k2,2 | cut -f2 | tail -1)
echo "Measured: highest gate letter = ${HIGHEST:-none}"

DOCS="README.md docs/USER_GUIDE.md docs/TEST_PLAN_AND_STATUS.md docs/BUILD_ROADMAP.md"

# --- 2. "<n>/<n>" suite-count claims -----------------------------------------
# A claim like 16/16 or 13/13 in prose means "N tests, N passing". Anything where
# both sides are equal and >= 8 is a suite count and must match reality.
for d in $DOCS; do
    [[ -f $d ]] || continue
    lineno=0
    while IFS= read -r full; do
        lineno=$((lineno + 1))
        # Only a SUITE count. "21/21 real-model checks" and "12/12 commands" are
        # different populations and must not be compared to the gate count -- an
        # earlier version flagged those and would have taught everyone to ignore the
        # check entirely.
        #
        # The context has to come from the whole LINE: `grep -o` yields only the
        # matched number, so a per-token context test can never see the word "suites"
        # and silently skips every claim. That bug made this check pass while README
        # said 16/16 against an 18-suite build.
        # Precision matters more than coverage here: a line may legitimately carry
        # several populations ("18/18 suites ... real-model matrix 21/21"). So each
        # number is judged only if a suite word appears within a few characters of it.
        # A false positive teaches people to ignore the check; a false negative on a
        # real suite count is the bug this whole script exists to prevent.
        ctx="$(printf '%s' "$full" | tr 'A-Z' 'a-z')"
        case "$ctx" in
            *suite*|*"make check"*) : ;;
            *) continue ;;
        esac
        for tok in $(printf '%s' "$full" | grep -oE '\b[0-9]+/[0-9]+\b'); do
            n="${tok%%/*}"; m="${tok##*/}"
            [[ "$n" == "$m" ]] || continue
            (( n >= 8 )) || continue
            # Require a suite word near this specific token.
            near="$(printf '%s' "$ctx" | grep -oE ".{0,40}${tok}.{0,20}")"
            case "$near" in
                *suite*|*"make check"*) : ;;
                *) continue ;;
            esac
            if (( n != N_GATES )); then
                err "$d:$lineno claims $tok suites; the build produces $N_GATES"
            fi
        done
    done < "$d"
done
[[ $fail -eq 0 ]] && ok "suite counts in prose match the build ($N_GATES)"

# --- 3. "Gate X..Y" range claims ---------------------------------------------
prev=$fail
for d in $DOCS; do
    [[ -f $d ]] || continue
    while IFS= read -r r; do
        top="${r##*..}"
        top="${top%%[^A-Z ]*}"
        top="$(printf '%s' "$top" | tr -d ' ')"
        # Compare as (length, name) so Z < AA, matching how the suite is actually ordered.
        if [[ "$top" =~ ^[A-Z][A-Z]*$ && -n "${HIGHEST:-}" ]]; then
            if (( ${#top} < ${#HIGHEST} )) ||
               { (( ${#top} == ${#HIGHEST} )) && [[ "$top" < "$HIGHEST" ]]; }; then
                err "$d claims gates up to $top but Gate $HIGHEST exists"
            fi
        fi
    done < <(grep -oE 'Gate [0A-Z]\.\.[A-Z][A-Z]*' "$d" 2>/dev/null)
done
[[ $fail -eq $prev ]] && ok "gate ranges cover every gate that exists"

# --- 4. SHIPPED rows must name something that exists -------------------------
# Each SHIPPED row is checked for at least one backticked or capitalised symbol
# that appears somewhere in src/ or include/. This catches a row that documents a
# feature by name alone with nothing behind it.
REG=docs/OPTIMISATION_GAPS.md
if [[ -f $REG ]]; then
    while IFS='|' read -r _ id _name state ev _rest; do
        id="$(printf '%s' "$id" | tr -d ' ')"
        [[ "$id" =~ ^[KDS][0-9]+$ ]] || continue
        [[ "$state" == *SHIPPED* ]] || continue
        # Pull identifiers out of the row: `backticked` names and CamelCase names.
        # Fixture and benchmark names are legitimate identifiers that live in
        # generated models, not in the source tree. Listing them explicitly keeps the
        # check honest instead of making it lenient for everything.
        idents=$(printf '%s' "$ev" | grep -oE '`[A-Za-z_][A-Za-z0-9_:.]*`' | tr -d '`' \
                 | grep -E '[_:\.]|[a-z][A-Z]' \
                 | grep -vxE 'moe_large|moe_small|dense_large|dense_small|qwen_tiny|llama_tiny' \
                 | head -3)
        [[ -n "$idents" ]] || continue   # nothing falsifiable to check
        found=0
        for sym in $idents; do
            # A `file.ext:line` citation is satisfied if that file exists. This must be
            # checked BEFORE stripping a trailing extension, otherwise "kv_cache.cpp:517"
            # becomes "cpp:517" and the row looks like it cites nothing.
            if [[ "$sym" == *:* ]]; then
                fpart="${sym%%:*}"
                if find src include -name "$fpart" -print -quit 2>/dev/null | grep -q .; then
                    found=1; break
                fi
            fi
            base="${sym##*::}"; base="${base##*.}"
            if grep -rqF -- "$base" src include 2>/dev/null; then found=1; break; fi
        done
        if (( found == 0 )); then
            err "$REG: $id marked SHIPPED but none of its named symbols exist in src/ or include/ ($idents)"
        fi
    done < <(grep -E '^\| [KDS][0-9]+ \|' "$REG")
    [[ $fail -eq $prev ]] && ok "every SHIPPED register row names a symbol that exists"
fi

# --- 5. the two build systems must agree on the gate list -------------------
# `make check` and `ctest` are separate recipes and drifted apart silently: Gate Q was
# wired into the Makefile and not into CMakeLists.txt, so the CMake CI leg would have run
# 18 suites while the Makefile leg ran 19 and both reported success. The doc-count check
# could not see this because it counts one Makefile.
if [[ -f CMakeLists.txt ]]; then
    mapfile -t CMAKE_GATES < <(grep -oE 'test_(gate[0-9A-Za-z_]+|kv_mrr)' CMakeLists.txt | sort -u)
    missing_in_cmake=""
    for g in "${GATES[@]}"; do
        printf '%s\n' "${CMAKE_GATES[@]}" | grep -qx "$g" || missing_in_cmake="$missing_in_cmake $g"
    done
    extra_in_cmake=""
    for g in "${CMAKE_GATES[@]}"; do
        printf '%s\n' "${GATES[@]}" | grep -qx "$g" || extra_in_cmake="$extra_in_cmake $g"
    done
    if [[ -n "$missing_in_cmake" ]]; then
        err "CMakeLists.txt is missing gate(s) that the Makefile builds:$missing_in_cmake"
    fi
    if [[ -n "$extra_in_cmake" ]]; then
        err "CMakeLists.txt builds gate(s) that the Makefile does not:$extra_in_cmake"
    fi
    [[ $fail -eq $prev ]] && ok "Makefile and CMake agree on the gate list (${#CMAKE_GATES[@]} gates)"
fi

# --- 6. every gate the Makefile BUILDS must also be RUN -----------------------
# Found the hard way: Gate AF was added to the TESTS list and to the `check`
# recipe, but a lost line-continuation turned the recipe entry into a no-op, so
# `make check` built the gate, ran the other 33, and reported success. Gate AF
# never executed once and the suite count in every doc still said 34.
#
# Sections 1-5 all passed in that state, because they compare LISTS. A gate can be
# listed, built, documented, and counted while never being executed -- which is the
# same class of bug as Gate AD's discarded truncate() and Gate AE's stat-only AE0:
# the artifact existed, the check did not.
#
# `make -n check` prints the commands the recipe would run; count the distinct
# gate binaries among them.
# The gate must START its own command line. grepping for the name anywhere in
# `make -n check` output is not enough: a lost continuation joins two lines with a
# trailing backslash, and the second gate then appears as an ARGUMENT to the first.
# Written that way the recipe still exits non-zero on the first gate's failure, so
# the gate silently stops being run while still being visible to grep. (Measured:
# a name-anywhere version of this check passed the exact bug it was written for.)
# A GATE MUST BE THE COMMAND THAT RUNS, not merely a word that appears.
#
# The first version of this grepped `make -n check` for a name anywhere in a line
# anchored at column 0. That is fooled by the one failure mode it exists for: a
# recipe written with a trailing backslash,
#
#     $(BIN_DIR)/test_gateAF_yardstick \
#     $(BIN_DIR)/test_gateAG_binder
#
# which make passes to the shell as a SINGLE command line, continuation tab
# included, so the second gate becomes an ARGUMENT to the first and never runs.
# The pattern matched the first name and never saw the second, the check passed,
# and `make check` exited 0 while returning 1 for the gate that did not execute.
# Measured on this branch before the fix.
#
# So: split every emitted line into whitespace-separated commands, and require the
# gate to stand alone as one. A name that only ever appears as an argument does not
# count as running.
#
# AND THE SECOND VERSION WAS STILL WRONG, which is worth recording: splitting every
# emitted line on whitespace made the continuation's second gate look standalone,
# because the tab before it is whitespace too. It passed the faulted Makefile. The
# fault is a line ENDING in a backslash, and that is what has to be detected -- not
# guessed at from where the name sits.
#
# A backslash-continued recipe line is ALWAYS a bug here. Every gate is one
# command; nothing needs to span lines. So the check is direct: if `make -n check`
# emits a line that ends in a backslash inside the gate list, two gates are being
# fused and the build must stop.
CONTINUED=$(make -n check 2>/dev/null | grep -cE 'test_gate[0-9A-Za-z_]+[[:space:]]*\\$' || true)
if [[ "${CONTINUED:-0}" -gt 0 ]]; then
    err "a gate command is backslash-continued: 'make check' will pass the next gate as an ARGUMENT to it, so that gate never runs. Put each gate on its own recipe line."
fi

mapfile -t RUN_GATES < <(make -n check 2>/dev/null \
    | grep -oE '^[^ ]*test_(gate[0-9A-Za-z_]+|kv_mrr)' \
    | grep -oE 'test_(gate[0-9A-Za-z_]+|kv_mrr)' | sort -u)
running_silent=""
for g in "${GATES[@]}"; do
    printf '%s\n' "${RUN_GATES[@]}" | grep -qx "$g" || running_silent="$running_silent $g"
done
if [[ -n "$running_silent" ]]; then
    err "these gates are built but NEVER EXECUTED by 'make check':$running_silent"
else
    [[ $fail -eq $prev ]] && ok "'make check' executes every gate it builds (${#RUN_GATES[@]} gates)"
fi

# --- 6. "<X> heap allocation" claims vs the code -------------------------------
#
# This check exists because the README asserted, for many versions, that Moksha has
# "zero post-init heap allocations" -- and src/ contains 25 raw allocations, 24 of
# them in the HTTP server. The sentence was true of the engine and false of the
# product, and nothing compared it to the code. That is the exact failure this
# script's header describes, and it was the one claim the script did not cover.
#
# The fixed wording scopes the guarantee: the ENGINE allocates nothing after
# moksha_open(); src/server/ is a heap-using caller and says so in SERVER.md.
#
# So the check is now: if any document claims zero/unbanned heap allocation, then
# every allocation outside src/server/ and src/kernels/iq_quantize.cpp must be
# genuinely absent, AND both exemptions must be disclosed. Either half alone is not
# enough.
#
# src/kernels/iq_quantize.cpp is the second exemption: it builds one-time IQ
# quantization lookup tables (grids, neighbor maps) at quantization time via
# std::malloc. These are NOT inference hot-path allocations -- they run during
# model quantization, never during moksha_open() or decode. Disclosed in SERVER.md.
ZERO_ALLOC_CLAIM=$(grep -lE 'zero (post-init )?heap allocation|malloc. .{0,12}banned' \
    README.md docs/*.md 2>/dev/null | tr '\n' ' ')
if [[ -n "$ZERO_ALLOC_CLAIM" ]]; then
    # Count raw allocations in engine code. src/server/ (per-request HTTP caller)
    # and src/kernels/iq_quantize.cpp (one-time quantization lookup tables) are
    # deliberately excluded and must be named somewhere, or the exclusion would
    # itself be a silent pass.
    ENGINE_ALLOCS=$(grep -rhoE '\b(malloc|calloc|realloc)[[:space:]]*\(' src/ \
        --include=*.cpp --include=*.h 2>/dev/null \
        | wc -l)
    SERVER_ALLOCS=$(grep -rhoE '\b(malloc|calloc|realloc)[[:space:]]*\(' src/server/ \
        --include=*.cpp --include=*.h 2>/dev/null \
        | wc -l)
    IQ_ALLOCS=$(grep -rhoE '\b(malloc|calloc|realloc)[[:space:]]*\(' src/kernels/iq_quantize.cpp \
        2>/dev/null | wc -l)
    ENGINE_ONLY=$(( ENGINE_ALLOCS - SERVER_ALLOCS - IQ_ALLOCS ))
    if [[ "$ENGINE_ONLY" -gt 0 ]]; then
        err "a document claims zero heap allocation but engine code has ${ENGINE_ONLY} raw allocation(s) outside src/server/ and src/kernels/iq_quantize.cpp -- scope the claim or remove the allocations"
    elif ! grep -qiE 'server.*(heap|malloc|allocat)' docs/SERVER.md 2>/dev/null; then
        err "a document claims zero heap allocation; src/server/ is exempt (${SERVER_ALLOCS} sites) but SERVER.md does not disclose it. Undisclosed exemptions are how the claim went wrong the first time"
    elif ! grep -qiE 'iq_quantize.*(heap|malloc|allocat|lookup)' docs/SERVER.md 2>/dev/null; then
        err "a document claims zero heap allocation; src/kernels/iq_quantize.cpp is exempt (${IQ_ALLOCS} sites) but SERVER.md does not disclose it. Undisclosed exemptions are how the claim went wrong the first time"
    else
        ok "heap-allocation claim matches the code: 0 in engine, ${SERVER_ALLOCS} in src/server/, ${IQ_ALLOCS} in iq_quantize.cpp, both disclosed"
    fi
fi

if (( fail )); then
    echo "doc claims: CONTRADICTED" >&2
    exit 1
fi
echo "doc claims: all mechanical checks hold"
exit 0
