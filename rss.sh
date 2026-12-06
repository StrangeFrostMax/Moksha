#!/bin/bash
# =============================================================================
# rss.sh -- peak RSS of a command, with a refusal guard, and a self-test.
#
# The guard exists because a refused process has a LOWER peak RSS than a working
# one: it never loads the weights. A table of "RSS vs budget" built without the
# guard silently reads as "memory shrinks as the budget shrinks" when it actually
# means "the run died early". docs/RAM_FLOOR_VS_STRATA.md published exactly such a
# table (flat ~64.7 MiB across a 32x budget range) because of this; see
# docs/MEMORY_ANALYSIS_10ROUNDS.md Round 8 and Round 11.
#
# A row that produced no stdout is reported as REFUSED and never as a number.
#
# Usage:   ./rss.sh <command> [args...]
#          ./rss.sh --selftest        prove the guard separates live from dead
# Exit:    0 measured, 3 refused (dead process), 4 self-test failure
# =============================================================================
set -uo pipefail

measure() {
    local out err pid peak=0 h rc
    out=$(mktemp); err=$(mktemp)
    "$@" >"$out" 2>"$err" &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        h=$(awk '/VmHWM/{print $2}' /proc/$pid/status 2>/dev/null)
        [ -n "$h" ] && [ "$h" -gt "$peak" ] && peak=$h
        sleep 0.01
    done
    wait "$pid"; rc=$?
    if [ ! -s "$out" ]; then
        printf 'REFUSED (rc=%d) %s\n' "$rc" "$(head -c 160 "$err" | tr '\n' ' ')"
        rm -f "$out" "$err"
        return 3
    fi
    printf 'peak RSS (VmHWM): %d MiB\n' $((peak / 1024))
    rm -f "$out" "$err"
    return 0
}

self_test() {
    local fail=0 rc
    # 1. A live process that allocates and prints IS measured.
    measure /bin/sh -c 'head -c 20000000 /dev/zero | tail -c 1 >/dev/null; echo ok' >/dev/null
    rc=$?
    [ "$rc" -eq 0 ] || { echo "[FAIL] live process should be measured (rc=$rc)" >&2; fail=1; }
    # 2. A process that dies silently is NOT measured. This is the bug.
    local got
    got=$(measure /bin/sh -c 'exit 1')
    rc=$?
    if [ "$rc" -ne 3 ]; then
        echo "[FAIL] silent death must report REFUSED, got rc=$rc: $got" >&2; fail=1
    fi
    # 3. A process that exits 0 but prints nothing is ALSO not a measurement --
    #    that is the refuser's actual shape (Gate F0 writes to stderr, exits 1).
    got=$(measure /bin/sh -c 'echo oops >&2')
    rc=$?
    if [ "$rc" -ne 3 ]; then
        echo "[FAIL] silent success must report REFUSED, got rc=$rc: $got" >&2; fail=1
    fi
    if [ "$fail" -eq 0 ]; then
        echo "rss.sh self-test: guard separates measured from refused (3/3)"
    fi
    return $fail
}

if [ "${1:-}" = "--selftest" ]; then
    self_test
    exit $(( $? == 0 ? 0 : 4 ))
fi
[ $# -ge 1 ] || { echo "usage: $0 <command> [args...] | --selftest" >&2; exit 4; }
measure "$@"
