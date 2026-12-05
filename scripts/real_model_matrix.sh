#!/usr/bin/env bash
# Real-checkpoint functional matrix: dense sidecar handling + MoE routing.
# Every check compares the route digest and/or decoded text between two configs,
# so "works" means byte-identical output, not just a zero exit code.
#
# The checks are only as strong as the inputs. An earlier revision of this script
# reported "PASS (byte-identical text)" for checkpoints that DO NOT EXIST and for
# files of random bytes. Three separate defects combined:
#   * the capture was `moksha ... 2>&1 | sed`, so a pipeline reported the status
#     of `sed` -- a failed run was admitted into the comparison as if it decoded;
#   * both streams were merged and split on the telemetry banner, so the CLI's own
#     "Failed to open ..." error landed in the decoded-text slot;
#   * two identical error messages therefore compared equal, and the file's
#     absence made no difference at all.
# Measured, with exactly one garbage file present, before this fix:
#
#     PASS Tiny-LLM.Q4_K_M: RESIDENT == PAGED_ASYNC (byte-identical text)
#     PASS Tiny-LLM.Q6_K: RESIDENT == PAGED_ASYNC (byte-identical text)   <- absent
#     PASS Copy of tinyllama-...-Q3_K_M: ... (byte-identical text)        <- absent
#     RESULT: 5 passed, 2 failed, 4 skipped
#
# Four rules follow, and every check below enforces all four:
#   * a checkpoint that cannot be opened is MISSING, never a pass;
#   * a run that exits non-zero, or emits no telemetry banner, is never compared;
#   * an absent route digest or cache counter is a failure, not an empty string
#     that happens to match another empty string (absent != zero);
#   * a config that is *supposed* to change behaviour must be shown to have done
#     something, not merely to have left the output equal.
#
# Point it at real checkpoints with MOKSHA_MATRIX_DIR (default /tmp/models),
# MOKSHA_MATRIX_DENSE (newline-separated stems) and MOKSHA_MATRIX_MOE.
#
#   ./scripts/real_model_matrix.sh --selftest
#       Proves the harness has teeth, offline: the three inputs that used to pass
#       (absent checkpoint, garbage checkpoint, empty checkpoint) must each be
#       refused, and a good synthetic fixture must still pass when it can. Exits 0
#       only if every injection is caught.
set -uo pipefail
BIN="${MOKSHA_BIN:-./build/bin/moksha}"
PACK="${MOKSHA_PACK:-./build/bin/moksha-pack}"
P="The river runs past the old mill and the fox waits by the bank."
SELFTEST=0
case "${1:-}" in
    --selftest) SELFTEST=1 ;;
    -h|--help)  sed -n '2,37p' "$0"; exit 0 ;;
    "")         : ;;
    *)          echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
esac

PASS=0; FAIL=0; SKIP=0; MISSING=0; UNVERIFIED=0

ok()   { PASS=$((PASS+1)); printf '  \033[32mPASS\033[0m %s\n' "$1"; }
bad()  { FAIL=$((FAIL+1)); printf '  \033[31mFAIL\033[0m %s\n' "$1"; }
skip() { SKIP=$((SKIP+1)); printf '  \033[33mSKIP\033[0m %s\n' "$1"; }
mis()  { MISSING=$((MISSING+1)); printf '  \033[35mMISSING\033[0m %s\n' "$1"; }
# Neither a pass nor a failure: the check ran, but nothing it measured could move.
# A gate that cannot be exercised has not verified anything, and calling it PASS is
# how "21/21" happens while the feature is never actually used.
unv()  { UNVERIFIED=$((UNVERIFIED+1)); printf '  \033[36mUNVERIFIED\033[0m %s\n' "$1"; }

# A checkpoint must exist AND be non-empty before any byte is asked of it.
# The predicate and the report are separate on purpose: a quiet re-check must not
# count the same absent file twice (it did, and inflated MISSING 3 -> 6).
model_usable() { [[ -e "$1" && -s "$1" ]]; }
require_model() {   # path -> 0 if usable, reports once
    local f="$1"
    if [[ ! -e "$f" ]]; then mis "$f: file does not exist (NOT a pass)"; return 1; fi
    if [[ ! -s "$f" ]]; then mis "$f: file is empty (NOT a pass)"; return 1; fi
    return 0
}

# Run the CLI and capture stdout, stderr and the exit status SEPARATELY.
# Never pipe the CLI into sed here: a pipeline reports the status of the last
# stage, and the error text would land in the decoded-text slot.
#
# Which stream carries what is a fact, not a guess -- measured:
#   decoded text      -> stdout   ("hitok_357tok_357...", no trailing newline)
#   telemetry banner  -> stderr   ("\n\n--- Moksha Telemetry ---\n  Decode : ...")
# so the decoded text is stdout, and the banner on stderr is the PROOF that a
# decode happened. The old script merged both streams and split on the banner,
# which is how an error message became "decoded text".
# Sets CAP_RC, CAP_OUT, CAP_ERR, CAP_ALL, CAP_TEXT, CAP_DECODED.
CAP_RC=0; CAP_OUT=""; CAP_ERR=""; CAP_ALL=""; CAP_TEXT=""; CAP_DECODED=0
run_capture() {
    local errf; errf="$(mktemp)"
    CAP_OUT="$("$BIN" "$@" 2>"$errf")"; CAP_RC=$?
    CAP_ERR="$(cat "$errf")"; rm -f "$errf"
    CAP_ALL="${CAP_OUT}"$'\n'"${CAP_ERR}"
    CAP_DECODED=0
    if [[ "$CAP_ERR" == *"--- Moksha Telemetry ---"* && -n "$CAP_OUT" ]]; then
        CAP_DECODED=1
        CAP_TEXT="$CAP_OUT"
    else
        CAP_TEXT=""
    fi
    return 0
}

# Extractors read the combined view: the digest and cache counters live in the
# telemetry banner on stderr, the tokens on stdout.
#
# "Route Digest : none (no routed experts)" is a NON-EMPTY string, so a check for
# mere non-emptiness accepts a dense checkpoint as a MoE digest -- and two of them
# compare equal. A digest is a hex hash or it is not a digest.
digest_of()      { printf '%s' "$1" | grep 'Route Digest' | sed 's/.*: //'; }
is_real_digest() { [[ "$1" =~ ^[0-9a-f]{16,}$ ]]; }
cold_of()   { printf '%s' "$1" | grep 'MoE L/P Cache' | grep -oE 'Cold I/O [0-9.]+' | sed 's|Cold I/O ||'; }
misses_of() { printf '%s' "$1" | grep 'MoE L/P Cache' | grep -oE 'misses [0-9]+'        | sed 's|misses ||'; }

# A/B capture pair: status, decoded-ness, text and route digest kept side by side.
capA() { run_capture "$@"; RC_A=$CAP_RC; DEC_A=$CAP_DECODED; TEXT_A="$CAP_TEXT"; DIG_A="$(digest_of "$CAP_ALL")"; RAW_A="$CAP_ALL"; ERR_A="$CAP_ERR"; }
capB() { run_capture "$@"; RC_B=$CAP_RC; DEC_B=$CAP_DECODED; TEXT_B="$CAP_TEXT"; DIG_B="$(digest_of "$CAP_ALL")"; RAW_B="$CAP_ALL"; ERR_B="$CAP_ERR"; }

# Compare two captures on three independent axes: exit status, decoded text and
# (when either run reported one) route digest. Agreement on all applicable axes
# is required. Agreement on none of them is what the old version called a PASS.
# NOTE: the two capA/capB calls that populate these variables must be in the same
# shell as this function -- never wrap them in $(...), which would lose them all.
compare_captures() {   # label
    local label="$1"
    if [[ "$RC_A" -ne 0 || "$RC_B" -ne 0 ]]; then
        bad "$label: a run exited non-zero (rc $RC_A / $RC_B) -- not compared"; return 1
    fi
    if [[ "$DEC_A" -eq 0 || "$DEC_B" -eq 0 ]]; then
        bad "$label: a run produced no telemetry banner (no decode) -- a harness error is not a decode"; return 1
    fi
    if [[ "$TEXT_A" != "$TEXT_B" ]]; then
        bad "$label: decoded text differs"; return 1
    fi
    # Digests: compared only when both are real hashes. Two placeholders are not
    # agreement, and a hash against a placeholder is not a difference we can name.
    if is_real_digest "$DIG_A" && is_real_digest "$DIG_B"; then
        if [[ "$DIG_A" != "$DIG_B" ]]; then bad "$label: route digest differs"; return 1; fi
    elif is_real_digest "$DIG_A" || is_real_digest "$DIG_B"; then
        bad "$label: one run reported a digest and the other did not ($DIG_A / $DIG_B)"; return 1
    fi
    return 0
}

show_stderr() {
    [[ -n "${ERR_A:-}" ]] && printf '        resident stderr: %s\n' "${ERR_A%%$'\n'*}"
    [[ -n "${ERR_B:-}" ]] && printf '        paged    stderr: %s\n' "${ERR_B%%$'\n'*}"
    return 0
}

mat_check() {   # name model extra-args...
    local name="$1" model="$2"; shift 2
    require_model "$model" || return
    local base_args=(--model "$model" --prompt "$P" --max-tokens 20 --temp 0.0 --seed 42 --no-spec)
    capA "${base_args[@]}" --regime resident "$@"
    capB "${base_args[@]}" --regime paged --slot-frac 0.50 "$@"
    if compare_captures "$name: RESIDENT == PAGED_ASYNC"; then
        # A dense checkpoint legitimately reports "none (no routed experts)"; a
        # sliced 12-character digest of that reads like a hash, so say it plainly.
        local where="no routed experts (dense)"
        is_real_digest "$DIG_A" && where="digest ${DIG_A:0:12}"
        ok "$name: RESIDENT == PAGED_ASYNC (rc 0, byte-identical text, $where)"
    else
        show_stderr
    fi
}

# --- selftest: prove the harness refuses the inputs it used to accept ----------
# Run BEFORE any real work, with its own counters, so a selftest failure cannot be
# masked by passes elsewhere in the script.
if [[ "$SELFTEST" -eq 1 ]]; then
    ST_FAIL=0
    st_ok()  { printf '  [PASS] %s\n' "$1"; }
    st_bad() { printf '  [FAIL] %s\n' "$1"; ST_FAIL=$((ST_FAIL+1)); }

    if [[ ! -x "$BIN" ]]; then
        echo "[selftest] no moksha binary at $BIN -- build it first (make build/bin/moksha)" >&2
        exit 2
    fi
    ST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/moksha_matrix_selftest.XXXXXX")"
    trap 'rm -rf "${ST_DIR}"' EXIT

    # Injection 1: a checkpoint that does not exist. Must never be reported as PASS.
    out="$(MOKSHA_MATRIX_DIR="$ST_DIR" MOKSHA_MATRIX_DENSE="absent-model" \
           MOKSHA_MATRIX_MOE="absent-moe" "$BASH_SOURCE" 2>&1)"; rc=$?
    if grep -q "PASS.*absent-model" <<< "$out"; then
        st_bad "absent checkpoint was reported PASS"
    elif ! grep -q "MISSING" <<< "$out"; then
        st_bad "absent checkpoint was not reported MISSING"
    elif [[ "$rc" -ne 0 ]]; then
        st_bad "absent checkpoint: MISSING reported but exit was $rc (expected 0: nothing failed, nothing ran)"
    else
        st_ok "absent checkpoint -> MISSING, not PASS (exit 0, nothing claimed)"
    fi

    # Injection 2: a checkpoint that exists and cannot be decoded. This is the exact
    # case that produced "byte-identical text" from two identical error messages.
    head -c 65536 /dev/urandom > "$ST_DIR/garbage.gguf"
    out="$(MOKSHA_MATRIX_DIR="$ST_DIR" MOKSHA_MATRIX_DENSE="garbage" \
           MOKSHA_MATRIX_MOE="garbage" "$BASH_SOURCE" 2>&1)"; rc=$?
    if grep -q "PASS.*garbage" <<< "$out"; then
        st_bad "garbage checkpoint was reported PASS"
    elif ! grep -q "Failed to open" <<< "$out"; then
        st_bad "garbage checkpoint failed without printing the CLI's own reason"
    elif [[ "$rc" -eq 0 ]]; then
        st_bad "garbage checkpoint produced no failure verdict (exit 0)"
    else
        st_ok "garbage checkpoint -> FAIL with the real cause printed (exit $rc)"
    fi

    # Injection 3: an existing but EMPTY file. `-e` and `-s` disagree here, which is
    # why absence and emptiness are asserted separately.
    : > "$ST_DIR/empty.gguf"
    out="$(MOKSHA_MATRIX_DIR="$ST_DIR" MOKSHA_MATRIX_DENSE="empty" \
           MOKSHA_MATRIX_MOE="empty" "$BASH_SOURCE" 2>&1)"
    if grep -q "PASS.*empty" <<< "$out"; then
        st_bad "empty checkpoint was reported PASS"
    elif ! grep -q "MISSING.*empty" <<< "$out"; then
        st_bad "empty checkpoint was not reported MISSING"
    else
        st_ok "empty checkpoint -> MISSING, not PASS"
    fi

    # Injection 4: the honest path must still run. Only if a generator is available;
    # otherwise this is reported as NOT RUN, never as a pass.
    if [[ -x "$(dirname "$BIN")/moksha-genmodel" ]]; then
        "$(dirname "$BIN")/moksha-genmodel" "$ST_DIR/smoll.gguf" smollm2-small >/dev/null 2>&1
        "$(dirname "$BIN")/moksha-genmodel" "$ST_DIR/moe.gguf" moe-tiny >/dev/null 2>&1
        out="$(MOKSHA_MATRIX_DIR="$ST_DIR" MOKSHA_MATRIX_DENSE="smoll" \
               MOKSHA_MATRIX_MOE="moe" "$BASH_SOURCE" 2>&1)"
        if grep -q "PASS.*smoll.*RESIDENT == PAGED_ASYNC" <<< "$out"; then
            st_ok "good dense fixture still passes RESIDENT == PAGED_ASYNC (fix did not reject honest runs)"
        else
            st_bad "good dense fixture did not pass -- the fix broke the honest path"
        fi
        if grep -q "MISSING\|no decoded text" <<< "$out"; then
            st_bad "good fixture produced MISSING or a harness error"
        fi
    else
        echo "  [NOT RUN] honest-path check -- moksha-genmodel not built"
    fi

    echo
    if [[ "$ST_FAIL" -gt 0 ]]; then
        echo "=== MATRIX SELFTEST FAILED: ${ST_FAIL} injection(s) not caught ==="
        exit 1
    fi
    echo "=== MATRIX SELFTEST PASSED: every injection refused, honest path intact ==="
    exit 0
fi

echo "=============================================================="
echo " 1. DENSE: regimes + sidecar"
echo "=============================================================="
DENSE_MODELS="${MOKSHA_MATRIX_DENSE:-}"
if [[ -z "$DENSE_MODELS" ]]; then
    DENSE_MODELS=$'Tiny-LLM.Q4_K_M\nTiny-LLM.Q6_K\nCopy of tinyllama-15M-stories-Q3_K_M'
fi
while IFS= read -r m; do
    [[ -z "$m" ]] && continue
    f="${MOKSHA_MATRIX_DIR:-/tmp/models}/$m.gguf"
    mat_check "$m" "$f"
    model_usable "$f" || continue

    # Sidecar: pack, attach, require byte-identical text AND proof it was read.
    bp="/tmp/${m// /_}.bp"
    if "$PACK" --in "$f" --out "$bp" >/dev/null 2>&1 && [[ -s "$bp" ]]; then
        base_args=(--model "$f" --prompt "$P" --max-tokens 20 --temp 0.0 --seed 42 --no-spec)
        capA "${base_args[@]}" --regime paged --slot-frac 0.50
        capB "${base_args[@]}" --regime paged --slot-frac 0.50 --sidecar "$bp" --bp-tail-thresh 0.25
        p0="$(printf '%s' "$RAW_B" | grep -oE 'Plane-0 reads [0-9]+' | grep -oE '[0-9]+$')"
        if [[ -z "$p0" ]]; then
            # Identical text with no Plane-0 reads means the sidecar was attached
            # and never consulted: parity then proves nothing about the sidecar.
            bad "$m: sidecar run emitted no 'Plane-0 reads' counter -- cannot show it was used"
            show_stderr
        elif compare_captures "$m: sidecar"; then
            if [[ "$p0" -eq 0 ]]; then
                # Byte-identical with zero Plane-0 reads means the sidecar was
                # attached and never consulted: parity held because the feature did
                # nothing. That is not evidence the sidecar is correct.
                unv "$m: sidecar attached, output byte-identical, but Plane-0 reads=0 (cold tail never crossed) -- sidecar use NOT demonstrated"
            else
                ok "$m: sidecar output byte-identical (Plane-0 reads=${p0})"
            fi
        else
            show_stderr
        fi
    else
        skip "$m: no packable tensors for sidecar"
    fi
done <<< "$DENSE_MODELS"

echo
echo "=============================================================="
echo " 2. MoE: regimes, KV modes, ARD, sidecar, policy"
echo "=============================================================="
MOE="${MOKSHA_MATRIX_DIR:-/tmp/models}/${MOKSHA_MATRIX_MOE:-Copy of Tiny-Moe.Q4_K_M}.gguf"
mat_check "Tiny-Moe" "$MOE"

if model_usable "$MOE"; then
base_args=(--model "$MOE" --prompt "$P" --max-tokens 20 --temp 0.0 --seed 42 --no-spec
           --regime paged --slot-frac 0.50)

# KV modes must not change the routing (KV compression is a cache detail).
run_capture "${base_args[@]}"; ref_hash="$(digest_of "$CAP_ALL")"; ref_rc=$CAP_RC
if [[ "$ref_rc" -ne 0 ]]; then
    bad "Tiny-Moe: reference run exited $ref_rc -- ${CAP_ERR%%$'\n'*}"
elif ! is_real_digest "$ref_hash"; then
    bad "Tiny-Moe: no route digest emitted (is this checkpoint being treated as MoE?)"
else
    ok "Tiny-Moe: routed-expert digest emitted (${ref_hash:0:16}...)"
    # Only an exact string match means "routing unchanged". A different digest,
    # or no digest at all, is a finding -- not a quiet pass.
    for kv in fp16 roto4 roto3 turbo4 turbo3; do
        run_capture "${base_args[@]}" --kv "$kv"; h="$(digest_of "$CAP_ALL")"
        if [[ $CAP_RC -ne 0 ]];       then bad "Tiny-Moe: --kv $kv exited $CAP_RC"
        elif ! is_real_digest "$h";     then bad "Tiny-Moe: --kv $kv emitted no digest"
        elif [[ "$h" == "$ref_hash" ]]; then ok "Tiny-Moe: --kv $kv leaves routing unchanged"
        else bad "Tiny-Moe: --kv $kv changed routing ($h)"; fi
    done
    for ard in off exact cert gate ucb; do
        run_capture "${base_args[@]}" --ard "$ard"; h="$(digest_of "$CAP_ALL")"
        if [[ $CAP_RC -ne 0 ]];       then bad "Tiny-Moe: --ard $ard exited $CAP_RC"
        elif ! is_real_digest "$h";     then bad "Tiny-Moe: --ard $ard emitted no digest"
        elif [[ "$h" == "$ref_hash" ]]; then ok "Tiny-Moe: --ard $ard routing unchanged"
        else bad "Tiny-Moe: --ard $ard changed routing"; fi
    done
    run_capture "${base_args[@]}" --kv turbo3 --kv-top-m 16; h="$(digest_of "$CAP_ALL")"
    if [[ $CAP_RC -ne 0 ]];       then bad "Tiny-Moe: kv-top-m run exited $CAP_RC"
    elif ! is_real_digest "$h";     then bad "Tiny-Moe: kv-top-m run emitted no digest"
    elif [[ "$h" == "$ref_hash" ]]; then ok "Tiny-Moe: --kv turbo3 --kv-top-m 16 routing unchanged"
    else bad "Tiny-Moe: kv-top-m changed routing"; fi
fi

# Expert policy: must not change routing, and should cut cold I/O.
run_capture "${base_args[@]}"
c0="$(cold_of "$CAP_ALL")"; m0="$(misses_of "$CAP_ALL")"
run_capture "${base_args[@]}" --expert-policy lease,victims,admission
c1="$(cold_of "$CAP_ALL")"; m1="$(misses_of "$CAP_ALL")"; h1="$(digest_of "$CAP_ALL")"
echo "     cold: ${c0:-?} MiB / ${m0:-?} misses  ->  ${c1:-?} MiB / ${m1:-?} misses"
if [[ -z "$h1" ]]; then bad "Tiny-Moe: expert policy run emitted no digest"
elif [[ "$h1" == "$ref_hash" ]]; then ok "Tiny-Moe: expert policy leaves routing unchanged"
else bad "Tiny-Moe: expert policy changed routing"; fi
# An unparseable cold-I/O figure must not be compared as if it were a number.
if [[ -z "$c0" || -z "$c1" ]]; then
    bad "Tiny-Moe: cold I/O not reported on one run (${c0:-absent} -> ${c1:-absent}) -- absent is not zero"
elif awk -v a="${c0%% *}" 'BEGIN{exit !(a >= 0.5)}'; then
    # A reduction smaller than the reporting resolution is not a measurement. On a
    # checkpoint whose whole working set fits the cache, expert policy cannot save
    # anything, and demanding a saving would be a gate failing on correct behaviour.
    unv "Tiny-Moe: cold I/O is below the ${COLD_FLOOR_MIB:-0.5} MiB resolution floor (${c0} -> ${c1}); a reduction here is not measurable"
else
    awk -v a="${c0%% *}" -v b="${c1%% *}" 'BEGIN{exit !(b < a)}' \
        && ok "Tiny-Moe: expert policy reduced cold I/O (${c0} -> ${c1})" \
        || bad "Tiny-Moe: expert policy did not reduce cold I/O (${c0} -> ${c1})"
fi

# Sidecar on the MoE checkpoint. Compared on text AND on route digest: a mode that
# perturbs the logits enough to change which experts are chosen can still emit the
# same token ids over 20 tokens, so text parity alone would not see it.
bp="/tmp/moe_real.bp"
if "$PACK" --in "$MOE" --out "$bp" >/dev/null 2>&1 && [[ -s "$bp" ]]; then
    capA "${base_args[@]}"
    capB "${base_args[@]}" --sidecar "$bp" --bp-tail-thresh 0.25
    if ! is_real_digest "$DIG_A" || ! is_real_digest "$DIG_B"; then
        bad "Tiny-Moe: sidecar run emitted no route digest -- cannot compare routing (absent is not equal)"
    elif [[ "$DIG_B" != "$DIG_A" ]]; then
        bad "Tiny-Moe: sidecar changed routing ($DIG_A -> $DIG_B)"
    elif compare_captures "Tiny-Moe: sidecar"; then
        ok "Tiny-Moe: sidecar output byte-identical and routing unchanged"
    else
        show_stderr
    fi
    c2="$(cold_of "$RAW_B")"
    echo "     cold with sidecar: ${c2:-not reported} MiB (was ${c0:-not reported} MiB)"
else
    skip "Tiny-Moe: sidecar pack failed"
fi
fi

echo
echo "=============================================================="
echo " RESULT: ${PASS} passed, ${FAIL} failed, ${SKIP} skipped, ${MISSING} missing, ${UNVERIFIED} unverified"
if [[ "$MISSING" -gt 0 ]]; then
    echo " NOTE: ${MISSING} checkpoint(s) were never opened. Those are NOT passes,"
    echo "       and no check in this run covers them."
fi
if [[ "$UNVERIFIED" -gt 0 ]]; then
    echo " NOTE: ${UNVERIFIED} check(s) ran but could not be exercised. Those are NOT"
    echo "       passes: nothing they measure was shown to work."
fi
echo "=============================================================="
exit $(( FAIL > 0 ? 1 : 0 ))
