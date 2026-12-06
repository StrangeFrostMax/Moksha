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

# How much of the sidecar actually got read. Zero means the sidecar was attached and
# never consulted, and byte-identity then proves nothing about it at all.
planes_of() { printf '%s' "$1" | grep -oE 'Plane-0 reads [0-9]+' | grep -oE '[0-9]+$'; }

# Check a sidecar at a ladder of tail thresholds.
#
# The two thresholds test DIFFERENT claims, and the old script conflated them:
#   * no threshold  -> every plane is used -> the output must be BYTE-IDENTICAL.
#   * a threshold   -> only Plane-0 is streamed -> documented LOSSY (Gate Q: max
#                      |dlogit| 1.474). Byte-identity must NOT be demanded there.
# And in both cases, identity is only evidence if Plane-0 reads > 0. Measured on a
# real MoE checkpoint: "no threshold" yields reads=0, so its identical output was
# proving nothing, while thresh 0.25 yields reads=32 and a different text.
sidecar_check() {   # label model base-args...
    local label="$1" model="$2"; shift 2
    # After the shift above, the sidecar path is $1 -- not $3. Getting this wrong
    # silently dropped the model argument and every sidecar run failed.
    local bp="$1"; shift
    local -a base=("$@")
    local ref_md5 ref_dig
    ref_md5="$(run_md5 "${base[@]}")"
    ref_dig="$(run_capture "${base[@]}"; digest_of "$CAP_ALL")"

    # Exact mode is graded on a NEGATIVE CONTROL, not on the Plane-0 counter.
    #
    # `Plane-0 reads` counts the cold-tail streaming path only; in exact mode
    # (no --bp-tail-thresh) it is 0 *by design* even when the sidecar is fully
    # consumed. Requiring reads>0 here made this check permanently unsatisfiable --
    # it could never pass, so it taught nobody anything.
    #
    # What IS provable in exact mode: the sidecar is validated at open (header,
    # model hash, quant hash, payload SHA-256), so a sidecar with one byte flipped
    # must be REFUSED while the intact one opens and produces identical text. A
    # sidecar that was never read would accept the corrupted file just as readily.
    capA "${base[@]}"
    capB "${base[@]}" --sidecar "$bp"
    local p_exact; p_exact="$(planes_of "$RAW_B")"
    if [[ "$RC_B" -ne 0 ]]; then
        bad "$label: exact sidecar run exited $RC_B -- $(_err_cause "$ERR_B")"
    elif ! is_real_digest "$DIG_B" && is_real_digest "$DIG_A"; then
        bad "$label: exact sidecar changed the routing digest"
    elif ! compare_captures "$label: exact sidecar (no threshold)"; then
        show_stderr
    else
        # Negative control on a COPY, so the good sidecar is never touched.
        local cbp="${bp}.corrupt"
        if corrupt_copy "$bp" "$cbp"; then
            capB "${base[@]}" --sidecar "$cbp"
            if [[ "$RC_B" -eq 0 ]]; then
                bad "$label: a sidecar with one byte flipped was ACCEPTED -- the sidecar is not being read"
            elif [[ "${DEC_B:-0}" -eq 0 ]]; then   # DEC_B is "0"/"1", never empty
                ok "$label: exact sidecar byte-identical, live (1-byte corruption refused at open), Plane-0 reads=${p_exact:-0}"
            else
                bad "$label: corrupted sidecar exited $RC_B but still produced a decode"
            fi
            rm -f "$cbp"
        else
            unv "$label: exact sidecar byte-identical, but the corruption control could not be built"
        fi
    fi

    # Tail-threshold ladder. Reported, not gated on identity: this path is lossy.
    #
    # Exercising it needs a model whose dense FFN is large relative to the arena.
    # The 12 MiB fixtures never qualify at any threshold (measured: 0 reads at
    # 0.25/0.5/0.9), while `moksha-genmodel dense-large` -- 24 layers, d_model
    # 1024 -- reads 253 Plane-0 blocks for the same 20 tokens. If every threshold
    # reports 0, the right response is a bigger fixture, not a lower threshold.
    local t exercised=0 t_diff=0 t_same=0
    # Default ladder MUST include a value >= 1.0. The dense store enables plane-0
    # streaming only when the threshold is >= 1.0 (dense_pingpong_store.cpp:
    # `bp_plane0_mode_ = (bitplane_tail_threshold >= 1.0f)`), so a ladder of
    # 0.25/0.5/0.9 can never exercise the path -- which is exactly what this
    # matrix did for several runs, reporting "0 reads, not exercised" as if the
    # model were too small. It was the argument that was too small.
    local ladder="${SIDECAR_THRESHOLDS:-0.25 1.0}"
    for t in $ladder; do
        capB "${base[@]}" --sidecar "$bp" --bp-tail-thresh "$t"
        local p; p="$(planes_of "$RAW_B")"
        if [[ "$RC_B" -ne 0 ]]; then bad "$label: --bp-tail-thresh $t exited $RC_B"
        elif [[ -z "$p" ]]; then bad "$label: --bp-tail-thresh $t reported no Plane-0 counter"
        elif [[ "$p" -eq 0 ]]; then
            printf '        thresh %-4s Plane-0 reads 0 (not exercised)\n' "$t"
        else
            exercised=$((exercised+1))
            # A plain comparison here, deliberately NOT compare_captures: that
            # function counts a difference as a failure, and on the lossy path a
            # difference is the documented, expected outcome. Using it left the
            # FAIL counter at 3 with nothing printed to account for it.
            if [[ "$TEXT_B" == "$TEXT_A" ]]; then
                t_same=$((t_same+1)); printf '        thresh %-4s Plane-0 reads %-4s text identical, digest %s\n' \
                    "$t" "$p" "$([[ "$DIG_B" == "$ref_dig" ]] && echo same || echo DIFFERS)"
            else
                t_diff=$((t_diff+1)); printf '        thresh %-4s Plane-0 reads %-4s text DIFFERS (lossy path -- expected)\n' "$t" "$p"
            fi
        fi
    done
    if [[ "$exercised" -gt 0 ]]; then
        ok "$label: cold-tail path exercised on $exercised threshold(s); $t_diff differ, $t_same identical (lossy by design, Gate Q)"
    else
        unv "$label: no threshold in [$ladder] ever crossed the cold tail -- the streaming path is untested here"
    fi
}

run_md5() { "$BIN" "$@" 2>/dev/null | md5sum | cut -d' ' -f1; }

# Copy `src` to `dst` with exactly one byte flipped, for the sidecar negative
# control. Uses od/printf so it works without python, and fails loudly rather than
# silently producing an identical file -- a control that changes nothing would make
# the check pass for the wrong reason.
corrupt_copy() {   # src dst
    local src="$1" dst="$2" size off
    size="$(stat -c%s "$src" 2>/dev/null || echo 0)"
    [[ "$size" -gt 16 ]] || return 1
    cp "$src" "$dst" || return 1
    off=$(( size / 2 ))
    # Flip every bit of the byte at `off`. od gives it back as text, printf writes
    # the complement in place.
    local cur comp
    cur="$(od -An -tu1 -j "$off" -N1 "$src" | tr -d ' \n')"
    [[ -n "$cur" ]] || { rm -f "$dst"; return 1; }
    comp=$(( 255 - cur ))
    printf "\\$(printf '%03o' "$comp")" | dd of="$dst" bs=1 seek="$off" conv=notrunc status=none || { rm -f "$dst"; return 1; }
    # The control must differ, or the whole check is theatre.
    cmp -s "$src" "$dst" && { rm -f "$dst"; return 1; }
    return 0
}

# The first stderr line is the version banner, not the cause. Prefer the [moksha]
# diagnostic line; fall back to the first non-blank line only if there is none.
_err_cause() {
    local line
    line="$(printf '%s' "$1" | grep -m1 '\[moksha\]')"
    [[ -z "$line" ]] && line="$(printf '%s' "$1" | grep -m1 -v '^[[:space:]]*$')"
    printf '%s' "$line"
}
show_stderr() {
    [[ -n "${ERR_A:-}" ]] && printf '        resident stderr: %s\n' "$(_err_cause "$ERR_A")"
    [[ -n "${ERR_B:-}" ]] && printf '        paged    stderr: %s\n' "$(_err_cause "$ERR_B")"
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

    # Sidecar: exact mode must be byte-identical (and must actually be read); the
    # tail-threshold ladder is reported separately because that path is lossy.
    bp="/tmp/${m// /_}.bp"
    if "$PACK" --in "$f" --out "$bp" >/dev/null 2>&1 && [[ -s "$bp" ]]; then
        sidecar_check "$m" "$f" "$bp" \
            --model "$f" --prompt "$P" --max-tokens 20 --temp 0.0 --seed 42 --no-spec \
            --regime paged --slot-frac 0.50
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
    bad "Tiny-Moe: reference run exited $ref_rc -- $(_err_cause "$CAP_ERR")"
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
else
    # The floor applies to the DELTA, not to the absolute figure. Testing the
    # absolute value instead made a real 1072.62 -> 785.74 MiB (27%) reduction
    # report as "not measurable", because 1072 is not below 0.5. Wrong quantity,
    # again: the question is whether the *change* clears the reporting resolution.
    awk -v a="${c0%% *}" -v b="${c1%% *}" -v f="${COLD_FLOOR_MIB:-0.5}" 'BEGIN{
        d = a - b
        if (d < f) { print "IMPERCEPTIBLE" } else if (d > 0) { print "REDUCED" } else { print "NOTREDUCED" }
    }' > /tmp/.matrix_cold 2>/dev/null
    verdict="$(cat /tmp/.matrix_cold 2>/dev/null)"
    case "$verdict" in
        REDUCED)
            ok "Tiny-Moe: expert policy reduced cold I/O (${c0} -> ${c1} MiB)" ;;
        IMPERCEPTIBLE)
            unv "Tiny-Moe: cold I/O delta is under the ${COLD_FLOOR_MIB:-0.5} MiB reporting floor (${c0} -> ${c1}); a reduction this small is not measurable here" ;;
        *)
            bad "Tiny-Moe: expert policy did not reduce cold I/O (${c0} -> ${c1} MiB)" ;;
    esac
    rm -f /tmp/.matrix_cold
fi

# Sidecar on the MoE checkpoint: same two claims as the dense one, plus routing.
bp="/tmp/moe_real.bp"
if "$PACK" --in "$MOE" --out "$bp" >/dev/null 2>&1 && [[ -s "$bp" ]]; then
    sidecar_check "Tiny-Moe" "$MOE" "$bp" "${base_args[@]}"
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
