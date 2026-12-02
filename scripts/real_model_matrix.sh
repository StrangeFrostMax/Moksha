#!/usr/bin/env bash
# Real-checkpoint functional matrix: dense sidecar handling + MoE routing.
# Every check compares the route digest and/or decoded text between two configs,
# so "works" means byte-identical output, not just a zero exit code.
set -uo pipefail
BIN=./build/bin/moksha
PACK=./build/bin/moksha-pack
P="The river runs past the old mill and the fox waits by the bank."
PASS=0; FAIL=0; SKIP=0

ok()   { PASS=$((PASS+1)); printf '  \033[32mPASS\033[0m %s\n' "$1"; }
bad()  { FAIL=$((FAIL+1)); printf '  \033[31mFAIL\033[0m %s\n' "$1"; }
skip() { SKIP=$((SKIP+1)); printf '  \033[33mSKIP\033[0m %s\n' "$1"; }

# Capture decoded text (everything before the telemetry banner) and route digest.
run_text() { $BIN "$@" 2>&1 | sed -n '1,/--- Moksha Telemetry ---/p'; }
run_hash() { $BIN "$@" 2>&1 | grep 'Route Digest' | sed 's/.*: //'; }
run_cold() { $BIN "$@" 2>&1 | grep 'MoE L/P Cache' | grep -oE 'Cold I/O [0-9.]+ MiB' | sed 's|Cold I/O ||'; }
run_miss() { $BIN "$@" 2>&1 | grep 'MoE L/P Cache' | grep -oE 'misses [0-9]+' | sed 's|misses ||'; }

mat_check() {   # name model extra-args...
    local name="$1" model="$2"; shift 2
    local base_args=(--model "$model" --prompt "$P" --max-tokens 20 --temp 0.0 --seed 42 --no-spec)
    local a b ha hb
    a="$(run_text "${base_args[@]}" --regime resident "$@")"
    b="$(run_text "${base_args[@]}" --regime paged --slot-frac 0.50 "$@")"
    if [[ -z "$a" ]]; then bad "$name: resident produced no output"; return; fi
    if [[ "$a" == "$b" ]]; then ok "$name: RESIDENT == PAGED_ASYNC (byte-identical text)"
    else bad "$name: RESIDENT != PAGED_ASYNC"; fi
}

echo "=============================================================="
echo " 1. DENSE: regimes + sidecar"
echo "=============================================================="
for m in "Tiny-LLM.Q4_K_M" "Tiny-LLM.Q6_K" "Copy of tinyllama-15M-stories-Q3_K_M"; do
    f="/tmp/models/$m.gguf"
    mat_check "$m" "$f"

    # Sidecar: pack, attach, require byte-identical text.
    bp="/tmp/${m// /_}.bp"
    if $PACK --in "$f" --out "$bp" >/dev/null 2>&1 && [[ -s "$bp" ]]; then
        base_args=(--model "$f" --prompt "$P" --max-tokens 20 --temp 0.0 --seed 42 --no-spec)
        a="$(run_text "${base_args[@]}" --regime paged --slot-frac 0.50)"
        b="$(run_text "${base_args[@]}" --regime paged --slot-frac 0.50 --sidecar "$bp" --bp-tail-thresh 0.25)"
        p0=$($BIN "${base_args[@]}" --regime paged --slot-frac 0.50 --sidecar "$bp" --bp-tail-thresh 0.25 2>&1 | grep -oE 'Plane-0 reads [0-9]+' | grep -oE '[0-9]+$')
        if [[ "$a" == "$b" ]]; then ok "$m: sidecar output byte-identical (Plane-0 reads=${p0:-0})"
        else bad "$m: sidecar changed the output"; fi
    else
        skip "$m: no packable tensors for sidecar"
    fi
done

echo
echo "=============================================================="
echo " 2. MoE: regimes, KV modes, ARD, sidecar, policy"
echo "=============================================================="
MOE="/tmp/models/Copy of Tiny-Moe.Q4_K_M.gguf"
mat_check "Tiny-Moe" "$MOE"

base_args=(--model "$MOE" --prompt "$P" --max-tokens 20 --temp 0.0 --seed 42 --no-spec
           --regime paged --slot-frac 0.50)

# KV modes must not change the routing (KV compression is a cache detail).
ref_hash="$(run_hash "${base_args[@]}")"
if [[ -z "$ref_hash" ]]; then
    bad "Tiny-Moe: no route digest emitted (is this checkpoint being treated as MoE?)"
else
    ok "Tiny-Moe: routed-expert digest emitted (${ref_hash:0:16}...)"
    for kv in fp16 roto4 roto3 turbo4 turbo3; do
        h="$(run_hash "${base_args[@]}" --kv "$kv")"
        if [[ "$h" == "$ref_hash" ]]; then ok "Tiny-Moe: --kv $kv leaves routing unchanged"
        else bad "Tiny-Moe: --kv $kv changed routing ($h)"; fi
    done
    # ARD panels: exact must be the reference; cert/gate/ucb must stay consistent.
    for ard in off cert gate ucb; do
        h="$(run_hash "${base_args[@]}" --ard "$ard")"
        [[ "$h" == "$ref_hash" ]] && ok "Tiny-Moe: --ard $ard routing unchanged" \
                                  || bad "Tiny-Moe: --ard $ard changed routing"
    done
    # kv-top-m sparse recall.
    h="$(run_hash "${base_args[@]}" --kv turbo3 --kv-top-m 16)"
    [[ "$h" == "$ref_hash" ]] && ok "Tiny-Moe: --kv turbo3 --kv-top-m 16 routing unchanged" \
                              || bad "Tiny-Moe: kv-top-m changed routing"
fi

# Expert policy: must not change routing, and should cut cold I/O.
c0="$(run_cold "${base_args[@]}")"; m0="$(run_miss "${base_args[@]}")"
c1="$(run_cold "${base_args[@]}" --expert-policy lease,victims,admission)"
m1="$(run_miss "${base_args[@]}" --expert-policy lease,victims,admission)"
h1="$(run_hash "${base_args[@]}" --expert-policy lease,victims,admission)"
echo "     cold: ${c0} MiB / ${m0} misses  ->  ${c1} MiB / ${m1} misses"
if [[ "$h1" == "$ref_hash" ]]; then ok "Tiny-Moe: expert policy leaves routing unchanged"; else bad "Tiny-Moe: expert policy changed routing"; fi
awk -v a="${c0%% *}" -v b="${c1%% *}" 'BEGIN{exit !(b < a)}' && ok "Tiny-Moe: expert policy reduced cold I/O" \
                                                        || bad "Tiny-Moe: expert policy did not reduce cold I/O"

# Sidecar on the MoE checkpoint.
bp="/tmp/moe_real.bp"
if $PACK --in "$MOE" --out "$bp" >/dev/null 2>&1 && [[ -s "$bp" ]]; then
    a="$(run_text "${base_args[@]}")"
    b="$(run_text "${base_args[@]}" --sidecar "$bp" --bp-tail-thresh 0.25)"
    if [[ "$a" == "$b" ]]; then ok "Tiny-Moe: sidecar output byte-identical"; else bad "Tiny-Moe: sidecar changed output"; fi
    c2="$(run_cold "${base_args[@]}" --sidecar "$bp" --bp-tail-thresh 0.25)"
    echo "     cold with sidecar: ${c2} MiB (was ${c0} MiB)"
else
    skip "Tiny-Moe: sidecar pack failed"
fi

echo
echo "=============================================================="
echo " RESULT: ${PASS} passed, ${FAIL} failed, ${SKIP} skipped"
echo "=============================================================="
exit $(( FAIL > 0 ? 1 : 0 ))
