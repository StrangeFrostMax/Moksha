#!/usr/bin/env bash
# Randomized configuration sweep in search of the F1 SIGSEGV.
# Runs the engine over many plausible flag combinations, recording any nonzero exit.
set -uo pipefail
BIN=${BIN:-./build/bin/moksha}
N=${N:-120}
OUT=${OUT:-/tmp/f1/sweep_failures.txt}
: > "$OUT"

MODELS=(/tmp/f1/smollm2.gguf /tmp/f1/qwen25.gguf /tmp/f1/smollm2-small.gguf /tmp/f1/qwen25-small.gguf)
KVS=(fp16 roto4 roto3 turbo4 turbo3)
ARD=(off exact cert gate ucb)
REG=("resident" "paged")
PROMPTS=("Moksha inference engine verification:" "Once upon a time" "" "a")

fails=0
for i in $(seq 1 "$N"); do
    m=${MODELS[$((RANDOM % ${#MODELS[@]}))]}
    kv=${KVS[$((RANDOM % ${#KVS[@]}))]}
    ard=${ARD[$((RANDOM % ${#ARD[@]}))]}
    reg=${REG[$((RANDOM % ${#REG[@]}))]}
    pr=${PROMPTS[$((RANDOM % ${#PROMPTS[@]}))]}
    sf=$(awk -v r=$((RANDOM % 100)) 'BEGIN{printf "%.2f", r/100}')
    mt=$(( (RANDOM % 3) * 16 + 8 ))
    ctx=$(( (RANDOM % 4) * 4096 + 4096 ))

    args=(--model "$m" --prompt "$pr" --max-tokens "$mt" --temp 0.0 --seed 42
          --kv "$kv" --ard "$ard" --regime "$reg" --ctx "$ctx")
    [[ "$reg" == "paged" ]] && args+=(--slot-frac "$sf")
    (( RANDOM % 4 == 0 )) && args+=(--no-spec)
    (( RANDOM % 4 == 0 )) && args+=(--kv-top-m $(( (RANDOM % 64) + 1 )) )
    (( RANDOM % 4 == 0 )) && args+=(--expert-policy lease,victims,admission)
    (( RANDOM % 6 == 0 )) && args+=(--threads $(( (RANDOM % 8) + 1 )) )
    (( RANDOM % 6 == 0 )) && args+=(--ram-mb $(( (RANDOM % 12) * 32 + 128 )) )
    (( RANDOM % 5 == 0 )) && args+=(--loop $(( (RANDOM % 4) + 2 )) )
    (( RANDOM % 8 == 0 )) && args+=(--vulkan-uma)

    timeout 90 "$BIN" "${args[@]}" >/dev/null 2>&1
    rc=$?
    if [[ $rc -ne 0 ]]; then
        fails=$((fails+1))
        { echo " === rc=$rc"; echo "  $BIN ${args[*]}"; } >> "$OUT"
        printf 'FAIL rc=%d: %s\n' "$rc" "$(basename "$m") ${args[*]:2:6}"
    fi
done

echo "-----"
echo "sweep complete: $N runs, $fails nonzero exits"
[[ -s "$OUT" ]] && { echo "details in $OUT"; } || echo "no failures recorded"
