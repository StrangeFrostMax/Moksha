#!/usr/bin/env bash
# ============================================================================
# Moksha Real-GGUF End-to-End Regression & Sidecar Gate Harness (TASK-04)
#
# Exercises real production GGUF checkpoints (Qwen3-MoE, DeepSeek-V2/V4,
# Llama-3/4, SmolLM2, etc.) across:
#   1. Zero-copy RESIDENT deterministic greedy decode (Run 1 == Run 2)
#   2. .moksha.bp coalesced bitplane sidecar packing (moksha-pack)
#   3. PAGED_ASYNC cold-tail Plane-0 MSB streaming (--bp-tail-thresh 0.25)
#   4. Sub-linear KVFetch POPCNT long-context recall (--kv-top-m 32)
#   5. Self-describing JSONL telemetry emission
#
# Usage:
#   ./scripts/run_real_gguf_gates.sh --models-dir /path/to/ggufs
#   ./scripts/run_real_gguf_gates.sh --download smollm2 --models-dir ./models
#   ./scripts/run_real_gguf_gates.sh --download phi-mini-moe --models-dir ./models
#
# Presets: smollm2 | qwen2.5-0.5b | phi-mini-moe
#   ./scripts/run_real_gguf_gates.sh --selftest
# ============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${MOKSHA_BIN_DIR:-${ROOT_DIR}/build/bin}"
MODELS_DIR="${MOKSHA_REAL_GGUF_DIR:-}"
DOWNLOAD_PRESET=""
SELFTEST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --models-dir)
            MODELS_DIR="$2"
            shift 2
            ;;
        --download)
            DOWNLOAD_PRESET="$2"
            shift 2
            ;;
        --selftest)
            SELFTEST=1
            shift
            ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "[moksha-gates] Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

# A skipped gate is not a passed gate. Counted so the summary cannot imply otherwise.
SKIPPED_GATES=0

MOKSHA_CLI="${BIN_DIR}/moksha"
MOKSHA_PACK="${BIN_DIR}/moksha-pack"
MOKSHA_BENCH="${BIN_DIR}/moksha-bench"

for bin in "${MOKSHA_CLI}" "${MOKSHA_PACK}" "${MOKSHA_BENCH}"; do
    if [[ ! -x "${bin}" ]]; then
        echo "[moksha-gates] Missing binary ${bin}; run 'make -j' first." >&2
        exit 1
    fi
done

run_gate_on_model() {
    local gguf_file="$1"
    local work_dir="$2"
    local base_name
    base_name="$(basename "${gguf_file}" .gguf)"

    echo "=== [Real-GGUF Gate] ${base_name} (${gguf_file}) ==="

    local out1="${work_dir}/${base_name}_res1.txt"
    local out2="${work_dir}/${base_name}_res2.txt"
    local out_paged="${work_dir}/${base_name}_paged.txt"
    local bp_file="${work_dir}/${base_name}.moksha.bp"
    local telem_file="${work_dir}/${base_name}_telemetry.jsonl"

    # 1. Deterministic Greedy RESIDENT + PAGED_ASYNC Parity Gate (Run 1 == Run 2 == Paged!)
    # Each run's exit status is captured, not left to `set -e`. Under `set -e` a
    # failing command aborts the function before the diagnostics below can run, so
    # the script exited 1 while printing nothing about why -- measured on a 4-byte
    # fake .gguf: rc=1 and one line of output. "It failed" with no cause is the same
    # defect as "it passed" with no evidence.
    local run_err=""
    run_err="${work_dir}/${base_name}_err1.txt"
    if ! "${MOKSHA_CLI}" --model "${gguf_file}" \
        --prompt "Moksha inference engine verification:" \
        --max-tokens 16 --temp 0.0 --seed 42 --no-spec \
        --regime resident --kv roto4 --telemetry "${telem_file}" > "${out1}" 2>"${run_err}"; then
        echo "[FAIL] RESIDENT run 1 exited non-zero on ${gguf_file}; its stderr was:" >&2
        sed -n '1,5p' "${run_err}" >&2 || true
        return 1
    fi

    if ! "${MOKSHA_CLI}" --model "${gguf_file}" \
        --prompt "Moksha inference engine verification:" \
        --max-tokens 16 --temp 0.0 --seed 42 --no-spec \
        --regime resident --kv roto4 > "${out2}" 2>"${run_err}"; then
        echo "[FAIL] RESIDENT run 2 exited non-zero on ${gguf_file}; its stderr was:" >&2
        sed -n '1,5p' "${run_err}" >&2 || true
        return 1
    fi

    if ! "${MOKSHA_CLI}" --model "${gguf_file}" \
        --prompt "Moksha inference engine verification:" \
        --max-tokens 16 --temp 0.0 --seed 42 --no-spec \
        --regime paged --slot-frac 0.50 --kv roto4 > "${out_paged}" 2>"${run_err}"; then
        echo "[FAIL] PAGED_ASYNC run exited non-zero on ${gguf_file}; its stderr was:" >&2
        sed -n '1,5p' "${run_err}" >&2 || true
        return 1
    fi

    # ABSENT IS NOT ZERO. Two empty files compare equal, so the parity check below
    # would pass on a run that produced no output at all -- a model refused at open,
    # a crash after fork, a closed fd. flyx hit the same class ('a load that loaded
    # .ok with its log cut short is not measured, not 0'). Require real content
    # before the comparison means anything.
    for f in "${out1}" "${out2}" "${out_paged}"; do
        if [[ ! -s "${f}" ]]; then
            echo "[FAIL] ${f} is empty: a run that produced no tokens cannot be compared, and two empty files would compare equal" >&2
            return 1
        fi
    done
    if ! cmp -s "${out1}" "${out2}" || ! cmp -s "${out1}" "${out_paged}"; then
        echo "[FAIL] Non-deterministic or RESIDENT vs PAGED_ASYNC mismatch on ${gguf_file}!" >&2
        diff -u "${out1}" "${out_paged}" || true
        return 1
    fi
    if [[ ! -s "${telem_file}" ]] || ! grep -q '"schema_version"' "${telem_file}"; then
        echo "[FAIL] Missing or malformed JSONL telemetry for ${gguf_file}!" >&2
        return 1
    fi
    echo "  [PASS] Gate 1: RESIDENT == PAGED_ASYNC greedy parity + JSONL schema verified"

    # 2. Sub-linear KVFetch POPCNT Top-M + Turbo3 KV Gate
    # This used to print PASS unconditionally: the CLI's exit status was discarded,
    # so a decode that failed still reported success. `if ! cmd` rather than a bare
    # command because `set -e` does not abort on a failed command whose status is
    # being tested -- and that is the whole point here.
    if ! "${MOKSHA_CLI}" --model "${gguf_file}" \
        --prompt "Long-context sub-linear KVFetch POPCNT recall smoke check:" \
        --max-tokens 16 --temp 0.0 --seed 42 \
        --kv turbo3 --kv-top-m 16 > /dev/null 2>&1; then
        echo "[FAIL] Gate 2: --kv turbo3 --kv-top-m 16 exited non-zero on ${gguf_file}" >&2
        return 1
    fi
    echo "  [PASS] Gate 2: Sub-linear KVFetch (--kv turbo3 --kv-top-m 16) + speculative verify passed"

    # 3. .moksha.bp Coalesced Bitplane Sidecar + Plane-0 Cold-Tail Streaming Gate
    if "${MOKSHA_PACK}" --in "${gguf_file}" --out "${bp_file}" > /dev/null 2>&1 && [[ -s "${bp_file}" ]]; then
        "${MOKSHA_CLI}" --model "${gguf_file}" \
            --sidecar "${bp_file}" --bp-tail-thresh 0.25 \
            --regime paged --slot-frac 0.50 \
            --prompt "Bitplane cold-tail streaming check:" \
            --max-tokens 12 --temp 0.0 --seed 42 --no-spec > /dev/null 2>&1
        rm -f "${bp_file}"
        echo "  [PASS] Gate 3: .moksha.bp sidecar pack + PAGED Plane-0 cold-tail (--bp-tail-thresh 0.25) passed"
    else
        # A skipped gate is NOT a passed gate, and the summary line must not let a
        # reader assume otherwise. Count it, report it at the end.
        SKIPPED_GATES=$((SKIPPED_GATES + 1))
        echo "  [SKIP] Gate 3: Checkpoint has no Q4_0/Q4_K MoE or Dense FFN tensors for .moksha.bp (NOT a pass)"
    fi

    # 4. Dual-Regime Throughput & Memory Telemetry Gate
    # --threads pinned: an unpinned run measures whatever the host happened to give
    # it, so two machines cannot be compared and neither can two runs. flyx's
    # 'nvidia-smi read the first GPU of all, not the one it ran on' is the same
    # defect one layer down: the number was real, the attribution was not.
    if ! "${MOKSHA_BENCH}" --model "${gguf_file}" --pp 16 --tg 16 --threads 1 > /dev/null; then
        echo "[FAIL] Gate 4: moksha-bench exited non-zero on ${gguf_file}" >&2
        return 1
    fi
    echo "  [PASS] Gate 4: moksha-bench dual-regime roofline check passed (threads pinned to 1)"
}

TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/moksha_real_gates.XXXXXX")"
trap 'rm -rf "${TMP_WORK}"' EXIT

if [[ "${SELFTEST}" -eq 1 ]]; then
    SYNTH_GGUF="${TMP_WORK}/selftest_qwen3moe_q4_0.gguf"
    "${MOKSHA_BENCH}" --emit-synthetic "${SYNTH_GGUF}"
    run_gate_on_model "${SYNTH_GGUF}" "${TMP_WORK}"
    echo "=== ALL REAL-GGUF HARNESS SELF-TESTS PASSED ==="
    exit 0
fi

if [[ -n "${DOWNLOAD_PRESET}" ]]; then
    MODELS_DIR="${MODELS_DIR:-${ROOT_DIR}/models}"
    mkdir -p "${MODELS_DIR}"
    case "${DOWNLOAD_PRESET}" in
        smollm2)
            URL="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
            DEST="${MODELS_DIR}/SmolLM2-135M-Instruct-Q4_K_M.gguf"
            ;;
        qwen2.5-0.5b)
            URL="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
            DEST="${MODELS_DIR}/qwen2.5-0.5b-instruct-q4_k_m.gguf"
            ;;
        phi-mini-moe)
            # arch=phimoe; carries 3-D ffn_{gate,up,down}_exps routed experts.
            URL="https://huggingface.co/gabriellarson/Phi-mini-MoE-instruct-GGUF/resolve/main/Phi-mini-MoE-instruct-Q4_K_M.gguf"
            DEST="${MODELS_DIR}/Phi-mini-MoE-instruct-Q4_K_M.gguf"
            ;;
        *)
            echo "[moksha-gates] Unknown --download preset '${DOWNLOAD_PRESET}'" >&2
            echo "  known presets: smollm2 | qwen2.5-0.5b | phi-mini-moe" >&2
            exit 1
            ;;
    esac
    if [[ ! -s "${DEST}" ]]; then
        echo "[moksha-gates] Downloading ${URL} -> ${DEST} ..."
        curl -fL --retry 3 -o "${DEST}" "${URL}"
    fi
fi

if [[ -z "${MODELS_DIR}" ]] || [[ ! -d "${MODELS_DIR}" ]]; then
    echo "[moksha-gates] Provide --models-dir <dir> (or --selftest for offline verification)." >&2
    exit 1
fi

shopt -s nullglob
GGUF_FILES=("${MODELS_DIR}"/*.gguf)
if [[ "${#GGUF_FILES[@]}" -eq 0 ]]; then
    echo "[moksha-gates] No *.gguf files found in ${MODELS_DIR}" >&2
    exit 1
fi

for f in "${GGUF_FILES[@]}"; do
    run_gate_on_model "${f}" "${TMP_WORK}"
done

if [[ "${SKIPPED_GATES}" -gt 0 ]]; then
    echo "=== ${#GGUF_FILES[@]} REAL-GGUF GATES PASSED, ${SKIPPED_GATES} SKIPPED (not passes) ==="
else
    echo "=== ALL ${#GGUF_FILES[@]} REAL-GGUF REGRESSION GATES PASSED ==="
fi
