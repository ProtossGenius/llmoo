#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL="${1:-${ROOT_DIR}/models/qwen2.5-0.5b-instruct-q8_0.gguf}"
LLAMA_BENCH="${2:-${ROOT_DIR}/../llama.cpp/build/bin/llama-bench}"
RUNS="${RUNS:-5}"

GGML_BIN="${ROOT_DIR}/build/bench_llmoo"
CUDA_BIN="${ROOT_DIR}/build_cuda/bench_llmoo"
MLX_BIN="${ROOT_DIR}/build_mlx/bench_llmoo"

if [[ ! -f "${MODEL}" ]]; then
    echo "[bench_compare] Model not found: ${MODEL}" >&2
    echo "Run ./scripts/download_model.sh first." >&2
    exit 1
fi

echo "================================================================================"
echo "  llmoo vs llama.cpp Prefill / Decode Benchmark"
echo "  Model: $(basename "${MODEL}") | Runs: ${RUNS}"
echo "================================================================================"

run_llmoo() {
    local label="$1"
    local bin="$2"
    local np="$3"
    local ng="$4"
    if [[ ! -x "${bin}" ]]; then
        echo "  [skip] ${label}: binary not built (${bin})"
        return
    fi
    local err_file
    err_file=$(mktemp)
    local out=""
    local rc=0
    out=$("${bin}" "${MODEL}" "${np}" "${ng}" "${RUNS}" 2>"${err_file}") || rc=$?
    if (( rc != 0 )); then
        printf "  %-18s | [fail] exit=%d\n" "${label}" "${rc}"
        tail -n 5 "${err_file}" | sed 's/^/    /'
        rm -f "${err_file}"
        return 0
    fi
    rm -f "${err_file}"
    local backend prefill_ms prefill_tps decode_ms decode_tps
    backend=$(echo "${out}" | awk -F= '/^BACKEND=/{print $2}')
    prefill_ms=$(echo "${out}" | awk '/^PREFILL_TOKENS=/{split($2,a,"="); print a[2]}')
    prefill_tps=$(echo "${out}" | awk '/^PREFILL_TOKENS=/{split($3,a,"="); print a[2]}')
    decode_ms=$(echo "${out}" | awk '/^DECODE_TOKENS=/{split($2,a,"="); print a[2]}')
    decode_tps=$(echo "${out}" | awk '/^DECODE_TOKENS=/{split($3,a,"="); print a[2]}')
    printf "  %-18s | pp%-3d: %9s tok/s (%6s ms) | tg%-3d: %8s tok/s (%6s ms)\n" \
        "${label} [${backend}]" "${np}" "${prefill_tps}" "${prefill_ms}" "${ng}" "${decode_tps}" "${decode_ms}"
}

echo ""
echo "--- Case 1: pp128 / tg64 ---"
run_llmoo "llmoo-GGML" "${GGML_BIN}" 128 64
run_llmoo "llmoo-CUDA" "${CUDA_BIN}" 128 64
run_llmoo "llmoo-MLX"  "${MLX_BIN}"  128 64

echo ""
echo "--- Case 2: pp512 / tg128 ---"
run_llmoo "llmoo-GGML" "${GGML_BIN}" 512 128
run_llmoo "llmoo-CUDA" "${CUDA_BIN}" 512 128
run_llmoo "llmoo-MLX"  "${MLX_BIN}"  512 128

if [[ -x "${LLAMA_BENCH}" ]]; then
    echo ""
    echo "--- Baseline: llama.cpp (llama-bench, Metal FA=1, -r ${RUNS}) ---"
    "${LLAMA_BENCH}" -m "${MODEL}" -p 128,512 -n 64,128 -fa 1 -r "${RUNS}" 2>/dev/null
else
    echo ""
    echo "[bench_compare] llama-bench not found at ${LLAMA_BENCH} (skipping baseline)."
fi
