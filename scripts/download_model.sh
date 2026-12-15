#!/usr/bin/env bash
set -euo pipefail

# 下载验证用 Qwen2.5-0.5B-Instruct Q8_0 模型（默认自动启用本地代理，可通过 PROXY="" 关闭）
MODEL_DIR="${1:-models}"
MODEL_FILE="qwen2.5-0.5b-instruct-q8_0.gguf"
MODEL_URL="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/${MODEL_FILE}"
PROXY="${PROXY:-${https_proxy:-${all_proxy:-http://localhost:8118}}}"

mkdir -p "${MODEL_DIR}"
DEST="${MODEL_DIR}/${MODEL_FILE}"

if [[ -f "${DEST}" && -s "${DEST}" ]]; then
    echo "[download_model] Already exists: ${DEST}"
    exit 0
fi

echo "[download_model] Downloading ${MODEL_FILE} -> ${DEST}"
if [[ -n "${PROXY}" ]]; then
    echo "[download_model] Using proxy: ${PROXY}"
    curl -L --fail --progress-bar --proxy "${PROXY}" -o "${DEST}.tmp" "${MODEL_URL}"
else
    curl -L --fail --progress-bar -o "${DEST}.tmp" "${MODEL_URL}"
fi

mv "${DEST}.tmp" "${DEST}"
echo "[download_model] Done: $(ls -lh "${DEST}")"
