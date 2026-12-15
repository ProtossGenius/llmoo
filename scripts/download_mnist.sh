#!/usr/bin/env bash
set -euo pipefail

# 下载并解压标准 MNIST 手写数字 IDX 数据集（若本地 ../learn_ml/data/mnist 已存在则直接软链复用）
DATA_DIR="${1:-data/mnist}"
PROXY="${PROXY:-${https_proxy:-${all_proxy:-http://localhost:8118}}}"
BASE_URL="https://storage.googleapis.com/cvdf-datasets/mnist"

FILES=(
    "train-images-idx3-ubyte"
    "train-labels-idx1-ubyte"
    "t10k-images-idx3-ubyte"
    "t10k-labels-idx1-ubyte"
)

mkdir -p "${DATA_DIR}"

if [[ -f "../learn_ml/data/mnist/train-images-idx3-ubyte" && ! -f "${DATA_DIR}/train-images-idx3-ubyte" ]]; then
    echo "[download_mnist] Linking existing local MNIST dataset from ../learn_ml/data/mnist"
    for f in "${FILES[@]}"; do
        ln -sf "$(cd ../learn_ml/data/mnist && pwd)/${f}" "${DATA_DIR}/${f}"
    done
    exit 0
fi

for f in "${FILES[@]}"; do
    if [[ -f "${DATA_DIR}/${f}" && -s "${DATA_DIR}/${f}" ]]; then
        echo "[download_mnist] Exists: ${DATA_DIR}/${f}"
        continue
    fi
    echo "[download_mnist] Downloading ${f}.gz ..."
    if [[ -n "${PROXY}" ]]; then
        curl -L --fail --progress-bar --proxy "${PROXY}" -o "${DATA_DIR}/${f}.gz" "${BASE_URL}/${f}.gz"
    else
        curl -L --fail --progress-bar -o "${DATA_DIR}/${f}.gz" "${BASE_URL}/${f}.gz"
    fi
    gzip -df "${DATA_DIR}/${f}.gz"
done

echo "[download_mnist] Done: ${DATA_DIR}"
