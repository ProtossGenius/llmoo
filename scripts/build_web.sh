#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/web/dist"
OBJ_DIR="${ROOT_DIR}/web/.wasm_obj"
EMXX="${EMXX:-/opt/homebrew/bin/em++}"
PYTHON3="${PYTHON3:-python3}"

if ! command -v "${EMXX}" >/dev/null 2>&1; then
    EMXX="$(command -v em++ || true)"
fi
if [ -z "${EMXX}" ] || [ ! -x "${EMXX}" ]; then
    echo "[build_web] ERROR: em++ not found. Install Emscripten (e.g. brew install emscripten)." >&2
    exit 1
fi

# Locate isolated nlohmann/json.hpp without polluting include path with host system headers
NLOHMANN_JSON_HPP=""
for cand in \
    "${ROOT_DIR}/build/_deps/nlohmann_json-src/include/nlohmann/json.hpp" \
    "/opt/homebrew/opt/nlohmann-json/include/nlohmann/json.hpp" \
    "/opt/homebrew/Caskroom/miniconda/base/pkgs/nlohmann_json-3.11.2-h313beb8_0/include/nlohmann/json.hpp" \
    "/opt/homebrew/Caskroom/miniconda/base/include/nlohmann/json.hpp" \
    "/opt/homebrew/include/nlohmann/json.hpp" \
    "/usr/local/include/nlohmann/json.hpp" \
    "/usr/include/nlohmann/json.hpp"; do
    if [ -f "${cand}" ]; then
        NLOHMANN_JSON_HPP="${cand}"
        break
    fi
done

if [ -z "${NLOHMANN_JSON_HPP}" ]; then
    echo "[build_web] ERROR: Could not locate nlohmann/json.hpp" >&2
    exit 1
fi

rm -rf "${OBJ_DIR}/inc/nlohmann"
mkdir -p "${OBJ_DIR}/inc" "${OBJ_DIR}/gen" "${DIST_DIR}"
ln -s "$(dirname "${NLOHMANN_JSON_HPP}")" "${OBJ_DIR}/inc/nlohmann"

echo "[build_web] Generating embedded_oom.cpp..."
OOM_ARCH_FILES=()
while IFS= read -r f; do
    OOM_ARCH_FILES+=("$f")
done < <(find "${ROOT_DIR}/arch" -name '*.oom' -type f | sort)

"${PYTHON3}" "${ROOT_DIR}/cmake/embed_oom.py" \
    --root "${ROOT_DIR}/arch" \
    "${OBJ_DIR}/gen/embedded_oom.cpp" \
    "${OOM_ARCH_FILES[@]}"

SOURCES=(
    "src/oom/lexer.cpp"
    "src/oom/parser.cpp"
    "src/oom/typechecker.cpp"
    "src/oom/compiler.cpp"
    "src/oom/lsp_session.cpp"
    "src/core/roofline.cpp"
    "src/io/model_io.cpp"
    "src/ir/pass.cpp"
    "src/ir/shared_prefix.cpp"
    "src/model/tokenizer.cpp"
    "src/model/model.cpp"
    "src/media/audio_dsp.cpp"
    "src/media/image_io.cpp"
    "src/server/chat_template.cpp"
    "src/data/mnist_dataset.cpp"
    "src/data/dataset_registry.cpp"
    "src/backend/wgpu/wgpu_hal_wasm.cpp"
    "src/backend/wgpu/wgpu_backend.cpp"
    "web/wasm_bridge.cpp"
)

CXXFLAGS=(
    -O3
    -std=c++20
    -fexceptions
    -D__EMSCRIPTEN__
    -DLLMOO_BACKEND_WGPU
    -I"${ROOT_DIR}/include"
    -isystem "${OBJ_DIR}/inc"
)

OBJS=()
echo "[build_web] Compiling ${#SOURCES[@]} + 1 translation units with ${EMXX}..."

# Parallel compilation using available cores
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"
PIDS=()
compile_one() {
    local src="$1"
    local obj="$2"
    if [ ! -f "${obj}" ] || [ "${src}" -nt "${obj}" ] || [ "${ROOT_DIR}/scripts/build_web.sh" -nt "${obj}" ]; then
        "${EMXX}" "${CXXFLAGS[@]}" -c "${src}" -o "${obj}"
    fi
}

wait_for_slot() {
    while [ "${#PIDS[@]}" -ge "${JOBS}" ]; do
        wait "${PIDS[0]}"
        PIDS=("${PIDS[@]:1}")
    done
}

for rel in "${SOURCES[@]}"; do
    src="${ROOT_DIR}/${rel}"
    obj="${OBJ_DIR}/$(echo "${rel}" | tr '/.' '__').o"
    OBJS+=("${obj}")
    wait_for_slot
    compile_one "${src}" "${obj}" &
    PIDS+=($!)
done

emb_obj="${OBJ_DIR}/embedded_oom.o"
OBJS+=("${emb_obj}")
wait_for_slot
compile_one "${OBJ_DIR}/gen/embedded_oom.cpp" "${emb_obj}" &
PIDS+=($!)

for pid in "${PIDS[@]}"; do
    wait "${pid}"
done

EXPORTED_FUNCS=(
    "_malloc"
    "_free"
    "_llmoo_init_webgpu"
    "_llmoo_vfs_set_file"
    "_llmoo_vfs_remove_file"
    "_llmoo_lsp_handle"
    "_llmoo_lsp_analyze"
    "_llmoo_compile_oom"
    "_llmoo_init_from_oom"
    "_llmoo_load_model_from_vfs"
    "_llmoo_export_model_bytes"
    "_llmoo_start_training"
    "_llmoo_train_next_step"
    "_llmoo_stop_training"
    "_llmoo_compute_tensor"
    "_llmoo_compute_text"
    "_llmoo_compute_tokens"
)
EXPORTED_FUNCS_CSV="$(IFS=,; echo "${EXPORTED_FUNCS[*]}")"

echo "[build_web] Linking WebGPU WASM module -> web/dist/llmoo_web.min.js + llmoo_web.wasm (NO -pthread)..."
"${EMXX}" -O3 -std=c++20 -fexceptions \
    "${OBJS[@]}" \
    -sASYNCIFY \
    -sASYNCIFY_STACK_SIZE=262144 \
    -sSTACK_SIZE=4194304 \
    -sALLOW_MEMORY_GROWTH=1 \
    -sINITIAL_MEMORY=67108864 \
    -sMAXIMUM_MEMORY=2147483648 \
    -sMODULARIZE=1 \
    -sEXPORT_NAME=createLlmooWasm \
    -sENVIRONMENT=web,worker \
    -sNO_EXIT_RUNTIME=1 \
    -sEXPORTED_FUNCTIONS="${EXPORTED_FUNCS_CSV}" \
    -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,UTF8ToString,stringToUTF8,lengthBytesUTF8,HEAPU8,HEAPF32,HEAP32 \
    -o "${DIST_DIR}/llmoo_web.js"
mv -f "${DIST_DIR}/llmoo_web.js" "${DIST_DIR}/llmoo_web.min.js"

echo "[build_web] Assembling self-contained pure-frontend dist assets..."
rm -rf "${DIST_DIR}/assets"
mkdir -p \
    "${DIST_DIR}/assets/docs" \
    "${DIST_DIR}/assets/arch/blocks" \
    "${DIST_DIR}/assets/data/mnist" \
    "${DIST_DIR}/assets/models/llama2c" \
    "${DIST_DIR}/assets/data/llama2c"

# Immutable bundled documentation
cp -f "${ROOT_DIR}/README.md"    "${DIST_DIR}/assets/docs/README.md"
cp -f "${ROOT_DIR}/OOM-AGENT.md" "${DIST_DIR}/assets/docs/OOM-AGENT.md"

# Built-in editable .oom architecture scripts
cp -f "${ROOT_DIR}/arch/mnist_mlp.oom"         "${DIST_DIR}/assets/arch/mnist_mlp.oom"
cp -f "${ROOT_DIR}/arch/llama2c.oom"           "${DIST_DIR}/assets/arch/llama2c.oom"
cp -f "${ROOT_DIR}/arch/qwen3.oom"             "${DIST_DIR}/assets/arch/qwen3.oom"
cp -f "${ROOT_DIR}/arch/blocks/swiglu_ffn.oom" "${DIST_DIR}/assets/arch/blocks/swiglu_ffn.oom"

# MNIST subset IDX files
cp -f "${ROOT_DIR}/web/assets/mnist_subset/"*  "${DIST_DIR}/assets/data/mnist/"

# llama2.c model, tokenizer, and training corpus
cp -f "${ROOT_DIR}/web/assets/llama2c/stories260K.bin"        "${DIST_DIR}/assets/models/llama2c/stories260K.bin"
cp -f "${ROOT_DIR}/web/assets/llama2c/tokenizer.bin"          "${DIST_DIR}/assets/models/llama2c/tokenizer.bin"
cp -f "${ROOT_DIR}/web/assets/llama2c/tinystories_sample.txt" "${DIST_DIR}/assets/data/llama2c/tinystories_sample.txt"

# Copy frontend HTML/CSS/JS (*.min.js only!) if present
for f in index.html style.css worker.min.js app.min.js; do
    if [ -f "${ROOT_DIR}/web/${f}" ]; then
        cp -f "${ROOT_DIR}/web/${f}" "${DIST_DIR}/${f}"
    fi
done

# Verify Cloudflare Pages constraints: every file < 10 MiB, all .js files end in .min.js
echo "[build_web] Verifying Cloudflare Pages constraints..."
FAIL=0
while IFS= read -r -d '' file; do
    size_bytes="$(stat -f%z "${file}" 2>/dev/null || stat -c%s "${file}")"
    if [ "${size_bytes}" -ge 10485760 ]; then
        echo "[build_web] ERROR: File exceeds 10 MiB limit: ${file} (${size_bytes} bytes)" >&2
        FAIL=1
    fi
    case "${file}" in
        *.js)
            case "${file}" in
                *.min.js) ;;
                *)
                    echo "[build_web] ERROR: Non-.min.js file in dist: ${file}" >&2
                    FAIL=1
                    ;;
            esac
            ;;
    esac
done < <(find "${DIST_DIR}" -type f -print0)

if [ "${FAIL}" -ne 0 ]; then
    exit 1
fi

echo "[build_web] Done! Output summary:"
ls -lh "${DIST_DIR}"
