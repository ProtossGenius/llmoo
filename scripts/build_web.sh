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
    "src/backend/cpu/cpu_backend.cpp"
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
    # Recompile if source or any header under include/llmoo is newer than object
    local need=0
    if [ ! -f "${obj}" ] || [ "${src}" -nt "${obj}" ] || [ "${ROOT_DIR}/scripts/build_web.sh" -nt "${obj}" ]; then
        need=1
    elif [ -n "$(find "${ROOT_DIR}/include/llmoo" -type f -newer "${obj}" -print -quit 2>/dev/null)" ]; then
        need=1
    elif [ "${ROOT_DIR}/src/backend/wgpu/wgpu_shaders.hpp" -nt "${obj}" ]; then
        need=1
    fi
    if [ "${need}" -eq 1 ]; then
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
    "_llmoo_set_backend"
    "_llmoo_get_backend"
    "_llmoo_vfs_set_file"
    "_llmoo_vfs_remove_file"
    "_llmoo_vfs_map_local_file"
    "_llmoo_vfs_unmap_local_file"
    "_llmoo_vfs_get_mapped_stats"
    "_llmoo_pread_load_parsed_summary"
    "_llmoo_lsp_handle"
    "_llmoo_lsp_analyze"
    "_llmoo_sync_oom_use"
    "_llmoo_expand_oom_use"
    "_llmoo_get_oom_skeleton"
    "_llmoo_compile_oom"
    "_llmoo_init_from_oom"
    "_llmoo_load_model_from_vfs"
    "_llmoo_export_model_bytes"
    "_llmoo_start_training"
    "_llmoo_train_next_step"
    "_llmoo_stop_training"
    "_llmoo_evaluate_dataset_samples"
    "_llmoo_compute_tensor"
    "_llmoo_compute_text"
    "_llmoo_compute_tokens"
    "_llmoo_compute_audio_asr"
    "_llmoo_compute_audio_tts"
    "_llmoo_compute_voice_convert"
    "_llmoo_compute_image_gen"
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
rm -rf "${DIST_DIR}/assets" "${DIST_DIR}/vendor" "${DIST_DIR}/levels"
mkdir -p \
    "${DIST_DIR}/vendor" \
    "${DIST_DIR}/levels" \
    "${DIST_DIR}/assets/docs" \
    "${DIST_DIR}/assets/arch/blocks" \
    "${DIST_DIR}/assets/levels" \
    "${DIST_DIR}/assets/data/mnist" \
    "${DIST_DIR}/assets/models/llama2c" \
    "${DIST_DIR}/assets/data/llama2c"

# Offline vendor bundles (CodeMirror 6 + Vim, JSZip, Temml MathML)
cp -f "${ROOT_DIR}/web/vendor/codemirror6.min.js" "${DIST_DIR}/vendor/codemirror6.min.js"
cp -f "${ROOT_DIR}/web/vendor/jszip.min.js"       "${DIST_DIR}/vendor/jszip.min.js"
cp -f "${ROOT_DIR}/web/vendor/temml.min.js"       "${DIST_DIR}/vendor/temml.min.js"

# 10-Level guided curriculum bundle
cp -f "${ROOT_DIR}/web/levels/curriculum.min.js"  "${DIST_DIR}/levels/curriculum.min.js"

# Immutable bundled documentation
cp -f "${ROOT_DIR}/README.md"    "${DIST_DIR}/assets/docs/README.md"
cp -f "${ROOT_DIR}/README_ZH.md" "${DIST_DIR}/assets/docs/README_ZH.md"
cp -f "${ROOT_DIR}/OOM-AGENT.md" "${DIST_DIR}/assets/docs/OOM-AGENT.md"

# Built-in editable (indeletable) .oom architecture scripts — dynamically discover ALL arch/*.oom & arch/blocks/*.oom!
while IFS= read -r abs_oom; do
    rel_oom="${abs_oom#"${ROOT_DIR}/arch/"}"
    dst_oom="${DIST_DIR}/assets/arch/${rel_oom}"
    mkdir -p "$(dirname "${dst_oom}")"
    cp -f "${abs_oom}" "${dst_oom}"
done < <(find "${ROOT_DIR}/arch" -name '*.oom' -type f | sort)

# 10-Level curriculum datasets, audio & multimodal model checkpoints
cp -rf "${ROOT_DIR}/web/assets/levels/"* "${DIST_DIR}/assets/levels/"

# MNIST subset IDX files
cp -f "${ROOT_DIR}/web/assets/mnist_subset/"* "${DIST_DIR}/assets/data/mnist/"

# llama2.c model, tokenizer, and training corpus
cp -f "${ROOT_DIR}/web/assets/llama2c/stories260K.bin"        "${DIST_DIR}/assets/models/llama2c/stories260K.bin"
cp -f "${ROOT_DIR}/web/assets/llama2c/tokenizer.bin"          "${DIST_DIR}/assets/models/llama2c/tokenizer.bin"
cp -f "${ROOT_DIR}/web/assets/llama2c/tinystories_sample.txt" "${DIST_DIR}/assets/data/llama2c/tinystories_sample.txt"

echo "[build_web] Generating instant-paint web/dist/vfs_text_preload.min.js..."
"${PYTHON3}" - "${ROOT_DIR}" "${DIST_DIR}/vfs_text_preload.min.js" <<'PYEOF'
import json
import os
import sys

root_dir = sys.argv[1]
out_path = sys.argv[2]

entries_spec = [
    ("README.md", "README.md", "doc", True),
    ("README_ZH.md", "README_ZH.md", "doc", True),
    ("OOM-AGENT.md", "OOM-AGENT.md", "doc", True),
]

# Dynamically include ALL arch/*.oom and ALL arch/blocks/*.oom!
arch_root = os.path.join(root_dir, "arch")
arch_ooms = []
for dirpath, dirnames, filenames in os.walk(arch_root):
    dirnames.sort()
    for fn in sorted(filenames):
        if not fn.endswith(".oom"):
            continue
        full = os.path.join(dirpath, fn)
        rel = os.path.relpath(full, root_dir).replace("\\", "/")
        arch_ooms.append(rel)

arch_ooms.sort(key=lambda p: (0 if p.count("/") == 1 else 1, p))
for rel in arch_ooms:
    entries_spec.append((rel, rel, "oom", False))

entries_spec.append(("data/llama2c/tinystories_sample.txt", "web/assets/llama2c/tinystories_sample.txt", "text", False))

items = []
for vpath, rel_src, kind, locked in entries_spec:
    full = os.path.join(root_dir, rel_src)
    with open(full, "r", encoding="utf-8") as f:
        text = f.read()
    items.append({
        "path": vpath,
        "kind": kind,
        "locked": locked,
        "text": text,
    })

payload = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
js = (
    "/* Auto-generated by scripts/build_web.sh — Instant t=0 VFS Text Preload */\n"
    "(function(r){r.LLMOO_VFS_PRELOAD=" + payload + ";})(typeof window!=='undefined'?window:globalThis);\n"
)
with open(out_path, "w", encoding="utf-8") as f:
    f.write(js)
print(f"[build_web] Generated {out_path} ({len(js)} bytes, {len(items)} files)")
PYEOF

# Copy frontend HTML/CSS/JS (*.min.js only!) if present
for f in index.html style.css worker.min.js app.min.js; do
    if [ -f "${ROOT_DIR}/web/${f}" ]; then
        cp -f "${ROOT_DIR}/web/${f}" "${DIST_DIR}/${f}"
    fi
done

# Permanent Cloudflare Pages cache-busting: stamp 8-char SHA-256 content hashes (?v=<sha256_8>)
# in dependency order: WASM/llmoo_web -> worker.min.js -> app.min.js -> index.html
echo "[build_web] Stamping ?v=<sha256_8> content hashes for cache-busting..."
"${PYTHON3}" - "${DIST_DIR}" <<'PYEOF'
import hashlib
import os
import re
import sys

dist_dir = sys.argv[1]

def sha256_8(rel_path: str) -> str:
    full = os.path.join(dist_dir, rel_path)
    h = hashlib.sha256()
    with open(full, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:8]

def stamp_file(rel_path: str, replacements: list[tuple[str, str]]) -> str:
    full = os.path.join(dist_dir, rel_path)
    with open(full, "r", encoding="utf-8") as f:
        text = f.read()
    for pattern, repl in replacements:
        new_text, count = re.subn(pattern, repl, text)
        if count == 0:
            raise RuntimeError(f"Cache-busting pattern {pattern!r} matched 0 times in {rel_path}")
        text = new_text
    with open(full, "w", encoding="utf-8") as f:
        f.write(text)
    return text

hashes = {}

# 1. Hash WASM engine + Emscripten JS loader and stamp worker.min.js
hashes["llmoo_web.wasm"] = sha256_8("llmoo_web.wasm")
hashes["llmoo_web.min.js"] = sha256_8("llmoo_web.min.js")
worker_txt = stamp_file(
    "worker.min.js",
    [
        (r"\./llmoo_web\.min\.js(?:\?v=[0-9a-f]{8})?", f"./llmoo_web.min.js?v={hashes['llmoo_web.min.js']}"),
        (r"\./llmoo_web\.wasm(?:\?v=[0-9a-f]{8})?", f"./llmoo_web.wasm?v={hashes['llmoo_web.wasm']}"),
    ],
)

# 2. Hash post-stamped worker.min.js and stamp app.min.js
hashes["worker.min.js"] = sha256_8("worker.min.js")
app_txt = stamp_file(
    "app.min.js",
    [
        (r"\./worker\.min\.js(?:\?v=[0-9a-f]{8})?", f"./worker.min.js?v={hashes['worker.min.js']}"),
    ],
)

# 3. Hash all top-level CSS/JS assets (including post-stamped app.min.js) and stamp index.html
html_assets = [
    "style.css",
    "vfs_text_preload.min.js",
    "levels/curriculum.min.js",
    "vendor/jszip.min.js",
    "vendor/temml.min.js",
    "vendor/codemirror6.min.js",
    "app.min.js",
]
html_repls = []
for rel in html_assets:
    hashes[rel] = sha256_8(rel)
    esc = re.escape("./" + rel)
    html_repls.append((rf"{esc}(?:\?v=[0-9a-f]{{8}})?", f"./{rel}?v={hashes[rel]}"))

index_txt = stamp_file("index.html", html_repls)

# 4. Strict verification that EVERY local CSS/JS/Worker/WASM reference carries ?v=<8-hex>
for m in re.finditer(r'(?:href|src)="(\./[^"]+)"', index_txt):
    ref = m.group(1)
    if re.search(r"\.(?:css|js)(?:\?|$)", ref) and not re.search(r"\?v=[0-9a-f]{8}$", ref):
        raise RuntimeError(f"Unstamped CSS/JS asset in dist/index.html: {ref}")

if not re.search(r"new Worker\(['\"]\./worker\.min\.js\?v=[0-9a-f]{8}['\"]\)", app_txt):
    raise RuntimeError("Missing ?v=<hash> on Worker URL in dist/app.min.js")
if not re.search(r"importScripts\(['\"]\./llmoo_web\.min\.js\?v=[0-9a-f]{8}['\"]\)", worker_txt):
    raise RuntimeError("Missing ?v=<hash> on importScripts in dist/worker.min.js")
if not re.search(r"['\"]\./llmoo_web\.wasm\?v=[0-9a-f]{8}['\"]", worker_txt):
    raise RuntimeError("Missing ?v=<hash> on llmoo_web.wasm in dist/worker.min.js")

print("[build_web] Stamped cache-busting hashes:")
for k, v in hashes.items():
    print(f"  - {k}?v={v}")
PYEOF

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
