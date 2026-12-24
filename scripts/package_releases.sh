#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# scripts/package_releases.sh
# Per-Backend Standalone Release Packager for llmoo (macOS & Linux + zig cross)
#
# Output layout:
#   dist/releases/llmoo-<os>-<arch>-<backend>.tar.gz
#   dist/releases/llmoo-installer.sh
#   dist/releases/SHA256SUMS
#   dist/releases/manifest.json
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/dist/releases"
VERSION=""
BACKENDS_CSV="auto"
TARGETS_CSV="native"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"
DRY_RUN=0
KEEP_BUILD=0

print_help() {
  cat <<EOF
Usage: bash scripts/package_releases.sh [options]

Options:
  --backends <csv>     Comma-separated backends: auto | mlx,wgpu,tpu,cpu,cuda,rocm (default: auto)
  --targets <csv>      Comma-separated targets: native | linux-x86_64 | linux-arm64 | all (default: native)
  --version <ver>      Version string stamped into VERSION & BACKEND_INFO.json (default: from CMakeLists.txt)
  --out-dir <dir>      Output directory (default: dist/releases)
  --jobs <N>           Parallel build jobs (default: ${JOBS})
  --keep-build         Keep temporary build_rel_* directories
  --dry-run            Print planned release tarballs without building
  -h, --help           Show this help message

Examples:
  # Package native macOS arm64 (mlx, wgpu, tpu, cpu) + zig cross-compiled Linux (tpu, cpu)
  bash scripts/package_releases.sh --targets all

  # Package single backend on CI runner
  bash scripts/package_releases.sh --targets native --backends cpu
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) print_help; exit 0 ;;
    --backends) BACKENDS_CSV="$2"; shift 2 ;;
    --targets)  TARGETS_CSV="$2"; shift 2 ;;
    --version)  VERSION="$2"; shift 2 ;;
    --out-dir)  OUT_DIR="$2"; shift 2 ;;
    --jobs)     JOBS="$2"; shift 2 ;;
    --keep-build) KEEP_BUILD=1; shift ;;
    --dry-run)  DRY_RUN=1; shift ;;
    *) echo "[package_releases] Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [ -z "${VERSION}" ]; then
  VERSION="$(grep -E 'project\(llmoo VERSION ' "${ROOT_DIR}/CMakeLists.txt" | sed -E 's/.*VERSION ([0-9.]+).*/\1/' | head -n 1 || echo "0.1.0")"
fi
GIT_SHA="$(git -C "${ROOT_DIR}" rev-parse --short HEAD 2>/dev/null || echo "unknown")"
BUILT_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

HOST_OS_RAW="$(uname -s)"
case "${HOST_OS_RAW}" in
  Darwin) HOST_OS="macos" ;;
  Linux)  HOST_OS="linux" ;;
  *) echo "[package_releases] Unsupported host OS: ${HOST_OS_RAW}" >&2; exit 1 ;;
esac

HOST_ARCH_RAW="$(uname -m)"
case "${HOST_ARCH_RAW}" in
  arm64|aarch64) HOST_ARCH="arm64" ;;
  x86_64|amd64)  HOST_ARCH="x86_64" ;;
  *) echo "[package_releases] Unsupported host arch: ${HOST_ARCH_RAW}" >&2; exit 1 ;;
esac

# Build plan tuples: "os:arch:backend:mode"
PLAN=()

add_plan_for_target() {
  local tgt="$1"
  local bcsv="$2"
  local os_t arch_t mode_t
  if [ "${tgt}" = "native" ]; then
    os_t="${HOST_OS}"
    arch_t="${HOST_ARCH}"
    mode_t="native"
  elif [ "${tgt}" = "linux-x86_64" ]; then
    os_t="linux"
    arch_t="x86_64"
    mode_t="$([ "${HOST_OS}" = "linux" ] && [ "${HOST_ARCH}" = "x86_64" ] && echo "native" || echo "zig")"
  elif [ "${tgt}" = "linux-arm64" ]; then
    os_t="linux"
    arch_t="arm64"
    mode_t="$([ "${HOST_OS}" = "linux" ] && [ "${HOST_ARCH}" = "arm64" ] && echo "native" || echo "zig")"
  else
    echo "[package_releases] Unknown target: ${tgt}" >&2
    exit 1
  fi

  local backends=()
  if [ "${bcsv}" = "auto" ]; then
    if [ "${mode_t}" = "zig" ]; then
      backends=(tpu cpu)
    elif [ "${os_t}" = "macos" ] && [ "${arch_t}" = "arm64" ]; then
      backends=(mlx wgpu tpu cpu)
    elif [ "${os_t}" = "macos" ]; then
      backends=(wgpu tpu cpu)
    else
      backends=(cpu tpu wgpu)
      command -v nvcc >/dev/null 2>&1 && backends+=(cuda)
      command -v hipcc >/dev/null 2>&1 && backends+=(rocm)
    fi
  else
    IFS=',' read -r -a backends <<< "${bcsv}"
  fi

  for b in "${backends[@]}"; do
    local b_lc
    b_lc="$(printf '%s' "${b}" | tr '[:upper:]' '[:lower:]')"
    if [ "${mode_t}" = "zig" ] && [ "${b_lc}" != "cpu" ] && [ "${b_lc}" != "tpu" ]; then
      continue
    fi
    PLAN+=("${os_t}:${arch_t}:${b_lc}:${mode_t}")
  done
}

if [ "${TARGETS_CSV}" = "all" ]; then
  add_plan_for_target "native" "${BACKENDS_CSV}"
  if command -v zig >/dev/null 2>&1 || [ -x /opt/homebrew/bin/zig ]; then
    [ "${HOST_OS}:${HOST_ARCH}" != "linux:x86_64" ] && add_plan_for_target "linux-x86_64" "${BACKENDS_CSV}"
    [ "${HOST_OS}:${HOST_ARCH}" != "linux:arm64" ]  && add_plan_for_target "linux-arm64"  "${BACKENDS_CSV}"
  fi
else
  IFS=',' read -r -a tgts <<< "${TARGETS_CSV}"
  for t in "${tgts[@]}"; do
    add_plan_for_target "${t}" "${BACKENDS_CSV}"
  done
fi

echo "[package_releases] Release version=${VERSION} sha=${GIT_SHA} out=${OUT_DIR}"
for item in "${PLAN[@]}"; do
  IFS=':' read -r os_t arch_t b_lc mode_t <<< "${item}"
  echo "  - llmoo-${os_t}-${arch_t}-${b_lc}.tar.gz (${mode_t})"
done

if [ "${DRY_RUN}" -eq 1 ]; then
  exit 0
fi

mkdir -p "${OUT_DIR}"

fix_macos_rpaths() {
  local bin_path="$1"
  local lib_dir="$2"
  install_name_tool -add_rpath "@loader_path/../lib" "${bin_path}" 2>/dev/null || true
  while IFS= read -r dep; do
    [ -n "${dep}" ] || continue
    case "${dep}" in
      *libwgpu_native*.dylib|*libmlx*.dylib)
        local base
        base="$(basename "${dep}")"
        if [ -f "${dep}" ] && [ ! -f "${lib_dir}/${base}" ]; then
          cp -fL "${dep}" "${lib_dir}/${base}"
          install_name_tool -id "@rpath/${base}" "${lib_dir}/${base}" 2>/dev/null || true
          codesign -s - -f "${lib_dir}/${base}" >/dev/null 2>&1 || true
        fi
        install_name_tool -change "${dep}" "@rpath/${base}" "${bin_path}" 2>/dev/null || true
        ;;
    esac
  done < <(otool -L "${bin_path}" | awk 'NR>1 {print $1}')
  codesign -s - -f "${bin_path}" >/dev/null 2>&1 || true
}

fix_linux_rpaths() {
  local bin_path="$1"
  local lib_dir="$2"
  if command -v patchelf >/dev/null 2>&1; then
    patchelf --set-rpath '$ORIGIN/../lib' "${bin_path}" 2>/dev/null || true
  fi
  if command -v ldd >/dev/null 2>&1; then
    while IFS= read -r dep; do
      [ -n "${dep}" ] && [ -f "${dep}" ] || continue
      case "${dep}" in
        *libwgpu_native*.so*)
          cp -fL "${dep}" "${lib_dir}/$(basename "${dep}")"
          ;;
      esac
    done < <(ldd "${bin_path}" 2>/dev/null | awk '/=>/ {print $3}')
  fi
}

BUILT_ARCHIVES=()

for item in "${PLAN[@]}"; do
  IFS=':' read -r os_t arch_t b_lc mode_t <<< "${item}"
  b_uc="$(printf '%s' "${b_lc}" | tr '[:lower:]' '[:upper:]')"
  bdir="${ROOT_DIR}/build_rel_${os_t}_${arch_t}_${b_lc}"
  stage="${bdir}/stage"
  tar_name="llmoo-${os_t}-${arch_t}-${b_lc}.tar.gz"

  echo "[package_releases] === Building ${tar_name} (backend=${b_uc}, mode=${mode_t}) ==="
  rm -rf "${bdir}"
  mkdir -p "${bdir}"

  cmake_args=(
    -S "${ROOT_DIR}"
    -B "${bdir}"
    -DCMAKE_BUILD_TYPE=Release
    -DLLMOO_BACKEND="${b_uc}"
    -DLLMOO_BUILD_TESTS=OFF
    -DLLMOO_BUILD_APPS=ON
    -DLLMOO_BUILD_SERVER=ON
  )
  if command -v ninja >/dev/null 2>&1; then
    cmake_args+=(-G Ninja)
  fi

  if [ "${mode_t}" = "zig" ]; then
    zig_bin="${ZIG_BIN:-$(command -v zig 2>/dev/null || echo /opt/homebrew/bin/zig)}"
    if [ ! -x "${zig_bin}" ]; then
      echo "[package_releases] Skipping ${tar_name}: zig not installed" >&2
      continue
    fi
    zig_triple="$( [ "${arch_t}" = "arm64" ] && echo "aarch64-linux-gnu.2.35" || echo "x86_64-linux-gnu.2.35" )"
    zig_cc="${bdir}/zig_cc.sh"
    zig_cxx="${bdir}/zig_cxx.sh"
    zig_ar="${bdir}/zig_ar.sh"
    zig_ranlib="${bdir}/zig_ranlib.sh"
    printf '#!/usr/bin/env bash\nexec "%s" cc -target %s "$@"\n' "${zig_bin}" "${zig_triple}" > "${zig_cc}"
    printf '#!/usr/bin/env bash\nexec "%s" c++ -target %s "$@"\n' "${zig_bin}" "${zig_triple}" > "${zig_cxx}"
    printf '#!/usr/bin/env bash\nexec "%s" ar "$@"\n' "${zig_bin}" > "${zig_ar}"
    printf '#!/usr/bin/env bash\nexec "%s" ranlib "$@"\n' "${zig_bin}" > "${zig_ranlib}"
    chmod +x "${zig_cc}" "${zig_cxx}" "${zig_ar}" "${zig_ranlib}"
    cmake_args+=(
      -DCMAKE_SYSTEM_NAME=Linux
      -DCMAKE_SYSTEM_PROCESSOR="${arch_t}"
      -DCMAKE_C_COMPILER="${zig_cc}"
      -DCMAKE_CXX_COMPILER="${zig_cxx}"
      -DCMAKE_AR="${zig_ar}"
      -DCMAKE_RANLIB="${zig_ranlib}"
      -DCMAKE_EXE_LINKER_FLAGS="-s -Wl,-rpath,\$ORIGIN/../lib"
    )
  elif [ "${os_t}" = "linux" ]; then
    cmake_args+=(-DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,\$ORIGIN/../lib")
  fi

  if ! cmake "${cmake_args[@]}"; then
    echo "[package_releases] WARN: CMake configure failed for ${tar_name}; skipping." >&2
    [ "${KEEP_BUILD}" -eq 0 ] && rm -rf "${bdir}"
    continue
  fi

  build_targets=(oom-lsp bench_llmoo)
  [ -f "${ROOT_DIR}/third_party/cpp-httplib/httplib.h" ] && build_targets+=(llmoo_server)
  if grep -q 'llmoo_cli' "${ROOT_DIR}/cmake/server_and_cli.cmake" 2>/dev/null; then
    build_targets+=(llmoo_cli)
  fi

  if ! cmake --build "${bdir}" --target "${build_targets[@]}" -j "${JOBS}"; then
    # Fallback to building all default targets if llmoo_cli isn't wired yet
    if ! cmake --build "${bdir}" -j "${JOBS}"; then
      echo "[package_releases] WARN: Build failed for ${tar_name}; skipping." >&2
      [ "${KEEP_BUILD}" -eq 0 ] && rm -rf "${bdir}"
      continue
    fi
  fi

  mkdir -p "${stage}/bin" "${stage}/lib" "${stage}/arch/blocks"
  staged_bins=()
  for bin in llmoo llmoo_server oom-lsp bench_llmoo; do
    if [ -f "${bdir}/${bin}" ]; then
      cp -f "${bdir}/${bin}" "${stage}/bin/${bin}"
      chmod +x "${stage}/bin/${bin}"
      staged_bins+=("${bin}")
      if [ "${os_t}" = "macos" ] && [ "${mode_t}" = "native" ]; then
        fix_macos_rpaths "${stage}/bin/${bin}" "${stage}/lib"
      elif [ "${os_t}" = "linux" ] && [ "${mode_t}" = "native" ]; then
        fix_linux_rpaths "${stage}/bin/${bin}" "${stage}/lib"
      fi
    fi
  done

  # Bundle mlx.metallib once in lib/ and symlink from bin/ (zero duplication, works standalone)
  if [ "${b_lc}" = "mlx" ]; then
    while IFS= read -r mlib; do
      [ -f "${mlib}" ] || continue
      cp -f "${mlib}" "${stage}/lib/$(basename "${mlib}")"
      ln -sf "../lib/$(basename "${mlib}")" "${stage}/bin/$(basename "${mlib}")"
    done < <(find "${bdir}" -name 'mlx.metallib' -type f 2>/dev/null)
  fi

  # Bundle installer itself into bin/
  cp -f "${ROOT_DIR}/scripts/llmoo-installer.sh" "${stage}/bin/llmoo-installer"
  chmod +x "${stage}/bin/llmoo-installer"
  staged_bins+=("llmoo-installer")

  # Bundle arch/*.oom (chmod +x) & arch/blocks/*.oom
  for f in "${ROOT_DIR}/arch"/*.oom; do
    [ -f "${f}" ] || continue
    cp -f "${f}" "${stage}/arch/$(basename "${f}")"
    chmod +x "${stage}/arch/$(basename "${f}")"
  done
  for f in "${ROOT_DIR}/arch/blocks"/*.oom; do
    [ -f "${f}" ] || continue
    cp -f "${f}" "${stage}/arch/blocks/$(basename "${f}")"
  done

  printf '%s\n' "${VERSION}" > "${stage}/VERSION"
  bins_json="$(printf '"%s",' "${staged_bins[@]}" | sed 's/,$//')"
  cat > "${stage}/BACKEND_INFO.json" <<EOF
{
  "version": "${VERSION}",
  "os": "${os_t}",
  "arch": "${arch_t}",
  "backend": "${b_lc}",
  "git_sha": "${GIT_SHA}",
  "built_at": "${BUILT_AT}",
  "binaries": [${bins_json}]
}
EOF

  tar -czf "${OUT_DIR}/${tar_name}" -C "${stage}" .
  BUILT_ARCHIVES+=("${tar_name}")
  echo "[package_releases] Packaged ${OUT_DIR}/${tar_name}"

  if [ "${KEEP_BUILD}" -eq 0 ]; then
    rm -rf "${bdir}"
  fi
done

cp -f "${ROOT_DIR}/scripts/llmoo-installer.sh" "${OUT_DIR}/llmoo-installer.sh"
chmod +x "${OUT_DIR}/llmoo-installer.sh"

# Generate SHA256SUMS + manifest.json
(
  cd "${OUT_DIR}"
  rm -f SHA256SUMS
  if command -v shasum >/dev/null 2>&1; then
    for f in llmoo-*.tar.gz llmoo-installer.sh; do
      [ -f "${f}" ] && shasum -a 256 "${f}" >> SHA256SUMS
    done
  elif command -v sha256sum >/dev/null 2>&1; then
    for f in llmoo-*.tar.gz llmoo-installer.sh; do
      [ -f "${f}" ] && sha256sum "${f}" >> SHA256SUMS
    done
  fi
)

python3 - "${OUT_DIR}" "${VERSION}" "${GIT_SHA}" "${BUILT_AT}" <<'PYEOF'
import hashlib, json, os, re, sys

out_dir, version, git_sha, built_at = sys.argv[1:5]
artifacts = []
for fn in sorted(os.listdir(out_dir)):
    if not fn.endswith(".tar.gz"):
        continue
    m = re.match(r"^llmoo-([a-z0-9_]+)-([a-z0-9_]+)-([a-z0-9_]+)\.tar\.gz$", fn)
    if not m:
        continue
    full = os.path.join(out_dir, fn)
    h = hashlib.sha256()
    with open(full, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    artifacts.append({
        "file": fn,
        "os": m.group(1),
        "arch": m.group(2),
        "backend": m.group(3),
        "size_bytes": os.path.getsize(full),
        "sha256": h.hexdigest(),
    })

manifest = {
    "version": version,
    "git_sha": git_sha,
    "built_at": built_at,
    "installer": "llmoo-installer.sh",
    "artifacts": artifacts,
}
with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(f"[package_releases] Wrote manifest.json with {len(artifacts)} archive(s)")
PYEOF
