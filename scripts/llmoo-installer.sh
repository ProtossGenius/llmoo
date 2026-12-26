#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# llmoo-installer — Interactive & CLI Installer / Updater / Uninstaller
# Supported OS: macOS (Darwin) and Linux ONLY.
#
# Installs itself to <bin_dir>/llmoo-installer so `llmoo-installer` is on PATH.
# Registers LLMOO_HOME, LLMOO_ARCH, LLMOO_MODELS, PATH, and zsh `alias -s oom=llmoo`.
# STRICT GUARANTEE: NEVER deletes `models/` or any `.gguf`/`.safetensors`/`.bin`/`.llmoo` files!
# ==============================================================================

INSTALLER_VERSION="0.1.0"
DEFAULT_REPO="ProtossGenius/llmoo"

TMP_CLEANUP_PATHS=()
cleanup_temp_paths() {
  local p
  for p in "${TMP_CLEANUP_PATHS[@]:-}"; do
    [ -n "${p}" ] && rm -rf "${p}" 2>/dev/null || true
  done
}
trap cleanup_temp_paths EXIT

# Snapshot our own script path at startup so self-invoked `llmoo-installer --action reinstall`
# can safely clean the old `<bin_dir>/llmoo-installer` and still install itself into the new dir.
SELF_SNAPSHOT_FILE=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  SELF_SNAPSHOT_FILE="$(mktemp "${TMPDIR:-/tmp}/llmoo-installer-self.XXXXXX" 2>/dev/null || true)"
  if [ -n "${SELF_SNAPSHOT_FILE}" ]; then
    cp -f "${BASH_SOURCE[0]}" "${SELF_SNAPSHOT_FILE}" 2>/dev/null || SELF_SNAPSHOT_FILE=""
    [ -n "${SELF_SNAPSHOT_FILE}" ] && TMP_CLEANUP_PATHS+=("${SELF_SNAPSHOT_FILE}")
  fi
fi

# --- OS Guard (macOS & Linux only) ---
OS_RAW="$(uname -s 2>/dev/null || echo unknown)"
case "${OS_RAW}" in
  Darwin) OS_NAME="macos" ;;
  Linux)  OS_NAME="linux" ;;
  *)
    echo "[llmoo-installer] ERROR: Unsupported OS '${OS_RAW}'. llmoo-installer supports macOS (Darwin) and Linux only." >&2
    exit 1
    ;;
esac

ARCH_RAW="$(uname -m 2>/dev/null || echo unknown)"
case "${ARCH_RAW}" in
  arm64|aarch64) ARCH_NAME="arm64" ;;
  x86_64|amd64)  ARCH_NAME="x86_64" ;;
  *)
    echo "[llmoo-installer] ERROR: Unsupported CPU architecture '${ARCH_RAW}'." >&2
    exit 1
    ;;
esac

# --- Colors (only on TTY) ---
if [ -t 1 ]; then
  C_BOLD=$'\033[1m'
  C_CYAN=$'\033[36m'
  C_GREEN=$'\033[32m'
  C_YELLOW=$'\033[33m'
  C_RED=$'\033[31m'
  C_RESET=$'\033[0m'
else
  C_BOLD="" C_CYAN="" C_GREEN="" C_YELLOW="" C_RED="" C_RESET=""
fi

info()  { printf '%s[llmoo-installer]%s %s\n' "${C_CYAN}" "${C_RESET}" "$*"; }
ok()    { printf '%s[llmoo-installer]%s %s\n' "${C_GREEN}" "${C_RESET}" "$*"; }
warn()  { printf '%s[llmoo-installer]%s %s\n' "${C_YELLOW}" "${C_RESET}" "$*" >&2; }
err()   { printf '%s[llmoo-installer] ERROR:%s %s\n' "${C_RED}" "${C_RESET}" "$*" >&2; }

# --- Paths & State ---
CONFIG_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/llmoo"
CONFIG_FILE="${CONFIG_DIR}/install.conf"

# CLI options (empty means "not passed via flag" -> interactive prompt if TTY and not -y)
OPT_PREFIX=""
OPT_BIN_DIR=""
OPT_ARCH_DIR=""
OPT_MODELS_DIR=""
OPT_BACKEND=""
OPT_SOURCE_DIR=""
OPT_LOCAL_BUILD=""
OPT_INSTALL_DIR=""
OPT_REPO="${DEFAULT_REPO}"
OPT_VERSION="latest"
OPT_SHELL_RC=""
OPT_ACTION=""
OPT_YES=0
OPT_DETECT_ONLY=0

print_help() {
  cat <<EOF
llmoo-installer ${INSTALLER_VERSION} — macOS & Linux Installer, Updater & Uninstaller for llmoo

USAGE:
  llmoo-installer [options]
  bash scripts/llmoo-installer.sh [options]

OPTIONS:
  --prefix <dir>                Installation root directory (default: ~/.llmoo)
  --install-dir <prefix>        Alias for --prefix (default: \$HOME/.local when --local-build is set)
  --local-build <build_dir>     Install locally built binaries (llmoo, llmoo_server, etc.),
                                backend plugins (libllmoo_backend_*.so/.dylib), and arch/*.oom
                                directly from a CMake build directory (zero network downloads)
  --bin-dir <dir>               Executable install directory (default: <prefix>/bin)
  --arch-dir <dir>              Custom .oom architectures directory -> sets LLMOO_ARCH
                                (default: <prefix>/arch)
  --models-dir <dir>            Models directory -> sets LLMOO_MODELS (default: <prefix>/models)
  --backend <name>              Compute backend: auto | mlx | cuda | rocm | tpu | wgpu | cpu
                                (default: auto — detects optimal hardware accelerator)
  --source-dir <dir>            Install from a local build/source checkout or release tarball dir
  --repo <owner/repo>           GitHub repo for release downloads (default: ${DEFAULT_REPO})
  --version <tag|latest>        Release tag to install (default: latest)
  --shell-rc <auto|path|none>   Shell rc file for PATH/LLMOO_ARCH registration (default: auto)
  --action <mode>               Action: install | update | reinstall | uninstall | status
  --uninstall                   Shorthand for --action uninstall
  --detect-hardware             Print detected OS/CPU/optimal backend and exit
  -y, --yes                     Non-interactive mode (accept defaults for unspecified options)
  -h, --help                    Show this help message

HARDWARE AUTO-DETECTION (--backend auto):
  macOS Apple Silicon (arm64) : mlx -> wgpu -> cpu
  macOS Intel (x86_64)        : wgpu -> cpu
  Linux Google Cloud TPU      : tpu (/dev/accel*, PCI 0x1ae0, \$TPU_NAME, libtpu.so)
  Linux NVIDIA GPU            : cuda -> wgpu -> cpu (nvidia-smi / /dev/nvidia0)
  Linux AMD ROCm GPU          : rocm -> wgpu -> cpu (rocminfo / /dev/kfd)
  Linux Vulkan GPU            : wgpu -> cpu
  Fallback                    : cpu

MODEL SAFETY GUARANTEE:
  Updating, reinstalling to a new directory, or running --uninstall NEVER deletes
  your models/ directory or any .gguf / .safetensors / .bin / .llmoo model weights.

EXAMPLES:
  # Interactive step-by-step installation wizard
  bash scripts/llmoo-installer.sh

  # Install directly from a local CMake build directory (no GitHub download needed!)
  bash scripts/llmoo-installer.sh --local-build build_rocm --install-dir \$HOME/.local

  # Non-interactive install with custom LLMOO_ARCH directory
  bash scripts/llmoo-installer.sh -y --prefix ~/.llmoo --arch-dir ~/my_oom_arch --backend auto

  # Install offline from local repo / release directory
  bash scripts/llmoo-installer.sh -y --source-dir . --prefix ~/.llmoo

  # Check installation status or uninstall cleanly (preserving models/)
  llmoo-installer --action status
  llmoo-installer --uninstall -y
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      print_help
      exit 0
      ;;
    --prefix)
      [ $# -ge 2 ] || { err "--prefix requires a path"; exit 1; }
      OPT_PREFIX="$2"; shift 2 ;;
    --install-dir)
      [ $# -ge 2 ] || { err "--install-dir requires a path"; exit 1; }
      OPT_INSTALL_DIR="$2"; shift 2 ;;
    --local-build)
      [ $# -ge 2 ] || { err "--local-build requires a build directory path"; exit 1; }
      OPT_LOCAL_BUILD="$2"; shift 2 ;;
    --bin-dir)
      [ $# -ge 2 ] || { err "--bin-dir requires a path"; exit 1; }
      OPT_BIN_DIR="$2"; shift 2 ;;
    --arch-dir)
      [ $# -ge 2 ] || { err "--arch-dir requires a path"; exit 1; }
      OPT_ARCH_DIR="$2"; shift 2 ;;
    --models-dir)
      [ $# -ge 2 ] || { err "--models-dir requires a path"; exit 1; }
      OPT_MODELS_DIR="$2"; shift 2 ;;
    --backend)
      [ $# -ge 2 ] || { err "--backend requires a value"; exit 1; }
      OPT_BACKEND="$2"; shift 2 ;;
    --source-dir)
      [ $# -ge 2 ] || { err "--source-dir requires a path"; exit 1; }
      OPT_SOURCE_DIR="$2"; shift 2 ;;
    --repo)
      [ $# -ge 2 ] || { err "--repo requires owner/repo"; exit 1; }
      OPT_REPO="$2"; shift 2 ;;
    --version)
      [ $# -ge 2 ] || { err "--version requires a tag or 'latest'"; exit 1; }
      OPT_VERSION="$2"; shift 2 ;;
    --shell-rc)
      [ $# -ge 2 ] || { err "--shell-rc requires auto|<path>|none"; exit 1; }
      OPT_SHELL_RC="$2"; shift 2 ;;
    --action)
      [ $# -ge 2 ] || { err "--action requires install|update|reinstall|uninstall|status"; exit 1; }
      OPT_ACTION="$2"; shift 2 ;;
    --uninstall)
      OPT_ACTION="uninstall"; shift ;;
    --detect-hardware)
      OPT_DETECT_ONLY=1; shift ;;
    -y|--yes)
      OPT_YES=1; shift ;;
    *)
      err "Unknown option: $1 (run with --help)"
      exit 1 ;;
  esac
done

# Support --install-dir as alias for --prefix, and default to $HOME/.local in --local-build mode
if [ -n "${OPT_INSTALL_DIR}" ] && [ -z "${OPT_PREFIX}" ]; then
  OPT_PREFIX="${OPT_INSTALL_DIR}"
fi
if [ -n "${OPT_LOCAL_BUILD}" ]; then
  OPT_YES=1
  if [ -z "${OPT_PREFIX}" ]; then
    OPT_PREFIX="${HOME}/.local"
  fi
fi

expand_path() {
  local p="$1"
  case "${p}" in
    "~")   printf '%s\n' "${HOME}" ;;
    "~/"*) printf '%s/%s\n' "${HOME}" "${p#~/}" ;;
    *)     printf '%s\n' "${p}" ;;
  esac
}

# --- Hardware Auto-Detection ---
detect_optimal_backend() {
  if [ "${OS_NAME}" = "macos" ]; then
    if [ "${ARCH_NAME}" = "arm64" ]; then
      echo "mlx"
    else
      echo "wgpu"
    fi
    return 0
  fi

  # Linux detection priority: TPU -> CUDA -> ROCm -> Vulkan(wgpu) -> CPU
  # 1. Google Cloud TPU
  if [ -n "${TPU_NAME:-}" ] || [ -f "/lib/libtpu.so" ] || [ -f "/usr/lib/libtpu.so" ]; then
    echo "tpu"
    return 0
  fi
  for dev in /dev/accel*; do
    if [ -e "${dev}" ]; then
      echo "tpu"
      return 0
    fi
  done
  for vend in /sys/bus/pci/devices/*/vendor; do
    if [ -r "${vend}" ] && grep -qi "0x1ae0" "${vend}" 2>/dev/null; then
      echo "tpu"
      return 0
    fi
  done

  # 2. NVIDIA CUDA
  if [ -e "/dev/nvidia0" ] || (command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1); then
    echo "cuda"
    return 0
  fi

  # 3. AMD ROCm
  if [ -e "/dev/kfd" ] || (command -v rocminfo >/dev/null 2>&1 && rocminfo >/dev/null 2>&1); then
    echo "rocm"
    return 0
  fi

  # 4. Vulkan GPU -> wgpu
  if command -v vulkaninfo >/dev/null 2>&1 && vulkaninfo --summary >/dev/null 2>&1; then
    echo "wgpu"
    return 0
  fi
  for icd in /usr/share/vulkan/icd.d/*.json /etc/vulkan/icd.d/*.json; do
    if [ -f "${icd}" ] && ! printf '%s' "${icd}" | grep -qi "lvp\|swiftshader"; then
      echo "wgpu"
      return 0
    fi
  done

  # 5. Fallback CPU
  echo "cpu"
}

backend_fallback_chain() {
  local primary="$1"
  case "${OS_NAME}:${ARCH_NAME}:${primary}" in
    macos:arm64:mlx)  echo "mlx wgpu cpu" ;;
    macos:*:wgpu)     echo "wgpu cpu" ;;
    linux:*:tpu)      echo "tpu cpu" ;;
    linux:*:cuda)     echo "cuda wgpu cpu" ;;
    linux:*:rocm)     echo "rocm wgpu cpu" ;;
    linux:*:wgpu)     echo "wgpu cpu" ;;
    *)                echo "${primary} cpu" ;;
  esac
}

validate_backend() {
  case "$1" in
    auto|mlx|cuda|rocm|tpu|wgpu|cpu) return 0 ;;
    *) err "Invalid backend '$1'. Choose: auto, mlx, cuda, rocm, tpu, wgpu, cpu"; exit 1 ;;
  esac
}

if [ "${OPT_DETECT_ONLY}" -eq 1 ]; then
  det="$(detect_optimal_backend)"
  printf 'OS=%s\nARCH=%s\nBACKEND=%s\nFALLBACK_CHAIN=%s\n' \
    "${OS_NAME}" "${ARCH_NAME}" "${det}" "$(backend_fallback_chain "${det}")"
  exit 0
fi

# --- Interactive Prompt Helper ---
is_interactive() {
  [ "${OPT_YES}" -eq 0 ] && [ -t 0 ]
}

prompt_default() {
  local prompt_msg="$1"
  local def_val="$2"
  local ans=""
  if is_interactive; then
    printf '%s [%s]: ' "${prompt_msg}" "${def_val}" >&2
    IFS= read -r ans || true
  fi
  if [ -z "${ans}" ]; then
    printf '%s\n' "${def_val}"
  else
    printf '%s\n' "${ans}"
  fi
}

# --- Previous Install State ---
PREV_FOUND=0
PREV_PREFIX=""
PREV_BIN_DIR=""
PREV_ARCH_DIR=""
PREV_MODELS_DIR=""
PREV_BACKEND=""
PREV_SHELL_RC=""
PREV_VERSION=""

load_existing_config() {
  if [ -f "${CONFIG_FILE}" ]; then
    PREV_FOUND=1
    while IFS='=' read -r k v; do
      v="${v%\"}"
      v="${v#\"}"
      case "${k}" in
        PREFIX)     PREV_PREFIX="${v}" ;;
        BIN_DIR)    PREV_BIN_DIR="${v}" ;;
        ARCH_DIR)   PREV_ARCH_DIR="${v}" ;;
        MODELS_DIR) PREV_MODELS_DIR="${v}" ;;
        BACKEND)    PREV_BACKEND="${v}" ;;
        SHELL_RC)   PREV_SHELL_RC="${v}" ;;
        VERSION)    PREV_VERSION="${v}" ;;
      esac
    done < "${CONFIG_FILE}"
  fi
}

save_install_config() {
  mkdir -p "${CONFIG_DIR}"
  cat > "${CONFIG_FILE}" <<EOF
PREFIX="${FINAL_PREFIX}"
BIN_DIR="${FINAL_BIN_DIR}"
ARCH_DIR="${FINAL_ARCH_DIR}"
MODELS_DIR="${FINAL_MODELS_DIR}"
BACKEND="${FINAL_BACKEND}"
SHELL_RC="${FINAL_SHELL_RC}"
VERSION="${FINAL_VERSION}"
OS="${OS_NAME}"
ARCH="${ARCH_NAME}"
EOF
}

detect_default_shell_rc() {
  local sh_name
  sh_name="$(basename "${SHELL:-/bin/sh}")"
  case "${sh_name}" in
    zsh)  printf '%s/.zshrc\n' "${HOME}" ;;
    bash)
      if [ "${OS_NAME}" = "macos" ] && [ -f "${HOME}/.bash_profile" ] && [ ! -f "${HOME}/.bashrc" ]; then
        printf '%s/.bash_profile\n' "${HOME}"
      else
        printf '%s/.bashrc\n' "${HOME}"
      fi
      ;;
    *)    printf '%s/.profile\n' "${HOME}" ;;
  esac
}

# --- RC Block Management (Idempotent) ---
RC_BEGIN="# >>> llmoo initialize >>>"
RC_END="# <<< llmoo initialize <<<"

remove_rc_block() {
  local rc_file="$1"
  [ -n "${rc_file}" ] && [ "${rc_file}" != "none" ] && [ -f "${rc_file}" ] || return 0
  local tmp_rc="${rc_file}.llmoo.tmp.$$"
  awk -v beg="${RC_BEGIN}" -v end="${RC_END}" '
    $0 == beg { skip=1; next }
    $0 == end { skip=0; next }
    !skip { print }
  ' "${rc_file}" > "${tmp_rc}"
  mv -f "${tmp_rc}" "${rc_file}"
}

register_rc_block() {
  local rc_file="$1"
  local env_file="$2"
  [ -n "${rc_file}" ] && [ "${rc_file}" != "none" ] || return 0
  mkdir -p "$(dirname "${rc_file}")"
  touch "${rc_file}"
  remove_rc_block "${rc_file}"
  cat >> "${rc_file}" <<EOF
${RC_BEGIN}
# Managed by llmoo-installer — edit ${env_file} or re-run llmoo-installer to update.
[ -f "${env_file}" ] && . "${env_file}"
${RC_END}
EOF
}

write_env_sh() {
  local prefix="$1"
  local bin_dir="$2"
  local arch_dir="$3"
  local models_dir="$4"
  local env_file="${prefix}/env.sh"
  mkdir -p "${prefix}"
  cat > "${env_file}" <<EOF
# Auto-generated by llmoo-installer
export LLMOO_HOME="${prefix}"
export LLMOO_ARCH="${arch_dir}"
export LLMOO_MODELS="${models_dir}"
case ":\${LLMOO_PLUGIN_PATH:-}:" in
  *:"${prefix}/lib":*) ;;
  *) export LLMOO_PLUGIN_PATH="${prefix}/lib\${LLMOO_PLUGIN_PATH:+:\${LLMOO_PLUGIN_PATH}}" ;;
esac
case ":\${PATH}:" in
  *:"${bin_dir}":*) ;;
  *) export PATH="${bin_dir}:\${PATH}" ;;
esac
case ":\${PATH}:" in
  *:"\${LLMOO_ARCH}":*) ;;
  *) export PATH="\${LLMOO_ARCH}:\${PATH}" ;;
esac
if [ -n "\${ZSH_VERSION:-}" ]; then
  alias -s oom=llmoo
fi
EOF
  chmod 0644 "${env_file}"
}

# --- Model-Safe Cleanup (NEVER deletes models/ or any model weight files!) ---
clean_managed_install() {
  local old_prefix="$1"
  local old_bin="$2"
  local old_arch="$3"
  local old_models="$4"
  local old_rc="$5"
  local remove_self="${6:-1}"

  info "Cleaning managed llmoo installation files (strictly preserving models/)..."

  # 1. Remove managed binaries ONLY (never rm -rf bin_dir in case it's /usr/local/bin or ~/.local/bin)
  local managed_bins=(
    llmoo
    llmoo_server
    oom-lsp
    bench_llmoo
    llmoo_shared_prefix
    llmoo_shared_prefix_server
    llmoo_edit_client
    verify_qwen
    train_mnist
    mlx.metallib
  )
  if [ "${remove_self}" -eq 1 ]; then
    managed_bins+=(llmoo-installer)
  fi
  if [ -n "${old_bin}" ] && [ -d "${old_bin}" ]; then
    for b in "${managed_bins[@]}"; do
      if [ -f "${old_bin}/${b}" ] || [ -L "${old_bin}/${b}" ]; then
        rm -f "${old_bin}/${b}"
      fi
    done
    # Remove managed backend plugins colocated in <old_bin>/plugins/
    if [ -d "${old_bin}/plugins" ]; then
      for p in "${old_bin}/plugins"/libllmoo_backend_*.so "${old_bin}/plugins"/libllmoo_backend_*.dylib; do
        [ -e "${p}" ] || [ -L "${p}" ] || continue
        rm -f "${p}"
      done
      rmdir "${old_bin}/plugins" 2>/dev/null || true
    fi
  fi

  # 2. Remove ONLY managed llmoo shared libraries inside <old_prefix>/lib (safe for ~/.local/lib!)
  if [ -n "${old_prefix}" ] && [ -d "${old_prefix}/lib" ]; then
    for libf in \
      "${old_prefix}/lib"/libllmoo_backend_*.so \
      "${old_prefix}/lib"/libllmoo_backend_*.dylib \
      "${old_prefix}/lib"/libllmoo*.so \
      "${old_prefix}/lib"/libllmoo*.dylib \
      "${old_prefix}/lib"/libmlx*.so \
      "${old_prefix}/lib"/libmlx*.dylib \
      "${old_prefix}/lib"/libwgpu_native*.so \
      "${old_prefix}/lib"/libwgpu_native*.dylib \
      "${old_prefix}/lib/mlx.metallib"; do
      [ -e "${libf}" ] || [ -L "${libf}" ] || continue
      rm -f "${libf}"
    done
    rmdir "${old_prefix}/lib" 2>/dev/null || true
  fi

  # 3. Remove managed .oom files in old_arch ONLY (never touch any model weight files even if placed nearby!)
  if [ -n "${old_arch}" ] && [ -d "${old_arch}" ]; then
    find "${old_arch}" -maxdepth 2 -type f -name '*.oom' -delete 2>/dev/null || true
    rmdir "${old_arch}/blocks" 2>/dev/null || true
    rmdir "${old_arch}" 2>/dev/null || true
  fi

  # 4. Remove managed metadata & env.sh (NEVER touch models/ or *.gguf/*.safetensors/*.bin/*.llmoo)
  if [ -n "${old_prefix}" ]; then
    rm -f "${old_prefix}/env.sh" "${old_prefix}/VERSION" "${old_prefix}/BACKEND_INFO.json" "${old_prefix}/server.json"
    rmdir "${old_bin}" 2>/dev/null || true
    # Only remove old_prefix if completely empty (fails harmlessly if models/ or user files exist!)
    rmdir "${old_prefix}" 2>/dev/null || true
  fi

  # 5. Clean shell RC block
  if [ -n "${old_rc}" ] && [ "${old_rc}" != "none" ]; then
    remove_rc_block "${old_rc}"
  fi
  # Only also clean default shell rc when user did NOT isolate --shell-rc (custom path or 'none')
  # and the previous RC lived under $HOME (e.g. user switched shells between ~/.bashrc and ~/.zshrc).
  local rc_isolated=0
  if [ -n "${OPT_SHELL_RC}" ] && [ "${OPT_SHELL_RC}" != "auto" ]; then
    rc_isolated=1
  fi
  if [ -z "${old_rc}" ] || [ "${old_rc}" = "none" ]; then
    rc_isolated=1
  else
    case "${old_rc}" in
      "${HOME}/"*) ;;
      *) rc_isolated=1 ;;
    esac
  fi
  if [ "${rc_isolated}" -eq 0 ]; then
    local def_rc
    def_rc="$(detect_default_shell_rc)"
    if [ -n "${def_rc}" ] && [ "${def_rc}" != "${old_rc}" ]; then
      remove_rc_block "${def_rc}"
    fi
  fi

  if [ -n "${old_models}" ] && [ -d "${old_models}" ]; then
    ok "Preserved models directory untouched: ${old_models}"
  fi
}

# --- Install Payloads ---
install_from_extracted_dir() {
  local stage="$1"
  mkdir -p "${FINAL_PREFIX}" "${FINAL_BIN_DIR}" "${FINAL_ARCH_DIR}" "${FINAL_MODELS_DIR}"

  # Copy binaries
  local bin_src=""
  if [ -d "${stage}/bin" ]; then
    bin_src="${stage}/bin"
  elif [ -d "${stage}/build" ]; then
    bin_src="${stage}/build"
  else
    bin_src="${stage}"
  fi

  local copied_bins=0
  for b in llmoo llmoo_server oom-lsp bench_llmoo llmoo_shared_prefix llmoo_shared_prefix_server verify_qwen train_mnist; do
    if [ -f "${bin_src}/${b}" ]; then
      rm -f "${FINAL_BIN_DIR}/${b}"
      cp -f "${bin_src}/${b}" "${FINAL_BIN_DIR}/${b}"
      chmod +x "${FINAL_BIN_DIR}/${b}"
      copied_bins=$((copied_bins + 1))
    fi
  done

  # Copy shared libraries (libwgpu_native, libmlx, mlx.metallib, etc.)
  if [ -d "${stage}/lib" ]; then
    mkdir -p "${FINAL_PREFIX}/lib"
    cp -Rf "${stage}/lib/." "${FINAL_PREFIX}/lib/"
  fi

  # Colocate mlx.metallib alongside installed binaries so MLX finds Metal shaders standalone
  if [ -f "${stage}/lib/mlx.metallib" ]; then
    rm -f "${FINAL_BIN_DIR}/mlx.metallib"
    cp -fL "${stage}/lib/mlx.metallib" "${FINAL_BIN_DIR}/mlx.metallib"
  elif [ -f "${bin_src}/mlx.metallib" ]; then
    rm -f "${FINAL_BIN_DIR}/mlx.metallib"
    cp -fL "${bin_src}/mlx.metallib" "${FINAL_BIN_DIR}/mlx.metallib"
  fi

  # Copy arch/*.oom (chmod +x for shebang execution) & arch/blocks/*.oom
  if [ -d "${stage}/arch" ]; then
    for f in "${stage}/arch"/*.oom; do
      [ -f "${f}" ] || continue
      cp -f "${f}" "${FINAL_ARCH_DIR}/$(basename "${f}")"
      chmod +x "${FINAL_ARCH_DIR}/$(basename "${f}")"
    done
    if [ -d "${stage}/arch/blocks" ]; then
      mkdir -p "${FINAL_ARCH_DIR}/blocks"
      for f in "${stage}/arch/blocks"/*.oom; do
        [ -f "${f}" ] || continue
        cp -f "${f}" "${FINAL_ARCH_DIR}/blocks/$(basename "${f}")"
      done
    fi
  fi

  # Also keep track of bundled llmoo-installer from extracted archive / source checkout as fallback
  STAGE_BUNDLED_INSTALLER=""
  if [ -f "${bin_src}/llmoo-installer" ]; then
    STAGE_BUNDLED_INSTALLER="${bin_src}/llmoo-installer"
  elif [ -f "${stage}/scripts/llmoo-installer.sh" ]; then
    STAGE_BUNDLED_INSTALLER="${stage}/scripts/llmoo-installer.sh"
  fi
  if [ -n "${STAGE_BUNDLED_INSTALLER}" ] && [ ! -f "${FINAL_BIN_DIR}/llmoo-installer" ]; then
    cp -f "${STAGE_BUNDLED_INSTALLER}" "${FINAL_BIN_DIR}/llmoo-installer"
    chmod +x "${FINAL_BIN_DIR}/llmoo-installer"
  fi

  # Metadata files
  if [ -f "${stage}/VERSION" ]; then
    cp -f "${stage}/VERSION" "${FINAL_PREFIX}/VERSION"
    FINAL_VERSION="$(cat "${stage}/VERSION" | tr -d '[:space:]')"
  else
    printf '%s\n' "${FINAL_VERSION}" > "${FINAL_PREFIX}/VERSION"
  fi
  if [ -f "${stage}/BACKEND_INFO.json" ]; then
    cp -f "${stage}/BACKEND_INFO.json" "${FINAL_PREFIX}/BACKEND_INFO.json"
  fi

  info "Installed ${copied_bins} executable(s) into ${FINAL_BIN_DIR} and .oom scripts into ${FINAL_ARCH_DIR}"
}

install_self_script() {
  local dst="${FINAL_BIN_DIR}/llmoo-installer"
  local self_src=""
  if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
    self_src="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
  elif [ -n "${SELF_SNAPSHOT_FILE:-}" ] && [ -f "${SELF_SNAPSHOT_FILE}" ]; then
    self_src="${SELF_SNAPSHOT_FILE}"
  elif [ -n "${STAGE_BUNDLED_INSTALLER:-}" ] && [ -f "${STAGE_BUNDLED_INSTALLER}" ]; then
    self_src="${STAGE_BUNDLED_INSTALLER}"
  fi
  if [ -n "${self_src}" ] && [ -f "${self_src}" ]; then
    local dst_dir
    dst_dir="$(cd "$(dirname "${dst}")" && pwd)"
    local dst_real="${dst_dir}/$(basename "${dst}")"
    if [ "${self_src}" != "${dst_real}" ]; then
      rm -f "${dst}"
      cp -f "${self_src}" "${dst}"
    fi
    chmod +x "${dst}"
  fi
}

verify_sha256() {
  local file="$1"
  local sums_file="$2"
  local base
  base="$(basename "${file}")"
  local expected
  expected="$(awk -v f="${base}" '$2 == f || $2 == "*"f { print $1; exit }' "${sums_file}" 2>/dev/null || true)"
  [ -n "${expected}" ] || return 0
  local actual=""
  if command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "${file}" | awk '{print $1}')"
  elif command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "${file}" | awk '{print $1}')"
  else
    warn "Neither shasum nor sha256sum found; skipping checksum verification."
    return 0
  fi
  if [ "${actual}" != "${expected}" ]; then
    err "SHA256 mismatch for ${base}: expected ${expected}, got ${actual}"
    exit 1
  fi
  ok "Verified SHA256 checksum for ${base}"
}

download_and_install_release() {
  local downloader=""
  if command -v curl >/dev/null 2>&1; then
    downloader="curl"
  elif command -v wget >/dev/null 2>&1; then
    downloader="wget"
  else
    err "Neither curl nor wget is installed. Pass --source-dir <local_dir> for offline install."
    exit 1
  fi

  local base_url
  if [ "${OPT_VERSION}" = "latest" ]; then
    base_url="https://github.com/${OPT_REPO}/releases/latest/download"
  else
    base_url="https://github.com/${OPT_REPO}/releases/download/${OPT_VERSION}"
  fi

  local tmp_dir
  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/llmoo_install.XXXXXX")"
  TMP_CLEANUP_PATHS+=("${tmp_dir}")

  # Best-effort download SHA256SUMS
  local sums_file="${tmp_dir}/SHA256SUMS"
  if [ "${downloader}" = "curl" ]; then
    curl -fsSL "${base_url}/SHA256SUMS" -o "${sums_file}" 2>/dev/null || rm -f "${sums_file}"
  else
    wget -q "${base_url}/SHA256SUMS" -O "${sums_file}" 2>/dev/null || rm -f "${sums_file}"
  fi

  local chain
  chain="$(backend_fallback_chain "${FINAL_BACKEND}")"
  local downloaded=""
  local chosen_backend=""
  for cand_backend in ${chain}; do
    local tar_name="llmoo-${OS_NAME}-${ARCH_NAME}-${cand_backend}.tar.gz"
    local url="${base_url}/${tar_name}"
    info "Trying release archive: ${url}"
    if [ "${downloader}" = "curl" ]; then
      if curl -fsSL "${url}" -o "${tmp_dir}/${tar_name}"; then
        downloaded="${tmp_dir}/${tar_name}"
        chosen_backend="${cand_backend}"
        break
      fi
    else
      if wget -q "${url}" -O "${tmp_dir}/${tar_name}"; then
        downloaded="${tmp_dir}/${tar_name}"
        chosen_backend="${cand_backend}"
        break
      fi
    fi
    warn "Archive not available for backend '${cand_backend}', trying fallback..."
  done

  if [ -z "${downloaded}" ]; then
    err "Could not download a release tarball for ${OS_NAME}-${ARCH_NAME} (tried: ${chain})."
    err "You can also build locally and run: bash scripts/llmoo-installer.sh --source-dir ."
    exit 1
  fi

  FINAL_BACKEND="${chosen_backend}"
  if [ -f "${sums_file}" ]; then
    verify_sha256 "${downloaded}" "${sums_file}"
  fi

  mkdir -p "${tmp_dir}/extract"
  tar -xzf "${downloaded}" -C "${tmp_dir}/extract"
  local root_stage="${tmp_dir}/extract"
  if [ ! -d "${root_stage}/bin" ] && [ ! -d "${root_stage}/arch" ]; then
    # Handle single top-level directory inside tarball
    local first_sub
    first_sub="$(find "${root_stage}" -mindepth 1 -maxdepth 1 -type d | head -n 1 || true)"
    if [ -n "${first_sub}" ]; then
      root_stage="${first_sub}"
    fi
  fi
  install_from_extracted_dir "${root_stage}"
}

install_from_local_build() {
  local build_dir
  build_dir="$(expand_path "${OPT_LOCAL_BUILD}")"
  if [ ! -d "${build_dir}" ]; then
    err "--local-build directory does not exist: ${build_dir}"
    exit 1
  fi
  build_dir="$(cd "${build_dir}" && pwd)"

  mkdir -p "${FINAL_PREFIX}" "${FINAL_PREFIX}/lib" "${FINAL_BIN_DIR}" "${FINAL_BIN_DIR}/plugins" "${FINAL_ARCH_DIR}" "${FINAL_MODELS_DIR}"

  local copied_bins=0
  local b
  for b in llmoo llmoo_server oom-lsp bench_llmoo llmoo_shared_prefix llmoo_shared_prefix_server llmoo_edit_client verify_qwen train_mnist; do
    if [ -f "${build_dir}/${b}" ]; then
      rm -f "${FINAL_BIN_DIR}/${b}"
      cp -f "${build_dir}/${b}" "${FINAL_BIN_DIR}/${b}"
      chmod +x "${FINAL_BIN_DIR}/${b}"
      copied_bins=$((copied_bins + 1))
    fi
  done

  if [ "${copied_bins}" -eq 0 ]; then
    err "No built llmoo executables found in --local-build '${build_dir}' (expected llmoo / llmoo_server)."
    exit 1
  fi

  # Copy dynamic backend plugins (libllmoo_backend_*.so / .dylib) into BOTH <prefix>/lib and <bin_dir>/plugins
  # so binaries find plugins automatically via <exe_dir>/plugins even without sourcing env.sh!
  local copied_plugins=0
  local p
  for p in "${build_dir}"/libllmoo_backend_*.so "${build_dir}"/libllmoo_backend_*.dylib; do
    [ -f "${p}" ] || continue
    local base
    base="$(basename "${p}")"
    rm -f "${FINAL_PREFIX}/lib/${base}" "${FINAL_BIN_DIR}/plugins/${base}"
    cp -fL "${p}" "${FINAL_PREFIX}/lib/${base}"
    cp -fL "${p}" "${FINAL_BIN_DIR}/plugins/${base}"
    chmod 0755 "${FINAL_PREFIX}/lib/${base}" "${FINAL_BIN_DIR}/plugins/${base}"
    copied_plugins=$((copied_plugins + 1))
  done

  # Optional runtime companion libs (libmlx, libwgpu_native, mlx.metallib)
  for p in "${build_dir}"/libmlx*.so "${build_dir}"/libmlx*.dylib \
           "${build_dir}"/libwgpu_native*.so "${build_dir}"/libwgpu_native*.dylib; do
    [ -f "${p}" ] || continue
    cp -fL "${p}" "${FINAL_PREFIX}/lib/$(basename "${p}")"
  done
  for mlib in "${build_dir}/mlx.metallib" "${build_dir}/third_party/mlx/mlx/backend/metal/kernels/mlx.metallib" "${build_dir}/lib/mlx.metallib"; do
    if [ -f "${mlib}" ]; then
      rm -f "${FINAL_PREFIX}/lib/mlx.metallib" "${FINAL_BIN_DIR}/mlx.metallib"
      cp -fL "${mlib}" "${FINAL_PREFIX}/lib/mlx.metallib"
      cp -fL "${mlib}" "${FINAL_BIN_DIR}/mlx.metallib"
      break
    fi
  done

  # Locate arch/*.oom from build_dir, parent repo dir, script parent dir, or CWD
  local arch_src=""
  local script_repo_dir=""
  if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
    script_repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  fi
  local cand_arch
  for cand_arch in "${build_dir}/arch" "$(dirname "${build_dir}")/arch" "${script_repo_dir}/arch" "./arch"; do
    if [ -n "${cand_arch}" ] && [ -d "${cand_arch}" ]; then
      arch_src="${cand_arch}"
      break
    fi
  done

  local copied_arch=0
  if [ -n "${arch_src}" ]; then
    local f
    for f in "${arch_src}"/*.oom; do
      [ -f "${f}" ] || continue
      cp -f "${f}" "${FINAL_ARCH_DIR}/$(basename "${f}")"
      chmod +x "${FINAL_ARCH_DIR}/$(basename "${f}")"
      copied_arch=$((copied_arch + 1))
    done
    if [ -d "${arch_src}/blocks" ]; then
      mkdir -p "${FINAL_ARCH_DIR}/blocks"
      for f in "${arch_src}/blocks"/*.oom; do
        [ -f "${f}" ] || continue
        cp -f "${f}" "${FINAL_ARCH_DIR}/blocks/$(basename "${f}")"
      done
    fi
  else
    warn "Could not locate arch/*.oom relative to '${build_dir}'; skipping .oom install."
  fi

  printf '%s\n' "${FINAL_VERSION}" > "${FINAL_PREFIX}/VERSION"
  ok "Installed from local build '${build_dir}': ${copied_bins} binary(ies), ${copied_plugins} backend plugin(s), ${copied_arch} .oom arch file(s)"
}

install_from_source_dir() {
  local src_dir
  src_dir="$(expand_path "${OPT_SOURCE_DIR}")"
  if [ ! -d "${src_dir}" ]; then
    err "--source-dir does not exist: ${src_dir}"
    exit 1
  fi

  # Check for pre-packaged tarball inside src_dir or src_dir/dist/releases
  local chain
  chain="$(backend_fallback_chain "${FINAL_BACKEND}")"
  for cand_backend in ${chain}; do
    local tar_name="llmoo-${OS_NAME}-${ARCH_NAME}-${cand_backend}.tar.gz"
    for search_dir in "${src_dir}" "${src_dir}/dist/releases"; do
      if [ -f "${search_dir}/${tar_name}" ]; then
        info "Installing from local tarball: ${search_dir}/${tar_name}"
        FINAL_BACKEND="${cand_backend}"
        local tmp_dir
        tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/llmoo_local_tar.XXXXXX")"
        if [ -f "${search_dir}/SHA256SUMS" ]; then
          verify_sha256 "${search_dir}/${tar_name}" "${search_dir}/SHA256SUMS"
        fi
        tar -xzf "${search_dir}/${tar_name}" -C "${tmp_dir}"
        local root_stage="${tmp_dir}"
        if [ ! -d "${root_stage}/bin" ] && [ ! -d "${root_stage}/arch" ]; then
          local first_sub
          first_sub="$(find "${root_stage}" -mindepth 1 -maxdepth 1 -type d | head -n 1 || true)"
          [ -n "${first_sub}" ] && root_stage="${first_sub}"
        fi
        install_from_extracted_dir "${root_stage}"
        rm -rf "${tmp_dir}"
        return 0
      fi
    done
  done

  info "Installing from local directory: ${src_dir}"
  install_from_extracted_dir "${src_dir}"
}

# ==============================================================================
# Main Flow
# ==============================================================================
load_existing_config

if [ "${OPT_ACTION}" = "status" ]; then
  if [ "${PREV_FOUND}" -eq 1 ]; then
    printf '%sllmoo installation status:%s\n' "${C_BOLD}" "${C_RESET}"
    printf '  Config     : %s\n' "${CONFIG_FILE}"
    printf '  Prefix     : %s\n' "${PREV_PREFIX}"
    printf '  Bin Dir    : %s\n' "${PREV_BIN_DIR}"
    printf '  LLMOO_ARCH : %s\n' "${PREV_ARCH_DIR}"
    printf '  LLMOO_MODELS: %s\n' "${PREV_MODELS_DIR}"
    printf '  Backend    : %s\n' "${PREV_BACKEND}"
    printf '  Version    : %s\n' "${PREV_VERSION}"
    printf '  Shell RC   : %s\n' "${PREV_SHELL_RC}"
    exit 0
  else
    info "llmoo is not currently installed (no ${CONFIG_FILE})."
    exit 1
  fi
fi

# Handle Uninstall
if [ "${OPT_ACTION}" = "uninstall" ]; then
  if [ "${PREV_FOUND}" -eq 0 ] && [ -z "${OPT_PREFIX}" ]; then
    warn "No previous llmoo installation found at ${CONFIG_FILE}."
    exit 0
  fi
  u_prefix="${OPT_PREFIX:-${PREV_PREFIX:-${HOME}/.llmoo}}"
  u_prefix="$(expand_path "${u_prefix}")"
  u_bin="${OPT_BIN_DIR:-${PREV_BIN_DIR:-${u_prefix}/bin}}"
  u_bin="$(expand_path "${u_bin}")"
  u_arch="${OPT_ARCH_DIR:-${PREV_ARCH_DIR:-${u_prefix}/arch}}"
  u_arch="$(expand_path "${u_arch}")"
  u_models="${OPT_MODELS_DIR:-${PREV_MODELS_DIR:-${u_prefix}/models}}"
  u_models="$(expand_path "${u_models}")"
  u_rc="${OPT_SHELL_RC:-${PREV_SHELL_RC:-auto}}"
  [ "${u_rc}" = "auto" ] && u_rc="$(detect_default_shell_rc)"

  if is_interactive; then
    printf 'Uninstall llmoo from %s (models/ at %s will be PRESERVED)? [y/N]: ' "${u_prefix}" "${u_models}"
    IFS= read -r confirm || true
    case "${confirm}" in
      y|Y|yes|YES) ;;
      *) info "Uninstall cancelled."; exit 0 ;;
    esac
  fi

  clean_managed_install "${u_prefix}" "${u_bin}" "${u_arch}" "${u_models}" "${u_rc}" 1
  rm -f "${CONFIG_FILE}"
  rmdir "${CONFIG_DIR}" 2>/dev/null || true
  ok "llmoo uninstalled cleanly. Your models directory was NOT deleted."
  exit 0
fi

# Previous installation menu / decision
ACTION="${OPT_ACTION:-}"
if [ "${PREV_FOUND}" -eq 1 ] && [ -z "${ACTION}" ]; then
  printf '\n%sExisting llmoo installation detected:%s\n' "${C_BOLD}" "${C_RESET}"
  printf '  Prefix       : %s\n' "${PREV_PREFIX}"
  printf '  Bin Dir      : %s\n' "${PREV_BIN_DIR}"
  printf '  LLMOO_ARCH   : %s\n' "${PREV_ARCH_DIR}"
  printf '  LLMOO_MODELS : %s\n' "${PREV_MODELS_DIR}"
  printf '  Backend      : %s\n\n' "${PREV_BACKEND}"

  if is_interactive; then
    printf 'Choose an action:\n'
    printf '  [1] Update in-place\n'
    printf '  [2] Clean old install & install to new directory (preserves ALL models/)\n'
    printf '  [3] Uninstall (preserves ALL models/)\n'
    printf '  [4] Cancel\n'
    choice="$(prompt_default "Select [1-4]" "1")"
    case "${choice}" in
      1) ACTION="update" ;;
      2) ACTION="reinstall" ;;
      3)
        clean_managed_install "${PREV_PREFIX}" "${PREV_BIN_DIR}" "${PREV_ARCH_DIR}" "${PREV_MODELS_DIR}" "${PREV_SHELL_RC}" 1
        rm -f "${CONFIG_FILE}"
        ok "llmoo uninstalled cleanly. Models preserved at ${PREV_MODELS_DIR}"
        exit 0
        ;;
      *) info "Cancelled."; exit 0 ;;
    esac
  else
    # Non-interactive with existing install: if new prefix specified and differs -> reinstall, else update
    if [ -n "${OPT_PREFIX}" ] && [ "$(expand_path "${OPT_PREFIX}")" != "${PREV_PREFIX}" ]; then
      ACTION="reinstall"
    else
      ACTION="update"
    fi
  fi
fi
[ -z "${ACTION}" ] && ACTION="install"

# Resolve options (flag > interactive prompt > sensible default)
DETECTED_BACKEND="$(detect_optimal_backend)"

if [ "${ACTION}" = "update" ] && [ "${PREV_FOUND}" -eq 1 ]; then
  DEF_PREFIX="${PREV_PREFIX:-${HOME}/.llmoo}"
  DEF_BACKEND="${PREV_BACKEND:-${DETECTED_BACKEND}}"
else
  DEF_PREFIX="${HOME}/.llmoo"
  DEF_BACKEND="${DETECTED_BACKEND}"
fi

if [ -n "${OPT_PREFIX}" ]; then
  FINAL_PREFIX="$(expand_path "${OPT_PREFIX}")"
else
  FINAL_PREFIX="$(expand_path "$(prompt_default "Install prefix directory" "${DEF_PREFIX}")")"
fi

if [ "${ACTION}" = "update" ] && [ "${PREV_FOUND}" -eq 1 ] && [ "${FINAL_PREFIX}" = "${PREV_PREFIX}" ]; then
  DEF_BIN="${PREV_BIN_DIR:-${FINAL_PREFIX}/bin}"
  DEF_ARCH="${PREV_ARCH_DIR:-${FINAL_PREFIX}/arch}"
  DEF_MODELS="${PREV_MODELS_DIR:-${FINAL_PREFIX}/models}"
else
  DEF_BIN="${FINAL_PREFIX}/bin"
  DEF_ARCH="${FINAL_PREFIX}/arch"
  DEF_MODELS="${FINAL_PREFIX}/models"
fi

if [ -n "${OPT_BIN_DIR}" ]; then
  FINAL_BIN_DIR="$(expand_path "${OPT_BIN_DIR}")"
else
  FINAL_BIN_DIR="$(expand_path "$(prompt_default "Executables bin directory" "${DEF_BIN}")")"
fi

if [ -n "${OPT_ARCH_DIR}" ]; then
  FINAL_ARCH_DIR="$(expand_path "${OPT_ARCH_DIR}")"
else
  FINAL_ARCH_DIR="$(expand_path "$(prompt_default "Custom .oom arch directory (LLMOO_ARCH)" "${DEF_ARCH}")")"
fi

if [ -n "${OPT_MODELS_DIR}" ]; then
  FINAL_MODELS_DIR="$(expand_path "${OPT_MODELS_DIR}")"
else
  FINAL_MODELS_DIR="$(expand_path "$(prompt_default "Models directory (LLMOO_MODELS)" "${DEF_MODELS}")")"
fi

if [ -n "${OPT_BACKEND}" ]; then
  validate_backend "${OPT_BACKEND}"
  FINAL_BACKEND="${OPT_BACKEND}"
else
  info "Detected hardware: ${OS_NAME}/${ARCH_NAME} -> optimal backend '${DETECTED_BACKEND}'"
  FINAL_BACKEND="$(prompt_default "Compute backend (auto/mlx/cuda/rocm/tpu/wgpu/cpu)" "${DEF_BACKEND}")"
  validate_backend "${FINAL_BACKEND}"
fi
[ "${FINAL_BACKEND}" = "auto" ] && FINAL_BACKEND="${DETECTED_BACKEND}"

DEF_RC="$(detect_default_shell_rc)"
if [ -n "${OPT_SHELL_RC}" ]; then
  FINAL_SHELL_RC="${OPT_SHELL_RC}"
else
  FINAL_SHELL_RC="$(prompt_default "Shell rc file to register PATH & LLMOO_ARCH ('none' to skip)" "${DEF_RC}")"
fi
[ "${FINAL_SHELL_RC}" = "auto" ] && FINAL_SHELL_RC="${DEF_RC}"
[ "${FINAL_SHELL_RC}" != "none" ] && FINAL_SHELL_RC="$(expand_path "${FINAL_SHELL_RC}")"

FINAL_VERSION="${OPT_VERSION}"
[ "${FINAL_VERSION}" = "latest" ] && FINAL_VERSION="${INSTALLER_VERSION}"

# Clean previous install if reinstalling to a new directory (preserving ALL models!)
if [ "${ACTION}" = "reinstall" ] && [ "${PREV_FOUND}" -eq 1 ]; then
  clean_managed_install "${PREV_PREFIX}" "${PREV_BIN_DIR}" "${PREV_ARCH_DIR}" "${PREV_MODELS_DIR}" "${PREV_SHELL_RC}" 1
fi

info "Installing llmoo (${OS_NAME}/${ARCH_NAME}, backend=${FINAL_BACKEND})..."
info "  Prefix       : ${FINAL_PREFIX}"
info "  Bin Dir      : ${FINAL_BIN_DIR}"
info "  LLMOO_ARCH   : ${FINAL_ARCH_DIR}"
info "  LLMOO_MODELS : ${FINAL_MODELS_DIR}"

if [ -n "${OPT_LOCAL_BUILD}" ]; then
  install_from_local_build
elif [ -n "${OPT_SOURCE_DIR}" ]; then
  install_from_source_dir
else
  download_and_install_release
fi

install_self_script
write_env_sh "${FINAL_PREFIX}" "${FINAL_BIN_DIR}" "${FINAL_ARCH_DIR}" "${FINAL_MODELS_DIR}"
if [ "${FINAL_SHELL_RC}" != "none" ]; then
  register_rc_block "${FINAL_SHELL_RC}" "${FINAL_PREFIX}/env.sh"
fi
save_install_config

ok "Installation complete!"
printf '\n  Env script   : %s/env.sh\n' "${FINAL_PREFIX}"
printf '  Installer    : %s/llmoo-installer (available on PATH)\n' "${FINAL_BIN_DIR}"
if [ "${FINAL_SHELL_RC}" != "none" ]; then
  printf '  Shell RC     : %s\n' "${FINAL_SHELL_RC}"
  printf '\nRun `source %s` (or open a new terminal), then try:\n' "${FINAL_SHELL_RC}"
else
  printf '\nRun `source %s/env.sh`, then try:\n' "${FINAL_PREFIX}"
fi
printf '  llmoo --help\n'
printf '  llmoo server           # Start multi-model daemon + HTML dashboard at http://127.0.0.1:8080/\n'
printf '  llmoo-installer --help # Update, reconfigure, or uninstall anytime\n'
