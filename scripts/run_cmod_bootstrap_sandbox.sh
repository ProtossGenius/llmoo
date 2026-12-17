#!/usr/bin/env bash
set -euo pipefail

# 跨平台受限沙箱启动脚本：
# - macOS (Darwin): 使用原生 Seatbelt (sandbox-exec) 只读隔离全盘，仅放行 $SANDBOX_DIR 与临时编译目录，默认 MLX + Qwen4 + ARM64 自举；
# - Linux         : 使用 bubblewrap (bwrap) 只读隔离全盘，仅放行 $SANDBOX_DIR，默认 CUDA + Gemma4 + x86_64 自举；
# - 开启 --auto-exec + --max-turns 0 + --verify-cmd 验收门禁：自举未通过绝不退出；
# - 实时输出每轮 [Speed] 与结束 [Session Summary]，同时落盘到 $SANDBOX_DIR/session.log。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

USE_SANDBOX=1
FAST_FILL="${FAST_FILL:-1}"
if [[ "$OS_NAME" == "Darwin" ]]; then
  USE_MTP="${USE_MTP:-1}"
else
  USE_MTP="${USE_MTP:-0}"
fi
MTP_DRAFTS="${MTP_DRAFTS:-0}"
if [[ "${NO_SANDBOX:-0}" == "1" || "${NO_BWRAP:-0}" == "1" ]]; then
  USE_SANDBOX=0
fi
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-sandbox|--no-bwrap)
      USE_SANDBOX=0
      shift
      ;;
    --no-fast-fill)
      FAST_FILL=0
      shift
      ;;
    --mtp)
      USE_MTP=1
      shift
      ;;
    --no-mtp)
      USE_MTP=0
      shift
      ;;
    --drafts)
      MTP_DRAFTS="$2"
      shift 2
      ;;
    *)
      break
      ;;
  esac
done

SANDBOX_DIR="${1:-${REPO_ROOT}/sandbox_cmod_bootstrap}"

if [[ "$OS_NAME" == "Darwin" ]]; then
  DEFAULT_MODEL="${HOME}/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp"
  if [[ ! -d "$DEFAULT_MODEL" ]]; then
    DEFAULT_MODEL="${REPO_ROOT}/models/qwen2.5-0.5b-instruct-q8_0.gguf"
  fi
  DEFAULT_CLIENT="${REPO_ROOT}/build_mlx/llmoo_edit_client"
  MAX_CTX="${MAX_CTX:-262144}"
  MAX_NEW="${MAX_NEW:-16384}"
  PREFILL_CHUNK="${PREFILL_CHUNK:-0}"
  export LLMOO_PLE_SSD_OFFLOAD="${LLMOO_PLE_SSD_OFFLOAD:-0}"
else
  DEFAULT_MODEL="${REPO_ROOT}/models/gemma-4-E2B-it-Q8_0.gguf"
  DEFAULT_CLIENT="${REPO_ROOT}/build_cuda/llmoo_edit_client"
  MAX_CTX="${MAX_CTX:-4096}"
  MAX_NEW="${MAX_NEW:-1024}"
  PREFILL_CHUNK="${PREFILL_CHUNK:-256}"
fi

MODEL_PATH="${2:-${DEFAULT_MODEL}}"
CLIENT_BIN="${3:-${DEFAULT_CLIENT}}"
TEMP="${TEMP:-0.6}"
TOP_P="${TOP_P:-0.9}"
REP_PENALTY="${REP_PENALTY:-1.15}"

if [[ ! -x "$CLIENT_BIN" ]]; then
  if [[ -x "${REPO_ROOT}/build/llmoo_edit_client" ]]; then
    CLIENT_BIN="${REPO_ROOT}/build/llmoo_edit_client"
  else
    echo "[ERROR] 找不到可执行文件: $CLIENT_BIN（请先编译对应后端预设）" >&2
    exit 1
  fi
fi

mkdir -p "$SANDBOX_DIR"
SANDBOX_DIR="$(cd "$SANDBOX_DIR" && pwd)"
LOG_FILE="${SANDBOX_DIR}/session.log"

if [[ "$OS_NAME" == "Darwin" ]]; then
  read -r -d '' BOOTSTRAP_TASK << 'EOF' || true
在当前工作区内开发一门最小可自举的定制类 C 语言（C-Mod / .cm）macOS Apple Silicon (arm64 / AArch64 Mach-O) 编译器并完成自举验证：
1. 语言最小规格（不支持宏/预处理器、浮点数、switch/do-while/goto/enum/union/typedef/三目/可变参数）：
   - 类型：int(64位), char, void, 指针 T*, 一维定长数组 T[N], struct Name { ... }; 外部声明 extern func ...;
   - 函数与多返回值：func name(params...) (returns...) { ... }；0/1 返回值遵循 ARM64 macOS ABI（前8参数 x0..x7，返回值 x0，外部符号带前导下划线如 _main/_malloc/_fopen/_fwrite/_exit）；>=2 返回值采用调用者预留 N*8 字节栈槽隐藏指针 (x8 或 x0)。
   - defer { ... }：词法作用域退出、break/continue、return 时静态内联按 LIFO 展开（return 先求值并写回返回值再执行 defer）。
2. 两步单文件开发（文件内用 `// === SECTION: <name> ===` 分区以便按行读取与 <@@DROP>）：
   - Stage 0：单文件 compiler.cpp，用 clang++ -O2 compiler.cpp -o stage0 编译。
   - Stage 1：用 C-Mod 编写单文件 compiler.cm，执行 ./stage0 compiler.cm -o stage1.s && clang stage1.s -o stage1。
   - Stage 2 -> Stage 3 自举验收：./stage1 compiler.cm -o stage2.s && clang stage2.s -o stage2 && ./stage2 compiler.cm -o stage3.s && diff -u stage2.s stage3.s 无差异。
请不要浪费篇幅拆分过多 <@@TASK>（直接动手写代码即可，禁止使用 <@@SELECT>）：
- 第 1 步直接用 <@@CREATE> 创建 compiler.cpp，并用 <@@EXEC> 执行 clang++ -O2 compiler.cpp -o stage0 验证编译；
- 第 2 步直接用 <@@CREATE> 创建 compiler.cm，并逐步用 <@@REPLACE> + <@@EXEC> 跑通 stage0 -> stage1 -> stage2 -> stage3 且 diff -u stage2.s stage3.s 无差异。
EOF
  VERIFY_CMD='test -f compiler.cpp && test -f compiler.cm && clang++ -O2 compiler.cpp -o stage0 && ./stage0 compiler.cm -o stage1.s && clang stage1.s -o stage1 && ./stage1 compiler.cm -o stage2.s && clang stage2.s -o stage2 && ./stage2 compiler.cm -o stage3.s && test -s stage2.s && diff -u stage2.s stage3.s'
else
  read -r -d '' BOOTSTRAP_TASK << 'EOF' || true
在当前工作区内开发一门最小可自举的定制类 C 语言（C-Mod / .cm）Linux x86_64 编译器并完成自举验证：
1. 语言最小规格（不支持宏/预处理器、浮点数、switch/do-while/goto/enum/union/typedef/三目/可变参数）：
   - 类型：int(64位), char, void, 指针 T*, 一维定长数组 T[N], struct Name { ... }; 外部声明 extern func ...;
   - 函数与多返回值：func name(params...) (returns...) { ... }；0/1 返回值遵循 System V AMD64 ABI (rax) 以直连 libc；>=2 返回值统一采用调用者预留 N*8 字节栈槽隐藏指针 (rdi)。
   - defer { ... }：词法作用域退出、break/continue、return 时静态内联按 LIFO 展开（return 先求值并写回返回值再执行 defer）。
2. 两步单文件开发（文件内用 `// === SECTION: <name> ===` 分区以便按行读取与 <@@DROP>）：
   - Stage 0：单文件 compiler.cpp，用 g++ -O2 compiler.cpp -o stage0 编译。
   - Stage 1：用 C-Mod 编写单文件 compiler.cm，执行 ./stage0 compiler.cm -o stage1.s && gcc -no-pie stage1.s -o stage1。
   - Stage 2 -> Stage 3 自举验收：./stage1 compiler.cm -o stage2.s && gcc -no-pie stage2.s -o stage2 && ./stage2 compiler.cm -o stage3.s && diff -u stage2.s stage3.s 无差异。
请不要浪费篇幅拆分过多 <@@TASK>（直接动手写代码即可，禁止使用 <@@SELECT>）：
- 第 1 步直接用 <@@CREATE> 创建 compiler.cpp，并用 <@@EXEC> 执行 g++ -O2 compiler.cpp -o stage0 验证编译；
- 第 2 步直接用 <@@CREATE> 创建 compiler.cm，并逐步用 <@@REPLACE> + <@@EXEC> 跑通 stage0 -> stage1 -> stage2 -> stage3 且 diff -u stage2.s stage3.s 无差异。
EOF
  VERIFY_CMD='test -f compiler.cpp && test -f compiler.cm && g++ -O2 compiler.cpp -o stage0 && ./stage0 compiler.cm -o stage1.s && gcc -no-pie stage1.s -o stage1 && ./stage1 compiler.cm -o stage2.s && gcc -no-pie stage2.s -o stage2 && ./stage2 compiler.cm -o stage3.s && test -s stage2.s && diff -u stage2.s stage3.s'
fi

CLIENT_ARGS=(
  --model "$MODEL_PATH"
  --workspace "$SANDBOX_DIR"
  --max-ctx "$MAX_CTX"
  --max-new "$MAX_NEW"
  --prefill-chunk "$PREFILL_CHUNK"
  --temp "$TEMP"
  --top-p "$TOP_P"
  --rep-penalty "$REP_PENALTY"
  --max-turns 0
  --auto-exec
  --verify-cmd "$VERIFY_CMD"
  --task "$BOOTSTRAP_TASK"
)
if [[ "$FAST_FILL" == "0" ]]; then
  CLIENT_ARGS+=(--no-ff --no-spec)
fi
if [[ "$USE_MTP" == "1" ]]; then
  CLIENT_ARGS+=(--mtp --drafts "$MTP_DRAFTS")
fi

if [[ "$USE_SANDBOX" == "1" && "$OS_NAME" == "Darwin" ]]; then
  if ! command -v sandbox-exec >/dev/null 2>&1; then
    echo "[ERROR] 未检测到 macOS sandbox-exec，可用 --no-sandbox 运行。" >&2
    exit 1
  fi
  SB_PROFILE="/tmp/llmoo_cmod_sandbox_$$.sb"
  trap 'rm -f "$SB_PROFILE"' EXIT
  cat > "$SB_PROFILE" << SB_EOF
(version 1)
(allow default)
(deny file-write*)
(allow file-write*
  (subpath "${SANDBOX_DIR}")
  (subpath "/private/tmp")
  (subpath "/tmp")
  (subpath "/private/var/folders")
  (subpath "/dev"))
SB_EOF

  echo "[Sandbox] Mode    : macOS sandbox-exec (Root RO, Writable: ${SANDBOX_DIR}, Arch: ${ARCH_NAME})"
  echo "[Sandbox] Files   : ${SANDBOX_DIR}/compiler.cpp & compiler.cm"
  echo "[Sandbox] Log     : ${LOG_FILE}"
  echo "[Sandbox] Client  : ${CLIENT_BIN}"
  echo "[Sandbox] Model   : ${MODEL_PATH} (max_ctx=${MAX_CTX}, max_new=${MAX_NEW}, fast_fill=${FAST_FILL}, mtp=${USE_MTP}, drafts=${MTP_DRAFTS}, PLE_SSD_OFFLOAD=${LLMOO_PLE_SSD_OFFLOAD})"
  echo "[Sandbox] Gate    : 自举未通过（stage2.s == stage3.s）前不会停止"

  (cd "$SANDBOX_DIR" && sandbox-exec -f "$SB_PROFILE" "$CLIENT_BIN" "${CLIENT_ARGS[@]}") 2>&1 | tee -a "$LOG_FILE"
elif [[ "$USE_SANDBOX" == "1" ]]; then
  if ! command -v bwrap >/dev/null 2>&1; then
    echo "[ERROR] 未检测到 bubblewrap (bwrap)，请先安装：sudo apt-get install -y bubblewrap" >&2
    echo "        或临时使用 --no-sandbox 运行（仅启用 llmoo_edit_client 内置目录隔离）。" >&2
    exit 1
  fi
  if ! bwrap --ro-bind / / true >/dev/null 2>&1; then
    echo "[ERROR] bwrap 启动失败（Ubuntu 24.04 AppArmor 默认限制非特权 user namespace）。" >&2
    echo "" >&2
    echo "请先执行以下一次性命令为 /usr/bin/bwrap 添加 AppArmor 放行配置：" >&2
    cat >&2 << 'APPARMOR_EOF'
sudo tee /etc/apparmor.d/bwrap << 'EOF'
abi <abi/4.0>,
include <tunables/global>

profile bwrap /usr/bin/bwrap flags=(unconfined) {
  userns,
  include if exists <local/bwrap>
}
EOF
sudo systemctl reload apparmor
APPARMOR_EOF
    echo "" >&2
    echo "或者如暂不修改系统 AppArmor，可用 --no-sandbox 直接运行：" >&2
    echo "  $0 --no-sandbox \"$SANDBOX_DIR\" \"$MODEL_PATH\" \"$CLIENT_BIN\"" >&2
    exit 1
  fi

  echo "[Sandbox] Mode    : Linux bwrap (Root RO, Writable: ${SANDBOX_DIR}, Arch: ${ARCH_NAME})"
  echo "[Sandbox] Files   : ${SANDBOX_DIR}/compiler.cpp & compiler.cm"
  echo "[Sandbox] Log     : ${LOG_FILE}"
  echo "[Sandbox] Client  : ${CLIENT_BIN}"
  echo "[Sandbox] Model   : ${MODEL_PATH} (max_ctx=${MAX_CTX}, max_new=${MAX_NEW})"
  echo "[Sandbox] Gate    : 自举未通过（stage2.s == stage3.s）前不会停止"

  bwrap \
    --ro-bind / / \
    --dev /dev \
    --dev-bind-try /dev/nvidia0 /dev/nvidia0 \
    --dev-bind-try /dev/nvidiactl /dev/nvidiactl \
    --dev-bind-try /dev/nvidia-uvm /dev/nvidia-uvm \
    --dev-bind-try /dev/nvidia-uvm-tools /dev/nvidia-uvm-tools \
    --dev-bind-try /dev/dri /dev/dri \
    --proc /proc \
    --tmpfs /tmp \
    --bind "$SANDBOX_DIR" "$SANDBOX_DIR" \
    --chdir "$SANDBOX_DIR" \
    --unshare-pid \
    --die-with-parent \
    "$CLIENT_BIN" "${CLIENT_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
else
  echo "[Sandbox] Mode    : direct (--no-sandbox, Workspace: ${SANDBOX_DIR}, Arch: ${ARCH_NAME})"
  echo "[Sandbox] Files   : ${SANDBOX_DIR}/compiler.cpp & compiler.cm"
  echo "[Sandbox] Log     : ${LOG_FILE}"
  echo "[Sandbox] Client  : ${CLIENT_BIN}"
  echo "[Sandbox] Model   : ${MODEL_PATH} (max_ctx=${MAX_CTX}, max_new=${MAX_NEW})"
  echo "[Sandbox] Gate    : 自举未通过（stage2.s == stage3.s）前不会停止"

  (cd "$SANDBOX_DIR" && "$CLIENT_BIN" "${CLIENT_ARGS[@]}") 2>&1 | tee -a "$LOG_FILE"
fi
