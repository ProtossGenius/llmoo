#!/usr/bin/env bash
set -euo pipefail

# 受限沙箱启动脚本（使用 bubblewrap）：
# - 全盘 / 只读挂载，仅 $SANDBOX_DIR 可读写删除；
# - 开启 --auto-exec，所有 <@@EXEC> 在沙箱内自动执行，仅 <@@SELECT> 触发终端交互。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SANDBOX_DIR="${1:-${REPO_ROOT}/sandbox_cmod_bootstrap}"
MODEL_PATH="${2:-${REPO_ROOT}/models/gemma-4-E2B-it-Q8_0.gguf}"
CLIENT_BIN="${3:-${REPO_ROOT}/build_cuda/llmoo_edit_client}"

if ! command -v bwrap >/dev/null 2>&1; then
  echo "[ERROR] 未检测到 bubblewrap (bwrap)，请先安装：sudo apt-get install -y bubblewrap" >&2
  exit 1
fi

if [[ ! -x "$CLIENT_BIN" ]]; then
  if [[ -x "${REPO_ROOT}/build/llmoo_edit_client" ]]; then
    CLIENT_BIN="${REPO_ROOT}/build/llmoo_edit_client"
  else
    echo "[ERROR] 找不到可执行文件: $CLIENT_BIN（请先编译 build_cuda 或 build）" >&2
    exit 1
  fi
fi

mkdir -p "$SANDBOX_DIR"
SANDBOX_DIR="$(cd "$SANDBOX_DIR" && pwd)"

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
请先用 <@@TASK> 拆分任务树并逐步推进。
EOF

echo "[Sandbox] Root(RO): /"
echo "[Sandbox] Writable: ${SANDBOX_DIR}"
echo "[Sandbox] Client  : ${CLIENT_BIN}"
echo "[Sandbox] Model   : ${MODEL_PATH}"

exec bwrap \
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
  "$CLIENT_BIN" \
    --model "$MODEL_PATH" \
    --workspace "$SANDBOX_DIR" \
    --max-ctx 8192 \
    --max-new 1024 \
    --auto-exec \
    --task "$BOOTSTRAP_TASK"
