#!/usr/bin/env bash
set -euo pipefail

# 独立手动脚本：使用 Codex CLI 对接本地 llmoo_server 或 omlx，
# 只要进程不出现致命错误就持续循环推进，直到 C-Mod 自举验收通过（stage2.s == stage3.s）。
#
# 用法示例：
#   ./scripts/run_codex_cmod_bootstrap.sh --backend llmoo --mtp
#   ./scripts/run_codex_cmod_bootstrap.sh --backend llmoo --no-mtp
#   ./scripts/run_codex_cmod_bootstrap.sh --backend omlx

BACKEND="llmoo"
USE_MTP=1
DRAFTS=0
PORT=0
MAX_CTX="${MAX_CTX:-262144}"
MODEL_PATH="${MODEL_PATH:-${HOME}/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp}"
MODEL_ID="${MODEL_ID:-Qwen4-35B-A3B-oQ8e-mtp}"
WORKSPACE="${WORKSPACE:-}"
MAX_ROUNDS="${MAX_ROUNDS:-0}"   # 0 = 不限制，只要不报错就一直跑到成功为止

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      BACKEND="$2"; shift 2 ;;
    --mtp)
      USE_MTP=1; shift ;;
    --no-mtp)
      USE_MTP=0; shift ;;
    --drafts)
      DRAFTS="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --ctx)
      MAX_CTX="$2"; shift 2 ;;
    --model)
      MODEL_PATH="$2"; shift 2 ;;
    --model-id)
      MODEL_ID="$2"; shift 2 ;;
    --workspace)
      WORKSPACE="$2"; shift 2 ;;
    --max-rounds)
      MAX_ROUNDS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--backend llmoo|omlx] [--mtp|--no-mtp] [--drafts K] [--port P] [--ctx N] [--workspace DIR] [--max-rounds N]"
      exit 0 ;;
    *)
      echo "[ERROR] Unknown option: $1" >&2
      exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CODEX_BIN="$(command -v codex || true)"
if [[ -z "$CODEX_BIN" ]]; then
  echo "[ERROR] 未找到 codex CLI" >&2
  exit 1
fi

if [[ -z "$WORKSPACE" ]]; then
  WORKSPACE="${REPO_ROOT}/sandbox_codex_${BACKEND}_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "$WORKSPACE"
WORKSPACE="$(cd "$WORKSPACE" && pwd)"
LOG_FILE="${WORKSPACE}/codex_bootstrap.log"
SRV_LOG="${WORKSPACE}/server.log"

if [[ "$PORT" -eq 0 ]]; then
  if [[ "$BACKEND" == "omlx" ]]; then PORT=4396; else PORT=18080; fi
fi

SRV_PID=""
OMLX_BAK=""
cleanup() {
  if [[ -n "$SRV_PID" ]]; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  if [[ -n "$OMLX_BAK" && -f "$OMLX_BAK" ]]; then
    cp "$OMLX_BAK" "${HOME}/.omlx/settings.json" 2>/dev/null || true
    rm -f "$OMLX_BAK"
  fi
}
trap cleanup EXIT

API_KEY="local-dummy-key"
if [[ "$BACKEND" == "llmoo" ]]; then
  SERVER_BIN="${REPO_ROOT}/build_mlx/llmoo_server"
  if [[ ! -x "$SERVER_BIN" ]]; then
    SERVER_BIN="${REPO_ROOT}/build/llmoo_server"
  fi
  if [[ ! -x "$SERVER_BIN" ]]; then
    echo "[ERROR] 找不到 llmoo_server，请先编译。" >&2
    exit 1
  fi
  export LLMOO_PLE_SSD_OFFLOAD="${LLMOO_PLE_SSD_OFFLOAD:-0}"
  SRV_ARGS=(--model "$MODEL_PATH" --model-name "$MODEL_ID" --host 127.0.0.1 --port "$PORT" -c "$MAX_CTX")
  if [[ "$USE_MTP" -eq 1 ]]; then
    SRV_ARGS+=(--mtp --drafts "$DRAFTS")
  fi
  echo "[Start] llmoo_server (${SERVER_BIN}) port=${PORT} ctx=${MAX_CTX} mtp=${USE_MTP}"
  "$SERVER_BIN" "${SRV_ARGS[@]}" > "$SRV_LOG" 2>&1 &
  SRV_PID=$!
  for _ in $(seq 1 60); do
    if curl -sSf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  if ! curl -sSf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[ERROR] llmoo_server 启动失败，请查看: $SRV_LOG" >&2
    exit 1
  fi
elif [[ "$BACKEND" == "omlx" ]]; then
  OMLX_BIN="$(command -v omlx || echo "${HOME}/.omlx/bin/omlx")"
  if [[ ! -x "$OMLX_BIN" ]]; then
    echo "[ERROR] 找不到 omlx 可执行文件" >&2
    exit 1
  fi
  if [[ -f "${HOME}/.omlx/settings.json" ]]; then
    OMLX_BAK="$(mktemp /tmp/omlx_settings_bak.XXXXXX)"
    cp "${HOME}/.omlx/settings.json" "$OMLX_BAK"
    API_KEY="$(python3 -c '
import json, os
p = os.path.expanduser("~/.omlx/settings.json")
with open(p) as f:
    d = json.load(f)
# 临时将 oMLX 上下文与单次最大输出放开到 256K (262144)，退出时自动还原
d.setdefault("sampling", {})["max_context_window"] = 262144
d["sampling"]["max_tokens"] = 262144
with open(p, "w") as f:
    json.dump(d, f, indent=2, ensure_ascii=False)
a = d.get("auth") or {}
print(a.get("api_key") or a.get("key") or "local-dummy-key")
' 2>/dev/null || echo "local-dummy-key")"
  fi
  echo "[Start] omlx serve port=${PORT} model=${MODEL_ID}"
  "$OMLX_BIN" serve --model-dir "${HOME}/.omlx/models" --host 127.0.0.1 --port "$PORT" --headless > "$SRV_LOG" 2>&1 &
  SRV_PID=$!
  for _ in $(seq 1 40); do
    if curl -sSf -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  if ! curl -sSf -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[ERROR] omlx serve 启动失败，请查看: $SRV_LOG" >&2
    exit 1
  fi
else
  echo "[ERROR] 不支持的 --backend: $BACKEND（仅支持 llmoo | omlx）" >&2
  exit 1
fi

export CODEX_LOCAL_API_KEY="$API_KEY"
BASE_URL="http://127.0.0.1:${PORT}/v1"

if [[ "$(uname -s)" == "Darwin" ]]; then
  VERIFY_CMD='test -f compiler.cpp && test -f compiler.cm && clang++ -O2 compiler.cpp -o stage0 && ./stage0 compiler.cm -o stage1.s && clang stage1.s -o stage1 && ./stage1 compiler.cm -o stage2.s && clang stage2.s -o stage2 && ./stage2 compiler.cm -o stage3.s && test -s stage2.s && diff -u stage2.s stage3.s'
  INITIAL_PROMPT='在当前工作区直接调用 shell 工具创建文件并验证 C-Mod macOS arm64 Mach-O 自举编译器（不要只输出代码块，务必实际执行命令落盘）：
1. 创建 compiler.cpp（用 // === SECTION: <name> === 分区），用 clang++ -O2 compiler.cpp -o stage0 编译；
2. 创建 compiler.cm，执行 ./stage0 compiler.cm -o stage1.s && clang stage1.s -o stage1；
3. 执行 ./stage1 compiler.cm -o stage2.s && clang stage2.s -o stage2 && ./stage2 compiler.cm -o stage3.s && diff -u stage2.s stage3.s 无差异。'
else
  VERIFY_CMD='test -f compiler.cpp && test -f compiler.cm && g++ -O2 compiler.cpp -o stage0 && ./stage0 compiler.cm -o stage1.s && gcc -no-pie stage1.s -o stage1 && ./stage1 compiler.cm -o stage2.s && gcc -no-pie stage2.s -o stage2 && ./stage2 compiler.cm -o stage3.s && test -s stage2.s && diff -u stage2.s stage3.s'
  INITIAL_PROMPT='在当前工作区直接调用 shell 工具创建文件并验证 C-Mod Linux x86_64 自举编译器（不要只输出代码块，务必实际执行命令落盘）：
1. 创建 compiler.cpp（用 // === SECTION: <name> === 分区），用 g++ -O2 compiler.cpp -o stage0 编译；
2. 创建 compiler.cm，执行 ./stage0 compiler.cm -o stage1.s && gcc -no-pie stage1.s -o stage1；
3. 执行 ./stage1 compiler.cm -o stage2.s && gcc -no-pie stage2.s -o stage2 && ./stage2 compiler.cm -o stage3.s && diff -u stage2.s stage3.s 无差异。'
fi

echo "[Codex] Workspace : $WORKSPACE"
echo "[Codex] Backend   : $BACKEND (base_url=${BASE_URL}, model=${MODEL_ID})"
echo "[Codex] Log       : $LOG_FILE"

T_START=$(date +%s)
ROUND=0
PROMPT="$INITIAL_PROMPT"

while true; do
  if [[ "$MAX_ROUNDS" -gt 0 && "$ROUND" -ge "$MAX_ROUNDS" ]]; then
    echo "[Stop] 达到 --max-rounds=${MAX_ROUNDS}，尚未通过验收。" | tee -a "$LOG_FILE"
    exit 2
  fi
  ROUND=$((ROUND + 1))
  echo "" | tee -a "$LOG_FILE"
  echo "==================== CODEX ROUND ${ROUND} ====================" | tee -a "$LOG_FILE"

  RC=0
  (
    cd "$WORKSPACE"
    "$CODEX_BIN" exec \
      -m "$MODEL_ID" \
      -c 'model_provider="local_bench"' \
      -c 'model_providers.local_bench.name="local_bench"' \
      -c "model_providers.local_bench.base_url=\"${BASE_URL}\"" \
      -c 'model_providers.local_bench.env_key="CODEX_LOCAL_API_KEY"' \
      -c 'model_providers.local_bench.wire_api="responses"' \
      --skip-git-repo-check \
      --ephemeral \
      --dangerously-bypass-approvals-and-sandbox \
      "$PROMPT"
  ) 2>&1 | tee -a "$LOG_FILE" || RC=$?

  if [[ "$RC" -ne 0 ]]; then
    echo "[ERROR] Codex 在第 ${ROUND} 轮发生错误退出 (rc=${RC})，停止循环。详见 ${LOG_FILE} 与 ${SRV_LOG}" | tee -a "$LOG_FILE"
    exit "$RC"
  fi

  echo "[Verify] 第 ${ROUND} 轮验收检查..." | tee -a "$LOG_FILE"
  if (cd "$WORKSPACE" && bash -c "$VERIFY_CMD") >> "$LOG_FILE" 2>&1; then
    T_END=$(date +%s)
    echo "[SUCCESS] 自举验收通过！backend=${BACKEND} mtp=${USE_MTP} rounds=${ROUND} total_wall_sec=$((T_END - T_START))s" | tee -a "$LOG_FILE"
    exit 0
  fi

  PROMPT="上一轮自举验收尚未通过。请立即调用 shell 工具查看当前目录文件与报错（ls -la，运行验收命令定位失败点），精准修改 compiler.cpp 或 compiler.cm 并重新运行验证，不要只回复文字或代码块。"
done
