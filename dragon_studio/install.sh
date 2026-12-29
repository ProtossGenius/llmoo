#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Defaults
INSTALL_DIR="${SCRIPT_DIR}"
PORT="8788"
HOST="0.0.0.0"
LLMOO_BIN=""
MODELS_DIR="${HOME}/models/llmoo_bench"
PRESET_PATH=""
BACKEND=""
RELOAD_ENGINE=""
RELOAD_REASON="install.sh --reload-engine"
BENCHMARK_DELTA=""
MODE="foreground" # foreground | daemon | stop | status | reload

print_help() {
  cat <<'EOF'
Dragon King Studio (《三年之期·歪嘴龙王》llmoo 连续微短剧视听工坊) — Installer & Lifecycle Manager

USAGE:
  ./dragon_studio/install.sh [OPTIONS]

OPTIONS:
  -h, --help                     Show this comprehensive help message and exit.
  -d, --dir <INSTALL_DIR>        Target installation / runtime directory.
                                 Syncs studio code & presets while preserving generated
                                 segments/, audio/, voices/, exports/, and runtime/state.json.
                                 (default: directory containing install.sh)
  -p, --port <PORT>              HTTP server port (default: 8788).
      --host <BIND_HOST>         HTTP bind address (default: 0.0.0.0).
      --llmoo-bin <PATH>         Path to `llmoo` inference binary.
                                 (default: auto-detect <INSTALL_DIR>/engine/bin/llmoo,
                                  ~/workspace/llmoo/build_rocm/llmoo, build_mlx/llmoo, or PATH)
      --models-dir <DIR>         Directory containing LTX-Video-2B / MiniMax-H3 / OuteTTS weights.
                                 (default: ~/models/llmoo_bench)
      --preset <JSON_PATH>       Optional storyboard preset JSON (e.g. dragon_studio/presets/taoist_haunted_mansion.json).
      --backend <NAME>           Preferred llmoo backend: rocm | mlx | cuda | cpu | auto.
                                 (default: auto-detect from host GPU)
      --reload-engine <NEW_BIN>  Atomically stage & swap a new `llmoo` binary (+ sibling
                                 libllmoo_backend_*.so/.dylib plugins) into <INSTALL_DIR>/engine/bin/
                                 and call POST /api/engine/reload to cleanly interrupt active
                                 inference and auto-resume from the last unfinished shot/line!
      --reload-reason <TEXT>     Optional annotation stored in engine reload history.
      --benchmark-delta <TEXT>   Optional speedup/benchmark delta note for live dashboard.
      --daemon                   Launch Dragon Studio server in the background (PID + log).
      --stop                     Gracefully stop the running background daemon.
      --status                   Check daemon status, health endpoint, and live generation summary.

EXAMPLES:
  # 1. Deploy and start as background daemon on AMD RX 7900 XTX (port 8788):
  ./dragon_studio/install.sh -d ~/dragon_studio_live -p 8788 --host 0.0.0.0 \
      --models-dir ~/models/llmoo_bench --backend rocm --daemon

  # 2. Check live service health and generation progress:
  ./dragon_studio/install.sh -d ~/dragon_studio_live -p 8788 --status

  # 3. Atomically hot-swap an optimized llmoo binary and auto-resume active inference:
  ./dragon_studio/install.sh -d ~/dragon_studio_live -p 8788 \
      --reload-engine ~/workspace/llmoo/build_rocm/llmoo \
      --reload-reason "ROCm continuity + OuteTTS landing" \
      --benchmark-delta "Video DiT 2.1x faster on gfx1100"

  # 4. Stop background daemon cleanly:
  ./dragon_studio/install.sh -d ~/dragon_studio_live --stop
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      print_help
      exit 0
      ;;
    -d|--dir)
      [[ $# -ge 2 ]] || { echo "[error] Missing value for $1" >&2; exit 2; }
      INSTALL_DIR="$2"
      shift 2
      ;;
    -p|--port)
      [[ $# -ge 2 ]] || { echo "[error] Missing value for $1" >&2; exit 2; }
      PORT="$2"
      shift 2
      ;;
    --host)
      [[ $# -ge 2 ]] || { echo "[error] Missing value for $1" >&2; exit 2; }
      HOST="$2"
      shift 2
      ;;
    --llmoo-bin)
      [[ $# -ge 2 ]] || { echo "[error] Missing value for $1" >&2; exit 2; }
      LLMOO_BIN="$2"
      shift 2
      ;;
    --models-dir)
      [[ $# -ge 2 ]] || { echo "[error] Missing value for $1" >&2; exit 2; }
      MODELS_DIR="$2"
      shift 2
      ;;
    --preset)
      [[ $# -ge 2 ]] || { echo "[error] Missing value for $1" >&2; exit 2; }
      PRESET_PATH="$2"
      shift 2
      ;;
    --backend)
      [[ $# -ge 2 ]] || { echo "[error] Missing value for $1" >&2; exit 2; }
      BACKEND="$2"
      shift 2
      ;;
    --reload-engine)
      [[ $# -ge 2 ]] || { echo "[error] Missing value for $1" >&2; exit 2; }
      RELOAD_ENGINE="$2"
      MODE="reload"
      shift 2
      ;;
    --reload-reason)
      [[ $# -ge 2 ]] || { echo "[error] Missing value for $1" >&2; exit 2; }
      RELOAD_REASON="$2"
      shift 2
      ;;
    --benchmark-delta)
      [[ $# -ge 2 ]] || { echo "[error] Missing value for $1" >&2; exit 2; }
      BENCHMARK_DELTA="$2"
      shift 2
      ;;
    --daemon)
      MODE="daemon"
      shift
      ;;
    --stop)
      MODE="stop"
      shift
      ;;
    --status)
      MODE="status"
      shift
      ;;
    *)
      echo "[error] Unknown option: $1 (use -h or --help)" >&2
      exit 2
      ;;
  esac
done

# Expand leading tilde if passed unexpanded
INSTALL_DIR="${INSTALL_DIR/#\~/$HOME}"
MODELS_DIR="${MODELS_DIR/#\~/$HOME}"
[[ -n "${PRESET_PATH}" ]] && PRESET_PATH="${PRESET_PATH/#\~/$HOME}"
[[ -n "${LLMOO_BIN}" ]] && LLMOO_BIN="${LLMOO_BIN/#\~/$HOME}"
[[ -n "${RELOAD_ENGINE}" ]] && RELOAD_ENGINE="${RELOAD_ENGINE/#\~/$HOME}"

mkdir -p "${INSTALL_DIR}"
INSTALL_DIR="$(cd "${INSTALL_DIR}" && pwd)"
RUNTIME_DIR="${INSTALL_DIR}/runtime"
PID_FILE="${RUNTIME_DIR}/server.pid"
LOG_FILE="${RUNTIME_DIR}/server.log"
ENGINE_BIN_DIR="${INSTALL_DIR}/engine/bin"
ENGINE_HIST_DIR="${INSTALL_DIR}/engine/history"

sync_studio_files() {
  mkdir -p "${RUNTIME_DIR}" "${INSTALL_DIR}/segments" "${INSTALL_DIR}/audio" \
           "${INSTALL_DIR}/voices" "${INSTALL_DIR}/exports" \
           "${ENGINE_BIN_DIR}" "${ENGINE_HIST_DIR}"

  if [[ "${SCRIPT_DIR}" != "${INSTALL_DIR}" ]]; then
    echo "[dragon-studio] Syncing application files: ${SCRIPT_DIR} -> ${INSTALL_DIR}"
    mkdir -p "${INSTALL_DIR}/server" "${INSTALL_DIR}/web" "${INSTALL_DIR}/presets"
    cp -f "${SCRIPT_DIR}/install.sh" "${INSTALL_DIR}/install.sh"
    chmod +x "${INSTALL_DIR}/install.sh"
    [[ -f "${SCRIPT_DIR}/STORYBOARD.md" ]] && cp -f "${SCRIPT_DIR}/STORYBOARD.md" "${INSTALL_DIR}/STORYBOARD.md"
    cp -Rf "${SCRIPT_DIR}/server/." "${INSTALL_DIR}/server/"
    cp -Rf "${SCRIPT_DIR}/web/." "${INSTALL_DIR}/web/"
    cp -Rf "${SCRIPT_DIR}/presets/." "${INSTALL_DIR}/presets/"
    # Seed initial swarm_live_status.json only if target doesn't have one yet
    if [[ -f "${SCRIPT_DIR}/runtime/swarm_live_status.json" && ! -f "${RUNTIME_DIR}/swarm_live_status.json" ]]; then
      cp -f "${SCRIPT_DIR}/runtime/swarm_live_status.json" "${RUNTIME_DIR}/swarm_live_status.json"
    fi
  fi
}

is_pid_running() {
  local pid="$1"
  [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null
}

stop_daemon() {
  if [[ ! -f "${PID_FILE}" ]]; then
    echo "[dragon-studio] Not running (no PID file at ${PID_FILE})."
    return 0
  fi
  local pid
  pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if ! is_pid_running "${pid}"; then
    echo "[dragon-studio] Stale PID file (${pid}); cleaning up."
    rm -f "${PID_FILE}"
    return 0
  fi
  echo "[dragon-studio] Stopping PID ${pid}..."
  kill -TERM "${pid}" 2>/dev/null || true
  for _ in $(seq 1 30); do
    if ! is_pid_running "${pid}"; then
      rm -f "${PID_FILE}"
      echo "[dragon-studio] Stopped cleanly."
      return 0
    fi
    sleep 0.2
  done
  echo "[dragon-studio] Force killing PID ${pid}..."
  kill -KILL "${pid}" 2>/dev/null || true
  rm -f "${PID_FILE}"
}

show_status() {
  local pid=""
  if [[ -f "${PID_FILE}" ]]; then
    pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
  fi
  if is_pid_running "${pid}"; then
    echo "[dragon-studio] Daemon RUNNING (pid=${pid}, dir=${INSTALL_DIR}, port=${PORT})"
  else
    echo "[dragon-studio] Daemon STOPPED (dir=${INSTALL_DIR}, port=${PORT})"
  fi
  python3 - "${PORT}" <<'PY' || true
import json, sys, urllib.request
port = sys.argv[1]
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2.5) as r:
        data = json.loads(r.read().decode("utf-8"))
        print("[dragon-studio] Health 200 OK:")
        print(json.dumps(data, ensure_ascii=False, indent=2))
except Exception as e:
    print(f"[dragon-studio] Health endpoint unreachable on 127.0.0.1:{port}: {e}")
PY
}

stage_and_reload_engine() {
  local src_bin="$1"
  if [[ ! -x "${src_bin}" ]]; then
    echo "[error] --reload-engine target is not executable: ${src_bin}" >&2
    exit 1
  fi
  sync_studio_files

  local src_dir ts staged_bin live_bin
  src_dir="$(cd "$(dirname "${src_bin}")" && pwd)"
  ts="$(date +%Y%m%d_%H%M%S)"
  staged_bin="${ENGINE_BIN_DIR}/llmoo.new.${ts}.$$"
  live_bin="${ENGINE_BIN_DIR}/llmoo"

  if [[ -f "${live_bin}" ]]; then
    cp -f "${live_bin}" "${ENGINE_HIST_DIR}/llmoo.${ts}.bak" || true
  fi

  echo "[dragon-studio] Atomically staging binary: ${src_bin} -> ${live_bin}"
  cp -f "${src_bin}" "${staged_bin}"
  chmod +x "${staged_bin}"
  mv -f "${staged_bin}" "${live_bin}"

  # Atomically stage sibling backend dynamic plugins (libllmoo_backend_*.so / *.dylib) if present
  for search_dir in "${src_dir}" "${src_dir}/lib" "${src_dir}/bin"; do
    if [[ -d "${search_dir}" ]]; then
      for plugin in "${search_dir}"/libllmoo_backend_*.so "${search_dir}"/libllmoo_backend_*.dylib; do
        if [[ -f "${plugin}" ]]; then
          local base staged_p
          base="$(basename "${plugin}")"
          staged_p="${ENGINE_BIN_DIR}/${base}.new.${ts}.$$"
          cp -f "${plugin}" "${staged_p}"
          mv -f "${staged_p}" "${ENGINE_BIN_DIR}/${base}"
          echo "[dragon-studio] Staged backend plugin: ${base}"
        fi
      done
    fi
  done

  echo "[dragon-studio] Triggering hot reload via POST http://127.0.0.1:${PORT}/api/engine/reload ..."
  python3 - "${PORT}" "${live_bin}" "${RELOAD_REASON}" "${BENCHMARK_DELTA}" <<'PY'
import json, sys, urllib.request
port, live_bin, reason, delta = sys.argv[1:5]
payload = json.dumps({
    "llmoo_bin": live_bin,
    "reason": reason,
    "benchmark_delta": delta,
    "resume": True,
}).encode("utf-8")
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/api/engine/reload",
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=20) as r:
        print(r.read().decode("utf-8"))
except Exception as e:
    print(f"[warn] Live server reload call failed (binary is staged at {live_bin}): {e}", file=sys.stderr)
    sys.exit(1)
PY
}

build_server_args() {
  SERVER_ARGS=(
    "${INSTALL_DIR}/server/app.py"
    --host "${HOST}"
    --port "${PORT}"
    --dir "${INSTALL_DIR}"
    --models-dir "${MODELS_DIR}"
  )
  if [[ -n "${LLMOO_BIN}" ]]; then
    SERVER_ARGS+=(--llmoo-bin "${LLMOO_BIN}")
  elif [[ -x "${ENGINE_BIN_DIR}/llmoo" ]]; then
    SERVER_ARGS+=(--llmoo-bin "${ENGINE_BIN_DIR}/llmoo")
  fi
  if [[ -n "${BACKEND}" ]]; then
    SERVER_ARGS+=(--backend "${BACKEND}")
  fi
  if [[ -n "${PRESET_PATH}" ]]; then
    SERVER_ARGS+=(--preset "${PRESET_PATH}")
  fi
}

case "${MODE}" in
  stop)
    stop_daemon
    exit 0
    ;;
  status)
    show_status
    exit 0
    ;;
  reload)
    stage_and_reload_engine "${RELOAD_ENGINE}"
    exit 0
    ;;
  daemon)
    sync_studio_files
    # Stop existing daemon on same dir cleanly before restarting
    if [[ -f "${PID_FILE}" ]]; then
      old_pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
      if is_pid_running "${old_pid}"; then
        echo "[dragon-studio] Restarting existing daemon (pid=${old_pid})..."
        stop_daemon
      fi
    fi
    build_server_args
    echo "[dragon-studio] Starting background daemon on http://${HOST}:${PORT} (log: ${LOG_FILE})"
    nohup python3 "${SERVER_ARGS[@]}" < /dev/null >> "${LOG_FILE}" 2>&1 &
    new_pid=$!
    echo "${new_pid}" > "${PID_FILE}"
    # Wait up to 10s for health check
    ok=0
    for _ in $(seq 1 40); do
      if ! is_pid_running "${new_pid}"; then
        echo "[error] Server exited early! Recent log:" >&2
        tail -n 30 "${LOG_FILE}" >&2 || true
        rm -f "${PID_FILE}"
        exit 1
      fi
      if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/api/health', timeout=1)" >/dev/null 2>&1; then
        ok=1
        break
      fi
      sleep 0.25
    done
    if [[ "${ok}" -eq 1 ]]; then
      echo "[dragon-studio] LIVE & READY (pid=${new_pid}) -> http://${HOST}:${PORT}"
    else
      echo "[warn] Daemon running (pid=${new_pid}), health check still warming up; check ${LOG_FILE}"
    fi
    exit 0
    ;;
  foreground)
    sync_studio_files
    build_server_args
    exec python3 "${SERVER_ARGS[@]}"
    ;;
esac
