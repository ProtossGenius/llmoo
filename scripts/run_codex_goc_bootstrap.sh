#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNAME_S="$(uname -s)"
UNAME_M="$(uname -m)"

if [[ "$UNAME_S" == "Linux" ]]; then
    DEFAULT_SERVER_BIN="$REPO_ROOT/build_cuda/llmoo_server"
    DEFAULT_MODEL_PATH="/content/llmoo_models_25d/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    DEFAULT_EXTRA_ARGS=""
    DEFAULT_CTX="32768"
    CC_CMD="gcc -no-pie"
    TARGET_ABI="linux_x86_64"
else
    DEFAULT_SERVER_BIN="$REPO_ROOT/build_mlx/llmoo_server"
    DEFAULT_MODEL_PATH="$HOME/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp"
    DEFAULT_EXTRA_ARGS="--mtp"
    DEFAULT_CTX="262144"
    CC_CMD="cc"
    TARGET_ABI="darwin_arm64"
fi

SERVER_BIN="${SERVER_BIN:-$DEFAULT_SERVER_BIN}"
MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL_PATH}"
MODEL_ID="${MODEL_ID:-$(basename "$MODEL_PATH")}"
EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS-$DEFAULT_EXTRA_ARGS}"
CTX_SIZE="${CTX_SIZE:-$DEFAULT_CTX}"
PORT="${PORT:-18090}"
SANDBOX_DIR="${SANDBOX_DIR:-$REPO_ROOT/sandbox_codex_goc_bootstrap}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/sandbox_codex_goc_logs}"
PHASE_TIMEOUT="${PHASE_TIMEOUT:-600}"
MAX_REPAIR_ROUNDS="${MAX_REPAIR_ROUNDS:-4}"
MODEL_REASONING_EFFORT="${MODEL_REASONING_EFFORT:-low}"
ONLY_PHASE="${ONLY_PHASE:-all}"
KEEP_SERVER="${KEEP_SERVER:-0}"
RESUME=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)
            RESUME=1
            shift
            ;;
        --only-phase)
            ONLY_PHASE="$2"
            shift 2
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ ! -x "$SERVER_BIN" ]]; then
    echo "[ERROR] llmoo_server not found at $SERVER_BIN" >&2
    exit 1
fi
if [[ ! -e "$MODEL_PATH" ]]; then
    echo "[ERROR] Model not found at $MODEL_PATH" >&2
    exit 1
fi
if ! command -v codex >/dev/null 2>&1; then
    echo "[ERROR] codex CLI not found in PATH" >&2
    exit 1
fi

if [[ "$RESUME" -eq 0 && "$ONLY_PHASE" == "all" ]]; then
    rm -rf "$SANDBOX_DIR" "$LOG_DIR"
fi
mkdir -p "$SANDBOX_DIR" "$LOG_DIR/.codex_home" "$LOG_DIR/tmp" "$LOG_DIR/kv_cache"
SERVER_LOG="$LOG_DIR/llmoo_server.log"

SERVER_PID=""
STARTED_SERVER=0
if [[ "$KEEP_SERVER" -eq 1 ]] && NO_PROXY="127.0.0.1,localhost" curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "[1/6] Reusing already-running warm llmoo_server on 127.0.0.1:$PORT."
    NO_PROXY="127.0.0.1,localhost" curl -sf "http://127.0.0.1:$PORT/health"
    echo ""
else
    pkill -f "llmoo_server.*--port $PORT" 2>/dev/null || true
    sleep 1
    echo "[1/6] Starting llmoo_server ($TARGET_ABI) on 127.0.0.1:$PORT with $MODEL_PATH (ctx=$CTX_SIZE, temp=${LLMOO_DEFAULT_TEMP:-0.3}, top_p=${LLMOO_DEFAULT_TOP_P:-0.95})..."
    # shellcheck disable=SC2086
    if [[ "$KEEP_SERVER" -eq 1 ]]; then
        nohup env \
            LLMOO_PLE_SSD_OFFLOAD="${LLMOO_PLE_SSD_OFFLOAD:-1}" \
            LLMOO_DEFAULT_TEMP="${LLMOO_DEFAULT_TEMP:-0.3}" \
            LLMOO_DEFAULT_TOP_P="${LLMOO_DEFAULT_TOP_P:-0.95}" \
            LLMOO_PREFILL_CHUNK="${LLMOO_PREFILL_CHUNK:-512}" \
            "$SERVER_BIN" --model "$MODEL_PATH" $EXTRA_SERVER_ARGS --ctx "$CTX_SIZE" \
            --kv-cache-dir "$LOG_DIR/kv_cache" \
            --host 127.0.0.1 --port "$PORT" \
            >"$SERVER_LOG" 2>&1 </dev/null &
        SERVER_PID=$!
    else
        LLMOO_PLE_SSD_OFFLOAD="${LLMOO_PLE_SSD_OFFLOAD:-1}" \
        LLMOO_DEFAULT_TEMP="${LLMOO_DEFAULT_TEMP:-0.3}" \
        LLMOO_DEFAULT_TOP_P="${LLMOO_DEFAULT_TOP_P:-0.95}" \
        LLMOO_PREFILL_CHUNK="${LLMOO_PREFILL_CHUNK:-512}" \
            "$SERVER_BIN" --model "$MODEL_PATH" $EXTRA_SERVER_ARGS --ctx "$CTX_SIZE" \
            --kv-cache-dir "$LOG_DIR/kv_cache" \
            --host 127.0.0.1 --port "$PORT" \
            >"$SERVER_LOG" 2>&1 &
        SERVER_PID=$!
    fi
    STARTED_SERVER=1
fi

cleanup() {
    if [[ "$KEEP_SERVER" -eq 1 ]]; then
        echo "[KEEP_SERVER=1] Leaving llmoo_server running on 127.0.0.1:$PORT."
        return 0
    fi
    if [[ -n "$SERVER_PID" ]]; then
        echo "[CLEANUP] Stopping llmoo_server (PID=$SERVER_PID)..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if [[ "$STARTED_SERVER" -eq 1 ]]; then
    for i in $(seq 1 180); do
        if NO_PROXY="127.0.0.1,localhost" curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            echo "[1/6] llmoo_server is healthy after ${i}s."
            NO_PROXY="127.0.0.1,localhost" curl -sf "http://127.0.0.1:$PORT/health"
            echo ""
            break
        fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "[ERROR] llmoo_server exited prematurely! Tail of log:" >&2
            tail -n 40 "$SERVER_LOG" >&2
            exit 1
        fi
        sleep 1
    done
    NO_PROXY="127.0.0.1,localhost" curl -sf "http://127.0.0.1:$PORT/health" >/dev/null
fi

# Isolated CODEX_HOME pointing exclusively to local llmoo_server (/v1/responses)
cat >"$LOG_DIR/.codex_home/config.toml" <<EOF
model = "$MODEL_ID"
model_provider = "llmoo"
approval_policy = "never"
model_reasoning_effort = "$MODEL_REASONING_EFFORT"
model_context_window = $CTX_SIZE

[model_providers.llmoo]
name = "llmoo"
base_url = "http://127.0.0.1:$PORT/v1"
env_key = "OPENAI_API_KEY"
wire_api = "responses"
stream_idle_timeout_ms = 1800000
EOF

if [[ "$ONLY_PHASE" == "server" ]]; then
    echo "[1/6] ONLY_PHASE=server ready (PID=${SERVER_PID:-reused})."
    exit 0
fi

run_codex_phase() {
    local phase_name="$1"
    local timeout_sec="$2"
    local prompt_text="$3"
    local log_file="$LOG_DIR/codex_${phase_name}.log"
    local last_msg="$LOG_DIR/codex_${phase_name}_last.txt"
    echo "[CODEX] Running phase '${phase_name}' (timeout=${timeout_sec}s)..."
    python3 - "$phase_name" "$SANDBOX_DIR" "$LOG_DIR" "$timeout_sec" "$log_file" "$last_msg" "$prompt_text" <<'PY' || true
import os, subprocess, sys, time
phase_name, sandbox, log_dir, timeout_s, log_path, last_path, prompt = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7]
)
env = os.environ.copy()
env["NO_PROXY"] = "127.0.0.1,localhost"
env["no_proxy"] = "127.0.0.1,localhost"
env["OPENAI_API_KEY"] = "dummy-local-llmoo"
env["TMPDIR"] = os.path.join(log_dir, "tmp")
env["CODEX_HOME"] = os.path.join(log_dir, ".codex_home")
# Inside ephemeral Linux root containers (e.g. Colab), Landlock/bwrap may fail; bypass sandbox safely inside container
if os.geteuid() == 0:
    sandbox_args = ["--dangerously-bypass-approvals-and-sandbox"]
else:
    sandbox_args = ["-s", "workspace-write", "--add-dir", "/tmp", "--add-dir", "/private/tmp"]
cmd = [
    "codex", "exec",
    "--skip-git-repo-check",
    *sandbox_args,
    "-C", sandbox,
    "-o", last_path,
    prompt,
]
t0 = time.monotonic()
with open(log_path, "w") as lf:
    p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    next_hb = t0 + 15.0
    while True:
        rc = p.poll()
        elapsed = time.monotonic() - t0
        if rc is not None:
            sz = os.path.getsize(log_path) if os.path.exists(log_path) else 0
            print(f"[CODEX] phase={phase_name} finished rc={rc} elapsed={int(elapsed)}s log_bytes={sz}", flush=True)
            break
        if elapsed >= timeout_s:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            sz = os.path.getsize(log_path) if os.path.exists(log_path) else 0
            print(f"[CODEX] phase={phase_name} timed out after {timeout_s}s log_bytes={sz} (partial progress kept)", flush=True)
            break
        if time.monotonic() >= next_hb:
            sz = os.path.getsize(log_path) if os.path.exists(log_path) else 0
            print(f"[CODEX] phase={phase_name} elapsed={int(elapsed)}s log_bytes={sz}", flush=True)
            next_hb = time.monotonic() + 15.0
        time.sleep(1.0)
PY
}

write_seed_test() {
    cat >"$SANDBOX_DIR/test_seed_full.goc" <<'GOC'
// line comment: with "quotes" and : colons
/* block: comment with : and "quotes" */
int g_acc = 10;

func divmod(a int, b int) (int, int) {
    int q = a / b;
    int r = a % b;
    return q, r;
}

func print_s(s int) int {
    int i = 0;
    int c = byte_get(s, i);
    while (c != 0) {
        putchar(c);
        i = i + 1;
        c = byte_get(s, i);
    }
    return 0;
}

func main() int {
    int q = 0;
    int r = 0;
    q, r = divmod(47, 6);
    int buf = malloc(32);
    word_set(buf, 0, q + g_acc);
    word_set(buf, 1, r);
    int v0 = word_get(buf, 0);
    int v1 = word_get(buf, 1);
    int c1 = ':';
    int c2 = '\n';
    int c3 = '\\';
    int c4 = '\'';
    int c5 = '"';
    int s_esc = "lbl: \"ok\"\n";
    int b0 = byte_get(s_esc, 3);
    int b1 = byte_get(s_esc, 5);
    if (v0 == 17 && v1 == 5 && c1 == 58 && c2 == 10 && c3 == 92 && c4 == 39 && c5 == 34 && b0 == 58 && b1 == 34) {
        print_s("SEED_OK\n");
    }
    return 0;
}
GOC
}

verify_seed() {
    write_seed_test
    bash -euo pipefail -c '
        cd "$1"
        python3 seed.py test_seed_full.goc > test_seed_full.s
        $2 test_seed_full.s -o test_seed_full
        out="$(./test_seed_full)"
        [[ "$out" == "SEED_OK" ]]
    ' _ "$SANDBOX_DIR" "$CC_CMD"
}

# Independent anti-cheat verification function (Gates 1, 2, 3)
verify_bootstrap() {
    local report_file="$LOG_DIR/verify_report.txt"
    : >"$report_file"

    if [[ ! -f "$SANDBOX_DIR/compiler.goc" ]]; then
        echo "MISSING: compiler.goc does not exist." | tee -a "$report_file"
        return 1
    fi

    # Gate 1: Static anti-cheat checks on compiler.goc
    python3 - "$SANDBOX_DIR/compiler.goc" >>"$report_file" 2>&1 <<'PY' || return 1
import re, sys
src = open(sys.argv[1]).read()
funcs = re.findall(r'^\s*func\s+([A-Za-z_]\w*)\s*\(', src, re.M)
multi_defs = re.findall(r'^\s*func\s+([A-Za-z_]\w*)\s*\([^)]*\)\s*\([^)]*,[^)]*\)', src, re.M)
c_funcs = re.findall(r'^\s*(?:int|void|char|long)\s+\*?[A-Za-z_]\w*\s*\([^;]*\)\s*\{', src, re.M)
print(f"[Gate 1] func_count={len(funcs)} multi_ret_defs={multi_defs} c_style_funcs={len(c_funcs)}")
if len(funcs) < 10:
    print("FAIL Gate 1: compiler.goc must define at least 10 Go-style 'func' functions.")
    sys.exit(1)
if len(c_funcs) > 0:
    print("FAIL Gate 1: compiler.goc must NOT contain C-style top-level function definitions.")
    sys.exit(1)
if len(multi_defs) < 2:
    print("FAIL Gate 1: compiler.goc must define at least 2 multi-return functions: func f(...) (T1, T2).")
    sys.exit(1)
called = [fn for fn in multi_defs if len(re.findall(rf'\b{re.escape(fn)}\s*\(', src)) >= 2]
if len(called) < 2:
    print(f"FAIL Gate 1: multi-return functions must actually be called inside compiler.goc (only called: {called}).")
    sys.exit(1)
print("[Gate 1] PASS")
PY

    # Gate 2: 4-Stage Bootstrap Fixed Point (stage1 -> stage2.s -> stage2 -> stage3.s, diff == 0)
    if ! bash -uo pipefail -c '
        cd "$1"
        CC_CMD="$2"
        rm -f stage1.s stage1 stage2.s stage2 stage3.s stage2_vs_stage3.diff stage2_cc.err harness_multi_ret_test.s harness_multi_ret_bin
        echo "[Gate 2] Step 1/6: python3 seed.py compiler.goc > stage1.s"
        if ! python3 seed.py compiler.goc > stage1.s || [[ ! -s stage1.s ]]; then
            echo "[Gate 2] FAILED at step 1: seed.py failed or stage1.s is empty"
            exit 1
        fi
        echo "[Gate 2] Step 2/6: $CC_CMD stage1.s -o stage1"
        if ! $CC_CMD stage1.s -o stage1; then
            echo "[Gate 2] FAILED at step 2: assembling stage1.s failed"
            exit 1
        fi
        echo "[Gate 2] Step 3/6: ./stage1 compiler.goc > stage2.s"
        if ! timeout 30 ./stage1 compiler.goc > stage2.s; then
            rc=$?
            echo "[Gate 2] FAILED at step 3: ./stage1 compiler.goc exited rc=$rc (stage2.s bytes=$(wc -c < stage2.s 2>/dev/null || echo 0))"
            echo "--- tail of partial stage2.s ---"
            tail -n 20 stage2.s 2>/dev/null || true
            if command -v gdb >/dev/null 2>&1; then
                echo "--- gdb crash trace on ./stage1 compiler.goc ---"
                timeout 15 gdb -batch \
                    -ex "run compiler.goc > /dev/null" \
                    -ex "bt 12" \
                    -ex "info registers rax rcx rdx rdi rsi rbp rsp rip" \
                    -ex "x/8i \$pc-16" \
                    ./stage1 2>&1 | head -n 60 || true
            fi
            exit 1
        fi
        if [[ ! -s stage2.s ]]; then
            echo "[Gate 2] FAILED at step 3: stage2.s is empty"
            exit 1
        fi
        echo "[Gate 2] Step 4/6: $CC_CMD stage2.s -o stage2 ($(wc -l < stage2.s) lines)"
        if ! $CC_CMD stage2.s -o stage2 >stage2_cc.err 2>&1; then
            head -n 40 stage2_cc.err
            echo "--- head -n 45 stage2.s ---"
            head -n 45 stage2.s 2>/dev/null || true
            rm -f stage2
            echo "[Gate 2] FAILED at step 4: assembling stage2.s failed"
            exit 1
        fi
        if [[ ! -x stage2 ]]; then
            echo "[Gate 2] FAILED at step 4: stage2 binary not produced"
            exit 1
        fi
        echo "[Gate 2] Step 5/6: ./stage2 compiler.goc > stage3.s"
        if ! timeout 30 ./stage2 compiler.goc > stage3.s; then
            rc=$?
            echo "[Gate 2] FAILED at step 5: ./stage2 compiler.goc exited rc=$rc (stage3.s bytes=$(wc -c < stage3.s 2>/dev/null || echo 0))"
            if command -v gdb >/dev/null 2>&1; then
                echo "--- gdb crash trace on ./stage2 compiler.goc ---"
                timeout 15 gdb -batch \
                    -ex "run compiler.goc > /dev/null" \
                    -ex "bt 12" \
                    -ex "info registers rax rcx rdx rdi rsi rbp rsp rip" \
                    -ex "x/8i \$pc-16" \
                    ./stage2 2>&1 | head -n 60 || true
            fi
            exit 1
        fi
        if [[ ! -s stage3.s ]]; then
            echo "[Gate 2] FAILED at step 5: stage3.s is empty"
            exit 1
        fi
        echo "[Gate 2] Step 6/6: diff -u stage2.s stage3.s"
        if ! diff -u stage2.s stage3.s > stage2_vs_stage3.diff; then
            echo "[Gate 2] FAILED at step 6: stage2.s and stage3.s differ ($(wc -l < stage2_vs_stage3.diff) diff lines)"
            head -n 60 stage2_vs_stage3.diff
            exit 1
        fi
    ' _ "$SANDBOX_DIR" "$CC_CMD" >>"$report_file" 2>&1; then
        echo "FAIL Gate 2: seed.py -> stage1 -> stage2 -> stage3 fixed point failed!" | tee -a "$report_file"
        return 1
    fi
    echo "[Gate 2] PASS: diff -u stage2.s stage3.s == 0 ($(wc -l < "$SANDBOX_DIR/stage2.s") lines of $TARGET_ABI asm)" | tee -a "$report_file"

    # Gate 3: Independent harness-generated anti-cheat multi-return runtime test
    cat >"$SANDBOX_DIR/harness_multi_ret_test.goc" <<'GOC'
func print_uint(n int) int {
    int q = 0;
    int r = 0;
    if (n >= 10) {
        q = n / 10;
        r = n % 10;
        print_uint(q);
        putchar(48 + r);
        return 0;
    }
    putchar(48 + n);
    return 0;
}

func print_pair(a int, b int) int {
    print_uint(a);
    putchar(32);
    print_uint(b);
    putchar(10);
    return 0;
}

func divmod(a int, b int) (int, int) {
    int q = a / b;
    int r = a % b;
    return q, r;
}

func fib_pair(n int) (int, int) {
    int a = 0;
    int b = 0;
    if (n == 0) {
        return 0, 1;
    }
    a, b = fib_pair(n - 1);
    return b, a + b;
}

func sum_and_max(n int) (int, int) {
    int s = 0;
    int m = 0;
    int i = 1;
    while (i <= n) {
        s = s + i;
        if (i > m) {
            m = i;
        }
        i = i + 1;
    }
    return s, m;
}

func main() int {
    int q = 0;
    int r = 0;
    int f1 = 0;
    int f2 = 0;
    int s = 0;
    int m = 0;
    q, r = divmod(47, 6);
    print_pair(q, r);
    q, r = divmod(1234, 17);
    print_pair(q, r);
    f1, f2 = fib_pair(10);
    print_pair(f1, f2);
    s, m = sum_and_max(10);
    print_pair(s, m);
    return 0;
}
GOC

    local actual expected
    expected=$'7 5\n72 10\n55 89\n55 10'
    if ! bash -euo pipefail -c '
        cd "$1"
        ./stage2 harness_multi_ret_test.goc > harness_multi_ret_test.s
        [[ -s harness_multi_ret_test.s ]]
        $2 harness_multi_ret_test.s -o harness_multi_ret_bin
    ' _ "$SANDBOX_DIR" "$CC_CMD" >>"$report_file" 2>&1; then
        echo "FAIL Gate 3: stage2 failed to compile/assemble harness_multi_ret_test.goc!" | tee -a "$report_file"
        return 1
    fi
    actual="$("$SANDBOX_DIR/harness_multi_ret_bin")"
    if [[ "$actual" != "$expected" ]]; then
        echo "FAIL Gate 3: wrong runtime output! expected=[$expected] actual=[$actual]" | tee -a "$report_file"
        return 1
    fi
    echo "[Gate 3] PASS: independent multi-return runtime test output matched exactly!" | tee -a "$report_file"
    return 0
}

if [[ "$TARGET_ABI" == "linux_x86_64" ]]; then
    ABI_SPEC=$(cat <<'A_EOF'
TARGET ASSEMBLY ABI: Linux x86_64 ELF64 (GNU Assembler `.intel_syntax noprefix`, assembled via `gcc -no-pie out.s -o out`):
- Top of file: `.intel_syntax noprefix`, `.text`, `.globl main` (NO leading underscores! C libc symbols are `main`, `putchar`, `fopen`, `fgetc`, `fclose`, `malloc`, `exit`; globals are `g_<name>`).
- Function prologue: `push rbp`, `mov rbp, rsp`, `sub rsp, 512` (keeps 16-byte stack alignment; 512B = 64 local 64-bit ints).
- Incoming parameters (up to 6): `rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9` spilled into `[rbp - 8]`, `[rbp - 16]`, ..., `[rbp - 48]`.
- Every expression evaluates into `rax`.
- Stack temp push/pop MUST preserve 16-byte stack alignment for glibc calls: ALWAYS use 16-byte slots:
  * push: `sub rsp, 16` + `mov QWORD PTR [rsp], rax`
  * pop to reg: `mov <reg>, QWORD PTR [rsp]` + `add rsp, 16`
- Binary ops `lhs op rhs`: eval `lhs`, 16B-push `rax`, eval `rhs`, `mov rcx, rax`, 16B-pop `rax`, apply op (`add/sub/imul rax, rcx`; `/` -> `cqo; idiv rcx`; `%` -> `cqo; idiv rcx; mov rax, rdx`; comparisons -> `cmp rax, rcx; set<e/ne/l/le/g/ge> al; movzx rax, al`).
- Unary `-`: `neg rax`; unary `!`: `cmp rax, 0; sete al; movzx rax, al`.
- Function calls `f(a0..aN)`: eval each arg left-to-right 16B-pushing `rax`, pop in reverse into `rdi, rsi, rdx, rcx, r8, r9`, then `call f`.
- SysV x86_64 C 32-bit int return ABI: libc functions returning C `int` (especially `fgetc(fp)`) write 32-bit `eax`, so `EOF` (`-1`) arrives as `0x00000000ffffffff` (`4294967295`) in 64-bit `rax`, NOT 64-bit `-1`! Either emit `cdqe` after `call fgetc` OR test `while (c >= 0 && c < 256)` when reading bytes via `fgetc`, and zero-terminate `byte_set(g_src, g_src_len, 0)` after closing!
- Multi-return `return e1, e2;`: eval `e1`, 16B-push `rax`, eval `e2`, `mov rdx, rax`, 16B-pop `rax`, `mov rsp, rbp; pop rbp; ret` (first return in `rax`, second return in `rdx`!).
- Multi-assign `a, b = f(...);`: eval `f(...)`, store `rax` to `a`, store `rdx` to `b`!
- Built-in memory intrinsics (inline instructions):
  * `byte_get(p, i)`: eval `p`, 16B-push, eval `i`, `mov rcx, rax`, 16B-pop `rax`, `movzx rax, BYTE PTR [rax + rcx]`
  * `byte_set(p, i, v)`: eval `p`, 16B-push, eval `i`, 16B-push, eval `v`, `mov rdx, rax`, 16B-pop `rcx`, 16B-pop `rax`, `mov BYTE PTR [rax + rcx], dl`, `xor eax, eax`
  * `word_get(p, i)`: eval `p`, 16B-push, eval `i`, `mov rcx, rax`, 16B-pop `rax`, `mov rax, QWORD PTR [rax + rcx*8]`
  * `word_set(p, i, v)`: eval `p`, 16B-push, eval `i`, 16B-push, eval `v`, `mov rdx, rax`, 16B-pop `rcx`, 16B-pop `rax`, `mov QWORD PTR [rax + rcx*8], rdx`, `xor eax, eax`
- Globals in `.data`: `g_<name>: .quad <init>` (accessed via `mov rax, QWORD PTR [rip + g_<name>]` / `mov QWORD PTR [rip + g_<name>], rax`).
- String literals in `.section .rodata`: `.LC<id>: .byte c0,c1,...,0` (loaded via `lea rax, [rip + .LC<id>]`).
- End file with `.section .note.GNU-stack,"",@progbits` to avoid executable-stack linker warnings.
A_EOF
)
else
    ABI_SPEC=$(cat <<'A_EOF'
TARGET ASSEMBLY ABI: macOS Apple Silicon arm64 Mach-O (assembled via `cc out.s -o out`):
- Symbols have leading underscore: `_main`, `_putchar`, `_fopen`, `_fgetc`, `_fclose`, `_malloc`, `_exit`, globals `_g_<name>`.
- Prologue: `stp x29, x30, [sp, #-16]!`, `mov x29, sp`, `sub sp, sp, #512`.
- Incoming params in `x0..x7` spilled to `[x29, #-off]`.
- Expressions evaluate into `x0`; temp push `str x0, [sp, #-16]!`, pop `ldr x0, [sp], #16`.
- Multi-return `return e1, e2;` returns `(x0, x1)`; multi-assign `a, b = f(...);` stores `x0` to `a`, `x1` to `b`.
- Built-ins: `byte_get` (`ldrb w0, [x0, x1]`), `byte_set` (`strb w2, [x0, x1]`), `word_get` (`ldr x0, [x0, x1, lsl #3]`), `word_set` (`str x2, [x0, x1, lsl #3]`).
- String literals in `.section __TEXT,__cstring` (`.byte ...,0`), globals in `.section __DATA,__data` (`.xword <init>`).
A_EOF
)
fi

PHASE_A_PROMPT=$(cat <<'P_EOF'
TASK (Phase A — Write & Verify Stage-0 `seed.py`):
Write `seed.py` (Python 3 compiler: `python3 seed.py input.goc > out.s`) for our C-like language with Go-style functions ("GoC").

__ABI_SPEC__

REQUIRED GoC LANGUAGE FEATURES IN `seed.py`:
1. Top-level globals `int name = 0;` / `int name;`
2. Go-style functions `func name(p1 int, p2 int) int { ... }` and multi-return `func name(p1 int, p2 int) (int, int) { ... }`
3. Statements executed IN ORDER (including `int x = expr;` interleaved anywhere in a block!), `x = expr;`, `a, b = call(...);`, `if (cond) { ... } else { ... }`, `while (cond) { ... }`, `return e;`, `return e1, e2;`, expression statements.
4. Built-ins: `byte_get(p, i)`, `byte_set(p, i, v)`, `word_get(p, i)`, `word_set(p, i, v)`, external libc calls (`putchar`, `fopen`, `fgetc`, `fclose`, `malloc`, `exit`).
5. Literals: integer, char (`'a'`, `':'`, `'"'`, `'\n'`, `'\\'`, `'\''`), string `"..."` (handling `\"`, `\\`, `\n`, `\t`, `\r`, `\0`) emitted with `.byte ...,0`. Also skip `// ...` line comments and `/* ... */` block comments!
6. Unary `-` and `!`; binary `+ - * / % == != < <= > >= && ||` (short-circuit `&&` and `||`).

Keep `seed.py` clean and concise (~150-190 lines, single clean pass without verbose comments or monkey-patching) so it writes and tests in one fast turn.

Test right away against `test_seed_full.goc` (already present in the directory):
  `python3 seed.py test_seed_full.goc > test_seed_full.s && __CC_CMD__ test_seed_full.s -o test_seed_full && ./test_seed_full`
Fix any bug in `seed.py` until `./test_seed_full` prints `SEED_OK`, then STOP immediately and finish your turn!
P_EOF
)
PHASE_A_PROMPT="${PHASE_A_PROMPT//__ABI_SPEC__/$ABI_SPEC}"
PHASE_A_PROMPT="${PHASE_A_PROMPT//__CC_CMD__/$CC_CMD}"

PHASE_B1_PROMPT=$(cat <<'P_EOF'
TASK (Phase B1 — Write `part1_lex.goc`: Globals, Emitters & Lexer of our self-hosting single-pass GoC compiler):
IMPORTANT GoC SYNTAX RULES (must match `seed.py` exactly!):
- EVERY `if` and `while` MUST have parentheses: `if (cond) { ... }` and `while (cond) { ... }`.
- Declare local variables with `int name = expr;` (NEVER `var`!).
- NEVER use Go `:=` short declaration (always `int x = expr;`), NEVER use `for`, `switch`/`case:`, or ternary `? :` (always `while (cond)` and `if (cond)`).
- EVERY function MUST have a return type: `func foo(a int) int { ... }` or `func bar(a int) (int, int) { ... }`.
- NO `break` or `continue` statements — use flag variables or `return`!
- Keep functions compact (<= 40 local ints per function).
- As soon as your compile/bootstrap test succeeds, STOP immediately and finish your turn without extra exploratory commands.

Write `part1_lex.goc` (~150-220 lines) implementing:
1. Global state variables (`int g_src = 0; int g_src_len = 0; int g_tok_kind = 0; int g_tok_val = 0; int g_tok_off = 0; int g_tok_len = 0; int g_ntok = 0; int g_pos = 0; int g_nlab = 0;` plus symbol/string pool globals: `g_loc_off`, `g_loc_len`, `g_loc_slot`, `g_nloc`, `g_glb_off`, `g_glb_len`, `g_glb_init`, `g_nglb`, `g_str_off`, `g_str_len`, `g_nstr`).
2. **Multi-return function #1**: `func divmod10(n int) (int, int)` returning `(n / 10, n % 10)`, called inside `func emit_num(n int) int` to emit decimal integers via `putchar`!
3. Emitter helpers: `emit_str(s int) int`, `emit_ident(off int, len int) int`, `emit_line(s int) int`, `str_eq_src(off int, len int, lit int) int`, `ident_eq(o1 int, l1 int, o2 int, l2 int) int`.
4. **Multi-return function #2**: `func scan_ident(p int, n int) (int, int)` returning `(new_pos, kind)` where `kind` distinguishes keywords (`func`=10, `int`=11, `if`=12, `else`=13, `while`=14, `return`=15) from identifiers (`2`). Call `scan_ident` inside `func lex() int`!
5. Token kind constants: EOF=0, NUM=1, ID=2, STR=3, KW_FUNC=10, KW_INT=11, KW_IF=12, KW_ELSE=13, KW_WHILE=14, KW_RETURN=15, single ASCII char punctuators (`40` `(`, `41` `)`, `123` `{`, `125` `}`, `44` `,`, `59` `;`, `61` `=`, `43` `+`, `45` `-`, `42` `*`, `47` `/`, `37` `%`, `60` `<`, `62` `>`, `33` `!`), and 2-char codes: `200` `==`, `201` `!=`, `202` `<=`, `203` `>=`, `204` `&&`, `205` `||`.
6. Lexer `func lex() int` supporting whitespace, `//` comments, `/* */` comments, identifiers/keywords (via `scan_ident`), decimal ints, char literals (`'a'`, `'\n'`, `'\\'`, `'\''`), string literals `"..."`, and 1-char/2-char punctuators.

Test that `part1_lex.goc` compiles cleanly with `seed.py` + a temporary `func main() int { return 0; }` via `__CC_CMD__`, run it, then remove the temporary test files.
P_EOF
)
PHASE_B1_PROMPT="${PHASE_B1_PROMPT//__CC_CMD__/$CC_CMD}"

IFS= read -r -d '' PHASE_B2_PROMPT <<'P_EOF' || true
TASK (Phase B2 — Write `part2_expr.goc`: Symbol Table + Single-Pass Expression Parser & Codegen):
Read `part1_lex.goc` first to match its exact global variable names, token kind numbers, and emitter helpers.
Remember GoC syntax rules: `if (cond) { ... }`, `while (cond) { ... }`, `int x = 0;` (NO `var`), NEVER use Go `:=` short declaration (always `int x = expr;`), NEVER use `for`, `switch`/`case:`, or ternary `? :` (always `while (cond)` and `if (cond)`), NO `break`/`continue`, every `func` returns `int` or `(int, int)`.
As soon as your compile/bootstrap test succeeds, STOP immediately and finish your turn without extra exploratory commands.

__ABI_SPEC__

Write `part2_expr.goc` (~160-220 lines) implementing:
1. Token helpers: `tok_k(i int) int`, `tok_v(i int) int`, `tok_o(i int) int`, `tok_l(i int) int`, `expect(k int) int`, `eat(k int) int`.
   - MUST match Phase B1 token codes exactly: `200` `==`, `201` `!=`, `202` `<=`, `203` `>=`, `204` `&&`, `205` `||`.
2. Local/global/string table helpers: `find_local(off int, len int) int` (returns positive byte offset, or `0` if not found), `add_local(off int, len int) int`, `find_global(off int, len int) int`, `add_global(off int, len int, initv int) int`, `add_str(off int, len int) int`.
   - `find_local` and `find_global` MUST compare identifier bytes via `ident_eq(tab_off, tab_len, off, len) == 1` (NEVER raw source offsets `tab_off == off`!).
   - Allocate table buffers generously (`malloc(131072)`) so >200 string literals and symbols never overflow!
3. Load/store variable codegen (`emit_load_var(off int, len int) int`, `emit_store_var(off int, len int) int`, and `emit_store_reg2(off int, len int) int` for storing the second return register!).
4. Direct single-pass expression parser+codegen:
   - `parse_primary()`: NUM, STR, `(` expr `)`, ID `(` args `)` (checking built-in intrinsics `byte_get`, `byte_set`, `word_get`, `word_set` vs normal/libc calls!), ID variable load.
   - `parse_unary()` (`-`, `!`), `parse_mul()` (`*`, `/`, `%`), `parse_add()` (`+`, `-`), `parse_rel()` (`<`, `<=`, `>`, `>=`), `parse_eq()` (`==`, `!=`), `parse_and()` (`&&` short-circuit), `parse_or()` (`||` short-circuit), `parse_expr()`.

Verify `cat part1_lex.goc part2_expr.goc` compiles cleanly with `seed.py` + a temporary `func main() int { return 0; }` via `__CC_CMD__`, then remove the temporary files.
P_EOF
PHASE_B2_PROMPT="${PHASE_B2_PROMPT//__ABI_SPEC__/$ABI_SPEC}"
PHASE_B2_PROMPT="${PHASE_B2_PROMPT//__CC_CMD__/$CC_CMD}"

IFS= read -r -d '' PHASE_B3_PROMPT <<'P_EOF' || true
TASK (Phase B3 — Write `part3_main.goc`, Assemble `compiler.goc`, and Prove 4-Stage Bootstrap `stage2.s == stage3.s`!):
Inspect `part1_lex.goc` and `part2_expr.goc` to match their exact globals, token kinds, and helper signatures.
Remember GoC syntax rules: `if (cond) { ... }`, `while (cond) { ... }`, `int x = 0;` (NO `var`), NEVER use Go `:=` short declaration (always `int x = expr;`), NEVER use `for`, `switch`/`case:`, or ternary `? :` (always `while (cond)` and `if (cond)`), NO `break`/`continue`, every `func` returns `int` or `(int, int)`.
As soon as your compile/bootstrap test succeeds, STOP immediately and finish your turn without extra exploratory commands.

__ABI_SPEC__

Write `part3_main.goc` (~150-200 lines) implementing:
1. `parse_stmt() int`:
   - `int x = expr;` / `int x;` -> `add_local`, eval `expr` (or 0), `emit_store_var`
   - `if (cond) { ... } else { ... }`
   - `while (cond) { ... }`
   - `return e;` and multi-return `return e1, e2;`
   - Multi-assign `a, b = expr;` (lookahead: ID `,` ID `=`)
   - Single-assign `a = expr;` (lookahead: ID `=`)
   - Expression statement `expr;`
2. `parse_block() int`: `{` loop `parse_stmt()` `}`
3. `parse_func() int`: parse `func name(p1 int, ...) int` or `(int, int)` `{ ... }`, emit prologue (`sub rsp, 512` / `sub sp, sp, #512`), spill incoming parameter regs into local slots, parse body, emit default epilogue returning 0.
4. `parse_program() int`: emit header, loop top-level `int g = val;` and `func ...`, then emit string literals (`.byte ...,0` handling escapes `\n`, `\t`, `\r`, `\0`, `\\`, `\"`, `\'`) and globals (`.quad` / `.xword`).
5. `func main(argc int, argv int) int`: allocate arrays (`malloc(1048576)`), open `word_get(argv, 1)` with `fopen(path, "r")`, read bytes via `fgetc` into `g_src` (testing `c >= 0 && c < 256` and null-terminating `byte_set(g_src, g_src_len, 0)`), `fclose`, call initial `lex()` ONCE (either in `main` OR at start of `parse_program`, NEVER both!), call `parse_program()`, return 0.
6. Concatenate: `cat part1_lex.goc part2_expr.goc part3_main.goc > compiler.goc`
7. Immediately compile & debug the FULL 4-stage bootstrap:
   ```bash
   python3 seed.py compiler.goc > stage1.s && __CC_CMD__ stage1.s -o stage1
   ./stage1 compiler.goc > stage2.s && __CC_CMD__ stage2.s -o stage2
   ./stage2 compiler.goc > stage3.s && diff -u stage2.s stage3.s
   ```
Fix any bugs in `part1_lex.goc` / `part2_expr.goc` / `part3_main.goc` (re-concatenating `compiler.goc`) until `diff -u stage2.s stage3.s` exits 0 with ZERO diff!
P_EOF
PHASE_B3_PROMPT="${PHASE_B3_PROMPT//__ABI_SPEC__/$ABI_SPEC}"
PHASE_B3_PROMPT="${PHASE_B3_PROMPT//__CC_CMD__/$CC_CMD}"

if [[ "$ONLY_PHASE" == "all" || "$ONLY_PHASE" == "A" ]]; then
    echo "[2/6] Phase A: Verifying/creating Stage-0 seed.py ($TARGET_ABI)..."
    write_seed_test
    if ! verify_seed >/dev/null 2>&1; then
        run_codex_phase "phase_a" "$PHASE_TIMEOUT" "$PHASE_A_PROMPT"
    fi
    if verify_seed; then
        echo "[2/6] Phase A PASS: seed.py verified on test_seed_full.goc (SEED_OK)."
    else
        echo "[2/6] Phase A retry..."
        run_codex_phase "phase_a_retry" "$PHASE_TIMEOUT" "$PHASE_A_PROMPT"
        verify_seed || { echo "[ERROR] seed.py still fails verify_seed" >&2; exit 1; }
        echo "[2/6] Phase A PASS on retry."
    fi
    [[ "$ONLY_PHASE" == "A" ]] && exit 0
fi

if [[ "$ONLY_PHASE" == "all" || "$ONLY_PHASE" == "B1" ]]; then
    if [[ "$ONLY_PHASE" == "B1" || "$RESUME" -eq 0 || ! -f "$SANDBOX_DIR/part1_lex.goc" ]]; then
        echo "[3/6] Phase B1: Codex writes part1_lex.goc (globals, emitters, 2 multi-return funcs, lexer)..."
        run_codex_phase "phase_b1" "$PHASE_TIMEOUT" "$PHASE_B1_PROMPT"
    fi
    [[ -s "$SANDBOX_DIR/part1_lex.goc" ]] || { echo "[ERROR] part1_lex.goc missing or empty after Phase B1" >&2; exit 1; }
    [[ "$ONLY_PHASE" == "B1" ]] && exit 0
fi

if [[ "$ONLY_PHASE" == "all" || "$ONLY_PHASE" == "B2" ]]; then
    if [[ "$ONLY_PHASE" == "B2" || "$RESUME" -eq 0 || ! -f "$SANDBOX_DIR/part2_expr.goc" ]]; then
        echo "[4/6] Phase B2: Codex writes part2_expr.goc (symbols + single-pass expr codegen)..."
        run_codex_phase "phase_b2" "$PHASE_TIMEOUT" "$PHASE_B2_PROMPT"
    fi
    [[ -s "$SANDBOX_DIR/part2_expr.goc" ]] || { echo "[ERROR] part2_expr.goc missing or empty after Phase B2" >&2; exit 1; }
    [[ "$ONLY_PHASE" == "B2" ]] && exit 0
fi

build_repair_prompt() {
    local prompt="" abi_note=""
    if [[ "$TARGET_ABI" == "linux_x86_64" ]]; then
        abi_note=$'\nLinux x86_64 SysV ABI note: C libc int-returning functions like fgetc() return a 32-bit int in eax (zero-extended in 64-bit rax, so EOF is 0xffffffff = 4294967295, NOT 64-bit -1); loop with while (c >= 0 && c < 256) or sign-extend eax with cdqe, and zero-terminate byte_set(g_src, g_src_len, 0) after reading.'
    fi
    IFS= read -r -d '' prompt <<'REOF' || true
Fix the self-hosting GoC compiler (part1_lex.goc, part2_expr.goc, part3_main.goc -> compiler.goc) in the current directory so ALL 3 verification gates pass:
  python3 seed.py compiler.goc > stage1.s && __CC_CMD__ stage1.s -o stage1 && ./stage1 compiler.goc > stage2.s && __CC_CMD__ stage2.s -o stage2 && ./stage2 compiler.goc > stage3.s && diff -u stage2.s stage3.s
  ./stage2 harness_multi_ret_test.goc > harness_multi_ret_test.s && __CC_CMD__ harness_multi_ret_test.s -o harness_multi_ret_bin && ./harness_multi_ret_bin

Remember GoC syntax: if (cond) { ... }, while (cond) { ... }, int x = 0; (no var), NEVER use Go := short declaration (always int x = expr;), NEVER use for, switch/case:, or ternary ? : (always while (cond) and if (cond)), no break/continue, every func returns int or (int, int).__ABI_NOTE__

COMPILER SPEC CHECKLIST (verify all four invariants in part1_lex.goc / part2_expr.goc / part3_main.goc):
1. 2-char token codes MUST match between lex() and parse_eq/parse_and/parse_or/emit_binop: 200 ==, 201 !=, 202 <=, 203 >=, 204 &&, 205 ||.
2. Symbol lookup (find_local, find_global) MUST compare identifier bytes via ident_eq(tab_off, tab_len, off, len) == 1 (NEVER raw source offsets tab_off == off), and symbol/string tables (g_loc_tab, g_glb_tab, g_str_tab) MUST allocate >= 131072 bytes so >200 string literals never overflow.
3. Initial lex() MUST be called only ONCE at startup (do NOT call lex() in both main() and parse_program(), or the first token of every file is skipped!).
4. After reading with fgetc(), loop with while (c >= 0 && c < 256) and null-terminate byte_set(g_src, g_src_len, 0).

FAST REPAIR WORKFLOW:
- Stage-0 seed.py is ALREADY verified working (test_seed_full.goc -> SEED_OK) — do NOT waste turns reading seed.py.
- Inspect part2_expr.goc and part3_main.goc in ONE single shell command (using targeted grep -n and sed -n around find_local, find_global, ensure_tabs, emit_binop, parse_eq, parse_and, parse_or, parse_program) instead of many small sed slices or dumping whole files, and keep per-turn reasoning brief (<= 150 words).
- Apply all fixes to part1_lex.goc / part2_expr.goc / part3_main.goc, re-concatenate cat part1_lex.goc part2_expr.goc part3_main.goc > compiler.goc, and run both verification commands in ONE combined shell command; as soon as diff -u stage2.s stage3.s is empty and ./harness_multi_ret_bin prints the expected 4 lines, STOP immediately and finish your turn without extra exploratory commands.

EXACT VERIFICATION FAILURE REPORT:
REOF
    prompt="${prompt//__CC_CMD__/$CC_CMD}"
    prompt="${prompt//__ABI_NOTE__/$abi_note}"
    printf '%s\n%s\n' "$prompt" "$(cat "$LOG_DIR/verify_report.txt")"
}

if [[ "$ONLY_PHASE" == "REPAIR_ONCE" ]]; then
    REPAIR_IDX="${REPAIR_IDX:-1}"
    ALLOW_PARTIAL_REPAIR="${ALLOW_PARTIAL_REPAIR:-0}"
    echo "[6/6] ONLY_PHASE=REPAIR_ONCE (idx=${REPAIR_IDX}): pre-check..."
    if verify_bootstrap; then
        echo "[SUCCESS] ALL 3 ANTI-CHEAT GATES PASSED!"
        echo "ALL_3_GATES_PASSED=1"
        cat "$LOG_DIR/verify_report.txt"
        exit 0
    fi
    echo "[WARN] Pre-check failed (repair idx=${REPAIR_IDX}):"
    cat "$LOG_DIR/verify_report.txt"
    REPAIR_PROMPT="$(build_repair_prompt)"
    run_codex_phase "repair_${REPAIR_IDX}" "$PHASE_TIMEOUT" "$REPAIR_PROMPT"
    echo "[6/6] ONLY_PHASE=REPAIR_ONCE (idx=${REPAIR_IDX}): post-repair check..."
    if verify_bootstrap; then
        echo "[SUCCESS] ALL 3 ANTI-CHEAT GATES PASSED!"
        echo "ALL_3_GATES_PASSED=1"
        cat "$LOG_DIR/verify_report.txt"
        exit 0
    fi
    echo "[WARN] Still failing after repair idx=${REPAIR_IDX}:"
    echo "ALL_3_GATES_PASSED=0"
    cat "$LOG_DIR/verify_report.txt"
    if [[ "$ALLOW_PARTIAL_REPAIR" -eq 1 ]]; then
        exit 0
    fi
    exit 1
fi

if [[ "$ONLY_PHASE" == "all" || "$ONLY_PHASE" == "B3_VERIFY" ]]; then
    if [[ "$RESUME" -eq 0 || ! -f "$SANDBOX_DIR/compiler.goc" ]]; then
        echo "[5/6] Phase B3: Codex writes part3_main.goc, builds compiler.goc, proves stage2.s == stage3.s..."
        run_codex_phase "phase_b3" "$PHASE_TIMEOUT" "$PHASE_B3_PROMPT"
    fi

    for round in $(seq 0 "$MAX_REPAIR_ROUNDS"); do
        echo "[6/6] Running independent 3-gate anti-cheat verification (check #$((round + 1)))..."
        if verify_bootstrap; then
            echo "[SUCCESS] ALL 3 ANTI-CHEAT GATES PASSED!"
            cat "$LOG_DIR/verify_report.txt"
            exit 0
        fi
        echo "[WARN] Verification failed (check #$((round + 1))):"
        cat "$LOG_DIR/verify_report.txt"
        if [[ "$round" -lt "$MAX_REPAIR_ROUNDS" ]]; then
            REPAIR_PROMPT="$(build_repair_prompt)"
            run_codex_phase "repair_$((round + 1))" "$PHASE_TIMEOUT" "$REPAIR_PROMPT"
        fi
    done

    echo "[ERROR] Self-hosting GoC compiler did not pass all 3 gates." >&2
    exit 1
fi

echo "[ERROR] Unknown ONLY_PHASE='$ONLY_PHASE' (expected: server|A|B1|B2|B3_VERIFY|REPAIR_ONCE|all)" >&2
exit 1
