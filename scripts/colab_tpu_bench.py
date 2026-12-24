#!/usr/bin/env python3
"""
Google Colab TPU Benchmark Runner for llmoo (LLMOO_BACKEND_TPU / OpenXLA PJRT).

IMPORTANT SAFETY RULE:
  This script NEVER allocates or creates a new Colab session (never runs
  `colab new` or `colab run`, and never calls `colab stop` or edits
  `~/.config/colab-cli/sessions.json`). You MUST pass `-s <existing_session>`
  referring to an already-running Colab TPU session — either a locally tracked
  `colab-cli` session or a live `[?]` server-side Web UI assignment.

Example:
  python3 scripts/colab_tpu_bench.py -s tpu-v5e1-s-r-usw4a0-33577pbpjsw2b \\
      --binary dist/releases/llmoo-linux-x86_64-tpu.tar.gz
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


DEFAULT_BINARY = "dist/releases/llmoo-linux-x86_64-tpu.tar.gz"
DEFAULT_MODEL = "web/assets/llama2c/stories260K.bin"
DEFAULT_REMOTE_DIR = "/content/llmoo_tpu_bench"


def run_cmd(cmd: list[str], capture: bool = True, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        check=check,
    )


def find_colab_python() -> str | None:
    """Find the Python interpreter hosting `colab_cli` (via `colab` shebang or current interpreter)."""
    try:
        import colab_cli  # noqa: F401
        return sys.executable
    except Exception:
        pass
    colab_bin = shutil.which("colab")
    if colab_bin:
        try:
            with open(colab_bin, "r", encoding="utf-8", errors="ignore") as f:
                first = f.readline().strip()
            if first.startswith("#!"):
                interp = first[2:].strip().split()[0]
                if interp and os.path.isfile(interp):
                    return interp
        except Exception:
            pass
    default_uv = Path.home() / ".local/share/uv/tools/google-colab-cli/bin/python"
    if default_uv.is_file():
        return str(default_uv)
    return None


def resolve_existing_session(session_name: str) -> tuple[str, dict[str, str]]:
    """Verify `session_name` already exists as either a local session or a `[?]` server assignment.

    Returns (mode, info):
      - ("api", {"endpoint": ..., "variant": ..., "accelerator": ..., "python": ...})
        when attached via `colab_cli.common.state.client.list_assignments()` (works for `[?]` Web-UI sessions!).
      - ("cli", {"session": session_name})
        when verified in `colab sessions` CLI output and `colab_cli` Python API is unavailable.

    STRICT POLICY: Never allocates a new session (`colab new` / `colab run`), never stops sessions,
    and never modifies `~/.config/colab-cli/sessions.json`.
    """
    colab_py = find_colab_python()
    if colab_py is not None:
        probe_code = """
import json, sys
from colab_cli.common import state
target = sys.argv[1]
assignments = state.client.list_assignments()
items = []
matched = None
for a in assignments:
    ep = getattr(a, "endpoint", "") or ""
    var = str(getattr(a, "variant", ""))
    acc = str(getattr(a, "accelerator", ""))
    items.append({"endpoint": ep, "variant": var, "accelerator": acc})
    if ep == target:
        matched = {"endpoint": ep, "variant": var, "accelerator": acc}
# Also check local sessions.json read-only mapping (name -> endpoint)
if matched is None:
    try:
        sess = state.load_sessions()
        if target in sess:
            ep = getattr(sess[target], "endpoint", "") or ""
            for it in items:
                if it["endpoint"] == ep:
                    matched = it
                    break
            if matched is None and ep:
                matched = {"endpoint": ep, "variant": str(getattr(sess[target], "variant", "")),
                           "accelerator": str(getattr(sess[target], "accelerator", ""))}
    except Exception:
        pass
print(json.dumps({"matched": matched, "assignments": items}))
"""
        res = run_cmd([colab_py, "-c", probe_code, session_name], capture=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            try:
                payload = json.loads(res.stdout.strip().splitlines()[-1])
                matched = payload.get("matched")
                if matched:
                    print(
                        f"[TPU Bench] Verified existing live Colab assignment: "
                        f"{matched['endpoint']} (variant={matched.get('variant')}, "
                        f"accelerator={matched.get('accelerator')})",
                        flush=True,
                    )
                    matched["python"] = colab_py
                    return "api", matched
                active = payload.get("assignments") or []
                active_str = "\n".join(
                    f"  - {x['endpoint']} (variant={x['variant']}, accelerator={x['accelerator']})"
                    for x in active
                ) or "  (none)"
                print(
                    f"[ERROR] Existing Colab session/endpoint '{session_name}' was NOT found in live assignments.\n"
                    f"Live server assignments reported:\n{active_str}\n\n"
                    "Policy: This script refuses to auto-allocate Colab sessions (`colab new` / `colab run`).\n"
                    "Please allocate a Colab TPU session manually (e.g., via Google Colab UI with a TPU runtime)\n"
                    "and re-run with `-s <existing_endpoint_or_session>`.",
                    file=sys.stderr,
                )
                sys.exit(2)
            except json.JSONDecodeError:
                pass

    # Fallback: verify via `colab sessions` CLI output
    if shutil.which("colab") is None:
        print(
            "[ERROR] `colab` CLI was not found on PATH.\n"
            "Install Colab CLI, manually allocate a Google Colab TPU runtime, and re-run:\n"
            f"  {sys.argv[0]} -s {session_name}",
            file=sys.stderr,
        )
        sys.exit(2)

    res = run_cmd(["colab", "sessions"], capture=True, check=False)
    output = (res.stdout or "").strip()
    if res.returncode != 0:
        print(
            f"[ERROR] `colab sessions` failed (exit {res.returncode}):\n{output}\n\n"
            "This script will NOT allocate a new Colab session automatically.\n"
            "Please allocate a Colab TPU session manually and re-run with `-s <session>`.",
            file=sys.stderr,
        )
        sys.exit(2)

    found = False
    for line in output.splitlines():
        clean = re.sub(r"\x1b\[[0-9;]*m", "", line)
        tokens = [t.strip() for t in re.split(r"[\s│|]+", clean) if t.strip()]
        if session_name in tokens:
            found = True
            break

    if not found:
        print(
            f"[ERROR] Existing Colab session '{session_name}' was NOT found in `colab sessions`.\n"
            "Active sessions reported:\n"
            f"{output or '  (none)'}\n\n"
            "Policy: This script refuses to auto-allocate Colab sessions (`colab new` / `colab run`).\n"
            "Please allocate a Colab TPU session manually (e.g., via Google Colab UI with a TPU runtime\n"
            "or manually running `colab new` yourself), then re-run:\n"
            f"  python3 scripts/colab_tpu_bench.py -s <your_tpu_session>",
            file=sys.stderr,
        )
        sys.exit(2)

    print(f"[TPU Bench] Verified existing Colab session: {session_name}", flush=True)
    return "cli", {"session": session_name}


def execute_via_colab_api(
    colab_py: str,
    endpoint: str,
    remote_dir: str,
    uploads: list[tuple[Path, str]],
    remote_script: str,
    timeout: float,
) -> tuple[int, str]:
    """Attach directly to an existing server-side `[?]` assignment using `colab_cli` Python API.

    Never calls `colab new`, `colab run`, or `colab stop`, and never edits `sessions.json`.
    """
    helper = """
import json, os, sys
from colab_cli.common import state
from colab_cli.state import SessionState
from colab_cli.runtime import ColabRuntime
from colab_cli.contents import ContentsClient

cfg = json.loads(sys.stdin.read())
endpoint = cfg["endpoint"]
remote_dir = cfg["remote_dir"]
uploads = cfg["uploads"]
remote_script = cfg["remote_script"]
timeout = float(cfg["timeout"])

assignments = state.client.list_assignments()
matches = [x for x in assignments if getattr(x, "endpoint", "") == endpoint]
if not matches:
    print(f"[ERROR] Live assignment '{endpoint}' disappeared before execution. Refusing to allocate.", file=sys.stderr)
    sys.exit(2)
a = matches[0]
ss = SessionState(
    name=a.endpoint,
    token=a.runtime_proxy_info.token,
    url=a.runtime_proxy_info.url,
    endpoint=a.endpoint,
)
cc = ContentsClient(ss)
rt = ColabRuntime(url=ss.url, token=ss.token, session_name=a.endpoint)

# 1. Ensure remote working directory exists
rt.execute_code(f"import pathlib; pathlib.Path({remote_dir!r}).mkdir(parents=True, exist_ok=True)", timeout=60)

# 2. Upload files via ContentsClient (path relative to `/` without leading `/`)
for local_p, remote_p in uploads:
    rel_p = remote_p.lstrip("/")
    print(f"[TPU Bench] Uploading {local_p} -> {endpoint}:{remote_p}", flush=True)
    cc.upload(local_p, rel_p)

# 3. Execute remote benchmark script with live streaming
print(f"[TPU Bench] Executing TPU benchmark on live assignment '{endpoint}' ...", flush=True)
had_error = False
def _hook(out):
    global had_error
    otype = out.get("output_type", "")
    if otype == "stream":
        text = out.get("text", "")
        if out.get("name") == "stderr":
            sys.stderr.write(text)
            sys.stderr.flush()
        else:
            sys.stdout.write(text)
            sys.stdout.flush()
    elif otype == "error":
        had_error = True
        tb = "\\n".join(out.get("traceback", []))
        print(tb or f"{out.get('ename')}: {out.get('evalue')}", file=sys.stderr, flush=True)
    elif otype in ("execute_result", "display_data"):
        data = out.get("data", {})
        if "text/plain" in data:
            print(data["text/plain"], flush=True)

rt.execute_code(remote_script, output_hook=_hook, timeout=timeout)
sys.stdout.flush()
sys.stderr.flush()
for _m in ("close", "disconnect"):
    if hasattr(rt, _m):
        try:
            getattr(rt, _m)()
        except Exception:
            pass
os._exit(1 if had_error else 0)
"""
    payload = json.dumps({
        "endpoint": endpoint,
        "remote_dir": remote_dir,
        "uploads": [[str(lp), rp] for lp, rp in uploads],
        "remote_script": remote_script,
        "timeout": timeout,
    })
    proc = subprocess.Popen(
        [colab_py, "-u", "-c", helper],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(payload)
    proc.stdin.close()
    chunks: list[str] = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        chunks.append(line)
    rc = proc.wait()
    return rc, "".join(chunks)


def build_remote_runner_script(
    remote_dir: str,
    binary_filename: str,
    model_filename: str,
    prompt: str,
    n_prompt: int,
    n_gen: int,
    runs: int,
    tpu_dtype: str,
) -> str:
    return f"""import glob, json, os, re, shutil, subprocess, sys, tarfile
from pathlib import Path

REMOTE_DIR = Path({remote_dir!r})
BIN_ARC = REMOTE_DIR / {binary_filename!r}
MODEL_PATH = REMOTE_DIR / {model_filename!r}
EXTRACT_DIR = REMOTE_DIR / "bin_pkg"

def detect_libtpu():
    candidates = []
    for env_k in ("LLMOO_PJRT_PLUGIN_PATH", "TPU_LIBRARY_PATH"):
        v = os.environ.get(env_k, "").strip()
        if v:
            candidates.append(v)
    try:
        import libtpu
        if hasattr(libtpu, "get_library_path"):
            p = libtpu.get_library_path()
            if p:
                candidates.append(str(p))
    except Exception:
        pass
    candidates.extend(["/lib/libtpu.so", "/usr/lib/libtpu.so", "/usr/local/lib/libtpu.so"])
    for pat in (
        "/usr/local/lib/python*/dist-packages/libtpu/libtpu.so",
        "/usr/lib/python*/dist-packages/libtpu/libtpu.so",
        "/usr/local/lib/python*/site-packages/libtpu/libtpu.so",
        "/usr/lib/python*/site-packages/libtpu/libtpu.so",
    ):
        candidates.extend(sorted(glob.glob(pat)))
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return ""

libtpu_path = detect_libtpu()
print(f"[REMOTE] Detected libtpu.so: {{libtpu_path or 'NOT FOUND'}}", flush=True)
if not libtpu_path:
    print("[REMOTE][ERROR] No libtpu.so found on this Colab VM! Ensure the session is a TPU runtime.", file=sys.stderr)
    raise RuntimeError("No libtpu.so found on Colab VM")

if EXTRACT_DIR.exists():
    shutil.rmtree(EXTRACT_DIR)
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

if BIN_ARC.suffix in (".gz", ".tgz") or str(BIN_ARC).endswith(".tar.gz"):
    with tarfile.open(BIN_ARC, "r:*") as tf:
        tf.extractall(EXTRACT_DIR)
else:
    dst = EXTRACT_DIR / BIN_ARC.name
    shutil.copy2(BIN_ARC, dst)
    os.chmod(dst, 0o755)

def find_exe(name):
    for p in EXTRACT_DIR.rglob(name):
        if p.is_file():
            os.chmod(p, 0o755)
            return p
    return None

llmoo_bin = find_exe("llmoo")
bench_bin = find_exe("bench_llmoo")
verify_bin = find_exe("verify_qwen")
print(f"[REMOTE] Binaries: llmoo={{llmoo_bin}} bench_llmoo={{bench_bin}} verify_qwen={{verify_bin}}", flush=True)

env = os.environ.copy()
env["LLMOO_PJRT_PLUGIN_PATH"] = libtpu_path
env["LLMOO_TPU_STRICT"] = "1"
if {tpu_dtype!r}:
    env["LLMOO_TPU_DTYPE"] = {tpu_dtype!r}

def run_exe(args, cmd_timeout=180):
    print("$ " + " ".join(str(a) for a in args), flush=True)
    p = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=cmd_timeout)
    print(p.stdout, flush=True)
    return p

summary = {{"libtpu": libtpu_path, "model": str(MODEL_PATH), "dtype": {tpu_dtype!r} or "auto"}}

if llmoo_bin is not None:
    r = run_exe([str(llmoo_bin), "-m", str(MODEL_PATH), {prompt!r}])
    summary["llmoo_rc"] = r.returncode
elif verify_bin is not None:
    r = run_exe([str(verify_bin), str(MODEL_PATH), {prompt!r}, "32"])
    summary["verify_rc"] = r.returncode

if bench_bin is None:
    print("[REMOTE][ERROR] bench_llmoo executable not found inside uploaded package.", file=sys.stderr)
    raise RuntimeError("bench_llmoo executable not found inside uploaded package")

b = run_exe([str(bench_bin), str(MODEL_PATH), str({n_prompt}), str({n_gen}), str({runs})])
summary["bench_rc"] = b.returncode
for key in (
    "BACKEND", "PHYS_WALL_BW_GBPS", "PEAK_BW_GBPS", "COMPUTE_TFLOPS",
    "ACTIVE_BYTES_PER_TOK", "THEO_PREFILL_ROOFLINE_TPS", "THEO_DECODE_WALL_TPS",
    "PREFILL_TPS", "PREFILL_WALL_PCT", "DECODE_TPS", "DECODE_WALL_PCT",
):
    m = re.search(rf"{{key}}=([^\\s]+)", b.stdout)
    if m:
        summary[key] = m.group(1)

print("=== COLAB_TPU_BENCH_JSON_BEGIN ===", flush=True)
print(json.dumps(summary, indent=2), flush=True)
print("=== COLAB_TPU_BENCH_JSON_END ===", flush=True)
if b.returncode != 0:
    raise RuntimeError(f"bench_llmoo exited with code {{b.returncode}}")
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Attach to an EXISTING user-allocated Google Colab TPU session (local or `[?]` Web-UI "
            "assignment), upload the Linux TPU llmoo package + model, auto-detect libtpu.so, and "
            "report TPU Roofline % of physical wall. NEVER allocates or stops a Colab session."
        )
    )
    parser.add_argument(
        "-s", "--session",
        required=True,
        help="Name or live endpoint of an EXISTING Colab TPU session (never auto-allocated).",
    )
    parser.add_argument(
        "--binary",
        default=DEFAULT_BINARY,
        help=f"Path to Linux x86_64 TPU tarball or bench_llmoo binary (default: {DEFAULT_BINARY}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Path to model file to benchmark (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--prompt",
        default="Once upon a time",
        help="Prompt string for generation verification (default: 'Once upon a time').",
    )
    parser.add_argument("--prompt-len", type=int, default=128, help="Prefill prompt length (default: 128).")
    parser.add_argument("--gen-len", type=int, default=64, help="Decode token count (default: 64).")
    parser.add_argument("--runs", type=int, default=3, help="Benchmark repeat runs (default: 3).")
    parser.add_argument(
        "--dtype",
        choices=["", "f32", "bf16"],
        default="",
        help="Optional LLMOO_TPU_DTYPE override (f32 or bf16).",
    )
    parser.add_argument(
        "--remote-dir",
        default=DEFAULT_REMOTE_DIR,
        help=f"Remote working directory on Colab VM (default: {DEFAULT_REMOTE_DIR}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Timeout in seconds for remote execution (default: 300).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify session & local files and print planned operations without uploading or executing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # 1. Verify existing session/assignment ONLY — never allocate!
    mode, info = resolve_existing_session(args.session)

    # 2. Validate local artifacts exist
    binary_path = Path(args.binary)
    model_path = Path(args.model)
    if not binary_path.is_file():
        print(f"[ERROR] TPU binary/tarball not found: {binary_path}", file=sys.stderr)
        return 2
    if not model_path.is_file():
        print(f"[ERROR] Model file not found: {model_path}", file=sys.stderr)
        return 2

    tokenizer_path = model_path.parent / "tokenizer.bin"
    uploads: list[tuple[Path, str]] = [
        (binary_path, f"{args.remote_dir}/{binary_path.name}"),
        (model_path, f"{args.remote_dir}/{model_path.name}"),
    ]
    if tokenizer_path.is_file():
        uploads.append((tokenizer_path, f"{args.remote_dir}/tokenizer.bin"))

    remote_script = build_remote_runner_script(
        remote_dir=args.remote_dir,
        binary_filename=binary_path.name,
        model_filename=model_path.name,
        prompt=args.prompt,
        n_prompt=args.prompt_len,
        n_gen=args.gen_len,
        runs=args.runs,
        tpu_dtype=args.dtype,
    )

    if args.dry_run:
        print(f"[DRY-RUN] Verified existing session (mode={mode}) and local files. Planned operations:")
        for local_p, remote_p in uploads:
            if mode == "api":
                print(f"  ContentsClient.upload({local_p} -> {info['endpoint']}:{remote_p})")
            else:
                print(f"  colab upload -s {args.session} {local_p} {remote_p}")
        if mode == "api":
            print(f"  ColabRuntime({info['endpoint']}).execute_code(<remote_tpu_bench.py>, timeout={args.timeout})")
        else:
            print(f"  colab exec -s {args.session} --timeout {args.timeout} --file <remote_tpu_bench.py>")
        return 0

    stdout_text = ""
    rc = 0
    if mode == "api":
        rc, stdout_text = execute_via_colab_api(
            colab_py=info["python"],
            endpoint=info["endpoint"],
            remote_dir=args.remote_dir,
            uploads=uploads,
            remote_script=remote_script,
            timeout=args.timeout,
        )
        if rc != 0:
            return rc
    else:
        # Fallback CLI mode
        prep = run_cmd(
            [
                "colab", "exec", "-s", args.session, "--timeout", "60",
                f"import pathlib; pathlib.Path({args.remote_dir!r}).mkdir(parents=True, exist_ok=True)",
            ],
            capture=True,
        )
        if prep.returncode != 0:
            print(f"[ERROR] Failed creating remote dir {args.remote_dir}:\n{prep.stdout}", file=sys.stderr)
            return prep.returncode

        for local_p, remote_p in uploads:
            print(f"[TPU Bench] Uploading {local_p} -> {args.session}:{remote_p}", flush=True)
            up = run_cmd(["colab", "upload", "-s", args.session, str(local_p), remote_p], capture=True)
            if up.returncode != 0:
                print(f"[ERROR] Upload failed for {local_p}:\n{up.stdout}", file=sys.stderr)
                return up.returncode

        with tempfile.NamedTemporaryFile("w", suffix="_tpu_bench.py", delete=False) as tf:
            tf.write(remote_script)
            script_path = Path(tf.name)
        try:
            print(f"[TPU Bench] Executing TPU benchmark on session '{args.session}' ...", flush=True)
            ex = run_cmd(
                ["colab", "exec", "-s", args.session, "--timeout", str(args.timeout), "--file", str(script_path)],
                capture=True,
            )
            stdout_text = ex.stdout or ""
            print(stdout_text, flush=True)
            if ex.returncode != 0:
                return ex.returncode
        finally:
            script_path.unlink(missing_ok=True)

    m = re.search(
        r"=== COLAB_TPU_BENCH_JSON_BEGIN ===\s*(\{.*?\})\s*=== COLAB_TPU_BENCH_JSON_END ===",
        stdout_text,
        re.DOTALL,
    )
    if m:
        data = json.loads(m.group(1))
        print("\n================= TPU Roofline Summary =================")
        print(f"  Session          : {args.session}")
        print(f"  PJRT Plugin      : {data.get('libtpu', 'unknown')}")
        print(f"  Backend          : {data.get('BACKEND', 'TPU')}")
        print(f"  Peak / Sust BW   : {data.get('PEAK_BW_GBPS', '?')} / {data.get('PHYS_WALL_BW_GBPS', '?')} GB/s")
        print(f"  Compute Roof     : {data.get('COMPUTE_TFLOPS', '?')} TFLOPS")
        print(f"  Prefill TPS      : {data.get('PREFILL_TPS', '?')} tok/s "
              f"(Roofline: {data.get('THEO_PREFILL_ROOFLINE_TPS', '?')} tok/s -> {data.get('PREFILL_WALL_PCT', '?')})")
        print(f"  Decode TPS       : {data.get('DECODE_TPS', '?')} tok/s "
              f"(Phys Wall: {data.get('THEO_DECODE_WALL_TPS', '?')} tok/s -> {data.get('DECODE_WALL_PCT', '?')})")
        print("========================================================")

    return 0


if __name__ == "__main__":
    sys.exit(main())
