#!/usr/bin/env python3
"""
Google Colab TPU Benchmark Runner for llmoo (LLMOO_BACKEND_TPU / OpenXLA PJRT).

IMPORTANT SAFETY RULE:
  This script NEVER allocates or creates a new Colab session (never runs
  `colab new` or `colab run`). You MUST pass `-s <existing_session>` referring
  to an already-running Colab TPU session that you manually allocated.

Example:
  python3 scripts/colab_tpu_bench.py -s my-tpu-session \\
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


def verify_existing_session(session_name: str) -> None:
    """Verify via `colab sessions` that `session_name` already exists. Never allocates."""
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

    # Match session name as an exact token/cell in `colab sessions` table output
    found = False
    for line in output.splitlines():
        # Strip ANSI escape codes if any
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
    sys.exit(3)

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

def run_exe(args):
    print("$ " + " ".join(str(a) for a in args), flush=True)
    p = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout, flush=True)
    return p

summary = {{"libtpu": libtpu_path, "model": str(MODEL_PATH), "dtype": {tpu_dtype!r}}}

if llmoo_bin is not None:
    r = run_exe([str(llmoo_bin), "-m", str(MODEL_PATH), {prompt!r}])
    summary["llmoo_rc"] = r.returncode
elif verify_bin is not None:
    r = run_exe([str(verify_bin), str(MODEL_PATH), {prompt!r}, "32"])
    summary["verify_rc"] = r.returncode

if bench_bin is None:
    print("[REMOTE][ERROR] bench_llmoo executable not found inside uploaded package.", file=sys.stderr)
    sys.exit(4)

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
    sys.exit(b.returncode)
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Attach to an EXISTING user-allocated Google Colab TPU session, upload the Linux TPU "
            "llmoo package + stories260K.bin, auto-detect libtpu.so, and report TPU Roofline % "
            "of physical wall. NEVER allocates a new Colab session."
        )
    )
    parser.add_argument(
        "-s", "--session",
        required=True,
        help="Name of an EXISTING Colab TPU session (verified via `colab sessions`; never auto-allocated).",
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
        help="Timeout in seconds for `colab exec` (default: 300).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify session & local files and print commands without uploading or executing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # 1. Verify existing session ONLY — never allocate!
    verify_existing_session(args.session)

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
        print("[DRY-RUN] Verified session and files. Planned operations:")
        for local_p, remote_p in uploads:
            print(f"  colab upload -s {args.session} {local_p} {remote_p}")
        print(f"  colab exec -s {args.session} --timeout {args.timeout} --file <remote_tpu_bench.py>")
        return 0

    # 3. Create remote directory and upload binary + model (+ tokenizer.bin)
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

    # 4. Execute remote benchmark script
    with tempfile.NamedTemporaryFile("w", suffix="_tpu_bench.py", delete=False) as tf:
        tf.write(remote_script)
        script_path = Path(tf.name)

    try:
        print(f"[TPU Bench] Executing TPU benchmark on session '{args.session}' ...", flush=True)
        ex = run_cmd(
            ["colab", "exec", "-s", args.session, "--timeout", str(args.timeout), "--file", str(script_path)],
            capture=True,
        )
        print(ex.stdout or "", flush=True)
        if ex.returncode != 0:
            return ex.returncode

        m = re.search(
            r"=== COLAB_TPU_BENCH_JSON_BEGIN ===\s*(\{.*?\})\s*=== COLAB_TPU_BENCH_JSON_END ===",
            ex.stdout or "",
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
    finally:
        script_path.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
