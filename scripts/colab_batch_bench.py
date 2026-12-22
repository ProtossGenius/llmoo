#!/usr/bin/env python3
"""
Batched >=24GB VRAM Google Colab (Google AI Ultra) CUDA build, test & physical-wall benchmark runner.

Features:
  1. Verifies NVIDIA GPU >=22 GiB VRAM (L4 24GB / A100) and prints exact hardware spec.
  2. Manages a 25-day auto-expiring model cache in Google Drive (/content/drive/MyDrive/llmoo_models_25d)
     with automatic fallback to /content/llmoo_models_25d if Drive is not mounted.
  3. Builds llmoo with -DLLMOO_BACKEND=CUDA (Ninja Release) and runs full CTest on Linux CUDA.
  4. Builds llama-bench reference once and benchmarks a batched suite of 2025-2026 architectures
     fitting 100% in 24GB VRAM (Qwen2.5-0.5B Q8_0, Llama-3.2-3B Q8_0, Gemma-3-4B Q8_0,
     Qwen3-8B Q4_K_M, DeepSeek-R1-Distill-Qwen-14B Q4_K_M) against physical-wall Roofline limits.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

WORK_DIR = Path("/content/llmoo")
SRC_TAR  = Path("/content/llmoo_src.tar.gz")
DRIVE_CACHE = Path("/content/drive/MyDrive/llmoo_models_25d")
LOCAL_CACHE = Path("/content/llmoo_models_25d")
RETENTION_DAYS = 25

MODELS = [
    {
        "name": "Qwen2.5-0.5B-Instruct-Q8_0",
        "arch": "qwen2",
        "filename": "qwen2.5-0.5b-instruct-q8_0.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf",
        "prompt": "The capital of France is",
    },
    {
        "name": "Llama-3.2-3B-Instruct-Q8_0",
        "arch": "llama",
        "filename": "Llama-3.2-3B-Instruct-Q8_0.gguf",
        "url": "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q8_0.gguf",
        "prompt": "The capital of France is",
    },
    {
        "name": "Qwen3-8B-Q4_K_M",
        "arch": "qwen3",
        "filename": "Qwen3-8B-Q4_K_M.gguf",
        "url": "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
        "prompt": "The capital of France is",
    },
    {
        "name": "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M",
        "arch": "qwen2",
        "filename": "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        "prompt": "The capital of France is",
    },
]


def run(cmd, cwd=None, check=True, capture=False):
    print(f"\n$ {cmd}", flush=True)
    res = subprocess.run(
        cmd,
        shell=True,
        cwd=str(cwd) if cwd else None,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )
    if capture and res.stdout:
        print(res.stdout, flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")
    return res


def check_gpu():
    out = run(
        "nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader",
        capture=True,
    ).stdout.strip()
    print(f"[GPU] {out}", flush=True)
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    name = parts[0]
    mem_mb = int(re.findall(r"\d+", parts[1])[0])
    cc = parts[3] if len(parts) > 3 else "unknown"
    print(f"[GPU] Detected {name} ({mem_mb} MiB, sm_{cc.replace('.', '')})", flush=True)
    if mem_mb < 22000:
        print(f"[WARN] GPU VRAM {mem_mb} MiB < 22000 MiB (24GB target)!", flush=True)
    return {"name": name, "vram_mib": mem_mb, "compute_cap": cc}


def prepare_cache_dir():
    if Path("/content/drive/MyDrive").exists():
        cache_dir = DRIVE_CACHE
        print(f"[CACHE] Using Google Drive cache: {cache_dir}", flush=True)
    else:
        cache_dir = LOCAL_CACHE
        print(f"[CACHE] Google Drive not mounted; using local cache: {cache_dir}", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    now = time.time()
    cutoff = RETENTION_DAYS * 86400
    pruned = 0
    for f in cache_dir.iterdir():
        if f.is_file():
            age_s = now - f.stat().st_mtime
            if age_s > cutoff:
                print(f"[CACHE] Pruning expired file ({age_s / 86400:.1f}d old): {f.name}", flush=True)
                f.unlink(missing_ok=True)
                pruned += 1
    print(f"[CACHE] Retention check complete ({RETENTION_DAYS}d TTL, pruned={pruned}).", flush=True)
    return cache_dir


def download_model(cache_dir: Path, spec: dict) -> Path:
    dst = cache_dir / spec["filename"]
    if dst.exists() and dst.stat().st_size > 10_000_000:
        os.utime(dst, None)  # Refresh mtime on access
        print(f"[MODEL] Cache hit: {dst} ({dst.stat().st_size / (1024**3):.2f} GiB)", flush=True)
        return dst
    tmp = cache_dir / (spec["filename"] + ".part")
    print(f"[MODEL] Downloading {spec['name']} -> {dst} ...", flush=True)
    t0 = time.time()
    run(f'curl -L --fail --retry 3 --retry-delay 2 -o "{tmp}" "{spec["url"]}"')
    tmp.replace(dst)
    print(f"[MODEL] Downloaded {dst.name} ({dst.stat().st_size / (1024**3):.2f} GiB) in {time.time() - t0:.1f}s", flush=True)
    return dst


def extract_and_build_llmoo():
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)
    with tarfile.open(SRC_TAR, "r:gz") as tf:
        tf.extractall(WORK_DIR)

    # Ensure ninja is available
    if shutil.which("ninja") is None:
        run("apt-get update -qq && apt-get install -y -qq ninja-build > /dev/null")

    run(
        "cmake -B build_cuda -GNinja -DCMAKE_BUILD_TYPE=Release "
        "-DLLMOO_BACKEND=CUDA -DLLMOO_BUILD_TESTS=ON -DLLMOO_BUILD_APPS=ON -DLLMOO_BUILD_SERVER=ON",
        cwd=WORK_DIR,
    )
    run("cmake --build build_cuda -j", cwd=WORK_DIR)
    run("ctest --test-dir build_cuda --output-on-failure", cwd=WORK_DIR)


def ensure_llama_bench():
    lb_dir = Path("/content/llama.cpp")
    lb_bin = lb_dir / "build/bin/llama-bench"
    if lb_bin.exists():
        return lb_bin
    try:
        if not lb_dir.exists():
            run("git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp")
        run(
            "cmake -B build -GNinja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON "
            "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF",
            cwd=lb_dir,
        )
        run("cmake --build build --target llama-bench -j", cwd=lb_dir)
        return lb_bin if lb_bin.exists() else None
    except Exception as ex:
        print(f"[WARN] llama-bench build skipped: {ex}", flush=True)
        return None


def parse_bench_output(text: str) -> dict:
    res = {}
    for key in [
        "BACKEND", "PHYS_WALL_BW_GBPS", "PEAK_BW_GBPS", "COMPUTE_TFLOPS",
        "ACTIVE_BYTES_PER_TOK", "THEO_PREFILL_ROOFLINE_TPS", "THEO_DECODE_WALL_TPS",
        "PREFILL_TPS", "PREFILL_WALL_PCT", "DECODE_TPS", "DECODE_WALL_PCT",
    ]:
        m = re.search(rf"{key}=([^\s]+)", text)
        if m:
            res[key] = m.group(1)
    return res


def parse_llama_bench(text: str) -> dict:
    res = {}
    for line in text.splitlines():
        if "| pp512 " in line:
            m = re.search(r"\|\s*([0-9]+\.[0-9]+)\s*±", line)
            if m:
                res["llama_pp512_tps"] = float(m.group(1))
        if "| tg128 " in line:
            m = re.search(r"\|\s*([0-9]+\.[0-9]+)\s*±", line)
            if m:
                res["llama_tg128_tps"] = float(m.group(1))
    return res


def main():
    t_start = time.time()
    gpu = check_gpu()
    cache_dir = prepare_cache_dir()
    extract_and_build_llmoo()
    llama_bench = ensure_llama_bench()

    results = []
    for spec in MODELS:
        entry = {"name": spec["name"], "arch": spec["arch"], "status": "ok"}
        try:
            mpath = download_model(cache_dir, spec)
            entry["file_gib"] = round(mpath.stat().st_size / (1024**3), 2)

            v = run(
                f'./build_cuda/verify_qwen "{mpath}" "{spec["prompt"]}" 16',
                cwd=WORK_DIR,
                check=False,
                capture=True,
            )
            entry["verify_rc"] = v.returncode
            entry["verify_tail"] = "\n".join(v.stdout.strip().splitlines()[-6:])

            b = run(
                f'./build_cuda/bench_llmoo "{mpath}" 512 128 3',
                cwd=WORK_DIR,
                check=False,
                capture=True,
            )
            entry["bench_rc"] = b.returncode
            entry.update(parse_bench_output(b.stdout))

            if llama_bench is not None:
                lb = run(
                    f'"{llama_bench}" -m "{mpath}" -p 512 -n 128 -fa 1 -r 3',
                    check=False,
                    capture=True,
                )
                entry.update(parse_llama_bench(lb.stdout))
        except Exception as ex:
            entry["status"] = f"error: {ex}"
        results.append(entry)

    summary = {
        "gpu": gpu,
        "elapsed_sec": round(time.time() - t_start, 1),
        "cache_dir": str(cache_dir),
        "results": results,
    }
    print("\n=== COLAB_BENCH_JSON_BEGIN ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=== COLAB_BENCH_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
