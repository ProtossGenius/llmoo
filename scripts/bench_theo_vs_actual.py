#!/usr/bin/env python3
"""
bench_theo_vs_actual.py — Theoretical Roofline Wall vs Actual Compiled Artifact Benchmark

Workflow:
  1. Compiles a model with `llmoo compile` (or uses an existing `--artifact <file.llmooc>`).
  2. Parses `llmoo info --json <artifact>` for theoretical Roofline Prefill/Decode limits,
     compile time, backend/mode/opt level, and VRAM/RAM + KV memory breakdown.
  3. Runs actual Prefill & Decode benchmarks on the compiled `.llmooc` artifact (measuring
     artifact load time to prove compile-skip speedup + zero regression).
  4. Optionally compares against uncompiled cold startup (`bench_llmoo`) on the raw model.
  5. Renders a Markdown and/or ASCII comparison table (plus optional JSON report).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class BenchRow:
    model: str
    artifact_path: str
    backend: str = "unknown"
    mode: str = "single-gpu"
    opt_level: str = "cold"
    compile_ms: float = 0.0
    artifact_load_ms: float = 0.0
    uncompiled_load_ms: Optional[float] = None
    uncompiled_prefill_tps: Optional[float] = None
    uncompiled_decode_tps: Optional[float] = None
    theo_prefill_tps: float = 0.0
    actual_prefill_tps: float = 0.0
    prefill_eff_pct: float = 0.0
    theo_decode_sustained_tps: float = 0.0
    theo_decode_peak_tps: float = 0.0
    actual_decode_tps: float = 0.0
    decode_eff_pct: float = 0.0
    vram_bytes: int = 0
    ram_bytes: int = 0
    kv_bytes: int = 0
    weight_bytes: int = 0
    notes: str = ""
    bottleneck_diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    raw_info: Dict[str, Any] = field(default_factory=dict)


def fmt_bytes(n: int) -> str:
    if n <= 0:
        return "0 B"
    for unit, scale in [("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)]:
        if n >= scale:
            return f"{n / scale:.2f} {unit}"
    return f"{n} B"


def fmt_ms(ms: Optional[float]) -> str:
    if ms is None:
        return "N/A"
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f} s"
    return f"{ms:.1f} ms"


def run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None, timeout: int = 600) -> subprocess.CompletedProcess:
    merged_env = os.environ.copy()
    merged_env["LLMOO_NO_SERVER_PROXY"] = "1"
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=merged_env,
        timeout=timeout,
    )


def find_binary(build_dir: Optional[str], name: str) -> str:
    if build_dir:
        cand = Path(build_dir) / name
        if cand.exists():
            return str(cand)
    for d in ["build_unified", "build_mlx", "build_cpu", "build"]:
        cand = Path(d) / name
        if cand.exists():
            return str(cand)
    return name


def parse_bench_llmoo_output(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    patterns = {
        "load_ms": r"LOAD_MS=([0-9.]+)",
        "prefill_tps": r"PREFILL_TPS=([0-9.]+)",
        "decode_tps": r"DECODE_TPS=([0-9.]+)",
        "prefill_ms": r"PREFILL_MS=([0-9.]+)",
        "decode_ms": r"DECODE_MS=([0-9.]+)",
        "theo_prefill_tps": r"THEO_PREFILL_ROOFLINE_TPS=([0-9.]+)",
        "theo_decode_tps": r"THEO_DECODE_WALL_TPS=([0-9.]+)",
        "cache_bytes": r"CACHE_BYTES=([0-9]+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1))
    bm = re.search(r"BACKEND=([A-Za-z0-9_+-]+)", text)
    if bm:
        out["backend_name"] = bm.group(1)  # type: ignore[assignment]
    return out


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def get_nested(d: Dict[str, Any], *paths: str, default: Any = 0) -> Any:
    for p in paths:
        cur: Any = d
        ok = True
        for part in p.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return default


def benchmark_one(
    llmoo_bin: str,
    bench_bin: Optional[str],
    model_path: Optional[str],
    artifact_path: Optional[str],
    mode: str,
    opt_level: str,
    backend: Optional[str],
    ctx: int,
    kv_dtype: str,
    prefill_len: int,
    decode_len: int,
    runs: int,
    threads: Optional[int],
    concurrency: int,
    novel_path: Optional[str],
    compare_uncompiled: bool,
    tmp_dir: Path,
) -> BenchRow:
    env: Dict[str, str] = {}
    if backend:
        env["LLMOO_BACKEND"] = backend

    compile_ms = 0.0
    if not artifact_path:
        if not model_path:
            raise ValueError("Either --model or --artifact must be provided")
        stem = Path(model_path).stem
        out_art = tmp_dir / f"{stem}_{mode}_{opt_level}.llmooc"
        compile_cmd = [
            llmoo_bin,
            "compile",
            "-m",
            model_path,
            "-o",
            str(out_art),
            "--mode",
            mode,
            f"-Opt={opt_level}",
            "--ctx",
            str(ctx),
            "--kv-dtype",
            kv_dtype,
            "--concurrency",
            str(concurrency),
            "--yes",
        ]
        if threads is not None:
            compile_cmd += ["--threads", str(threads), "--multithread=true"]
        else:
            compile_cmd += ["--multithread=true"]
        if backend:
            compile_cmd += ["--backend", backend]
        if novel_path:
            compile_cmd += ["--novel", novel_path]

        t0 = time.perf_counter()
        proc = run_cmd(compile_cmd, env=env)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(
                f"llmoo compile failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        # In gpu-cpu or multi-machine mode, compiler may emit <base>-master.llmooc
        master_cand = out_art.with_name(out_art.stem + "-master.llmooc")
        if out_art.exists():
            artifact_path = str(out_art)
        elif master_cand.exists():
            artifact_path = str(master_cand)
        else:
            raise RuntimeError(f"Compiled artifact not found at {out_art} or {master_cand}")

    # 1. Query `llmoo info --json <artifact>`
    info_proc = run_cmd([llmoo_bin, "info", artifact_path, "--json"], env=env)
    if info_proc.returncode != 0:
        raise RuntimeError(f"llmoo info failed (rc={info_proc.returncode}): {info_proc.stderr}")
    info = extract_json_object(info_proc.stdout)

    row_model = model_path or str(
        get_nested(info, "model_path", "manifest.model_path_hint", "manifest.model_path", default=Path(artifact_path).stem)
    )
    row_backend = str(
        get_nested(
            info,
            "platform.primary_backend",
            "backend",
            "platform.backend",
            "platform_capabilities.backend_name",
            "platform.primary_device_name",
            default=backend or "auto",
        )
    )
    row_mode = str(get_nested(info, "compile_mode", "mode", default=mode))
    row_opt = str(get_nested(info, "opt_mode", "opt_level", default=opt_level))

    theo_prefill = float(
        get_nested(info, "theoretical.theo_prefill_tps", "theoretical_perf.theo_prefill_tps", "theo_prefill_tps", default=0.0)
    )
    theo_dec_sust = float(
        get_nested(
            info,
            "theoretical.theo_decode_sustained_tps",
            "theoretical_perf.theo_decode_sustained_tps",
            "theo_decode_sustained_tps",
            default=0.0,
        )
    )
    theo_dec_peak = float(
        get_nested(
            info,
            "theoretical.theo_decode_peak_tps",
            "theoretical_perf.theo_decode_peak_tps",
            "theo_decode_peak_tps",
            default=0.0,
        )
    )
    vram_bytes = int(
        get_nested(info, "theoretical.vram_used_bytes", "theoretical_perf.vram_used_bytes", "vram_used_bytes", default=0)
    )
    ram_bytes = int(
        get_nested(info, "theoretical.ram_used_bytes", "theoretical_perf.ram_used_bytes", "ram_used_bytes", default=0)
    )
    kv_bytes = int(
        get_nested(info, "theoretical.total_kv_bytes", "theoretical_perf.total_kv_bytes", "total_kv_bytes", default=0)
    )
    weight_bytes = int(
        get_nested(
            info,
            "theoretical.active_weight_bytes_per_tok",
            "theoretical_perf.active_weight_bytes_per_tok",
            "active_weight_bytes_per_tok",
            default=0,
        )
    )
    info_compile_ms = float(get_nested(info, "compile_time_ms", default=0.0))
    if compile_ms <= 0.0 and info_compile_ms > 0.0:
        compile_ms = info_compile_ms

    # 2. Run actual Prefill & Decode benchmark on the compiled artifact
    bench_art_cmd = [
        llmoo_bin,
        "run",
        artifact_path,
        "--local",
        "--benchmark-json",
        "--prefill-tokens",
        str(prefill_len),
        "-n",
        str(decode_len),
        "--runs",
        str(runs),
    ]
    if backend:
        bench_art_cmd += ["--backend", backend]
    art_proc = run_cmd(bench_art_cmd, env=env)
    if art_proc.returncode != 0:
        raise RuntimeError(
            f"Compiled artifact benchmark failed (rc={art_proc.returncode}):\nSTDOUT:\n{art_proc.stdout}\nSTDERR:\n{art_proc.stderr}"
        )
    art_metrics = extract_json_object(art_proc.stdout)
    artifact_load_ms = float(art_metrics.get("load_ms", 0.0))
    actual_prefill_tps = float(art_metrics.get("prefill_tps", 0.0))
    actual_decode_tps = float(art_metrics.get("decode_tps", 0.0))
    if art_metrics.get("backend"):
        row_backend = str(art_metrics["backend"])

    # 3. Optional comparison against uncompiled cold startup (`bench_llmoo`)
    uncomp_load_ms: Optional[float] = None
    uncomp_prefill_tps: Optional[float] = None
    uncomp_decode_tps: Optional[float] = None
    notes_parts: List[str] = []

    if compare_uncompiled and bench_bin and model_path and Path(model_path).exists():
        u_proc = run_cmd([bench_bin, model_path, str(prefill_len), str(decode_len), str(runs)], env=env)
        if u_proc.returncode == 0:
            parsed = parse_bench_llmoo_output(u_proc.stdout)
            uncomp_load_ms = parsed.get("load_ms")
            uncomp_prefill_tps = parsed.get("prefill_tps")
            uncomp_decode_tps = parsed.get("decode_tps")
            if theo_prefill <= 0.0 and parsed.get("theo_prefill_tps", 0.0) > 0.0:
                theo_prefill = parsed["theo_prefill_tps"]
            if theo_dec_sust <= 0.0 and parsed.get("theo_decode_tps", 0.0) > 0.0:
                theo_dec_sust = parsed["theo_decode_tps"]
            if uncomp_load_ms and artifact_load_ms > 0:
                notes_parts.append(f"load_speedup={uncomp_load_ms / artifact_load_ms:.2f}x")
            if uncomp_decode_tps and uncomp_decode_tps > 0:
                delta = ((actual_decode_tps - uncomp_decode_tps) / uncomp_decode_tps) * 100.0
                notes_parts.append(f"dec_vs_raw={delta:+.1f}%")
            if uncomp_prefill_tps and uncomp_prefill_tps > 0:
                delta = ((actual_prefill_tps - uncomp_prefill_tps) / uncomp_prefill_tps) * 100.0
                notes_parts.append(f"pre_vs_raw={delta:+.1f}%")

    prefill_eff = (100.0 * actual_prefill_tps / theo_prefill) if theo_prefill > 0.0 else 0.0
    decode_eff = (100.0 * actual_decode_tps / theo_dec_sust) if theo_dec_sust > 0.0 else 0.0
    raw_diags = info.get("bottleneck_diagnostics", [])
    bottleneck_diags = raw_diags if isinstance(raw_diags, list) else []

    return BenchRow(
        model=Path(row_model).name,
        artifact_path=artifact_path,
        backend=row_backend,
        mode=row_mode,
        opt_level=row_opt,
        compile_ms=compile_ms,
        artifact_load_ms=artifact_load_ms,
        uncompiled_load_ms=uncomp_load_ms,
        uncompiled_prefill_tps=uncomp_prefill_tps,
        uncompiled_decode_tps=uncomp_decode_tps,
        theo_prefill_tps=theo_prefill,
        actual_prefill_tps=actual_prefill_tps,
        prefill_eff_pct=prefill_eff,
        theo_decode_sustained_tps=theo_dec_sust,
        theo_decode_peak_tps=theo_dec_peak,
        actual_decode_tps=actual_decode_tps,
        decode_eff_pct=decode_eff,
        vram_bytes=vram_bytes,
        ram_bytes=ram_bytes,
        kv_bytes=kv_bytes,
        weight_bytes=weight_bytes,
        notes=", ".join(notes_parts),
        bottleneck_diagnostics=bottleneck_diags,
        raw_info=info,
    )


def format_table(rows: List[BenchRow], style: str = "markdown") -> str:
    headers = [
        "Model",
        "Backend / Mode",
        "Opt",
        "Compile vs Load (vs Raw)",
        "Prefill Theo vs Actual (Eff%)",
        "Decode Theo vs Actual (Eff%)",
        "VRAM / RAM / KV Memory",
    ]
    body: List[List[str]] = []
    for r in rows:
        load_cell = f"{fmt_ms(r.compile_ms)} / {fmt_ms(r.artifact_load_ms)}"
        if r.uncompiled_load_ms is not None:
            load_cell += f" (raw {fmt_ms(r.uncompiled_load_ms)})"
        prefill_cell = f"{r.theo_prefill_tps:,.1f} / {r.actual_prefill_tps:,.1f} tok/s ({r.prefill_eff_pct:.1f}%)"
        decode_cell = f"{r.theo_decode_sustained_tps:,.1f} / {r.actual_decode_tps:,.1f} tok/s ({r.decode_eff_pct:.1f}%)"
        mem_cell = f"VRAM {fmt_bytes(r.vram_bytes)} | RAM {fmt_bytes(r.ram_bytes)} | KV {fmt_bytes(r.kv_bytes)}"
        body.append([
            r.model,
            f"{r.backend} / {r.mode}",
            r.opt_level,
            load_cell,
            prefill_cell,
            decode_cell,
            mem_cell,
        ])

    widths = [max(len(headers[c]), max((len(row[c]) for row in body), default=0)) for c in range(len(headers))]

    if style == "ascii":
        sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
        lines = [sep]
        lines.append("| " + " | ".join(headers[c].ljust(widths[c]) for c in range(len(headers))) + " |")
        lines.append(sep.replace("-", "="))
        for row in body:
            lines.append("| " + " | ".join(row[c].ljust(widths[c]) for c in range(len(headers))) + " |")
        lines.append(sep)
        return "\n".join(lines)

    # Markdown table
    lines = []
    lines.append("| " + " | ".join(headers[c].ljust(widths[c]) for c in range(len(headers))) + " |")
    lines.append("| " + " | ".join("-" * widths[c] for c in range(len(headers))) + " |")
    for row in body:
        lines.append("| " + " | ".join(row[c].ljust(widths[c]) for c in range(len(headers))) + " |")
    return "\n".join(lines)


def format_gap_diagnostics(rows: List[BenchRow]) -> str:
    lines: List[str] = ["\n### Unresolvable Roofline Gap Diagnostics (from `llmoo info --json`)\n"]
    for r in rows:
        lines.append(
            f"**{r.model}** (`{r.backend} / {r.mode}`, `-Opt={r.opt_level}`) — "
            f"Prefill Eff: {r.prefill_eff_pct:.1f}% | Decode Eff: {r.decode_eff_pct:.1f}%"
        )
        diags = sorted(
            r.bottleneck_diagnostics,
            key=lambda d: (
                -float(d.get("estimated_loss_us", 0.0) or 0.0),
                bool(d.get("tunable_by_schedule", False)),
                str(d.get("category", "")),
            ),
        )
        if not diags:
            lines.append("  - (no `bottleneck_diagnostics` reported in artifact)")
            lines.append("")
            continue
        for d in diags:
            tunable = bool(d.get("tunable_by_schedule", False))
            tag = "[SCHEDULE-TUNABLE]" if tunable else "[CODE/HW - NOT TUNABLE BY SCHEDULE]"
            cat = str(d.get("category", "UNKNOWN"))
            phase = str(d.get("phase", "both"))
            ops = int(d.get("affected_ops", 0) or 0)
            loss_us = float(d.get("estimated_loss_us", 0.0) or 0.0)
            share = float(d.get("gap_share_pct", 0.0) or 0.0)
            summary = str(d.get("summary", "")).strip()
            hint = str(d.get("code_optimization_hint", "")).strip()
            lines.append(
                f"  - {tag} `{cat}` (phase={phase}, ops={ops}, est_loss={loss_us:.1f} us, gap_share={share:.1f}%)"
            )
            if summary:
                lines.append(f"    - Why: {summary}")
            if hint:
                lines.append(f"    - Fix: {hint}")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare Theoretical Roofline Wall vs Actual Compiled Artifact Performance for llmoo."
    )
    parser.add_argument("-m", "--model", action="append", default=[], help="Model path (repeatable)")
    parser.add_argument("-a", "--artifact", action="append", default=[], help="Existing .llmooc artifact path (repeatable)")
    parser.add_argument("--build-dir", default=None, help="Directory containing `llmoo` and `bench_llmoo` binaries")
    parser.add_argument("--llmoo-bin", default=None, help="Explicit path to `llmoo` binary")
    parser.add_argument("--bench-bin", default=None, help="Explicit path to `bench_llmoo` binary")
    parser.add_argument("--mode", default="single-gpu", choices=["single-gpu", "gpu-cpu", "multi-machine"])
    parser.add_argument("--opt", default="cold", choices=["cold", "hot", "ai"], help="Optimization mode")
    parser.add_argument("--backend", default=None, help="Target backend override (mlx|cuda|wgpu|cpu|auto)")
    parser.add_argument("--ctx", type=int, default=2048, help="Context length")
    parser.add_argument("--kv-dtype", default="f16", choices=["f16", "q8_0", "f32"])
    parser.add_argument("--prefill-tokens", type=int, default=128, help="Prefill tokens for benchmark")
    parser.add_argument("--decode-tokens", type=int, default=64, help="Decode tokens for benchmark")
    parser.add_argument("--runs", type=int, default=3, help="Number of timed iterations")
    parser.add_argument("--threads", type=int, default=None, help="CPU worker threads")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent stress requests")
    parser.add_argument("--novel", default=None, help="Novel text file for -Opt=hot stress test")
    parser.add_argument("--no-compare-raw", action="store_true", help="Skip raw uncompiled bench_llmoo comparison")
    parser.add_argument("--format", default="markdown", choices=["markdown", "ascii", "both"])
    parser.add_argument("--json-out", default=None, help="Write structured JSON benchmark report")
    args = parser.parse_args(argv)

    if not args.model and not args.artifact:
        parser.error("Provide at least one --model <path> or --artifact <file.llmooc>")

    llmoo_bin = args.llmoo_bin or find_binary(args.build_dir, "llmoo")
    bench_bin = args.bench_bin or find_binary(args.build_dir, "bench_llmoo")

    rows: List[BenchRow] = []
    with tempfile.TemporaryDirectory(prefix="llmoo_theo_bench_") as td:
        tmp_dir = Path(td)
        for art in args.artifact:
            rows.append(
                benchmark_one(
                    llmoo_bin=llmoo_bin,
                    bench_bin=bench_bin,
                    model_path=args.model[0] if len(args.model) == 1 else None,
                    artifact_path=art,
                    mode=args.mode,
                    opt_level=args.opt,
                    backend=args.backend,
                    ctx=args.ctx,
                    kv_dtype=args.kv_dtype,
                    prefill_len=args.prefill_tokens,
                    decode_len=args.decode_tokens,
                    runs=args.runs,
                    threads=args.threads,
                    concurrency=args.concurrency,
                    novel_path=args.novel,
                    compare_uncompiled=not args.no_compare_raw,
                    tmp_dir=tmp_dir,
                )
            )
        if not args.artifact:
            for model in args.model:
                rows.append(
                    benchmark_one(
                        llmoo_bin=llmoo_bin,
                        bench_bin=bench_bin,
                        model_path=model,
                        artifact_path=None,
                        mode=args.mode,
                        opt_level=args.opt,
                        backend=args.backend,
                        ctx=args.ctx,
                        kv_dtype=args.kv_dtype,
                        prefill_len=args.prefill_tokens,
                        decode_len=args.decode_tokens,
                        runs=args.runs,
                        threads=args.threads,
                        concurrency=args.concurrency,
                        novel_path=args.novel,
                        compare_uncompiled=not args.no_compare_raw,
                        tmp_dir=tmp_dir,
                    )
                )

    if args.format in ("markdown", "both"):
        print("\n### Theoretical Roofline vs Actual Compiled Artifact Benchmark\n")
        print(format_table(rows, "markdown"))
    if args.format in ("ascii", "both"):
        print()
        print(format_table(rows, "ascii"))

    for r in rows:
        if r.notes:
            print(f"\n[{r.model} | {r.mode} | -Opt={r.opt_level}] {r.notes}")

    print(format_gap_diagnostics(rows))

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps([asdict(r) for r in rows], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
