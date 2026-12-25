#!/usr/bin/env python3
"""
plot_vs_llamacpp.py — Publication-grade llmoo vs llama.cpp benchmark charts.

Reads one or more JSON files (default: benchmarks/vs_llamacpp_results.json)
containing an array of benchmark records with schema:
  {
    "platform": "Mac M5 Max",
    "backend": "MLX",
    "device": "Apple M5 Max (40-core GPU)",
    "model": "Gemma-3-1B-Q4_K_M",
    "model_size_gb": 0.77,
    "llmoo_commit": "b03355e",
    "llamacpp_commit": "abcdef1",
    "llamacpp_date": "2026-12-25",
    "llamacpp_flags": "-ngl 99 (best of -fa 1/-fa 0)",
    "prefill_128": {"llmoo": 20619.6, "llamacpp": 15000.0, "theo": 110000.0},
    "prefill_512": {"llmoo": 30264.5, "llamacpp": 22000.0, "theo": 110000.0},
    "decode_64":   {"llmoo": 510.1,   "llamacpp": 420.0,   "theo": 691.5}
  }

Generates two high-DPI (default 200 dpi) PNG charts:
  - prefill_vs_llamacpp.png
  - decode_vs_llamacpp.png
and optionally copies both to --extra-out-dir.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import matplotlib.lines as mlines
        import numpy as np
        return matplotlib, plt, mpatches, mlines, np
    except ImportError as exc:
        sys.stderr.write(
            f"[plot_vs_llamacpp] Missing plotting dependency: {exc}\n"
            "Install matplotlib (e.g. `python3 -m pip install matplotlib` or "
            "`uv run --with matplotlib python3 scripts/plot_vs_llamacpp.py ...`).\n"
        )
        sys.exit(1)


def fmt_tps(val: float) -> str:
    if val >= 1000.0:
        return f"{val:,.0f}"
    if val >= 100.0:
        return f"{val:.1f}"
    return f"{val:.1f}"


def fmt_ratio(llmoo_val: float, llama_val: float) -> Tuple[str, str, str, str]:
    """Return (label, facecolor, edgecolor, textcolor) for ratio badge."""
    ratio = llmoo_val / llama_val if llama_val > 0 else 0.0
    label = f"{ratio:.2f}×"
    if ratio >= 1.05:
        return label, "#DCFCE7", "#22C55E", "#14532D"
    if ratio >= 0.95:
        return label, "#F1F5F9", "#94A3B8", "#334155"
    return label, "#FEF3C7", "#F59E0B", "#92400E"


def short_model_name(model: str, size_gb: Optional[float] = None) -> str:
    s = model.replace("-Instruct", "").replace("-it", "")
    if size_gb is not None and size_gb > 0:
        return f"{s}\n({size_gb:.2f} GB)"
    return s


def load_records(input_paths: List[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p_str in input_paths:
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Input JSON not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            records.extend(data)
        elif isinstance(data, dict) and "records" in data and isinstance(data["records"], list):
            records.extend(data["records"])
        else:
            raise ValueError(f"Expected JSON list of records in {p}")
    return records


def backend_pair_label(backend: str) -> str:
    b = backend.upper()
    if b == "MLX":
        return "MLX vs Metal"
    if b == "CUDA":
        return "CUDA"
    if b == "ROCM":
        return "ROCm (HIP)"
    if b in ("CUDA+CPU", "ROCM+CPU", "MLX+CPU"):
        return backend
    if b == "CPU":
        return "CPU"
    return backend


def _platform_sort_rank(platform: str, backend: str = "") -> int:
    """
    Hardware tier ordering:
      GPU / Accelerators:
        0: Mac M5 Max (MLX)
        1: Colab H100
        2: Colab G4 (RTX PRO 6000 Blackwell)
        3: Colab A100
        4: AMD RX 7900 XTX (ROCm)
        5: Colab L4
        6: Colab T4
        7: tswork CUDA (GTX 1060)
        8: Colab TPU v6e
        9: Colab TPU v5e
       10: Other TPU
       11: Other GPU / accelerator
      CPU:
        0: Mac CPU
        1: 7900 XTX host CPU (i9-12900K)
        2: tswork CPU (i5-8400)
        3: Colab CPU
        4: Other CPU
    For combined multi-platform titles (e.g. "Colab T4 & tswork"), returns the
    highest-tier (minimum rank) member platform.
    """
    if " & " in platform:
        return min(_platform_sort_rank(part.strip(), backend) for part in platform.split(" & "))

    p = platform.lower()
    b = backend.upper()

    if b == "CPU":
        if "mac" in p or "apple" in p:
            return 0
        if "7900" in p or "12900k" in p:
            return 1
        if "tswork" in p or "i5-" in p or "intel" in p:
            return 2
        if "colab" in p:
            return 3
        return 4

    if "mac" in p or "apple" in p or b == "MLX":
        return 0
    if "h100" in p:
        return 1
    if re.search(r"\bg4\b", p) or "rtx pro 6000" in p or "rtxpro6000" in p:
        return 2
    if "a100" in p:
        return 3
    if "7900" in p or "rocm" in p or b == "ROCM":
        return 4
    if re.search(r"\bl4\b", p):
        return 5
    if re.search(r"\bt4\b", p):
        return 6
    if "tswork" in p or "1060" in p:
        return 7
    if "v6e" in p or "trillium" in p:
        return 8
    if "v5e" in p:
        return 9
    if "tpu" in p or b == "TPU":
        return 10
    return 11


def group_sort_key(key: Tuple[str, str, str]) -> Tuple[int, int, int, str, str]:
    platform, backend, tier = key
    b = backend.upper()
    is_cpu = 1 if b == "CPU" else 0
    is_large = 1 if tier.startswith("large") else 0
    p_rank = _platform_sort_rank(platform, backend)
    return (is_cpu, is_large, p_rank, platform.lower(), tier)


def _record_prefill_pairs(rec: Dict[str, Any]) -> int:
    n = 0
    for key in ("prefill_128", "prefill_512"):
        cell = rec.get(key)
        if isinstance(cell, dict) and cell.get("llmoo") is not None and cell.get("llamacpp") is not None:
            if float(cell["llmoo"]) > 0 and float(cell["llamacpp"]) > 0:
                n += 1
    return n


def _record_scale_metrics(
    rec: Dict[str, Any],
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """
    Return (prefill_llmoo_peak, prefill_typical, prefill_peak, decode_peak).
    prefill_typical is the maximum over prompt lengths of sqrt(llmoo * llamacpp).
    """
    pp_llmoo: List[float] = []
    pp_typ: List[float] = []
    pp_peak: List[float] = []
    for key in ("prefill_128", "prefill_512"):
        cell = rec.get(key)
        if isinstance(cell, dict) and cell.get("llmoo") is not None and cell.get("llamacpp") is not None:
            v_l = float(cell["llmoo"])
            v_c = float(cell["llamacpp"])
            if v_l > 0 and v_c > 0:
                pp_llmoo.append(v_l)
                pp_typ.append(math.sqrt(v_l * v_c))
                pp_peak.append(max(v_l, v_c))

    dec_peak: Optional[float] = None
    dcell = rec.get("decode_64")
    if isinstance(dcell, dict) and dcell.get("llmoo") is not None and dcell.get("llamacpp") is not None:
        v_l = float(dcell["llmoo"])
        v_c = float(dcell["llamacpp"])
        if v_l > 0 and v_c > 0:
            dec_peak = max(v_l, v_c)

    return (
        max(pp_llmoo) if pp_llmoo else None,
        max(pp_typ) if pp_typ else None,
        max(pp_peak) if pp_peak else None,
        dec_peak,
    )


def _ratio_spread(vals: List[float]) -> float:
    pos = [v for v in vals if v > 0]
    if len(pos) < 2:
        return 1.0
    return max(pos) / min(pos)


def _large_records_compatible(
    recs: List[Dict[str, Any]],
    max_records: int = 3,
    max_prefill_pairs: int = 4,
    max_typical_ratio: float = 3.0,
    max_peak_ratio: float = 4.0,
    max_decode_ratio: float = 3.0,
) -> bool:
    if len(recs) > max_records:
        return False
    if sum(_record_prefill_pairs(r) for r in recs) > max_prefill_pairs:
        return False
    metrics = [_record_scale_metrics(r) for r in recs]
    llmoo_vals = [m[0] for m in metrics if m[0] is not None]
    typ_vals = [m[1] for m in metrics if m[1] is not None]
    peak_vals = [m[2] for m in metrics if m[2] is not None]
    dec_vals = [m[3] for m in metrics if m[3] is not None]
    if _ratio_spread(llmoo_vals) > max_typical_ratio:
        return False
    if _ratio_spread(typ_vals) > max_typical_ratio:
        return False
    if _ratio_spread(peak_vals) > max_peak_ratio:
        return False
    if _ratio_spread(dec_vals) > max_decode_ratio:
        return False
    return True


def _split_single_platform_large(recs: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """
    Keep a single platform's large models together (e.g. A100 14B + 32B) as long
    as they fit cleanly within <=4 prefill bar-pairs and reasonable y-scale; split
    larger fleets (e.g. 14B + 32B + 72B = 6 prefill pairs) into crisp size chunks.
    """
    ordered = sorted(recs, key=lambda r: (float(r.get("model_size_gb") or 0.0), str(r.get("model", ""))))
    chunks: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for rec in ordered:
        if not cur:
            cur = [rec]
            continue
        cand = cur + [rec]
        cand_pairs = sum(_record_prefill_pairs(r) for r in cand)
        metrics = [_record_scale_metrics(r) for r in cand]
        pp_peaks = [m[2] for m in metrics if m[2] is not None]
        dec_peaks = [m[3] for m in metrics if m[3] is not None]
        if (
            len(cand) <= 3
            and cand_pairs <= 4
            and _ratio_spread(pp_peaks) <= 4.0
            and _ratio_spread(dec_peaks) <= 4.0
        ):
            cur = cand
        else:
            chunks.append(cur)
            cur = [rec]
    if cur:
        chunks.append(cur)
    return chunks


def _size_range_label(recs: List[Dict[str, Any]]) -> str:
    sizes = [float(r.get("model_size_gb") or 0.0) for r in recs if float(r.get("model_size_gb") or 0.0) > 0]
    if not sizes:
        return "≥3 GB"
    lo, hi = min(sizes), max(sizes)
    if abs(hi - lo) < 0.25:
        return f"{lo:.0f} GB" if lo >= 10.0 else f"{lo:.1f} GB"
    lo_s = f"{lo:.0f}" if lo >= 10.0 else f"{lo:.1f}"
    hi_s = f"{hi:.0f}" if hi >= 10.0 else f"{hi:.1f}"
    return f"{lo_s}–{hi_s} GB"


def partition_panels(records: List[Dict[str, Any]]) -> List[Tuple[str, str, List[Dict[str, Any]]]]:
    """
    Group records into readable linear-scale panels so bar heights reflect true
    proportional speedups without squashing 300 tok/s CPU or 600 tok/s T4 14B
    models next to 5,000+ tok/s A100/H100 14B/32B or 60,000 tok/s M5 Max 0.5B runs.
    """
    has_small_and_large: Dict[Tuple[str, str], bool] = {}
    by_pb: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        pb = (str(rec.get("platform", "Unknown")), str(rec.get("backend", "Unknown")))
        by_pb.setdefault(pb, []).append(rec)

    for pb, recs in by_pb.items():
        sizes = [float(r.get("model_size_gb") or 0.0) for r in recs]
        has_small_and_large[pb] = (any(s < 3.0 for s in sizes) and any(s >= 3.0 for s in sizes))

    std_buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    large_by_backend: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for rec in records:
        platform = str(rec.get("platform", "Unknown"))
        backend = str(rec.get("backend", "Unknown"))
        size_gb = float(rec.get("model_size_gb") or 0.0)
        pb = (platform, backend)
        if size_gb >= 3.0 and (has_small_and_large.get(pb, False) or len(by_pb) > 2):
            large_by_backend.setdefault(backend, {}).setdefault(platform, []).append(rec)
        else:
            std_buckets.setdefault(pb, []).append(rec)

    # Track whether any platform has large models on multiple backends (for title disambiguation)
    large_backends_per_platform: Dict[str, set] = {}
    for backend, plat_map in large_by_backend.items():
        for platform in plat_map:
            large_backends_per_platform.setdefault(platform, set()).add(backend)

    # Build normalized bucket specs: (sort_key, title, subtitle, recs)
    panel_specs: List[Tuple[Tuple[str, str, str], str, str, List[Dict[str, Any]]]] = []

    for (platform, backend), recs in std_buckets.items():
        ordered = sorted(
            recs,
            key=lambda r: (float(r.get("model_size_gb") or 0.0), str(r.get("model", ""))),
        )
        title = f"{platform} · {backend_pair_label(backend)}"
        devs = sorted({str(r.get("device", "")) for r in ordered if r.get("device")})
        subtitle = " / ".join(devs)
        panel_specs.append(((platform, backend, "std"), title, subtitle, ordered))

    for backend, plat_map in large_by_backend.items():
        sorted_plats = sorted(
            plat_map.keys(),
            key=lambda p: (_platform_sort_rank(p, backend), p.lower()),
        )

        # Partition platforms in hardware tier order:
        # - Any platform with >=2 large models (or >2 prefill bar-pairs) gets its own panel(s).
        # - Adjacent single-model platforms merge ONLY when their combined records <=3,
        #   combined prefill bar-pairs <=4, and prefill/decode speeds stay on compatible scales.
        grouped_runs: List[Tuple[List[str], List[Dict[str, Any]]]] = []
        pending_plats: List[str] = []
        pending_recs: List[Dict[str, Any]] = []

        def flush_pending() -> None:
            nonlocal pending_plats, pending_recs
            if pending_plats:
                grouped_runs.append((pending_plats, pending_recs))
                pending_plats = []
                pending_recs = []

        for plat in sorted_plats:
            precs = plat_map[plat]
            is_standalone = (len(precs) >= 2) or (sum(_record_prefill_pairs(r) for r in precs) > 2)
            if is_standalone:
                flush_pending()
                grouped_runs.append(([plat], precs))
                continue

            if not pending_plats:
                pending_plats = [plat]
                pending_recs = list(precs)
            elif _large_records_compatible(pending_recs + precs):
                pending_plats.append(plat)
                pending_recs.extend(precs)
            else:
                flush_pending()
                pending_plats = [plat]
                pending_recs = list(precs)

        flush_pending()

        for plats, grecs in grouped_runs:
            needs_backend_tag = any(len(large_backends_per_platform.get(p, set())) > 1 for p in plats)
            b_suffix = f" · {backend_pair_label(backend)}" if needs_backend_tag else ""

            if len(plats) == 1:
                plat = plats[0]
                chunks = _split_single_platform_large(grecs)
                for c_idx, chunk in enumerate(chunks):
                    size_tag = "≥3 GB" if len(chunks) == 1 else _size_range_label(chunk)
                    title = f"{plat} · Large Models ({size_tag}){b_suffix}"
                    devs = sorted({str(r.get("device", "")) for r in chunk if r.get("device")})
                    subtitle = " / ".join(devs)
                    tier_tag = "large" if len(chunks) == 1 else f"large_{c_idx}"
                    panel_specs.append(((plat, backend, tier_tag), title, subtitle, chunk))
            else:
                ordered = sorted(
                    grecs,
                    key=lambda r: (
                        _platform_sort_rank(str(r.get("platform", "")), backend),
                        float(r.get("model_size_gb") or 0.0),
                        str(r.get("model", "")),
                    ),
                )
                plat_label = " & ".join(plats)
                if len(plats) == 2:
                    title = f"{plat_label} · Large Models (≥3 GB){b_suffix}"
                else:
                    title = f"Large Models (≥3 GB) · {backend_pair_label(backend)}"
                # Preserve hardware tier order in subtitle
                seen_devs: List[str] = []
                for r in ordered:
                    if r.get("device"):
                        entry = f"{r.get('platform', '')}: {r.get('device', '')}"
                        if entry not in seen_devs:
                            seen_devs.append(entry)
                subtitle = " | ".join(seen_devs)
                panel_specs.append(((plat_label, backend, "large"), title, subtitle, ordered))

    panel_specs.sort(key=lambda spec: group_sort_key(spec[0]))
    return [(title, subtitle, recs) for _, title, subtitle, recs in panel_specs]


def build_subtitle(
    records: List[Dict[str, Any]],
    ratios: List[float],
    phase_label: str,
    max_line_chars: int = 155,
) -> str:
    llmoo_commits = sorted({str(r.get("llmoo_commit", "")) for r in records if r.get("llmoo_commit")})
    llama_commits = sorted({str(r.get("llamacpp_commit", "")) for r in records if r.get("llamacpp_commit")})
    llama_dates = sorted({str(r.get("llamacpp_date", "")) for r in records if r.get("llamacpp_date")})

    parts: List[str] = []
    if llmoo_commits:
        parts.append(f"llmoo @ {', '.join(llmoo_commits)}")
    if llama_commits:
        if len(llama_dates) == 1:
            date_str = f" ({llama_dates[0]})"
        elif len(llama_dates) > 1:
            date_str = f" ({llama_dates[0]}–{llama_dates[-1]})"
        else:
            date_str = ""
        parts.append(f"llama.cpp @ {', '.join(llama_commits)}{date_str} [best of -fa 1/-fa 0]")
    if ratios:
        geomean = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        wins = sum(1 for x in ratios if x >= 1.0)
        parts.append(f"{phase_label} Geomean: {geomean:.2f}× ({wins}/{len(ratios)} ≥1.0×)")

    sep = "   |   "
    single_line = sep.join(parts)
    if len(single_line) <= max_line_chars or len(parts) < 2:
        return single_line

    # Wrap cleanly at separator boundaries into balanced lines
    lines: List[str] = []
    cur = parts[0]
    for part in parts[1:]:
        cand = f"{cur}{sep}{part}"
        if len(cand) <= max_line_chars:
            cur = cand
        else:
            lines.append(cur)
            cur = part
    lines.append(cur)
    return "\n".join(lines)


def make_grid(
    plt,
    n_panels: int,
    base_w: float,
    base_h: float,
    top_margin_in: float = 1.05,
    bottom_margin_in: float = 0.65,
):
    if n_panels <= 1:
        nrows, ncols = 1, 1
    elif n_panels == 2:
        nrows, ncols = 1, 2
    elif n_panels == 3:
        nrows, ncols = 1, 3
    elif n_panels <= 4:
        nrows, ncols = 2, 2
    elif n_panels <= 6:
        nrows, ncols = 2, 3
    else:
        ncols = 3
        nrows = math.ceil(n_panels / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(base_w * ncols, base_h * nrows + top_margin_in + bottom_margin_in),
        squeeze=False,
    )
    return fig, axes, nrows, ncols


def style_axes(ax):
    ax.set_facecolor("#F8FAFC")
    ax.grid(axis="y", linestyle="--", linewidth=0.75, color="#CBD5E1", alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.tick_params(axis="y", colors="#334155", labelsize=9)
    ax.tick_params(axis="x", colors="#0F172A", labelsize=8.5)


def plot_prefill(
    records: List[Dict[str, Any]],
    out_path: Path,
    dpi: int,
    title_suffix: str,
) -> None:
    _, plt, mpatches, _, np = _import_matplotlib()

    panels = partition_panels(records)
    # Keep panels that have at least one valid prefill metric
    valid_panels = []
    for title, subtitle, recs in panels:
        items = []
        for r in recs:
            for key, plen in [("prefill_128", "L=128"), ("prefill_512", "L=512")]:
                cell = r.get(key)
                if isinstance(cell, dict) and cell.get("llmoo") is not None and cell.get("llamacpp") is not None:
                    if float(cell["llmoo"]) > 0 and float(cell["llamacpp"]) > 0:
                        items.append((r, plen, float(cell["llmoo"]), float(cell["llamacpp"])))
        if items:
            valid_panels.append((title, subtitle, items))

    if not valid_panels:
        raise ValueError("No valid prefill_128 / prefill_512 records found in input JSON.")

    all_ratios: List[float] = []
    for _, _, items in valid_panels:
        for _, _, v_l, v_c in items:
            all_ratios.append(v_l / v_c)

    n_panels = len(valid_panels)
    ncols_est = 1 if n_panels <= 1 else (2 if n_panels in (2, 4) else 3)
    base_w, base_h = 6.3, 4.3
    subtitle_str = build_subtitle(
        records,
        all_ratios,
        "Prefill",
        max_line_chars=max(65, int(base_w * ncols_est * 8.4)),
    )
    n_sub_lines = subtitle_str.count("\n") + 1
    leg_cols = 1 if ncols_est == 1 else (2 if ncols_est == 2 else 3)
    n_leg_rows = math.ceil(3 / leg_cols)
    top_margin_in = 0.88 + 0.22 * (n_sub_lines - 1)
    bottom_margin_in = 0.42 + 0.24 * n_leg_rows

    fig, axes, nrows, ncols = make_grid(
        plt,
        n_panels,
        base_w=base_w,
        base_h=base_h,
        top_margin_in=top_margin_in,
        bottom_margin_in=bottom_margin_in,
    )
    fig.patch.set_facecolor("#FFFFFF")
    _, fig_h = fig.get_size_inches()

    color_llmoo = "#2563EB"
    edge_llmoo = "#1E40AF"
    color_llama = "#F97316"
    edge_llama = "#C2410C"

    for idx, (title, subtitle, items) in enumerate(valid_panels):
        ax = axes[idx // ncols][idx % ncols]
        style_axes(ax)

        n_items = len(items)
        x = np.arange(n_items, dtype=float)
        width = 0.37 if n_items <= 4 else 0.35
        llmoo_vals = [it[2] for it in items]
        llama_vals = [it[3] for it in items]
        max_v = max(max(llmoo_vals), max(llama_vals))

        ax.bar(
            x - width / 2,
            llmoo_vals,
            width=width,
            color=color_llmoo,
            edgecolor=edge_llmoo,
            linewidth=0.8,
            zorder=3,
            label="llmoo",
        )
        ax.bar(
            x + width / 2,
            llama_vals,
            width=width,
            color=color_llama,
            edgecolor=edge_llama,
            linewidth=0.8,
            zorder=3,
            label="llama.cpp (optimal)",
        )

        # Subtle dividers between different models in the same panel
        for i in range(1, n_items):
            prev_id = (items[i - 1][0].get("platform"), items[i - 1][0].get("model"))
            cur_id = (items[i][0].get("platform"), items[i][0].get("model"))
            if prev_id != cur_id:
                ax.axvline(i - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.1, zorder=1)

        # Bar value labels & ratio badges
        y_pad_val = max_v * 0.018
        y_pad_badge = max_v * 0.135
        base_val_fs = 7.7 if n_items <= 4 else 6.7
        badge_fs = 8.2 if n_items <= 4 else 7.4

        for i, (rec, plen, v_l, v_c) in enumerate(items):
            s_l = fmt_tps(v_l)
            s_c = fmt_tps(v_c)
            # Prevent wide 6-7 char labels (e.g. "52,400" vs "48,900") from touching when bars are similar height
            close_heights = abs(v_l - v_c) < max_v * 0.10
            wide_pair = (len(s_l) + len(s_c)) >= 11
            nudge = 0.032 if (close_heights and wide_pair and n_items >= 4) else 0.0
            val_fs = (base_val_fs - 0.5) if (wide_pair and n_items >= 4) else base_val_fs

            ax.text(
                x[i] - width / 2 - nudge,
                v_l + y_pad_val,
                s_l,
                ha="center",
                va="bottom",
                fontsize=val_fs,
                fontweight="bold",
                color="#1E3A8A",
                zorder=5,
            )
            ax.text(
                x[i] + width / 2 + nudge,
                v_c + y_pad_val,
                s_c,
                ha="center",
                va="bottom",
                fontsize=val_fs,
                fontweight="bold",
                color="#9A3412",
                zorder=5,
            )
            r_label, r_fc, r_ec, r_tc = fmt_ratio(v_l, v_c)
            badge_y = max(v_l, v_c) + y_pad_badge
            ax.text(
                x[i],
                badge_y,
                r_label,
                ha="center",
                va="bottom",
                fontsize=badge_fs,
                fontweight="bold",
                color=r_tc,
                bbox=dict(
                    boxstyle="round,pad=0.22,rounding_size=0.35",
                    facecolor=r_fc,
                    edgecolor=r_ec,
                    linewidth=0.9,
                ),
                zorder=6,
            )

        # X-axis tick labels
        is_multi_platform = len({str(it[0].get("platform", "")) for it in items}) > 1
        xlabels = []
        for rec, plen, _, _ in items:
            m_name = str(rec.get("model", "")).replace("-Instruct", "").replace("-it", "")
            if is_multi_platform:
                plat = str(rec.get("platform", ""))
                xlabels.append(f"{m_name}\n{plat} · {plen}")
            else:
                xlabels.append(f"{m_name}\n{plen}")

        max_xline = max((max(len(line) for line in lbl.split("\n")) for lbl in xlabels), default=0)
        if n_items > 4:
            xtick_fs = 6.8
        elif n_items == 4 and max_xline >= 18:
            xtick_fs = 7.4
        else:
            xtick_fs = 8.0

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=xtick_fs)
        if n_items == 1:
            ax.set_xlim(-0.85, 0.85)
        elif n_items == 2:
            ax.set_xlim(-0.62, 1.62)
        else:
            ax.set_xlim(-0.55, n_items - 0.45)

        ax.set_ylabel("Prefill Throughput (tok/s)", fontsize=9.0, fontweight="bold", color="#1E293B")
        ax.set_ylim(0, max_v * 1.36)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))

        title_fs = 10.2 if len(title) > 38 else 11.0
        ax.set_title(title, fontsize=title_fs, fontweight="bold", color="#0F172A", pad=16)
        if subtitle:
            sub_fs = 7.0 if len(subtitle) > 72 else 7.8
            ax.text(
                0.5,
                1.015,
                subtitle,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=sub_fs,
                color="#475569",
            )

    # Hide unused subplot slots
    for idx in range(n_panels, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    # Shared figure title, subtitle, and legend (inches-based so spacing stays crisp across 1..6+ rows)
    main_title = "Prefill Throughput: llmoo vs Latest Optimal llama.cpp (L=128 & L=512)"
    if title_suffix:
        main_title += f" — {title_suffix}"
    fig.suptitle(main_title, fontsize=14.0, fontweight="bold", color="#0F172A", y=1.0 - 0.16 / fig_h)
    fig.text(
        0.5,
        1.0 - 0.50 / fig_h,
        subtitle_str,
        ha="center",
        va="top",
        fontsize=9.2,
        color="#334155",
        linespacing=1.35,
    )

    legend_handles = [
        mpatches.Patch(facecolor=color_llmoo, edgecolor=edge_llmoo, label="llmoo (Roofline-Optimized)"),
        mpatches.Patch(facecolor=color_llama, edgecolor=edge_llama, label="llama.cpp (Latest Master, Best of -fa 1 / -fa 0)"),
        mpatches.Patch(facecolor="#DCFCE7", edgecolor="#22C55E", label="Ratio Badge: llmoo / llama.cpp (≥1.05× win)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=leg_cols,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.12 / fig_h),
    )

    top_rect = 1.0 - top_margin_in / fig_h
    bottom_rect = bottom_margin_in / fig_h
    fig.tight_layout(rect=(0.0, bottom_rect, 1.0, top_rect), h_pad=2.4, w_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)


def plot_decode(
    records: List[Dict[str, Any]],
    out_path: Path,
    dpi: int,
    title_suffix: str,
) -> None:
    _, plt, mpatches, mlines, np = _import_matplotlib()

    panels = partition_panels(records)
    valid_panels = []
    for title, subtitle, recs in panels:
        items = []
        for r in recs:
            cell = r.get("decode_64")
            if isinstance(cell, dict) and cell.get("llmoo") is not None and cell.get("llamacpp") is not None:
                v_l = float(cell["llmoo"])
                v_c = float(cell["llamacpp"])
                v_t = float(cell["theo"]) if cell.get("theo") is not None and float(cell["theo"]) > 0 else None
                if v_l > 0 and v_c > 0:
                    items.append((r, v_l, v_c, v_t))
        if items:
            valid_panels.append((title, subtitle, items))

    if not valid_panels:
        raise ValueError("No valid decode_64 records found in input JSON.")

    all_ratios: List[float] = []
    has_any_theo = False
    for _, _, items in valid_panels:
        for _, v_l, v_c, v_t in items:
            all_ratios.append(v_l / v_c)
            if v_t is not None:
                has_any_theo = True

    n_panels = len(valid_panels)
    ncols_est = 1 if n_panels <= 1 else (2 if n_panels in (2, 4) else 3)
    base_w, base_h = 5.9, 4.3
    subtitle_str = build_subtitle(
        records,
        all_ratios,
        "Decode",
        max_line_chars=max(65, int(base_w * ncols_est * 8.4)),
    )
    n_sub_lines = subtitle_str.count("\n") + 1
    n_legend_items = 4 if has_any_theo else 3
    leg_cols = 1 if ncols_est == 1 else (2 if (ncols_est <= 2 and n_legend_items >= 4) else n_legend_items)
    n_leg_rows = math.ceil(n_legend_items / leg_cols)
    top_margin_in = 0.88 + 0.22 * (n_sub_lines - 1)
    bottom_margin_in = 0.42 + 0.24 * n_leg_rows

    fig, axes, nrows, ncols = make_grid(
        plt,
        n_panels,
        base_w=base_w,
        base_h=base_h,
        top_margin_in=top_margin_in,
        bottom_margin_in=bottom_margin_in,
    )
    fig.patch.set_facecolor("#FFFFFF")
    _, fig_h = fig.get_size_inches()

    color_llmoo = "#2563EB"
    edge_llmoo = "#1E40AF"
    color_llama = "#F97316"
    edge_llama = "#C2410C"
    color_wall = "#DC2626"

    for idx, (title, subtitle, items) in enumerate(valid_panels):
        ax = axes[idx // ncols][idx % ncols]
        style_axes(ax)

        n_items = len(items)
        x = np.arange(n_items, dtype=float)
        width = 0.32 if n_items == 1 else 0.34
        llmoo_vals = [it[1] for it in items]
        llama_vals = [it[2] for it in items]
        theo_vals = [it[3] for it in items]

        # Determine panel y max (include theoretical wall when within 2.4x of bars so bars stay legible)
        max_bar = max(max(llmoo_vals), max(llama_vals))
        max_y_ref = max_bar
        for v_l, v_c, v_t in zip(llmoo_vals, llama_vals, theo_vals):
            if v_t is not None and v_t <= max_bar * 2.4:
                max_y_ref = max(max_y_ref, v_t)

        ax.bar(
            x - width / 2,
            llmoo_vals,
            width=width,
            color=color_llmoo,
            edgecolor=edge_llmoo,
            linewidth=0.8,
            zorder=3,
        )
        ax.bar(
            x + width / 2,
            llama_vals,
            width=width,
            color=color_llama,
            edgecolor=edge_llama,
            linewidth=0.8,
            zorder=3,
        )

        y_pad_val = max_y_ref * 0.018
        top_needed = max_y_ref
        val_fs = 8.2 if n_items <= 2 else (7.8 if n_items == 3 else 7.2)
        badge_fs = 8.5 if n_items <= 2 else (8.0 if n_items == 3 else 7.5)
        wall_fs = 7.5 if n_items <= 3 else 6.8

        for i, (rec, v_l, v_c, v_t) in enumerate(items):
            wall_drawn = (v_t is not None and v_t <= max_bar * 2.4)

            def draw_bar_label(bx: float, bv: float, above_color: str) -> bool:
                """Draw bar value above bar, or inside top in white if wall line collides. Returns True if drawn above."""
                near_wall = wall_drawn and (v_t is not None) and (bv - 0.04 * max_y_ref <= v_t <= bv + 0.115 * max_y_ref)
                if near_wall and bv >= 0.18 * max_y_ref:
                    ax.text(
                        bx,
                        bv - max_y_ref * 0.032,
                        fmt_tps(bv),
                        ha="center",
                        va="top",
                        fontsize=val_fs,
                        fontweight="bold",
                        color="#FFFFFF",
                        zorder=6,
                    )
                    return False
                kw: Dict[str, Any] = {}
                if near_wall:
                    kw["bbox"] = dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.85)
                ax.text(
                    bx,
                    bv + y_pad_val,
                    fmt_tps(bv),
                    ha="center",
                    va="bottom",
                    fontsize=val_fs,
                    fontweight="bold",
                    color=above_color,
                    zorder=5,
                    **kw,
                )
                return True

            l_above = draw_bar_label(x[i] - width / 2, v_l, "#1E3A8A")
            c_above = draw_bar_label(x[i] + width / 2, v_c, "#9A3412")
            top_bar_label_y = max(
                (v_l + max_y_ref * 0.085) if l_above else v_l,
                (v_c + max_y_ref * 0.085) if c_above else v_c,
            )

            # Ratio badge & theoretical physical wall marker (zero-overlap placement)
            r_label, r_fc, r_ec, r_tc = fmt_ratio(v_l, v_c)

            if wall_drawn and v_t is not None:
                span = width * 1.18
                ax.plot(
                    [x[i] - span, x[i] + span],
                    [v_t, v_t],
                    color=color_wall,
                    linestyle="--",
                    linewidth=1.8,
                    zorder=4,
                )
                ax.scatter(
                    [x[i] - span, x[i] + span],
                    [v_t, v_t],
                    color=color_wall,
                    marker="|",
                    s=55,
                    linewidths=1.8,
                    zorder=5,
                )
                pct_wall = 100.0 * v_l / v_t
                wall_txt = f"Wall: {fmt_tps(v_t)} ({pct_wall:.0f}%)"

                gap_to_wall = v_t - top_bar_label_y
                if gap_to_wall >= max_y_ref * 0.165:
                    # Plenty of room between bar labels and wall line: badge goes in between, Wall label above line
                    badge_y = top_bar_label_y + max_y_ref * 0.03
                    wall_lbl_y = v_t + max_y_ref * 0.022
                    ax.text(
                        x[i],
                        wall_lbl_y,
                        wall_txt,
                        ha="center",
                        va="bottom",
                        fontsize=wall_fs,
                        fontweight="bold",
                        color=color_wall,
                        zorder=6,
                    )
                    top_needed = max(top_needed, wall_lbl_y + max_y_ref * 0.10)
                else:
                    # Wall is near or below bar top: place Wall label cleanly above both line & bar labels, badge above that
                    wall_lbl_y = max(v_t, top_bar_label_y) + max_y_ref * 0.025
                    ax.text(
                        x[i],
                        wall_lbl_y,
                        wall_txt,
                        ha="center",
                        va="bottom",
                        fontsize=wall_fs,
                        fontweight="bold",
                        color=color_wall,
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
                        zorder=6,
                    )
                    badge_y = wall_lbl_y + max_y_ref * 0.098
            elif v_t is not None:
                badge_y = top_bar_label_y + max_y_ref * 0.03
                ax.text(
                    x[i],
                    badge_y + max_y_ref * 0.115,
                    f"(Wall: {fmt_tps(v_t)})",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#64748B",
                    zorder=5,
                )
                top_needed = max(top_needed, badge_y + max_y_ref * 0.20)
            else:
                badge_y = top_bar_label_y + max_y_ref * 0.03

            ax.text(
                x[i],
                badge_y,
                r_label,
                ha="center",
                va="bottom",
                fontsize=badge_fs,
                fontweight="bold",
                color=r_tc,
                bbox=dict(
                    boxstyle="round,pad=0.24,rounding_size=0.35",
                    facecolor=r_fc,
                    edgecolor=r_ec,
                    linewidth=0.9,
                ),
                zorder=7,
            )
            top_needed = max(top_needed, badge_y + max_y_ref * 0.145)

        is_multi_platform = len({str(it[0].get("platform", "")) for it in items}) > 1
        xlabels = []
        for rec, _, _, _ in items:
            size_gb = float(rec.get("model_size_gb") or 0.0)
            m_name = str(rec.get("model", "")).replace("-Instruct", "").replace("-it", "")
            if is_multi_platform:
                plat = str(rec.get("platform", ""))
                xlabels.append(f"{m_name}\n({size_gb:.2f} GB · {plat})")
            else:
                xlabels.append(short_model_name(m_name, size_gb))

        xtick_fs = 8.3 if n_items <= 2 else (7.6 if n_items == 3 else 7.1)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=xtick_fs)
        if n_items == 1:
            ax.set_xlim(-0.85, 0.85)
        else:
            ax.set_xlim(-0.55, n_items - 0.45)

        ax.set_ylabel("Decode Throughput (tok/s)", fontsize=9.0, fontweight="bold", color="#1E293B")
        ax.set_ylim(0, top_needed * 1.10)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v:,.0f}" if max_y_ref >= 20 else f"{v:g}")
        )

        title_fs = 10.2 if len(title) > 38 else 11.0
        ax.set_title(title, fontsize=title_fs, fontweight="bold", color="#0F172A", pad=16)
        if subtitle:
            sub_fs = 7.0 if len(subtitle) > 72 else 7.8
            ax.text(
                0.5,
                1.015,
                subtitle,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=sub_fs,
                color="#475569",
            )

    for idx in range(n_panels, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    main_title = "Decode Throughput (n=64): llmoo vs Latest Optimal llama.cpp"
    if title_suffix:
        main_title += f" — {title_suffix}"
    fig.suptitle(main_title, fontsize=14.0, fontweight="bold", color="#0F172A", y=1.0 - 0.16 / fig_h)
    fig.text(
        0.5,
        1.0 - 0.50 / fig_h,
        subtitle_str,
        ha="center",
        va="top",
        fontsize=9.2,
        color="#334155",
        linespacing=1.35,
    )

    legend_handles = [
        mpatches.Patch(facecolor=color_llmoo, edgecolor=edge_llmoo, label="llmoo (Roofline-Optimized)"),
        mpatches.Patch(facecolor=color_llama, edgecolor=edge_llama, label="llama.cpp (Latest, Best of -fa 1 / -fa 0)"),
    ]
    if has_any_theo:
        legend_handles.append(
            mlines.Line2D([], [], color=color_wall, linestyle="--", linewidth=1.8, label="Physical BW Wall (llmoo %)")
        )
    legend_handles.append(
        mpatches.Patch(facecolor="#DCFCE7", edgecolor="#22C55E", label="Ratio: llmoo / llama.cpp (≥1.05× win)")
    )

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=leg_cols,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.6,
        bbox_to_anchor=(0.5, 0.12 / fig_h),
    )

    top_rect = 1.0 - top_margin_in / fig_h
    bottom_rect = bottom_margin_in / fig_h
    fig.tight_layout(rect=(0.0, bottom_rect, 1.0, top_rect), h_pad=2.4, w_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot llmoo vs llama.cpp Prefill & Decode benchmark comparison charts."
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        default=["benchmarks/vs_llamacpp_results.json"],
        help="Input JSON file(s) containing benchmark record arrays (default: benchmarks/vs_llamacpp_results.json)",
    )
    parser.add_argument(
        "--out-dir",
        "-o",
        default="benchmarks",
        help="Output directory for prefill_vs_llamacpp.png and decode_vs_llamacpp.png (default: benchmarks)",
    )
    parser.add_argument(
        "--extra-out-dir",
        action="append",
        default=[],
        help="Optional extra directory to copy generated PNG charts into (repeatable)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Output PNG DPI (default: 200)",
    )
    parser.add_argument(
        "--title-suffix",
        default="",
        help="Optional suffix appended to figure titles",
    )
    args = parser.parse_args()

    records = load_records(args.input)
    if not records:
        sys.stderr.write("[plot_vs_llamacpp] Input JSON contains 0 records.\n")
        return 1

    out_dir = Path(args.out_dir)
    prefill_png = out_dir / "prefill_vs_llamacpp.png"
    decode_png = out_dir / "decode_vs_llamacpp.png"

    plot_prefill(records, prefill_png, dpi=args.dpi, title_suffix=args.title_suffix)
    plot_decode(records, decode_png, dpi=args.dpi, title_suffix=args.title_suffix)
    print(f"[plot_vs_llamacpp] Wrote {prefill_png} ({prefill_png.stat().st_size:,} bytes)")
    print(f"[plot_vs_llamacpp] Wrote {decode_png} ({decode_png.stat().st_size:,} bytes)")

    for extra_str in args.extra_out_dir:
        extra_dir = Path(extra_str)
        extra_dir.mkdir(parents=True, exist_ok=True)
        for src in (prefill_png, decode_png):
            dst = extra_dir / src.name
            shutil.copy2(src, dst)
            print(f"[plot_vs_llamacpp] Copied -> {dst}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
