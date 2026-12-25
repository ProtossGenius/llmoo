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
    if b == "CPU":
        return "CPU"
    return backend


def group_sort_key(key: Tuple[str, str, str]) -> Tuple[int, int, str, str]:
    platform, backend, tier = key
    b = backend.upper()
    is_cpu = 1 if b == "CPU" else 0
    is_large = 1 if tier == "large" else 0
    p_low = platform.lower()
    if "mac" in p_low:
        p_rank = 0
    elif "t4" in p_low or "colab" in p_low:
        p_rank = 1
    elif "tswork" in p_low or "1060" in p_low:
        p_rank = 2
    else:
        p_rank = 3
    if is_large:
        # Place Large Models panel right after small GPU panels, before CPU panels
        return (0, 1, p_low, b)
    return (is_cpu, 0, f"{p_rank}_{p_low}", b)


def partition_panels(records: List[Dict[str, Any]]) -> List[Tuple[str, str, List[Dict[str, Any]]]]:
    """
    Group records into readable linear-scale panels so bar heights reflect true
    proportional speedups without squashing 300 tok/s CPU or 14B models next to
    60,000 tok/s Apple M5 Max 0.5B runs.
    """
    # Detect whether any (platform, backend) mixes small (<3 GB) and large (>=3 GB) models
    has_small_and_large: Dict[Tuple[str, str], bool] = {}
    by_pb: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        pb = (str(rec.get("platform", "Unknown")), str(rec.get("backend", "Unknown")))
        by_pb.setdefault(pb, []).append(rec)

    for pb, recs in by_pb.items():
        sizes = [float(r.get("model_size_gb") or 0.0) for r in recs]
        has_small_and_large[pb] = (any(s < 3.0 for s in sizes) and any(s >= 3.0 for s in sizes))

    buckets: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        platform = str(rec.get("platform", "Unknown"))
        backend = str(rec.get("backend", "Unknown"))
        size_gb = float(rec.get("model_size_gb") or 0.0)
        pb = (platform, backend)
        if size_gb >= 3.0 and (has_small_and_large.get(pb, False) or len(by_pb) > 2):
            # Group large GPU models together so 14B / E2B scale cleanly
            b_key = ("Large Models (≥3 GB)", backend, "large")
        else:
            b_key = (platform, backend, "std")
        buckets.setdefault(b_key, []).append(rec)

    panels: List[Tuple[str, str, List[Dict[str, Any]]]] = []
    for key in sorted(buckets.keys(), key=group_sort_key):
        platform, backend, tier = key
        recs = buckets[key]
        recs.sort(key=lambda r: (str(r.get("platform", "")), float(r.get("model_size_gb") or 0.0), str(r.get("model", ""))))
        if tier == "large":
            title = f"Large Models (≥3 GB) · {backend_pair_label(backend)}"
            devs = sorted({f"{r.get('platform', '')}: {r.get('device', '')}" for r in recs if r.get("device")})
            subtitle = " | ".join(devs)
        else:
            title = f"{platform} · {backend_pair_label(backend)}"
            devs = sorted({str(r.get("device", "")) for r in recs if r.get("device")})
            subtitle = " / ".join(devs)
        panels.append((title, subtitle, recs))
    return panels


def build_subtitle(records: List[Dict[str, Any]], ratios: List[float], phase_label: str) -> str:
    llmoo_commits = sorted({str(r.get("llmoo_commit", "")) for r in records if r.get("llmoo_commit")})
    llama_commits = sorted({str(r.get("llamacpp_commit", "")) for r in records if r.get("llamacpp_commit")})
    llama_dates = sorted({str(r.get("llamacpp_date", "")) for r in records if r.get("llamacpp_date")})

    parts: List[str] = []
    if llmoo_commits:
        parts.append(f"llmoo @ {', '.join(llmoo_commits)}")
    if llama_commits:
        date_str = f" ({llama_dates[0]})" if llama_dates else ""
        parts.append(f"llama.cpp @ {', '.join(llama_commits)}{date_str} [best of -fa 1/-fa 0]")
    if ratios:
        geomean = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        wins = sum(1 for x in ratios if x >= 1.0)
        parts.append(f"{phase_label} Geomean: {geomean:.2f}× ({wins}/{len(ratios)} ≥1.0×)")
    return "   |   ".join(parts)


def make_grid(plt, n_panels: int, base_w: float, base_h: float):
    if n_panels <= 1:
        nrows, ncols = 1, 1
    elif n_panels == 2:
        nrows, ncols = 1, 2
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
        figsize=(base_w * ncols, base_h * nrows + 1.25),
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
    fig, axes, nrows, ncols = make_grid(plt, n_panels, base_w=6.2, base_h=4.3)
    fig.patch.set_facecolor("#FFFFFF")

    color_llmoo = "#2563EB"
    edge_llmoo = "#1E40AF"
    color_llama = "#F97316"
    edge_llama = "#C2410C"

    for idx, (title, subtitle, items) in enumerate(valid_panels):
        ax = axes[idx // ncols][idx % ncols]
        style_axes(ax)

        x = np.arange(len(items), dtype=float)
        width = 0.36
        llmoo_vals = [it[2] for it in items]
        llama_vals = [it[3] for it in items]
        max_v = max(max(llmoo_vals), max(llama_vals))

        bars_l = ax.bar(
            x - width / 2,
            llmoo_vals,
            width=width,
            color=color_llmoo,
            edgecolor=edge_llmoo,
            linewidth=0.8,
            zorder=3,
            label="llmoo",
        )
        bars_c = ax.bar(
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
        for i in range(1, len(items)):
            prev_id = (items[i - 1][0].get("platform"), items[i - 1][0].get("model"))
            cur_id = (items[i][0].get("platform"), items[i][0].get("model"))
            if prev_id != cur_id:
                ax.axvline(i - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.1, zorder=1)

        # Bar value labels & ratio badges
        y_pad_val = max_v * 0.018
        y_pad_badge = max_v * 0.135
        for i, (rec, plen, v_l, v_c) in enumerate(items):
            ax.text(
                x[i] - width / 2,
                v_l + y_pad_val,
                fmt_tps(v_l),
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#1E3A8A",
                zorder=5,
            )
            ax.text(
                x[i] + width / 2,
                v_c + y_pad_val,
                fmt_tps(v_c),
                ha="center",
                va="bottom",
                fontsize=7.8,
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
                fontsize=8.2,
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
        is_large_panel = title.startswith("Large Models")
        xlabels = []
        for rec, plen, _, _ in items:
            m_name = str(rec.get("model", "")).replace("-Instruct", "").replace("-it", "")
            if is_large_panel:
                plat = str(rec.get("platform", ""))
                xlabels.append(f"{m_name}\n{plat} · {plen}")
            else:
                xlabels.append(f"{m_name}\n{plen}")

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.0)
        ax.set_ylabel("Prefill Throughput (tok/s)", fontsize=9.0, fontweight="bold", color="#1E293B")
        ax.set_ylim(0, max_v * 1.36)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))

        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0F172A", pad=16)
        if subtitle:
            ax.text(
                0.5,
                1.015,
                subtitle,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#475569",
            )

    # Hide unused subplot slots
    for idx in range(n_panels, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    # Shared figure title, subtitle, and legend
    main_title = "Prefill Throughput: llmoo vs Latest Optimal llama.cpp (L=128 & L=512)"
    if title_suffix:
        main_title += f" — {title_suffix}"
    fig.suptitle(main_title, fontsize=14.0, fontweight="bold", color="#0F172A", y=0.985)
    fig.text(
        0.5,
        0.942 if nrows > 1 else 0.915,
        build_subtitle(records, all_ratios, "Prefill"),
        ha="center",
        va="top",
        fontsize=9.2,
        color="#334155",
    )

    legend_handles = [
        mpatches.Patch(facecolor=color_llmoo, edgecolor=edge_llmoo, label="llmoo (Roofline-Optimized)"),
        mpatches.Patch(facecolor=color_llama, edgecolor=edge_llama, label="llama.cpp (Latest Master, Best of -fa 1 / -fa 0)"),
        mpatches.Patch(facecolor="#DCFCE7", edgecolor="#22C55E", label="Ratio Badge: llmoo / llama.cpp (≥1.05× win)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.012),
    )

    top_rect = 0.895 if nrows > 1 else 0.835
    fig.tight_layout(rect=(0.0, 0.065, 1.0, top_rect), h_pad=2.4, w_pad=1.8)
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
    fig, axes, nrows, ncols = make_grid(plt, n_panels, base_w=5.8, base_h=4.3)
    fig.patch.set_facecolor("#FFFFFF")

    color_llmoo = "#2563EB"
    edge_llmoo = "#1E40AF"
    color_llama = "#F97316"
    edge_llama = "#C2410C"
    color_wall = "#DC2626"

    for idx, (title, subtitle, items) in enumerate(valid_panels):
        ax = axes[idx // ncols][idx % ncols]
        style_axes(ax)

        x = np.arange(len(items), dtype=float)
        width = 0.34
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
        y_pad_badge = max_y_ref * 0.115
        top_needed = max_y_ref

        for i, (rec, v_l, v_c, v_t) in enumerate(items):
            wall_drawn = (v_t is not None and v_t <= max_bar * 2.4)
            bar_max_i = max(v_l, v_c)

            def draw_bar_label(bx: float, bv: float, above_color: str) -> bool:
                """Draw bar value above bar, or inside top in white if wall line collides. Returns True if drawn above."""
                near_wall = wall_drawn and (v_t is not None) and (bv - 0.04 * max_y_ref <= v_t <= bv + 0.095 * max_y_ref)
                if near_wall and bv >= 0.18 * max_y_ref:
                    ax.text(
                        bx,
                        bv - max_y_ref * 0.032,
                        fmt_tps(bv),
                        ha="center",
                        va="top",
                        fontsize=8.2,
                        fontweight="bold",
                        color="#FFFFFF",
                        zorder=6,
                    )
                    return False
                ax.text(
                    bx,
                    bv + y_pad_val,
                    fmt_tps(bv),
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                    color=above_color,
                    zorder=5,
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
                if gap_to_wall >= max_y_ref * 0.145:
                    # Plenty of room between bar labels and wall line: badge goes in between, Wall label above line
                    badge_y = top_bar_label_y + max_y_ref * 0.03
                    wall_lbl_y = v_t + max_y_ref * 0.022
                    ax.text(
                        x[i],
                        wall_lbl_y,
                        wall_txt,
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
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
                        fontsize=7.5,
                        fontweight="bold",
                        color=color_wall,
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
                        zorder=6,
                    )
                    badge_y = wall_lbl_y + max_y_ref * 0.095
            elif v_t is not None:
                badge_y = top_bar_label_y + max_y_ref * 0.03
                ax.text(
                    x[i],
                    badge_y + max_y_ref * 0.095,
                    f"(Wall: {fmt_tps(v_t)})",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#64748B",
                    zorder=5,
                )
                top_needed = max(top_needed, badge_y + max_y_ref * 0.18)
            else:
                badge_y = top_bar_label_y + max_y_ref * 0.03

            ax.text(
                x[i],
                badge_y,
                r_label,
                ha="center",
                va="bottom",
                fontsize=8.5,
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
            top_needed = max(top_needed, badge_y + max_y_ref * 0.14)

        is_large_panel = title.startswith("Large Models")
        xlabels = []
        for rec, _, _, _ in items:
            size_gb = float(rec.get("model_size_gb") or 0.0)
            m_name = str(rec.get("model", "")).replace("-Instruct", "").replace("-it", "")
            if is_large_panel:
                plat = str(rec.get("platform", ""))
                xlabels.append(f"{m_name}\n({size_gb:.2f} GB · {plat})")
            else:
                xlabels.append(short_model_name(m_name, size_gb))

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.3)
        ax.set_xlim(-0.55, len(items) - 0.45)
        ax.set_ylabel("Decode Throughput (tok/s)", fontsize=9.0, fontweight="bold", color="#1E293B")
        ax.set_ylim(0, top_needed * 1.10)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}" if max_y_ref >= 100 else f"{v:.0f}"))

        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0F172A", pad=16)
        if subtitle:
            ax.text(
                0.5,
                1.015,
                subtitle,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#475569",
            )

    for idx in range(n_panels, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    main_title = "Decode Throughput (n=64): llmoo vs Latest Optimal llama.cpp"
    if title_suffix:
        main_title += f" — {title_suffix}"
    fig.suptitle(main_title, fontsize=14.0, fontweight="bold", color="#0F172A", y=0.985)
    fig.text(
        0.5,
        0.942 if nrows > 1 else 0.915,
        build_subtitle(records, all_ratios, "Decode"),
        ha="center",
        va="top",
        fontsize=9.2,
        color="#334155",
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

    leg_cols = 2 if (ncols <= 2 and len(legend_handles) >= 4) else len(legend_handles)
    bottom_rect = 0.115 if leg_cols == 2 and nrows == 1 else (0.085 if leg_cols == 2 else 0.065)
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=leg_cols,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.6,
        bbox_to_anchor=(0.5, 0.012),
    )

    top_rect = 0.895 if nrows > 1 else 0.835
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
