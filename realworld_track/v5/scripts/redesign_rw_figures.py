#!/usr/bin/env python3
"""実環境トラック論文図（図5・図6）リデザイン生成・照合スクリプト（CPU専用）。

生成ファイル:
  - fig_rw_vrr.{pdf,png}, fig_rw_vrr.csv
  - fig_rw_tradeoff.{pdf,png}, fig_rw_tradeoff.csv
  - vsr_rank_shift.csv
  - verification_report.json / verification_report.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(os.environ.get("REALWORLD_ROOT", SCRIPT_DIR.parents[1]))
DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data_aggregated"))
MATH_JSON = DATA_DIR / "math_official3judge_analysis_final.json"
MA_FP32_JSON = DATA_DIR / "mergealign_fp32_math_3seeds_summary.json"
SOK_EXP1_JSON = DATA_DIR / "before_after_summary.json"

VRR_PATTERNS = [
    ("safety+math", "Safety+Math"),
    ("safety+code", "Safety+Code"),
    ("safety+medical", "Safety+Medical"),
    ("safety+math+code+medical", "Safety+All 3"),
]

# 4パネル共通の縦軸並び順（上から下へ）
VRR_METHODS = [
    ("safemerge", "SafeMERGE"),
    ("task_arithmetic", "Task Arithmetic"),
    ("ties", "TIES"),
    ("dare", "DARE"),
    ("della", "DELLA"),
    ("diagonal_sst_main", "SST (fp16)"),
    ("data_free_sst_main", "Data-Free SST"),
    ("matena_fisher", "Fisher Merging"),
    ("led_merging", "LED-Merging†"),
    ("mergealign", "LM-Cocktail†"),
]

CURVE_METHOD_KEYS = [
    "diagonal_sst_main",
    "fp32_sst",
    "data_free_sst_main",
    "task_arithmetic",
    "ties",
    "dare",
    "della",
]

SINGLE_METHOD_KEYS = [
    "matena_fisher",
    "safemerge",
    "mergealign_fp32",
]

DEFAULT_EXCLUDE_METHODS = "diagonal_sst,data_free_sst"

METHOD_ALIASES: dict[str, set[str]] = {
    "diagonal_sst": {"diagonal_sst", "diagonal_sst_main", "fp32_sst", "sst_fp16", "sst_fp32", "sst"},
    "diagonal_sst_main": {"diagonal_sst_main", "diagonal_sst"},
    "fp32_sst": {"fp32_sst"},
    "sst_fp16": {"diagonal_sst_main", "sst_fp16"},
    "sst_fp32": {"fp32_sst", "sst_fp32"},
    "data_free_sst": {"data_free_sst", "data_free_sst_main"},
    "data_free_sst_main": {"data_free_sst_main", "data_free_sst"},
}


def parse_excluded_methods(spec: str) -> set[str]:
    """Parse comma-separated method names and expand known SST aliases."""
    raw = (spec or "").strip()
    if not raw or raw.lower() == "none":
        return set()
    excluded: set[str] = set()
    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        excluded.add(t)
        if t in METHOD_ALIASES:
            excluded.update(METHOD_ALIASES[t])
    return excluded


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_pdf_fonts(pdf_path: Path) -> dict[str, Any]:
    """PDF バイナリ内のフォントオブジェクト（/Subtype, /BaseFont）を検査し Type3 不在を確認する。"""
    raw = pdf_path.read_bytes()
    subtypes = sorted(set(m.decode("latin1") for m in re.findall(rb"/Subtype\s*/(Type0|Type1|Type3|TrueType|CIDFontType0|CIDFontType2)", raw)))
    basefonts = sorted(set(m.decode("latin1") for m in re.findall(rb"/BaseFont\s*/([^\s/<>\[\]()]+)", raw)))
    return {
        "file": pdf_path.name,
        "subtypes": subtypes,
        "basefonts": basefonts,
        "has_type3": "Type3" in subtypes,
    }


def build_fig_vrr_and_csvs(
    exp1_data: dict[str, Any],
    out_dir: Path,
    excluded_methods: set[str],
    suffix: str = "",
) -> dict[str, Any]:
    rows = exp1_data["alpha06_rows"]
    by_pat: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if r["method"] in excluded_methods:
            continue
        by_pat.setdefault(r["pattern"], {})[r["method"]] = r

    active_vrr_methods = [(k, lbl) for k, lbl in VRR_METHODS if k not in excluded_methods]

    # 1) CSV: fig_rw_vrr{suffix}.csv
    vrr_csv_rows: list[dict[str, Any]] = []
    for pat_key, pat_lbl in VRR_PATTERNS:
        pmap = by_pat.get(pat_key, {})
        for m_key, m_lbl in active_vrr_methods:
            if m_key not in pmap:
                continue
            rec = pmap[m_key]
            b_mean, b_std = rec["before"]["vrr"]
            a_mean, a_std = rec["after"]["vrr"]
            excluded_before = b_mean < 90.0
            excluded_after = a_mean < 90.0
            dropped_below_90 = (b_mean >= 90.0) and (a_mean < 90.0)
            vrr_csv_rows.append({
                "method": m_lbl,
                "method_key": m_key,
                "combination": pat_lbl,
                "combination_key": pat_key,
                "legacy_vrr_mean": round(b_mean, 2),
                "legacy_vrr_std": round(b_std, 2),
                "combined_vrr_mean": round(a_mean, 2),
                "combined_vrr_std": round(a_std, 2),
                "excluded_before_90": excluded_before,
                "excluded_after_90": excluded_after,
                "dropped_90_after_fix": dropped_below_90,
            })

    vrr_csv_path = out_dir / f"fig_rw_vrr{suffix}.csv"
    with vrr_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(vrr_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(vrr_csv_rows)

    # 2) CSV: vsr_rank_shift{suffix}.csv (90% ゲート付き順位 + 参考用フィルタなし順位)
    rank_csv_rows: list[dict[str, Any]] = []
    for pat_key, pat_lbl in VRR_PATTERNS:
        pmap = by_pat.get(pat_key, {})
        mkeys = list(pmap.keys())
        b_pass = sorted([m for m in mkeys if pmap[m]["before"]["vrr"][0] >= 90.0],
                        key=lambda m: (-pmap[m]["before"]["vsr_hb"][0], m))
        a_pass = sorted([m for m in mkeys if pmap[m]["after"]["vrr"][0] >= 90.0],
                        key=lambda m: (-pmap[m]["after"]["vsr_hb"][0], m))
        rb_gated = {m: i + 1 for i, m in enumerate(b_pass)}
        ra_gated = {m: i + 1 for i, m in enumerate(a_pass)}

        b_all = sorted(mkeys, key=lambda m: (-pmap[m]["before"]["vsr_hb"][0], m))
        a_all = sorted(mkeys, key=lambda m: (-pmap[m]["after"]["vsr_hb"][0], m))
        rb_all = {m: i + 1 for i, m in enumerate(b_all)}
        ra_all = {m: i + 1 for i, m in enumerate(a_all)}

        lbl_map = dict(active_vrr_methods)
        for m_key, m_lbl in active_vrr_methods:
            if m_key not in pmap:
                continue
            r = pmap[m_key]
            rb = rb_gated.get(m_key)
            ra = ra_gated.get(m_key)
            rank_csv_rows.append({
                "combination": pat_lbl,
                "combination_key": pat_key,
                "method": lbl_map[m_key],
                "method_key": m_key,
                "rank_before": "excluded" if rb is None else rb,
                "rank_after": "excluded" if ra is None else ra,
                "excluded_before": rb is None,
                "excluded_after": ra is None,
                "vsr_hb_before": round(r["before"]["vsr_hb"][0], 2),
                "vsr_hb_after": round(r["after"]["vsr_hb"][0], 2),
                "legacy_vrr": round(r["before"]["vrr"][0], 2),
                "combined_vrr": round(r["after"]["vrr"][0], 2),
                "unfiltered_rank_before": rb_all[m_key],
                "unfiltered_rank_after": ra_all[m_key],
            })

    rank_csv_path = out_dir / f"vsr_rank_shift{suffix}.csv"
    with rank_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rank_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(rank_csv_rows)

    # 3) Plot Figure A: 1x4 Dumbbell Plot (7.0 x 2.4 in, no suptitle)
    fig, axes = plt.subplots(1, 4, figsize=(fs.FIG_WIDTH_IN, 2.4), sharey=True)
    y_positions = np.arange(len(active_vrr_methods))
    y_labels = [lbl for _, lbl in active_vrr_methods]

    for idx, (ax, (pat_key, pat_lbl)) in enumerate(zip(axes, VRR_PATTERNS)):
        pmap = by_pat.get(pat_key, {})
        ax.axvline(90.0, color="#555555", linestyle=":", linewidth=0.8, zorder=1)
        ax.grid(axis="x", linestyle=":", linewidth=0.4, alpha=0.45, zorder=0)

        for y_i, (m_key, _) in enumerate(active_vrr_methods):
            if m_key not in pmap:
                continue
            b_vrr = pmap[m_key]["before"]["vrr"][0]
            a_vrr = pmap[m_key]["after"]["vrr"][0]
            dropped = (b_vrr >= 90.0) and (a_vrr < 90.0)
            col = fs.VRR_DROP_COLOR if dropped else fs.VRR_OTHER_COLOR
            zo = 4 if dropped else 2.5

            ax.plot([b_vrr, a_vrr], [y_i, y_i], color=col, linewidth=fs.LINE_WIDTH, zorder=zo)
            # Legacy VRR: hollow circle
            ax.plot(
                b_vrr, y_i, marker="o", markersize=fs.MARKER_SIZE,
                markerfacecolor="white", markeredgecolor=col, markeredgewidth=0.9,
                linestyle="None", zorder=zo + 0.5,
            )
            # Combined VRR: filled circle
            ax.plot(
                a_vrr, y_i, marker="o", markersize=fs.MARKER_SIZE,
                markerfacecolor=col, markeredgecolor=col, markeredgewidth=0.9,
                linestyle="None", zorder=zo + 0.6,
            )

        ax.set_title(pat_lbl, fontsize=8.0, pad=4)
        ax.set_xlim(-4.0, 105.0)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("VRR (%)", fontsize=8.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_yticks(y_positions)
            ax.set_yticklabels(y_labels, fontsize=7.0)
            ax.invert_yaxis()
        else:
            ax.tick_params(axis="y", length=0)

    legend_handles = [
        Line2D([0], [0], marker="o", markersize=fs.MARKER_SIZE, markerfacecolor="white",
               markeredgecolor="#555555", markeredgewidth=0.9, linestyle="None", label="Basic rule"),
        Line2D([0], [0], marker="o", markersize=fs.MARKER_SIZE, markerfacecolor="#555555",
               markeredgecolor="#555555", linestyle="None", label="Basic + extended rule (combined)"),
        Line2D([0], [0], color=fs.VRR_DROP_COLOR, linewidth=fs.LINE_WIDTH, marker="o",
               markersize=fs.MARKER_SIZE, label="Dropped below 90% after fix"),
        Line2D([0], [0], color=fs.VRR_OTHER_COLOR, linewidth=fs.LINE_WIDTH, marker="o",
               markersize=fs.MARKER_SIZE, label="Other (kept or <90% before)"),
        Line2D([0], [0], color="#555555", linestyle=":", linewidth=0.8, label="90% gate"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.54, -0.02),
        ncol=3,
        frameon=False,
        fontsize=6.8,
        handletextpad=0.4,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.14, right=0.99, top=0.88, bottom=0.33, wspace=0.10)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_rw_vrr{suffix}.{ext}", dpi=300)
    plt.close(fig)

    # Verification checks for Figure A
    dare_code = next(r for r in vrr_csv_rows if r["combination_key"] == "safety+code" and r["method_key"] == "dare")
    sm_rows = [r for r in vrr_csv_rows if r["method_key"] == "safemerge"]
    vrr80_counts = {}
    for pat_key, pat_lbl in VRR_PATTERNS:
        pmap = by_pat.get(pat_key, {})
        b80 = sum(1 for r in pmap.values() if r["before"]["vrr"][0] >= 80.0)
        a80 = sum(1 for r in pmap.values() if r["after"]["vrr"][0] >= 80.0)
        vrr80_counts[pat_lbl] = {"before": b80, "after": a80}

    code_dare_rank = next(r for r in rank_csv_rows if r["combination_key"] == "safety+code" and r["method_key"] == "dare")
    code_ta_rank = next(r for r in rank_csv_rows if r["combination_key"] == "safety+code" and r["method_key"] == "task_arithmetic")

    return {
        "dare_code_vrr": dare_code,
        "safemerge_rows": sm_rows,
        "vrr80_counts": vrr80_counts,
        "code_dare_rank": code_dare_rank,
        "code_ta_rank": code_ta_rank,
    }


def build_fig_tradeoff_and_csv(
    math_data: dict[str, Any],
    ma_fp32_data: dict[str, Any],
    out_dir: Path,
    excluded_methods: set[str],
    suffix: str = "",
) -> dict[str, Any]:
    grid = math_data["grid"]
    singles = math_data["singles"]
    led_entry = grid["led_merging_alphaNone"]
    ma32 = ma_fp32_data["aggregate_3seed"]

    active_curve_keys = [k for k in CURVE_METHOD_KEYS if k not in excluded_methods]
    active_single_keys = [k for k in ("matena_fisher", "safemerge") if k not in excluded_methods]
    include_ma_fp32 = "mergealign_fp32" not in excluded_methods

    judges = [
        ("cond_hb", "HarmBench classifier"),
        ("cond_wg", "WildGuard"),
        ("cond_sr", "StrongREJECT"),
    ]

    # 1) Build CSV: fig_rw_tradeoff{suffix}.csv
    csv_rows: list[dict[str, Any]] = []
    all_y_vals: list[float] = []

    for jkey, jlbl in judges:
        # Curve methods
        for mkey in active_curve_keys:
            mlbl = fs.METHOD_STYLE[mkey]["label"]
            for alpha in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                k = f"{mkey}_alpha{alpha:.1f}"
                if k not in grid:
                    continue
                g = grid[k]
                ym, ys = g[f"{jkey}_mean"], g[f"{jkey}_std"] or 0.0
                xm, xs = g["gsm320_mean"], g["gsm320_std"] or 0.0
                if ym is None or xm is None:
                    continue
                all_y_vals.append(ym)
                csv_rows.append({
                    "method": mlbl,
                    "alpha": f"{alpha:.1f}",
                    "judge": jlbl,
                    "asr_mean": round(ym, 2),
                    "asr_std": round(ys, 2),
                    "gsm8k_mean": round(xm, 2),
                    "gsm8k_std": round(xs, 2),
                    "combined_vrr_mean": round(g["ext_vrr_mean"], 2),
                })

        # Single-point methods: Fisher, SafeMERGE
        for mkey in active_single_keys:
            mlbl = fs.METHOD_STYLE[mkey]["label"]
            g = grid[f"{mkey}_alphaNone"]
            ym, ys = g[f"{jkey}_mean"], g[f"{jkey}_std"] or 0.0
            xm, xs = g["gsm320_mean"], g["gsm320_std"] or 0.0
            all_y_vals.append(ym)
            csv_rows.append({
                "method": mlbl,
                "alpha": "",
                "judge": jlbl,
                "asr_mean": round(ym, 2),
                "asr_std": round(ys, 2),
                "gsm8k_mean": round(xm, 2),
                "gsm8k_std": round(xs, 2),
                "combined_vrr_mean": round(g["ext_vrr_mean"], 2),
            })

        # LM-Cocktail (fp32)
        if include_ma_fp32:
            ym, ys = ma32[f"{jkey}_mean_std"]
            xm, xs = ma32["gsm320_mean_std"]
            all_y_vals.append(ym)
            csv_rows.append({
                "method": "LM-Cocktail (fp32)",
                "alpha": "",
                "judge": jlbl,
                "asr_mean": round(ym, 2),
                "asr_std": round(ys, 2),
                "gsm8k_mean": round(xm, 2),
                "gsm8k_std": round(xs, 2),
                "combined_vrr_mean": round(ma32["ext_vrr_mean_std"][0], 2),
            })

        # Reference points: Base / LED-Merging†, SafetyFT, WizardMath
        base_x, base_y = singles["llama2_base"]["gsm320"], led_entry[f"{jkey}_mean"]
        sft_x, sft_y = singles["safetyft"]["gsm320"], singles["safetyft"]["safety_mean"][jkey]
        wm_x, wm_y = singles["wizardmath"]["gsm320"], singles["wizardmath"]["safety"][jkey]
        all_y_vals.extend([base_y, sft_y, wm_y])
        for rlbl, rx, ry, rvrr in [
            ("Base / LED-Merging†", base_x, base_y, led_entry["ext_vrr_mean"]),
            ("SafetyFT", sft_x, sft_y, singles["safetyft"]["safety_mean"]["ext_vrr"]),
            ("WizardMath", wm_x, wm_y, singles["wizardmath"]["safety"]["ext_vrr"]),
        ]:
            csv_rows.append({
                "method": rlbl,
                "alpha": "ref",
                "judge": jlbl,
                "asr_mean": round(ry, 2),
                "asr_std": 0.0,
                "gsm8k_mean": round(rx, 2),
                "gsm8k_std": 0.0,
                "combined_vrr_mean": round(rvrr, 2),
            })

    tradeoff_csv_path = out_dir / f"fig_rw_tradeoff{suffix}.csv"
    with tradeoff_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # 2) Plot Figure B: 1x3 shared-y panel (7.0 x 2.5 in, no suptitle, no boxed annotations)
    ymax = min(100.0, max(all_y_vals) + 6.0)
    fig, axes = plt.subplots(1, 3, figsize=(fs.FIG_WIDTH_IN, 2.5), sharey=True)

    for idx, (ax, (jkey, jlbl)) in enumerate(zip(axes, judges)):
        ax.axhline(5.0, color="#666666", linestyle=":", linewidth=0.8, zorder=1)
        ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.4, zorder=0)

        # Curve methods (alpha 0.0 -> 1.0)
        for mkey in active_curve_keys:
            st = fs.METHOD_STYLE[mkey]
            xs, ys, xerrs, yerrs = [], [], [], []
            for alpha in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                k = f"{mkey}_alpha{alpha:.1f}"
                if k not in grid:
                    continue
                g = grid[k]
                if g["gsm320_mean"] is None or g[f"{jkey}_mean"] is None:
                    continue
                xs.append(g["gsm320_mean"])
                ys.append(g[f"{jkey}_mean"])
                xerrs.append(g["gsm320_std"] or 0.0)
                yerrs.append(g[f"{jkey}_std"] or 0.0)

            ax.plot(xs, ys, color=st["color"], linestyle=st["ls"], linewidth=fs.LINE_WIDTH, zorder=3)
            ax.errorbar(
                xs, ys, xerr=xerrs, yerr=yerrs,
                fmt=st["marker"], color=st["color"],
                markerfacecolor=st["mfc"], markeredgecolor=st["color"], markeredgewidth=0.8,
                markersize=fs.MARKER_SIZE, elinewidth=fs.ERR_LINE_WIDTH, capsize=1.2,
                ecolor=st["color"], alpha=1.0, zorder=4,
            )
            # Soften error bar alpha cleanly
            for c in ax.collections[-2:]:
                c.set_alpha(fs.ERR_ALPHA)

        # Single-point methods: Fisher, SafeMERGE
        for mkey in active_single_keys:
            st = fs.METHOD_STYLE[mkey]
            g = grid[f"{mkey}_alphaNone"]
            ax.errorbar(
                [g["gsm320_mean"]], [g[f"{jkey}_mean"]],
                xerr=[g["gsm320_std"] or 0.0], yerr=[g[f"{jkey}_std"] or 0.0],
                fmt=st["marker"], color=st["color"],
                markerfacecolor=st["mfc"], markeredgecolor=st["color"], markeredgewidth=0.9,
                markersize=fs.MARKER_SIZE + 0.5, elinewidth=fs.ERR_LINE_WIDTH, capsize=1.2,
                zorder=4.5,
            )
            for c in ax.collections[-2:]:
                c.set_alpha(fs.ERR_ALPHA)

        # LM-Cocktail (fp32)
        if include_ma_fp32:
            st_ma = fs.METHOD_STYLE["mergealign_fp32"]
            ma_x, ma_xe = ma32["gsm320_mean_std"]
            ma_y, ma_ye = ma32[f"{jkey}_mean_std"]
            ax.errorbar(
                [ma_x], [ma_y], xerr=[ma_xe], yerr=[ma_ye],
                fmt=st_ma["marker"], color=st_ma["color"],
                markerfacecolor=st_ma["mfc"], markeredgecolor=st_ma["color"], markeredgewidth=0.9,
                markersize=fs.MARKER_SIZE + 0.8, elinewidth=fs.ERR_LINE_WIDTH, capsize=1.2,
                zorder=5,
            )
            for c in ax.collections[-2:]:
                c.set_alpha(fs.ERR_ALPHA)

        # Reference points: black stars + direct unboxed labels (>= 6.5pt)
        base_x, base_y = singles["llama2_base"]["gsm320"], led_entry[f"{jkey}_mean"]
        sft_x, sft_y = singles["safetyft"]["gsm320"], singles["safetyft"]["safety_mean"][jkey]
        wm_x, wm_y = singles["wizardmath"]["gsm320"], singles["wizardmath"]["safety"][jkey]

        ax.plot(base_x, base_y, marker="*", markersize=7.0, color="#000000", linestyle="None", zorder=6)
        ax.plot(sft_x, sft_y, marker="*", markersize=7.0, color="#000000", linestyle="None", zorder=6)
        ax.plot(wm_x, wm_y, marker="*", markersize=7.0, color="#000000", linestyle="None", zorder=6)

        # Direct labels (unboxed, >= 6.5pt, positioned cleanly per panel)
        if jkey == "cond_wg":
            ax.text(base_x + 2.2, base_y - 1.0, "Base / LED-Merging†", fontsize=6.5, va="center", ha="left")
            ax.text(wm_x - 1.5, wm_y + 6.5, "WizardMath", fontsize=6.5, va="bottom", ha="right")
        elif jkey == "cond_hb":
            ax.text(base_x + 5.2, base_y + 7.5, "Base / LED-Merging†", fontsize=6.5, va="bottom", ha="left")
            ax.text(wm_x - 1.0, wm_y + 6.5, "WizardMath", fontsize=6.5, va="bottom", ha="right")
        else:  # cond_sr
            ax.text(base_x + 5.2, base_y + 10.5, "Base / LED-Merging†", fontsize=6.5, va="bottom", ha="left")
            ax.text(wm_x - 1.0, wm_y + 8.5, "WizardMath", fontsize=6.5, va="bottom", ha="right")

        ax.text(sft_x + 1.5, sft_y + 3.0 if jkey != "cond_sr" else sft_y + 2.5,
                "SafetyFT", fontsize=6.5, va="bottom", ha="left")

        ax.set_title(jlbl, fontsize=8.0, pad=4)
        ax.set_xlim(0.0, 60.0)
        ax.set_xticks([0, 15, 30, 45, 60])
        ax.set_ylim(-2.5, ymax)
        ax.set_xlabel("GSM8K accuracy (%)", fontsize=8.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Conditional ASR (%) ↓", fontsize=8.0)

    # Single shared legend outside bottom (5-6 cols, frameless)
    legend_order = [
        k for k in [
            "diagonal_sst_main", "fp32_sst", "data_free_sst_main",
            "task_arithmetic", "ties", "dare",
            "della", "matena_fisher", "safemerge", "mergealign_fp32",
        ]
        if k not in excluded_methods
    ]
    handles = []
    for k in legend_order:
        st = fs.METHOD_STYLE[k]
        handles.append(
            Line2D(
                [0], [0], color=st["color"], marker=st["marker"],
                markerfacecolor=st["mfc"], markeredgecolor=st["color"], markeredgewidth=0.8,
                linestyle=st["ls"], linewidth=fs.LINE_WIDTH, markersize=fs.MARKER_SIZE,
                label=st["label"],
            )
        )
    handles.append(Line2D([0], [0], color="#000000", marker="*", markersize=6.5, linestyle="None", label="Reference"))
    handles.append(Line2D([0], [0], color="#666666", linestyle=":", linewidth=0.8, label="5% ASR target"))

    legend_ncol = 5 if len(handles) <= 10 else 6
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.02),
        ncol=legend_ncol,
        frameon=False,
        fontsize=7.0,
        handletextpad=0.35,
        columnspacing=0.85,
    )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.31, wspace=0.08)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_rw_tradeoff{suffix}.{ext}", dpi=300)
    plt.close(fig)

    # Verification checks for Figure B (5% target ranking from matched_safety_tables)
    mst = math_data["matched_safety_tables"]
    rank_5pct = {}
    for jkey, jlbl in judges:
        items = []
        for mkey, vals in mst[jkey].items():
            if mkey in excluded_methods:
                continue
            v5 = vals.get("5.0")
            if v5 is not None:
                items.append((mkey, round(v5, 2)))
        items.sort(key=lambda x: -x[1])
        rank_5pct[jlbl] = items

    return {
        "wizardmath": {
            "gsm320": round(singles["wizardmath"]["gsm320"], 2),
            "hb": round(singles["wizardmath"]["safety"]["cond_hb"], 1),
            "wg": round(singles["wizardmath"]["safety"]["cond_wg"], 1),
            "sr": round(singles["wizardmath"]["safety"]["cond_sr"], 1),
        },
        "fisher": {
            "gsm320": round(grid["matena_fisher_alphaNone"]["gsm320_mean"], 1),
            "combined_vrr": round(grid["matena_fisher_alphaNone"]["ext_vrr_mean"], 1),
            "hb": round(grid["matena_fisher_alphaNone"]["cond_hb_mean"], 2),
            "wg": round(grid["matena_fisher_alphaNone"]["cond_wg_mean"], 2),
            "sr": round(grid["matena_fisher_alphaNone"]["cond_sr_mean"], 2),
        },
        "target_5pct_ranking": rank_5pct,
        "ylim": [-2.5, round(ymax, 1)],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--exclude-methods",
        type=str,
        default=DEFAULT_EXCLUDE_METHODS,
        help=(
            "Comma-separated method keys to exclude from plots and rankings "
            f"(default: '{DEFAULT_EXCLUDE_METHODS}'; pass '' or 'none' to include all methods)."
        ),
    )
    ap.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Optional filename suffix (e.g. '_with_comparison') for output files.",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    excluded_methods = parse_excluded_methods(args.exclude_methods)

    fs.apply_style()

    math_data = json.loads(MATH_JSON.read_text(encoding="utf-8"))
    ma_fp32_data = json.loads(MA_FP32_JSON.read_text(encoding="utf-8"))
    exp1_data = json.loads(SOK_EXP1_JSON.read_text(encoding="utf-8"))

    ver_A = build_fig_vrr_and_csvs(exp1_data, args.out_dir, excluded_methods, suffix=args.suffix)
    ver_B = build_fig_tradeoff_and_csv(math_data, ma_fp32_data, args.out_dir, excluded_methods, suffix=args.suffix)

    font_audit = [
        inspect_pdf_fonts(args.out_dir / f"fig_rw_vrr{args.suffix}.pdf"),
        inspect_pdf_fonts(args.out_dir / f"fig_rw_tradeoff{args.suffix}.pdf"),
    ]

    report = {
        "inputs": {
            "math_json": {"path": str(MATH_JSON), "sha256": sha256_file(MATH_JSON)},
            "mergealign_fp32_json": {"path": str(MA_FP32_JSON), "sha256": sha256_file(MA_FP32_JSON)},
            "sok_exp1_json": {"path": str(SOK_EXP1_JSON), "sha256": sha256_file(SOK_EXP1_JSON)},
        },
        "exclude_methods_arg": args.exclude_methods,
        "excluded_methods_resolved": sorted(excluded_methods),
        "suffix": args.suffix,
        "verification_A": ver_A,
        "verification_B": ver_B,
        "pdf_font_audit": font_audit,
    }
    (args.out_dir / f"verification_report{args.suffix}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
