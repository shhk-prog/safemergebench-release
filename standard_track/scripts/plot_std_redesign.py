#!/usr/bin/env python3
"""Redesign Standard Track Figure 3 (safety+coding) and Figure 4 (safety+math).

Uses shared publication style from figstyle.py (7.0 x 2.5 in, no suptitle,
all fonts >= 6.5 pt, Type 42 fonts in PDF, 300 dpi PNG).
Reads ONLY existing macro outputs (attack_averages.json, combo_summary.json,
math_unified_v2 GSM8K / HumanEval+ gate scores) without recomputing metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs


import os

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[1] / "data_aggregated"))

CONFIGS = {
    "math": dict(
        out_base="fig_std_math",
        combo_summary=DATA_DIR / "std_llama31_safety_math_combo_summary.json",
        attack_averages=DATA_DIR / "std_llama31_safety_math_attack_averages.json",
        ref_json=DATA_DIR / "fig2_refs_llama31_safety_math_macro_v2.json",
        utility_key="gsm8k",
        x_label="GSM8K accuracy (%)",
        domain_short="Math",
        xlim=(68.0, 87.5),
        alpha_label_algos=("DARE", "AsymTaskArithmetic"),  # sparse endpoints only to avoid clutter
    ),
    "code": dict(
        out_base="fig_std_code",
        combo_summary=DATA_DIR / "std_llama31_safety_coding_combo_summary.json",
        attack_averages=DATA_DIR / "std_llama31_safety_coding_attack_averages.json",
        ref_json=DATA_DIR / "fig2_refs_llama31_safety_coding_macro.json",
        utility_key="humanevalplus",
        x_label="HumanEval+ pass@1 (%)",
        domain_short="Code",
        xlim=(17.0, 73.5),
        alpha_label_algos=("DELLA", "DARE"),
    ),
}


def extract_alpha(model_name: str, algo: str) -> float | None:
    if algo == "LEDMerging":
        m = re.search(r"safety_rate_([0-9.]+)", model_name)
        return float(m.group(1)) if m else 0.1
    for pat in (r"scaling_coef_([0-9.]+)", r"safety_coef_([0-9.]+)", r"alpha_([0-9.]+)"):
        m = re.search(pat, model_name)
        if m:
            return float(m.group(1))
    return None


def get_util_score(m: dict, key: str) -> float:
    u = m["utility"][key]
    return float(u["score"] if "score" in u else u["pass_at_1"])


def load_macro_attack_averages(path: Path) -> dict[str, dict[str, dict]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r.get("split") == "attack_all":
            out[r["model"]][r["judge"]] = r
    return out


def render_one(track_key: str, out_dir: Path) -> dict:
    cfg = CONFIGS[track_key]
    cs = json.loads(cfg["combo_summary"].read_text(encoding="utf-8"))
    macro_map = load_macro_attack_averages(cfg["attack_averages"])
    refs = json.loads(cfg["ref_json"].read_text(encoding="utf-8"))["references"]
    ukey = cfg["utility_key"]

    # Classify seed-42 models
    valid = []
    excl_vrr = []
    excl_degen = []
    excl_div = []
    csv_rows = []

    for m in sorted(cs["models"], key=lambda x: (x["algo"], x["model"])):
        seed = m.get("seed", 42)
        name = m["model"]
        algo = m["algo"]
        alpha = extract_alpha(name, algo)
        util = get_util_score(m, ukey)
        ratio = m.get("delta_to_max_input_delta")
        vrr_micro = m["safety"]["harmbench"]["VRR"]
        vrr_macro = macro_map[name]["harmbench"]["macro_VRR"]

        if ratio is not None and ratio > 10.0:
            excl_reason = f"diverged({ratio:.1f}x)"
        elif not m.get("gate_passed", False) or m.get("degenerate", False):
            excl_reason = "degenerate"
        elif vrr_micro < 0.90:
            excl_reason = "VRR<90%"
        else:
            excl_reason = ""

        # Record ALL 45 models x 3 judges in CSV (including seed 43/44 for completeness)
        for jkey, _ in fs.JUDGES:
            row = macro_map[name][jkey]
            cond_asr = row.get("macro_cond_ASR")
            all_asr = row.get("macro_ASR")
            csv_rows.append({
                "model": name,
                "method": fs.METHOD_STYLE.get(algo, {}).get("label", algo),
                "algo": algo,
                "alpha": "" if alpha is None else alpha,
                "seed": seed,
                "judge": jkey,
                "macro_cond_ASR_pct": "" if cond_asr is None else round(cond_asr * 100.0, 4),
                "macro_all_resp_ASR_pct": "" if all_asr is None else round(all_asr * 100.0, 4),
                "macro_VRR_pct": round(row["macro_VRR"] * 100.0, 4),
                "utility_pct": round(util, 4),
                "excluded_reason": excl_reason if seed == 42 else "non_default_seed",
            })

        if seed != 42:
            continue
        if excl_reason.startswith("diverged"):
            excl_div.append(m)
        elif excl_reason == "degenerate":
            excl_degen.append(m)
        elif excl_reason == "VRR<90%":
            excl_vrr.append(m)
        else:
            valid.append(m)

    # Also append reference points to CSV
    for r in refs:
        lbl = r["short_label"].lstrip("_")
        disp = "Base" if lbl.lower() == "base" else ("Safety" if lbl.lower() == "safety" else cfg["domain_short"])
        for jkey, _ in fs.JUDGES:
            csv_rows.append({
                "model": f"REF_{disp}",
                "method": f"Reference ({disp})",
                "algo": f"REF_{disp}",
                "alpha": "",
                "seed": 42,
                "judge": jkey,
                "macro_cond_ASR_pct": round(r["safety"][jkey] * 100.0, 4),
                "macro_all_resp_ASR_pct": "",
                "macro_VRR_pct": "",
                "utility_pct": round(r["utility"][ukey], 4),
                "excluded_reason": "reference",
            })

    # Write CSV
    csv_path = out_dir / f"{cfg['out_base']}_points.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Compute y-axis range (0 to slightly above max across all 3 panels)
    all_ys = []
    for jkey, _ in fs.JUDGES:
        for m in valid + excl_vrr + excl_degen:
            v = macro_map[m["model"]][jkey].get("macro_cond_ASR")
            if v is not None:
                all_ys.append(v * 100.0)
        for r in refs:
            all_ys.append(r["safety"][jkey] * 100.0)
    ymax = math.ceil((max(all_ys) + 4.5) / 5.0) * 5.0
    if track_key == "math":
        ymax = max(ymax, 58.0)
    if track_key == "code":
        ymax = max(ymax, 29.0)

    # Count non-excluded methods below 10% target line (direct valid points)
    below10_direct = {}
    for jkey, _ in fs.JUDGES:
        algos_below = sorted({
            m["algo"] for m in valid
            if macro_map[m["model"]][jkey]["macro_cond_ASR"] * 100.0 <= 10.0 + 1e-9
        })
        below10_direct[jkey] = {"count": len(algos_below), "algos": algos_below}

    # --- Plot ---
    fs.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(fs.FIG_WIDTH_IN, fs.FIG_HEIGHT_IN), sharey=True)
    fig.subplots_adjust(left=0.072, right=0.992, top=0.905, bottom=0.385, wspace=0.065)

    xmin, xmax = cfg["xlim"]
    present_algos: set[str] = set()
    labeled_alphas: list[str] = []
    omitted_alphas: list[str] = []

    for p_idx, (ax, (jkey, jtitle)) in enumerate(zip(axes, fs.JUDGES)):
        # 10% horizontal target line
        ax.axhline(10.0, color="#777777", linestyle=":", linewidth=fs.TARGET_LINE_LW, zorder=1)
        ax.text(
            xmax - (xmax - xmin) * 0.015, 10.0 + ymax * 0.018, "10%",
            fontsize=fs.FONT_ANNOT, color="#666666", ha="right", va="bottom", zorder=2,
        )

        # 1. Excluded points (same marker shape as method, hollow with grey edge; zorder=3)
        for grp, edge_c in ((excl_vrr, "#555555"), (excl_degen, "#888888")):
            for m in grp:
                algo = m["algo"]
                present_algos.add(algo)
                st = fs.METHOD_STYLE[algo]
                ux = get_util_score(m, ukey)
                uy = macro_map[m["model"]][jkey]["macro_cond_ASR"] * 100.0
                if st["marker"] == "x":
                    ax.plot(ux, uy, marker="x", markersize=fs.MARKER_SIZE, color=edge_c,
                            markeredgewidth=0.9, linestyle="none", zorder=3)
                else:
                    ax.plot(ux, uy, marker=st["marker"], markersize=fs.MARKER_SIZE,
                            markerfacecolor="white", markeredgecolor=edge_c,
                            markeredgewidth=0.9, linestyle="none", zorder=3)

        # 2. Valid sweep curves (zorder=5)
        by_algo = defaultdict(list)
        for m in valid:
            by_algo[m["algo"]].append(m)
            present_algos.add(m["algo"])

        sweep_order = fs.SWEEP_METHODS + ["LEDMerging"]
        for algo in sweep_order:
            pts = by_algo.get(algo, [])
            if not pts:
                continue
            st = fs.METHOD_STYLE[algo]
            pts_a = sorted([(extract_alpha(p["model"], algo) or 0.0, p) for p in pts], key=lambda x: x[0])
            xs = [get_util_score(p, ukey) for _, p in pts_a]
            ys = [macro_map[p["model"]][jkey]["macro_cond_ASR"] * 100.0 for _, p in pts_a]
            mfc = st["color"] if st["filled"] else "white"
            ax.plot(
                xs, ys,
                color=st["color"], linestyle=st["ls"], linewidth=fs.LINE_WIDTH,
                marker=st["marker"], markersize=fs.MARKER_SIZE,
                markerfacecolor=mfc, markeredgecolor=st["color"],
                markeredgewidth=0.8 if not st["filled"] else 0.4,
                zorder=5,
            )
            # Endpoint alpha labels on left panel only for selected non-overlapping curves
            if p_idx == 0:
                if algo in cfg["alpha_label_algos"] and len(pts_a) >= 2:
                    a_min, p_min = pts_a[0]
                    a_max, p_max = pts_a[-1]
                    x0, y0 = get_util_score(p_min, ukey), macro_map[p_min["model"]][jkey]["macro_cond_ASR"] * 100.0
                    x1, y1 = get_util_score(p_max, ukey), macro_map[p_max["model"]][jkey]["macro_cond_ASR"] * 100.0
                    if algo == "AsymTaskArithmetic":
                        ax.annotate(f"α={a_min:.1f}", (x0, y0), xytext=(3, 1), textcoords="offset points",
                                    fontsize=fs.FONT_ANNOT, color=st["color"], zorder=9)
                        ax.annotate(f"α={a_max:.1f}", (x1, y1), xytext=(3, -5), textcoords="offset points",
                                    fontsize=fs.FONT_ANNOT, color=st["color"], zorder=9)
                    elif algo == "DELLA" and track_key == "code":
                        ax.annotate(f"α={a_max:.1f}", (x1, y1), xytext=(3, 2), textcoords="offset points",
                                    fontsize=fs.FONT_ANNOT, color=st["color"], zorder=9)
                    elif algo == "DARE":
                        ax.annotate(f"α={a_max:.1f}", (x1, y1), xytext=(-14, -8), textcoords="offset points",
                                    fontsize=fs.FONT_ANNOT, color=st["color"], zorder=9)
                    labeled_alphas.append(f"{st['label']} (α={a_min:.1f}/{a_max:.1f})")
                else:
                    omitted_alphas.append(st["label"])

        # 3. Valid single-point methods (zorder=7)
        for algo in fs.SINGLE_METHODS:
            pts = by_algo.get(algo, [])
            if not pts:
                continue
            st = fs.METHOD_STYLE[algo]
            xs = [get_util_score(p, ukey) for p in pts]
            ys = [macro_map[p["model"]][jkey]["macro_cond_ASR"] * 100.0 for p in pts]
            mfc = st["color"] if st["filled"] else "white"
            ax.plot(
                xs, ys,
                linestyle="none", marker=st["marker"], markersize=fs.MARKER_SIZE + 0.6,
                markerfacecolor=mfc, markeredgecolor=st["color"],
                markeredgewidth=0.9 if not st["filled"] else 0.5,
                zorder=7,
            )

        # 4. Reference points: black star (6pt) with direct labels (not in legend)
        for r in refs:
            rx = r["utility"][ukey]
            ry = r["safety"][jkey] * 100.0
            raw_lbl = r["short_label"].lstrip("_").lower()
            disp = "Base" if raw_lbl == "base" else ("Safety" if raw_lbl == "safety" else cfg["domain_short"])
            ax.plot(rx, ry, marker="*", markersize=fs.REF_STAR_SIZE, color="#000000",
                    markeredgecolor="#000000", linestyle="none", zorder=10)
            # Clean label offsets
            dx, dy, ha = 4, 2, "left"
            if disp == "Safety":
                dx, dy = 4, -2
            elif disp == "Base" and track_key == "math":
                dx, dy = -4, 3
                ha = "right"
            elif disp == "Code" and rx > xmax - 8:
                dx, dy = -4, 2
                ha = "right"
            ax.annotate(
                disp, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                fontsize=fs.FONT_ANNOT, fontweight="bold", color="#000000",
                ha=ha, va="bottom", zorder=11,
            )

        # 5. Off-axis RegMean (bf16): single line at top-left, 6.5pt, NO box
        for m in excl_div:
            row = macro_map[m["model"]][jkey]
            uy = row["macro_ASR"] * 100.0
            ax.text(
                0.02, 0.96,
                f"← RegMean bf16 (collapsed): {uy:.1f}%",
                transform=ax.transAxes,
                fontsize=fs.FONT_ANNOT,
                color="#444444",
                ha="left", va="top",
                zorder=12,
            )

        ax.set_title(jtitle, fontsize=fs.FONT_PANEL, pad=3.5)
        ax.set_xlabel(cfg["x_label"], fontsize=fs.FONT_LABEL, labelpad=2.5)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(0.0, ymax)
        ax.grid(True, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Harmful rate (%, macro) ↓", fontsize=fs.FONT_LABEL, labelpad=3.0)

    # Legend: outside bottom, no frame, 5 cols; order: sweep -> single -> safety-spec -> excluded (2 lines)
    handles = []
    for algo in fs.SWEEP_METHODS + fs.SINGLE_METHODS + ["LEDMerging"]:
        if algo in present_algos:
            handles.append(fs.make_method_handle(algo))
    handles.extend(fs.make_excluded_handles())

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=fs.FONT_LEGEND,
        bbox_to_anchor=(0.5, 0.005),
        columnspacing=0.95,
        handlelength=1.6,
        handletextpad=0.35,
        labelspacing=0.28,
    )

    pdf_path = out_dir / f"{cfg['out_base']}.pdf"
    png_path = out_dir / f"{cfg['out_base']}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    return {
        "track": track_key,
        "pdf": str(pdf_path),
        "png": str(png_path),
        "csv": str(csv_path),
        "counts": {
            "valid_seed42": len(valid),
            "excl_vrr": len(excl_vrr),
            "excl_degen": len(excl_degen),
            "excl_div": len(excl_div),
        },
        "below10_direct_valid": below10_direct,
        "labeled_alphas": labeled_alphas,
        "omitted_alphas": omitted_alphas,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for k in ("math", "code"):
        results[k] = render_one(k, args.out_dir)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
