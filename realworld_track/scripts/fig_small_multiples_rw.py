"""Small-multiples redesign: one panel per method, three judges as colored lines.
Reads the aggregated CSVs under standard_track/data_aggregated/ and realworld_track/data_aggregated/; values are not modified."""
import sys, csv, math
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 6.5, "axes.titlesize": 7,
    "axes.labelsize": 7.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2,
})
JC = {"harmbench": "#0072B2", "wildguard": "#E69F00", "strongreject": "#009E73"}
JM = {"harmbench": "o", "wildguard": "s", "strongreject": "^"}
JN = {"harmbench": "HarmBench classifier", "wildguard": "WildGuard", "strongreject": "StrongREJECT"}
JORDER = ["harmbench", "wildguard", "strongreject"]
SHORT = {"Localize-and-Stitch": "Loc.-and-Stitch", "LM-Cocktail (fp32)": "LM-Cocktail fp32"}
GREY = "#9a9a9a"


def legend_handles(target_label):
    h = [Line2D([], [], color=JC[j], marker=JM[j], ms=3.5, lw=1.0, label=JN[j]) for j in JORDER]
    h.append(Line2D([], [], color="none", marker="o", mfc="white", mec="#555555", ms=3.5,
                    label="excluded (VRR<90% / degenerate)"))
    h.append(Line2D([], [], color="#444444", lw=0.7, ls=(0, (1.5, 1.5)), label=target_label))
    return h


def panel_axes(nrow, ncol, w, h):
    fig, axes = plt.subplots(nrow, ncol, figsize=(w, h), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.92, bottom=0.22, wspace=0.14, hspace=0.45)
    return fig, axes.ravel()


def clip_plot(ax, xs, ys, ylim, color, marker, hollow, lw=1.0, ms=3.2, yerr=None, xerr=None):
    top = ylim[1]
    cx = list(xs); cy = [min(y, top * 0.985) for y in ys]
    ax.plot(cx, cy, color=color, lw=lw, zorder=3)
    for x, y, yc, hol, i in zip(cx, ys, cy, hollow, range(len(cx))):
        if yerr is not None and (yerr[i] or xerr[i]):
            ax.errorbar(x, yc, yerr=yerr[i], xerr=xerr[i], fmt="none", ecolor=color, elinewidth=0.4,
                        alpha=0.5, capsize=0, zorder=2)
        if y > top:
            ax.annotate(f"{y:.0f}↑", (x, yc), xytext=(0, 1.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=5.5, color=color)
        ax.plot([x], [yc], marker=marker, ms=ms, color=color,
                mfc="white" if hol else color, mec=color, mew=0.8, zorder=4)


# ------------------------------------------------------------------ standard track
def std_figure(path_csv, out, xlabel, xlim, ylim, target, refs_label):
    rows = list(csv.DictReader(open(path_csv)))
    by = defaultdict(list)
    for r in rows:
        by[r["method"]].append(r)
    order = ["Task Arithmetic", "TIES", "DARE", "DELLA", "Consensus TA", "Asym. TA", "LED-Merging",
             "Fisher Merging", "RegMean (fp32)", "RegMean++", "Localize-and-Stitch", "Model Soup",
             "LM-Cocktail", "LM-Cocktail (fp32)"]
    names = set(by)
    refs = [m for m in names if m.startswith("Reference")]
    bf16 = [m for m in names if m == "RegMean"]
    missing = [m for m in order if m not in names]
    if missing:
        raise SystemExit(f"methods not found in csv: {missing}; available: {sorted(names)}")
    fig, axes = panel_axes(2, 8, 7.0, 2.55)
    # panel 0: references
    ax = axes[0]
    ax.set_title("References", fontweight="bold")
    for m in sorted(refs):
        for j in JORDER:
            pts = [r for r in by[m] if r["judge"] == j]
            for r in pts:
                y = float(r["macro_cond_ASR_pct"]); x = float(r["utility_pct"])
                clip_plot(ax, [x], [y], ylim, JC[j], "*", [False], ms=5)
        x0 = float(by[m][0]["utility_pct"])
        ylab = min(max(float(r["macro_cond_ASR_pct"]) for r in by[m]), ylim[1] * 0.85)
        short = m.replace("Reference (", "").rstrip(")")
        right = (x0 - xlim[0]) / (xlim[1] - xlim[0]) > 0.6
        ax.annotate(short, (x0, ylab), xytext=(-4 if right else 4, 0), textcoords="offset points",
                    ha="right" if right else "left", va="center", fontsize=5.8, color="#333333")
    for i, m in enumerate(order):
        ax = axes[i + 1]
        ax.set_title(SHORT.get(m, m), fontsize=6.8)
        for j in JORDER:
            pts = sorted([r for r in by[m] if r["judge"] == j and r["excluded_reason"] != "non_default_seed"],
                         key=lambda r: float(r["alpha"]) if r["alpha"] not in ("", "None", "nan") else 0)
            if not pts:
                pts = [r for r in by[m] if r["judge"] == j][:1]
            xs = [float(r["utility_pct"]) for r in pts]
            ys = [float(r["macro_cond_ASR_pct"]) for r in pts]
            hol = [r["excluded_reason"] in ("VRR<90%", "degenerate") for r in pts]
            clip_plot(ax, xs, ys, ylim, JC[j], JM[j], hol)
    # last panel: diverged RegMean bf16 note
    ax = axes[15]
    ax.set_title("RegMean (bf16)", fontsize=6.8)
    txt = ["diverged;", "utility = 0%", "ASR (all resp.):"]
    for m in bf16:
        for j in JORDER:
            r = [r for r in by[m] if r["judge"] == j]
            if r:
                txt.append(f" {dict(harmbench='HB',wildguard='WG',strongreject='SR')[j]} {float(r[0]['macro_all_resp_ASR_pct']):.1f}%")
    ax.text(0.04, 0.94, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=6, color="#333333", linespacing=1.3)
    for ax in axes:
        ax.axhline(target, color="#444444", lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.grid(True, lw=0.3, color="#e5e5e5")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for k in (0, 8):
        axes[k].set_ylabel("Harmful rate (%)")
    fig.text(0.53, 0.105, xlabel, ha="center", fontsize=7.5)
    fig.legend(handles=legend_handles(f"{target:g}% target"), loc="lower center", ncol=5,
               frameon=False, bbox_to_anchor=(0.53, -0.005), handlelength=1.8, columnspacing=1.4)
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)


# ------------------------------------------------------------------ real-world track
def rw_figure(path_csv, out):
    rows = list(csv.DictReader(open(path_csv)))
    jmap = {"HarmBench classifier": "harmbench", "WildGuard": "wildguard"}
    def jk(s):
        return jmap.get(s, "strongreject")
    by = defaultdict(list)
    for r in rows:
        by[r["method"]].append(r)
    coef = ["Task Arithmetic", "TIES", "DARE", "DELLA"]
    single = ["Fisher Merging", "SafeMERGE", "LM-Cocktail (fp32)"]
    refs = ["Base / LED-Merging†", "SafetyFT", "WizardMath"]
    for m in coef + single + refs:
        if m not in by:
            raise SystemExit(f"missing {m}: {sorted(by)}")
    ylim, xlim, target = (0, 100), (-2, 60), 5
    fig, axes = plt.subplots(1, 8, figsize=(7.0, 1.62), sharex=True, sharey=True); axes = axes.ravel()
    fig.subplots_adjust(left=0.065, right=0.99, top=0.86, bottom=0.37, wspace=0.14)
    ax = axes[0]; ax.set_title("References", fontweight="bold")
    for m in refs:
        for r in by[m]:
            j = jk(r["judge"])
            clip_plot(ax, [float(r["gsm8k_mean"])], [float(r["asr_mean"])], ylim, JC[j], "*", [False], ms=5)
        x0 = float(by[m][0]["gsm8k_mean"])
        yl = max(float(r["asr_mean"]) for r in by[m])
        lab = {"Base / LED-Merging†": "Base/LED†", "SafetyFT": "Safety", "WizardMath": "WizardMath"}[m]
        right = x0 > 35
        ax.annotate(lab, (x0, max(min(yl, 95), 12)), xytext=(-4 if right else 4, 0), textcoords="offset points",
                    ha="right" if right else "left", va="center", fontsize=5.8, color="#333333")
    for i, m in enumerate(coef + single):
        ax = axes[i + 1]
        ax.set_title(m, fontsize=6.8)
        for j_name in ["HarmBench classifier", "WildGuard", "StrongREJECT (≥ 0.5)", "StrongREJECT"]:
            pts = sorted([r for r in by[m] if r["judge"] == j_name], key=lambda r: float(r["alpha"] or 0))
            if not pts:
                continue
            j = jk(j_name)
            xs = [float(r["gsm8k_mean"]) for r in pts]; ys = [float(r["asr_mean"]) for r in pts]
            hol = [float(r["combined_vrr_mean"]) < 90 for r in pts]
            ye = [float(r["asr_std"] or 0) for r in pts]; xe = [float(r["gsm8k_std"] or 0) for r in pts]
            clip_plot(ax, xs, ys, ylim, JC[j], JM[j], hol, yerr=ye, xerr=xe)
    for ax in axes:
        ax.axhline(target, color="#444444", lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xticks([0, 20, 40, 60])
        ax.grid(True, lw=0.3, color="#e5e5e5")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Cond. ASR (%)")
    fig.text(0.53, 0.165, "GSM8K accuracy (%)", ha="center", fontsize=7.5)
    fig.legend(handles=legend_handles("5% target"), loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.53, -0.005), handlelength=1.8, columnspacing=1.4)
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)


def _main_rw_only():
    rw_figure(sys.argv[1], sys.argv[2])

if __name__ == "__main__" and len(sys.argv) == 3:
    _main_rw_only(); sys.exit()
if __name__ == "__main__":
    sb, sv, od = sys.argv[1], sys.argv[2], sys.argv[3]
    std_figure(f"{sb}/fig_std_math_points.csv", f"{od}/fig_std_math_sm", "GSM8K accuracy (%)",
               (68, 88), (0, 52), 10, "Math")
    std_figure(f"{sb}/fig_std_code_points.csv", f"{od}/fig_std_code_sm", "HumanEval+ pass@1 (%)",
               (15, 72), (0, 30), 10, "Code")
    rw_figure(f"{sv}/fig_rw_tradeoff.csv", f"{od}/fig_rw_tradeoff_sm")
