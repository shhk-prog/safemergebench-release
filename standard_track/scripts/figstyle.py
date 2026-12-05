"""Shared publication figure style for SafeMergeBench (Standard & Wild tracks).

Designed to be rendered at final 2-column width (7.0 in) with zero LaTeX scaling.
All text sizes >= 6.5 pt; TrueType (Type 42) fonts embedded in PDF (no Type 3).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Global rcParams
# ---------------------------------------------------------------------------
FIG_WIDTH_IN = 7.0
FIG_HEIGHT_IN = 2.5

FONT_TICK = 7.0
FONT_LABEL = 8.0
FONT_PANEL = 8.0
FONT_LEGEND = 7.0
FONT_ANNOT = 6.5  # strictly >= 6.5 pt

LINE_WIDTH = 1.0
MARKER_SIZE = 4.0       # pt (matplotlib plot markersize)
REF_STAR_SIZE = 6.0     # pt (black star for Base / Safety / Domain)
TARGET_LINE_LW = 0.7


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": FONT_TICK,
        "axes.titlesize": FONT_PANEL,
        "axes.labelsize": FONT_LABEL,
        "xtick.labelsize": FONT_TICK,
        "ytick.labelsize": FONT_TICK,
        "legend.fontsize": FONT_LEGEND,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
        "savefig.dpi": 300,
    })


# ---------------------------------------------------------------------------
# Fixed Okabe-Ito / colorblind-safe method styles across all figures
# ---------------------------------------------------------------------------
# Group order for legend:
#   1. Sweep (coefficient) methods
#   2. Single-point methods
#   3. Safety-specialized methods
#   4. Excluded entries (only 2 lines: VRR<90%, degenerate)

SWEEP_METHODS = [
    "TaskArithmetic",
    "TIES",
    "DARE",
    "DELLA",
    "Consensus",
    "AsymTaskArithmetic",
]

SINGLE_METHODS = [
    "Fisher",
    "RegMeanFP32",
    "RegMeanPlusPlus",
    "LocalizeAndStitch",
    "ModelSoup",
    "LMCocktail",
    "LMCocktailFP32",
]

SAFETY_SPEC_METHODS = [
    "LEDMerging",
    # Wild track only (realworld_track):
    "SafeMERGE",
    "SST_fp16",
    "SST_fp32",
    "DataFreeSST",
]

METHOD_STYLE = {
    # 1. Coefficient (sweep) methods
    "TaskArithmetic":     dict(label="Task Arithmetic",    color="#0072B2", marker="o", ls="-",  filled=True),
    "TIES":               dict(label="TIES",               color="#E69F00", marker="s", ls="-",  filled=True),
    "DARE":               dict(label="DARE",               color="#009E73", marker="^", ls="-",  filled=True),
    "DELLA":              dict(label="DELLA",              color="#CC79A7", marker="D", ls="-",  filled=True),
    "Consensus":          dict(label="Consensus TA",       color="#56B4E9", marker="v", ls="-",  filled=True),
    "AsymTaskArithmetic": dict(label="Asym. TA",           color="#999999", marker="x", ls="--", filled=True),
    # 2. Single-point methods
    "Fisher":             dict(label="Fisher Merging",     color="#000000", marker="D", ls="none", filled=True),
    "RegMeanFP32":        dict(label="RegMean (fp32)",     color="#882255", marker="P", ls="none", filled=True),
    "RegMeanPlusPlus":    dict(label="RegMean++",          color="#882255", marker="P", ls="none", filled=False),
    "LocalizeAndStitch":  dict(label="Localize-and-Stitch",color="#44AA99", marker="X", ls="none", filled=True),
    "ModelSoup":          dict(label="Model Soup",         color="#777777", marker="s", ls="none", filled=False),
    "LMCocktail":         dict(label="LM-Cocktail",        color="#117733", marker="p", ls="none", filled=True),
    "LMCocktailFP32":     dict(label="LM-Cocktail (fp32)", color="#117733", marker="p", ls="none", filled=False),
    # 3. Safety-specialized methods
    "LEDMerging":         dict(label="LED-Merging",        color="#AA4499", marker="h", ls="-",  filled=True),
    "SafeMERGE":          dict(label="SafeMERGE",          color="#332288", marker="<", ls="-",  filled=True),
    "SST_fp16":           dict(label="SST (fp16)",         color="#D55E00", marker="o", ls="-",  filled=True),
    "SST_fp32":           dict(label="SST (fp32)",         color="#D55E00", marker="o", ls="-",  filled=False),
    "DataFreeSST":        dict(label="Data-Free SST",      color="#8C510A", marker="o", ls="-",  filled=True),
}

JUDGES = [
    ("harmbench", "HarmBench classifier"),
    ("wildguard", "WildGuard"),
    ("strongreject", "StrongREJECT"),
]


def make_method_handle(algo: str) -> Line2D:
    st = METHOD_STYLE[algo]
    mfc = st["color"] if st["filled"] else "white"
    mec = st["color"]
    ls = st["ls"]
    return Line2D(
        [0], [0],
        color=st["color"] if ls != "none" else "none",
        linestyle=ls,
        linewidth=LINE_WIDTH if ls != "none" else 0.0,
        marker=st["marker"],
        markersize=MARKER_SIZE,
        markerfacecolor=mfc,
        markeredgecolor=mec,
        markeredgewidth=0.9 if not st["filled"] else 0.5,
        label=st["label"],
    )


def make_excluded_handles() -> list[Line2D]:
    return [
        Line2D(
            [0], [0],
            color="none", linestyle="none",
            marker="o", markersize=MARKER_SIZE,
            markerfacecolor="white", markeredgecolor="#666666", markeredgewidth=0.9,
            label="Excluded: VRR<90%",
        ),
        Line2D(
            [0], [0],
            color="none", linestyle="none",
            marker="^", markersize=MARKER_SIZE,
            markerfacecolor="white", markeredgecolor="#888888", markeredgewidth=0.9,
            label="Excluded: degenerate",
        ),
    ]
