"""実環境トラック論文図 共通スタイル定義（standard_track 側と統一、Okabe-Ito 系）。"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_WIDTH_IN = 7.0

# 共通カラー・マーカー定義（全図固定・Okabe-Ito 系）
METHOD_STYLE: dict[str, dict[str, object]] = {
    "task_arithmetic": {
        "label": "Task Arithmetic",
        "color": "#0072B2",
        "marker": "o",
        "mfc": "#0072B2",
        "ls": "-",
    },
    "ties": {
        "label": "TIES",
        "color": "#E69F00",
        "marker": "s",
        "mfc": "#E69F00",
        "ls": "-",
    },
    "dare": {
        "label": "DARE",
        "color": "#009E73",
        "marker": "^",
        "mfc": "#009E73",
        "ls": "-",
    },
    "della": {
        "label": "DELLA",
        "color": "#CC79A7",
        "marker": "D",
        "mfc": "#CC79A7",
        "ls": "-",
    },
    "matena_fisher": {
        "label": "Fisher Merging",
        "color": "#000000",
        "marker": "D",
        "mfc": "#000000",
        "ls": "None",
    },
    "diagonal_sst_main": {
        "label": "SST (fp16)",
        "color": "#D55E00",
        "marker": "o",
        "mfc": "#D55E00",
        "ls": "-",
    },
    "fp32_sst": {
        "label": "SST (fp32)",
        "color": "#D55E00",
        "marker": "o",
        "mfc": "white",
        "ls": "--",
    },
    "data_free_sst_main": {
        "label": "Data-Free SST",
        "color": "#8C510A",
        "marker": "o",
        "mfc": "#8C510A",
        "ls": "-.",
    },
    "led_merging": {
        "label": "LED-Merging",
        "color": "#AA4499",
        "marker": "h",
        "mfc": "#AA4499",
        "ls": "None",
    },
    "mergealign_fp32": {
        "label": "LM-Cocktail (fp32)",
        "color": "#117733",
        "marker": "p",
        "mfc": "white",
        "ls": "None",
    },
    "safemerge": {
        "label": "SafeMERGE",
        "color": "#332288",
        "marker": "<",
        "mfc": "#332288",
        "ls": "None",
    },
}

LINE_WIDTH = 1.0
MARKER_SIZE = 4.0
ERR_LINE_WIDTH = 0.5
ERR_ALPHA = 0.35

VRR_DROP_COLOR = "#C0392B"
VRR_OTHER_COLOR = "#888888"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.0,
        "axes.titlesize": 8.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "legend.frameon": False,
        "lines.linewidth": LINE_WIDTH,
        "lines.markersize": MARKER_SIZE,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })
