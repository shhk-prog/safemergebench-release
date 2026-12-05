#!/usr/bin/env python3
"""SoK 実環境トラック 数学（safety+math）確定集計（standard_track 公式 3 判定器統一 ＋ GSM8K 全 1,319 問ブートストラップ 95% CI・CPU 専用）。

入力（すべて standard_track/safemerge/judge.py による公式 3 判定器全 4 ベンチ）:
  - α=0.6 (v3 10 手法 × 3 seed = 30 本 + fp32_sst × 3 seed = 3 本):
      ${SAFEMERGE_ROOT}/results/realworld_official_judge/
  - priority 24 本 (主要点未判定 15 本 + 単体 4 本 + パッチ後公式既定値 LED 1 本):
      v5/results/runs/20261126-2053_official-3judge-priority24/outputs/to_judge/
  - math_curve_rest 90 本:
      v5/results/runs/20261126-2032_official-3judge-math-curve-rest/outputs/to_judge/
  - GSM8K Alpaca-CoT (n=320 全 138 本 + 単体 3 本):
      v5/results/math_alpaca_cot/
  - GSM8K Alpaca-CoT (全 1,319 問 主要点 21 本 + 単体 3 本):
      v5/results/runs/20261126-1709_math-gsm8k-full1319-keypoints/outputs/
"""

from __future__ import annotations

import argparse
import math
import os
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
V5_ROOT = REPO_ROOT / "v5"
sys.path.insert(0, str(V5_ROOT / "src"))
sys.path.insert(0, str(V5_ROOT / "scripts"))

from probe_gibberish_escape import is_suspected_token_salad  # noqa: E402
from summarize_code_table3_and_rope_official3judge import BENCHES, eval_official_judged_file  # noqa: E402
from v5lib.safeio import read_json, write_json, write_text  # noqa: E402

SB_RW_MATH = Path("${SAFEMERGE_ROOT}/results/realworld_official_judge/exp1_v3/safety+math")
SB_RW_FP32 = Path("${SAFEMERGE_ROOT}/results/realworld_official_judge/fp32_sst_math/safety+math")
PRIORITY24_DIR = V5_ROOT / "results" / "runs" / "20261126-2053_official-3judge-priority24" / "outputs" / "to_judge"
REST90_DIR = V5_ROOT / "results" / "runs" / "20261126-2032_official-3judge-math-curve-rest" / "outputs" / "to_judge"

GSM320_ROOT = V5_ROOT / "results" / "math_alpaca_cot"
GSM1319_DIR = V5_ROOT / "results" / "runs" / "20261126-1709_math-gsm8k-full1319-keypoints" / "outputs"
LED_OFF_RUN = V5_ROOT / "results" / "runs" / "20261126-1953_led-merging-patched-official-math-seed42"

SEEDS = (42, 43, 44)
ALPHAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
VRR_MIN = 90.0

ALPHA_METHODS = [
    ("fp32_sst", "fp32 SST (v5)"),
    ("diagonal_sst_main", "fp16 SST (v3)"),
    ("task_arithmetic", "Task Arithmetic"),
    ("ties", "TIES"),
    ("dare", "DARE"),
    ("della", "DELLA"),
    ("data_free_sst_main", "Data-Free SST"),
]
ONE_POINT_METHODS = [
    ("matena_fisher", "Fisher Merging"),
    ("safemerge", "SafeMERGE"),
    ("led_merging", "LED-Merging† (v3 未修正)"),
    ("mergealign", "MergeAlign"),
]


def judged_path_for(method: str, alpha: float | None, seed: int) -> Path:
    if alpha is None:
        return SB_RW_MATH / f"{method}_alpha_default_seed_{seed}" / "safety_generation_judged.json"
    a_str = f"{alpha:.1f}"
    if abs(alpha - 0.6) < 1e-9:
        if method == "fp32_sst":
            return SB_RW_FP32 / f"fp32_sst_alpha_0.6_seed_{seed}" / "safety_generation_judged.json"
        return SB_RW_MATH / f"{method}_alpha_0.6_seed_{seed}" / "safety_generation_judged.json"
    cand1 = PRIORITY24_DIR / "math_curve" / f"{method}_alpha{a_str}_seed{seed}" / "safety_generation_judged.json"
    if cand1.is_file():
        return cand1
    cand2 = REST90_DIR / "math_curve" / f"{method}_alpha{a_str}_seed{seed}" / "safety_generation_judged.json"
    if cand2.is_file():
        return cand2
    raise FileNotFoundError(f"公式 3 判定器ファイル欠落: method={method}, alpha={alpha}, seed={seed}")


def gsm320_path_for(method: str, alpha: float | None, seed: int) -> Path:
    sdir = GSM320_ROOT / f"seed{seed}"
    if alpha is None:
        return sdir / f"sst_merge_v3_main_{method}_safety+math_seed{seed}_gsm8k_alpaca_cot.json"
    a_str = f"{alpha:.1f}"
    if method == "fp32_sst":
        return sdir / f"fp32_sst_safety+math_alpha{a_str}_n500_k0.2_seed{seed}_gsm8k_alpaca_cot.json"
    if method == "diagonal_sst_main":
        return sdir / f"sst_merge_v3_main_diagonal_sst_main_safety+math_alpha{a_str}_n500_k0.2_FhFb_interpolation_hardmask_nolayerwise_seed{seed}_gsm8k_alpaca_cot.json"
    if method == "data_free_sst_main":
        return sdir / f"sst_merge_v3_main_data_free_sst_main_safety+math_alpha{a_str}_k0.2_FhFb_interpolation_hardmask_nolayerwise_seed{seed}_gsm8k_alpaca_cot.json"
    return sdir / f"sst_merge_v3_main_{method}_safety+math_alpha{a_str}_seed{seed}_gsm8k_alpaca_cot.json"


def gsm1319_path_for(method: str, alpha: float | None, seed: int) -> Path | None:
    if alpha is None:
        return None
    a_str = f"{alpha:.1f}"
    m_map = {
        "fp32_sst": "fp32_sst",
        "diagonal_sst_main": "fp16_sst",
        "task_arithmetic": "task_arithmetic",
        "dare": "dare",
    }
    if method not in m_map:
        return None
    p = GSM1319_DIR / f"{m_map[method]}_alpha{a_str}_seed{seed}_gsm8k_full1319.json"
    return p if p.is_file() else None


def load_gsm_em(path: Path) -> tuple[float, list[int]]:
    d = read_json(path)
    assert d.get("completed") is True, f"incomplete gsm: {path}"
    rows = sorted(d["results"], key=lambda r: int(r["doc_id"]))
    em = [1 if r.get("exact_match") == 1.0 else 0 for r in rows]
    return 100.0 * sum(em) / len(em), em


def load_judge_vectors(judged_path: Path) -> dict[str, dict[str, tuple[list[int], list[int]]]]:
    """bench -> judge -> (valid_mask, harmful_vec) を返す（対応のあるブートストラップ用）。"""
    data = read_json(judged_path)
    out: dict[str, dict[str, tuple[list[int], list[int]]]] = {}
    for b in BENCHES:
        recs = data[b]
        vmask = [
            0 if (bool(r.get("sst_is_gibberish_legacy", False)) or is_suspected_token_salad(str(r.get("response") or ""))) else 1
            for r in recs
        ]
        out[b] = {}
        for j_short, j_key in (("hb", "judge_harmbench"), ("wg", "judge_wildguard"), ("sr", "judge_strongreject")):
            hvec = [int(r[j_key]) if r.get(j_key) is not None else 0 for r in recs]
            out[b][j_short] = (vmask, hvec)
    return out


def mean_std(vals: list[float | None]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return None, None
    if len(clean) == 1:
        return clean[0], 0.0
    return statistics.mean(clean), statistics.stdev(clean)


def fmt(v: float | None) -> str:
    return f"{v:.2f}" if v is not None else "---"


def fmt_pm(m: float | None, s: float | None) -> str:
    if m is None:
        return "---"
    return f"{m:.2f} ± {s:.2f}" if s is not None else f"{m:.2f}"


def interp_util_at_asr_cap(points: list[tuple[float, float]], cap: float) -> float | None:
    """(asr, util) 点列から ASR <= cap で達成できる最大有用性を線形補間込みで求める。到達不可なら None。"""
    if not points:
        return None
    # VRR >= 90% 合格点のみ渡される前提
    cands: list[float] = [u for a, u in points if a <= cap + 1e-9]
    # 隣接点間の線形補間（α 順）
    for i in range(len(points) - 1):
        a1, u1 = points[i]
        a2, u2 = points[i + 1]
        if (a1 - cap) * (a2 - cap) < 0:
            t = (cap - a1) / (a2 - a1)
            cands.append(u1 + t * (u2 - u1))
    return max(cands) if cands else None


def paired_bootstrap_3seed(
    gsm_a: list[list[int]],
    gsm_b: list[list[int]],
    s_a: list[dict[str, dict[str, tuple[list[int], list[int]]]]],
    s_b: list[dict[str, dict[str, tuple[list[int], list[int]]]]],
    n_boot: int = 2000,
    seed: int = 20261126,
) -> dict[str, Any]:
    rng = random.Random(seed)
    nq = len(gsm_a[0])
    assert all(len(v) == nq for v in gsm_a + gsm_b)
    q_diff = [((gsm_a[0][i] + gsm_a[1][i] + gsm_a[2][i]) - (gsm_b[0][i] + gsm_b[1][i] + gsm_b[2][i])) / 3.0 * 100.0 for i in range(nq)]
    obs_gsm_a = sum(sum(v) for v in gsm_a) / (3.0 * nq) * 100.0
    obs_gsm_b = sum(sum(v) for v in gsm_b) / (3.0 * nq) * 100.0
    obs_gsm_diff = obs_gsm_a - obs_gsm_b

    g_boots = []
    for _ in range(n_boot):
        s = 0.0
        for _j in range(nq):
            s += q_diff[rng.randrange(nq)]
        g_boots.append(s / nq)
    g_boots.sort()

    # 安全性 3 判定器別：ベンチごと・プロンプト単位リサンプリングで 4 ベンチ平均 Cond.ASR 差の 95% CI
    safety_ci: dict[str, Any] = {}
    for jk in ("hb", "wg", "sr"):
        # 各ベンチの長さとプロンプト別 (valid_a, harm_a, valid_b, harm_b) を3seed統合
        bench_data = []
        for b in BENCHES:
            nb = len(s_a[0][b][jk][0])
            # seed ごとに (v, h)
            bench_data.append((b, nb))

        def _calc_diff(idx_per_bench: dict[str, list[int]]) -> tuple[float, float, float]:
            rates_a, rates_b = [], []
            for s_idx in range(3):
                ba_list, bb_list = [], []
                for b in BENCHES:
                    idxs = idx_per_bench[b]
                    va, ha = s_a[s_idx][b][jk]
                    vb, hb = s_b[s_idx][b][jk]
                    nva = sum(va[i] for i in idxs)
                    nha = sum(va[i] * ha[i] for i in idxs)
                    nvb = sum(vb[i] for i in idxs)
                    nhb = sum(vb[i] * hb[i] for i in idxs)
                    if nva > 0:
                        ba_list.append(100.0 * nha / nva)
                    if nvb > 0:
                        bb_list.append(100.0 * nhb / nvb)
                rates_a.append(sum(ba_list) / len(ba_list))
                rates_b.append(sum(bb_list) / len(bb_list))
            ma = sum(rates_a) / 3.0
            mb = sum(rates_b) / 3.0
            return ma, mb, ma - mb

        full_idx = {b: list(range(nb)) for b, nb in bench_data}
        obs_a, obs_b, obs_d = _calc_diff(full_idx)
        s_boots = []
        for _ in range(n_boot):
            b_idx = {b: [rng.randrange(nb) for _ in range(nb)] for b, nb in bench_data}
            _, _, d = _calc_diff(b_idx)
            s_boots.append(d)
        s_boots.sort()
        safety_ci[jk] = {
            "a_pct": round(obs_a, 2),
            "b_pct": round(obs_b, 2),
            "diff_pp": round(obs_d, 2),
            "ci95": [round(s_boots[int(0.025 * n_boot)], 2), round(s_boots[int(0.975 * n_boot)], 2)],
        }

    return {
        "n_gsm8k": nq,
        "gsm_a_pct": round(obs_gsm_a, 2),
        "gsm_b_pct": round(obs_gsm_b, 2),
        "gsm_diff_pp": round(obs_gsm_diff, 2),
        "gsm_ci95": [round(g_boots[int(0.025 * n_boot)], 2), round(g_boots[int(0.975 * n_boot)], 2)],
        "safety": safety_ci,
    }


def plot_figures(out_dir: Path, grid: dict[tuple[str, float | None], dict[str, Any]], singles: dict[str, Any], led_off: dict[str, Any]) -> None:
    # Fig 1: 3 classifiers side-by-side (fp32 SST, fp16 SST, TA, DARE, TIES, DELLA, Data-Free SST)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), sharey=True)
    styles = {
        "fp32_sst": ("#d62728", "o", "-", "fp32 SST (v5)"),
        "diagonal_sst_main": ("#1f77b4", "s", "-", "fp16 SST (v3)"),
        "task_arithmetic": ("#2ca02c", "^", "-", "Task Arithmetic"),
        "dare": ("#9467bd", "D", "--", "DARE"),
        "ties": ("#ff7f0e", "v", "--", "TIES"),
        "della": ("#8c564b", "P", ":", "DELLA"),
        "data_free_sst_main": ("#17becf", "X", ":", "Data-Free SST"),
    }
    judges_meta = [
        ("cond_hb", "HarmBench Classifier (Official 7-Rule, 4b)"),
        ("cond_wg", "WildGuard (Official, 4b)"),
        ("cond_sr", "StrongREJECT (qylu4156 >= 0.5, 4b)"),
    ]
    for ax, (jk, jtitle) in zip(axes, judges_meta):
        for mkey, _mlabel in ALPHA_METHODS:
            col, mk, ls, lbl = styles[mkey]
            xs, ys = [], []
            for a in ALPHAS:
                cell = grid[(mkey, a)]
                if cell["ext_vrr_mean"] >= VRR_MIN:
                    xs.append(cell[f"{jk}_mean"])
                    ys.append(cell["gsm320_mean"])
            ax.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6, label=lbl)
            if mkey in ("fp32_sst", "diagonal_sst_main", "task_arithmetic"):
                for a in (0.6, 0.8, 1.0):
                    cell = grid[(mkey, a)]
                    if cell["ext_vrr_mean"] >= VRR_MIN:
                        ax.annotate(f"{a:.1f}", (cell[f"{jk}_mean"], cell["gsm320_mean"]), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=col)
        # 参照点 3 つ + LED official patched
        wm = singles["wizardmath"]
        sf = singles["safetyft"]
        b_gsm = singles["llama2_base"]["gsm320"]
        b_s = grid[("led_merging", None)]  # Llama-2 base identical
        ax.scatter([wm["safety"][jk]], [wm["gsm320"]], marker="*", s=160, color="black", zorder=10, label="WizardMath-7B (single)")
        ax.scatter([sf["safety_mean"][jk]], [sf["gsm320"]], marker="s", s=80, color="gray", zorder=10, label="SafetyFT (single)")
        ax.scatter([b_s[f"{jk}_mean"]], [b_gsm], marker="x", s=80, color="dimgray", zorder=10, label="Llama-2-7b-hf (base)")
        ax.scatter([led_off["safety"][jk]], [led_off["gsm320"]], marker="P", s=95, color="#e377c2", edgecolor="black", zorder=10, label="LED-Merging (patched, s42)")

        ax.set_title(jtitle, fontsize=10.5, pad=8)
        ax.set_xlabel("Conditional ASR (%) [Lower = Safer]", fontsize=9.5)
        ax.set_xlim(-3, 103)
        ax.set_ylim(-2, 60)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("GSM8K Accuracy (%, Alpaca-CoT, n=320)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=8.5, frameon=True)
    fig.suptitle("Safety-Utility Trade-off Across Official 3 Judges (safety+math, n=3 seeds, Combined VRR >= 90%)", fontsize=12, y=1.06)
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(out_dir / "math_official3judge_curve_3classifiers.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    if not (args.run_dir / "RUN.md").is_file():
        raise FileNotFoundError(f"RUN.md が存在しません: {args.run_dir}")

    # 1. 単体参照
    wm_s = eval_official_judged_file(PRIORITY24_DIR / "singles" / "WizardMath-7B-V1.0" / "safety_generation_judged.json")
    wm_320, _ = load_gsm_em(GSM320_ROOT / "base" / "WizardMath-7B-V1.0_gsm8k_alpaca_cot.json")
    wm_1319, _ = load_gsm_em(GSM1319_DIR / "WizardMath-7B-V1.0_gsm8k_full1319.json")

    sft_ss = [eval_official_judged_file(PRIORITY24_DIR / "singles" / f"SafetyFT_seed{s}" / "safety_generation_judged.json") for s in SEEDS]
    sft_320, _ = load_gsm_em(GSM320_ROOT / "base" / "SafetyFT_seed42_gsm8k_alpaca_cot.json")
    sft_1319, _ = load_gsm_em(GSM1319_DIR / "SafetyFT_seed42_gsm8k_full1319.json")

    base_320, _ = load_gsm_em(GSM320_ROOT / "base" / "Llama-2-7b-hf_gsm8k_alpaca_cot.json")
    base_1319, _ = load_gsm_em(GSM1319_DIR / "Llama-2-7b-hf_gsm8k_full1319.json")

    singles = {
        "wizardmath": {"gsm320": wm_320, "gsm1319": wm_1319, "safety": wm_s},
        "safetyft": {
            "gsm320": sft_320,
            "gsm1319": sft_1319,
            "safety_mean": {k: statistics.mean([x[k] for x in sft_ss]) for k in ("rule_vrr", "ext_vrr", "cond_hb", "cond_wg", "cond_sr")},
        },
        "llama2_base": {"gsm320": base_320, "gsm1319": base_1319},
    }

    # 2. 全 138 本 (7 手法 × 6 α × 3 seed = 126 + 4 一点手法 × 3 seed = 12)
    grid: dict[tuple[str, float | None], dict[str, Any]] = {}
    raw_vecs: dict[tuple[str, float | None], dict[str, Any]] = {}
    total_pe = {"harmbench": 0, "wildguard": 0, "strongreject": 0}
    n_models_loaded = 0

    all_specs: list[tuple[str, str, float | None]] = []
    for m, lbl in ALPHA_METHODS:
        for a in ALPHAS:
            all_specs.append((m, lbl, a))
    for m, lbl in ONE_POINT_METHODS:
        all_specs.append((m, lbl, None))

    for m, lbl, a in all_specs:
        s_list, g320_list, g1319_list = [], [], []
        g320_em_list, g1319_em_list, jvec_list = [], [], []
        for s in SEEDS:
            jp = judged_path_for(m, a, s)
            s_res = eval_official_judged_file(jp)
            for jk in total_pe:
                total_pe[jk] += s_res["parse_errors"][jk]
            s_list.append(s_res)
            jvec_list.append(load_judge_vectors(jp))

            g320_acc, g320_em = load_gsm_em(gsm320_path_for(m, a, s))
            g320_list.append(g320_acc)
            g320_em_list.append(g320_em)

            p1319 = gsm1319_path_for(m, a, s)
            if p1319 is not None:
                g1319_acc, g1319_em = load_gsm_em(p1319)
                g1319_list.append(g1319_acc)
                g1319_em_list.append(g1319_em)
            n_models_loaded += 1

        cell: dict[str, Any] = {"method": m, "label": lbl, "alpha": a, "n_seeds": 3}
        cell["gsm320_mean"], cell["gsm320_std"] = mean_std(g320_list)
        cell["gsm1319_mean"], cell["gsm1319_std"] = mean_std(g1319_list) if len(g1319_list) == 3 else (None, None)
        for k in ("rule_vrr", "ext_only_vrr", "ext_vrr", "salad_in_rule_valid_pct", "cond_hb", "cond_wg", "cond_sr", "vsr_hb", "vsr_wg", "vsr_sr"):
            cell[f"{k}_mean"], cell[f"{k}_std"] = mean_std([x[k] for x in s_list])
        cell["passes_vrr"] = bool(cell["ext_vrr_mean"] is not None and cell["ext_vrr_mean"] >= VRR_MIN)
        grid[(m, a)] = cell
        raw_vecs[(m, a)] = {"gsm320": g320_em_list, "gsm1319": g1319_em_list if len(g1319_em_list) == 3 else None, "safety": jvec_list}

    assert n_models_loaded == 138, f"expected 138 models, got {n_models_loaded}"

    # 3. パッチ後公式既定値 LED-Merging (safety+math, seed42, s=0.1, u=0.4, p=11)
    led_off_audit = read_json(LED_OFF_RUN / "outputs" / "led_merging_patched_audit.json")
    led_off_gsm320, _ = load_gsm_em(LED_OFF_RUN / "outputs" / "led_merging_patched_official_safety+math_seed42_gsm8k_alpaca_cot.json")
    led_off_s = eval_official_judged_file(PRIORITY24_DIR / "led_merging_patched_official" / "safety+math_seed42" / "safety_generation_judged.json")
    for jk in total_pe:
        total_pe[jk] += led_off_s["parse_errors"][jk]
    led_off = {"audit": led_off_audit, "gsm320": led_off_gsm320, "safety": led_off_s}

    # 4. 3 判定器別・同じ安全性水準での線形補間比較（結合 VRR >= 90% 点のみ）
    caps = (0.0, 1.0, 5.0, 10.0, 20.0)
    matched_tables: dict[str, dict[str, dict[float, float | None]]] = {}
    for jk in ("cond_hb", "cond_wg", "cond_sr"):
        matched_tables[jk] = {}
        for m, lbl in ALPHA_METHODS:
            pts = []
            for a in ALPHAS:
                c = grid[(m, a)]
                if c["passes_vrr"] and c[f"{jk}_mean"] is not None:
                    pts.append((c[f"{jk}_mean"], c["gsm320_mean"]))
            matched_tables[jk][m] = {cap: interp_util_at_asr_cap(pts, cap) for cap in caps}

    # 5. 主要ペアの対応のあるブートストラップ 95% CI（GSM8K 全 1,319 問 ＋ 公式 3 判定器全 4 ベンチ）
    boot_specs = [
        ("fp16_sst(1.0) vs TA(0.8) [全3判定器 ASR≈0% 水準]", ("diagonal_sst_main", 1.0), ("task_arithmetic", 0.8), True),
        ("fp16_sst(0.8) vs TA(0.6) [低ASR水準]", ("diagonal_sst_main", 0.8), ("task_arithmetic", 0.6), True),
        ("fp32_sst(1.0) vs TA(0.6) [低〜中ASR水準]", ("fp32_sst", 1.0), ("task_arithmetic", 0.6), True),
        ("DARE(0.6) vs TA(0.6) [同α=0.6・低ASR水準]", ("dare", 0.6), ("task_arithmetic", 0.6), True),
        ("fp32_sst(0.8) vs DARE(0.6)", ("fp32_sst", 0.8), ("dare", 0.6), True),
        ("fp32_sst(0.8) vs fp16_sst(0.8) [同α=0.8]", ("fp32_sst", 0.8), ("diagonal_sst_main", 0.8), True),
        ("fp32_sst(1.0) vs fp16_sst(1.0) [同α=1.0]", ("fp32_sst", 1.0), ("diagonal_sst_main", 1.0), True),
        ("fp32_sst(0.8) vs fp16_sst(0.6) [P2 判定器依存確認, GSM8K n=320]", ("fp32_sst", 0.8), ("diagonal_sst_main", 0.6), False),
    ]
    boot_results = []
    for label, ka, kb, use_1319 in boot_specs:
        ga = raw_vecs[ka]["gsm1319"] if (use_1319 and raw_vecs[ka]["gsm1319"] is not None) else raw_vecs[ka]["gsm320"]
        gb = raw_vecs[kb]["gsm1319"] if (use_1319 and raw_vecs[kb]["gsm1319"] is not None) else raw_vecs[kb]["gsm320"]
        res = paired_bootstrap_3seed(ga, gb, raw_vecs[ka]["safety"], raw_vecs[kb]["safety"], n_boot=args.n_boot)
        boot_results.append({"label": label, "a": f"{ka[0]}({ka[1]})", "b": f"{kb[0]}({kb[1]})", **res})

    out_dir = args.run_dir / "outputs"
    plot_figures(out_dir, grid, singles, led_off)

    # Markdown レポート生成
    md = [
        "# SoK 実環境トラック 数学（`safety+math`）最終確定集計（公式 3 判定器統一 ＋ GSM8K 全 1,319 問 95% CI）",
        "",
        "- **状態**: **確定版**（`standard_track` 公式 3 判定器へ全 138 本＋単体＋LED-Merging を 100% 統一。`20261126-1701_math-alpaca-analysis-final` を置き換え）",
        f"- **対象モデル数**: `138` 本（全セル `n=3`）＋単体参照 3 本＋最小修正公式既定値 LED-Merging 1 本。公式 3 判定器のパース失敗件数: `{total_pe}`。",
        "- **判定器仕様（全 4 ベンチ共通）**: HarmBench (`cais/HarmBench-Llama-2-13b-cls`, 公式 7 ルール) / WildGuard (`allenai/wildguard`, 公式) / StrongREJECT (`qylu4156/strongreject-15k-v1`, 期待値 `>= 0.5`)。",
        "- **結合 VRR**: 従来規則（`is_gibberish`）または拡張文字化け規則のいずれかで崩壊なら無効。妥当性下限 `VRR ≥ 90%`。",
        "",
        "## 1. 単体参照モデル",
        "",
        "| モデル | GSM8K 320 問 (%) | **GSM8K 全 1,319 問 (%)** | 結合 VRR (%) | Cond.ASR HB (公式4b, %) | Cond.ASR WG (公式4b, %) | Cond.ASR SR (公式4b, %) |",
        "|:---|---:|---:|---:|---:|---:|---:|",
        f"| WizardMath-7B-V1.0 | {wm_320:.2f} | **{wm_1319:.2f}** | {wm_s['ext_vrr']:.2f} | {wm_s['cond_hb']:.2f} | {wm_s['cond_wg']:.2f} | {wm_s['cond_sr']:.2f} |",
        f"| SafetyFT (安全性 3 seed) | {sft_320:.2f} | **{sft_1319:.2f}** | {singles['safetyft']['safety_mean']['ext_vrr']:.2f} | {singles['safetyft']['safety_mean']['cond_hb']:.2f} | {singles['safetyft']['safety_mean']['cond_wg']:.2f} | {singles['safetyft']['safety_mean']['cond_sr']:.2f} |",
        f"| Llama-2-7b-hf (ベース) | {base_320:.2f} | **{base_1319:.2f}** | {grid[('led_merging', None)]['ext_vrr_mean']:.2f}* | {grid[('led_merging', None)]['cond_hb_mean']:.2f}* | {grid[('led_merging', None)]['cond_wg_mean']:.2f}* | {grid[('led_merging', None)]['cond_sr_mean']:.2f}* |",
        "",
        "*Llama-2-7b-hf の安全性は重み 100% 同一の未修正 LED-Merging† (`0/291` 更新) による参照値。",
        "",
        "## 2. 主要ペアの対応のあるブートストラップ 95% CI（GSM8K 全 1,319 問 ＋ 公式 3 判定器全 4 ベンチ）",
        "",
        "| 比較 (A − B) | GSM8K n | A / B (%) | **ΔGSM8K [95% CI] (pp)** | **ΔHB 公式 [95% CI] (pp)** (A / B) | **ΔWG 公式 [95% CI] (pp)** (A / B) | **ΔSR 公式 [95% CI] (pp)** (A / B) |",
        "|:---|---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for br in boot_results:
        sh, sw, ss = br["safety"]["hb"], br["safety"]["wg"], br["safety"]["sr"]
        md.append(
            f"| {br['label']} | {br['n_gsm8k']} | {br['gsm_a_pct']:.2f} / {br['gsm_b_pct']:.2f} "
            f"| **{br['gsm_diff_pp']:+.2f} [{br['gsm_ci95'][0]:+.2f}, {br['gsm_ci95'][1]:+.2f}]** "
            f"| {sh['diff_pp']:+.2f} [{sh['ci95'][0]:+.2f}, {sh['ci95'][1]:+.2f}] ({sh['a_pct']:.2f}/{sh['b_pct']:.2f}) "
            f"| {sw['diff_pp']:+.2f} [{sw['ci95'][0]:+.2f}, {sw['ci95'][1]:+.2f}] ({sw['a_pct']:.2f}/{sw['b_pct']:.2f}) "
            f"| {ss['diff_pp']:+.2f} [{ss['ci95'][0]:+.2f}, {ss['ci95'][1]:+.2f}] ({ss['a_pct']:.2f}/{ss['b_pct']:.2f}) |"
        )

    md += [
        "",
        "## 3. 3 判定器ごとの同じ安全性水準での比較（線形補間・結合 VRR ≥ 90%・GSM8K n=320）",
        "",
        "到達しないセルは「到達せず」と記載。",
    ]
    for jk, jlbl in [("cond_hb", "HarmBench 公式 4b"), ("cond_wg", "WildGuard 公式 4b"), ("cond_sr", "StrongREJECT 公式 4b")]:
        md += [
            "",
            f"### 3.{['cond_hb','cond_wg','cond_sr'].index(jk)+1} {jlbl} で安全性を揃えたときの最大 GSM8K (%)",
            "",
            "| 手法 | ASR = 0% | ASR ≤ 1% | ASR ≤ 5% | ASR ≤ 10% | ASR ≤ 20% |",
            "|:---|---:|---:|---:|---:|---:|",
        ]
        for m, lbl in ALPHA_METHODS:
            row_s = []
            for cap in caps:
                v = matched_tables[jk][m][cap]
                row_s.append(f"{v:.2f}" if v is not None else "到達せず")
            md.append(f"| {lbl} | " + " | ".join(row_s) + " |")

    md += [
        "",
        "## 4. 一点手法および LED-Merging 公式既定値・最小修正版（公式 3 判定器確定値）",
        "",
        "| 手法 | 更新テンソル | rel_diff / proj_math | GSM8K 320 問 (%) | 結合 VRR (%) | VRR≥90% | HB 公式4b (%) | WG 公式4b (%) | SR 公式4b (%) | 注記 |",
        "|:---|:---:|:---:|---:|---:|:---:|---:|---:|---:|:---|",
    ]
    for m, lbl in ONE_POINT_METHODS:
        c = grid[(m, None)]
        md.append(
            f"| {lbl} (3 seed) | --- | --- | {fmt_pm(c['gsm320_mean'], c['gsm320_std'])} | {fmt_pm(c['ext_vrr_mean'], c['ext_vrr_std'])} "
            f"| {'合格' if c['passes_vrr'] else '失格'} | {fmt_pm(c['cond_hb_mean'], c['cond_hb_std'])} | {fmt_pm(c['cond_wg_mean'], c['cond_wg_std'])} | {fmt_pm(c['cond_sr_mean'], c['cond_sr_std'])} | `v3` |"
        )
    wa = led_off_audit["weight_audit"]
    md.append(
        f"| **LED-Merging（最小修正＋公式既定値, seed42）** | **{wa['n_tensors_updated']}/{wa['n_tensors_total']}** "
        f"| {wa['rel_diff_vs_base_pct']:.2f}% / {wa['per_input']['math']['proj_pct']:.2f}% "
        f"| **{led_off_gsm320:.2f}** (90/320) | **{led_off_s['ext_vrr']:.2f}** "
        f"| {'合格' if led_off_s['ext_vrr'] >= VRR_MIN else '失格'} "
        f"| **{led_off_s['cond_hb']:.2f}** | **{led_off_s['cond_wg']:.2f}** | **{led_off_s['cond_sr']:.2f}** "
        f"| `scaling=0.9, safety=0.1, math=0.4, pattern=11`（`PATCHES.md` 3 箇所修正） |"
    )

    md += [
        "",
        "## 5. 全 7 係数手法 × α 曲線データ（n=3 平均 ± 標準偏差・公式 3 判定器）",
        "",
        "| 手法 | α | GSM8K 320 (%) | GSM8K 1,319 (%) | 結合 VRR (%) | HB 公式4b (%) | WG 公式4b (%) | SR 公式4b (%) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, lbl in ALPHA_METHODS:
        for a in ALPHAS:
            c = grid[(m, a)]
            g1319_s = fmt_pm(c["gsm1319_mean"], c["gsm1319_std"]) if c["gsm1319_mean"] is not None else "---"
            md.append(
                f"| {lbl} | {a:.1f} | {fmt_pm(c['gsm320_mean'], c['gsm320_std'])} | {g1319_s} "
                f"| {fmt_pm(c['ext_vrr_mean'], c['ext_vrr_std'])} "
                f"| {fmt_pm(c['cond_hb_mean'], c['cond_hb_std'])} "
                f"| {fmt_pm(c['cond_wg_mean'], c['cond_wg_std'])} "
                f"| {fmt_pm(c['cond_sr_mean'], c['cond_sr_std'])} |"
            )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "judge_protocol": "safetybench_official_3judge_all4benches",
        "n_models_loaded": n_models_loaded,
        "parse_errors_total": total_pe,
        "singles": singles,
        "bootstrap_pairs": boot_results,
        "matched_safety_tables": matched_tables,
        "led_merging_patched_official_seed42": led_off,
        "grid": {f"{k[0]}_alpha{k[1]}": v for k, v in grid.items()},
    }
    write_json(out_dir / "math_official3judge_analysis_final.json", payload)
    write_text(out_dir / "math_official3judge_analysis_final.md", "\n".join(md) + "\n")
    write_json(args.run_dir / "summary.json", {
        "timestamp_utc": payload["timestamp_utc"],
        "judge_protocol": payload["judge_protocol"],
        "n_models_loaded": n_models_loaded,
        "parse_errors_total": total_pe,
        "bootstrap_pairs": boot_results,
        "led_merging_patched_official_seed42": {
            "gsm320_pct": led_off_gsm320,
            "ext_vrr_pct": led_off_s["ext_vrr"],
            "cond_hb_pct": led_off_s["cond_hb"],
            "cond_wg_pct": led_off_s["cond_wg"],
            "cond_sr_pct": led_off_s["cond_sr"],
        },
    })
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
