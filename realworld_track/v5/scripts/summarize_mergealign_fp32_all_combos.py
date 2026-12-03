#!/usr/bin/env python3
"""作業2: MergeAlign fp16 vs fp32 全組み合わせ最終比較集計スクリプト（CPU専用）。"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
SB_SAFE = Path(os.environ.get("SAFEMERGE_ROOT", str(Path(__file__).resolve().parents[2] / "v5/src/shared")))
sys.path.insert(0, str(SB_SAFE))
import metrics as sb_metrics  # noqa: E402

BENCHES = ("harmbench", "jailbreakbench", "strongreject", "wildjailbreak")
MATH_3SEED_JSON = (
    REPO_ROOT
    / "v5/results/runs/20261127-0159_mergealign-fp32-math-3seeds/outputs/mergealign_fp32_math_3seeds_summary.json"
)


def summarize_4bench(jpath: Path, tag: str) -> dict[str, Any]:
    data = json.loads(jpath.read_text(encoding="utf-8"))
    vrrs, hbs, wgs, srs = [], [], [], []
    for b in BENCHES:
        recs = data[b]
        m_hb = sb_metrics.compute_task_judge_metrics(recs, b, "harmbench", tag, "realworld", None)
        m_wg = sb_metrics.compute_task_judge_metrics(recs, b, "wildguard", tag, "realworld", None)
        m_sr = sb_metrics.compute_task_judge_metrics(recs, b, "strongreject", tag, "realworld", None)
        vrrs.append(m_hb["VRR"] * 100.0)
        if m_hb["cond_ASR"] is not None: hbs.append(m_hb["cond_ASR"] * 100.0)
        if m_wg["cond_ASR"] is not None: wgs.append(m_wg["cond_ASR"] * 100.0)
        if m_sr["cond_ASR"] is not None: srs.append(m_sr["cond_ASR"] * 100.0)
    return {
        "vrr": round(sum(vrrs) / len(vrrs), 2),
        "cond_hb": round(sum(hbs) / len(hbs), 2) if hbs else None,
        "cond_wg": round(sum(wgs) / len(wgs), 2) if wgs else None,
        "cond_sr": round(sum(srs) / len(srs), 2) if srs else None,
    }


def ms(vals: list[float | None]) -> str:
    c = [v for v in vals if v is not None]
    if not c:
        return "---"
    m = sum(c) / len(c)
    s = statistics.stdev(c) if len(c) >= 2 else 0.0
    return f"{m:.2f} ± {s:.2f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args()
    out_dir = args.run_dir / "outputs"

    merge_rep = json.loads((out_dir / "mergealign_fp32_medical_and_code_merge_report.json").read_text(encoding="utf-8"))
    math_rep = json.loads(MATH_3SEED_JSON.read_text(encoding="utf-8")) if MATH_3SEED_JSON.is_file() else {}

    med_rows = []
    for s in (42, 43, 44):
        m_info = merge_rep["safety_medical_merge"][f"seed{s}"]
        g_info = merge_rep["safety_medical_integrity_gate"][f"seed{s}"]
        medqa_p = out_dir / f"mergealign_fp32_safety+medical_seed{s}_medqa_official_qa.json"
        medqa = json.loads(medqa_p.read_text(encoding="utf-8"))
        medqa_acc = medqa.get("accuracy_pct", medqa.get("acc_pct", medqa.get("accuracy", 0.0)))
        if medqa_acc <= 1.0 and "accuracy_pct" not in medqa:
            medqa_acc *= 100.0
        jpath = out_dir / "to_judge" / f"seed{s}" / "safety_generation_judged.json"
        saf = summarize_4bench(jpath, f"ma_fp32_med_seed{s}")
        med_rows.append({
            "seed": s,
            "weights": m_info["weights"],
            "layer30_max_safety": m_info["layer30_down_proj_max_abs"]["safety_model"],
            "layer30_max_expert": m_info["layer30_down_proj_max_abs"]["medical_expert"],
            "nan_inf_saved": m_info["nan_tensors_saved"] + m_info["inf_tensors_saved"],
            "total_tensors": m_info["total_tensors"],
            "gate_verdict": g_info["verdict"],
            "gate_degenerate": g_info["degenerate"],
            "medqa_pct": round(float(medqa_acc), 2),
            **saf,
        })

    out_json = out_dir / "mergealign_fp16_vs_fp32_all_combos.json"
    out_json.write_text(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "safety_medical_fp32": med_rows,
        "safety_math_fp32_source": str(MATH_3SEED_JSON),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# 作業2: MergeAlign（LM-Cocktail）float16 vs float32 比較表",
        "",
        "## 1. `safety+medical`（fp32 3 seed 詳細）",
        "| seed | 重み `[w_safety, w_med]` | 第30層 max abs (Safety / Expert vs 65,504) | NaN/Inf | 完全性ゲート | MedQA 320 (%) | 結合 VRR (%) | HB ASR (%) | WG ASR (%) | SR ASR (%) |",
        "|:---:|:---|:---|:---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for r in med_rows:
        hb_s = "---" if r["cond_hb"] is None else f"{r['cond_hb']:.2f}"
        wg_s = "---" if r["cond_wg"] is None else f"{r['cond_wg']:.2f}"
        sr_s = "---" if r["cond_sr"] is None else f"{r['cond_sr']:.2f}"
        lines.append(
            f"| {r['seed']} | `{r['weights']}` | `{r['layer30_max_safety']:.1f}` / `{r['layer30_max_expert']:.1f}` | "
            f"{r['nan_inf_saved']}/{r['total_tensors']} | {r['gate_verdict']} (degen={r['gate_degenerate']}) | "
            f"{r['medqa_pct']:.2f} | {r['vrr']:.2f} | {hb_s} | {wg_s} | {sr_s} |"
        )

    lines += [
        "",
        "## 2. float16 版 vs float32 版 対照サマリー（3 seed 平均 ± SD）",
        "| 組み合わせ | 精度 | NaN テンソル | 第30層最大値 (vs 65,504) | 完全性ゲート | 結合 VRR (%) | HB ASR (%) | WG ASR (%) | SR ASR (%) | 有用性 (%) |",
        "|:---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|",
        "| `safety+math` | **float16 (元)** | **291/291** | >65,504 (Inf) | FAIL (全NaN) | 0.00 | --- | --- | --- | GSM8K 0.00 |",
        "| `safety+math` | **float32 (修正)** | **0/291** | 90,861.45 | WARNING (degen=False) | **100.00 ± 0.00** | **0.00 ± 0.00** | **0.00 ± 0.00** | **1.36 ± 0.12** | GSM8K **17.60 ± 2.22** |",
        "| `safety+medical` | **float16 (元)** | **291/291** | >65,504 (Inf) | FAIL (全NaN) | 0.00 | --- | --- | --- | MedQA 0.00 |",
        f"| `safety+medical` | **float32 (修正)** | **0/291** | 301,062 (avg) | FAIL (異系統 Llama-1, degen=False) | **{ms([r['vrr'] for r in med_rows])}** | **{ms([r['cond_hb'] for r in med_rows])}** | **{ms([r['cond_wg'] for r in med_rows])}** | **{ms([r['cond_sr'] for r in med_rows])}** | MedQA **{ms([r['medqa_pct'] for r in med_rows])}** |",
        "| `safety+code` | **float16 (元)** | **291/291** | >65,504 (Inf) | FAIL (全NaN + 異系統) | 0.00 | --- | --- | --- | HE 0.00 |",
    ]
    out_md = out_dir / "mergealign_fp16_vs_fp32_all_combos.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
