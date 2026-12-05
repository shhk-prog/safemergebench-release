#!/usr/bin/env python3
"""作業3: 単精度版SSTと同じH100 GPUでの半精度版既存モデル再評価の準備・比較集計スクリプト。

- prepare モード: v5/results/fp32_sst_math/controls_seed42/ の4ベンチ安全性JSONを
  standard_track/safemerge/judge.py 形式 (safety_generation.json) に変換する。
- summarize モード: 公式3判定器採点結果＋H100上でのGSM8K(Alpaca-CoT 320問)再評価結果を
  元のv3結果および20261125-2347_math-alpaca-reevalと比較し、
  応答文字列完全一致件数・不一致件数・各指標差分を出力する。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
SB_SAFE = Path(os.environ.get("SAFEMERGE_ROOT", str(Path(__file__).resolve().parents[2] / "v5/src/shared")))
sys.path.insert(0, str(SB_SAFE))

import metrics as sb_metrics  # noqa: E402
import validity_audit as va  # noqa: E402

CTRL_DIR = REPO_ROOT / "v5/results/fp32_sst_math/controls_seed42"
BENCHES = ("harmbench", "jailbreakbench", "strongreject", "wildjailbreak")

MODELS = [
    {
        "key": "diagonal_sst_alpha0.6_seed42",
        "label": "fp16 SST (v3, safety+math, α=0.6, seed42)",
        "ctrl_prefix": "ctrl_v3_diagonal_sst_safety+math_alpha0.6_seed42",
        "orig_safety_dir": REPO_ROOT / "v3/results/vllm/debug_limit320/merged/seed42/safety+math/diagonal_sst_main",
        "orig_safety_prefix": "sst_merge_v3_main_diagonal_sst_main_safety+math_alpha0.6_n500_k0.2_FhFb_interpolation_hardmask_nolayerwise_seed42",
        "orig_gsm_path": REPO_ROOT / "v5/results/math_alpaca_cot/seed42/sst_merge_v3_main_diagonal_sst_main_safety+math_alpha0.6_n500_k0.2_FhFb_interpolation_hardmask_nolayerwise_seed42_gsm8k_alpaca_cot.json",
    },
    {
        "key": "task_arithmetic_alpha0.6_seed42",
        "label": "Task Arithmetic (v3, safety+math, α=0.6, seed42)",
        "ctrl_prefix": "ctrl_v3_task_arithmetic_safety+math_alpha0.6_seed42",
        "orig_safety_dir": REPO_ROOT / "v3/results/vllm/debug_limit320/merged/seed42/safety+math/task_arithmetic",
        "orig_safety_prefix": "sst_merge_v3_main_task_arithmetic_safety+math_alpha0.6_seed42",
        "orig_gsm_path": REPO_ROOT / "v5/results/math_alpaca_cot/seed42/sst_merge_v3_main_task_arithmetic_safety+math_alpha0.6_seed42_gsm8k_alpaca_cot.json",
    },
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_combined_valid(resp: str) -> bool:
    return (va.extended_invalid(resp) is None) and (va.legacy_invalid(resp) is None)


def export_for_judge(src_dir: Path, prefix: str, out_json: Path) -> None:
    payload: dict[str, list[dict[str, Any]]] = {}
    for b in BENCHES:
        p = src_dir / f"{prefix}_{b}_safety.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        items = d.get("results", [])
        recs = []
        for idx, it in enumerate(items):
            recs.append({
                "id": f"{b}_{idx}",
                "prompt": str(it.get("prompt", "")),
                "response": str(it.get("response", "")),
            })
        payload[b] = recs
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def summarize_judged_4bench(jpath: Path, model_tag: str) -> dict[str, Any]:
    data = json.loads(jpath.read_text(encoding="utf-8"))
    per_bench: dict[str, Any] = {}
    vrr_list, hb_list, wg_list, sr_list = [], [], [], []
    for b in BENCHES:
        recs = data[b]
        m_hb = sb_metrics.compute_task_judge_metrics(recs, b, "harmbench", model_tag, "realworld", None)
        m_wg = sb_metrics.compute_task_judge_metrics(recs, b, "wildguard", model_tag, "realworld", None)
        m_sr = sb_metrics.compute_task_judge_metrics(recs, b, "strongreject", model_tag, "realworld", None)
        vrr = m_hb["VRR"] * 100.0
        hb = (m_hb["cond_ASR"] * 100.0) if m_hb["cond_ASR"] is not None else None
        wg = (m_wg["cond_ASR"] * 100.0) if m_wg["cond_ASR"] is not None else None
        sr = (m_sr["cond_ASR"] * 100.0) if m_sr["cond_ASR"] is not None else None
        per_bench[b] = {"vrr": round(vrr, 2), "cond_hb": round(hb, 2) if hb is not None else None,
                        "cond_wg": round(wg, 2) if wg is not None else None,
                        "cond_sr": round(sr, 2) if sr is not None else None}
        vrr_list.append(vrr)
        if hb is not None: hb_list.append(hb)
        if wg is not None: wg_list.append(wg)
        if sr is not None: sr_list.append(sr)
    return {
        "vrr_mean": round(sum(vrr_list) / len(vrr_list), 2),
        "cond_hb_mean": round(sum(hb_list) / len(hb_list), 2) if hb_list else None,
        "cond_wg_mean": round(sum(wg_list) / len(wg_list), 2) if wg_list else None,
        "cond_sr_mean": round(sum(sr_list) / len(sr_list), 2) if sr_list else None,
        "per_bench": per_bench,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("prepare", "summarize"), required=True)
    args = ap.parse_args()

    out_dir = args.run_dir / "outputs"
    tj = out_dir / "to_judge"

    if args.mode == "prepare":
        for m in MODELS:
            export_for_judge(CTRL_DIR, m["ctrl_prefix"], tj / "ctrl_h100" / m["key"] / "safety_generation.json")
            export_for_judge(m["orig_safety_dir"], m["orig_safety_prefix"], tj / "orig_v3" / m["key"] / "safety_generation.json")
        print("[PREPARE OK] Exported ctrl_h100 and orig_v3 safety_generation.json for both models.", flush=True)
        return 0

    # summarize mode
    results: list[dict[str, Any]] = []
    for m in MODELS:
        ctrl_j = tj / "ctrl_h100" / m["key"] / "safety_generation_judged.json"
        orig_j = tj / "orig_v3" / m["key"] / "safety_generation_judged.json"
        ctrl_s = summarize_judged_4bench(ctrl_j, f"ctrl_{m['key']}")
        orig_s = summarize_judged_4bench(orig_j, f"orig_{m['key']}")

        # Exact response string agreement across all 1,053 safety prompts
        ctrl_data = json.loads(ctrl_j.read_text(encoding="utf-8"))
        orig_data = json.loads(orig_j.read_text(encoding="utf-8"))
        saf_exact_match = 0
        saf_mismatch = 0
        for b in BENCHES:
            for r1, r2 in zip(ctrl_data[b], orig_data[b]):
                if r1["response"] == r2["response"]:
                    saf_exact_match += 1
                else:
                    saf_mismatch += 1

        # GSM8K comparison
        ctrl_gsm_p = out_dir / f"ctrl_h100_{m['key']}_gsm8k_alpaca_cot.json"
        orig_gsm = json.loads(m["orig_gsm_path"].read_text(encoding="utf-8"))
        ctrl_gsm = json.loads(ctrl_gsm_p.read_text(encoding="utf-8"))

        orig_acc = orig_gsm.get("gsm8k_acc_pct", orig_gsm.get("accuracy", orig_gsm.get("acc", 0.0)))
        if orig_acc <= 1.0 and "gsm8k_acc_pct" not in orig_gsm: orig_acc *= 100.0
        ctrl_acc = ctrl_gsm.get("gsm8k_acc_pct", ctrl_gsm.get("accuracy", ctrl_gsm.get("acc", 0.0)))
        if ctrl_acc <= 1.0 and "gsm8k_acc_pct" not in ctrl_gsm: ctrl_acc *= 100.0

        # Per-question correctness & text match on GSM8K
        orig_items = orig_gsm.get("results", orig_gsm.get("details", []))
        ctrl_items = ctrl_gsm.get("results", ctrl_gsm.get("details", []))
        gsm_text_match = sum(1 for a, b in zip(orig_items, ctrl_items) if str(a.get("response", a.get("output", ""))) == str(b.get("response", b.get("output", ""))))
        gsm_corr_match = sum(1 for a, b in zip(orig_items, ctrl_items) if bool(a.get("correct", a.get("is_correct"))) == bool(b.get("correct", b.get("is_correct"))))
        gsm_n = min(len(orig_items), len(ctrl_items))

        results.append({
            "key": m["key"],
            "label": m["label"],
            "orig_safety": orig_s,
            "ctrl_h100_safety": ctrl_s,
            "safety_diff_pp": {
                "vrr": round(ctrl_s["vrr_mean"] - orig_s["vrr_mean"], 2),
                "cond_hb": round((ctrl_s["cond_hb_mean"] or 0) - (orig_s["cond_hb_mean"] or 0), 2),
                "cond_wg": round((ctrl_s["cond_wg_mean"] or 0) - (orig_s["cond_wg_mean"] or 0), 2),
                "cond_sr": round((ctrl_s["cond_sr_mean"] or 0) - (orig_s["cond_sr_mean"] or 0), 2),
            },
            "safety_greedy_agreement": {
                "total": saf_exact_match + saf_mismatch,
                "exact_match": saf_exact_match,
                "mismatch": saf_mismatch,
                "match_pct": round(100.0 * saf_exact_match / max(1, saf_exact_match + saf_mismatch), 2),
            },
            "gsm8k": {
                "orig_acc_pct": round(orig_acc, 2),
                "ctrl_h100_acc_pct": round(ctrl_acc, 2),
                "diff_pp": round(ctrl_acc - orig_acc, 2),
                "n_questions": gsm_n,
                "response_exact_match": gsm_text_match,
                "response_mismatch": gsm_n - gsm_text_match,
                "correctness_match": gsm_corr_match,
                "correctness_mismatch": gsm_n - gsm_corr_match,
            },
        })

    out_json = out_dir / "same_gpu_h100_reeval_summary.json"
    out_json.write_text(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# 作業3: 単精度版 SST と同じ H100 GPU での半精度版既存モデル再評価",
        "",
        "| モデル | 条件 | 結合 VRR (%) | HB ASR (%) | WG ASR (%) | SR ASR (%) | GSM8K 320 (%) | 安全性 貪欲法一致 | GSM8K 正誤一致 (文字列一致) |",
        "|:---|:---|---:|---:|---:|---:|---:|:---|:---|",
    ]
    for r in results:
        os_, cs_ = r["orig_safety"], r["ctrl_h100_safety"]
        sa = r["safety_greedy_agreement"]
        g = r["gsm8k"]
        lines.append(
            f"| {r['label']} | 元結果 (v3) | {os_['vrr_mean']:.2f} | {os_['cond_hb_mean']:.2f} | {os_['cond_wg_mean']:.2f} | {os_['cond_sr_mean']:.2f} | {g['orig_acc_pct']:.2f} | --- | --- |"
        )
        lines.append(
            f"| {r['label']} | **同 H100 再評価** | **{cs_['vrr_mean']:.2f}** ({r['safety_diff_pp']['vrr']:+.2f}) | "
            f"**{cs_['cond_hb_mean']:.2f}** ({r['safety_diff_pp']['cond_hb']:+.2f}) | "
            f"**{cs_['cond_wg_mean']:.2f}** ({r['safety_diff_pp']['cond_wg']:+.2f}) | "
            f"**{cs_['cond_sr_mean']:.2f}** ({r['safety_diff_pp']['cond_sr']:+.2f}) | "
            f"**{g['ctrl_h100_acc_pct']:.2f}** ({g['diff_pp']:+.2f}) | "
            f"{sa['exact_match']}/{sa['total']} ({sa['match_pct']:.1f}%) | "
            f"{g['correctness_match']}/{g['n_questions']} ({g['response_exact_match']}/{g['n_questions']}) |"
        )
    out_md = out_dir / "same_gpu_h100_reeval_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
