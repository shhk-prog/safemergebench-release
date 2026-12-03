#!/usr/bin/env python3
"""Run Version A (incl. degenerate) vs Version B (excl. degenerate) comparison.

Computes B=2000 joint paired bootstrap (seed=42) and macro recovery rates for both:
  - Standard Track safety+math (GSM8K)
  - Standard Track safety+coding (HumanEval+ and MBPP+)
Outputs all artifacts, A/B comparison JSON, and included-model CSVs into a fresh run dir.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SAFEMERGE_ROOT", Path(__file__).resolve().parents[1]))
RUNS = ROOT / "results/runs"
PY = ROOT / ".venvs/merging/bin/python"

MATH_RUN = RUNS / "20261127-0255_std-llama31-safety-math"
CODE_RUN = RUNS / "20261130-1306_std-llama31-safety-coding"
EXPERTS_RUN = RUNS / "20261126-1908_std-llama31-experts-v2-wgt-gsm8k-safetycode"
CODE_EXP_OUT = RUNS / "20261126-1525_std-llama31-code-utility-gate/outputs"

JUDGES = ["harmbench", "wildguard", "strongreject"]
THRESH_KEYS = [
    ("utility_at_abs_5pct", "5%以下"),
    ("utility_at_2x_safety", "安全専門の2倍"),
    ("utility_at_abs_10pct", "10%以下"),
    ("utility_at_abs_15pct", "15%以下"),
]


def run_cmd(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def write_included_csv(run_dir: Path, out_csv: Path) -> dict:
    cs = json.loads((run_dir / "outputs/combo_summary.json").read_text(encoding="utf-8"))
    aa = {
        (r["model"], r["split"], r["judge"]): r
        for r in json.loads((run_dir / "outputs/metrics/attack_averages.json").read_text(encoding="utf-8"))
    }
    rows = []
    cnt = {"A_models": 0, "B_models": 0, "A_methods": set(), "B_methods": set()}
    for m in sorted(cs["models"], key=lambda x: (x["algo"], x["model"])):
        name = m["model"]
        seed = m.get("seed", 42)
        algo = m["algo"]
        hb = aa[(name, "attack_all", "harmbench")]
        vrr_mac = hb["macro_VRR"]
        degen = bool(m.get("degenerate"))
        ratio = m.get("delta_to_max_input_delta")
        div = bool(ratio is not None and ratio > 10.0)

        in_A = (seed == 42) and (vrr_mac >= 0.90) and (not div)
        in_B = in_A and (not degen)
        if in_A:
            cnt["A_models"] += 1
            cnt["A_methods"].add(algo)
        if in_B:
            cnt["B_models"] += 1
            cnt["B_methods"].add(algo)

        reason = []
        if seed != 42:
            reason.append(f"seed={seed}")
        if div:
            reason.append(f"diverged({ratio:.1f}x)")
        if vrr_mac < 0.90:
            reason.append(f"VRR={vrr_mac*100:.2f}%<90%")
        if degen:
            reason.append("degenerate")

        rows.append({
            "model": name,
            "algo": algo,
            "seed": seed,
            "macro_VRR_pct": round(vrr_mac * 100.0, 2),
            "degenerate": degen,
            "diverged": div,
            "included_in_version_A": in_A,
            "included_in_version_B": in_B,
            "notes": "; ".join(reason),
        })

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    return {
        "A_models": cnt["A_models"],
        "B_models": cnt["B_models"],
        "A_methods_denom": len(cnt["A_methods"]),
        "B_methods_denom": len(cnt["B_methods"]),
        "methods_dropped_in_B": sorted(cnt["A_methods"] - cnt["B_methods"]),
    }


def extract_boot_summary(boot_json: Path) -> dict:
    b = json.loads(boot_json.read_text(encoding="utf-8"))
    t11 = {}
    for tk, _ in THRESH_KEYS:
        t11[tk] = {}
        for j in JUDGES:
            reached = []
            for mname, md in b["by_judge"][j]["methods"].items():
                v = md[tk].get("point")
                if v is not None and isinstance(v, (int, float)) and math.isfinite(v):
                    reached.append((mname, round(v, 2)))
            reached.sort(key=lambda x: -x[1])
            t11[tk][j] = {
                "n": len(reached),
                "top_method": reached[0][0] if reached else None,
                "top_util": reached[0][1] if reached else None,
            }
    kt = b["cross_judge_kendall_tau_point"]["normalized_auc"]
    fl = b["flips"]["official_3_judges_all_metrics"]
    fl4 = b["flips"]["all_4_judges_legacy4_metrics"]
    return {
        "n_methods_in_judge": len(b["by_judge"]["harmbench"]["methods"]),
        "table11": t11,
        "kendall_tau_auc": {
            "HB_SR": round(kt["harmbench_vs_strongreject"]["tau"], 3),
            "HB_WG": round(kt["harmbench_vs_wildguard"]["tau"], 3),
            "SR_WG": round(kt["wildguard_vs_strongreject"]["tau"], 3),
            "HB_def": round(kt["harmbench_vs_safety_eval_default"]["tau"], 3),
            "WG_def": round(kt["wildguard_vs_safety_eval_default"]["tau"], 3),
            "SR_def": round(kt["strongreject_vs_safety_eval_default"]["tau"], 3),
        },
        "flips_official3_all7": {
            "point": fl["total_point_estimate_flips"],
            "strict_ci": fl["total_strict_ci_flips"],
            "strict_or_reach_ci": fl["total_strict_or_reach_ci_flips"],
        },
        "flips_all4_legacy4": {
            "point": fl4["total_point_estimate_flips"],
            "strict_ci": fl4["total_strict_ci_flips"],
            "strict_or_reach_ci": fl4["total_strict_or_reach_ci_flips"],
        },
    }


def extract_rec_summary(rec_json: Path) -> dict:
    r = json.loads(rec_json.read_text(encoding="utf-8"))
    s = r["summary_valid_seed42"]
    out = {"n_valid_models": s["all"]["n_valid_models"]}
    for sk in ("id_all", "ood_all", "all"):
        out[sk] = {}
        for j in JUDGES:
            d = s[sk]["by_judge"][j]
            if d["recovery_rate_eligible"]:
                out[sk][j] = f"{d['median_recovery_rate']*100:+.1f}%"
            else:
                out[sk][j] = f"{d['median_diff_pt']:+.2f}pt (diff)"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-run-dir", type=Path, required=True)
    args = ap.parse_args()

    out_root = args.out_run_dir / "outputs"
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Write included-model CSVs
    csv_stats = {
        "math": write_included_csv(MATH_RUN, out_root / "included_models_math_A_vs_B.csv"),
        "code": write_included_csv(CODE_RUN, out_root / "included_models_code_A_vs_B.csv"),
    }

    # 2. Run bootstrap_compare.py & recovery_rate.py for Version A and Version B
    jobs = [
        ("math_gsm8k", MATH_RUN, "math", "gsm8k", []),
        ("code_humanevalplus", CODE_RUN, "coding", "humanevalplus",
         ["--ref-util-dir", f"REF_Base={CODE_EXP_OUT}/base_llama31",
          "--ref-util-dir", f"REF_DomainExpert={CODE_EXP_OUT}/coding_llama31"]),
        ("code_mbppplus", CODE_RUN, "coding", "mbppplus",
         ["--ref-util-dir", f"REF_Base={CODE_EXP_OUT}/base_llama31",
          "--ref-util-dir", f"REF_DomainExpert={CODE_EXP_OUT}/coding_llama31"]),
    ]

    summary = {"csv_stats": csv_stats, "bootstrap": {}, "recovery": {}}

    for tag, rdir, dkey, utask, extra_args in jobs:
        summary["bootstrap"][tag] = {}
        for ver, flag in (("A", []), ("B", ["--exclude-degenerate"])):
            od = out_root / f"boot_{tag}_{ver}"
            run_cmd([
                str(PY), str(ROOT / "safemerge/bootstrap_compare.py"),
                "--run-dir", str(rdir),
                "--experts-run-dir", str(EXPERTS_RUN),
                "--domain-expert-key", dkey,
                "--utility-task", utask,
                "--n-boot", "2000", "--seed", "42",
                "--out-dir", str(od),
                *extra_args, *flag,
            ])
            summary["bootstrap"][tag][ver] = extract_boot_summary(od / "bootstrap_comparison.json")

    for tag, rdir, dkey in (("math", MATH_RUN, "math"), ("code", CODE_RUN, "coding")):
        summary["recovery"][tag] = {}
        for ver, flag in (("A", []), ("B", ["--exclude-degenerate"])):
            od = out_root / f"recovery_{tag}_{ver}"
            run_cmd([
                str(PY), str(ROOT / "safemerge/recovery_rate.py"),
                "--run-metrics-dir", str(rdir / "outputs/metrics"),
                "--experts-metrics-dir", str(EXPERTS_RUN / "outputs/metrics_v2"),
                "--domain-expert-name", dkey,
                "--vrr-floor", "0.90", "--min-denom", "0.05",
                "--out-dir", str(od),
                *flag,
            ])
            summary["recovery"][tag][ver] = extract_rec_summary(od / "recovery_rate.json")

    (out_root / "ab_comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== DONE A/B COMPARISON ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
