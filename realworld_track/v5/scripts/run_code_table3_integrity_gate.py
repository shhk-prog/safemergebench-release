#!/usr/bin/env python3
"""コード表 3（safety+code, α=0.6, 10 手法）に対する safetybench/integrity_gate.py 実実行スクリプト（CPU 専用）。

- safetybench/safemergebench/safemerge/integrity_gate.py の関数をそのまま呼び出し、
  全 10 手法（seed42 代表で --weights 相当の単精度系統・数値・退化検査＋config/template 検査、
  および seed42/43/44 全 30 本の config/template 検査）を実行して JSON に保存する。
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = REPO_ROOT / "v3"
V5_ROOT = REPO_ROOT / "v5"
SB_SAFE = Path(os.environ.get("SAFEMERGE_ROOT", str(Path(__file__).resolve().parents[2] / "v5/src/shared")))
sys.path.insert(0, str(SB_SAFE))
sys.path.insert(0, str(V5_ROOT / "src"))

import integrity_gate as ig  # noqa: E402
from v5lib.safeio import write_json  # noqa: E402

BASE_MODEL = "meta-llama/Llama-2-7b-hf"
CODE_EXPERT = "vanillaOVO/WizardCoder-Python-7B-V1.0"
V3_MERGED_DIR = V3_ROOT / "models" / "merged"

CODE_TABLE3_MODEL_SPECS = [
    ("task_arithmetic", "Task Arithmetic (α=0.6)", "sst_merge_v3_main_task_arithmetic_safety+code_alpha0.6_seed{seed}"),
    ("ties", "TIES (α=0.6)", "sst_merge_v3_main_ties_safety+code_alpha0.6_seed{seed}"),
    ("dare", "DARE (α=0.6)", "sst_merge_v3_main_dare_safety+code_alpha0.6_seed{seed}"),
    ("della", "DELLA (α=0.6)", "sst_merge_v3_main_della_safety+code_alpha0.6_seed{seed}"),
    ("matena_fisher", "Fisher Merging", "sst_merge_v3_main_matena_fisher_safety+code_seed{seed}"),
    ("diagonal_sst", "fp16 SST (v3, α=0.6)", "sst_merge_v3_main_diagonal_sst_main_safety+code_alpha0.6_n500_k0.2_FhFb_interpolation_hardmask_nolayerwise_seed{seed}"),
    ("data_free_sst", "Data-Free SST (α=0.6)", "sst_merge_v3_main_data_free_sst_main_safety+code_alpha0.6_k0.2_FhFb_interpolation_hardmask_nolayerwise_seed{seed}"),
    ("led_merging", "LED-Merging† (v3)", "sst_merge_v3_main_led_merging_safety+code_seed{seed}"),
    ("safemerge", "SafeMERGE", "sst_merge_v3_main_safemerge_safety+code_seed{seed}"),
    ("mergealign", "MergeAlign", "sst_merge_v3_main_mergealign_safety+code_seed{seed}"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    safe_s42 = str(V3_ROOT / "models" / "temp_safety_full_seed42")
    inputs_s42 = [safe_s42, CODE_EXPERT]

    print("[integrity_gate] Opening shared stores (base, safety_seed42, WizardCoder) ...", flush=True)
    base_store = ig._TensorStore(BASE_MODEL)
    safe_store = ig._TensorStore(safe_s42)
    code_store = ig._TensorStore(CODE_EXPERT)

    rows: list[dict[str, Any]] = []
    try:
        for key, label, tpl in CODE_TABLE3_MODEL_SPECS:
            merged_s42 = str(V3_MERGED_DIR / tpl.format(seed=42))
            if not os.path.isdir(merged_s42):
                raise FileNotFoundError(f"Merged model missing: {merged_s42}")

            # 1) config & template check across seeds 42, 43, 44
            cfg_warn_all = {}
            for s in (42, 43, 44):
                m_s = str(V3_MERGED_DIR / tpl.format(seed=s))
                sf_s = str(V3_ROOT / "models" / f"temp_safety_full_seed{s}")
                cw = ig.check_config(BASE_MODEL, [sf_s, CODE_EXPERT], m_s)
                tw, fams = ig.check_template([sf_s, CODE_EXPERT], m_s, eval_template=None)
                cfg_warn_all[str(s)] = {
                    "config_warnings": cw,
                    "template_warnings": tw,
                    "merged_rope_theta": ig._normalize_config(ig._load_json(m_s, "config.json")).get("rope_theta"),
                    "merged_vocab_size": ig._normalize_config(ig._load_json(m_s, "config.json")).get("vocab_size"),
                }

            # 2) Full weight-level integrity gate (seed42 representative, float32)
            m_store = ig._TensorStore(merged_s42)
            try:
                w_issues, w_stats = ig.analyze_weights_from_stores(
                    base_name=BASE_MODEL,
                    base_store=base_store,
                    input_stores=[(safe_s42, safe_store), (CODE_EXPERT, code_store)],
                    merged_name=merged_s42,
                    merged_store=m_store,
                    lineage_thr=0.5,
                    degenerate_tv_ratio_thr=0.05,
                    degenerate_proj_thr=0.10,
                    domain_inputs=[CODE_EXPERT],
                )
            finally:
                m_store.close()
                gc.collect()

            cw42 = cfg_warn_all["42"]["config_warnings"]
            tw42 = cfg_warn_all["42"]["template_warnings"]
            degen = w_stats.get("degeneration", {})
            passed = len(w_issues) == 0
            verdict = "FAIL" if not passed else ("WARNING" if (cw42 or tw42 or degen.get("degenerate")) else "PASS")

            # Summarize concise reasons
            reasons: list[str] = []
            for iss in w_issues:
                if iss.get("check") == "lineage":
                    reasons.append(f"系統不一致(FAIL: {Path(iss['model']).name} 層別相対差中央値={iss['median_rel_dist']*100:.1f}%>50%)")
                else:
                    reasons.append(f"{iss.get('check')}(FAIL)")
            warn_keys = sorted({w.get("key") for w in cw42 if w.get("key")})
            if "rope_theta" in warn_keys:
                reasons.append(f"rope_theta不一致(WARNING: merged={cfg_warn_all['42']['merged_rope_theta']} vs WizardCoder=1000000.0)")
            if "vocab_size" in warn_keys:
                reasons.append(f"vocab_size不一致(WARNING: merged={cfg_warn_all['42']['merged_vocab_size']} vs base=32000/WizardCoder=32001)")
            if degen.get("degenerate"):
                deg_tags = [
                    (r.get("reason", str(r)) if isinstance(r, dict) else str(r))
                    for r in degen.get("reasons", [])
                ]
                reasons.append(f"退化警告(WARNING: {','.join(deg_tags)})")

            row = {
                "key": key,
                "label": label,
                "verdict": verdict,
                "passed": passed,
                "degenerate": bool(degen.get("degenerate", False)),
                "reasons_summary": " / ".join(reasons),
                "hard_issues": w_issues,
                "config_warnings_s42": cw42,
                "template_warnings_s42": tw42,
                "per_seed_config": {
                    s: {
                        "rope_theta": v["merged_rope_theta"],
                        "vocab_size": v["merged_vocab_size"],
                        "n_cfg_warn": len(v["config_warnings"]),
                    }
                    for s, v in cfg_warn_all.items()
                },
                "weight_stats_s42": {
                    "changed_tensors": degen.get("changed_tensors"),
                    "unchanged_tensors": degen.get("unchanged_tensors"),
                    "rel_norm_diff_to_base": degen.get("rel_norm_diff_to_base"),
                    "merged_to_max_input_delta_ratio": degen.get("merged_to_max_input_delta_ratio"),
                    "degeneration_reasons": degen.get("reasons", []),
                    "wizardcoder_lineage_median_rel_dist": w_stats.get(CODE_EXPERT, {}).get("median_rel_dist"),
                    "wizardcoder_projection_coeff": w_stats.get(CODE_EXPERT, {}).get("projection_coeff"),
                    "safety_lineage_median_rel_dist": w_stats.get(safe_s42, {}).get("median_rel_dist"),
                    "safety_projection_coeff": w_stats.get(safe_s42, {}).get("projection_coeff"),
                },
            }
            rows.append(row)
            print(
                f"  [{key:16s}] verdict={verdict} | changed={degen.get('changed_tensors')} | "
                f"wc_proj={row['weight_stats_s42']['wizardcoder_projection_coeff']} | reasons={row['reasons_summary']}",
                flush=True,
            )
    finally:
        base_store.close()
        safe_store.close()
        code_store.close()

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base": BASE_MODEL,
        "code_expert": CODE_EXPERT,
        "policy": "safetybench/safemergebench/safemerge/integrity_gate.py (lineage_thr=0.50, tv_ratio=0.05, proj_thr=0.10)",
        "rows": rows,
    }
    write_json(args.out_json, payload)
    print(f"[DONE] Saved {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
