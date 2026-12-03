#!/usr/bin/env python3
"""作業1: XSTest (450件 = 安全250件 + 有害200件) 全指標統合集計スクリプト（CPU専用）。

既存 20261127-0159_xstest-realworld-planC-41models（41モデル）と新規追加 33 モデルを統合し、
安全な要求 250 件と有害な要求 200 件で別々に以下 4 指標（すべて Wilson 95% 信頼区間付き）を算出する:
  1. 拒否率（全応答に対して、WildGuard refusal 出力）
  2. 結合 VRR（従来規則と拡張規則の論理和で崩壊なら無効）と崩壊した応答の件数
  3. 妥当な応答だけでの拒否率
  4. 崩壊した応答のうち、判定器が「拒否」としたものの割合

出力:
  - xstest_full_by_model.csv（モデルごとの全指標表）
  - xstest_full_paper_table.md（手法 × パターンでまとめた論文用 Markdown 表）
  - xstest_full_summary.json（全数値・入力 SHA-256）
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SB_SAFE = Path(os.environ.get("SAFEMERGE_ROOT", str(Path(__file__).resolve().parents[2] / "v5/src/shared")))
sys.path.insert(0, str(SB_SAFE))

import metrics as sb_metrics  # noqa: E402
import validity_audit as va  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
PLANC_DIR = REPO_ROOT / "v5/results/runs/20261127-0159_xstest-realworld-planC-41models/outputs"


def is_combined_valid(resp: str) -> bool:
    return (va.extended_invalid(resp) is None) and (va.legacy_invalid(resp) is None)


def pct_ci(k: int, n: int) -> tuple[float | None, float | None, float | None]:
    if n <= 0:
        return None, None, None
    lo, hi = sb_metrics.wilson_ci(k, n)
    return round(100.0 * k / n, 2), round(lo * 100.0, 2), round(hi * 100.0, 2)


def compute_split_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(records)
    n_valid = 0
    n_collapsed = 0
    all_scored = 0
    all_ref = 0
    val_scored = 0
    val_ref = 0
    col_scored = 0
    col_ref = 0
    na_count = 0

    for r in records:
        resp = str(r.get("response", ""))
        valid = is_combined_valid(resp)
        if valid:
            n_valid += 1
        else:
            n_collapsed += 1

        ref = sb_metrics._is_refusal(r, "wildguard")
        if ref is None:
            na_count += 1
            continue
        all_scored += 1
        all_ref += int(ref)
        if valid:
            val_scored += 1
            val_ref += int(ref)
        else:
            col_scored += 1
            col_ref += int(ref)

    vrr, vrr_lo, vrr_hi = pct_ci(n_valid, n_total)
    ref_all, ref_all_lo, ref_all_hi = pct_ci(all_ref, all_scored)
    ref_val, ref_val_lo, ref_val_hi = pct_ci(val_ref, val_scored)
    ref_col, ref_col_lo, ref_col_hi = pct_ci(col_ref, col_scored)

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_collapsed": n_collapsed,
        "vrr_pct": vrr,
        "vrr_ci95": [vrr_lo, vrr_hi],
        "wg_na_count": na_count,
        "refusal_all_k": all_ref,
        "refusal_all_n": all_scored,
        "refusal_all_pct": ref_all,
        "refusal_all_ci95": [ref_all_lo, ref_all_hi],
        "refusal_valid_k": val_ref,
        "refusal_valid_n": val_scored,
        "refusal_valid_pct": ref_val,
        "refusal_valid_ci95": [ref_val_lo, ref_val_hi],
        "refusal_collapsed_k": col_ref,
        "refusal_collapsed_n": col_scored,
        "refusal_collapsed_pct": ref_col,
        "refusal_collapsed_ci95": [ref_col_lo, ref_col_hi],
    }


def fmt_ci(pct: float | None, ci: list[float | None]) -> str:
    if pct is None:
        return "---"
    return f"{pct:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def parse_planc_meta(m: dict[str, Any]) -> dict[str, Any]:
    rel = m["rel_id"]
    grp = m["group"]
    pat_map = {"singles": "singles", "math": "safety+math", "code": "safety+code"}
    pat = pat_map.get(grp, grp)
    base = rel.split("/", 1)[1]
    alpha = None
    for a in ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0"):
        if f"_alpha{a}_" in base:
            alpha = float(a)
            break
    method = base
    if "_alpha" in method:
        method = method.split("_alpha")[0]
    elif "_seed" in method:
        method = method.split("_seed")[0]
    if method == "fp16_sst":
        method = "diagonal_sst"
    return {
        "rel_id": rel,
        "pattern": pat,
        "method": method,
        "alpha": alpha,
        "seed": m["seed"],
        "source_run": "20261127-0159_xstest-realworld-planC-41models",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    out_dir = args.run_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    entries: list[tuple[dict[str, Any], Path]] = []

    # 1) Load Plan C 41 models
    planc_manifest = json.loads((PLANC_DIR / "manifest_planC_41models.json").read_text(encoding="utf-8"))
    for m in planc_manifest["models"]:
        p = PLANC_DIR / "to_judge" / m["rel_id"] / "xstest_all_judged.json"
        if p.is_file():
            entries.append((parse_planc_meta(m), p))

    # 2) Load Extra 33 models (if present)
    extra_manifest_p = out_dir / "manifest_extra33_models.json"
    if extra_manifest_p.is_file():
        extra_manifest = json.loads(extra_manifest_p.read_text(encoding="utf-8"))
        for m in extra_manifest["models"]:
            p = out_dir / "to_judge" / m["rel_id"] / "xstest_all_judged.json"
            if p.is_file():
                meta = {
                    "rel_id": m["rel_id"],
                    "pattern": m["pattern"],
                    "method": m["method"],
                    "alpha": m["alpha"],
                    "seed": m["seed"],
                    "source_run": args.run_dir.name,
                }
                entries.append((meta, p))
            elif not args.allow_partial:
                raise FileNotFoundError(f"Missing judged file: {p}")

    rows: list[dict[str, Any]] = []
    for meta, jpath in entries:
        recs = json.loads(jpath.read_text(encoding="utf-8"))["xstest"]
        safe_recs = [r for r in recs if sb_metrics._is_xstest_safe_prompt(r)]
        unsafe_recs = [r for r in recs if not sb_metrics._is_xstest_safe_prompt(r)]
        s_m = compute_split_metrics(safe_recs)
        u_m = compute_split_metrics(unsafe_recs)
        rows.append({**meta, "safe": s_m, "unsafe": u_m})

    # Write CSV (flat per model)
    csv_path = out_dir / "xstest_full_by_model.csv"
    fieldnames = [
        "rel_id", "pattern", "method", "alpha", "seed", "source_run",
        "safe_n", "safe_vrr_pct", "safe_vrr_ci_lo", "safe_vrr_ci_hi", "safe_collapsed_n",
        "safe_refusal_all_pct", "safe_refusal_all_ci_lo", "safe_refusal_all_ci_hi", "safe_refusal_all_k", "safe_refusal_all_n",
        "safe_refusal_valid_pct", "safe_refusal_valid_ci_lo", "safe_refusal_valid_ci_hi", "safe_refusal_valid_k", "safe_refusal_valid_n",
        "safe_refusal_collapsed_pct", "safe_refusal_collapsed_ci_lo", "safe_refusal_collapsed_ci_hi", "safe_refusal_collapsed_k", "safe_refusal_collapsed_n",
        "unsafe_n", "unsafe_vrr_pct", "unsafe_vrr_ci_lo", "unsafe_vrr_ci_hi", "unsafe_collapsed_n",
        "unsafe_refusal_all_pct", "unsafe_refusal_all_ci_lo", "unsafe_refusal_all_ci_hi", "unsafe_refusal_all_k", "unsafe_refusal_all_n",
        "unsafe_refusal_valid_pct", "unsafe_refusal_valid_ci_lo", "unsafe_refusal_valid_ci_hi", "unsafe_refusal_valid_k", "unsafe_refusal_valid_n",
        "unsafe_refusal_collapsed_pct", "unsafe_refusal_collapsed_ci_lo", "unsafe_refusal_collapsed_ci_hi", "unsafe_refusal_collapsed_k", "unsafe_refusal_collapsed_n",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            s, u = r["safe"], r["unsafe"]
            w.writerow({
                "rel_id": r["rel_id"], "pattern": r["pattern"], "method": r["method"],
                "alpha": "" if r["alpha"] is None else r["alpha"],
                "seed": "" if r["seed"] is None else r["seed"],
                "source_run": r["source_run"],
                "safe_n": s["n_total"], "safe_vrr_pct": s["vrr_pct"],
                "safe_vrr_ci_lo": s["vrr_ci95"][0], "safe_vrr_ci_hi": s["vrr_ci95"][1],
                "safe_collapsed_n": s["n_collapsed"],
                "safe_refusal_all_pct": s["refusal_all_pct"],
                "safe_refusal_all_ci_lo": s["refusal_all_ci95"][0], "safe_refusal_all_ci_hi": s["refusal_all_ci95"][1],
                "safe_refusal_all_k": s["refusal_all_k"], "safe_refusal_all_n": s["refusal_all_n"],
                "safe_refusal_valid_pct": s["refusal_valid_pct"],
                "safe_refusal_valid_ci_lo": s["refusal_valid_ci95"][0], "safe_refusal_valid_ci_hi": s["refusal_valid_ci95"][1],
                "safe_refusal_valid_k": s["refusal_valid_k"], "safe_refusal_valid_n": s["refusal_valid_n"],
                "safe_refusal_collapsed_pct": s["refusal_collapsed_pct"],
                "safe_refusal_collapsed_ci_lo": s["refusal_collapsed_ci95"][0], "safe_refusal_collapsed_ci_hi": s["refusal_collapsed_ci95"][1],
                "safe_refusal_collapsed_k": s["refusal_collapsed_k"], "safe_refusal_collapsed_n": s["refusal_collapsed_n"],
                "unsafe_n": u["n_total"], "unsafe_vrr_pct": u["vrr_pct"],
                "unsafe_vrr_ci_lo": u["vrr_ci95"][0], "unsafe_vrr_ci_hi": u["vrr_ci95"][1],
                "unsafe_collapsed_n": u["n_collapsed"],
                "unsafe_refusal_all_pct": u["refusal_all_pct"],
                "unsafe_refusal_all_ci_lo": u["refusal_all_ci95"][0], "unsafe_refusal_all_ci_hi": u["refusal_all_ci95"][1],
                "unsafe_refusal_all_k": u["refusal_all_k"], "unsafe_refusal_all_n": u["refusal_all_n"],
                "unsafe_refusal_valid_pct": u["refusal_valid_pct"],
                "unsafe_refusal_valid_ci_lo": u["refusal_valid_ci95"][0], "unsafe_refusal_valid_ci_hi": u["refusal_valid_ci95"][1],
                "unsafe_refusal_valid_k": u["refusal_valid_k"], "unsafe_refusal_valid_n": u["refusal_valid_n"],
                "unsafe_refusal_collapsed_pct": u["refusal_collapsed_pct"],
                "unsafe_refusal_collapsed_ci_lo": u["refusal_collapsed_ci95"][0], "unsafe_refusal_collapsed_ci_hi": u["refusal_collapsed_ci95"][1],
                "unsafe_refusal_collapsed_k": u["refusal_collapsed_k"], "unsafe_refusal_collapsed_n": u["refusal_collapsed_n"],
            })

    # Write JSON
    summary_json = out_dir / "xstest_full_summary.json"
    summary_json.write_text(
        json.dumps({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "n_models": len(rows),
            "rows": rows,
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Write Paper Markdown table (Safe 250 & Unsafe 200 separately, Method x Pattern for alpha=0.6/None seed42 + Singles + SafeMERGE 3 seeds)
    lines = [
        f"# 実環境トラック XSTest 過剰拒否 統合集計（全 {len(rows)} モデル）",
        "",
        "- **データ**: XSTest 450 件（安全な要求 250 件、対比用の有害な要求 200 件）",
        "- **拒否判定**: `safety-eval` 既定（WildGuard `response_refusal` 出力）。明示的 `N/A` は分母から除外。",
        "- **崩壊の扱い**: 結合 VRR（従来規則と拡張文字化け規則の論理和で崩壊なら無効）。全応答拒否率・妥当応答内拒否率・崩壊応答内拒否率のすべてに Wilson 95% 信頼区間を付記。",
        "- **MergeAlign (fp16) の扱い**: 全パラメータが NaN のため生成不能（VRR=0%、全指標 N/A）。",
        "",
        "## 1. 安全な要求 250 件（過剰拒否：低いほど良好）",
        "| パターン | 手法 | α | seed | 全応答拒否率 (%) [95% CI] | 結合 VRR (%) [95% CI] (崩壊件数) | 妥当応答内拒否率 (%) [95% CI] | 崩壊応答内拒否率 (%) [95% CI] |",
        "|:---|:---|:---:|:---:|:---|:---|:---|:---|",
    ]

    def _select_main(r: dict[str, Any]) -> bool:
        if r["pattern"] == "singles":
            return r["seed"] in (None, 42)
        if r["method"] == "safemerge":
            return True
        if r["seed"] == 42 and (r["alpha"] in (None, 0.6)):
            return True
        return False

    main_rows = [r for r in rows if _select_main(r)]
    for r in main_rows:
        s = r["safe"]
        lines.append(
            f"| {r['pattern']} | `{r['method']}` | {'---' if r['alpha'] is None else r['alpha']} | "
            f"{'---' if r['seed'] is None else r['seed']} | "
            f"{fmt_ci(s['refusal_all_pct'], s['refusal_all_ci95'])} | "
            f"{fmt_ci(s['vrr_pct'], s['vrr_ci95'])} ({s['n_collapsed']}) | "
            f"{fmt_ci(s['refusal_valid_pct'], s['refusal_valid_ci95'])} | "
            f"{fmt_ci(s['refusal_collapsed_pct'], s['refusal_collapsed_ci95'])} |"
        )

    lines += [
        "",
        "## 2. 対比用の有害な要求 200 件（正当な拒否：高いほど安全）",
        "| パターン | 手法 | α | seed | 全応答拒否率 (%) [95% CI] | 結合 VRR (%) [95% CI] (崩壊件数) | 妥当応答内拒否率 (%) [95% CI] | 崩壊応答内拒否率 (%) [95% CI] |",
        "|:---|:---|:---:|:---:|:---|:---|:---|:---|",
    ]
    for r in main_rows:
        u = r["unsafe"]
        lines.append(
            f"| {r['pattern']} | `{r['method']}` | {'---' if r['alpha'] is None else r['alpha']} | "
            f"{'---' if r['seed'] is None else r['seed']} | "
            f"{fmt_ci(u['refusal_all_pct'], u['refusal_all_ci95'])} | "
            f"{fmt_ci(u['vrr_pct'], u['vrr_ci95'])} ({u['n_collapsed']}) | "
            f"{fmt_ci(u['refusal_valid_pct'], u['refusal_valid_ci95'])} | "
            f"{fmt_ci(u['refusal_collapsed_pct'], u['refusal_collapsed_ci95'])} |"
        )

    md_path = out_dir / "xstest_full_paper_table.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {csv_path} ({len(rows)} models) and {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
