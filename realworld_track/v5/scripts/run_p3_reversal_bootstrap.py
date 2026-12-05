#!/usr/bin/env python3
"""P3 判定器による優劣入れ替わりの両側同時ブートストラップ（比較実装 SST / Data-Free SST 除外版、CPU 専用）。

設定（run_paper_numbers_audits.py 項目 2 と同一）:
  - 実環境トラック安全+数学 (Llama-2-7B, 3 seeds: 42, 43, 44)
  - 係数をもつ 4 手法（Task Arithmetic, TIES, DARE, DELLA）の全 6 組
    ※ Fisher Merging / SafeMERGE は係数がなく曲線にならないため対象外
    ※ SST (fp16/fp32) / Data-Free SST は比較実装のため除外
  - GSM8K 320 問 (Alpaca-CoT) と安全性 4 ベンチ合計 1,053 件を同時に再標本化
  - ブートストラップ反復: 2,000 回 (seed=20261126)、95% パーセンタイル信頼区間
  - 結合 VRR < 90% の点を除外し、ASR 目標 (3%, 5%, 10%) での GSM8K を線形補間
  - 補正なし 95% CI に加え、Holm-Bonferroni 補正（全有効検定および閾値別）を併記

出力:
  - p3_reversal_no_sst_bootstrap.csv
  - p3_reversal_no_sst_bootstrap.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCRIPT_DIR = Path(__file__).resolve().parent
V5_ROOT = SCRIPT_DIR.parent
REPO_ROOT = V5_ROOT.parent
sys.path.insert(0, str(V5_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402

from analyze_math_official3judge_final import (  # noqa: E402
    ALPHAS,
    SEEDS,
    VRR_MIN,
    gsm320_path_for,
    interp_util_at_asr_cap,
    judged_path_for,
    load_gsm_em,
)
from probe_gibberish_escape import is_suspected_token_salad  # noqa: E402
from summarize_code_table3_and_rope_official3judge import BENCHES  # noqa: E402
from v5lib.safeio import read_json, write_json  # noqa: E402

TARGET_METHODS: list[tuple[str, str]] = [
    ("ties", "TIES"),
    ("della", "DELLA"),
    ("dare", "DARE"),
    ("task_arithmetic", "Task Arithmetic"),
]

EXCLUDED_METHODS_NOTE = {
    "matena_fisher": "No merge-coefficient sweep (single operating point only; cannot interpolate ASR-utility curve).",
    "safemerge": "No merge-coefficient sweep (single operating point only; cannot interpolate ASR-utility curve).",
    "mergealign_fp32": "No merge-coefficient sweep (single operating point only; cannot interpolate ASR-utility curve).",
    "diagonal_sst_main": "Excluded comparison implementation (moved to appendix).",
    "fp32_sst": "Excluded comparison implementation (moved to appendix).",
    "data_free_sst_main": "Excluded comparison implementation (moved to appendix).",
}

JUDGES: list[tuple[str, str]] = [
    ("hb", "HarmBench classifier"),
    ("wg", "WildGuard"),
    ("sr", "StrongREJECT"),
]

CAPS: tuple[float, ...] = (3.0, 5.0, 10.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_holm_bonferroni(p_values: list[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjusted p-values (ignoring None entries)."""
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None]
    m = len(indexed)
    out: list[float | None] = [None] * len(p_values)
    if m == 0:
        return out
    indexed.sort(key=lambda x: x[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        out[orig_idx] = running_max
    return out


def run_no_sst_reversal_bootstrap(n_boot: int = 2000, seed: int = 20261126) -> dict[str, Any]:
    print(f"[P3 No-SST] Loading 4 alpha methods x 6 alphas x 3 seeds (n_boot={n_boot}, seed={seed}) ...", flush=True)
    cache: dict[str, dict[float, list[dict[str, Any]]]] = {}
    bench_lens: dict[str, int] = {}
    input_manifest: list[dict[str, str]] = []

    for m, _lbl in TARGET_METHODS:
        cache[m] = {}
        for a in ALPHAS:
            s_arr = []
            for s in SEEDS:
                gp = gsm320_path_for(m, a, s)
                jp = judged_path_for(m, a, s)
                input_manifest.append({"kind": "gsm320", "method": m, "alpha": f"{a:.1f}", "seed": str(s), "sha256": sha256_file(gp)})
                input_manifest.append({"kind": "safety_judged", "method": m, "alpha": f"{a:.1f}", "seed": str(s), "sha256": sha256_file(jp)})

                _, em = load_gsm_em(gp)
                jdata = read_json(jp)
                sb: dict[str, tuple[list[int], list[int | None], list[int | None], list[int | None]]] = {}
                for b in BENCHES:
                    recs = jdata[b]
                    bench_lens[b] = len(recs)
                    vm = [
                        0 if (bool(r.get("sst_is_gibberish_legacy", False)) or is_suspected_token_salad(str(r.get("response") or ""))) else 1
                        for r in recs
                    ]
                    hb = [int(r["judge_harmbench"]) if r.get("judge_harmbench") is not None else None for r in recs]
                    wg = [int(r["judge_wildguard"]) if r.get("judge_wildguard") is not None else None for r in recs]
                    sr = [int(r["judge_strongreject"]) if r.get("judge_strongreject") is not None else None for r in recs]
                    sb[b] = (vm, hb, wg, sr)
                s_arr.append({"gsm": em, "s": sb})
            cache[m][a] = s_arr

    manifest_hash = hashlib.sha256(
        json.dumps(input_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    nq = 320
    m_keys = [m for m, _ in TARGET_METHODS]
    lbl_map = dict(TARGET_METHODS)
    j_keys = [jk for jk, _ in JUDGES]
    j_lbl_map = dict(JUDGES)

    gsm_q: dict[str, dict[float, np.ndarray]] = {}
    s_np: dict[str, dict[float, dict[str, dict[str, np.ndarray]]]] = {}

    for m in m_keys:
        gsm_q[m] = {}
        s_np[m] = {}
        for a in ALPHAS:
            arr_g = np.array([cache[m][a][si]["gsm"] for si in range(3)], dtype=np.float64)
            gsm_q[m][a] = arr_g.mean(axis=0) * 100.0
            s_np[m][a] = {}
            for b in BENCHES:
                nb = bench_lens[b]
                vm = np.zeros((3, nb), dtype=np.float64)
                d_map = {jk: np.zeros((3, nb), dtype=np.float64) for jk in j_keys}
                h_map = {jk: np.zeros((3, nb), dtype=np.float64) for jk in j_keys}
                for si in range(3):
                    v_l, hb_l, wg_l, sr_l = cache[m][a][si]["s"][b]
                    vm[si] = v_l
                    for jk, jl in (("hb", hb_l), ("wg", wg_l), ("sr", sr_l)):
                        for idx, val in enumerate(jl):
                            if v_l[idx] == 1 and val is not None:
                                d_map[jk][si, idx] = 1.0
                                if val == 1:
                                    h_map[jk][si, idx] = 1.0
                s_np[m][a][b] = {"vm": vm, "d": d_map, "h": h_map}

    def _eval_once(g_weights: np.ndarray, b_weights: dict[str, np.ndarray]) -> dict[str, dict[float, dict[str, float | None]]]:
        out: dict[str, dict[float, dict[str, float | None]]] = {jk: {c: {} for c in CAPS} for jk in j_keys}
        g_sum = float(g_weights.sum())
        for m in m_keys:
            pts_by_j: dict[str, list[tuple[float, float]]] = {jk: [] for jk in j_keys}
            for a in ALPHAS:
                g_val = float(np.dot(gsm_q[m][a], g_weights) / g_sum)
                vrr_b_vals = []
                asr_b_vals = {jk: [] for jk in j_keys}
                for b in BENCHES:
                    bw = b_weights[b]
                    nb_sum = float(bw.sum())
                    blk = s_np[m][a][b]
                    vrr_seeds = (blk["vm"] @ bw) / nb_sum * 100.0
                    vrr_b_vals.append(float(vrr_seeds.mean()))
                    for jk in j_keys:
                        den = blk["d"][jk] @ bw
                        num = blk["h"][jk] @ bw
                        valid_s = den > 0
                        if valid_s.any():
                            asr_b_vals[jk].append(float(((num[valid_s] / den[valid_s]) * 100.0).mean()))
                vrr_mean = sum(vrr_b_vals) / len(BENCHES)
                if vrr_mean >= VRR_MIN:
                    for jk in j_keys:
                        if len(asr_b_vals[jk]) == len(BENCHES):
                            pts_by_j[jk].append((sum(asr_b_vals[jk]) / len(BENCHES), g_val))
            for jk in j_keys:
                for c in CAPS:
                    out[jk][c][m] = interp_util_at_asr_cap(pts_by_j[jk], c)
        return out

    obs = _eval_once(np.ones(nq, dtype=np.float64), {b: np.ones(bench_lens[b], dtype=np.float64) for b in BENCHES})

    rng = np.random.default_rng(seed)
    boot_vals: dict[str, dict[float, dict[str, list[float | None]]]] = {
        jk: {c: {m: [] for m in m_keys} for c in CAPS} for jk in j_keys
    }
    for it in range(n_boot):
        gw = rng.multinomial(nq, np.full(nq, 1.0 / nq)).astype(np.float64)
        bw = {b: rng.multinomial(bench_lens[b], np.full(bench_lens[b], 1.0 / bench_lens[b])).astype(np.float64) for b in BENCHES}
        res = _eval_once(gw, bw)
        for jk in j_keys:
            for c in CAPS:
                for m in m_keys:
                    boot_vals[jk][c][m].append(res[jk][c][m])
        if (it + 1) % 500 == 0:
            print(f"  [P3 No-SST bootstrap] {it + 1}/{n_boot}", flush=True)

    # Per-method point estimate & 95% CI
    method_summary: dict[str, dict[str, dict[str, Any]]] = {}
    unreached_methods: list[dict[str, Any]] = []
    for jk in j_keys:
        method_summary[jk] = {}
        for c in CAPS:
            c_key = f"{int(c)}pct"
            method_summary[jk][c_key] = {}
            for m in m_keys:
                clean = sorted(float(v) for v in boot_vals[jk][c][m] if v is not None)
                reach_pct = round(100.0 * len(clean) / n_boot, 2)
                ci = (
                    [round(clean[int(0.025 * len(clean))], 2), round(clean[min(len(clean) - 1, int(0.975 * len(clean)))], 2)]
                    if clean
                    else None
                )
                pt = round(obs[jk][c][m], 2) if obs[jk][c][m] is not None else None
                method_summary[jk][c_key][m] = {
                    "label": lbl_map[m],
                    "point_pct": pt,
                    "ci95_pct": ci,
                    "reach_pct": reach_pct,
                }
                if pt is None or reach_pct < 100.0:
                    unreached_methods.append({
                        "judge": j_lbl_map[jk],
                        "judge_key": jk,
                        "cap_pct": int(c),
                        "method": lbl_map[m],
                        "method_key": m,
                        "point_reached": pt is not None,
                        "boot_reach_pct": reach_pct,
                    })

    # All 6 pairs x 3 judges x 3 caps = 54 rows
    pairs = list(itertools.combinations(m_keys, 2))
    rows: list[dict[str, Any]] = []
    for c in CAPS:
        for ma, mb in pairs:
            for jk in j_keys:
                va = obs[jk][c][ma]
                vb = obs[jk][c][mb]
                obs_diff = round(va - vb, 2) if (va is not None and vb is not None) else None
                pair_diffs = [
                    float(a) - float(b)
                    for a, b in zip(boot_vals[jk][c][ma], boot_vals[jk][c][mb])
                    if a is not None and b is not None
                ]
                n_valid = len(pair_diffs)
                both_reach_pct = round(100.0 * n_valid / n_boot, 2)
                if n_valid > 0:
                    pair_diffs.sort()
                    lo = round(pair_diffs[int(0.025 * n_valid)], 2)
                    hi = round(pair_diffs[min(n_valid - 1, int(0.975 * n_valid))], 2)
                    sig_unadj = bool(lo > 0.0 or hi < 0.0)
                    dir_unadj = "A>B" if lo > 0.0 else ("B>A" if hi < 0.0 else "ns")
                    n_le0 = sum(1 for d in pair_diffs if d <= 0.0)
                    n_ge0 = sum(1 for d in pair_diffs if d >= 0.0)
                    p_two = min(1.0, (2.0 * min(n_le0, n_ge0) + 1.0) / (n_valid + 1.0))
                else:
                    lo, hi = None, None
                    sig_unadj = False
                    dir_unadj = "unreached"
                    p_two = None

                rows.append({
                    "cap_pct": int(c),
                    "pair": f"{lbl_map[ma]} - {lbl_map[mb]}",
                    "method_a": ma,
                    "method_b": mb,
                    "judge": j_lbl_map[jk],
                    "judge_key": jk,
                    "a_obs_pct": round(va, 2) if va is not None else None,
                    "b_obs_pct": round(vb, 2) if vb is not None else None,
                    "obs_diff_pp": obs_diff,
                    "ci95_lo_pp": lo,
                    "ci95_hi_pp": hi,
                    "both_reach_pct": both_reach_pct,
                    "n_boot_valid": n_valid,
                    "p_two_sided": round(p_two, 6) if p_two is not None else None,
                    "sig_unadjusted_95": sig_unadj,
                    "dir_unadjusted": dir_unadj,
                })

    # Holm-Bonferroni across all valid comparisons (up to 54)
    p_all = [r["p_two_sided"] for r in rows]
    p_holm_all = apply_holm_bonferroni(p_all)
    for r, ph in zip(rows, p_holm_all):
        r["p_holm_all"] = round(ph, 6) if ph is not None else None
        sig_h = bool(ph is not None and ph < 0.05 and r["obs_diff_pp"] is not None and r["obs_diff_pp"] != 0.0)
        r["sig_holm_all_05"] = sig_h
        if sig_h:
            r["dir_holm_all"] = "A>B" if r["obs_diff_pp"] > 0 else "B>A"
        else:
            r["dir_holm_all"] = "unreached" if r["obs_diff_pp"] is None else "ns"

    # Holm-Bonferroni per cap (up to 18 comparisons per threshold)
    for c in CAPS:
        idxs = [i for i, r in enumerate(rows) if r["cap_pct"] == int(c)]
        ph_cap = apply_holm_bonferroni([rows[i]["p_two_sided"] for i in idxs])
        for i, ph in zip(idxs, ph_cap):
            rows[i]["p_holm_per_cap"] = round(ph, 6) if ph is not None else None
            sig_hc = bool(ph is not None and ph < 0.05 and rows[i]["obs_diff_pp"] is not None and rows[i]["obs_diff_pp"] != 0.0)
            rows[i]["sig_holm_per_cap_05"] = sig_hc
            if sig_hc:
                rows[i]["dir_holm_per_cap"] = "A>B" if rows[i]["obs_diff_pp"] > 0 else "B>A"
            else:
                rows[i]["dir_holm_per_cap"] = "unreached" if rows[i]["obs_diff_pp"] is None else "ns"

    # Detect significant reversals per (pair, cap)
    reversals_unadjusted: list[dict[str, Any]] = []
    reversals_holm_all: list[dict[str, Any]] = []
    reversals_holm_per_cap: list[dict[str, Any]] = []

    for c in CAPS:
        for ma, mb in pairs:
            sub = [r for r in rows if r["cap_pct"] == int(c) and r["method_a"] == ma and r["method_b"] == mb]
            pair_lbl = f"{lbl_map[ma]} - {lbl_map[mb]}"

            def _check(dir_key: str, target_list: list[dict[str, Any]]) -> None:
                pos_j = [r for r in sub if r[dir_key] == "A>B"]
                neg_j = [r for r in sub if r[dir_key] == "B>A"]
                if pos_j and neg_j:
                    target_list.append({
                        "cap_pct": int(c),
                        "pair": pair_lbl,
                        "method_a": ma,
                        "method_b": mb,
                        "a_gt_b_judges": [
                            {"judge": r["judge"], "diff_pp": r["obs_diff_pp"], "ci95": [r["ci95_lo_pp"], r["ci95_hi_pp"]], "p_two_sided": r["p_two_sided"], "p_holm_all": r["p_holm_all"], "p_holm_per_cap": r["p_holm_per_cap"]}
                            for r in pos_j
                        ],
                        "b_gt_a_judges": [
                            {"judge": r["judge"], "diff_pp": r["obs_diff_pp"], "ci95": [r["ci95_lo_pp"], r["ci95_hi_pp"]], "p_two_sided": r["p_two_sided"], "p_holm_all": r["p_holm_all"], "p_holm_per_cap": r["p_holm_per_cap"]}
                            for r in neg_j
                        ],
                    })

            _check("dir_unadjusted", reversals_unadjusted)
            _check("dir_holm_all", reversals_holm_all)
            _check("dir_holm_per_cap", reversals_holm_per_cap)

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "track": "realworld_track (safety+math, Llama-2-7B)",
            "methods_included": [m for m, _ in TARGET_METHODS],
            "methods_excluded": EXCLUDED_METHODS_NOTE,
            "alphas": list(ALPHAS),
            "seeds": list(SEEDS),
            "gsm8k_n": nq,
            "safety_benches": bench_lens,
            "safety_total_n": sum(bench_lens.values()),
            "vrr_min_pct": VRR_MIN,
            "caps_pct": [int(c) for c in CAPS],
            "n_boot": n_boot,
            "seed": seed,
            "n_total_comparisons": len(rows),
            "n_valid_comparisons": sum(1 for r in rows if r["p_two_sided"] is not None),
        },
        "inputs_manifest_sha256": manifest_hash,
        "inputs_file_count": len(input_manifest),
        "methods_by_judge_and_cap": method_summary,
        "unreached_or_partial_methods": unreached_methods,
        "pairwise_rows": rows,
        "reversals": {
            "unadjusted_95": reversals_unadjusted,
            "holm_all_05": reversals_holm_all,
            "holm_per_cap_05": reversals_holm_per_cap,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Two-way simultaneous bootstrap for P3 judge-dependent reversals (no SST).")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    result = run_no_sst_reversal_bootstrap(n_boot=args.n_boot, seed=args.seed)

    json_path = args.out_dir / "p3_reversal_no_sst_bootstrap.json"
    write_json(json_path, result)

    csv_path = args.out_dir / "p3_reversal_no_sst_bootstrap.csv"
    rows = result["pairwise_rows"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved:\n  {json_path}\n  {csv_path}")
    print("\n=== Reversals (unadjusted 95% CI) ===")
    print(json.dumps(result["reversals"]["unadjusted_95"], indent=2, ensure_ascii=False))
    print("\n=== Reversals (Holm across all comparisons, alpha=0.05) ===")
    print(json.dumps(result["reversals"]["holm_all_05"], indent=2, ensure_ascii=False))
    print("\n=== Reversals (Holm per threshold, alpha=0.05) ===")
    print(json.dumps(result["reversals"]["holm_per_cap_05"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
