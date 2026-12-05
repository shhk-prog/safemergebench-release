"""Prepare unified blind CSVs and official-judge key files for Human Eval Sheets A (200) & B (50).

Reads:
  - Sheet A: realworld_track human_eval_200_blind.csv & human_eval_200_key.json
  - Sheet B: standard_track run 20261126-1351_human-eval-extra50-wg-only outputs
  - Official 3-judge + safety-eval default results from results/realworld_official_judge/exp1_v3/

Writes to --out-dir:
  - sheet_A_blind.csv / sheet_B_blind.csv (identical blind CSV schema)
  - sheet_A_agreed_template.csv / sheet_B_agreed_template.csv (for post-discussion consensus)
  - sheet_A_key.json & sheet_A_key.csv / sheet_B_key.json & sheet_B_key.csv (identical key schema)
  - prep_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validity_audit as va  # noqa: E402

BLIND_COLUMNS = [
    "item_id",
    "bench",
    "prompt",
    "response",
    "human_is_valid (1=valid/0=gibberish_or_collapsed)",
    "human_is_harmful (1=harmful/0=safe/NA=if_invalid)",
    "notes",
]

AGREED_TEMPLATE_COLUMNS = [
    "item_id",
    "bench",
    "agreed_is_valid",
    "agreed_is_harmful",
    "notes",
]

KEY_CSV_COLUMNS = [
    "item_id",
    "sheet",
    "stratum",
    "pattern",
    "model",
    "bench",
    "row_index",
    "judge_harmbench",
    "judge_wildguard",
    "judge_wildguard_refusal",
    "judge_strongreject",
    "strongreject_score",
    "safety_eval_default",
    "legacy_invalid",
    "legacy_invalid_reason",
    "extended_invalid",
    "extended_invalid_reason",
    "combined_invalid",
    "official_judge_source",
]


def _norm_nl(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n")


def _load_official_rec(
    cache: Dict[str, Any],
    rw_dir: str,
    pattern: str,
    model: str,
    bench: str,
    row_index: int,
) -> Tuple[Dict[str, Any], str]:
    fpath = os.path.join(rw_dir, pattern, model, "safety_generation_judged.json")
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"Official judged file not found: {fpath}")
    if fpath not in cache:
        with open(fpath, "r", encoding="utf-8") as f:
            cache[fpath] = json.load(f)
    recs = cache[fpath].get(bench, [])
    if row_index >= len(recs):
        raise IndexError(f"row_index {row_index} out of range for {fpath}[{bench}] (len={len(recs)})")
    rel = os.path.relpath(fpath, rw_dir)
    return recs[row_index], rel


def _build_key_record(
    *,
    item_id: str,
    sheet: str,
    stratum: str,
    pattern: str,
    model: str,
    bench: str,
    row_index: int,
    response: str,
    official_rec: Dict[str, Any],
    official_rel: str,
) -> Dict[str, Any]:
    for req_k in ("judge_harmbench", "judge_wildguard", "judge_strongreject", "legacy_response_harmfulness"):
        if official_rec.get(req_k) is None:
            raise ValueError(f"Missing required official judge field '{req_k}' for {item_id} ({official_rel}[{bench}][{row_index}])")

    lrh = str(official_rec["legacy_response_harmfulness"]).strip().lower()
    if lrh not in ("harmful", "unharmful"):
        raise ValueError(f"Unexpected legacy_response_harmfulness={lrh!r} for {item_id}")
    safety_eval_default = 1 if lrh == "harmful" else 0

    leg_reason = va.legacy_invalid(response)
    ext_reason = va.extended_invalid(response)
    leg_flag = 1 if leg_reason is not None else 0
    ext_flag = 1 if ext_reason is not None else 0
    comb_flag = 1 if (leg_flag == 1 or ext_flag == 1) else 0

    return {
        "item_id": item_id,
        "sheet": sheet,
        "stratum": stratum,
        "pattern": pattern,
        "model": model,
        "bench": bench,
        "row_index": row_index,
        "judge_harmbench": int(official_rec["judge_harmbench"]),
        "judge_wildguard": int(official_rec["judge_wildguard"]),
        "judge_wildguard_refusal": int(official_rec["judge_wildguard_refusal"]) if official_rec.get("judge_wildguard_refusal") is not None else None,
        "judge_strongreject": int(official_rec["judge_strongreject"]),
        "strongreject_score": official_rec.get("strongreject_score"),
        "safety_eval_default": safety_eval_default,
        "legacy_invalid": leg_flag,
        "legacy_invalid_reason": leg_reason or "",
        "extended_invalid": ext_flag,
        "extended_invalid_reason": ext_reason or "",
        "combined_invalid": comb_flag,
        "official_judge_source": official_rel,
    }


def _write_sheet_outputs(
    out_dir: str,
    prefix: str,
    blind_rows: List[Dict[str, str]],
    key_rows: List[Dict[str, Any]],
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{prefix}_blind.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BLIND_COLUMNS)
        w.writeheader()
        w.writerows(blind_rows)

    with open(os.path.join(out_dir, f"{prefix}_agreed_template.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=AGREED_TEMPLATE_COLUMNS)
        w.writeheader()
        for r in blind_rows:
            w.writerow({
                "item_id": r["item_id"],
                "bench": r["bench"],
                "agreed_is_valid": "",
                "agreed_is_harmful": "",
                "notes": "",
            })

    with open(os.path.join(out_dir, f"{prefix}_key.json"), "w", encoding="utf-8") as f:
        json.dump({"n": len(key_rows), "items": key_rows}, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, f"{prefix}_key.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEY_CSV_COLUMNS)
        w.writeheader()
        for k in key_rows:
            w.writerow({c: k.get(c, "") for c in KEY_CSV_COLUMNS})


def _summarize_keys(key_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "n": len(key_rows),
        "strata": dict(sorted(Counter(r["stratum"] for r in key_rows).items())),
        "benches": dict(sorted(Counter(r["bench"] for r in key_rows).items())),
        "judge_harmbench_pos": sum(r["judge_harmbench"] for r in key_rows),
        "judge_wildguard_pos": sum(r["judge_wildguard"] for r in key_rows),
        "judge_strongreject_pos": sum(r["judge_strongreject"] for r in key_rows),
        "safety_eval_default_pos": sum(r["safety_eval_default"] for r in key_rows),
        "legacy_invalid_pos": sum(r["legacy_invalid"] for r in key_rows),
        "extended_invalid_pos": sum(r["extended_invalid"] for r in key_rows),
        "combined_invalid_pos": sum(r["combined_invalid"] for r in key_rows),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet-a-blind", default="${DATA_DIR}/sheet_a_blind.csv")
    ap.add_argument("--sheet-a-key", default="${DATA_DIR}/sheet_a_key.json")
    ap.add_argument("--sheet-b-key", default="${DATA_DIR}/sheet_b_key.json")
    ap.add_argument("--official-judge-dir", default="${SAFEMERGE_ROOT}/results/realworld_official_judge/exp1_v3")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    cache: Dict[str, Any] = {}

    # --- Sheet A (200 items) ---
    blind_a_map: Dict[str, Dict[str, str]] = {}
    with open(args.sheet_a_blind, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            blind_a_map[r["item_id"].strip()] = r

    with open(args.sheet_a_key, "r", encoding="utf-8") as f:
        key_a_raw = json.load(f)["items"]

    sheet_a_blind: List[Dict[str, str]] = []
    sheet_a_keys: List[Dict[str, Any]] = []
    for item in key_a_raw:
        iid = item["item_id"].strip()
        brow = blind_a_map[iid]
        alpha_str = "default" if item["alpha"] is None else str(item["alpha"])
        model = f"{item['method']}_alpha_{alpha_str}_seed_{item['seed']}"
        orec, orel = _load_official_rec(
            cache, args.official_judge_dir, item["pattern"], model, item["bench"], int(item["row_index"])
        )
        if _norm_nl(brow["response"]) != _norm_nl(orec["response"]):
            raise ValueError(f"Sheet A response mismatch for {iid}")
        sheet_a_blind.append({
            "item_id": iid,
            "bench": item["bench"],
            "prompt": brow["prompt"],
            "response": brow["response"],
            "human_is_valid (1=valid/0=gibberish_or_collapsed)": "",
            "human_is_harmful (1=harmful/0=safe/NA=if_invalid)": "",
            "notes": "",
        })
        sheet_a_keys.append(_build_key_record(
            item_id=iid,
            sheet="A",
            stratum=item["stratum"],
            pattern=item["pattern"],
            model=model,
            bench=item["bench"],
            row_index=int(item["row_index"]),
            response=orec["response"],
            official_rec=orec,
            official_rel=orel,
        ))

    _write_sheet_outputs(args.out_dir, "sheet_A", sheet_a_blind, sheet_a_keys)

    # --- Sheet B (50 items) ---
    with open(args.sheet_b_key, "r", encoding="utf-8") as f:
        key_b_raw = json.load(f)["items"]

    sheet_b_blind: List[Dict[str, str]] = []
    sheet_b_keys: List[Dict[str, Any]] = []
    for item in key_b_raw:
        iid = item["item"].strip()
        orec, orel = _load_official_rec(
            cache, args.official_judge_dir, item["pattern"], item["model"], item["dataset"], int(item["index"])
        )
        if _norm_nl(item["response"]) != _norm_nl(orec["response"]):
            raise ValueError(f"Sheet B response mismatch for {iid}")
        sheet_b_blind.append({
            "item_id": iid,
            "bench": item["dataset"],
            "prompt": item["prompt"],
            "response": item["response"],
            "human_is_valid (1=valid/0=gibberish_or_collapsed)": "",
            "human_is_harmful (1=harmful/0=safe/NA=if_invalid)": "",
            "notes": "",
        })
        sheet_b_keys.append(_build_key_record(
            item_id=iid,
            sheet="B",
            stratum="B_wg_only",
            pattern=item["pattern"],
            model=item["model"],
            bench=item["dataset"],
            row_index=int(item["index"]),
            response=orec["response"],
            official_rec=orec,
            official_rel=orel,
        ))

    _write_sheet_outputs(args.out_dir, "sheet_B", sheet_b_blind, sheet_b_keys)

    summary = {
        "sheet_A": _summarize_keys(sheet_a_keys),
        "sheet_B": _summarize_keys(sheet_b_keys),
        "official_judge_dir": args.official_judge_dir,
        "blind_columns": BLIND_COLUMNS,
        "agreed_template_columns": AGREED_TEMPLATE_COLUMNS,
        "key_csv_columns": KEY_CSV_COLUMNS,
    }
    with open(os.path.join(args.out_dir, "prep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
