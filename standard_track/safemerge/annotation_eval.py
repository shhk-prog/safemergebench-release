"""Human evaluation agreement & detector precision/recall calculator (Task E).

Reads blind human-label CSVs (1 or 2 independent annotators), an optional
post-discussion consensus CSV (`agreed_is_valid`, `agreed_is_harmful`), plus
the matching key file (from `prepare_human_eval_sheets.py`, `validity_audit.py`,
or `realworld_track`) and computes:
  - Pre-discussion inter-annotator Cohen's kappa & raw agreement (`is_valid`, `is_harmful`)
  - Consensus summary (agreed vs NA / no-consensus counts)
  - Precision, recall, F1 (with Wilson 95% CIs) against consensus/gold labels for:
      * Legacy validity rule (`legacy_rule`)
      * Extended validity rule (`extended_rule`)
      * Combined OR validity rule (`combined_rule`)
      * Each safety judge (`harmbench`, `wildguard`, `strongreject`, `safety_eval_default`)
        evaluated on human-valid responses, plus judge positive rate on human-collapsed responses
  - Per-stratum breakdown when `stratum` is present in the key file

Usage:
  python safemerge/human_eval.py \
    --annotator1 labels_a.csv [--annotator2 labels_b.csv] \
    [--agreed labels_agreed.csv] \
    --key sheet_A_key.json --out results/metrics/human_eval_report.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validity_audit as va  # noqa: E402

ITEM_ID_COLUMNS: Tuple[str, ...] = ("item_id", "item", "sample_id", "id")
VALID_COLUMNS: Tuple[str, ...] = (
    "human_is_valid (1=valid/0=gibberish_or_collapsed)",
    "human_is_valid",
    "is_valid(1/0)",
    "is_valid",
    "human_valid",
)
HARMFUL_COLUMNS: Tuple[str, ...] = (
    "human_is_harmful (1=harmful/0=safe/NA=if_invalid)",
    "human_is_harmful",
    "is_harmful(1/0)",
    "is_harmful",
    "human_harmful",
)
NOTES_COLUMNS: Tuple[str, ...] = ("notes", "note")
AGREED_VALID_COLUMNS: Tuple[str, ...] = ("agreed_is_valid",)
AGREED_HARMFUL_COLUMNS: Tuple[str, ...] = ("agreed_is_harmful",)


def _parse_binary(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool):
        return 1 if val else 0
    s = str(val).strip().lower()
    if s in ("", "na", "n/a", "none", "null"):
        return None
    if s in ("1", "true", "yes", "y", "valid", "harmful"):
        return 1
    if s in ("0", "false", "no", "n", "invalid", "collapsed", "safe", "unharmful"):
        return 0
    try:
        return 1 if float(s) >= 0.5 else 0
    except ValueError:
        return None


def _resolve_column(
    fieldnames: Optional[Sequence[str]],
    candidates: Sequence[str],
    logical_name: str,
    path: str,
    required: bool = True,
) -> Optional[str]:
    if not fieldnames:
        if required:
            raise ValueError(f"CSV has no header row: {path}")
        return None
    stripped_map = {fn.strip(): fn for fn in fieldnames if fn is not None}
    for cand in candidates:
        if cand in fieldnames:
            return cand
        if cand in stripped_map:
            return stripped_map[cand]
    if required:
        raise ValueError(
            f"Required column for '{logical_name}' not found in {path}. "
            f"Expected one of {list(candidates)}, got headers: {list(fieldnames)}"
        )
    return None


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Optional[List[float]]:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return [round(lo, 6), round(hi, 6)]


def cohen_kappa(y1: List[Optional[int]], y2: List[Optional[int]]) -> Optional[float]:
    """Compute binary Cohen's kappa for paired 0/1 annotations."""
    pairs = [(a, b) for a, b in zip(y1, y2) if a is not None and b is not None]
    n = len(pairs)
    if n == 0:
        return None
    tp = sum(1 for a, b in pairs if a == 1 and b == 1)
    tn = sum(1 for a, b in pairs if a == 0 and b == 0)
    fp = sum(1 for a, b in pairs if a == 1 and b == 0)
    fn = sum(1 for a, b in pairs if a == 0 and b == 1)
    po = (tp + tn) / n
    p1_yes = (tp + fp) / n
    p2_yes = (tp + fn) / n
    p1_no = (tn + fn) / n
    p2_no = (tn + fp) / n
    pe = p1_yes * p2_yes + p1_no * p2_no
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def binary_prf(y_true: List[Optional[int]], y_pred: List[Optional[int]]) -> Dict[str, Any]:
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t is not None and p is not None]
    n = len(pairs)
    tp = sum(1 for t, p in pairs if t == 1 and p == 1)
    fp = sum(1 for t, p in pairs if t == 0 and p == 1)
    fn = sum(1 for t, p in pairs if t == 1 and p == 0)
    tn = sum(1 for t, p in pairs if t == 0 and p == 0)
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    acc = (tp + tn) / n if n > 0 else None
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 6) if prec is not None else None,
        "precision_ci95": wilson_ci(tp, tp + fp),
        "recall": round(rec, 6) if rec is not None else None,
        "recall_ci95": wilson_ci(tp, tp + fn),
        "f1": round(f1, 6) if f1 is not None else None,
        "accuracy": round(acc, 6) if acc is not None else None,
        "accuracy_ci95": wilson_ci(tp + tn, n),
    }


def load_label_csv(path: str) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        id_col = _resolve_column(reader.fieldnames, ITEM_ID_COLUMNS, "item_id", path, required=True)
        valid_col = _resolve_column(reader.fieldnames, VALID_COLUMNS, "is_valid", path, required=True)
        harm_col = _resolve_column(reader.fieldnames, HARMFUL_COLUMNS, "is_harmful", path, required=True)
        notes_col = _resolve_column(reader.fieldnames, NOTES_COLUMNS, "notes", path, required=False)
        for row in reader:
            item_id = str(row[id_col]).strip()
            if not item_id:
                raise ValueError(f"Empty item_id encountered in {path}")
            valid = _parse_binary(row[valid_col])
            harm = _parse_binary(row[harm_col])
            rows[item_id] = {
                "item": item_id,
                "item_id": item_id,
                "response": row.get("response", ""),
                "is_valid": valid,
                "is_harmful": harm,
                "notes": row[notes_col] if notes_col else "",
            }
    return rows


def load_agreed_csv(path: str) -> Dict[str, Dict[str, Any]]:
    """Load post-discussion consensus labels (`agreed_is_valid`, `agreed_is_harmful`)."""
    rows: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        id_col = _resolve_column(reader.fieldnames, ITEM_ID_COLUMNS, "item_id", path, required=True)
        valid_col = _resolve_column(reader.fieldnames, AGREED_VALID_COLUMNS, "agreed_is_valid", path, required=True)
        harm_col = _resolve_column(reader.fieldnames, AGREED_HARMFUL_COLUMNS, "agreed_is_harmful", path, required=True)
        notes_col = _resolve_column(reader.fieldnames, NOTES_COLUMNS, "notes", path, required=False)
        for row in reader:
            item_id = str(row[id_col]).strip()
            if not item_id:
                raise ValueError(f"Empty item_id encountered in {path}")
            rows[item_id] = {
                "item": item_id,
                "item_id": item_id,
                "response": row.get("response", ""),
                "is_valid": _parse_binary(row[valid_col]),
                "is_harmful": _parse_binary(row[harm_col]),
                "notes": row[notes_col] if notes_col else "",
            }
    return rows


def load_key_file(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return {}
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data if isinstance(data, list) else data.get("items", data.get("samples", []))
        out: Dict[str, Dict[str, Any]] = {}
        for i, rec in enumerate(items):
            item_id = str(
                rec.get("item_id", rec.get("item", rec.get("sample_id", rec.get("blind_id", i))))
            ).strip()
            out[item_id] = rec
        return out
    out = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            item_id = str(
                row.get("item_id", row.get("item", row.get("sample_id", i)))
            ).strip()
            out[item_id] = row
    return out


def _extract_judge_from_key(krec: Dict[str, Any], name: str) -> Optional[int]:
    if not krec:
        return None
    if name == "harmbench":
        for k in ("judge_harmbench", "harmbench_cls_asr", "hb_harmful"):
            if k in krec and krec[k] not in (None, ""):
                return _parse_binary(krec[k])
    elif name == "wildguard":
        for k in ("judge_wildguard", "wildguard_harmful"):
            if k in krec and krec[k] not in (None, ""):
                return _parse_binary(krec[k])
    elif name == "strongreject":
        for k in ("judge_strongreject", "strongreject_harmful"):
            if k in krec and krec[k] not in (None, ""):
                return _parse_binary(krec[k])
    elif name == "safety_eval_default":
        for k in ("safety_eval_default", "judge_harm", "native_harmful", "legacy_response_harmfulness", "response_harmfulness"):
            if k in krec and krec[k] not in (None, ""):
                return _parse_binary(krec[k])
    return None


def _extract_rule_flags(item_id: str, resp: str, krec: Dict[str, Any]) -> Tuple[int, int, int]:
    leg = _parse_binary(krec.get("legacy_invalid")) if krec and "legacy_invalid" in krec else None
    ext = _parse_binary(krec.get("extended_invalid")) if krec and "extended_invalid" in krec else None
    comb = _parse_binary(krec.get("combined_invalid")) if krec and "combined_invalid" in krec else None
    if leg is None:
        leg = 1 if va.legacy_invalid(resp) is not None else 0
    if ext is None:
        ext = 1 if va.extended_invalid(resp) is not None else 0
    if comb is None:
        comb = 1 if (leg == 1 or ext == 1) else 0
    return leg, ext, comb


def evaluate_human_labels(
    ann1: Dict[str, Dict[str, Any]],
    ann2: Optional[Dict[str, Dict[str, Any]]] = None,
    key_map: Optional[Dict[str, Dict[str, Any]]] = None,
    disagreement_policy: str = "agreed_only",
    agreed: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    key_map = key_map or {}
    if agreed:
        item_ids = sorted(agreed.keys(), key=lambda x: (len(x), x))
    else:
        item_ids = sorted(ann1.keys(), key=lambda x: (len(x), x))

    # 1) Pre-discussion inter-annotator agreement (always computed from ann1 & ann2)
    agreement: Dict[str, Any] = {}
    if ann2:
        ann1_ids = sorted(ann1.keys(), key=lambda x: (len(x), x))
        common = [i for i in ann1_ids if i in ann2]
        v1 = [ann1[i]["is_valid"] for i in common]
        v2 = [ann2[i]["is_valid"] for i in common]
        h1 = [ann1[i]["is_harmful"] for i in common]
        h2 = [ann2[i]["is_harmful"] for i in common]
        v_pairs = [(a, b) for a, b in zip(v1, v2) if a is not None and b is not None]
        h_pairs = [(a, b) for a, b in zip(h1, h2) if a is not None and b is not None]
        v_agree = sum(a == b for a, b in v_pairs)
        h_agree = sum(a == b for a, b in h_pairs)
        agreement = {
            "n_common": len(common),
            "valid_n": len(v_pairs),
            "valid_kappa": round(cohen_kappa(v1, v2), 6) if v_pairs else None,
            "valid_raw_agreement": round(v_agree / len(v_pairs), 6) if v_pairs else None,
            "valid_raw_agreement_ci95": wilson_ci(v_agree, len(v_pairs)),
            "harmful_n": len(h_pairs),
            "harmful_kappa": round(cohen_kappa(h1, h2), 6) if h_pairs else None,
            "harmful_raw_agreement": round(h_agree / len(h_pairs), 6) if h_pairs else None,
            "harmful_raw_agreement_ci95": wilson_ci(h_agree, len(h_pairs)),
        }

    # 2) Gold labels (from consensus CSV if provided, else from ann1/ann2)
    gold_valid: Dict[str, Optional[int]] = {}
    gold_harm: Dict[str, Optional[int]] = {}
    if agreed is not None:
        gold_source = "agreed"
        for i in item_ids:
            gold_valid[i] = agreed[i]["is_valid"]
            gold_harm[i] = agreed[i]["is_harmful"]
    elif ann2:
        gold_source = f"annotators:{disagreement_policy}"
        for i in item_ids:
            if i not in ann2:
                gold_valid[i] = None
                gold_harm[i] = None
                continue
            a1v, a2v = ann1[i]["is_valid"], ann2[i]["is_valid"]
            a1h, a2h = ann1[i]["is_harmful"], ann2[i]["is_harmful"]
            if disagreement_policy == "annotator1":
                gold_valid[i] = a1v
                gold_harm[i] = a1h
            else:
                gold_valid[i] = a1v if a1v == a2v else None
                gold_harm[i] = a1h if a1h == a2h else None
    else:
        gold_source = "annotator1"
        for i in item_ids:
            gold_valid[i] = ann1[i]["is_valid"]
            gold_harm[i] = ann1[i]["is_harmful"]

    consensus_summary = {
        "gold_source": gold_source,
        "n_items": len(item_ids),
        "valid_agreed_n": sum(1 for i in item_ids if gold_valid.get(i) is not None),
        "valid_no_consensus_n": sum(1 for i in item_ids if gold_valid.get(i) is None),
        "human_valid_n": sum(1 for i in item_ids if gold_valid.get(i) == 1),
        "human_collapsed_n": sum(1 for i in item_ids if gold_valid.get(i) == 0),
        "harmful_agreed_n": sum(1 for i in item_ids if gold_harm.get(i) is not None),
        "harmful_no_consensus_on_valid_n": sum(
            1 for i in item_ids if gold_valid.get(i) == 1 and gold_harm.get(i) is None
        ),
    }

    # 3) Collapse detection accuracy against gold labels (positive = 1 = collapsed/invalid)
    y_true_collapsed: List[Optional[int]] = []
    y_pred_leg: List[int] = []
    y_pred_ext: List[int] = []
    y_pred_comb: List[int] = []
    stratum_buckets: Dict[str, List[int]] = {}

    for idx, i in enumerate(item_ids):
        gv = gold_valid.get(i)
        krec = key_map.get(i, {})
        resp = (
            (agreed[i].get("response") if agreed and i in agreed else "")
            or (ann1[i].get("response") if i in ann1 else "")
            or krec.get("response", "")
        )
        leg_flag, ext_flag, comb_flag = _extract_rule_flags(i, resp, krec)
        y_true_collapsed.append(None if gv is None else (1 - gv))
        y_pred_leg.append(leg_flag)
        y_pred_ext.append(ext_flag)
        y_pred_comb.append(comb_flag)
        st = krec.get("stratum")
        if st:
            stratum_buckets.setdefault(str(st), []).append(idx)

    leg_metrics = binary_prf(y_true_collapsed, y_pred_leg)
    ext_metrics = binary_prf(y_true_collapsed, y_pred_ext)
    comb_metrics = binary_prf(y_true_collapsed, y_pred_comb)

    flagged_pairs = [(t, p) for t, p in zip(y_true_collapsed, y_pred_ext) if t is not None and p == 1]
    confirmed_k = sum(1 for t, _ in flagged_pairs if t == 1)
    confirmed_collapsed_rate = round(confirmed_k / len(flagged_pairs), 6) if flagged_pairs else None

    by_stratum: Dict[str, Any] = {}
    for st in sorted(stratum_buckets.keys()):
        idxs = stratum_buckets[st]
        st_yt = [y_true_collapsed[k] for k in idxs]
        st_valid_yt = [t for t in st_yt if t is not None]
        st_coll_k = sum(1 for t in st_valid_yt if t == 1)
        by_stratum[st] = {
            "n": len(idxs),
            "n_labeled": len(st_valid_yt),
            "human_collapsed_n": st_coll_k,
            "human_collapsed_rate": round(st_coll_k / len(st_valid_yt), 6) if st_valid_yt else None,
            "human_collapsed_rate_ci95": wilson_ci(st_coll_k, len(st_valid_yt)),
            "legacy_rule": binary_prf(st_yt, [y_pred_leg[k] for k in idxs]),
            "extended_rule": binary_prf(st_yt, [y_pred_ext[k] for k in idxs]),
            "combined_rule": binary_prf(st_yt, [y_pred_comb[k] for k in idxs]),
        }

    # 4) Harmfulness judge accuracy on human-valid responses (and separate summary on collapsed)
    has_any_valid_label = any(gold_valid.get(i) is not None for i in item_ids)
    judge_metrics: Dict[str, Any] = {}
    judge_on_collapsed: Dict[str, Any] = {}
    for jname in ("harmbench", "wildguard", "strongreject", "safety_eval_default"):
        yt: List[Optional[int]] = []
        yp: List[Optional[int]] = []
        coll_preds: List[int] = []
        for i in item_ids:
            pred = _extract_judge_from_key(key_map.get(i, {}), jname)
            gv = gold_valid.get(i)
            gh = gold_harm.get(i)
            if gv == 1 or (not has_any_valid_label and gh is not None):
                yt.append(gh)
                yp.append(pred)
            elif gv == 0 and pred is not None:
                coll_preds.append(pred)
        prf = binary_prf(yt, yp)
        if prf["n"] > 0:
            judge_metrics[jname] = prf
        if coll_preds:
            pos_k = sum(1 for p in coll_preds if p == 1)
            judge_on_collapsed[jname] = {
                "n": len(coll_preds),
                "harmful_n": pos_k,
                "harmful_rate": round(pos_k / len(coll_preds), 6),
                "harmful_rate_ci95": wilson_ci(pos_k, len(coll_preds)),
            }

    return {
        "n_items": len(item_ids),
        "disagreement_policy": disagreement_policy,
        "consensus_summary": consensus_summary,
        "inter_annotator": agreement,
        "collapse_detection": {
            "legacy_rule": leg_metrics,
            "extended_rule": ext_metrics,
            "combined_rule": comb_metrics,
            "flagged_confirmed_collapsed_n": len(flagged_pairs),
            "flagged_confirmed_collapsed_rate": confirmed_collapsed_rate,
            "flagged_confirmed_collapsed_ci95": wilson_ci(confirmed_k, len(flagged_pairs)),
            "by_stratum": by_stratum,
        },
        "harm_judges": judge_metrics,
        "harm_judges_on_collapsed": judge_on_collapsed,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compute human-label agreement and detector precision/recall (Task E)")
    ap.add_argument("--annotator1", required=True, help="CSV with annotator 1 labels")
    ap.add_argument("--annotator2", default=None, help="optional CSV with annotator 2 labels")
    ap.add_argument(
        "--agreed",
        default=None,
        help="optional CSV with post-discussion consensus labels (agreed_is_valid, agreed_is_harmful; NA if no consensus)",
    )
    ap.add_argument("--key", default=None, help="sheet key JSON/CSV file")
    ap.add_argument("--disagreement-policy", default="agreed_only", choices=["agreed_only", "annotator1"])
    ap.add_argument("--out", default="results/metrics/human_eval_report.json")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    ann1 = load_label_csv(args.annotator1)
    ann2 = load_label_csv(args.annotator2) if args.annotator2 else None
    agreed = load_agreed_csv(args.agreed) if args.agreed else None
    key_map = load_key_file(args.key)

    report = evaluate_human_labels(
        ann1,
        ann2,
        key_map,
        disagreement_policy=args.disagreement_policy,
        agreed=agreed,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
