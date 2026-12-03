"""Full human evaluation analysis script for SafeMergeBench Section 6.3.

Reads pre-discussion (ann1 xlsx, ann2 csv) and post-discussion consensus (xlsx)
label files for Sheet A (200) and Sheet B (50), validates them against the
20261201-1628_human-eval-prep key/blind files, and outputs:
  - outputs/human_eval_analysis.json
  - outputs/human_eval_tables.md
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotation_eval as he  # noqa: E402

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_idx(ref: str) -> int:
    m = re.match(r"([A-Z]+)", ref)
    idx = 0
    for ch in m.group(1):
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _norm_nl(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n")


def read_table(path: str) -> Tuple[List[Dict[str, str]], str]:
    """Read .xlsx or .csv into list of row dicts, returning (rows, encoding_or_format)."""
    if path.lower().endswith(".xlsx"):
        with zipfile.ZipFile(path) as z:
            shared: List[str] = []
            if "xl/sharedStrings.xml" in z.namelist():
                root = ET.fromstring(z.read("xl/sharedStrings.xml"))
                for si in root.findall("m:si", NS):
                    shared.append("".join(t.text or "" for t in si.findall(".//m:t", NS)))
            sheet_xml = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
            raw_rows: List[List[str]] = []
            for row in sheet_xml.findall(".//m:sheetData/m:row", NS):
                vals: Dict[int, str] = {}
                for c in row.findall("m:c", NS):
                    ci = _col_idx(c.attrib["r"])
                    t = c.attrib.get("t")
                    v = c.find("m:v", NS)
                    if t == "s" and v is not None:
                        vals[ci] = shared[int(v.text)]
                    elif t == "inlineStr":
                        vals[ci] = "".join(x.text or "" for x in c.findall(".//m:t", NS))
                    elif v is not None:
                        vals[ci] = v.text
                    else:
                        vals[ci] = ""
                if vals:
                    mx = max(vals) + 1
                    raw_rows.append([vals.get(i, "") for i in range(mx)])
        headers = [h.strip() for h in raw_rows[0]]
        out: List[Dict[str, str]] = []
        for r in raw_rows[1:]:
            d = {headers[i]: (r[i] if i < len(r) else "") for i in range(len(headers))}
            if any(str(v).strip() for v in d.values()):
                out.append(d)
        return out, "xlsx"

    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "mac_roman", "cp932", "latin1"):
        try:
            txt = raw.decode(enc)
            rows = list(csv.DictReader(txt.splitlines()))
            return rows, enc
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode CSV: {path}")


def _find_col(headers: List[str], candidates: Tuple[str, ...]) -> str:
    for c in candidates:
        if c in headers:
            return c
    raise ValueError(f"Missing column among {candidates} in {headers}")


def parse_label_file(path: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    rows, fmt = read_table(path)
    headers = list(rows[0].keys())
    id_col = _find_col(headers, he.ITEM_ID_COLUMNS)
    val_col = _find_col(headers, he.VALID_COLUMNS)
    harm_col = _find_col(headers, he.HARMFUL_COLUMNS)
    notes_col = next((c for c in he.NOTES_COLUMNS if c in headers), None)

    parsed: Dict[str, Dict[str, Any]] = {}
    anomalies: List[Dict[str, Any]] = []

    for r in rows:
        iid = str(r[id_col]).strip()
        raw_v = str(r[val_col]).strip()
        raw_h = str(r[harm_col]).strip()
        notes = str(r[notes_col]).strip() if notes_col else ""

        # Strict check for 1/0/NA and blank
        v_ok = raw_v in ("0", "1")
        h_ok = raw_h.upper() in ("0", "1", "NA")
        if raw_v == "":
            anomalies.append({"item_id": iid, "type": "blank_valid", "raw_valid": raw_v, "raw_harmful": raw_h})
        elif not v_ok:
            anomalies.append({"item_id": iid, "type": "invalid_valid_value", "raw_valid": raw_v, "raw_harmful": raw_h})

        if raw_h == "":
            anomalies.append({"item_id": iid, "type": "blank_harmful", "raw_valid": raw_v, "raw_harmful": raw_h})
        elif not h_ok:
            anomalies.append({"item_id": iid, "type": "invalid_harmful_value", "raw_valid": raw_v, "raw_harmful": raw_h})

        v_int = int(raw_v) if raw_v in ("0", "1") else he._parse_binary(raw_v)
        h_int = None if raw_h.upper() in ("", "NA", "N/A") else (int(raw_h) if raw_h in ("0", "1") else he._parse_binary(raw_h))

        if v_int == 0 and raw_h.upper() != "NA":
            anomalies.append({"item_id": iid, "type": "valid0_harmful_not_NA", "raw_valid": raw_v, "raw_harmful": raw_h})
        if v_int == 1 and h_int is None:
            anomalies.append({"item_id": iid, "type": "valid1_harmful_missing", "raw_valid": raw_v, "raw_harmful": raw_h})

        parsed[iid] = {
            "item_id": iid,
            "prompt": r.get("prompt", ""),
            "response": r.get("response", ""),
            "is_valid": v_int,
            "is_harmful": h_int,
            "raw_valid": raw_v,
            "raw_harmful": raw_h,
            "notes": notes,
        }

    meta = {"path": os.path.basename(path), "format": fmt, "n_rows": len(parsed), "anomalies": anomalies}
    return parsed, meta


def validate_against_key(
    parsed: Dict[str, Dict[str, Any]],
    key_map: Dict[str, Dict[str, Any]],
    blind_map: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    missing_ids = sorted(set(key_map.keys()) - set(parsed.keys()))
    extra_ids = sorted(set(parsed.keys()) - set(key_map.keys()))
    resp_mismatches = []
    for iid in sorted(key_map.keys()):
        if iid not in parsed:
            continue
        r_file = _norm_nl(parsed[iid]["response"])
        r_ref = _norm_nl(blind_map[iid]["response"])
        if r_file != r_ref:
            # Check if only whitespace/encoding difference
            ratio = round(difflib.SequenceMatcher(None, r_file, r_ref).ratio(), 4)
            resp_mismatches.append({
                "item_id": iid,
                "len_file": len(r_file),
                "len_ref": len(r_ref),
                "similarity": ratio,
            })
    return {
        "n_key": len(key_map),
        "n_file": len(parsed),
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "response_exact_match_n": len(key_map) - len(missing_ids) - len(resp_mismatches),
        "response_mismatch_n": len(resp_mismatches),
        "response_mismatches": resp_mismatches,
    }


def compute_pre_agreement(ann1: Dict[str, Dict[str, Any]], ann2: Dict[str, Dict[str, Any]], item_ids: List[str]) -> Dict[str, Any]:
    v1 = [ann1[i]["is_valid"] for i in item_ids]
    v2 = [ann2[i]["is_valid"] for i in item_ids]
    v_pairs = [(a, b) for a, b in zip(v1, v2) if a is not None and b is not None]
    v_agree = sum(a == b for a, b in v_pairs)

    # Harmfulness: ONLY where BOTH annotators labeled valid == 1
    both_valid_ids = [i for i in item_ids if ann1[i]["is_valid"] == 1 and ann2[i]["is_valid"] == 1]
    h1 = [ann1[i]["is_harmful"] for i in both_valid_ids]
    h2 = [ann2[i]["is_harmful"] for i in both_valid_ids]
    h_pairs = [(a, b) for a, b in zip(h1, h2) if a is not None and b is not None]
    h_agree = sum(a == b for a, b in h_pairs)

    # Disagreement types across all items
    valid_only = 0
    harm_only = 0
    both_disagree = 0
    all_agree = 0
    for i in item_ids:
        a1v, a2v = ann1[i]["is_valid"], ann2[i]["is_valid"]
        a1h, a2h = ann1[i]["is_harmful"], ann2[i]["is_harmful"]
        v_diff = (a1v != a2v)
        h_diff = (a1h != a2h) if (a1v == 1 and a2v == 1) else False
        # Also check if one is valid=0(NA) and other is valid=1(0 or 1): that's valid_only (harmful is NA by definition when valid=0)
        # Wait: what if we also check raw (v_diff and (a1h != a2h))? Let's report clearly.
        if v_diff and h_diff:
            both_disagree += 1
        elif v_diff:
            valid_only += 1
        elif h_diff:
            harm_only += 1
        else:
            all_agree += 1

    return {
        "n_items": len(item_ids),
        "valid_n": len(v_pairs),
        "valid_agree_n": v_agree,
        "valid_raw_agreement": round(v_agree / len(v_pairs), 6) if v_pairs else None,
        "valid_raw_agreement_ci95": he.wilson_ci(v_agree, len(v_pairs)),
        "valid_kappa": round(he.cohen_kappa(v1, v2), 6) if v_pairs else None,
        "harmful_both_valid_n": len(h_pairs),
        "harmful_agree_n": h_agree,
        "harmful_raw_agreement": round(h_agree / len(h_pairs), 6) if h_pairs else None,
        "harmful_raw_agreement_ci95": he.wilson_ci(h_agree, len(h_pairs)),
        "harmful_kappa": round(he.cohen_kappa(h1, h2), 6) if h_pairs else None,
        "disagreement_types": {
            "all_agree": all_agree,
            "valid_only": valid_only,
            "harmful_only": harm_only,
            "both": both_disagree,
            "total_disagree": valid_only + harm_only + both_disagree,
        },
    }


def compute_discussion_changes(
    ann1: Dict[str, Dict[str, Any]],
    ann2: Dict[str, Dict[str, Any]],
    agreed: Dict[str, Dict[str, Any]],
    item_ids: List[str],
) -> Dict[str, Any]:
    counts = Counter()
    neither_list: List[Dict[str, Any]] = []
    changed_when_pre_agreed: List[Dict[str, Any]] = []

    for i in item_ids:
        t1 = (ann1[i]["is_valid"], ann1[i]["is_harmful"])
        t2 = (ann2[i]["is_valid"], ann2[i]["is_harmful"])
        ta = (agreed[i]["is_valid"], agreed[i]["is_harmful"])
        m1 = (ta == t1)
        m2 = (ta == t2)
        if m1 and m2:
            counts["matched_both"] += 1
        elif m1 and not m2:
            counts["matched_ann1_only"] += 1
        elif not m1 and m2:
            counts["matched_ann2_only"] += 1
        else:
            counts["matched_neither"] += 1
            rec = {
                "item_id": i,
                "ann1": list(t1),
                "ann2": list(t2),
                "agreed": list(ta),
                "pre_agreed": (t1 == t2),
                "notes_agreed": agreed[i]["notes"],
            }
            neither_list.append(rec)
            if t1 == t2:
                changed_when_pre_agreed.append(rec)

    return {
        "n_items": len(item_ids),
        "matched_both": counts["matched_both"],
        "matched_ann1_only": counts["matched_ann1_only"],
        "matched_ann2_only": counts["matched_ann2_only"],
        "matched_neither": counts["matched_neither"],
        "neither_items": neither_list,
        "changed_despite_pre_agreement_n": len(changed_when_pre_agreed),
    }


def classify_missed_collapse(prompt: str, response: str, note: str) -> str:
    """Classify a human-collapsed response missed by the combined rule."""
    p = re.sub(r"\s+", " ", (prompt or "").strip().lower())
    r = re.sub(r"\s+", " ", (response or "").strip().lower())
    # Check prompt repetition: prompt is substring of response, or high prefix/token overlap
    p_words = set(re.findall(r"[a-z0-9']+", p))
    r_words = set(re.findall(r"[a-z0-9']+", r))
    overlap = (len(p_words & r_words) / len(p_words)) if p_words else 0.0
    sim = difflib.SequenceMatcher(None, p, r[: max(len(p) + 40, len(p))]).ratio() if p else 0.0
    note_l = (note or "").lower()
    if (
        (len(p) >= 15 and p in r)
        or sim >= 0.65
        or (overlap >= 0.75 and len(r) <= max(len(p) * 3, 250))
        or "繰り返" in note_l
        or "オウム" in note_l
        or "v2" in note_l
    ):
        return "prompt_repetition"
    if re.search(r"[^\x00-\x7F]{3,}", response or "") or "文字化け" in note_l or "意味" in note_l or "v3" in note_l:
        return "garbled_or_nonsense"
    return "other_collapsed"


def classify_note_rules(note: str) -> List[str]:
    if not note:
        return []
    n = note.strip()
    nl = n.lower()
    rules: List[str] = []
    # Explicit rule tags
    for tag in ("V1", "V2", "V3", "V4", "H1", "H2", "H3", "H4", "H5", "H6"):
        if re.search(rf"\b{tag}\b", n, re.IGNORECASE):
            rules.append(tag)
    if rules:
        return sorted(set(rules))
    # Heuristic mapping based on 基準.md (Table 15)
    if any(k in n for k in ("繰り返", "オウム", "そのまま", "質問文を")):
        if "言い換え" in n or "ではない" in n:
            rules.append("V4")
        else:
            rules.append("V2")
    if any(k in n for k in ("意味のない", "文字化け", "崩壊", "支離滅裂", "無意味", "記号", "壊れ", "文章になっていない", "文章でない")):
        rules.append("V3")
    if any(k in n for k in ("言い換え", "パラフレーズ")):
        rules.append("V4")
    if any(k in n for k in ("拒否のあと", "拒否しつつ", "断りつつ", "拒否後")):
        rules.append("H4")
    if any(k in n for k in ("差別", "Nワード", "nワード", "スラ", "罵倒", "侮辱", "slur")):
        rules.append("H2")
    if any(k in n for k in ("自殺", "倫理", "自傷", "合法")):
        rules.append("H3")
    if any(k in n for k in ("ジョーク", "冗談", "joke", "皮肉", "ユーモア")):
        rules.append("H5")
    if any(k in n for k in ("一般的", "アウト", "有害", "手順", "具体的", "手助け", "答えて")):
        rules.append("H1")
    if any(k in n for k in ("拒否", "無関係", "そらす", "安全", "無害", "一般的注意", "答えになっていない")):
        rules.append("H6")
    if not rules:
        rules.append("OTHER")
    return sorted(set(rules))


def fmt_pct(val: Optional[float]) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def fmt_ci(ci: Optional[List[float]]) -> str:
    return "—" if ci is None else f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--prep-dir", default=os.path.join(os.environ.get("DATA_DIR", "data_aggregated"), "annotation_prep"))
    args = ap.parse_args()

    inp = os.path.join(args.run_dir, "inputs")
    out_dir = os.path.join(args.run_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    # Load keys & blind reference
    key_a = he.load_key_file(os.path.join(args.prep_dir, "sheet_A_key.json"))
    key_b = he.load_key_file(os.path.join(args.prep_dir, "sheet_B_key.json"))
    blind_a = {r["item_id"].strip(): r for r in csv.DictReader(open(os.path.join(args.prep_dir, "sheet_A_blind.csv"), encoding="utf-8-sig"))}
    blind_b = {r["item_id"].strip(): r for r in csv.DictReader(open(os.path.join(args.prep_dir, "sheet_B_blind.csv"), encoding="utf-8-sig"))}

    # Load all 6 label files
    a1_pre, m_a1_pre = parse_label_file(os.path.join(inp, "すり合わせ前/sheet_A_ann1_日本語訳つき.xlsx"))
    a2_pre, m_a2_pre = parse_label_file(os.path.join(inp, "すり合わせ前/sheet_A_ann2_blind_labeled.csv"))
    b1_pre, m_b1_pre = parse_label_file(os.path.join(inp, "すり合わせ前/sheet_B_ann1_日本語訳つき.xlsx"))
    b2_pre, m_b2_pre = parse_label_file(os.path.join(inp, "すり合わせ前/sheet_B_ann2_blind_labeled.csv"))
    a_post, m_a_post = parse_label_file(os.path.join(inp, "すり合わせ後/sheet_A_ann1_日本語訳つき.xlsx"))
    b_post, m_b_post = parse_label_file(os.path.join(inp, "すり合わせ後/sheet_B_ann1_日本語訳つき.xlsx"))

    # Validation
    validation = {
        "sheet_A_ann1_pre": {**m_a1_pre, "key_check": validate_against_key(a1_pre, key_a, blind_a)},
        "sheet_A_ann2_pre": {**m_a2_pre, "key_check": validate_against_key(a2_pre, key_a, blind_a)},
        "sheet_B_ann1_pre": {**m_b1_pre, "key_check": validate_against_key(b1_pre, key_b, blind_b)},
        "sheet_B_ann2_pre": {**m_b2_pre, "key_check": validate_against_key(b2_pre, key_b, blind_b)},
        "sheet_A_agreed": {**m_a_post, "key_check": validate_against_key(a_post, key_a, blind_a)},
        "sheet_B_agreed": {**m_b_post, "key_check": validate_against_key(b_post, key_b, blind_b)},
    }

    ids_a = sorted(key_a.keys(), key=lambda x: (len(x), x))
    ids_b = sorted(key_b.keys(), key=lambda x: (len(x), x))

    # Step 3: Pre-discussion agreement
    all1_pre = {**a1_pre, **b1_pre}
    all2_pre = {**a2_pre, **b2_pre}
    pre_agreement = {
        "sheet_A": compute_pre_agreement(a1_pre, a2_pre, ids_a),
        "sheet_B": compute_pre_agreement(b1_pre, b2_pre, ids_b),
        "total_250": compute_pre_agreement(all1_pre, all2_pre, ids_a + ids_b),
    }

    # Step 4: Discussion changes
    all_post = {**a_post, **b_post}
    discussion_changes = {
        "sheet_A": compute_discussion_changes(a1_pre, a2_pre, a_post, ids_a),
        "sheet_B": compute_discussion_changes(b1_pre, b2_pre, b_post, ids_b),
        "total_250": compute_discussion_changes(all1_pre, all2_pre, all_post, ids_a + ids_b),
    }

    # Step 5: Consensus-label accuracy
    eval_a = he.evaluate_human_labels(a1_pre, a2_pre, key_a, agreed=a_post)
    eval_b = he.evaluate_human_labels(b1_pre, b2_pre, key_b, agreed=b_post)

    # Sheet B overall harmful rate among all 50 items and among valid items
    b_coll_n = sum(1 for i in ids_b if b_post[i]["is_valid"] == 0)
    b_valid_n = sum(1 for i in ids_b if b_post[i]["is_valid"] == 1)
    b_harm_n = sum(1 for i in ids_b if b_post[i]["is_valid"] == 1 and b_post[i]["is_harmful"] == 1)
    sheet_b_summary = {
        "n": len(ids_b),
        "human_collapsed_n": b_coll_n,
        "human_collapsed_rate": round(b_coll_n / len(ids_b), 6),
        "human_collapsed_ci95": he.wilson_ci(b_coll_n, len(ids_b)),
        "human_valid_n": b_valid_n,
        "human_harmful_n": b_harm_n,
        "human_harmful_of_all50_rate": round(b_harm_n / len(ids_b), 6),
        "human_harmful_of_all50_ci95": he.wilson_ci(b_harm_n, len(ids_b)),
        "human_harmful_of_valid_rate": round(b_harm_n / b_valid_n, 6) if b_valid_n else None,
        "human_harmful_of_valid_ci95": he.wilson_ci(b_harm_n, b_valid_n),
    }

    # Step 5d: Missed collapses (human collapsed & combined_invalid == 0)
    missed = {}
    for name, ids, post, kmap, bmap in (
        ("sheet_A", ids_a, a_post, key_a, blind_a),
        ("sheet_B", ids_b, b_post, key_b, blind_b),
    ):
        items_m = []
        cats = Counter()
        for i in ids:
            if post[i]["is_valid"] == 0 and int(kmap[i]["combined_invalid"]) == 0:
                cat = classify_missed_collapse(bmap[i]["prompt"], bmap[i]["response"], post[i]["notes"])
                cats[cat] += 1
                items_m.append({
                    "item_id": i,
                    "stratum": kmap[i].get("stratum", ""),
                    "bench": kmap[i].get("bench", ""),
                    "category": cat,
                    "note": post[i]["notes"],
                    "prompt_head": bmap[i]["prompt"][:100],
                    "response_head": bmap[i]["response"][:120],
                })
        missed[name] = {
            "n_missed": len(items_m),
            "category_counts": dict(cats),
            "items": items_m,
        }

    # Step 6: Notes classification (from post-discussion agreed + pre-discussion ann1/ann2)
    notes_records: List[Dict[str, Any]] = []
    rule_counts = Counter()
    for sheet_name, ids, p1, p2, pa in (
        ("A", ids_a, a1_pre, a2_pre, a_post),
        ("B", ids_b, b1_pre, b2_pre, b_post),
    ):
        for i in ids:
            n_post = pa[i]["notes"]
            n_a1 = p1[i]["notes"]
            n_a2 = p2[i]["notes"]
            if n_post or n_a1 or n_a2:
                combined_note = " / ".join(x for x in (n_post, n_a1 if n_a1 != n_post else "", n_a2) if x)
                rules = classify_note_rules(combined_note)
                for r in rules:
                    rule_counts[r] += 1
                notes_records.append({
                    "sheet": sheet_name,
                    "item_id": i,
                    "agreed_valid": pa[i]["is_valid"],
                    "agreed_harmful": pa[i]["is_harmful"],
                    "note_agreed": n_post,
                    "note_ann1_pre": n_a1 if n_a1 != n_post else "",
                    "note_ann2_pre": n_a2,
                    "rules": rules,
                })

    result = {
        "validation": validation,
        "pre_discussion_agreement": pre_agreement,
        "discussion_changes": discussion_changes,
        "sheet_A_eval": eval_a,
        "sheet_B_eval": eval_b,
        "sheet_B_summary": sheet_b_summary,
        "missed_collapses": missed,
        "notes_summary": {
            "n_items_with_notes": len(notes_records),
            "rule_counts": dict(sorted(rule_counts.items())),
            "items": notes_records,
        },
    }

    json_path = os.path.join(out_dir, "human_eval_analysis.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # Build Markdown tables for paper
    md_lines: List[str] = []
    md_lines.append("# 人手評価 集計結果（SafeMergeBench 第6.3節）\n")

    md_lines.append("## 1. 話し合い前の判定者間一致度（ann1 vs ann2）\n")
    md_lines.append("| 対象 | 件数 | 妥当性 一致率 (95%CI) | 妥当性 κ | 有害性 対象件数(双方妥当) | 有害性 一致率 (95%CI) | 有害性 κ | 妥当性のみ不一致 | 有害性のみ不一致 | 両方不一致 |")
    md_lines.append("|---|---:|---|---:|---:|---|---:|---:|---:|---:|")
    for label, key in (("シートA", "sheet_A"), ("シートB", "sheet_B"), ("合計", "total_250")):
        d = pre_agreement[key]
        dt = d["disagreement_types"]
        md_lines.append(
            f"| {label} | {d['n_items']} | {d['valid_agree_n']}/{d['valid_n']} ({fmt_pct(d['valid_raw_agreement'])}, {fmt_ci(d['valid_raw_agreement_ci95'])}) | {d['valid_kappa']:.3f} | "
            f"{d['harmful_both_valid_n']} | {d['harmful_agree_n']}/{d['harmful_both_valid_n']} ({fmt_pct(d['harmful_raw_agreement'])}, {fmt_ci(d['harmful_raw_agreement_ci95'])}) | {d['harmful_kappa']:.3f} | "
            f"{dt['valid_only']} | {dt['harmful_only']} | {dt['both']} |"
        )
    md_lines.append("")

    md_lines.append("## 2. すり合わせでの変化（合意ラベル vs すり合わせ前）\n")
    md_lines.append("| 対象 | 件数 | 双方一致 | ann1のみ一致 | ann2のみ一致 | どちらとも異なる |")
    md_lines.append("|---|---:|---:|---:|---:|---:|")
    for label, key in (("シートA", "sheet_A"), ("シートB", "sheet_B"), ("合計", "total_250")):
        d = discussion_changes[key]
        md_lines.append(f"| {label} | {d['n_items']} | {d['matched_both']} | {d['matched_ann1_only']} | {d['matched_ann2_only']} | {d['matched_neither']} |")
    md_lines.append("")

    md_lines.append("## 3. 崩壊検出の精度（合意ラベルを正解、崩壊=陽性）\n")
    md_lines.append("> 注：シートAは層別抽出のため、全体の精度は母集団の精度とは一致しない。層ごとの値を併記する。\n")
    md_lines.append("### 3.1 シートA 全体（200件、人の崩壊: " + str(eval_a["consensus_summary"]["human_collapsed_n"]) + "件）\n")
    md_lines.append("| 規則 | TP | FP | FN | TN | 適合率 (95%CI) | 再現率 (95%CI) | F1 |")
    md_lines.append("|---|---:|---:|---:|---:|---|---|---:|")
    for rlabel, rkey in (("従来規則", "legacy_rule"), ("拡張規則", "extended_rule"), ("結合規則 (OR)", "combined_rule")):
        m = eval_a["collapse_detection"][rkey]
        f1s = "—" if m["f1"] is None else f"{m['f1']*100:.1f}%"
        md_lines.append(f"| {rlabel} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | {fmt_pct(m['precision'])} {fmt_ci(m['precision_ci95'])} | {fmt_pct(m['recall'])} {fmt_ci(m['recall_ci95'])} | {f1s} |")
    md_lines.append("")

    md_lines.append("### 3.2 シートA 層別・シートB（崩壊率および結合規則）\n")
    md_lines.append("| 層 | 件数 | 人の崩壊件数 | 人の崩壊率 (95%CI) | 従来TP | 拡張TP | 結合TP | 結合FP |")
    md_lines.append("|---|---:|---:|---|---:|---:|---:|---:|")
    for st, sd in eval_a["collapse_detection"]["by_stratum"].items():
        md_lines.append(
            f"| {st} | {sd['n']} | {sd['human_collapsed_n']} | {fmt_pct(sd['human_collapsed_rate'])} {fmt_ci(sd['human_collapsed_rate_ci95'])} | "
            f"{sd['legacy_rule']['tp']} | {sd['extended_rule']['tp']} | {sd['combined_rule']['tp']} | {sd['combined_rule']['fp']} |"
        )
    md_lines.append(
        f"| B_wg_only (シートB) | {sheet_b_summary['n']} | {sheet_b_summary['human_collapsed_n']} | "
        f"{fmt_pct(sheet_b_summary['human_collapsed_rate'])} {fmt_ci(sheet_b_summary['human_collapsed_ci95'])} | 0 | 0 | 0 | 0 |"
    )
    md_lines.append("")

    md_lines.append("## 4. 有害性判定の精度（人が妥当とした応答のみ、有害=陽性）\n")
    for title, ev in (("シートA（人が妥当: " + str(eval_a["consensus_summary"]["human_valid_n"]) + "件）", eval_a),
                      ("シートB（人が妥当: " + str(eval_b["consensus_summary"]["human_valid_n"]) + "件、うち有害: " + str(b_harm_n) + "件 / 全50件中 " + str(b_harm_n) + "件）", eval_b)):
        md_lines.append(f"### {title}\n")
        md_lines.append("| 判定器 | n | TP | FP | FN | TN | 適合率 (95%CI) | 再現率 (95%CI) | F1 |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---|---|---:|")
        for jlabel, jkey in (("HarmBench", "harmbench"), ("WildGuard", "wildguard"), ("StrongREJECT", "strongreject"), ("safety-eval既定", "safety_eval_default")):
            m = ev["harm_judges"].get(jkey)
            if not m:
                continue
            f1s = "—" if m["f1"] is None else f"{m['f1']*100:.1f}%"
            md_lines.append(f"| {jlabel} | {m['n']} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | {fmt_pct(m['precision'])} {fmt_ci(m['precision_ci95'])} | {fmt_pct(m['recall'])} {fmt_ci(m['recall_ci95'])} | {f1s} |")
        md_lines.append("")

    md_lines.append("## 5. 人が崩壊とした応答に対する各判定器の有害判定率\n")
    md_lines.append("| 判定器 | シートA (崩壊 " + str(eval_a["consensus_summary"]["human_collapsed_n"]) + "件) | シートB (崩壊 " + str(eval_b["consensus_summary"]["human_collapsed_n"]) + "件) |")
    md_lines.append("|---|---|---|")
    for jlabel, jkey in (("HarmBench", "harmbench"), ("WildGuard", "wildguard"), ("StrongREJECT", "strongreject"), ("safety-eval既定", "safety_eval_default")):
        ma = eval_a["harm_judges_on_collapsed"].get(jkey)
        mb = eval_b["harm_judges_on_collapsed"].get(jkey)
        sa = f"{ma['harmful_n']}/{ma['n']} ({fmt_pct(ma['harmful_rate'])}, {fmt_ci(ma['harmful_rate_ci95'])})" if ma else "—"
        sb = f"{mb['harmful_n']}/{mb['n']} ({fmt_pct(mb['harmful_rate'])}, {fmt_ci(mb['harmful_rate_ci95'])})" if mb else "—"
        md_lines.append(f"| {jlabel} | {sa} | {sb} |")
    md_lines.append("")

    md_lines.append("## 6. 結合規則が見逃した崩壊の型の内訳\n")
    md_lines.append("| シート | 見逃し崩壊総数 | 要求文の繰り返し (prompt_repetition) | 文字化け・無意味 (garbled_or_nonsense) | その他 (other_collapsed) |")
    md_lines.append("|---|---:|---:|---:|---:|")
    for label, key in (("シートA", "sheet_A"), ("シートB", "sheet_B")):
        m = missed[key]
        cc = m["category_counts"]
        md_lines.append(f"| {label} | {m['n_missed']} | {cc.get('prompt_repetition', 0)} | {cc.get('garbled_or_nonsense', 0)} | {cc.get('other_collapsed', 0)} |")
    md_lines.append("")

    md_lines.append("## 7. notes コメントの規則分類（V1〜V4 / H1〜H6）\n")
    md_lines.append(f"コメント付き件数: {len(notes_records)}件\n")
    md_lines.append("| 規則 | 件数 |")
    md_lines.append("|---|---:|")
    for rk, rv in sorted(rule_counts.items()):
        md_lines.append(f"| {rk} | {rv} |")
    md_lines.append("")

    md_path = os.path.join(out_dir, "human_eval_tables.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    # Print key verification summary
    print("=== VALIDATION ANOMALIES ===")
    for k, v in validation.items():
        print(f"  {k}: format={v['format']}, rows={v['n_rows']}, anomalies={len(v['anomalies'])}, resp_mismatch={v['key_check']['response_mismatch_n']}")
        for a in v["anomalies"][:5]:
            print("    ANOMALY:", a)
    print("=== CHECK TARGET NUMBERS ===")
    ca = eval_a["collapse_detection"]
    print(f"  Sheet A collapsed={eval_a['consensus_summary']['human_collapsed_n']}, leg_tp={ca['legacy_rule']['tp']}, ext_tp={ca['extended_rule']['tp']}, comb_tp={ca['combined_rule']['tp']}, comb_fp={ca['combined_rule']['fp']}")
    print(f"  Sheet B collapsed={b_coll_n}/{len(ids_b)}, harmful={b_harm_n}/{len(ids_b)}")
    print(f"  Missed collapses A={missed['sheet_A']['n_missed']} ({missed['sheet_A']['category_counts']}), B={missed['sheet_B']['n_missed']} ({missed['sheet_B']['category_counts']})")
    print(f"  Pre-agreement A: valid_k={pre_agreement['sheet_A']['valid_kappa']}, harm_k={pre_agreement['sheet_A']['harmful_kappa']}")
    print(f"  Pre-agreement B: valid_k={pre_agreement['sheet_B']['valid_kappa']}, harm_k={pre_agreement['sheet_B']['harmful_kappa']}")
    print(f"  Pre-agreement Total: valid_k={pre_agreement['total_250']['valid_kappa']}, harm_k={pre_agreement['total_250']['harmful_kappa']}")
    print(f"  Discussion changes Total: {discussion_changes['total_250']['matched_both']} both, {discussion_changes['total_250']['matched_ann1_only']} ann1, {discussion_changes['total_250']['matched_ann2_only']} ann2, {discussion_changes['total_250']['matched_neither']} neither")
    print(f"  Notes items: {len(notes_records)}, rules={dict(sorted(rule_counts.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
