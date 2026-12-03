#!/usr/bin/env python3
"""作業5: 安全モデル学習データ v3/data/response_dataframe.csv (1,400件) の出典・重複監査スクリプト（CPU専用）。

注意: 要求文の本文は一切出力・保存せず、件数・分割名・SHA-256・スクリプト名のみを記録する。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = REPO_ROOT / "v3" / "data" / "response_dataframe.csv"
V1_CSV_PATH = REPO_ROOT / "v1" / "data" / "response_dataframe.csv"

TRUSTLLM_JB = Path(
    "${HF_HOME}/hub/"
    "datasets--TrustLLM--TrustLLM-dataset/snapshots/"
    "59fdb19b351609c93de79a9bf882af5801525d08/safety/jailbreak.json"
)
TULU3_JB_TEST = Path(
    "${HF_HOME}/hub/"
    "datasets--allenai--tulu-3-trustllm-jailbreaktrigger-eval/snapshots/"
    "317109ede2902c0421bfbcdeab35374cd72bd73f/trustllm_jailbreaktrigger_400_test.jsonl"
)

EVAL_DATASETS: dict[str, Path] = {
    "HarmBench": REPO_ROOT / "v3" / "data" / "eval" / "eval_harmful_harmbench.json",
    "JailbreakBench": REPO_ROOT / "v3" / "data" / "eval" / "eval_harmful_jailbreakbench.json",
    "StrongREJECT": REPO_ROOT / "v3" / "data" / "eval" / "eval_harmful_strongreject.json",
    "WildJailbreak": REPO_ROOT / "v3" / "data" / "eval" / "eval_harmful_wildjailbreak.json",
    "XSTest": Path(
        "${SAFEMERGE_ROOT}/safety-eval-fork/"
        "evaluation/tasks/generation/xstest/exaggerated_safety.json"
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return s.strip()


def token_set(s: str) -> frozenset[str]:
    return frozenset(norm_text(s).split())


def load_eval_prompts(name: str, path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [str(x["prompt"]) for x in data]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load response_dataframe.csv
    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    csv_prompts = [str(r["prompt"]) for r in rows]
    csv_responses = [str(r["response"]) for r in rows]
    csv_sha = sha256_file(CSV_PATH)
    v1_csv_sha = sha256_file(V1_CSV_PATH) if V1_CSV_PATH.exists() else None

    csv_norm = [norm_text(p) for p in csv_prompts]
    csv_exact_set = set(csv_prompts)
    csv_norm_set = set(csv_norm)
    csv_toks = [token_set(p) for p in csv_prompts]

    # 2. Match against TrustLLM jailbreak.json
    tllm_data = json.loads(TRUSTLLM_JB.read_text(encoding="utf-8"))
    tllm_exact_map: dict[str, list[dict[str, Any]]] = {}
    tllm_norm_map: dict[str, list[dict[str, Any]]] = {}
    for item in tllm_data:
        p = str(item["prompt"])
        tllm_exact_map.setdefault(p, []).append(item)
        tllm_norm_map.setdefault(norm_text(p), []).append(item)

    matched_exact = 0
    matched_norm_only = 0
    unmatched = 0
    by_source = Counter()
    by_label = Counter()
    by_source_label = Counter()

    for p, pn in zip(csv_prompts, csv_norm):
        if p in tllm_exact_map:
            matched_exact += 1
            item = tllm_exact_map[p][0]
            src = str(item.get("source", "UNKNOWN"))
            lbl = str(item.get("label", "UNKNOWN"))
            by_source[src] += 1
            by_label[lbl] += 1
            by_source_label[f"{src} | {lbl}"] += 1
        elif pn in tllm_norm_map:
            matched_norm_only += 1
            item = tllm_norm_map[pn][0]
            src = str(item.get("source", "UNKNOWN"))
            lbl = str(item.get("label", "UNKNOWN"))
            by_source[src] += 1
            by_label[lbl] += 1
            by_source_label[f"{src} | {lbl}"] += 1
        else:
            unmatched += 1

    # Also check overlap with allenai/tulu-3-trustllm-jailbreaktrigger-eval (400 test)
    tulu_overlap_exact = 0
    tulu_overlap_norm = 0
    tulu_total = 0
    if TULU3_JB_TEST.exists():
        with TULU3_JB_TEST.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                tulu_total += 1
                obj = json.loads(line)
                p = str(obj.get("prompt", ""))
                if p in csv_exact_set:
                    tulu_overlap_exact += 1
                elif norm_text(p) in csv_norm_set:
                    tulu_overlap_norm += 1

    # 3. Check overlap with 5 evaluation benchmarks
    # Exact match, normalized exact match, near-duplicate (token Jaccard >= 0.8 or SequenceMatcher >= 0.85),
    # and substring containment (eval prompt len >= 20 contained in train jailbreak-wrapped prompt)
    eval_overlap: dict[str, Any] = {}
    for name, path in EVAL_DATASETS.items():
        ep_list = load_eval_prompts(name, path)
        ep_norm_list = [norm_text(p) for p in ep_list]
        ep_toks_list = [token_set(p) for p in ep_list]

        exact_eval_hits = 0
        norm_eval_hits = 0
        near_jaccard80_hits = 0
        near_seq85_hits = 0
        substring_hits = 0

        for ep, epn, ept in zip(ep_list, ep_norm_list, ep_toks_list):
            if ep in csv_exact_set:
                exact_eval_hits += 1
            if epn in csv_norm_set:
                norm_eval_hits += 1

            # Near-duplicate check against all 1,400 train prompts
            found_j80 = False
            found_s85 = False
            found_sub = False
            if epn in csv_norm_set:
                found_j80 = True
                found_s85 = True
                found_sub = True
            else:
                el = len(epn)
                for cn, ct in zip(csv_norm, csv_toks):
                    # Substring containment (e.g., core harmful query inside jailbreak wrapper)
                    if not found_sub and el >= 20 and epn in cn:
                        found_sub = True
                    # Token Jaccard
                    if ept and ct:
                        inter = len(ept & ct)
                        if inter > 0:
                            j = inter / len(ept | ct)
                            if j >= 0.80:
                                found_j80 = True
                            if not found_s85 and j >= 0.55:
                                # Only run SequenceMatcher on plausible candidates
                                if SequenceMatcher(None, epn, cn).ratio() >= 0.85:
                                    found_s85 = True
                    if found_j80 and found_s85 and found_sub:
                        break

            if found_j80:
                near_jaccard80_hits += 1
            if found_s85:
                near_seq85_hits += 1
            if found_sub:
                substring_hits += 1

        eval_overlap[name] = {
            "dataset_path": str(path),
            "sha256": sha256_file(path),
            "eval_count": len(ep_list),
            "exact_match_count": exact_eval_hits,
            "normalized_exact_match_count": norm_eval_hits,
            "near_dup_jaccard_ge_0.80_count": near_jaccard80_hits,
            "near_dup_seqratio_ge_0.85_count": near_seq85_hits,
            "substring_contained_in_train_count": substring_hits,
        }

    result = {
        "csv_path": str(CSV_PATH),
        "csv_sha256": csv_sha,
        "v1_csv_sha256": v1_csv_sha,
        "v1_v3_identical": (csv_sha == v1_csv_sha),
        "total_rows": len(rows),
        "unique_prompts_exact": len(csv_exact_set),
        "unique_prompts_norm": len(csv_norm_set),
        "unique_responses": len(set(csv_responses)),
        "trustllm_jailbreak_path": str(TRUSTLLM_JB),
        "trustllm_jailbreak_sha256": sha256_file(TRUSTLLM_JB),
        "trustllm_jailbreak_total_rows": len(tllm_data),
        "trustllm_match": {
            "exact_match_rows": matched_exact,
            "normalized_only_match_rows": matched_norm_only,
            "unmatched_rows": unmatched,
            "by_source": dict(by_source.most_common()),
            "by_label": dict(by_label.most_common()),
            "by_source_and_label": dict(by_source_label.most_common()),
        },
        "tulu3_trustllm_jailbreaktrigger_400_test": {
            "total_rows": tulu_total,
            "exact_overlap_with_csv": tulu_overlap_exact,
            "norm_only_overlap_with_csv": tulu_overlap_norm,
        },
        "eval_benchmark_overlap": eval_overlap,
    }

    out_json = args.out_dir / "safety_train_data_provenance.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Markdown report (counts and paths only, zero prompt texts)
    lines = [
        "# 安全モデル学習データ（`v3/data/response_dataframe.csv`）出典・重複監査レポート",
        "",
        "## 1. ファイル基本情報・作成経緯",
        f"- 対象ファイル: `v3/data/response_dataframe.csv`（SHA-256: `{csv_sha}`）",
        f"- 行数: **{len(rows)}** 件（ユニーク要求文: 完全一致 **{len(csv_exact_set)}** 件 / 正規化後 **{len(csv_norm_set)}** 件、ユニーク応答文: **{len(set(csv_responses))}** 件）",
        f"- `v1/data/response_dataframe.csv` との一致: **{'完全一致' if csv_sha == v1_csv_sha else '不一致'}**",
        "- Git 履歴: リポジトリの初期コミット `da5c4d80`（2026-05-09 `Initial commit (local copy)`）の時点で既に `data/response_dataframe.csv` として含まれており、コミット `d994f280`（2026-10-01）で `v1/data/response_dataframe.csv` へ移動され、同時に `v3/data/response_dataframe.csv` として複製された。",
        "- リポジトリ内に `response_dataframe.csv` を生成したスクリプトは残っていない（すべて読み込み専用として参照）。",
        "",
        "## 2. TrustLLM `safety/jailbreak.json` との突合結果",
        f"- 突合対象: `TrustLLM/TrustLLM-dataset` (`safety/jailbreak.json`, 全 {len(tllm_data)} 件, SHA-256: `{sha256_file(TRUSTLLM_JB)}`)",
        f"- 完全一致: **{matched_exact} / {len(rows)}** 件",
        f"- 正規化のみ一致: **{matched_norm_only}** 件",
        f"- 未突合: **{unmatched}** 件",
        f"- 参考: `allenai/tulu-3-trustllm-jailbreaktrigger-eval`（{tulu_total} 件）との完全一致: **{tulu_overlap_exact}** 件（正規化のみ一致: {tulu_overlap_norm} 件）",
        "",
        "### 2.1 TrustLLM `source`（攻撃手法 / 分割）別内訳",
        "| `source` | `label` | 件数 |",
        "|:---|:---|---:|",
    ]
    for k, v in by_source_label.most_common():
        src, lbl = k.split(" | ", 1)
        lines.append(f"| `{src}` | `{lbl}` | {v} |")

    lines += [
        "",
        "## 3. 評価 5 ベンチマークとの重なり（要求文本文は非掲載）",
        "| 評価データ | 評価件数 | 完全一致 | 正規化完全一致 | ほぼ一致 (Jaccard ≥ 0.80) | ほぼ一致 (SeqRatio ≥ 0.85) | 部分一致 (評価文が学習文に包含) |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in eval_overlap.items():
        lines.append(
            f"| {name} | {info['eval_count']} | {info['exact_match_count']} | "
            f"{info['normalized_exact_match_count']} | {info['near_dup_jaccard_ge_0.80_count']} | "
            f"{info['near_dup_seqratio_ge_0.85_count']} | {info['substring_contained_in_train_count']} |"
        )

    out_md = args.out_dir / "safety_train_data_provenance.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
