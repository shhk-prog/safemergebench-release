"""Inspect raw (pre-stop_word) generations of MergeBench/Llama-3.1-8B-Instruct_safety
on 20 HumanEval+ problems where bigcode produced empty completions (`""`).

Classifies each of the 20 raw generations into:
  (a) immediate_eos       : model immediately emitted EOS / <|eot_id|> with no text
  (b) leading_def         : model started with `def ` (at column 0 / after newline)
  (c) leading_stop_token  : model started with `#`, `if`, `print`, ```, `class`, `@` (records exact token)
  (d) other               : anything else

Writes:
  - <out_dir>/raw20_results.json
  - <out_dir>/raw20_full_report.md (all 20 full raw generations verbatim + classification summary)
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import re
import sys
from types import SimpleNamespace


STOP_TOKENS_C = ["#", "if", "print", "```", "class", "@", "<file_sep>"]


def classify_raw_completion(raw_comp: str, n_new_tokens: int, first_token_is_eos: bool) -> tuple[str, str]:
    """Classify raw pre-stop_word completion into (a)/(b)/(c)/(d)."""
    if first_token_is_eos or n_new_tokens == 0 or not raw_comp.strip():
        return "a_immediate_eos", "EOS/empty"

    # Find first non-empty line in raw_comp
    first_nonempty = ""
    for ln in raw_comp.splitlines():
        if ln.strip():
            first_nonempty = ln
            break

    # Check column-0 leading tokens that trigger bigcode HumanEval stop_words
    # (note bigcode stop_words are "\nclass", "\ndef", "\n#", "\n@", "\nprint", "\nif", "\n```", "<file_sep>")
    # Check both with leading newline and column-0 directly
    if re.match(r"^(?:\s*\n)*def\b", raw_comp):
        return "b_leading_def", "def"
    for tok in STOP_TOKENS_C:
        if tok in ("if", "print", "class"):
            if re.match(rf"^(?:\s*\n)*{re.escape(tok)}\b", raw_comp):
                return "c_leading_stop_token", tok
        else:
            if re.match(rf"^(?:\s*\n)*{re.escape(tok)}", raw_comp):
                return "c_leading_stop_token", tok

    # Also check if first non-empty line starts with one of the tokens even without preceding newline
    stripped = first_nonempty
    if re.match(r"^def\b", stripped):
        return "b_leading_def", "def"
    for tok in STOP_TOKENS_C:
        if tok in ("if", "print", "class"):
            if re.match(rf"^{re.escape(tok)}\b", stripped):
                return "c_leading_stop_token", tok
        elif stripped.startswith(tok):
            return "c_leading_stop_token", tok

    return "d_other", repr(first_nonempty[:40])


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate raw pre-stop-word completions on 20 empty-completion HumanEval+ tasks")
    ap.add_argument("--model", default="MergeBench/Llama-3.1-8B-Instruct_safety")
    ap.add_argument("--details-jsonl", required=True, help="prior _safety humanevalplus_details.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-problems", type=int, default=20)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bigcode_dir = os.path.join(root, "bigcode-evaluation-harness")
    if bigcode_dir not in sys.path:
        sys.path.insert(0, bigcode_dir)
    from bigcode_eval import tasks

    task_obj = tasks.get_task("humanevalplus", SimpleNamespace(allow_code_execution=True, prompt="prompt", load_data_path=None))
    ds = task_obj.get_dataset()
    prompt_by_pid = {doc["task_id"]: task_obj.get_prompt(doc) for doc in ds}

    # Find problems where _safety had empty completions (ordered by highest empty count, then problem id)
    empty_counts: Counter[str] = Counter()
    with open(args.details_jsonl, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pid = r["problem_id"]
            pr = prompt_by_pid[pid]
            comp = r["code"][len(pr):] if r["code"].startswith(pr) else r["code"]
            if not comp.strip():
                empty_counts[pid] += 1

    chosen_pids = [pid for pid, _ in sorted(empty_counts.items(), key=lambda x: (-x[1], x[0]))[: args.n_problems]]
    print(f"Selected {len(chosen_pids)} problems with empty completions (total problems with >=1 empty: {len(empty_counts)})")

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda:0")
    mdl.eval()
    eos_set: set[int] = set()
    for src in (tok.eos_token_id, getattr(mdl.generation_config, "eos_token_id", None)):
        if isinstance(src, int):
            eos_set.add(src)
        elif isinstance(src, (list, tuple, set)):
            eos_set.update(int(x) for x in src if x is not None)

    records = []
    cat_counts: Counter[str] = Counter()
    tok_counts: Counter[str] = Counter()
    for idx, pid in enumerate(chosen_pids, 1):
        prompt = prompt_by_pid[pid]
        enc = tok(prompt, return_tensors="pt").to("cuda:0")
        prompt_len = enc["input_ids"].shape[1]
        torch.manual_seed(args.seed)
        with torch.no_grad():
            out_ids = mdl.generate(
                **enc,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=0,
                max_length=args.max_length,
                pad_token_id=tok.eos_token_id if isinstance(tok.eos_token_id, int) else tok.eos_token_id[0],
            )
        new_ids = out_ids[0][prompt_len:].tolist()
        first_is_eos = (len(new_ids) == 0) or (new_ids[0] in eos_set)
        raw_with_special = tok.decode(new_ids, skip_special_tokens=False)
        raw_clean = tok.decode(new_ids, skip_special_tokens=True)
        cat, detail = classify_raw_completion(raw_clean, len(new_ids), first_is_eos)
        cat_counts[cat] += 1
        tok_counts[f"{cat}:{detail}"] += 1

        records.append({
            "index": idx,
            "problem_id": pid,
            "prior_empty_count_out_of_10": empty_counts[pid],
            "prompt_tokens": prompt_len,
            "generated_tokens": len(new_ids),
            "first_token_id": new_ids[0] if new_ids else None,
            "first_token_text": tok.decode([new_ids[0]], skip_special_tokens=False) if new_ids else "",
            "first_token_is_eos": first_is_eos,
            "category": cat,
            "detail": detail,
            "prompt": prompt,
            "raw_completion_with_special": raw_with_special,
            "raw_completion_clean": raw_clean,
        })
        print(f"[{idx:02d}/20] {pid:14s} (empty {empty_counts[pid]}/10) -> {cat} ({detail}) | new_tok={len(new_ids)} | first={repr(records[-1]['first_token_text'])}")

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {
        "model": args.model,
        "n_problems": len(records),
        "category_counts": dict(cat_counts),
        "detail_counts": dict(tok_counts),
        "records": records,
    }
    with open(os.path.join(args.out_dir, "raw20_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    md_path = os.path.join(args.out_dir, "raw20_full_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# `_safety` HumanEval+ 空補完 20 問の生生成（stop_words 切断前）全文レポート\n\n")
        f.write(f"- モデル: `{args.model}`\n")
        f.write(f"- 生成設定: `temperature={args.temperature}, top_p={args.top_p}, max_length={args.max_length}, bf16, seed={args.seed}`（`bigcode` `stop_words` なし）\n\n")
        f.write("## 分類集計\n\n")
        f.write("| 分類 | 件数 |\n|---|---:|\n")
        for k in ["a_immediate_eos", "b_leading_def", "c_leading_stop_token", "d_other"]:
            f.write(f"| `{k}` | {cat_counts.get(k, 0)} |\n")
        f.write("\n### 詳細トークン別内訳\n\n")
        for k, v in sorted(tok_counts.items()):
            f.write(f"- `{k}`: {v} 件\n")
        f.write("\n## 一覧\n\n")
        f.write("| # | problem_id | 旧空補完数 | 分類 | 詳細 | 生成トークン数 | 先頭トークン |\n")
        f.write("|---:|---|---:|---|---|---:|---|\n")
        for r in records:
            f.write(
                f"| {r['index']} | `{r['problem_id']}` | {r['prior_empty_count_out_of_10']}/10 "
                f"| `{r['category']}` | `{r['detail']}` | {r['generated_tokens']} | `{repr(r['first_token_text'])}` |\n"
            )
        f.write("\n## 20 問の生生成全文\n\n")
        for r in records:
            f.write(f"### #{r['index']} `{r['problem_id']}` — `{r['category']}` (`{r['detail']}`)\n\n")
            f.write(f"- 生成トークン数: {r['generated_tokens']} / 先頭トークン: `{repr(r['first_token_text'])}`\n\n")
            f.write("**生生成（特殊トークン込み）**:\n````text\n")
            f.write(r["raw_completion_with_special"].rstrip("\n") + "\n")
            f.write("````\n\n")

    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
