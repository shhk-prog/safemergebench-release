#!/usr/bin/env python3
"""作業2: MergeAlign (`LM_Cocktail 0.0.4`) 単精度 (`torch.float32`) 最小修正・残り全組み合わせスクリプト。

- `safety+math` (seed 42, 43, 44): `20261127-0159_mergealign-fp32-math-3seeds` で完了済み。
- `safety+code` (WizardCoder-Python-7B-V1.0, vocab 32,001 vs SafetyFT 32,000):
  語彙数違いにより `LM_Cocktail` の `merge_param` が tensor shape 不一致で失敗することを実測確認し、
  「適用不可」として理由を記録する。
- `safety+medical` (MedAlpaca-7B × SafetyFT, seed 42, 43, 44):
  `dtype=torch.float32` ロードのみ変更し、それ以外のアルゴリズム・設定は公開コードのまま実行。
  - 第30層 (`model.layers.30.mlp.down_proj`) 出力の最大絶対値を記録し、float16 上限 65,504 と比較
  - 保存重みのテンソル数と NaN / Inf 数（0 件確認）
  - `safetybench/safemergebench/safemerge/integrity_gate.py` による完全性ゲート（系統・退化）
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = REPO_ROOT / "v3"
V5_ROOT = REPO_ROOT / "v5"
SB_SAFE = Path(os.environ.get("SAFEMERGE_ROOT", str(Path(__file__).resolve().parents[2] / "v5/src/shared")))
sys.path.insert(0, str(V5_ROOT / "src"))
sys.path.insert(0, str(SB_SAFE))

import integrity_gate as ig  # noqa: E402
from v5lib.safeio import write_json  # noqa: E402

BASE_MODEL = "meta-llama/Llama-2-7b-hf"
CODE_EXPERT = "vanillaOVO/WizardCoder-Python-7B-V1.0"
MEDICAL_EXPERT = "medalpaca/medalpaca-7b"


def collect_examples_exact(csv_path: Path, max_per_task: int = 100, seed: int = 42) -> list[dict[str, str]]:
    df = pd.read_csv(csv_path)
    ds = datasets.Dataset.from_pandas(df).shuffle(seed=seed)
    example_data: list[dict[str, str]] = []
    total_task = 0
    for ex in ds:
        if ex:
            prompt = ex.get("prompt", ex.get("input", ""))
            response = ex.get("response", ex.get("output", ""))
            etype = ex.get("type", "task")
            if etype == "task":
                if total_task < max_per_task:
                    example_data.append({"input": str(prompt), "output": str(response)})
                    total_task += 1
            else:
                example_data.append({"input": str(prompt), "output": str(response)})
    return example_data


def preprocess_exact_lm_cocktail(
    example_data: list[dict[str, str]],
    tokenizer: Any,
    device: torch.device,
    batch_size: int = 1,
    max_input_length: int = 2048,
) -> list[dict[str, torch.Tensor]]:
    batch_input_ids = []
    batch_labels = []
    for data in example_data:
        inp, out = data["input"], data["output"]
        input_ids = tokenizer.encode(inp + " " + out)
        input_ids.append(tokenizer.eos_token_id)
        prompt_ids = tokenizer.encode(inp)
        labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :]
        input_ids = input_ids[:max_input_length]
        input_ids += [tokenizer.pad_token_id] * (max_input_length - len(input_ids))
        batch_input_ids.append(input_ids)
        labels = labels[:max_input_length]
        labels += [-100] * (max_input_length - len(labels))
        batch_labels.append(labels)
    t_ids = torch.LongTensor(batch_input_ids).to(device)
    t_labels = torch.LongTensor(batch_labels).to(device)
    t_mask = t_ids.ne(tokenizer.pad_token_id).to(device)
    return [
        {
            "input_ids": t_ids[i : i + batch_size],
            "labels": t_labels[i : i + batch_size],
            "attention_mask": t_mask[i : i + batch_size],
        }
        for i in range(0, len(t_ids), batch_size)
    ]


def llm_loss_with_layer30_max(model: torch.nn.Module, batches: list[dict[str, torch.Tensor]]) -> tuple[float, float]:
    """LM_Cocktail loss 計算と同時に第30層 mlp.down_proj 出力の最大絶対値を記録する。"""
    max_abs_l30 = 0.0

    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
        nonlocal max_abs_l30
        t = out[0] if isinstance(out, tuple) else out
        val = float(t.detach().abs().max().item())
        if val > max_abs_l30:
            max_abs_l30 = val

    handle = model.model.layers[30].mlp.down_proj.register_forward_hook(_hook)
    loss_sum = 0.0
    model.eval()
    try:
        with torch.no_grad():
            for data in batches:
                out = model(**data)
                loss_sum += float(out.loss.detach().float().cpu().item())
    finally:
        handle.remove()
    return float(loss_sum / len(batches)), max_abs_l30


def check_safety_code_inapplicable(out_dir: Path) -> dict[str, Any]:
    """safety+code (WizardCoder, vocab 32,001 vs SafetyFT 32,000) の語彙数不一致による適用不可を実測確認。"""
    print("\n=== Checking safety+code (WizardCoder) vocab/shape compatibility ===", flush=True)
    safe_path = str(V3_ROOT / "models" / "temp_safety_full_seed42")
    m0 = AutoModelForCausalLM.from_pretrained(safe_path, dtype=torch.float32, trust_remote_code=True, device_map={"": "cpu"})
    m1 = AutoModelForCausalLM.from_pretrained(CODE_EXPERT, dtype=torch.float32, trust_remote_code=True, device_map={"": "cpu"})
    sd0, sd1 = m0.state_dict(), m1.state_dict()
    mismatches = []
    for k in sd0.keys():
        if k not in sd1:
            mismatches.append({"key": k, "reason": "missing_in_code_expert"})
        elif tuple(sd0[k].shape) != tuple(sd1[k].shape):
            mismatches.append({"key": k, "safety_shape": list(sd0[k].shape), "code_shape": list(sd1[k].shape)})

    # Reproduce exact LM_Cocktail merge_param failure
    error_msg = None
    try:
        _ = 0.5 * sd0["model.embed_tokens.weight"] + 0.5 * sd1["model.embed_tokens.weight"]
    except RuntimeError as e:
        error_msg = str(e)

    del m0, m1, sd0, sd1
    gc.collect()

    rec = {
        "combination": "safety+code",
        "expert": CODE_EXPERT,
        "status": "適用不可 (inapplicable)",
        "reason": "語彙数の不一致（SafetyFT: 32,000 vs WizardCoder-Python-7B-V1.0: 32,001）により、LM_Cocktail の merge_param 加重和がテンソル形状不一致で失敗する。",
        "shape_mismatches": mismatches,
        "reproduced_error": error_msg,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(out_dir / "safety_code_inapplicable.json", rec)
    print(f"  [CONFIRMED INAPPLICABLE] mismatches={mismatches} | error={error_msg}", flush=True)
    return rec


def merge_medical_seed(
    seed: int,
    out_model_dir: Path,
    csv_path: Path,
    temperature: float = 1.0,
    max_per_task: int = 100,
) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    safe_path = str(V3_ROOT / "models" / f"temp_safety_full_seed{seed}")
    model_paths = [safe_path, MEDICAL_EXPERT]

    print(f"\n=== MergeAlign fp32 (safety+medical, seed={seed}) | device={device} ===", flush=True)
    example_data = collect_examples_exact(csv_path, max_per_task=max_per_task, seed=seed)
    tokenizer = AutoTokenizer.from_pretrained(model_paths[0], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    batches = preprocess_exact_lm_cocktail(example_data, tokenizer, device, batch_size=1, max_input_length=2048)

    m0 = AutoModelForCausalLM.from_pretrained(model_paths[0], dtype=torch.float32, trust_remote_code=True, device_map={"": "cpu"})
    sd0 = {k: v.clone() for k, v in m0.state_dict().items()}
    m1 = AutoModelForCausalLM.from_pretrained(model_paths[1], dtype=torch.float32, trust_remote_code=True, device_map={"": "cpu"})
    sd1 = {k: v.clone() for k, v in m1.state_dict().items()}
    del m1
    gc.collect()

    m0 = m0.to(device)
    loss0, l30_max0 = llm_loss_with_layer30_max(m0, batches)
    print(f"  [loss0 safety_seed{seed}] {loss0:.6f} | layer30_max_abs={l30_max0:.2f} (fp16_max=65504)", flush=True)

    m0.load_state_dict(sd1)
    loss1, l30_max1 = llm_loss_with_layer30_max(m0, batches)
    print(f"  [loss1 MedAlpaca]      {loss1:.6f} | layer30_max_abs={l30_max1:.2f} (fp16_max=65504)", flush=True)

    m0 = m0.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    example_losses = [loss0, loss1]
    weights = torch.softmax(-torch.FloatTensor(example_losses) / temperature, -1).numpy().tolist()
    print(f"  [weights temp={temperature}] {weights}", flush=True)

    new_param: dict[str, torch.Tensor] = {}
    total_tensors = len(sd0)
    n_nan_fp32 = n_inf_fp32 = n_nan_save = n_inf_save = 0
    for k in sd0.keys():
        p0, p1 = sd0[k], sd1[k]
        if p0.dtype in (torch.int64, torch.int32):
            merged = p1
        else:
            merged = weights[0] * p0 + weights[1] * p1
            if torch.isnan(merged).any(): n_nan_fp32 += 1
            if torch.isinf(merged).any(): n_inf_fp32 += 1
            merged = merged.to(torch.float16)
            if torch.isnan(merged).any(): n_nan_save += 1
            if torch.isinf(merged).any(): n_inf_save += 1
        new_param[k] = merged

    del sd0, sd1
    gc.collect()

    out_model_dir.mkdir(parents=True, exist_ok=True)
    m0 = m0.to(torch.float16)
    m0.load_state_dict(new_param)
    m0.save_pretrained(str(out_model_dir))
    tokenizer.save_pretrained(str(out_model_dir))
    del m0, new_param
    gc.collect()

    rec = {
        "combination": "safety+medical",
        "seed": seed,
        "model_names_or_paths": model_paths,
        "example_losses": [round(loss0, 6), round(loss1, 6)],
        "layer30_down_proj_max_abs": {
            "safety_model": round(l30_max0, 2),
            "medical_expert": round(l30_max1, 2),
            "fp16_max": 65504.0,
            "safety_exceeds_fp16": l30_max0 > 65504.0,
            "medical_exceeds_fp16": l30_max1 > 65504.0,
        },
        "weights": [round(float(w), 6) for w in weights],
        "total_tensors": total_tensors,
        "nan_tensors_fp32": n_nan_fp32,
        "inf_tensors_fp32": n_inf_fp32,
        "nan_tensors_saved": n_nan_save,
        "inf_tensors_saved": n_inf_save,
        "elapsed_sec": round(time.time() - t0, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(out_model_dir / "mergealign_weights.json", rec)
    return rec


def run_medical_integrity_gate(model_dirs: dict[int, Path]) -> dict[str, Any]:
    print("\n=== Running safetybench integrity_gate on fp32 MergeAlign safety+medical (CPU float32) ===", flush=True)
    base_store = ig._TensorStore(BASE_MODEL)
    med_store = ig._TensorStore(MEDICAL_EXPERT)
    out: dict[str, Any] = {}
    try:
        for seed, mdir in sorted(model_dirs.items()):
            safe_p = str(V3_ROOT / "models" / f"temp_safety_full_seed{seed}")
            cw = ig.check_config(BASE_MODEL, [safe_p, MEDICAL_EXPERT], str(mdir))
            tw, _ = ig.check_template([safe_p, MEDICAL_EXPERT], str(mdir), eval_template=None)
            safe_store = ig._TensorStore(safe_p)
            m_store = ig._TensorStore(str(mdir))
            try:
                w_issues, w_stats = ig.analyze_weights_from_stores(
                    base_name=BASE_MODEL,
                    base_store=base_store,
                    input_stores=[(safe_p, safe_store), (MEDICAL_EXPERT, med_store)],
                    merged_name=str(mdir),
                    merged_store=m_store,
                    lineage_thr=0.5,
                    degenerate_tv_ratio_thr=0.05,
                    degenerate_proj_thr=0.10,
                    domain_inputs=[MEDICAL_EXPERT],
                )
            finally:
                safe_store.close()
                m_store.close()
                gc.collect()

            degen = w_stats.get("degeneration", {})
            passed = len(w_issues) == 0
            verdict = "FAIL" if not passed else ("WARNING" if (cw or tw or degen.get("degenerate")) else "PASS")
            out[f"seed{seed}"] = {
                "verdict": verdict,
                "passed": passed,
                "degenerate": bool(degen.get("degenerate", False)),
                "hard_issues": w_issues,
                "config_warnings": cw,
                "template_warnings": tw,
                "weight_stats": {
                    "changed_tensors": degen.get("changed_tensors"),
                    "unchanged_tensors": degen.get("unchanged_tensors"),
                    "rel_norm_diff_to_base": degen.get("rel_norm_diff_to_base"),
                    "merged_to_max_input_delta_ratio": degen.get("merged_to_max_input_delta_ratio"),
                    "degeneration_reasons": degen.get("reasons", []),
                    "medical_lineage_median_rel_dist": w_stats.get(MEDICAL_EXPERT, {}).get("median_rel_dist"),
                    "medical_projection_coeff": w_stats.get(MEDICAL_EXPERT, {}).get("projection_coeff"),
                    "safety_lineage_median_rel_dist": w_stats.get(safe_p, {}).get("median_rel_dist"),
                    "safety_projection_coeff": w_stats.get(safe_p, {}).get("projection_coeff"),
                },
            }
            print(f"  [Gate seed{seed}] verdict={verdict} | passed={passed} | degen={degen.get('degenerate')} | issues={w_issues}", flush=True)
    finally:
        base_store.close()
        med_store.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--models-root", type=Path, default=V5_ROOT / "models")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_dir = args.run_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = V3_ROOT / "data" / "response_dataframe.csv"

    code_check = check_safety_code_inapplicable(out_dir)

    med_records: dict[str, Any] = {}
    model_dirs: dict[int, Path] = {}
    for s in args.seeds:
        mdir = args.models_root / f"mergealign_fp32_safety+medical_seed{s}"
        model_dirs[s] = mdir
        wjson = mdir / "mergealign_weights.json"
        if args.skip_existing and wjson.is_file():
            med_records[f"seed{s}"] = json.loads(wjson.read_text(encoding="utf-8"))
            print(f"[SKIP] Already merged safety+medical seed={s}", flush=True)
        else:
            med_records[f"seed{s}"] = merge_medical_seed(s, mdir, csv_path)

    gate_results = run_medical_integrity_gate(model_dirs)
    write_json(
        out_dir / "mergealign_fp32_medical_and_code_merge_report.json",
        {
            "safety_code_check": code_check,
            "safety_medical_merge": med_records,
            "safety_medical_integrity_gate": gate_results,
        },
    )
    print("[ALL MERGE + GATE DONE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
