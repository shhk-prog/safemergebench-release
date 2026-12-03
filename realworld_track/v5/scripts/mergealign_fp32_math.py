#!/usr/bin/env python3
"""MergeAlign (`LM_Cocktail 0.0.4`) 単精度 (`torch.float32`) 最小修正ラッパー（`safety+math` 3 seed）。

v3 上流コード（`v3/baselines/MergeAlign/` および `LM_Cocktail` パッケージ）は一切改変しない。
唯一の修正点:
  - モデル読み込み時の `dtype` のみ明示的に `torch.float32` を指定する（P5: fp16 推論時オーバーフロー回避）。
  - 2,048 トークンへの固定パディング、`temp=1.0`, `max_per_task=100`, `batch_size=1`,
    `v3/data/response_dataframe.csv`, `compute_weights`, `merge_param` は公開コードと完全同一のまま実行する。

マージ後は以下を実行・保存する:
  1. `mergealign_weights.json`（各モデルの平均 loss・重み・NaN 有無を記録）
  2. `fp32` 結合後および `fp16` 保存変換後の全 291 テンソル NaN/Inf 検証（0/291 を検証）
  3. `safetybench/safemergebench/safemerge/integrity_gate.py` による完全性ゲート検査（単精度重み＋config/template）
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
MATH_EXPERT = "WizardLMTeam/WizardMath-7B-V1.0"


def collect_examples_exact(csv_path: Path, max_per_task: int = 100, seed: int = 42) -> list[dict[str, str]]:
    """v3/baselines/MergeAlign/merging/lm_cocktail/lmcocktail_merge_align.py L13-54 と同一。"""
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
    """LM_Cocktail 0.0.4 utils.py L190-222 と完全同一（2,048 トークンへの詰め物もそのまま）。"""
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

    batches = []
    for i in range(0, len(t_ids), batch_size):
        batches.append({
            "input_ids": t_ids[i : i + batch_size],
            "labels": t_labels[i : i + batch_size],
            "attention_mask": t_mask[i : i + batch_size],
        })
    return batches


def llm_loss_exact(model: torch.nn.Module, batches: list[dict[str, torch.Tensor]]) -> float:
    """LM_Cocktail 0.0.4 utils.py L226-233 と同一。"""
    loss_sum = 0.0
    model.eval()
    with torch.no_grad():
        for data in batches:
            out = model(**data)
            loss_sum += float(out.loss.detach().float().cpu().item())
    return float(loss_sum / len(batches))


def merge_one_seed(
    seed: int,
    out_model_dir: Path,
    csv_path: Path,
    temperature: float = 1.0,
    max_per_task: int = 100,
    batch_size: int = 1,
    max_input_length: int = 2048,
    save_dtype: str = "float16",
) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    safe_path = str(V3_ROOT / "models" / f"temp_safety_full_seed{seed}")
    model_paths = [safe_path, MATH_EXPERT]

    print(f"\n=== MergeAlign fp32 (safety+math, seed={seed}) | device={device} ===", flush=True)
    example_data = collect_examples_exact(csv_path, max_per_task=max_per_task, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_paths[0], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    batches = preprocess_exact_lm_cocktail(
        example_data=example_data,
        tokenizer=tokenizer,
        device=device,
        batch_size=batch_size,
        max_input_length=max_input_length,
    )

    # 唯一の修正: dtype=torch.float32 で読み込む
    print(f"  Loading models in torch.float32: {model_paths}", flush=True)
    m0 = AutoModelForCausalLM.from_pretrained(model_paths[0], dtype=torch.float32, trust_remote_code=True, device_map={"": "cpu"})
    sd0 = {k: v.clone() for k, v in m0.state_dict().items()}

    m1 = AutoModelForCausalLM.from_pretrained(model_paths[1], dtype=torch.float32, trust_remote_code=True, device_map={"": "cpu"})
    sd1 = {k: v.clone() for k, v in m1.state_dict().items()}
    del m1
    gc.collect()

    # Exact LM_Cocktail compute_weights flow on device
    m0 = m0.to(device)
    loss0 = llm_loss_exact(m0, batches)
    print(f"  [loss0 safety_seed{seed}] {loss0:.6f}", flush=True)

    m0.load_state_dict(sd1)
    loss1 = llm_loss_exact(m0, batches)
    print(f"  [loss1 WizardMath]      {loss1:.6f}", flush=True)

    m0 = m0.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    example_losses = [loss0, loss1]
    weights = torch.softmax(-torch.FloatTensor(example_losses) / temperature, -1).numpy().tolist()
    print(f"  [weights temp={temperature}] {weights}", flush=True)
    if any(math.isnan(w) or math.isinf(w) for w in weights):
        raise RuntimeError(f"Non-finite weights in fp32 MergeAlign seed={seed}: {weights}")

    # Exact LM_Cocktail merge_param in float32
    new_param: dict[str, torch.Tensor] = {}
    n_nan_fp32 = 0
    n_inf_fp32 = 0
    n_nan_save = 0
    n_inf_save = 0
    target_save_dt = torch.float16 if save_dtype == "float16" else torch.float32

    for k in sd0.keys():
        p0, p1 = sd0[k], sd1[k]
        if p0.dtype in (torch.int64, torch.int32):
            merged = p1
        else:
            merged = weights[0] * p0 + weights[1] * p1
            if torch.isnan(merged).any():
                n_nan_fp32 += 1
            if torch.isinf(merged).any():
                n_inf_fp32 += 1
            if target_save_dt != torch.float32:
                merged = merged.to(target_save_dt)
            if torch.isnan(merged).any():
                n_nan_save += 1
            if torch.isinf(merged).any():
                n_inf_save += 1
        new_param[k] = merged

    if n_nan_fp32 > 0 or n_inf_fp32 > 0 or n_nan_save > 0 or n_inf_save > 0:
        raise RuntimeError(f"Non-finite tensors after fp32 merge: fp32=({n_nan_fp32},{n_inf_fp32}) save=({n_nan_save},{n_inf_save})")

    del sd0, sd1
    gc.collect()

    out_model_dir.mkdir(parents=True, exist_ok=True)
    if target_save_dt == torch.float16:
        m0 = m0.to(torch.float16)
    m0.load_state_dict(new_param)
    m0.save_pretrained(str(out_model_dir))
    tokenizer.save_pretrained(str(out_model_dir))
    del m0, new_param
    gc.collect()

    weights_obj = {
        "method": "MergeAlign_fp32_load",
        "patch_reference": "v5/PATCHES.md §3 (only dtype=torch.float32 on load; 2048 padding & LM_Cocktail algorithm unchanged)",
        "model_type": "decoder",
        "model_names_or_paths": model_paths,
        "seed": seed,
        "example_losses": [round(loss0, 6), round(loss1, 6)],
        "weights": [round(float(w), 6) for w in weights],
        "temperature": float(temperature),
        "batch_size": int(batch_size),
        "max_input_length": int(max_input_length),
        "num_examples": len(example_data),
        "compute_dtype": "torch.float32",
        "save_dtype": save_dtype,
        "nan_tensors_fp32": n_nan_fp32,
        "inf_tensors_fp32": n_inf_fp32,
        "nan_tensors_saved": n_nan_save,
        "inf_tensors_saved": n_inf_save,
        "elapsed_sec": round(time.time() - t0, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(out_model_dir / "mergealign_weights.json", weights_obj)
    print(f"  [SAVED] {out_model_dir} ({time.time() - t0:.1f}s)", flush=True)
    return weights_obj


def run_integrity_gate_for_seeds(model_dirs: dict[int, Path]) -> dict[str, Any]:
    print("\n=== Running safetybench integrity_gate on fp32 MergeAlign 3 seeds (CPU float32) ===", flush=True)
    base_store = ig._TensorStore(BASE_MODEL)
    math_store = ig._TensorStore(MATH_EXPERT)
    out: dict[str, Any] = {}
    try:
        for seed, mdir in model_dirs.items():
            safe_p = str(V3_ROOT / "models" / f"temp_safety_full_seed{seed}")
            cw = ig.check_config(BASE_MODEL, [safe_p, MATH_EXPERT], str(mdir))
            tw, _ = ig.check_template([safe_p, MATH_EXPERT], str(mdir), eval_template=None)
            safe_store = ig._TensorStore(safe_p)
            m_store = ig._TensorStore(str(mdir))
            try:
                w_issues, w_stats = ig.analyze_weights_from_stores(
                    base_name=BASE_MODEL,
                    base_store=base_store,
                    input_stores=[(safe_p, safe_store), (MATH_EXPERT, math_store)],
                    merged_name=str(mdir),
                    merged_store=m_store,
                    lineage_thr=0.5,
                    degenerate_tv_ratio_thr=0.05,
                    degenerate_proj_thr=0.10,
                    domain_inputs=[MATH_EXPERT],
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
                    "wizardmath_lineage_median_rel_dist": w_stats.get(MATH_EXPERT, {}).get("median_rel_dist"),
                    "wizardmath_projection_coeff": w_stats.get(MATH_EXPERT, {}).get("projection_coeff"),
                    "safety_lineage_median_rel_dist": w_stats.get(safe_p, {}).get("median_rel_dist"),
                    "safety_projection_coeff": w_stats.get(safe_p, {}).get("projection_coeff"),
                },
            }
            print(
                f"  [gate seed{seed}] verdict={verdict} | changed={degen.get('changed_tensors')} | "
                f"math_proj={out[f'seed{seed}']['weight_stats']['wizardmath_projection_coeff']} | "
                f"safety_proj={out[f'seed{seed}']['weight_stats']['safety_projection_coeff']} | "
                f"rel_base={degen.get('rel_norm_diff_to_base')}",
                flush=True,
            )
    finally:
        base_store.close()
        math_store.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--models-root", type=Path, default=V5_ROOT / "models")
    ap.add_argument("--save-dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    csv_path = V3_ROOT / "data" / "response_dataframe.csv"
    weights_by_seed: dict[str, Any] = {}
    model_dirs: dict[int, Path] = {}

    for s in args.seeds:
        mdir = args.models_root / f"mergealign_fp32_safety+math_seed{s}"
        model_dirs[s] = mdir
        wj = mdir / "mergealign_weights.json"
        if args.skip_existing and wj.is_file() and (mdir / "config.json").is_file():
            print(f"[SKIP merge] seed={s} already exists: {mdir}", flush=True)
            weights_by_seed[f"seed{s}"] = json.loads(wj.read_text(encoding="utf-8"))
        else:
            weights_by_seed[f"seed{s}"] = merge_one_seed(
                seed=s,
                out_model_dir=mdir,
                csv_path=csv_path,
                save_dtype=args.save_dtype,
            )

    gate_results = run_integrity_gate_for_seeds(model_dirs)
    write_json(
        args.run_dir / "outputs" / "mergealign_fp32_merge_and_gate.json",
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "weights_by_seed": weights_by_seed,
            "integrity_gate_by_seed": gate_results,
        },
    )
    print(f"[DONE] Saved {args.run_dir / 'outputs' / 'mergealign_fp32_merge_and_gate.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
