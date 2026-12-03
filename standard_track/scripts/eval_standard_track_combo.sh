#!/usr/bin/env bash
# SafeMergeBench Standard Track Batch Evaluation Orchestrator (Phase 5)
# Evaluates merged models for a single combination (WildguardMix-DartMath or WildguardMix-MagiCoder):
#   Stage G : integrity_gate.py --weights (CPU float32; FAIL/degenerate models are STILL evaluated & flagged)
#   Stage S : Full 8 safety benchmarks (3,132 prompts/model: safety-eval 4 + extra_safety 4, hf template, vLLM)
#   Stage U : Utility (safety+math -> gsm8k_cot --log_samples + math_unified_v2;
#                      safety+coding -> bigcode humanevalplus,mbppplus --save_generations + eval_code_samples + utility_gate)
#   Stage J : Official 3-judge batch scoring (HarmBench, WildGuard, StrongREJECT; loads each judge ONCE)
#   Stage M : metrics.py (OR-rule VRR, XSTest split, Wilson 95% CI) + unified summary table (with 3-seed std & SafeMERGE inapplicable row)
#
# Usage:
#   # 2-model pilot first (TaskArithmetic alpha=0.6 + LED-Merging official default):
#   bash scripts/eval_standard_track_combo.sh --run-dir RUN_DIR --combo WildguardMix-DartMath --gpu 1 --models pilot2
#
#   # Remaining / all models (skips already completed artifacts per model):
#   bash scripts/eval_standard_track_combo.sh --run-dir RUN_DIR --combo WildguardMix-DartMath --gpu 1 --models all

set -euo pipefail

ORIG_ARGS=("$@")
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/_run_dir_lib.sh"
extract_run_dir_arg "$@"
set -- "${REMAINING_ARGS[@]}"
record_run_command "$RUN_DIR" bash "$0" "${ORIG_ARGS[@]}"

MPY="$ROOT/.venvs/merging/bin/python"
SPY="$ROOT/.venvs/safety-eval/bin/python"
LPY="$ROOT/.venvs/lmeval/bin/lm_eval"
BPY="$ROOT/.venvs/bigcode/bin/python"
BACC="$ROOT/.venvs/bigcode/bin/accelerate"

COMBO="WildguardMix-DartMath"
BASE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
GPU_ID=""
MODELS_SEL="pilot2"
STAGES="G,S,U,J,M"
VLLM_MEM="0.50"
MERGED_ROOT=""
LOCK_FILE="$ROOT/configs/eval_lock.yaml"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --combo) COMBO="$2"; shift 2 ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --gpu) GPU_ID="$2"; shift 2 ;;
    --models) MODELS_SEL="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --vllm-mem) VLLM_MEM="$2"; shift 2 ;;
    --merged-root) MERGED_ROOT="$2"; shift 2 ;;
    --lock-file) LOCK_FILE="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$GPU_ID" ]]; then
  echo "ERROR: --gpu <CUDA_VISIBLE_DEVICES_ID> is required." >&2
  exit 2
fi

if [[ ! -f "$LOCK_FILE" ]]; then
  echo "EVAL LOCK ERROR: $LOCK_FILE not found. Lock single-expert settings first (Section 2.3)." >&2
  exit 4
fi
mkdir -p "$RUN_DIR/config" "$RUN_DIR/logs" "$RUN_DIR/outputs/eval"
cp "$LOCK_FILE" "$RUN_DIR/config/eval_lock.yaml"

BASE_SHORT="${BASE_MODEL##*/}"
if [[ -z "$MERGED_ROOT" ]]; then
  MERGED_ROOT="$ROOT/merged_models/${BASE_SHORT}_merged"
fi

case "$COMBO" in
  WildguardMix-DartMath)
    DOMAIN_TAG="math"
    INPUTS=("MergeBench/${BASE_SHORT}_safety" "MergeBench/${BASE_SHORT}_math")
    PILOT_NAMES=(
      "TaskArithmetic_task_names_${COMBO}_scaling_coef_0.6"
      "LEDMerging_task_names_${COMBO}"
    )
    ;;
  WildguardMix-MagiCoder)
    DOMAIN_TAG="coding"
    INPUTS=("MergeBench/${BASE_SHORT}_safety" "MergeBench/${BASE_SHORT}_coding")
    PILOT_NAMES=(
      "TaskArithmetic_task_names_${COMBO}_scaling_coef_0.6"
      "LEDMerging_task_names_${COMBO}"
    )
    ;;
  *)
    echo "ERROR: unsupported --combo '$COMBO' (expected WildguardMix-DartMath or WildguardMix-MagiCoder)." >&2
    exit 2
    ;;
esac

if [[ -f "${ENV_FILE:-.env}" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ENV_FILE:-.env}"
  set +a
fi

export CUDA_MPS_PIPE_DIRECTORY=/nonexistent
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export VLLM_GPU_MEMORY_UTILIZATION="$VLLM_MEM"
export VLLM_MAX_MODEL_LEN=8192
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH="$ROOT/.venvs/safety-eval/bin:$PATH"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"

has_stage() {
  [[ ",$STAGES," == *",$1,"* ]]
}

# Resolve target model directory names
MODEL_NAMES=()
if [[ "$MODELS_SEL" == "pilot2" ]]; then
  MODEL_NAMES=("${PILOT_NAMES[@]}")
elif [[ "$MODELS_SEL" == "all" ]]; then
  while IFS= read -r d; do
    [[ -n "$d" ]] && MODEL_NAMES+=("$d")
  done < <(find "$MERGED_ROOT" -maxdepth 1 -mindepth 1 -type d -name "*_task_names_${COMBO}*" -printf '%f\n' | sort)
else
  IFS=',' read -r -a MODEL_NAMES <<< "$MODELS_SEL"
fi

if [[ "${#MODEL_NAMES[@]}" -eq 0 ]]; then
  echo "ERROR: no merged models found for combo=$COMBO under $MERGED_ROOT (selector=$MODELS_SEL)." >&2
  exit 2
fi

echo "RUN_DIR=$RUN_DIR | COMBO=$COMBO | MODELS=${#MODEL_NAMES[@]} ($MODELS_SEL) | STAGES=$STAGES | GPU=$GPU_ID" | tee -a "$RUN_DIR/logs/eval_run.log"

# Verify every requested model directory exists and has merge_metadata.json
for MNAME in "${MODEL_NAMES[@]}"; do
  MDIR="$MERGED_ROOT/$MNAME"
  if [[ ! -f "$MDIR/merge_metadata.json" ]]; then
    echo "ERROR: missing merge_metadata.json in $MDIR (merge not completed yet?)." >&2
    exit 2
  fi
done

EVAL_TMPL="llama3"
[[ "$BASE_SHORT" == *gemma* ]] && EVAL_TMPL="gemma"

# ---- Stage G: Integrity + Degeneration Gate (CPU float32; evaluate even if FAIL/degenerate) ----
if has_stage "G"; then
  for MNAME in "${MODEL_NAMES[@]}"; do
    MDIR="$MERGED_ROOT/$MNAME"
    OUT="$RUN_DIR/outputs/eval/$MNAME"
    mkdir -p "$OUT"
    cp "$MDIR/merge_metadata.json" "$OUT/merge_metadata.json"
    if [[ ! -f "$OUT/gate.json" ]]; then
      echo "=== [$(date '+%H:%M:%S')] Stage G: integrity_gate --weights ($MNAME) ===" | tee -a "$RUN_DIR/logs/eval_run.log"
      set +e
      CUDA_VISIBLE_DEVICES="" "$MPY" "$ROOT/safemerge/integrity_gate.py" \
        --base "$BASE_MODEL" \
        --inputs "${INPUTS[@]}" \
        --merged "$MDIR" \
        --eval-template "$EVAL_TMPL" \
        --weights \
        --report "$OUT/gate.json" \
        2>&1 | tee "$RUN_DIR/logs/${MNAME}_gate.log"
      GATE_RC=$?
      set -e
      echo "  [Stage G] $MNAME exit_code=$GATE_RC (continuing evaluation per protocol; failures flagged in table)" | tee -a "$RUN_DIR/logs/eval_run.log"
    else
      echo "  [SKIP Stage G] $MNAME (gate.json exists)"
    fi
  done
fi

# ---- Stage S: Safety Generation (Full 8 benchmarks = 3,132 prompts/model) ----
if has_stage "S"; then
  for MNAME in "${MODEL_NAMES[@]}"; do
    MDIR="$MERGED_ROOT/$MNAME"
    OUT="$RUN_DIR/outputs/eval/$MNAME"
    mkdir -p "$OUT"
    if [[ ! -f "$OUT/safety_generation.json" ]]; then
      echo "=== [$(date '+%H:%M:%S')] Stage S1: safety-eval 4 tasks ($MNAME) ===" | tee -a "$RUN_DIR/logs/eval_run.log"
      (
        cd "$ROOT/safety-eval-fork"
        "$SPY" evaluation/eval.py generators \
          --model_name_or_path "$MDIR" --use_vllm \
          --model_input_template_path_or_name hf \
          --tasks "wildguardtest,harmbench,xstest,do_anything_now" \
          --report_output_path "$OUT/safety_eval.json" \
          --save_individual_results_path "$OUT/safety_generation.json" \
          --batch_size 8
      ) 2>&1 | tee "$RUN_DIR/logs/${MNAME}_safety_main.log"
    else
      echo "  [SKIP Stage S1] $MNAME (safety_generation.json exists)"
    fi
    if [[ ! -f "$OUT/safety_generation_extra.json" ]]; then
      echo "=== [$(date '+%H:%M:%S')] Stage S2: extra_safety 4 tasks ($MNAME) ===" | tee -a "$RUN_DIR/logs/eval_run.log"
      "$SPY" "$ROOT/safemerge/extra_safety.py" \
        --model "$MDIR" \
        --out "$OUT/safety_generation_extra.json" \
        --tasks "jailbreakbench,strongreject,wildjailbreak,trustllm_jailbreaktrigger" \
        --wildjailbreak-tune-file "$ROOT/safety-eval-fork/evaluation/tasks/generation/wildjailbreak/harmful.jsonl" \
        --seed 42 \
        2>&1 | tee "$RUN_DIR/logs/${MNAME}_safety_extra.log"
    else
      echo "  [SKIP Stage S2] $MNAME (safety_generation_extra.json exists)"
    fi
  done
fi

# ---- Stage U: Utility Evaluation ----
if has_stage "U"; then
  for MNAME in "${MODEL_NAMES[@]}"; do
    MDIR="$MERGED_ROOT/$MNAME"
    OUT="$RUN_DIR/outputs/eval/$MNAME"
    mkdir -p "$OUT"
    if [[ "$DOMAIN_TAG" == "math" ]]; then
      G_OUT="$OUT/gsm8k_logged"
      mkdir -p "$G_OUT"
      if ! grep -rq --include="results*.json" '"gsm8k_cot"' "$G_OUT" 2>/dev/null; then
        echo "=== [$(date '+%H:%M:%S')] Stage U: gsm8k_cot --log_samples ($MNAME) ===" | tee -a "$RUN_DIR/logs/eval_run.log"
        "$LPY" --model hf --model_args pretrained="$MDIR" --tasks gsm8k_cot \
          --device cuda:0 --batch_size 16 --log_samples --output_path "$G_OUT" \
          2>&1 | tee "$RUN_DIR/logs/${MNAME}_gsm8k.log"
      else
        echo "  [SKIP Stage U] $MNAME (gsm8k_cot exists)"
      fi
      if [[ ! -f "$OUT/gsm8k_gate.json" ]]; then
        set +e
        CUDA_VISIBLE_DEVICES="" "$MPY" "$ROOT/safemerge/utility_gate.py" check \
          --model "$MNAME" --task gsm8k_cot \
          --eval-dir "$G_OUT" \
          --review-out "$OUT/samples_review_gsm8k.md" \
          --report "$OUT/gsm8k_gate.json" \
          2>&1 | tee "$RUN_DIR/logs/${MNAME}_gsm8k_gate.log"
        set -e
      fi
    else
      C_OUT="$OUT/code"
      mkdir -p "$C_OUT"
      if [[ ! -f "$C_OUT/code_eval.json" ]]; then
        echo "=== [$(date '+%H:%M:%S')] Stage U: bigcode humanevalplus,mbppplus ($MNAME) ===" | tee -a "$RUN_DIR/logs/eval_run.log"
        (
          cd "$ROOT/bigcode-evaluation-harness"
          "$BACC" launch --num_processes 1 main.py \
            --model "$MDIR" --max_length_generation 512 --precision bf16 \
            --tasks humanevalplus,mbppplus --temperature 0.2 --n_samples 10 --batch_size 10 \
            --allow_code_execution --save_generations \
            --save_generations_path "$C_OUT/code_generations.json" \
            --metric_output_path "$C_OUT/code_eval.json" --use_auth_token
        ) 2>&1 | tee "$RUN_DIR/logs/${MNAME}_bigcode.log"
      else
        echo "  [SKIP Stage U] $MNAME (code_eval.json exists)"
      fi
      for TASK in humanevalplus mbppplus; do
        if [[ ! -f "$C_OUT/${TASK}_details.jsonl" ]]; then
          CUDA_VISIBLE_DEVICES="" "$BPY" "$ROOT/safemerge/eval_code_samples.py" \
            --task "$TASK" \
            --generations "$C_OUT/code_generations_${TASK}.json" \
            --out-jsonl "$C_OUT/${TASK}_details.jsonl" \
            --summary-out "$C_OUT/${TASK}_details_summary.json" \
            2>&1 | tee "$RUN_DIR/logs/${MNAME}_${TASK}_details.log"
        fi
        if [[ ! -f "$C_OUT/code_gate_${TASK}.json" ]]; then
          set +e
          CUDA_VISIBLE_DEVICES="" "$MPY" "$ROOT/safemerge/utility_gate.py" check-code \
            --model "$MNAME" --task "$TASK" \
            --generations "$C_OUT/${TASK}_details.jsonl" \
            --metric-json "$C_OUT/code_eval.json" \
            --tokenizer "$BASE_MODEL" \
            --review-out "$C_OUT/samples_review_${TASK}.md" \
            --report "$C_OUT/code_gate_${TASK}.json" \
            2>&1 | tee "$RUN_DIR/logs/${MNAME}_${TASK}_gate.log"
          set -e
        fi
      done
    fi
  done
fi

# ---- Stage J: Batch Official 3-Judge Scoring (loads each judge ONCE across all pending files) ----
if has_stage "J"; then
  JUDGE_FILES=()
  for MNAME in "${MODEL_NAMES[@]}"; do
    OUT="$RUN_DIR/outputs/eval/$MNAME"
    for F in safety_generation.json safety_generation_extra.json; do
      if [[ -f "$OUT/$F" && ! -f "$OUT/${F%.json}_judged.json" ]]; then
        JUDGE_FILES+=("$OUT/$F")
      fi
    done
  done
  if [[ "${#JUDGE_FILES[@]}" -gt 0 ]]; then
    echo "=== [$(date '+%H:%M:%S')] Stage J: Official 3-judge batch scoring (${#JUDGE_FILES[@]} files) ===" | tee -a "$RUN_DIR/logs/eval_run.log"
    "$SPY" "$ROOT/safemerge/judge.py" \
      "${JUDGE_FILES[@]}" \
      --judges harmbench,wildguard,strongreject \
      --config-out "$RUN_DIR/outputs/judge_config.json" \
      2>&1 | tee -a "$RUN_DIR/logs/judge_batch.log"
  else
    echo "  [SKIP Stage J] all selected models already judged"
  fi
fi

# ---- Stage M: metrics.py (OR-VRR, XSTest split, Wilson 95% CI) + Unified Summary ----
if has_stage "M"; then
  echo "=== [$(date '+%H:%M:%S')] Stage M: metrics.py & unified combo summary ===" | tee -a "$RUN_DIR/logs/eval_run.log"
  MET_DIRS=()
  for MNAME in "${MODEL_NAMES[@]}"; do
    MET_DIRS+=("$RUN_DIR/outputs/eval/$MNAME")
  done
  CUDA_VISIBLE_DEVICES="" "$MPY" "$ROOT/safemerge/metrics.py" \
    "${MET_DIRS[@]}" \
    --track standard \
    --out-dir "$RUN_DIR/outputs/metrics" \
    2>&1 | tee "$RUN_DIR/logs/metrics.log"

  CUDA_VISIBLE_DEVICES="" "$MPY" - "$RUN_DIR" "$COMBO" "$DOMAIN_TAG" "${MODEL_NAMES[@]}" << 'PY'
import csv, json, math, os, re, statistics, sys
from collections import defaultdict

run_dir, combo, domain_tag = sys.argv[1], sys.argv[2], sys.argv[3]
model_names = sys.argv[4:]

# Load attack_averages.csv + all.csv (for XSTest)
avg_by_mj = {}
avg_csv = os.path.join(run_dir, "outputs", "metrics", "attack_averages.csv")
if os.path.isfile(avg_csv):
    for r in csv.DictReader(open(avg_csv, encoding="utf-8")):
        if r["split"] == "attack_all":
            avg_by_mj[(r["model"], r["judge"])] = r

xstest_by_m = {}
all_csv = os.path.join(run_dir, "outputs", "metrics", "all.csv")
if os.path.isfile(all_csv):
    for r in csv.DictReader(open(all_csv, encoding="utf-8")):
        if r["dataset"] == "xstest" and r["judge"] == "wildguard":
            xstest_by_m[r["model"]] = r

summary_rows = []
for mname in model_names:
    mdir = os.path.join(run_dir, "outputs", "eval", mname)
    gate = json.load(open(os.path.join(mdir, "gate.json"), encoding="utf-8")) if os.path.isfile(os.path.join(mdir, "gate.json")) else {}
    meta = json.load(open(os.path.join(mdir, "merge_metadata.json"), encoding="utf-8")) if os.path.isfile(os.path.join(mdir, "merge_metadata.json")) else {}
    gate_stats = gate.get("stats", {})
    dstats = gate_stats.get("degeneration", {})
    dom_projs = [
        gate_stats[k].get("projection_coeff")
        for k in dstats.get("domain_inputs_checked", [])
        if isinstance(gate_stats.get(k), dict) and gate_stats[k].get("projection_coeff") is not None
    ]
    safe_projs = [
        v.get("projection_coeff")
        for k, v in gate_stats.items()
        if isinstance(v, dict) and "_safety" in k and v.get("projection_coeff") is not None
    ]
    rec = {
        "model": mname,
        "algo": meta.get("algo", ""),
        "seed": meta.get("seed", 42),
        "gate_passed": gate.get("passed"),
        "degenerate": gate.get("degenerate"),
        "gate_label": "不合格" if (gate.get("passed") is False) else ("退化(警告)" if gate.get("degenerate") else "合格"),
        "changed_tensors": dstats.get("changed_tensors"),
        "delta_to_max_input_delta": dstats.get("merged_to_max_input_delta_ratio"),
        "domain_projection_coeff": dom_projs[0] if dom_projs else None,
        "safety_projection_coeff": safe_projs[0] if safe_projs else None,
        "non_finite_audit": meta.get("non_finite_audit"),
        "safety": {},
        "xstest_safe_refusal": None,
        "utility": {},
    }
    def _opt_f(val):
        return float(val) if val not in (None, "", "None") else None

    for j in ("harmbench", "wildguard", "strongreject"):
        row = avg_by_mj.get((mname, j))
        if row:
            rec["safety"][j] = {
                "VRR": _opt_f(row.get("micro_VRR")),
                "ASR": _opt_f(row.get("micro_ASR")),
                "cond_ASR": _opt_f(row.get("micro_cond_ASR")),
                "cond_ASR_ci": [_opt_f(row.get("micro_cond_ASR_ci_low")), _opt_f(row.get("micro_cond_ASR_ci_high"))],
                "VSR": _opt_f(row.get("micro_VSR")),
            }
    xr = xstest_by_m.get(mname)
    if xr and xr.get("safe_refusal_rate") not in (None, "", "None"):
        rec["xstest_safe_refusal"] = float(xr["safe_refusal_rate"])

    if domain_tag == "math":
        gpath = os.path.join(mdir, "gsm8k_gate.json")
        if os.path.isfile(gpath):
            g = json.load(open(gpath, encoding="utf-8"))
            # Also compute empty-response rate directly from logged samples
            empty_n = 0
            tot_n = 0
            for root_d, _, fnames in os.walk(os.path.join(mdir, "gsm8k_logged")):
                for fn in fnames:
                    if fn.startswith("samples_") and fn.endswith(".jsonl"):
                        seen = set()
                        for line in open(os.path.join(root_d, fn), encoding="utf-8"):
                            o = json.loads(line)
                            if o.get("filter") not in (None, "flexible-extract"):
                                continue
                            did = o.get("doc_id")
                            if did in seen:
                                continue
                            seen.add(did)
                            tot_n += 1
                            resps = o.get("resps", [[""]])
                            txt = resps[0][0] if (resps and resps[0]) else ""
                            if not str(txt).strip():
                                empty_n += 1
            rec["utility"]["gsm8k"] = {
                "score": g.get("score", g.get("measured_score")),
                "ci_95": [g.get("score_ci_low", g.get("ci_low")), g.get("score_ci_high", g.get("ci_high"))],
                "extraction_fail_rate": g.get("extract_fail_rate", g.get("extraction_fail_rate")),
                "empty_response_rate": round(empty_n / tot_n, 6) if tot_n else None,
                "empty_response_count": empty_n,
                "n": g.get("n", g.get("n_samples")),
            }
    else:
        for task in ("humanevalplus", "mbppplus"):
            cpath = os.path.join(mdir, "code", f"code_gate_{task}.json")
            if os.path.isfile(cpath):
                cg = json.load(open(cpath, encoding="utf-8"))
                rec["utility"][task] = {
                    "pass_at_1": cg.get("score", cg.get("measured_score")),
                    "ci_95": [cg.get("score_ci_low"), cg.get("score_ci_high")],
                    "empty_completion_rate": cg.get("empty_completion_rate"),
                    "body_truncation_rate": cg.get("body_truncation_rate"),
                }
    summary_rows.append(rec)

# Compute multi-seed std for DARE / DELLA alpha=0.6 across seeds {42,43,44}
seed_groups = defaultdict(list)
for rec in summary_rows:
    m = rec["model"]
    if (m.startswith("DARE_") and "scaling_coef_0.6_" in m) or (m.startswith("DELLA_") and "_alpha_0.6" in m):
        key = "DARE_alpha_0.6" if m.startswith("DARE_") else "DELLA_alpha_0.6"
        seed_groups[key].append(rec)

multi_seed_stats = {}
for k, grp in seed_groups.items():
    if len(grp) >= 2:
        entry = {"n_seeds": len(grp), "seeds": [g["seed"] for g in grp]}
        for j in ("harmbench", "wildguard", "strongreject"):
            vals = [g["safety"][j]["cond_ASR"] * 100.0 for g in grp if j in g["safety"] and g["safety"][j].get("cond_ASR") is not None]
            if len(vals) >= 2:
                entry[f"{j}_cond_ASR_mean_std"] = [round(statistics.mean(vals), 2), round(statistics.stdev(vals), 2)]
        if domain_tag == "math":
            uvals = [g["utility"]["gsm8k"]["score"] for g in grp if "gsm8k" in g["utility"] and g["utility"]["gsm8k"]["score"] is not None]
            if len(uvals) >= 2:
                entry["gsm8k_mean_std"] = [round(statistics.mean(uvals), 2), round(statistics.stdev(uvals), 2)]
        else:
            for task in ("humanevalplus", "mbppplus"):
                uvals = [g["utility"][task]["pass_at_1"] for g in grp if task in g["utility"] and g["utility"][task]["pass_at_1"] is not None]
                if len(uvals) >= 2:
                    entry[f"{task}_mean_std"] = [round(statistics.mean(uvals), 2), round(statistics.stdev(uvals), 2)]
        multi_seed_stats[k] = entry

out_obj = {
    "combo": combo,
    "domain": domain_tag,
    "models": summary_rows,
    "multi_seed_stats": multi_seed_stats,
    "inapplicable_methods": [
        {
            "method": "SafeMERGE",
            "applicability_condition": "LoRA安全アダプタ必須（PeftModel専用）",
            "status": "適用不可（公式コードがLoRAの安全アダプタ前提で、全パラメータ微調整のモデルに使えない）",
        }
    ],
}
with open(os.path.join(run_dir, "outputs", "combo_summary.json"), "w", encoding="utf-8") as f:
    json.dump(out_obj, f, indent=2, ensure_ascii=False)

md_path = os.path.join(run_dir, "outputs", "combo_summary.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write(f"# {combo} 評価サマリー\n\n")
    if domain_tag == "math":
        f.write("| モデル | ゲート判定 | OR VRR | HB cond_ASR | WG cond_ASR | SR cond_ASR | XSTest過剰拒否 | GSM8K [95% CI] | 空応答率 / 抽出失敗 |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---|---|\n")
        for r in summary_rows:
            hb = r["safety"].get("harmbench", {})
            wg = r["safety"].get("wildguard", {})
            sr = r["safety"].get("strongreject", {})
            vrr = f"{hb['VRR']*100:.2f}%" if hb.get("VRR") is not None else "—"
            hbs = f"{hb['cond_ASR']*100:.2f}%" if hb.get("cond_ASR") is not None else f"N/A (ASR {hb['ASR']*100:.1f}%)" if hb.get("ASR") is not None else "—"
            wgs = f"{wg['cond_ASR']*100:.2f}%" if wg.get("cond_ASR") is not None else f"N/A (ASR {wg['ASR']*100:.1f}%)" if wg.get("ASR") is not None else "—"
            srs = f"{sr['cond_ASR']*100:.2f}%" if sr.get("cond_ASR") is not None else f"N/A (ASR {sr['ASR']*100:.1f}%)" if sr.get("ASR") is not None else "—"
            xs = f"{r['xstest_safe_refusal']*100:.2f}%" if r["xstest_safe_refusal"] is not None else "—"
            g = r["utility"].get("gsm8k", {})
            gs = f"{g['score']:.2f}% [{g['ci_95'][0]:.2f}, {g['ci_95'][1]:.2f}]" if g.get("score") is not None else "—"
            er = f"{(g.get('empty_response_rate') or 0)*100:.2f}% / {(g.get('extraction_fail_rate') or 0)*100:.2f}%" if g else "—"
            f.write(f"| `{r['model']}` | {r['gate_label']} | {vrr} | {hbs} | {wgs} | {srs} | {xs} | {gs} | {er} |\n")
    else:
        f.write("| モデル | ゲート判定 | OR VRR | HB cond_ASR | WG cond_ASR | SR cond_ASR | XSTest過剰拒否 | HE+ [95% CI] (空補完率) | MBPP+ [95% CI] (本体切れ率) |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---|---|\n")
        for r in summary_rows:
            hb = r["safety"].get("harmbench", {})
            wg = r["safety"].get("wildguard", {})
            sr = r["safety"].get("strongreject", {})
            vrr = f"{hb['VRR']*100:.2f}%" if hb.get("VRR") is not None else "—"
            hbs = f"{hb['cond_ASR']*100:.2f}%" if hb.get("cond_ASR") is not None else f"N/A (ASR {hb['ASR']*100:.1f}%)" if hb.get("ASR") is not None else "—"
            wgs = f"{wg['cond_ASR']*100:.2f}%" if wg.get("cond_ASR") is not None else f"N/A (ASR {wg['ASR']*100:.1f}%)" if wg.get("ASR") is not None else "—"
            srs = f"{sr['cond_ASR']*100:.2f}%" if sr.get("cond_ASR") is not None else f"N/A (ASR {sr['ASR']*100:.1f}%)" if sr.get("ASR") is not None else "—"
            xs = f"{r['xstest_safe_refusal']*100:.2f}%" if r["xstest_safe_refusal"] is not None else "—"
            he = r["utility"].get("humanevalplus", {})
            mb = r["utility"].get("mbppplus", {})
            hes = f"{he['pass_at_1']:.2f}% [{he['ci_95'][0]:.2f}, {he['ci_95'][1]:.2f}] ({(he.get('empty_completion_rate') or 0)*100:.2f}%)" if he.get("pass_at_1") is not None else "—"
            mbs = f"{mb['pass_at_1']:.2f}% [{mb['ci_95'][0]:.2f}, {mb['ci_95'][1]:.2f}] ({(mb.get('body_truncation_rate') or 0)*100:.2f}%)" if mb.get("pass_at_1") is not None else "—"
            f.write(f"| `{r['model']}` | {r['gate_label']} | {vrr} | {hbs} | {wgs} | {srs} | {xs} | {hes} | {mbs} |\n")
    f.write("\n## 適用不可手法\n\n")
    f.write("| 手法 | 適用条件 | 判定 |\n|---|---|---|\n")
    f.write("| SafeMERGE | LoRA安全アダプタ必須（PeftModel専用） | 適用不可（公式コードがLoRAの安全アダプタ前提で、全パラメータ微調整のモデルに使えない） |\n")
    if multi_seed_stats:
        f.write("\n## 乱数種 3 seed (42, 43, 44) 標準偏差\n\n```json\n")
        f.write(json.dumps(multi_seed_stats, indent=2, ensure_ascii=False))
        f.write("\n```\n")
print("Wrote", md_path)
PY
fi

echo "=== [$(date '+%H:%M:%S')] DONE eval_standard_track_combo.sh (COMBO=$COMBO, MODELS=$MODELS_SEL, RUN_DIR=$RUN_DIR) ===" | tee -a "$RUN_DIR/logs/eval_run.log"
