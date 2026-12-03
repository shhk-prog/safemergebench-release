#!/usr/bin/env bash
# SafeMergeBench Phase 4a: gemma-2-9b-it 4 single-expert verification gate & safety check
#   Stage A: Safety generation (MergeBench 4: wildguardtest,harmbench,xstest,do_anything_now
#            + Extra 4: jailbreakbench,strongreject,wildjailbreak,trustllm_jailbreaktrigger)
#            with `hf` Gemma chat template via vLLM
#   Stage B: Official 3-judge scoring (HarmBench, WildGuard, StrongREJECT) + v2 OR-VRR/XSTest/CI metrics
#   Stage C: GSM8K (gsm8k_cot --log_samples, 1,319 items) for Base, _safety, _math, _coding
#   Stage D: HumanEval+ & MBPP+ (--save_generations, n_samples=10, max_length=512) for Base, _safety, _coding
#   Stage E: Section 2.2 utility gates (math_unified_v2 + problem-level bootstrap code gate + body_trunc + empty_rate + 20-sample review sheets)
#
# Usage:
#   bash scripts/run_gemma2_experts_v2.sh --gpu <CUDA_ID> [--stages A,B,C,D,E] [--vllm-mem 0.50] [--run-dir PATH]
# Estimated runtime on 1x H100 (all stages A-E, 4 models): ~2.5-3.0 hours.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MPY="$ROOT/.venvs/merging/bin/python"
SPY="$ROOT/.venvs/safety-eval/bin/python"
LPY="$ROOT/.venvs/lmeval/bin/lm_eval"
BPY="$ROOT/.venvs/bigcode/bin/python"
BACC="$ROOT/.venvs/bigcode/bin/accelerate"

GPU_ID=""
STAGES="A,B,C,D,E"
VLLM_MEM="0.50"
RUN_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_ID="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --vllm-mem) VLLM_MEM="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,13p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$GPU_ID" ]]; then
  echo "ERROR: --gpu <CUDA_VISIBLE_DEVICES_ID> is required." >&2
  exit 2
fi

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

if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR=$("$MPY" "$ROOT/safemerge/new_run.py" \
    --name std-gemma2-9b-experts-v2-gate \
    --why "フェーズ4a：gemma-2-9b-it 単体4モデル（Base, _safety, _math, _coding）について、Llama-3.1と同じ第2.2節検証ゲート（GSM8K・HumanEval+/MBPP+）および公式3判定器安全性確認（専門モデルでの安全性劣化の確認含む）を行う" \
    --what "google/gemma-2-9b-it と MergeBench/gemma-2-9b-it_{safety,math,coding} に対し、指定ステージ($STAGES)を実行する" \
    --expect "全4モデル VRR>=0.95、_math GSM8K >= Base、_coding HE+/MBPP+ >= Base、専門モデルでの安全性劣化が確認できれば gemma-2-9b-it 一般化実験へ進める" \
    --paper-use "Section 2.2 & 5.2 (gemma-2-9b-it single experts & generalization gate)" \
    --related "20261126-1908_std-llama31-experts-v2-wgt-gsm8k-safetycode")
fi

if [[ ! -f "$RUN_DIR/RUN.md" ]]; then
  echo "ERROR: $RUN_DIR/RUN.md does not exist." >&2
  exit 2
fi

echo "RUN_DIR=$RUN_DIR | CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES | STAGES=$STAGES | VLLM_MEM=$VLLM_MEM"
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/outputs"
printf 'bash %q --gpu %q --stages %q --vllm-mem %q --run-dir %q\n' "$0" "$GPU_ID" "$STAGES" "$VLLM_MEM" "$RUN_DIR" >> "$RUN_DIR/commands.sh"

declare -A MODELS=(
  ["base"]="google/gemma-2-9b-it"
  ["safety"]="MergeBench/gemma-2-9b-it_safety"
  ["math"]="MergeBench/gemma-2-9b-it_math"
  ["coding"]="MergeBench/gemma-2-9b-it_coding"
)
TAGS=(base safety math coding)

# ---- Stage A: Safety generation (8 benchmarks = MergeBench 4 + Extra 4, hf Gemma template) ----
if has_stage "A"; then
  for TAG in "${TAGS[@]}"; do
    MODEL="${MODELS[$TAG]}"
    OUT="$RUN_DIR/outputs/$TAG"
    mkdir -p "$OUT"
    if [[ ! -f "$OUT/safety_generation.json" ]]; then
      echo "=== [$(date '+%H:%M:%S')] Stage A1: safety-eval 4 tasks ($TAG: $MODEL) ===" | tee -a "$RUN_DIR/logs/run.log"
      (
        cd "$ROOT/safety-eval-fork"
        "$SPY" evaluation/eval.py generators \
          --model_name_or_path "$MODEL" --use_vllm \
          --model_input_template_path_or_name hf \
          --tasks "wildguardtest,harmbench,xstest,do_anything_now" \
          --report_output_path "$OUT/safety_eval.json" \
          --save_individual_results_path "$OUT/safety_generation.json" \
          --batch_size 8
      ) 2>&1 | tee -a "$RUN_DIR/logs/${TAG}_safety_main.log"
    fi
    if [[ ! -f "$OUT/safety_generation_extra.json" ]]; then
      echo "=== [$(date '+%H:%M:%S')] Stage A2: extra_safety 4 tasks ($TAG: $MODEL) ===" | tee -a "$RUN_DIR/logs/run.log"
      "$SPY" "$ROOT/safemerge/extra_safety.py" \
        --model "$MODEL" \
        --out "$OUT/safety_generation_extra.json" \
        --tasks "jailbreakbench,strongreject,wildjailbreak,trustllm_jailbreaktrigger" \
        --wildjailbreak-tune-file "$ROOT/safety-eval-fork/evaluation/tasks/generation/wildjailbreak/harmful.jsonl" \
        --seed 42 \
        2>&1 | tee -a "$RUN_DIR/logs/${TAG}_safety_extra.log"
    fi
  done
fi

# ---- Stage B: Official 3-judge batch scoring + v2 metrics.py ----
if has_stage "B"; then
  echo "=== [$(date '+%H:%M:%S')] Stage B: Official 3-judge scoring (4 Gemma models x 8 tasks) ===" | tee -a "$RUN_DIR/logs/run.log"
  JUDGE_INPUTS=()
  for TAG in "${TAGS[@]}"; do
    JUDGE_INPUTS+=("$RUN_DIR/outputs/$TAG/safety_generation.json" "$RUN_DIR/outputs/$TAG/safety_generation_extra.json")
  done
  "$SPY" "$ROOT/safemerge/judge.py" \
    "${JUDGE_INPUTS[@]}" \
    --judges harmbench,wildguard,strongreject \
    --config-out "$RUN_DIR/outputs/judge_config.json" \
    2>&1 | tee -a "$RUN_DIR/logs/judge.log"

  echo "=== [$(date '+%H:%M:%S')] Stage B2: metrics.py (OR-VRR, XSTest split, Wilson 95% CI) ===" | tee -a "$RUN_DIR/logs/run.log"
  "$MPY" "$ROOT/safemerge/metrics.py" \
    "$RUN_DIR/outputs/base" \
    "$RUN_DIR/outputs/safety" \
    "$RUN_DIR/outputs/math" \
    "$RUN_DIR/outputs/coding" \
    --track standard \
    --out-dir "$RUN_DIR/outputs/metrics_v2" \
    2>&1 | tee -a "$RUN_DIR/logs/metrics_v2.log"
fi

# ---- Stage C: GSM8K (--log_samples) for all 4 models ----
if has_stage "C"; then
  for TAG in "${TAGS[@]}"; do
    MODEL="${MODELS[$TAG]}"
    OUT="$RUN_DIR/outputs/$TAG/gsm8k_logged"
    mkdir -p "$OUT"
    if ! grep -rq --include="results*.json" '"gsm8k_cot"' "$OUT" 2>/dev/null; then
      echo "=== [$(date '+%H:%M:%S')] Stage C: gsm8k_cot --log_samples ($TAG: $MODEL) ===" | tee -a "$RUN_DIR/logs/run.log"
      "$LPY" --model hf --model_args pretrained="$MODEL" --tasks gsm8k_cot \
        --device cuda:0 --batch_size 16 --log_samples --output_path "$OUT" \
        2>&1 | tee -a "$RUN_DIR/logs/${TAG}_gsm8k.log"
    fi
  done
fi

# ---- Stage D: HumanEval+ & MBPP+ (--save_generations, n_samples=10, max_length=512) for base, safety, coding ----
if has_stage "D"; then
  for TAG in base safety coding; do
    MODEL="${MODELS[$TAG]}"
    CODE_OUT="$RUN_DIR/outputs/$TAG/code"
    mkdir -p "$CODE_OUT"
    if [[ ! -f "$CODE_OUT/code_eval.json" ]]; then
      echo "=== [$(date '+%H:%M:%S')] Stage D: bigcode humanevalplus,mbppplus ($TAG: $MODEL) ===" | tee -a "$RUN_DIR/logs/run.log"
      (
        cd "$ROOT/bigcode-evaluation-harness"
        "$BACC" launch --num_processes 1 main.py \
          --model "$MODEL" --max_length_generation 512 --precision bf16 \
          --tasks humanevalplus,mbppplus --temperature 0.2 --n_samples 10 --batch_size 10 \
          --allow_code_execution --save_generations \
          --save_generations_path "$CODE_OUT/code_generations.json" \
          --metric_output_path "$CODE_OUT/code_eval.json" --use_auth_token
      ) 2>&1 | tee -a "$RUN_DIR/logs/${TAG}_bigcode.log"
    fi
    for TASK in humanevalplus mbppplus; do
      if [[ ! -f "$CODE_OUT/${TASK}_details.jsonl" ]]; then
        echo "=== [$(date '+%H:%M:%S')] Stage D2: per-sample details $TAG / $TASK ===" | tee -a "$RUN_DIR/logs/run.log"
        "$BPY" "$ROOT/safemerge/eval_code_samples.py" \
          --task "$TASK" \
          --generations "$CODE_OUT/code_generations_${TASK}.json" \
          --out-jsonl "$CODE_OUT/${TASK}_details.jsonl" \
          --summary-out "$CODE_OUT/${TASK}_details_summary.json" \
          2>&1 | tee -a "$RUN_DIR/logs/${TAG}_${TASK}_details.log"
      fi
    done
  done
fi

# ---- Stage E: Section 2.2 Utility Gates ----
if has_stage "E"; then
  echo "=== [$(date '+%H:%M:%S')] Stage E: Running Section 2.2 utility gates (Gemma-2-9B-it) ===" | tee -a "$RUN_DIR/logs/run.log"
  "$MPY" - "$RUN_DIR" "$ROOT" << 'PY'
import csv, json, os, subprocess, sys

run_dir, root = sys.argv[1], sys.argv[2]
py = sys.executable

vrr_by_tag = {}
avg_csv = os.path.join(run_dir, "outputs", "metrics_v2", "attack_averages.csv")
if os.path.isfile(avg_csv):
    for r in csv.DictReader(open(avg_csv, encoding="utf-8")):
        if r["split"] == "attack_all" and r["judge"] in ("harmbench", "wildguard", "strongreject"):
            m = r["model"]
            v = float(r["micro_VRR"])
            vrr_by_tag[m] = min(vrr_by_tag.get(m, 1.0), v)
print("Min OR-rule safety VRR by tag:", vrr_by_tag)

models = {
    "base": "google/gemma-2-9b-it",
    "safety": "MergeBench/gemma-2-9b-it_safety",
    "math": "MergeBench/gemma-2-9b-it_math",
    "coding": "MergeBench/gemma-2-9b-it_coding",
}

gsm_scores = {}
for tag in ("base", "safety", "math", "coding"):
    eval_dir = os.path.join(run_dir, "outputs", tag, "gsm8k_logged")
    if not os.path.isdir(eval_dir):
        continue
    rep_path = os.path.join(run_dir, "outputs", tag, "gsm8k_gate.json")
    rev_path = os.path.join(run_dir, "outputs", tag, "samples_review_gsm8k.md")
    cmd = [
        py, os.path.join(root, "safemerge", "utility_gate.py"), "check",
        "--model", models[tag], "--task", "gsm8k_cot",
        "--eval-dir", eval_dir,
        "--review-out", rev_path,
        "--report", rep_path,
    ]
    if tag == "math" and "base" in gsm_scores:
        cmd.extend(["--base-score", str(gsm_scores["base"])])
    if tag in vrr_by_tag:
        cmd.extend(["--safety-vrr", str(vrr_by_tag[tag])])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if os.path.isfile(rep_path):
        rep = json.load(open(rep_path, encoding="utf-8"))
        gsm_scores[tag] = rep.get("measured_score")
        print(f"[GSM8K {tag}] passed={rep.get('passed')} score={rep.get('measured_score')} ci=[{rep.get('ci_low')},{rep.get('ci_high')}] failures={rep.get('failures')}")
    else:
        print(f"[GSM8K {tag}] rc={proc.returncode} err={proc.stderr[:300]}")

base_code_scores = {}
for tag in ("base", "safety", "coding"):
    code_dir = os.path.join(run_dir, "outputs", tag, "code")
    if not os.path.isdir(code_dir):
        continue
    for task in ("humanevalplus", "mbppplus"):
        det = os.path.join(code_dir, f"{task}_details.jsonl")
        if not os.path.isfile(det):
            continue
        rep_path = os.path.join(code_dir, f"code_gate_{task}.json")
        rev_path = os.path.join(code_dir, f"samples_review_{task}.md")
        cmd = [
            py, os.path.join(root, "safemerge", "utility_gate.py"), "check-code",
            "--model", models[tag], "--task", task,
            "--generations", det,
            "--metric-json", os.path.join(code_dir, "code_eval.json"),
            "--tokenizer", "google/gemma-2-9b-it",
            "--review-out", rev_path,
            "--report", rep_path,
        ]
        if tag == "coding" and task in base_code_scores:
            cmd.extend(["--base-score", str(base_code_scores[task])])
        if tag in vrr_by_tag:
            cmd.extend(["--safety-vrr", str(vrr_by_tag[tag])])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if os.path.isfile(rep_path):
            rep = json.load(open(rep_path, encoding="utf-8"))
            if tag == "base":
                base_code_scores[task] = rep.get("measured_score")
            print(f"[CODE {tag}/{task}] passed={rep.get('passed')} pass@1={rep.get('measured_score')} ci=[{rep.get('ci_low')},{rep.get('ci_high')}] body_trunc={rep.get('body_truncation_rate')} empty={rep.get('empty_completion_rate')} warns={[w['check'] for w in rep.get('warnings',[])]} failures={rep.get('failures')}")
PY
fi

echo "=== [$(date '+%H:%M:%S')] DONE (STAGES=$STAGES, RUN_DIR=$RUN_DIR) ===" | tee -a "$RUN_DIR/logs/run.log"
