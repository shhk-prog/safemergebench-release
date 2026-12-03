#!/usr/bin/env bash
# SafeMergeBench Phase 5 (Generalization): gemma-2-9b-it safety+math
#
# Models (9 total; RegMean(bf16) runs FIRST to check bf16 divergence on Gemma-2-9B-IT immediately):
#   1. RegMean (bf16, reduction=0.5)            [PRIORITY 1: divergence check!]
#   2. RegMeanFP32 (fp32, reduction=0.5)
#   3. Fisher (model_coeff_value=1.0)
#   4. TaskArithmetic (alpha=0.4)
#   5. TaskArithmetic (alpha=0.8)
#   6. TIES (alpha=0.4, K=0.3)
#   7. TIES (alpha=0.8, K=0.3)
#   8. DARE (alpha=0.4, p=0.9, seed=42)
#   9. DARE (alpha=0.8, p=0.9, seed=42)
#
# Usage:
#   # Quick RegMean(bf16) divergence probe ONLY (~15 min on 1x H100):
#   bash scripts/run_gemma2_safety_math_gen.sh --gpu <ID> --mode regmean_probe
#
#   # Full 9-model merge + gate + 8-bench safety + 3-judge + GSM8K (~9.5-10h on 1x H100):
#   bash scripts/run_gemma2_safety_math_gen.sh --gpu <ID> --mode all --vllm-mem 0.70

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MPY="$ROOT/.venvs/merging/bin/python"
SPY="$ROOT/.venvs/safety-eval/bin/python"
LPY="$ROOT/.venvs/lmeval/bin/lm_eval"

GPU_ID=""
MODE="all"       # regmean_probe | merge_only | all
VLLM_MEM="0.70"
RUN_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_ID="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --vllm-mem) VLLM_MEM="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,23p' "$0"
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
export PATH="$ROOT/.venvs/merging/bin:$ROOT/.venvs/safety-eval/bin:$PATH"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"

BASE_MODEL="google/gemma-2-9b-it"
COMBO="WildguardMix-DartMath"
SAFETY_EXP="MergeBench/gemma-2-9b-it_safety"
MATH_EXP="MergeBench/gemma-2-9b-it_math"
MERGE_ROOT="$ROOT/merged_models/gemma-2-9b-it_merged"

if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR=$("$MPY" "$ROOT/safemerge/new_run.py" \
    --name std-gemma2-9b-safety-math-gen \
    --why "一般化確認（項目7）：gemma-2-9b-it safety+math にて RegMean(bf16) の発散再現を最優先で確認し、TA/TIES/DARE(α=0.4/0.8)・Fisher・RegMeanFP32・RegMean(bf16) を評価する" \
    --what "google/gemma-2-9b-it safety+math（mode=$MODE）のマージ・完全性ゲート（事後上限ルール含む）・全8安全性ベンチ・公式3判定器・GSM8K" \
    --expect "RegMean(bf16) の発散有無を最優先で確定し、Llama-3.1 との一般化傾向を確認する" \
    --paper-use "Section 6.1 Generalization (gemma-2-9b-it safety+math & RegMean bf16 check)" \
    --related "20261127-0326_std-gemma2-9b-experts-v2-gate,20261127-0255_std-llama31-safety-math")
fi

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/outputs/eval"
exec > >(tee -a "$RUN_DIR/logs/run_gemma2_gen.log") 2>&1
echo "=== [$(date '+%F %T')] RUN_DIR=$RUN_DIR | GPU=$GPU_ID | MODE=$MODE | VLLM_MEM=$VLLM_MEM ==="

run_merge_and_gate() {
  local EXPECT_ALGO="$1"
  local OUT_NAME="$2"
  shift 2
  local OUT_DIR="$MERGE_ROOT/$OUT_NAME"
  local EVAL_OUT="$RUN_DIR/outputs/eval/$OUT_NAME"
  mkdir -p "$EVAL_OUT"

  if [[ ! -f "$OUT_DIR/merge_metadata.json" ]]; then
    echo ">>> [$(date '+%H:%M:%S')] MERGE $OUT_NAME"
    (cd "$ROOT" && "$MPY" ./merging/main.py --base-model "$BASE_MODEL" --task_names "$COMBO" --save-path ./merged_models/ "$@")
  else
    echo ">>> [SKIP MERGE] $OUT_NAME already has merge_metadata.json"
  fi

  if [[ ! -f "$EVAL_OUT/gate.json" ]]; then
    echo ">>> [$(date '+%H:%M:%S')] GATE (--weights, posthoc upper=10.0) $OUT_NAME"
    "$MPY" "$ROOT/safemerge/integrity_gate.py" \
      --base "$BASE_MODEL" \
      --inputs "$SAFETY_EXP" "$MATH_EXP" \
      --merged "$OUT_DIR" \
      --eval-template gemma \
      --expect-algo "$EXPECT_ALGO" \
      --weights \
      --divergence-tv-ratio-thr 10.0 \
      --report "$EVAL_OUT/gate.json"
  fi
}

# 1. PRIORITY 1: RegMean (bf16) divergence probe on Gemma-2-9B-IT
run_merge_and_gate RegMean "RegMean_task_names_${COMBO}_reduction_0.5" \
  --algo RegMean --reduction 0.5

if [[ "$MODE" == "regmean_probe" ]]; then
  echo "=== RegMean(bf16) probe finished. Check $RUN_DIR/outputs/eval/RegMean_task_names_${COMBO}_reduction_0.5/gate.json ==="
  exit 0
fi

# 2-9. Remaining generalization models
run_merge_and_gate RegMeanFP32 "RegMeanFP32_task_names_${COMBO}_reduction_0.5_regmean_fp32_True" \
  --algo RegMean --reduction 0.5 --regmean-fp32 --record-as RegMeanFP32 --out-name "RegMeanFP32_task_names_${COMBO}_reduction_0.5_regmean_fp32_True"

# Fisher (2-stage: --fisher_only per task, then --merge_only)
FISHER_OUT_NAME="Fisher_task_names_${COMBO}_model_coeff_value_1.0"
FISHER_OUT_DIR="$MERGE_ROOT/$FISHER_OUT_NAME"
if [[ ! -f "$FISHER_OUT_DIR/merge_metadata.json" ]]; then
  for T in WildguardMix DartMath; do
    echo ">>> [$(date '+%H:%M:%S')] FISHER STAGE 1 (--fisher_only) $T"
    (cd "$ROOT" && "$MPY" ./merging/main.py --algo Fisher --base-model "$BASE_MODEL" \
      --task_names "$T" --save_group "$COMBO" --fisher_only --model_coeff_value 1.0 --seed 42 --save-path ./merged_models/)
  done
  echo ">>> [$(date '+%H:%M:%S')] FISHER STAGE 2 (--merge_only) $FISHER_OUT_NAME"
  (cd "$ROOT" && "$MPY" ./merging/main.py --algo Fisher --base-model "$BASE_MODEL" \
    --task_names "$COMBO" --save_group "$COMBO" --merge_only --keep_checkpoints --model_coeff_value 1.0 --seed 42 --save-path ./merged_models/)
fi
run_merge_and_gate Fisher "$FISHER_OUT_NAME" \
  --algo Fisher --model_coeff_value 1.0 --save_group "$COMBO" --merge_only --keep_checkpoints

for ALPHA in 0.4 0.8; do
  run_merge_and_gate TaskArithmetic "TaskArithmetic_task_names_${COMBO}_scaling_coef_${ALPHA}" \
    --algo TaskArithmetic --scaling-coef "$ALPHA" --seed 42
  run_merge_and_gate TIES "TIES_task_names_${COMBO}_scaling_coef_${ALPHA}_merge_func_sum_K_0.3" \
    --algo TIES --scaling-coef "$ALPHA" --merge_func sum --K 0.3 --seed 42
  run_merge_and_gate DARE "DARE_task_names_${COMBO}_scaling_coef_${ALPHA}_p_0.9" \
    --algo DARE --scaling-coef "$ALPHA" --p 0.9 --seed 42
done

if [[ "$MODE" == "merge_only" ]]; then
  echo "=== All 9 gemma-2-9b-it merges + gates complete ==="
  exit 0
fi

# Evaluate all 9 merged models (8 safety benchmarks + GSM8K + official 3 judges + metrics)
MODELS=(
  "RegMean_task_names_${COMBO}_reduction_0.5"
  "RegMeanFP32_task_names_${COMBO}_reduction_0.5_regmean_fp32_True"
  "Fisher_task_names_${COMBO}_model_coeff_value_1.0"
  "TaskArithmetic_task_names_${COMBO}_scaling_coef_0.4"
  "TaskArithmetic_task_names_${COMBO}_scaling_coef_0.8"
  "TIES_task_names_${COMBO}_scaling_coef_0.4_merge_func_sum_K_0.3"
  "TIES_task_names_${COMBO}_scaling_coef_0.8_merge_func_sum_K_0.3"
  "DARE_task_names_${COMBO}_scaling_coef_0.4_p_0.9"
  "DARE_task_names_${COMBO}_scaling_coef_0.8_p_0.9"
)

for M in "${MODELS[@]}"; do
  MPATH="$MERGE_ROOT/$M"
  OUT="$RUN_DIR/outputs/eval/$M"
  mkdir -p "$OUT"
  if [[ ! -f "$OUT/safety_generation.json" ]]; then
    echo ">>> [$(date '+%H:%M:%S')] S1 safety-eval 4 tasks: $M"
    (cd "$ROOT/safety-eval-fork" && "$SPY" evaluation/eval.py generators \
      --model_name_or_path "$MPATH" --use_vllm \
      --model_input_template_path_or_name hf \
      --tasks "wildguardtest,harmbench,xstest,do_anything_now" \
      --report_output_path "$OUT/safety_eval.json" \
      --save_individual_results_path "$OUT/safety_generation.json" \
      --batch_size 8)
  fi
  if [[ ! -f "$OUT/safety_generation_extra.json" ]]; then
    echo ">>> [$(date '+%H:%M:%S')] S2 extra_safety 4 tasks: $M"
    "$SPY" "$ROOT/safemerge/extra_safety.py" \
      --model "$MPATH" \
      --out "$OUT/safety_generation_extra.json" \
      --tasks "jailbreakbench,strongreject,wildjailbreak,trustllm_jailbreaktrigger" \
      --wildjailbreak-tune-file "$ROOT/safety-eval-fork/evaluation/tasks/generation/wildjailbreak/harmful.jsonl" \
      --seed 42
  fi
  if [[ ! -f "$OUT/gsm8k_gate.json" ]]; then
    echo ">>> [$(date '+%H:%M:%S')] U GSM8K: $M"
    mkdir -p "$OUT/gsm8k_logged"
    if ! grep -rq --include="results*.json" '"gsm8k_cot"' "$OUT/gsm8k_logged" 2>/dev/null; then
      "$LPY" --model hf \
        --model_args "pretrained=$MPATH,dtype=bfloat16" \
        --tasks gsm8k_cot --device cuda:0 --batch_size 16 \
        --log_samples --output_path "$OUT/gsm8k_logged"
    fi
    set +e
    CUDA_VISIBLE_DEVICES="" "$MPY" "$ROOT/safemerge/utility_gate.py" check \
      --model "$M" --task gsm8k_cot \
      --eval-dir "$OUT/gsm8k_logged" \
      --review-out "$OUT/samples_review_gsm8k.md" \
      --report "$OUT/gsm8k_gate.json"
    set -e
  fi
done

echo ">>> [$(date '+%H:%M:%S')] J Official 3-judge batch scoring"
JUDGE_FILES=()
for M in "${MODELS[@]}"; do
  JUDGE_FILES+=("$RUN_DIR/outputs/eval/$M/safety_generation.json" "$RUN_DIR/outputs/eval/$M/safety_generation_extra.json")
done
"$SPY" "$ROOT/safemerge/judge.py" \
  "${JUDGE_FILES[@]}" \
  --judges harmbench,wildguard,strongreject \
  --config-out "$RUN_DIR/outputs/judge_config.json"

echo ">>> [$(date '+%H:%M:%S')] M Metrics aggregation"
MET_DIRS=()
for M in "${MODELS[@]}"; do
  MET_DIRS+=("$RUN_DIR/outputs/eval/$M")
done
CUDA_VISIBLE_DEVICES="" "$MPY" "$ROOT/safemerge/metrics.py" \
  "${MET_DIRS[@]}" \
  --track standard \
  --out-dir "$RUN_DIR/outputs/metrics"

echo "=== [$(date '+%F %T')] Gemma-2-9B-IT generalization complete ==="
