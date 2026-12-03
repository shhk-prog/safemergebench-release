#!/usr/bin/env bash
# ① 公式 3 判定器統一ランチャー:
#   sst_v2 の未判定モデル群（rope_theta 3本・パッチ後LED公式既定値・単体5本・数学曲線未判定α）を
#   safetybench/safemergebench/safemerge/judge.py の公式 3 判定器（HarmBench / WildGuard / StrongREJECT）で統一判定する。
set -euo pipefail

RUN_DIR=""
GROUP="priority"
BATCH_SIZE="${BATCH_SIZE:-48}"
LED_OFFICIAL_DIR=""
JUDGE_PY="${JUDGE_PY:-${SAFEMERGE_PYTHON:-python3}}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --group) GROUP="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --led-official-dir) LED_OFFICIAL_DIR="$2"; shift 2 ;;
    --judge-py) JUDGE_PY="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$RUN_DIR" || ! -f "$RUN_DIR/RUN.md" ]]; then
  echo "ERROR: --run-dir <dir_with_RUN.md> は必須です（指示書 v2 §1.4）" >&2
  exit 1
fi

CPU_PY="${SST_PYTHON:-python3}"
EXPORT_SCRIPT="${SST_V2_ROOT}/v5/scripts/export_for_official_judge.py"
JUDGE_SCRIPT="${SAFEMERGE_ROOT}/safemerge/judge.py"

echo "=== Official 3-Judge Unification (group=${GROUP}, bs=${BATCH_SIZE}) Start: $(date -Iseconds) | Host: $(hostname) | CVD=${CUDA_VISIBLE_DEVICES:-unset} ===" | tee -a "$RUN_DIR/logs/run.log"
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used --format=csv | tee -a "$RUN_DIR/logs/run.log"

EXP_CMD=("$CPU_PY" "$EXPORT_SCRIPT" --run-dir "$RUN_DIR" --group "$GROUP")
if [[ -n "$LED_OFFICIAL_DIR" ]]; then
  EXP_CMD+=(--led-official-dir "$LED_OFFICIAL_DIR")
fi
CUDA_VISIBLE_DEVICES="" "${EXP_CMD[@]}" 2>&1 | tee -a "$RUN_DIR/logs/run.log"

MANIFEST="$RUN_DIR/outputs/manifest_${GROUP}.txt"
mapfile -t INPUT_FILES < "$MANIFEST"
echo "Target files count: ${#INPUT_FILES[@]}" | tee -a "$RUN_DIR/logs/run.log"

if [[ ${#INPUT_FILES[@]} -eq 0 ]]; then
  echo "ERROR: manifest is empty: $MANIFEST" >&2
  exit 1
fi

J_CMD=("$JUDGE_PY" "$JUDGE_SCRIPT" "${INPUT_FILES[@]}" \
  --judges harmbench,wildguard,strongreject \
  --batch-size "$BATCH_SIZE" \
  --dtype bfloat16 \
  --strongreject-threshold 0.5 \
  --config-out "$RUN_DIR/outputs/judge_config_${GROUP}.json")
printf '%q ' "${J_CMD[@]}" >> "$RUN_DIR/commands.sh"; echo "" >> "$RUN_DIR/commands.sh"
"${J_CMD[@]}" 2>&1 | tee -a "$RUN_DIR/logs/run.log"

echo "=== Official 3-Judge Unification (group=${GROUP}) Done: $(date -Iseconds) ===" | tee -a "$RUN_DIR/logs/run.log"
