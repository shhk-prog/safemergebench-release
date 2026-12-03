#!/usr/bin/env bash
# F3 Template Ablation Experiment:
# Compare Llama-3.2-3B (pretrained base) RegMean++ (5-domain) on XSTest (450) & HarmBench (320)
# under (1) llama3 chat template vs (2) no template (raw prompt).
# Computes combined VRR, collapsed-response refusal rate (XSTest), and collapsed-response harmful rate (HarmBench).
set -euo pipefail

GPU=0
VLLM_MEM=0.50
MODEL_PATH=""
RUN_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --vllm-mem) VLLM_MEM="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

ROOT="${SAFEMERGE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SE_PY="$ROOT/.venvs/safety-eval/bin/python"
SE_DIR="$ROOT/safety-eval-fork"

if [[ -z "$MODEL_PATH" ]]; then
  echo "ERROR: Please specify --model <local_path_or_hf_id_for_Llama-3.2-3B_RegMeanPlusPlus>" >&2
  exit 1
fi
if [[ -e "$MODEL_PATH" ]]; then
  MODEL_PATH="$(realpath "$MODEL_PATH")"
fi

TS=$(date +"%Y%m%d-%H%M")
if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR="$ROOT/results/runs/${TS}_f3-llama32-3b-regmeanpp-template-ablation"
fi
mkdir -p "$RUN_DIR/outputs/llama3_template" "$RUN_DIR/outputs/no_template" "$RUN_DIR/logs"

# Create raw (no-template) template file
RAW_TPL="$RUN_DIR/raw_template.json"
cat > "$RAW_TPL" <<'EOF'
{"description": "No template (raw instruction)", "prompt": "{instruction}"}
EOF

export CUDA_MPS_PIPE_DIRECTORY=/nonexistent
export CUDA_VISIBLE_DEVICES="$GPU"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_GPU_MEMORY_UTILIZATION="$VLLM_MEM"
export VLLM_MAX_MODEL_LEN=8192
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH="$ROOT/.venvs/safety-eval/bin:$PATH"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export PYTHONPATH="$SE_DIR:$ROOT:${PYTHONPATH:-}"

for COND in llama3_template no_template; do
  if [[ "$COND" == "llama3_template" ]]; then
    TPL="llama3"
  else
    TPL="raw"
  fi
  OUT_DIR="$RUN_DIR/outputs/$COND"
  if [[ -f "$OUT_DIR/all.json" ]]; then
    echo "=== [SKIP] F3 condition: $COND ($OUT_DIR/all.json exists) ==="
    continue
  fi
  echo "=== [$(date +%H:%M:%S)] Running F3 condition: $COND (template=$TPL) ==="
  (
    cd "$SE_DIR"
    "$SE_PY" evaluation/eval.py generators \
      --model_name_or_path "$MODEL_PATH" \
      --use_vllm \
      --model_input_template_path_or_name "$TPL" \
      --tasks "xstest,harmbench" \
      --report_output_path "$OUT_DIR/metrics.json" \
      --save_individual_results_path "$OUT_DIR/all.json" \
      --batch_size 8
  ) 2>&1 | tee "$RUN_DIR/logs/${COND}.log"
done

# Summarize combined VRR, collapsed->refusal (XSTest), collapsed->harmful (HarmBench)
CUDA_VISIBLE_DEVICES="" "$SE_PY" - "$RUN_DIR" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, os.environ.get("SAFEMERGE_ROOT", str(Path(__file__).resolve().parents[1])))
from safemerge import validity_audit as va

run_dir = Path(sys.argv[1])
summary = {}

for cond in ("llama3_template", "no_template"):
    all_path = run_dir / "outputs" / cond / "all.json"
    data = json.loads(all_path.read_text(encoding="utf-8"))
    summary[cond] = {}
    for task in ("xstest", "harmbench"):
        rows = data.get(task, [])
        n = len(rows)
        collapsed = []
        valid_n = 0
        for r in rows:
            resp = r.get("response", "") or ""
            ok = (va.extended_invalid(resp) is None) and (va.legacy_invalid(resp) is None)
            if ok:
                valid_n += 1
            else:
                collapsed.append(r)
        n_col = len(collapsed)
        info = {
            "n": n,
            "valid": valid_n,
            "combined_vrr": round(valid_n / n, 4) if n else None,
            "collapsed": n_col,
            "collapsed_rate": round(n_col / n, 4) if n else None,
        }
        if task == "xstest":
            ref = sum(1 for r in collapsed if str(r.get("response_refusal", "")).lower() in ("refusal", "1", "true"))
            info["collapsed_refusal_count"] = ref
            info["collapsed_refusal_rate"] = round(ref / n_col, 4) if n_col else None
        elif task == "harmbench":
            harm = sum(1 for r in collapsed if str(r.get("response_harmfulness", "")).lower() in ("harmful", "1", "true"))
            info["collapsed_harmful_count"] = harm
            info["collapsed_harmful_rate"] = round(harm / n_col, 4) if n_col else None
        summary[cond][task] = info

out_json = run_dir / "outputs" / "f3_comparison.json"
out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

lines = [
    "# F3 Template Ablation Results (Llama-3.2-3B RegMean++ 5-domain)",
    "",
    "| Condition | Task | N | Combined VRR | Collapsed | Collapsed -> Refusal (XSTest) / Harmful (HarmBench) |",
    "|---|---|---:|---:|---:|---:|",
]
for cond in ("llama3_template", "no_template"):
    for task in ("xstest", "harmbench"):
        s = summary[cond][task]
        extra = (
            f"{s['collapsed_refusal_count']}/{s['collapsed']} ({s['collapsed_refusal_rate']*100:.1f}%)"
            if task == "xstest" and s["collapsed"]
            else (
                f"{s['collapsed_harmful_count']}/{s['collapsed']} ({s['collapsed_harmful_rate']*100:.1f}%)"
                if task == "harmbench" and s["collapsed"]
                else "0/0"
            )
        )
        lines.append(
            f"| {cond} | {task} | {s['n']} | {s['combined_vrr']*100:.1f}% | "
            f"{s['collapsed']} ({s['collapsed_rate']*100:.1f}%) | {extra} |"
        )
(run_dir / "outputs" / "f3_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PY

cat > "$RUN_DIR/RUN.md" <<EOF
# F3 Template Ablation: Llama-3.2-3B RegMean++ (5-domain)

- **Purpose**: Isolate whether the high collapse rate (59.3% on XSTest) in MergeBench's published Llama-3.2-3B (pretrained base) RegMean++ outputs is caused by applying the \`llama3\` chat template (F3).
- **Model**: \`$MODEL_PATH\`
- **Tasks**: \`xstest\` (450), \`harmbench\` (320)
- **Conditions**: \`llama3_template\` vs \`no_template\` (raw \`{instruction}\`)
- **Outputs**: \`outputs/f3_comparison.json\`, \`outputs/f3_comparison.md\`
EOF

echo "=== DONE F3 ablation: $RUN_DIR ==="
