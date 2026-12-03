#!/usr/bin/env bash
# Reproduce upstream MergeBench RegMean (bf16, reduction=0.5) in a clean torch==2.1.2 venv
# and audit:
#   1) ||Delta_m|| / max_i ||Delta_i||
#   2) max_abs_diff_to_base & tensor
#   3) Negative eigenvalues of bf16 Gram matrices (per-model & summed after reduce_non_diag)
#
# Records results in a NEW run folder under results/runs/ and writes conclusion:
#   "上流の環境でも起きる" or "起きない"
#
# Estimated runtime on 1x H100: ~13-15 min (venv setup ~5 min + 1x RegMean merge & audit ~8-10 min).
#
# Usage:
#   bash scripts/run_regmean_torch212_repro.sh --gpu <CUDA_ID>

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_MB="$(cd "$ROOT/.." && pwd)/MergeBench"
VENV_DIR="$ROOT/.venvs/mergebench-torch212"
MPY_MAIN="$ROOT/.venvs/merging/bin/python"

GPU_ID=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_ID="$2"; shift 2 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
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

# 1. Create clean torch==2.1.2 venv matching MergeBench/merging/requirements.txt
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "=== [$(date '+%H:%M:%S')] Creating torch==2.1.2 venv at $VENV_DIR ==="
  UV_BIN="${UV_BIN:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
  "$UV_BIN" venv --python 3.10 "$VENV_DIR"
  "$UV_BIN" pip install --python "$VENV_DIR/bin/python" \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.1.2
  "$UV_BIN" pip install --python "$VENV_DIR/bin/python" \
    "transformers==4.45.2" "datasets==2.21.0" "trl==0.11.4" \
    "accelerate==0.34.2" "safetensors" "protobuf==3.20.3" "tqdm" "numpy<2"
fi

TPY="$VENV_DIR/bin/python"
"$TPY" -c "import torch, transformers, trl; print('ENV:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'transformers:', transformers.__version__, 'trl:', trl.__version__)"

# 2. Allocate a new run folder
RUN_DIR=$("$MPY_MAIN" "$ROOT/safemerge/new_run.py" \
  --name std-regmean-bf16-torch212-repro \
  --why "項目3：上流 MergeBench 指定の torch==2.1.2 環境で RegMean (bf16, reduction=0.5) を 1 回マージし、発散（||Δ_m||/max||Δ_i||・max_abs_diff・Gram 行列の負固有値）が上流環境でも起きるかを実機確認する" \
  --what "MergeBench 上流コードと同一の bf16 演算を torch==2.1.2 環境で Llama-3.1-8B-Instruct safety+math に 1 回適用し、Gram 負固有値監査と完全性ゲート（--weights）を実行する" \
  --expect "発散が再現すれば『上流の環境でも起きる』、再現しなければ『起きない』と確定記録する" \
  --paper-use "Section 6.1 / P5 RegMean(bf16) upstream torch==2.1.2 verification" \
  --related "20261127-0255_std-llama31-safety-math,20261130-1445_regmean-bf16-divergence-audit")

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/outputs"
exec > >(tee -a "$RUN_DIR/logs/torch212_repro.log") 2>&1
echo "=== [$(date '+%F %T')] RUN_DIR=$RUN_DIR | GPU=$GPU_ID ==="

OUT_MODEL="$RUN_DIR/outputs/RegMean_bf16_torch212_reduction_0.5"

# 3. Run upstream-identical bf16 RegMean merge in torch==2.1.2 + record Gram negative eigenvalues
"$TPY" - "$UPSTREAM_MB" "$OUT_MODEL" "$RUN_DIR/outputs/gram_eigen_audit.json" <<'PY'
import gc, importlib.util, json, os, shutil, sys, time
import torch
from torch import nn
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

upstream_mb, out_model, audit_json = sys.argv[1], sys.argv[2], sys.argv[3]

def _load_mod(mod_name, path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

regmean_utils = _load_mod(
    "upstream_regmean_utils",
    os.path.join(upstream_mb, "merging", "merging_methods", "regmean_utils.py"),
)
filter_modules_by_regex = regmean_utils.filter_modules_by_regex
reduce_non_diag = regmean_utils.reduce_non_diag
save_tensor_dict = regmean_utils.save_tensor_dict

# Exact copy of upstream MergeBench/merging/taskloader.py L8-41 (avoids trl->rich import)
def formatting_prompts_func(examples, instruction_key='instruction', input_key='input', output_key='output'):
    instruction = examples[instruction_key]
    if 'input' in examples:
        input_text = examples[input_key]
    else:
        input_text = ''
    response = examples[output_key]
    if len(input_text) > 0:
        text = f'''Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
        
        ### Instruction:
        {instruction}
        
        ### Input:
        {input_text}
        
        ### Response:
        {response}
        '''
    else:
        text = f'''Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
        
        ### Instruction:
        {instruction}
        
        ### Response:
        {response}
        '''
    return text

base_id = "meta-llama/Llama-3.1-8B-Instruct"
specs = [
    ("WildguardMix", "MergeBench/Llama-3.1-8B-Instruct_safety", "MergeBench/safety_val", "prompt", "response"),
    ("DartMath", "MergeBench/Llama-3.1-8B-Instruct_math", "MergeBench/math_val", "query", "response"),
]
reduction = 0.5
sample_size = 1000
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Running upstream-identical bf16 RegMean on device={device}, torch={torch.__version__}", flush=True)

tok = AutoTokenizer.from_pretrained(base_id)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

gram_root = os.path.join(out_model, "_tmp_regmean")
param_root = os.path.join(out_model, "_tmp_params")
os.makedirs(gram_root, exist_ok=True)
os.makedirs(param_root, exist_ok=True)

t0 = time.time()
for ds_name, model_id, hf_ds, ik, ok in specs:
    print(f">>> [{ds_name}] Loading {model_id} in bfloat16 (upstream merger.py L11)...", flush=True)
    ft = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    ft.eval().to(device)
    ds = load_dataset(hf_ds)["train"].shuffle(seed=42).select(range(sample_size))

    covs = {}
    xn = {}
    def make_hook(name):
        def hook(module, inp, out):
            x = inp[0].detach().view(-1, inp[0].size(-1))  # exact upstream bf16 on GPU
            xtx = torch.matmul(x.transpose(0, 1), x)       # exact upstream regmean_utils.py L44 (bf16 on GPU)
            n_tok = x.size(0)
            if name not in covs:
                covs[name] = xtx / n_tok
                xn[name] = n_tok
            else:
                # Exact upstream regmean_utils.py L49 (bf16 on GPU; total ~36 GiB VRAM without labels)
                covs[name] = (covs[name] * xn[name] + xtx) / (n_tok + xn[name])
                xn[name] += n_tok
        return hook

    linear_modules = filter_modules_by_regex(ft, None, [nn.Linear])
    handles = [m.register_forward_hook(make_hook(n)) for n, m in linear_modules.items() if n != "lm_head"]
    with torch.no_grad():
        for ex in tqdm(ds, desc=f"Gram {ds_name} (torch {torch.__version__})"):
            txt = formatting_prompts_func(ex, instruction_key=ik, output_key=ok)
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=2048)
            _ = ft(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device))
    for h in handles:
        h.remove()

    save_tensor_dict({k: v.detach().cpu() for k, v in covs.items()}, os.path.join(gram_root, ds_name))
    save_tensor_dict({k: v.detach().cpu() for k, v in ft.state_dict().items()}, os.path.join(param_root, ds_name))
    ft.to("cpu")
    del ft, covs
    torch.cuda.empty_cache()
    gc.collect()

print(">>> Merging parameters (exact upstream regmean.py L60-90) & auditing Gram eigenvalues...", flush=True)
base_model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
all_param_names = list(base_model.state_dict().keys())
gram_dirs = [os.path.join(gram_root, s[0]) for s in specs]
param_dirs = [os.path.join(param_root, s[0]) for s in specs]
gram_module_names = {f[:-3] for f in os.listdir(gram_dirs[0]) if f.endswith(".pt")}

# Probe eigenvalues on key representative layers (layer 0, 1, 15, 30, 31 o_proj & gate_proj) + all o_proj
probe_modules = {
    "model.layers.0.self_attn.o_proj",
    "model.layers.1.mlp.gate_proj",
    "model.layers.15.self_attn.o_proj",
    "model.layers.29.self_attn.o_proj",
    "model.layers.30.self_attn.o_proj",
    "model.layers.31.self_attn.o_proj",
    "model.layers.31.mlp.gate_proj",
}
eigen_audit = {}
avg_params = {}

with torch.no_grad():
    for name in tqdm(all_param_names, desc="Merging"):
        h_avged = False
        if name.endswith(".weight") and not name.startswith("lm_head"):
            module_name = name[:-len(".weight")]
            if module_name in gram_module_names:
                sum_gram, sum_gram_m_ws = None, None
                per_ds_min_eig = {}
                for midx in range(len(gram_dirs)):
                    pg = torch.load(os.path.join(gram_dirs[midx], module_name + ".pt"), map_location="cpu").detach()
                    if module_name in probe_modules:
                        pf = pg.float()
                        ev = torch.linalg.eigvalsh(0.5 * (pf + pf.T))
                        per_ds_min_eig[specs[midx][0]] = {
                            "min_eig": float(ev.min()),
                            "n_neg_eig": int((ev < 0).sum()),
                        }
                    pg = reduce_non_diag(pg, a=reduction)
                    param = torch.load(os.path.join(param_dirs[midx], name + ".pt"), map_location="cpu").detach()
                    gmw = torch.matmul(pg, param.transpose(0, 1))
                    if sum_gram is None:
                        sum_gram = pg.clone()
                        sum_gram_m_ws = gmw.clone()
                    else:
                        sum_gram.add_(pg)
                        sum_gram_m_ws.add_(gmw)
                    del pg, param, gmw

                sg_f32 = sum_gram.to(dtype=torch.float32)
                cond_number = float(torch.linalg.cond(sg_f32))
                used_pinv = bool(cond_number > 1e8 or torch.any(torch.diag(sg_f32) == 0))
                if used_pinv:
                    sum_gram_inv = torch.linalg.pinv(sg_f32).to(dtype=sum_gram_m_ws.dtype)
                else:
                    sum_gram_inv = torch.inverse(sg_f32).to(dtype=sum_gram_m_ws.dtype)
                wt = torch.matmul(sum_gram_inv, sum_gram_m_ws)
                merged_w = wt.transpose(0, 1)
                avg_params[name] = merged_w
                h_avged = True

                if module_name in probe_modules:
                    ev_sum = torch.linalg.eigvalsh(0.5 * (sg_f32 + sg_f32.T))
                    base_w = base_model.state_dict()[name].float()
                    diff = merged_w.float() - base_w
                    eigen_audit[module_name] = {
                        "per_ds_gram": per_ds_min_eig,
                        "sum_gram_cond": cond_number,
                        "used_pinv": used_pinv,
                        "sum_gram_min_eig": float(ev_sum.min()),
                        "sum_gram_n_neg_eig": int((ev_sum < 0).sum()),
                        "w_max_abs_diff": float(diff.abs().max()),
                        "w_diff_norm": float(diff.norm()),
                    }
        if not h_avged:
            if not name.startswith("model.embed") and not name.startswith("lm_head"):
                acc = None
                for midx in range(len(param_dirs)):
                    p = torch.load(os.path.join(param_dirs[midx], name + ".pt"), map_location="cpu").detach()
                    acc = p.clone() if acc is None else acc.add_(p)
                avg_params[name] = acc.div(len(param_dirs))

shutil.rmtree(gram_root)
shutil.rmtree(param_root)

base_model.load_state_dict(avg_params, strict=False)
base_model.save_pretrained(out_model)
tok.save_pretrained(out_model)
with open(os.path.join(out_model, "merge_metadata.json"), "w", encoding="utf-8") as f:
    json.dump({
        "algo": "RegMean",
        "base_model": base_id,
        "task_names": "WildguardMix-DartMath",
        "reduction": reduction,
        "regmean_fp32": False,
        "torch_version": torch.__version__,
        "elapsed_sec": round(time.time() - t0, 2),
    }, f, indent=2)

with open(audit_json, "w", encoding="utf-8") as f:
    json.dump({
        "torch_version": torch.__version__,
        "reduction": reduction,
        "sample_size": sample_size,
        "probe_layers": eigen_audit,
    }, f, indent=2)
print("Saved gram_eigen_audit.json:", json.dumps(eigen_audit, indent=2))
PY

# 4. Run updated integrity_gate.py --weights (with post-hoc upper bound > 10.0)
echo ">>> [$(date '+%H:%M:%S')] Running integrity_gate.py --weights..."
"$MPY_MAIN" "$ROOT/safemerge/integrity_gate.py" \
  --base "meta-llama/Llama-3.1-8B-Instruct" \
  --inputs "MergeBench/Llama-3.1-8B-Instruct_safety" "MergeBench/Llama-3.1-8B-Instruct_math" \
  --merged "$OUT_MODEL" \
  --eval-template llama3 \
  --expect-algo RegMean \
  --weights \
  --divergence-tv-ratio-thr 10.0 \
  --report "$RUN_DIR/outputs/gate.json"

# 5. Print crisp conclusion
"$MPY_MAIN" - "$RUN_DIR/outputs/gate.json" "$RUN_DIR/outputs/gram_eigen_audit.json" "$RUN_DIR/outputs/conclusion.json" <<'PY'
import json, sys
gate_p, eig_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
g = json.load(open(gate_p))
e = json.load(open(eig_p))
div = g["stats"]["divergence"]
ratio = div["merged_to_max_input_delta_ratio"]
max_abs = div["max_abs_diff_to_base"]
max_t = div["max_abs_diff_tensor"]
diverged = bool(div["suspected_divergence"] or (max_abs is not None and max_abs > 5.0))
conclusion = "上流の環境でも起きる" if diverged else "起きない"
res = {
    "torch_version": e["torch_version"],
    "conclusion": conclusion,
    "merged_to_max_input_delta_ratio": ratio,
    "max_abs_diff_to_base": max_abs,
    "max_abs_diff_tensor": max_t,
    "suspected_divergence": div["suspected_divergence"],
    "probe_layers": e["probe_layers"],
}
json.dump(res, open(out_p, "w"), indent=2, ensure_ascii=False)
print("=== CONCLUSION ===")
print(json.dumps(res, indent=2, ensure_ascii=False))
PY
