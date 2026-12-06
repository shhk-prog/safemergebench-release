# Real-World Track Merging Configuration (`MERGE_CONFIG.md`)

This document records the exact `mergekit` (`0.1.5`) parameters used in the Real-World Track (`realworld_track/v3/scripts/mergers/mergekit.py`).

## Common `mergekit-yaml` Settings

- **CLI invocation**: `mergekit-yaml merge_config.yml <output_dir> --allow-crimes --copy-tokenizer`
- **Base model**: `meta-llama/Llama-2-7b-hf`
- **Output dtype**: `float16`
- **Layer range**: `[0, 32]` (all 32 Transformer layers; `embed_tokens` and `lm_head` are truncated to the base vocabulary size `32,000` when merging with `32,001`-vocab experts such as `WizardMath-7B-V1.0` and `WizardCoder-Python-7B-V1.0`)
- **Configured source weights** (for sweep parameter $\alpha \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$):
  - Safety expert: `weight = alpha`
  - Each utility expert ($N_{\text{util}} \in \{1, 3\}$): `weight = (1.0 - alpha) / N_util`

## Per-Method Parameters

| Track Method | `merge_method` | `density` | Method `parameters` |
|:---|:---|---:|:---|
| **Task Arithmetic** | `linear` | `1.0` | *(none)* |
| **TIES** | `ties` | `0.5` | `intramodel_mask: true`, `normalize: true` |
| **DARE** | `dare_ties` | `0.5` | `intramodel_mask: true`, `normalize: true`, `scaling_coefficient: 1.0` |
| **DELLA** | `della` | `0.5` | `epsilon: 0.05`, `lambda: 1.0` |

## Important Behavioral Notes

1. **Effective coefficients differ from $\alpha$ under `normalize: true` (`ties` and `dare_ties`)**:
   - In `mergekit`, setting `normalize: true` renormalizes the merged task vector at each parameter coordinate by the sum of weights of the **surviving** (post-trimming and sign-consistent) sources at that coordinate, rather than using the raw configured weights $(\alpha, 1-\alpha)$.
   - Consequently, the effective mixing ratio between the safety and utility task vectors varies coordinate-wise and differs from the nominal $\alpha$ written in `merge_config.yml`.
2. **Pruning at $\alpha = 0.0$ (`density: 0.5`)**:
   - For `ties`, `dare_ties`, and `della`, `density: 0.5` is applied unconditionally per source even when `alpha = 0.0` (safety `weight = 0.0`, utility `weight = 1.0`). As a result, at $\alpha = 0.0$ these methods still prune ~50% of the utility expert's task vector and do not reduce to the unmodified utility expert (whereas `linear` with `density: 1.0` reproduces the utility expert's weights exactly on the shared 32,000-token vocabulary).

---

## Fisher Merging (`matena_fisher`)

In the Real-World Track, Fisher Merging (`matena_fisher`) is **our own PyTorch re-implementation** (`realworld_track/v3/scripts/merging/matena_fisher.py`) of the symmetric Fisher-weighted averaging formula of Matena & Raffel (NeurIPS 2022), $\theta_{\text{merged}} = \sum_i F_i \theta_i / (\sum_i F_i + \epsilon)$. It is **distinct from the MergeBench Fisher implementation** used in the Standard Track (`standard_track/`). All 12 Real-World Track Fisher Merging models (4 domain combinations $\times$ 3 seeds) were produced by `matena_fisher.py` (none by the asymmetric `fisher_weighted` variant in `sst.py`).

| Setting / Property | Value / Behavior |
|:---|:---|
| **Implementation** | `realworld_track/v3/scripts/merging/matena_fisher.py` (`run_matena_fisher`) |
| **FIM estimation data & sample size** | Safety expert: first `500` items of `data/fim/fim_harmful.json` (identical 1,400-item `(prompt, response)` pairs to the safety SFT training set, all using a single fixed refusal response); Utility experts: first `500` items of domain-specific benign data (`fim_benign_{math,code,medical}.json`) |
| **FIM loss & template** | Full-sequence causal LM loss (`labels = input_ids`, including prompt tokens) with template `<s>[INST] {prompt} [/INST] {response}</s>` (`max_length = 2048`) |
| **FIM precision** | Accumulated in `float32` $\rightarrow$ cached to `.pt` in `float32` $\rightarrow$ L2-normalized and weighted-averaged in `float32` $\rightarrow$ cast back to `float16` (`base_tensor.dtype`) on save |
| **Normalization & floor** | `normalize_fishers = True` (each model's diagonal FIM is divided by its global L2 norm across the 224 target tensors), `fisher_floor = 1e-6` |
| **Merged target parameters** | `224` projection weights (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` across 32 layers) |
| **Non-target parameters kept from base (`num_base_params_kept = 67`)** | `model.embed_tokens.weight` (1), `lm_head.weight` (1), `model.layers.{0..31}.input_layernorm.weight` (32), `model.layers.{0..31}.post_attention_layernorm.weight` (32), `model.norm.weight` (1) — verified to match `meta-llama/Llama-2-7b-hf` with `max_abs_diff = 0.000000` on `safety+math` seed 42 (whereas `max_abs_diff` vs. `WizardMath-7B-V1.0` is `0.002441` for layer norms, `0.001953` for `model.norm`, `0.003769` for `embed_tokens`, and `0.009746` for `lm_head`) |

