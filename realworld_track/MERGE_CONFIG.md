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
