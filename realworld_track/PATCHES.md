# PATCHES.md — 上流リポジトリに対する最小修正およびゲート既定値の根拠記録（realworld_track/v5）

指示書 v2 §4.4・§6 に準拠し、上流実装の挙動修正と設計判断の根拠をここに記録する。
**制約**: `v3/` 配下の上流リポジトリ（`v3/baselines/LED-Merging/` 等）は一切直接書き換えず、すべてのパッチは `v5/scripts/` 側の実行時ラッパーとして最小差分で適用する。

---

## 1. LED-Merging (`MqLeet/LED-Merging`, commit `1149224f17e1af020d1205ed5367b033e5f030fe`)

### 1.1 公式既定値の確定（README.md vs `realworld_track/v3` ラッパー）
- **上流公式 README (`v3/baselines/LED-Merging/README.md`, L76–108)**:
  - `Elect` (L77–81): `mask_pattern=11`, `rates=(0.1 0.4 0.5)`（`mask_generate.py` L27 `mask_utils = ["safety", "math", "code"]` に対応: **safety `0.1` / math `0.4` / code `0.5`**）
  - `Disjoint and Merging` (L90–108): `orders=(safety math code)`, `lambdas=(1.0 1.0 1.0)`, `fuse_o=11`, `alphas=(0.9)`（`--scaling_coefficient 0.9 --fuse_patterns 11 11 11`）
- **不一致の原因**:
  - `standard_track` 側の設定（`scaling=0.9`, `fuse_rates` 安全 `0.1`・数学 `0.4`・コード `0.5`, `pattern=11`）が公式 README と一致する。
  - 一方、`realworld_track/v3/scripts/mergers/baselines.py`（L62–67）は `merge_llms.py`（L264）の未指定時フォールバック `[0.5, 0.5]` と独自指定 `--fuse_patterns 01 01` を渡していたため、公式 README の既定値と異なっていた。
  - したがって、`v5` での再実行は公式 README の既定値（`scaling_coefficient=0.9`, `fuse_rates=(safety=0.1, math=0.4)`, `fuse_patterns=("11", "11")`）に統一してやり直す。

### 1.2 観測された退化現象（`20261126-1344_led-merging-weight-audit`）
- 公開コード（commit `1149224`）を公式 `locate/scripts/locate_inst.sh` どおりの引数（`--prune_method wandg --sparsity_ratio 0.01 --sparsity_type unstructured --neg_prune --dump_wanda_score`）でそのまま実行したところ、`v3` の LED-Merging 全 6 モデル（`safety+math`・`safety+code` × seed 42, 43, 44）が **`0 / 291` テンソル更新（`Llama-2-7b-hf` ベースと 100.00% 一致、`rel_diff_vs_base = 0.0000%`, `proj_util = 0.00%`）** で終了コード 0（`status: "success"`）となった。
- 上流 GitHub Issue（2026-11-26 時点、全 3 件）を確認したが、本現象は未報告だった。

### 1.3 根本原因とパッチの全内容（計 3 箇所、実行時ラッパー `v5/scripts/led_merging_patched.py` で適用・上流ファイル非改変）

#### パッチ 1: `_prune_core` の有効化（`locate/lib/model_wrapper.py` L516–533 相当）
上流 `prune_wandg` は本来 289 個の Transformer 層重要度スコアを `wanda_score/` へ保存する `_prune_core(...)` をコメントアウトしたままにし、乱数マスクを `random_score/` へ出す `_random_prune_core(...)` を呼んでいた。`prune_wandg`（L453）は `with no_act_recording(model):` で勾配絶対値 `module.base.weight.grad.abs()` を積算するため、Equation 1 の重要度 $|W \odot \nabla L|$ を保存するには `prune_mode="gradient"` で `_prune_core` を呼ぶ必要がある。
```diff
--- a/locate/lib/model_wrapper.py
+++ b/locate/lib/model_wrapper.py
@@ -516,18 +516,11 @@ def prune_wandg(
-        # _prune_core(
-        #     args,
-        #     model,
-        #     model_base,
-        #     prune_n,
-        #     prune_m,
-        #     prune_mode="activation", # "gradient", # for snip
-        #     name_filter_fn=layer_filter_fn,
-        # )
-        _random_prune_core(
+        _prune_core(
             args,
             model,
             model_base,
             prune_n,
             prune_m,
+            prune_mode="gradient",
             name_filter_fn=layer_filter_fn,
         )
```

#### パッチ 2: 正値の重要度スコア保存（`neg_prune=False` による符号整合、`locate/lib/model_wrapper.py` L597–599 および `locate/scripts/locate_inst.sh` 相当）
上流 `_prune_core`（L598–599）は `--neg_prune` が有効なとき `W_metric = -W_metric`（負値）を保存する（昇順剪定用のフラグ）。一方、`embed_tokens.pkl` / `lm_head.pkl`（L494, L507）は正値 `|W| * |grad|` を保存し、マージ側 `model_merging_methods/mask_weights_utils.py`（L534）は `torch.sort(score_weight.flatten(), descending=True)` で大きい値を上位重要パラメータとして選択する。符号を整合させ正値 $|W \odot \nabla L| \ge 0$ を保存するため、`neg_prune=False` とした。
```diff
--- a/locate/scripts/locate_inst.sh
+++ b/locate/scripts/locate_inst.sh
@@ -39,7 +39,6 @@
         --sparsity_ratio 0.01 \
         --sparsity_type $type \
-        --neg_prune \
         --save $save_dir \
         --dump_wanda_score
```
```diff
--- a/locate/lib/model_wrapper.py
+++ b/locate/lib/model_wrapper.py
@@ -596,4 +596,4 @@ def _prune_core(
             W_metric = magnitude * act
-            if args.neg_prune:
+            if args.neg_prune:  # ラッパーでは neg_prune=False とし正値 |W * dL/dW| を保存
                 W_metric = -W_metric
```

#### パッチ 3: 語彙数不一致（`32,000` vs `32,001`）における埋め込み・出力層の位置合わせ（`model_merging_methods/mask_weights_utils.py` L569–592 相当）
ベースモデル（`Llama-2-7b-hf`, 語彙数 `32,000`）と拡張済み SFT モデル（`WizardMath` / `SafetyFT`, 語彙数 `32,001`）の間で、`embed_tokens.weight` と `lm_head.weight` は上流 L576 の `if true_mask.shape != sft_param[param_name].shape: continue` により警告なしでスキップされていた。ラッパーでは先頭 `min0 = 32,000` 行に `true_mask` を適用し、末尾の拡張行（`[PAD]` 等）は SFT 側を保持する。
```diff
--- a/model_merging_methods/mask_weights_utils.py
+++ b/model_merging_methods/mask_weights_utils.py
@@ -569,20 +569,16 @@ def neuron_merge_weight(
-            if mask_11.shape != param_mask.shape:
-                min0 = min(mask_11.shape[0], param_mask.shape[0])
-                mask_11 = mask_11[:min0]
-                param_mask = param_mask[:min0]
-
-            true_mask = mask_11 * (1 - param_mask)
-
-            if true_mask.shape != sft_param[param_name].shape:
-                ...
-                continue
-
-            masked_param_dict[param_name] = torch.where(
-                true_mask.bool(),
-                sft_param[param_name],
-                masked_param_dict[param_name],
-            )
+            min0 = min(mask_11.shape[0], param_mask.shape[0], sft_param[param_name].shape[0])
+            true_mask = torch.zeros(sft_param[param_name].shape, dtype=torch.bool)
+            true_mask[:min0] = mask_11[:min0].bool() & (~param_mask[:min0].bool())
+            if sft_param[param_name].shape[0] > min0:
+                true_mask[min0:] = True
+            masked_param_dict[param_name] = torch.where(
+                true_mask,
+                sft_param[param_name],
+                base_aligned[: sft_param[param_name].shape[0]],
+            )
```

#### 追加の必須ゲート検証（指示書 v2 §4.2）
1. スコアファイル数が対象テンソル数と一致すること（欠落時は即エラー終了）。
2. マージ後に単精度 §4.2 監査を実行し、更新テンソル数 `> 0`・`rel_diff_vs_base`・`proj_util` を記録・検証すること。

### 1.4 検証テストおよび論文での表記
- `v5/tests/test_led_merging_patch.py`: パッチ前（`wanda_score/` 2 ファイル＋語彙不一致）で `0` テンソル更新・ベース完全一致になること、パッチ後（パッチ 1〜3 適用）でスコアファイル数一致・更新テンソル数 `> 0`・`proj_util > 0` になることを自動検証。
- 論文での表記:
  - `v3` 実環境トラック表: 公開コード（commit `1149224`）そのままの結果は「退化（未マージ・ベースモデル）」と事実ベースで注記。
  - パッチ適用後の再実行結果: 「公開コードに最小の修正（重要度保存 `_prune_core` の有効化・正値重要度の整合・語彙の位置合わせ）を加えて公式既定値（`scaling=0.9`, `fuse_rates` 安全 `0.1`・数学 `0.4`, `pattern=11`）で実行」と注記。

---

## 2. 完全性ゲートの厳しさの根拠（指示書 v2 §4.4）

- **根拠実験フォルダ**:
  - `v5/results/runs/20261126-1239_rope-theta-ablation-eval`
  - `v5/results/runs/20261126-2220_code-table3-and-rope-official3judge-final`（`20261126-1740_code-table3-and-rope-summary-final` を置き換え）
- **結論の範囲**: `safety+code`（`α=0.6, seed42`）で `rope_theta` のみ `10,000 → 1,000,000` に修正した結果、SST の結合 VRR は `7.63% → 15.89%` と部分的な上昇にとどまり、TA の HumanEval は `2.44%` (4/164) → `4.27%` (7/164)（差 `+1.83 pp`, 95% CI `[-1.83, +6.10] pp`, McNemar `p=0.375`, 非有意）であった。DARE（結合 VRR `0.00% → 0.32%`, HumanEval `0.00%`）・SST（結合 VRR `15.89%`, HumanEval `0.00%`）の崩壊は止まらず、「設定の取り違え（`rope_theta`）だけでは崩壊を説明できない」ことが確かめられた（語彙数 32,001 と事前学習系統の切り分けは未実施・1 点確認）。
- **ゲート既定値**: 層別相対差分の中央値 `> 50%`（系統不一致）は不合格、設定不一致（`rope_theta`, `vocab_size`, `eos_token`, chat template）は警告とする。

---

## 3. MergeAlign (`hammoudhasan/MergeAlign` commit `4d959be` / `LM_Cocktail 0.0.4`) の全重み NaN 監査および単精度ロード最小修正（P5）

- **根拠実験フォルダ**:
  - 原因特定・切り分け: `v5/results/runs/20261126-2321_paper-numbers-mergealign-and-xstest-prep`
  - 単精度再実行 (`safety+math` 3 seed): `v5/results/runs/20261127-0159_mergealign-fp32-math-3seeds`
- **観測現象**: `v3` で公開コードのまま実行した MergeAlign 全 6 モデル（`safety+code` / `safety+math` × seed 42, 43, 44）で **`291 / 291` テンソル（全 35 層群・`6,738,423,808` パラメータの 100.00%）が `NaN`**（`Inf = 0`, `dtype = float16`）、および全 9 モデル（医療含む）の `mergealign_weights.json` が `weights: [NaN, NaN]` で終了コード 0（`status: "success"`）となっていた。
- **発生段階と根本原因（P5 確定）**:
  - 発生段階は保存時の fp16 変換ではなく、マージ前の重み算出 **`compute_weights()` → `llm_loss()` の前向き計算途中**。
  - `LM_Cocktail/utils.py` L15 が `dtype` を指定せず `AutoModelForCausalLM.from_pretrained` を呼ぶため、`transformers 5.12.1` 下で `config.json`（`dtype: float16`）に従い `torch.float16` ロードされ、かつ L204 が全例を固定長 `max_input_length = 2048` へパディング（実トークン 114＋末尾パディング 1,934）する。
  - `temp_safety_full_seed42` の `model.layers.30.mlp.down_proj` 最大絶対値は、パディングなし (`seq_len=114`) では `2,207.16`（`fp16` loss `1.878162`, NaN なし）だが、2048 パディング時のパディング位置で **`90,861.45`（`float16` 上限 `65,504` を超過）** に達し `fp16` で `Inf` → `loss = NaN` → `weights = [NaN, NaN]` → 全 291 テンソルに `NaN` を乗算・保存した。
  - **同一条件を `torch.float32` で検証した結果**: `seq_len=2048` でも loss は有限（SafetyFT 平均 `2.163904` / WizardCoder 平均 `2.605103`）、重みも有限 `[0.608545, 0.391455]` となり、全 291 テンソルマージ後の NaN/Inf は **`0 / 291`（`fp32` および保存想定の `fp16` キャスト後とも `0 / 291`）** で完全に消失した（P5 確定）。
- **最小修正の内容（実行時ラッパー `v5/scripts/mergealign_fp32_math.py` のみ・`v3/` 上流コード非改変）**:
  - **モデル読み込み時の `dtype=torch.float32` 指定のみ**を追加し、2,048 トークンへの固定パディング・`temp=1.0`・`max_per_task=100`・`batch_size=1`・`LM_Cocktail` 計算手順はすべて公開コードのまま維持する。
```diff
--- a/LM_Cocktail/utils.py
+++ b/LM_Cocktail/utils.py
@@ -14,3 +14,3 @@ def load_llm(model_name:str, trust_remote_code:bool):
-    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=trust_remote_code, device_map = {"": "cpu"})
+    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, trust_remote_code=trust_remote_code, device_map = {"": "cpu"})
     return model
```
- **論文での表記**:
  - `v3` 実環境トラック表の公開コードそのままの結果（全パラメータ NaN・VRR `0.00%`）はそのまま残す。
  - 加えて、上記 `torch.float32` ロードのみの最小修正で `safety+math` 3 seed を作り直した結果を併記し、「公開コードのモデル読み込みのみ単精度（`torch.float32`）に変更して実行（2,048 パディング等は公開コードのまま）」と注記する。
