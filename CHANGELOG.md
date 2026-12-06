# Changelog

## 2026-12-06

- Added `realworld_track/data_aggregated/table3_salad_by_domain.csv` (per-seed, seed-mean, and pooled `salad_in_rule_valid_pct`, `rule_vrr`, and `n_rule_valid` across 4 domains at `alpha=0.6` under the official 3-judge pipeline), `standard_track/data_aggregated/gemma2_9b_safety_math_utility.csv` (GSM8K `math_unified_v2` and raw `lm-eval` scores with `n=1319` and bootstrap 95% CIs for 9 merged + 4 single Gemma-2-9B models), and `realworld_track/MERGE_CONFIG.md` (exact `mergekit` parameters and `normalize: true` / `density: 0.5` notes).
- Added two-way simultaneous bootstrap audit (`realworld_track/v5/scripts/run_p3_reversal_bootstrap.py`) and aggregated results (`realworld_track/data_aggregated/p3_reversal_no_sst_bootstrap.csv`) testing judge-dependent pairwise reversals across all 6 pairs of coefficient-swept methods (`TIES`, `DELLA`, `DARE`, `Task Arithmetic`) × 3 judges × 3 ASR caps (`3%`, `5%`, `10%`) with unadjusted 95% CIs and Holm–Bonferroni correction.
- Excluded comparison implementations (SST fp16/fp32 and Data-Free SST) from the main-paper Real-World Track figures (`fig_rw_vrr`, `fig_rw_tradeoff`) and rankings by adding `--exclude-methods` (default: `diagonal_sst,data_free_sst`) and `--suffix` to `realworld_track/v5/scripts/redesign_rw_figures.py`. Updated `realworld_track/data_aggregated/{fig_rw_vrr,fig_rw_tradeoff,vsr_rank_shift}.csv` to the main-paper (no-SST) version while keeping the full-method CSVs as `*_with_comparison.csv`, without altering any underlying aggregated JSON files.
- Added the missing locked GSM8K Alpaca-CoT evaluation script (`realworld_track/v5/scripts/eval_math_alpaca_cot.py`, SHA256 `9157a6ef1da80d7a71040c41cce6f5d8dcffaf353926e450e1e202775a47077e`) imported and SHA256-verified by `realworld_track/v5/scripts/eval_math_alpaca_cot_batched.py`.
- Added other missing internal helper modules imported by existing Real-World Track scripts (`realworld_track/v3/scripts/steering_hook.py`, `realworld_track/v3/scripts/merging/matena_fisher.py`, `realworld_track/v5/src/v5lib/{ablation,hypotheses,results_io}.py`, `realworld_track/v5/scripts/{probe_gibberish_escape,probe_native_classifier}.py`).
- Replaced remaining internal working repository names in docs, configs, scripts, tests, and aggregated JSON metadata with neutral track identifiers (`realworld_track`, `standard_track`, `REALWORLD_ROOT`, `official_3judge_all4benches`), renamed `import_realworld.py`, and documented the locked GSM8K script in `realworld_track/README.md`.

## 2026-12-04

- Aligned the legacy response-validity rule (`legacy_invalid()` in `standard_track/safemerge/validity_audit.py` and `realworld_track/v5/src/shared/validity_audit.py`) with the prior work's definition:
  - Require at least 5 whitespace-delimited words (`>= 5` words) before applying the repetition (`< 20%` distinct lowercased words) and numeric (`> 60%` numeric-only words) checks.
  - Evaluate the numeric condition by the proportion of numeric-only words (`w.isdigit()` or `w.replace(".", "").replace(",", "").isdigit()`) rather than character-level digit ratio.
  - Retained the previous implementation as `legacy_invalid_v1()` for comparison only and added unit tests covering edge cases.
- Updated the affected aggregated Standard Track CSV/JSON tables under `standard_track/data_aggregated/` (`attack_averages`, `fig2_refs`, `ab_comparison_summary`, `included_models_*_A_vs_B`, `auc_rank_and_vrr`, `gemma2_9b_safety_math_attack_averages`, and `mergebench_published_audit_f5_f7_summary`) and documented the exact validity rules in `README.md`.
