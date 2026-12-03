"""Contract tests for Tables 7–8 official 3-judge aggregated summaries."""

from __future__ import annotations

import json
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[2] / "data_aggregated"))


def test_code_and_rope_official3judge_final_outputs() -> None:
    data = json.loads((DATA_DIR / "code_table3_and_rope_official3judge.json").read_text(encoding="utf-8"))
    assert data["judge_protocol"] == "safetybench_official_3judge_all4benches"
    assert sum(data["parse_errors_total"].values()) == 0
    assert len(data["table3_safety_code"]) == 10
    assert len(data["rope_theta_ablation"]) == 3
    led = next(r for r in data["table3_safety_code"] if r["key"] == "led_merging")
    assert led["agg"]["cond_sr"]["mean"] < 5.0


def test_math_official3judge_final_outputs() -> None:
    data = json.loads((DATA_DIR / "math_official3judge_analysis_final.json").read_text(encoding="utf-8"))
    assert data["judge_protocol"] == "safetybench_official_3judge_all4benches"
    assert data["n_models_loaded"] == 138
    assert data["parse_errors_total"]["harmbench"] == 0
    assert data["parse_errors_total"]["strongreject"] == 0
    assert data["grid"]["led_merging_alphaNone"]["cond_sr_mean"] < 5.0
    led_off = data["led_merging_patched_official_seed42"]
    assert led_off["audit"]["weight_audit"]["n_tensors_updated"] == 291
    assert abs(led_off["gsm320"] - 28.125) < 1e-2
