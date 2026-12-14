"""Verify reported classification metrics and keep roadmap gate status honest."""

# Step 1: Load the versioned Day 4 benchmark report and metric helper.
from __future__ import annotations

import json
from pathlib import Path

import pytest
from sklearn.metrics import average_precision_score


# Step 2: Resolve the artifact location from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "models" / "artifacts" / "day04_churn_benchmark_metrics.json"


def test_average_precision_pr_auc_on_a_known_ranked_example() -> None:
    """Check the library metric used for imbalanced binary churn evaluation."""

    # This small example gives the model a perfect ranking with two positive labels.
    labels = [0, 1, 0, 1]
    scores = [0.1, 0.9, 0.2, 0.8]
    expected_average_precision = 1.0
    assert average_precision_score(labels, scores) == pytest.approx(expected_average_precision)


def test_model_report_records_pr_auc_and_roadmap_gate_truthfully() -> None:
    """Check the selected model score and verify gate booleans match measured values."""

    # The report is versioned so clean CI can validate model evidence without model binaries.
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    selected_metrics = report["selected_model_test_metrics"]
    lightgbm_metrics = report["lightgbm_test_metrics"]

    # PR-AUC and ranking metrics must be finite unit-interval values.
    assert 0.0 <= selected_metrics["average_precision_pr_auc"] <= 1.0
    assert 0.0 <= selected_metrics["roc_auc"] <= 1.0
    assert 0.0 <= lightgbm_metrics["average_precision_pr_auc"] <= 1.0

    # The specified Day 4 targets are 0.72 AP for LightGBM and 3x top-20% lift.
    gates = report["roadmap_gates"]
    assert gates["lightgbm_average_precision_pr_auc_gt_0_72"] is (
        lightgbm_metrics["average_precision_pr_auc"] > 0.72
    )
    assert gates["lightgbm_lift_at_top_20_percent_gt_3_0"] is (
        lightgbm_metrics["lift_at_top_20_percent"] > 3.0
    )

    # Preserve the current measured benchmark status rather than claiming a target passed.
    assert report["selected_model"] == "xgboost_scale_pos_weight"
    assert report["roadmap_gates"]["lightgbm_average_precision_pr_auc_gt_0_72"] is False
