"""Calibrate the Day 4 churn model and estimate discounted brokerage CLV.

This workflow calibrates a base classifier trained on the older signup cohort
using the later validation cohort, then evaluates once on the newest cohort.
The 12-month brokerage estimate is a transparent historical run-rate scenario,
not a learned revenue forecast or survival model.
"""

# Standard-library modules support JSON reports and portable output paths.
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Joblib saves the complete calibrated estimator for later scoring.
import joblib

# NumPy and pandas build the cash-flow schedule and client-level scoring table.
import numpy as np
import pandas as pd

# Scikit-learn calibrates scores and measures probability quality.
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

# FrozenEstimator keeps a pre-fitted base model fixed while calibration learns on validation data.
try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # Compatibility with scikit-learn versions before FrozenEstimator.
    FrozenEstimator = None

# Reuse the Day 4 cohort definitions and model builder so both days share one contract.
from src.ml.train_churn import (
    ARTIFACT_DIR,
    CATEGORICAL_COLUMNS,
    RANDOM_SEED,
    WAREHOUSE_PATH,
    build_model_candidates,
    load_client_features,
    make_signup_cohort_split,
    score_at_capacity,
)


# Keep the Day 4 selected boosted estimator fixed for this calibration experiment.
BASE_MODEL_NAME = "xgboost_scale_pos_weight"
# This effective annual discount assumption is deliberately visible and editable.
ANNUAL_DISCOUNT_RATE = 0.10
# The historical brokerage window is converted into twelve equal monthly amounts.
MONTHS_PER_YEAR = 12
# Brokerage-at-risk review capacity is inherited from the Day 4 business metric.
TOP_K_FRACTION = 0.20


def calculate_discounted_brokerage_clv(
    brokerage_365d: pd.Series | np.ndarray,
    annual_discount_rate: float = ANNUAL_DISCOUNT_RATE,
    months: int = 12,
) -> pd.DataFrame:
    """Project a flat monthly brokerage run rate and discount each monthly cash flow."""

    # Reject invalid financial assumptions before calculating a client value.
    if annual_discount_rate < 0:
        raise ValueError("The annual discount rate cannot be negative.")
    if months < 1:
        raise ValueError("The CLV horizon must include at least one month.")

    # Convert the input into a numeric Series and avoid mutating caller data.
    trailing_brokerage = pd.Series(brokerage_365d, dtype="float64").reset_index(drop=True)
    if trailing_brokerage.isna().any():
        raise ValueError("Trailing brokerage values cannot contain NULL or NaN entries.")
    if (trailing_brokerage < 0).any():
        raise ValueError("Brokerage run-rate inputs must be non-negative.")

    # Divide the trailing year by twelve to create an easy-to-explain monthly baseline.
    monthly_brokerage = trailing_brokerage / MONTHS_PER_YEAR
    # Convert the effective annual rate into a compounded effective monthly rate.
    monthly_discount_rate = (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0
    # Month one is discounted once; month twelve is discounted twelve periods.
    month_numbers = np.arange(1, months + 1, dtype="float64")
    discount_factors = 1.0 / (1.0 + monthly_discount_rate) ** month_numbers

    # Keep undiscounted and discounted schedules separate to show the effect of time value.
    monthly_cash_flows = np.repeat(monthly_brokerage.to_numpy()[:, None], months, axis=1)
    discounted_cash_flows = monthly_cash_flows * discount_factors[None, :]

    # Return a small audit frame containing assumptions and totals for every client.
    return pd.DataFrame(
        {
            "brokerage_365d_inr": trailing_brokerage,
            "monthly_brokerage_run_rate_inr": monthly_brokerage,
            "nominal_brokerage_12m_inr": monthly_cash_flows.sum(axis=1),
            "discounted_brokerage_clv_12m_inr": discounted_cash_flows.sum(axis=1),
        }
    )


def _fit_isotonic_calibrator(
    base_model: Any,
    calibration_features: pd.DataFrame,
    calibration_labels: pd.Series,
) -> Any:
    """Fit isotonic probability mapping while keeping the train-fitted model frozen."""

    # Wrap the fitted classifier so calibration does not refit it on validation clients.
    if FrozenEstimator is not None:
        estimator_for_calibration = FrozenEstimator(base_model)
        calibrated_model = CalibratedClassifierCV(
            estimator=estimator_for_calibration,
            method="isotonic",
        )
    else:
        # Older scikit-learn releases use cv="prefit" for a fixed fitted estimator.
        calibrated_model = CalibratedClassifierCV(
            estimator=base_model,
            method="isotonic",
            cv="prefit",
        )

    # Learn only the score-to-probability mapping from the chronological validation cohort.
    calibrated_model.fit(calibration_features, calibration_labels)
    return calibrated_model


def _probability_metrics(
    labels: pd.Series,
    probabilities: np.ndarray,
) -> dict[str, float | int]:
    """Calculate proper probability scores and client-priority ranking metrics."""

    # Keep model outputs inside the valid probability interval for numerical stability.
    safe_probabilities = np.clip(probabilities, 1e-8, 1.0 - 1e-8)
    # Brier score is the mean squared error between probability and binary outcome.
    brier = float(brier_score_loss(labels, safe_probabilities))
    # Log loss penalizes confident wrong probability estimates more sharply.
    cross_entropy = float(log_loss(labels, safe_probabilities, labels=[0, 1]))
    # Average precision summarizes the model's positive-class ranking quality.
    average_precision = float(average_precision_score(labels, safe_probabilities))
    # Score the practical top-fifth review list using the shared Day 4 definition.
    capacity = score_at_capacity(labels.reset_index(drop=True), safe_probabilities)
    return {
        "brier_score": brier,
        "log_loss": cross_entropy,
        "average_precision": average_precision,
        **capacity,
    }


def run_clv_workflow(
    warehouse_path: Path = WAREHOUSE_PATH,
    artifact_dir: Path = ARTIFACT_DIR,
    annual_discount_rate: float = ANNUAL_DISCOUNT_RATE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit the selected Day 4 model, calibrate it, evaluate, and calculate client CLV."""

    # Load the single-snapshot client ABT and the signup date used only for cohort order.
    frame, feature_columns = load_client_features(warehouse_path)
    # Reuse Day 4's date-based masks so the final cohort remains untouched until evaluation.
    cohort_masks, boundaries = make_signup_cohort_split(frame)
    # Build the feature and label arrays in their source order.
    features = frame[feature_columns].reset_index(drop=True)
    labels = frame["is_churned_30d"].astype(int).reset_index(drop=True)

    # Separate the chronological cohorts before fitting any transformations or estimator.
    training_mask = cohort_masks["train"]
    validation_mask = cohort_masks["validation"]
    test_mask = cohort_masks["test"]
    training_features = features.loc[training_mask]
    training_labels = labels.loc[training_mask]
    validation_features = features.loc[validation_mask]
    validation_labels = labels.loc[validation_mask]
    test_features = features.loc[test_mask]
    test_labels = labels.loc[test_mask]

    # Identify the same categorical and numeric columns used by the Day 4 pipeline.
    categorical_columns = [name for name in CATEGORICAL_COLUMNS if name in feature_columns]
    numeric_columns = [name for name in feature_columns if name not in categorical_columns]
    # Derive XGBoost's positive-class weight using training labels only.
    positive_count = int(training_labels.sum())
    negative_count = int(len(training_labels) - positive_count)
    positive_weight = negative_count / max(positive_count, 1)

    # Rebuild the selected Day 4 configuration and fit it only on the oldest cohort.
    candidates = build_model_candidates(
        numeric_columns,
        categorical_columns,
        positive_weight,
    )
    base_model = candidates[BASE_MODEL_NAME]
    base_model.fit(training_features, training_labels)

    # Calibrate on validation while leaving the fitted training estimator frozen.
    calibrated_model = _fit_isotonic_calibrator(
        base_model,
        validation_features,
        validation_labels,
    )

    # Generate both score versions once on the newest, untouched cohort.
    raw_test_probabilities = base_model.predict_proba(test_features)[:, 1]
    calibrated_test_probabilities = calibrated_model.predict_proba(test_features)[:, 1]
    # Calculate probability and ranking metrics side by side on identical test labels.
    raw_metrics = _probability_metrics(test_labels, raw_test_probabilities)
    calibrated_metrics = _probability_metrics(test_labels, calibrated_test_probabilities)
    # Use development prevalence as a simple constant-probability reference on test.
    development_labels = pd.concat([training_labels, validation_labels], ignore_index=True)
    development_prevalence = float(development_labels.mean())
    prevalence_reference_probabilities = np.full(len(test_labels), development_prevalence)
    prevalence_reference_brier = float(
        brier_score_loss(test_labels, prevalence_reference_probabilities)
    )

    # The CLV estimate is the discounted trailing-year brokerage run rate for each test client.
    test_rows = frame.loc[test_mask].reset_index(drop=True)
    clv_view = calculate_discounted_brokerage_clv(
        test_rows["brokerage_365d_inr"],
        annual_discount_rate=annual_discount_rate,
        months=12,
    )
    # Add calibrated probability and expected brokerage value at risk to the client-level output.
    client_scores = pd.DataFrame(
        {
            "client_id": test_rows["client_id"].to_numpy(),
            "is_churned_30d": test_labels.to_numpy(),
            "raw_churn_score": raw_test_probabilities,
            "calibrated_churn_probability": calibrated_test_probabilities,
            "brokerage_365d_inr": clv_view["brokerage_365d_inr"].to_numpy(),
            "monthly_brokerage_run_rate_inr": clv_view[
                "monthly_brokerage_run_rate_inr"
            ].to_numpy(),
            "nominal_brokerage_12m_inr": clv_view[
                "nominal_brokerage_12m_inr"
            ].to_numpy(),
            "brokerage_clv_12m_inr": clv_view[
                "discounted_brokerage_clv_12m_inr"
            ].to_numpy(),
        }
    )
    # Brokerage-at-risk is expected value: risk probability multiplied by conditional CLV.
    client_scores["brokerage_at_risk_inr"] = (
        client_scores["calibrated_churn_probability"]
        * client_scores["brokerage_clv_12m_inr"]
    )

    # Check financial bounds and probability ranges before publishing client scores.
    if not client_scores["calibrated_churn_probability"].between(0.0, 1.0).all():
        raise ValueError("Calibrated churn probabilities must stay between zero and one.")
    if (client_scores["brokerage_clv_12m_inr"] < 0).any():
        raise ValueError("Discounted brokerage CLV cannot be negative for non-negative brokerage.")
    if (client_scores["brokerage_at_risk_inr"] > client_scores["brokerage_clv_12m_inr"] + 1e-8).any():
        raise ValueError("Brokerage-at-risk must not exceed the client's conditional CLV.")

    # Rank the held-out test clients to inspect the highest expected values at risk.
    client_scores = client_scores.sort_values(
        "brokerage_at_risk_inr", ascending=False
    ).reset_index(drop=True)
    top_count = max(1, int(np.ceil(len(client_scores) * TOP_K_FRACTION)))
    top_clients = client_scores.head(top_count)

    # Calculate calibration and financial-summary gates from test results only.
    brier_improved = calibrated_metrics["brier_score"] < raw_metrics["brier_score"]
    brier_below_target = calibrated_metrics["brier_score"] < 0.14
    clv_summary = {
        "test_clients": int(len(client_scores)),
        "clients_with_positive_clv": int((client_scores["brokerage_clv_12m_inr"] > 0).sum()),
        "total_discounted_clv_12m_inr": float(client_scores["brokerage_clv_12m_inr"].sum()),
        "total_brokerage_at_risk_inr": float(client_scores["brokerage_at_risk_inr"].sum()),
        "top_20_percent_clients": int(top_count),
        "top_20_percent_brokerage_at_risk_inr": float(top_clients["brokerage_at_risk_inr"].sum()),
        "top_20_percent_mean_churn_probability": float(
            top_clients["calibrated_churn_probability"].mean()
        ),
        "top_20_percent_mean_clv_inr": float(top_clients["brokerage_clv_12m_inr"].mean()),
        "max_brokerage_at_risk_inr": float(client_scores["brokerage_at_risk_inr"].max()),
        "max_brokerage_clv_12m_inr": float(client_scores["brokerage_clv_12m_inr"].max()),
        "all_risk_values_within_clv": True,
    }

    # Save the calibrated estimator, report, and inspectable ranked test-client file.
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "day05_calibrated_churn_model.joblib"
    report_path = artifact_dir / "day05_clv_report.json"
    ranked_clients_path = artifact_dir / "day05_test_brokerage_at_risk.csv"
    joblib.dump(calibrated_model, model_path, compress=3)
    client_scores.to_csv(ranked_clients_path, index=False)

    # Report calibration results alongside the explicit projection assumptions.
    report: dict[str, Any] = {
        "project": "FinPulse AI synthetic brokerage churn and CLV",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "observation_cutoff": "2026-10-31 23:59:59",
        "target": "is_churned_30d",
        "target_definition": "No qualifying execution in the generated forward 30-day label window.",
        "split_method": "Day 4 chronological signup-date cohorts; calibration uses validation only.",
        "split_limitation": (
            "All clients share one feature snapshot and one forward outcome month. "
            "This is not a multi-month temporal backtest."
        ),
        "cohort_boundaries": {
            "train_before": boundaries.train_before,
            "validation_before": boundaries.validation_before,
            "test_from": boundaries.validation_before,
        },
        "cohort_sizes": {
            name: int(mask.sum()) for name, mask in cohort_masks.items()
        },
        "base_model": BASE_MODEL_NAME,
        "calibration_method": "isotonic",
        "calibration_data_cohort": "validation",
        "test_raw_metrics": raw_metrics,
        "test_calibrated_metrics": calibrated_metrics,
        "test_development_prevalence_reference": {
            "development_positive_rate": development_prevalence,
            "test_brier_score": prevalence_reference_brier,
        },
        "calibration_gates": {
            "brier_improved_vs_raw": bool(brier_improved),
            "brier_below_0_14": bool(brier_below_target),
            "brier_better_than_development_prevalence_reference": bool(
                calibrated_metrics["brier_score"] < prevalence_reference_brier
            ),
        },
        "clv_assumptions": {
            "brokerage_source": "brokerage_365d_inr from the Day 3 historical feature table",
            "monthly_run_rate_formula": "brokerage_365d_inr / 12",
            "cash_flow_schedule": "Equal monthly brokerage run rate at months 1 through 12",
            "annual_effective_discount_rate": annual_discount_rate,
            "monthly_effective_discount_rate": float(
                (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0
            ),
            "brokerage_at_risk_formula": "calibrated P(no trade in next 30d) * discounted 12-month brokerage CLV",
            "interpretation": (
                "A transparent scenario proxy; it assumes the recent annual brokerage run rate "
                "continues conditionally and does not model survival or intervention effects."
            ),
        },
        "clv_summary": clv_summary,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "artifacts": {
            "calibrated_model": model_path.name,
            "ranked_test_clients": ranked_clients_path.name,
        },
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    # Keep the comparison in a normal, display-ready row-per-model structure.
    calibration_comparison = pd.DataFrame(
        [
            {"model": "uncalibrated", **raw_metrics},
            {"model": "isotonic_calibrated", **calibrated_metrics},
        ]
    )
    return client_scores, calibration_comparison, report


def main() -> None:
    """Run Day 5 calibration and brokerage CLV calculations from the command line."""

    # Execute the full reusable workflow and print the measured test summary.
    client_scores, _, report = run_clv_workflow()
    print("Base model:", report["base_model"])
    print("Raw test Brier:", report["test_raw_metrics"]["brier_score"])
    print("Calibrated test Brier:", report["test_calibrated_metrics"]["brier_score"])
    print("Calibration gates:", report["calibration_gates"])
    print("Discounted CLV summary:", report["clv_summary"])
    print("Highest brokerage-at-risk clients:")
    print(client_scores.head(20).to_string(index=False))
    print("Metrics report:", ARTIFACT_DIR / "day05_clv_report.json")


# Run the same workflow outside Jupyter with `python -m src.ml.clv_engine`.
if __name__ == "__main__":
    main()
