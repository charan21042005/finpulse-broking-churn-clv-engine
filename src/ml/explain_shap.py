"""Explain the Day 5 churn tree with additive, client-level SHAP values."""

# Standard-library tools make the report portable and easy to reproduce.
from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

# DuckDB stores a queryable explanation table alongside the client score table.
import duckdb

# Joblib restores the exact fitted model and preprocessing objects from Day 5.
import joblib

# NumPy/pandas handle matrices and readable client-level explanations.
import numpy as np
import pandas as pd

# SHAP's TreeExplainer calculates additive feature contributions for tree models.
import shap
import shap.explainers._tree as shap_tree
import xgboost

# Reuse the project paths and the original temporal cohort split.
from src.ml.train_churn import (
    ARTIFACT_DIR,
    CATEGORICAL_COLUMNS,
    WAREHOUSE_PATH,
    load_client_features,
)
from src.ml.train_churn import make_signup_cohort_split


# Keep the roadmap's three risk drivers and two protective drivers on each explanation.
TOP_POSITIVE_DRIVER_COUNT = 3
TOP_PROTECTIVE_DRIVER_COUNT = 2
# Every row is checked, while this tolerance allows floating-point summation noise.
ADDITIVITY_TOLERANCE = 1e-4

# Turn implementation-oriented column names into plain descriptions for a reader.
FEATURE_LABELS = {
    "age": "client age",
    "client_tenure_days": "account tenure",
    "initial_margin_dep": "initial margin deposit",
    "rm_assigned_flag": "relationship-manager assignment",
    "inactive_30d_flag": "30-day trading inactivity",
    "inactive_60d_flag": "60-day trading inactivity",
    "inactive_90d_flag": "90-day trading inactivity",
    "trade_count_365d": "annual trade count",
    "days_since_last_trade": "days since last trade",
    "avg_inter_trade_gap_days": "average gap between trades",
    "max_inter_trade_gap_days": "longest gap between trades",
    "rolling_turnover_30d_inr": "30-day turnover",
    "turnover_90d_inr": "90-day turnover",
    "brokerage_90d_inr": "90-day brokerage",
    "turnover_365d_inr": "annual turnover",
    "brokerage_365d_inr": "annual brokerage",
    "current_month_trade_count": "current-month trades",
    "previous_month_trade_count": "previous-month trades",
    "mom_order_velocity_change_pct": "month-over-month order change",
    "fno_trade_count_90d": "90-day F&O trades",
    "fno_realized_pnl_90d_inr": "90-day F&O realized profit or loss",
    "fno_loss_trade_count_90d": "90-day F&O loss trades",
    "fno_loss_weeks_90d": "consecutive F&O loss weeks",
    "fno_loss_to_deposit_pct_90d": "F&O losses relative to deposit",
    "margin_shortfall_count_90d": "90-day margin shortfalls",
    "holdings_count": "number of holdings",
    "portfolio_invested_value_inr": "portfolio invested value",
    "portfolio_current_value_inr": "portfolio current value",
    "portfolio_unrealized_pnl_pct": "portfolio unrealized return",
    "open_ticket_count_90d": "open support tickets",
    "escalated_ticket_count_90d": "escalated support tickets",
    "recency_quintile": "trade-recency score",
    "frequency_quintile": "trade-frequency score",
    "monetary_quintile": "brokerage-value score",
    "city_tier": "city tier",
    "acquisition_channel": "acquisition channel",
    "kyc_segment": "KYC segment",
    "annual_income_band": "annual income band",
}


def _model_parts(calibrated_model: Any) -> tuple[Any, Any, Any]:
    """Get the fitted preprocessing stages and tree from the calibrated wrapper."""

    # Day 5 wraps a fitted pipeline in FrozenEstimator and isotonic calibration.
    fitted_pipeline = calibrated_model.estimator.estimator
    # The pipeline's first stage learns training-only RFM ranks; the next encodes data.
    ranker = fitted_pipeline.named_steps["rfm_rank"]
    preprocessor = fitted_pipeline.named_steps["preprocess"]
    tree_model = fitted_pipeline.named_steps["model"]
    return ranker, preprocessor, tree_model


def _feature_description(encoded_name: str) -> tuple[str, str]:
    """Translate an encoded model column into a business label and category detail."""

    # Strip sklearn's ColumnTransformer prefix from names such as numeric__age.
    base_name = encoded_name.split("__", maxsplit=1)[-1]
    # One-hot columns append the category after the original feature name.
    for raw_name in FEATURE_LABELS:
        if base_name == raw_name:
            return FEATURE_LABELS[raw_name], ""
        if base_name.startswith(f"{raw_name}_"):
            category = base_name[len(raw_name) + 1 :]
            return FEATURE_LABELS[raw_name], f" = {category}"
    # Keep an unfamiliar column understandable instead of dropping its information.
    return base_name.replace("_", " "), ""


def _source_feature_name(encoded_name: str) -> str:
    """Map a transformed column back to its original Day 3 source feature."""

    # One-hot encoding expands a category into several model columns; group them together.
    base_name = encoded_name.split("__", maxsplit=1)[-1]
    for raw_name in FEATURE_LABELS:
        if base_name == raw_name or base_name.startswith(f"{raw_name}_"):
            return raw_name
    return base_name


def _top_driver_text(
    shap_row: np.ndarray,
    feature_names: list[str],
    raw_row: pd.Series,
    *,
    positive: bool,
) -> str:
    """Select and join the strongest positive or protective contributions."""

    # Combine one-hot columns so the explanation describes the client's actual category.
    grouped_contributions: dict[str, float] = {}
    for encoded_name, contribution in zip(feature_names, shap_row, strict=True):
        source_name = _source_feature_name(encoded_name)
        grouped_contributions[source_name] = (
            grouped_contributions.get(source_name, 0.0) + float(contribution)
        )
    # Positive contributors increase the churn margin; negative ones reduce it.
    candidates = [
        (name, value)
        for name, value in grouped_contributions.items()
        if (value > 0 if positive else value < 0)
    ]
    if not candidates:
        return "No material contribution in this direction."
    # Sort by absolute grouped contribution so the largest source fields appear first.
    # Risk and protective summaries have separate display limits from the roadmap card.
    display_count = TOP_POSITIVE_DRIVER_COUNT if positive else TOP_PROTECTIVE_DRIVER_COUNT
    strongest = sorted(candidates, key=lambda item: abs(item[1]), reverse=True)[
        :display_count
    ]
    phrases = []
    for source_name, contribution in strongest:
        # Name the observed category value, never a different inactive one-hot category.
        category_value = (
            f" ({raw_row[source_name]})" if source_name in CATEGORICAL_COLUMNS else ""
        )
        direction = "raises" if contribution > 0 else "lowers"
        label = FEATURE_LABELS.get(source_name, source_name.replace("_", " "))
        phrases.append(
            f"{label}{category_value} {direction} the model score "
            f"({contribution:+.3f} log-odds)"
        )
    return "; ".join(phrases)


def _make_compatible_tree_explainer(tree_model: Any) -> Any:
    """Build TreeExplainer across XGBoost's scalar/vector base-score serialization."""

    # XGBoost 3.1+ serializes a scalar base score as a one-item JSON array string.
    # Older SHAP model readers call float("[5E-1]") and reject that valid format.
    loader_globals = shap_tree.XGBTreeModelLoader.__init__.__globals__
    missing_float = object()
    previous_float = loader_globals.get("float", missing_float)

    def parse_xgb_scalar(value: Any) -> float:
        # Normalize only a one-element JSON array; preserve normal float behavior otherwise.
        if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
            parsed_value = json.loads(value)
            if isinstance(parsed_value, list) and len(parsed_value) == 1:
                value = parsed_value[0]
        return builtins.float(value)

    # Scope the parser compatibility to model construction and restore SHAP immediately.
    loader_globals["float"] = parse_xgb_scalar
    try:
        return shap.TreeExplainer(
            tree_model,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )
    finally:
        if previous_float is missing_float:
            loader_globals.pop("float", None)
        else:
            loader_globals["float"] = previous_float


def _explain_rows(
    features: pd.DataFrame,
    calibrated_model: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute exact tree SHAP values and validate additivity for every supplied row."""

    # Recover the same training-fitted steps used when the base tree was trained.
    ranker, preprocessor, tree_model = _model_parts(calibrated_model)
    ranked_features = ranker.transform(features)
    encoded_features = preprocessor.transform(ranked_features)
    encoded_names = list(preprocessor.get_feature_names_out())
    # Tree-path-dependent raw output is the tree margin, before isotonic calibration.
    explainer = _make_compatible_tree_explainer(tree_model)
    shap_values = np.asarray(explainer.shap_values(encoded_features))
    # Some SHAP versions return a trailing class axis for binary classifiers.
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[-1])
    # Ask XGBoost for its raw margin so the additivity check uses the same output space.
    model_margin = np.asarray(
        tree_model.predict(encoded_features, output_margin=True), dtype="float64"
    ).reshape(-1)
    reconstructed_margin = base_value + shap_values.sum(axis=1)
    additivity_error = np.abs(reconstructed_margin - model_margin)
    if float(additivity_error.max(initial=0.0)) > ADDITIVITY_TOLERANCE:
        raise AssertionError(
            "SHAP additivity check failed: maximum absolute margin error "
            f"{float(additivity_error.max()):.8g} exceeds {ADDITIVITY_TOLERANCE}."
        )

    # Convert each row into concise, separate risk-raising and protective summaries.
    output = pd.DataFrame(
        {
            "base_value_log_odds": base_value,
            "model_log_odds": model_margin,
            "shap_sum_log_odds": shap_values.sum(axis=1),
            "additivity_abs_error": additivity_error,
            "positive_risk_drivers": [
                _top_driver_text(row, encoded_names, ranked_features.iloc[row_index], positive=True)
                for row_index, row in enumerate(shap_values)
            ],
            "protective_drivers": [
                _top_driver_text(
                    row,
                    encoded_names,
                    ranked_features.iloc[row_index],
                    positive=False,
                )
                for row_index, row in enumerate(shap_values)
            ],
        }
    )

    # Flatten the complete attribution matrix so API and analytics code can query it.
    attribution_frame = pd.DataFrame(shap_values, columns=encoded_names)
    attribution_frame.columns = [f"shap__{column}" for column in attribution_frame.columns]
    # Preserve the row-level model margins and readable summaries beside every feature value.
    output = pd.concat([output, attribution_frame], axis=1)
    diagnostics = {
        "explained_rows": int(len(features)),
        "encoded_feature_count": int(len(encoded_names)),
        "base_value_log_odds": base_value,
        "maximum_additivity_abs_error": float(additivity_error.max(initial=0.0)),
        "mean_additivity_abs_error": float(additivity_error.mean()),
        "additivity_tolerance": ADDITIVITY_TOLERANCE,
        "additivity_passed": bool(
            float(additivity_error.max(initial=0.0)) <= ADDITIVITY_TOLERANCE
        ),
        "explained_output": "uncalibrated XGBoost raw margin (log-odds)",
        "calibration_note": (
            "The Day 5 isotonic calibrator is nonlinear. These TreeSHAP values explain "
            "the underlying tree margin, not the calibrated probability directly."
        ),
    }
    return output, diagnostics


def run_shap_workflow(
    warehouse_path: Path = WAREHOUSE_PATH,
    artifact_dir: Path = ARTIFACT_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Explain all client rows, save a queryable table, and report held-out evidence."""

    # Load the same 38-column ABT contract used by model training and calibration.
    client_frame, feature_columns = load_client_features(warehouse_path)
    cohort_masks, _ = make_signup_cohort_split(client_frame)
    # Only predictor columns enter the transformations; IDs and the target stay outside SHAP.
    model_features = client_frame[feature_columns]
    model_path = artifact_dir / "day05_calibrated_churn_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Day 5 calibrated model not found at {model_path}. Run the Day 5 workflow first."
        )
    calibrated_model = joblib.load(model_path)

    # Explain all clients to satisfy the per-client output contract, then mark cohort roles.
    explanation_values, diagnostics = _explain_rows(model_features, calibrated_model)
    explanation_frame = pd.concat(
        [client_frame[["client_id", "signup_date", "is_churned_30d"]], explanation_values],
        axis=1,
    )
    explanation_frame["score_cohort_role"] = "test"
    explanation_frame.loc[cohort_masks["train"], "score_cohort_role"] = "train_in_sample"
    explanation_frame.loc[
        cohort_masks["validation"], "score_cohort_role"
    ] = "validation_in_sample"

    # Evaluate whether driver directions separate positive and negative test examples.
    test_rows = explanation_frame.loc[cohort_masks["test"]].copy()
    test_rows["absolute_shap_sum"] = explanation_values.loc[
        cohort_masks["test"]
    ].drop(
        columns=[
            "base_value_log_odds",
            "model_log_odds",
            "shap_sum_log_odds",
            "additivity_abs_error",
            "positive_risk_drivers",
            "protective_drivers",
        ]
    ).abs().sum(axis=1).to_numpy()

    # Save all per-client explanations locally and persist a DuckDB table for Day 9 APIs.
    artifact_dir.mkdir(parents=True, exist_ok=True)
    explanations_path = artifact_dir / "day07_client_shap_explanations.csv"
    report_path = artifact_dir / "day07_shap_report.json"
    explanation_frame.to_csv(explanations_path, index=False)
    with duckdb.connect(str(warehouse_path)) as connection:
        connection.register("day07_shap_frame", explanation_frame)
        connection.execute(
            "CREATE OR REPLACE TABLE client_shap_explanations AS "
            "SELECT * FROM day07_shap_frame"
        )
        connection.unregister("day07_shap_frame")

    # Aggregate test-cohort driver strength without confusing it with causal influence.
    shap_columns = [
        column for column in explanation_frame.columns if column.startswith("shap__")
    ]
    test_attributions = explanation_frame.loc[cohort_masks["test"], shap_columns]
    global_importance = (
        test_attributions.abs().mean().sort_values(ascending=False).head(15)
    )
    positive_test = test_rows.loc[test_rows["is_churned_30d"] == 1]
    negative_test = test_rows.loc[test_rows["is_churned_30d"] == 0]
    report = {
        "project": "FinPulse AI client-level churn explanations",
        "client_count": int(len(explanation_frame)),
        "test_client_count": int(len(test_rows)),
        "positive_test_count": int(len(positive_test)),
        "negative_test_count": int(len(negative_test)),
        "diagnostics": diagnostics,
        "test_cohort_mean_absolute_shap_by_feature": {
            str(key): float(value) for key, value in global_importance.items()
        },
        "test_cohort_mean_absolute_shap_positive_label": float(
            positive_test["absolute_shap_sum"].mean()
        ),
        "test_cohort_mean_absolute_shap_negative_label": float(
            negative_test["absolute_shap_sum"].mean()
        ),
        "artifacts": {
            "duckdb_table": "client_shap_explanations",
            "client_csv": explanations_path.name,
        },
        "provenance": (
            "Explanations are computed for all rows. Training explanations are in-sample; "
            "validation rows were used for isotonic calibration. The newest signup cohort "
            "is the untouched test cohort for evaluation. SHAP explains the base XGBoost "
            "raw margin, not the isotonic-calibrated probability."
        ),
        "versions": {
            "shap": shap.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return explanation_frame, report


def main() -> None:
    """Run Day 7 explanations and print the additivity and driver summaries."""

    # Print a compact check first, then show a readable example for a single client.
    explanations, report = run_shap_workflow()
    print("Clients explained:", report["client_count"])
    print("Test clients:", report["test_client_count"])
    print("SHAP additivity diagnostics:", report["diagnostics"])
    print(
        explanations[
            ["client_id", "score_cohort_role", "positive_risk_drivers", "protective_drivers"]
        ].head(5).to_string(index=False)
    )
    print("Saved DuckDB table: client_shap_explanations")
    print("SHAP report:", ARTIFACT_DIR / "day07_shap_report.json")


# Run from the repository root with `python -m src.ml.explain_shap`.
if __name__ == "__main__":
    main()
