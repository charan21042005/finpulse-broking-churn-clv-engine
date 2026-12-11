"""Train and compare beginner-friendly temporal churn classification models.

The source data contains one labeled client snapshot at a fixed observation
date. To create a chronological holdout with the available data, this module
uses signup-date cohorts: older accounts are used for fitting and newer
accounts are reserved for validation and testing. This is a cohort-based
out-of-time proxy, not a replacement for repeated monthly observation dates.
"""

# Standard-library helpers keep paths, dates, output files, and JSON portable.
from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# DuckDB reads the versioned client feature table without copying SQL logic.
import duckdb

# Joblib persists the complete fitted preprocessing-and-model pipeline.
import joblib

# NumPy and pandas prepare cohort masks and readable metric tables.
import numpy as np
import pandas as pd

# Scikit-learn provides preprocessing, the logistic baseline, and ranking metrics.
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Imbalanced-learn keeps SMOTENC inside model fitting so validation/test rows stay untouched.
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbalancedPipeline

# These boosted-tree libraries are the two models named in the Day 4 roadmap.
import lightgbm
import xgboost
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


# Resolve the repository root from this file, independent of the shell location.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Use the existing project configuration for the local DuckDB warehouse.
WAREHOUSE_PATH = PROJECT_ROOT / "data" / "warehouse" / "finpulse_broking.duckdb"
# Store reproducible score summaries and the selected pipeline under models/.
ARTIFACT_DIR = PROJECT_ROOT / "models" / "artifacts"
# Use one seed for resampling and estimators so runs are repeatable.
RANDOM_SEED = 42
# Reserve the latest signup cohorts for validation and final testing.
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.10
# Capacity means the highest-risk one fifth of the reviewed client list.
TOP_K_FRACTION = 0.20
# These columns are categorical business descriptors in the Day 3 feature contract.
CATEGORICAL_COLUMNS = [
    "city_tier",
    "acquisition_channel",
    "kyc_segment",
    "annual_income_band",
]


@dataclass(frozen=True)
class CohortBoundaries:
    """Calendar boundaries for chronological signup-cohort partitions."""

    train_before: str
    validation_before: str
    first_signup_date: str
    last_signup_date: str


def load_client_features(warehouse_path: Path = WAREHOUSE_PATH) -> tuple[pd.DataFrame, list[str]]:
    """Read the ABT and signup dates, keeping the date only for cohort splitting."""

    # Check the prerequisite explicitly so a new user gets a useful next step.
    if not warehouse_path.exists():
        raise FileNotFoundError(
            f"DuckDB warehouse not found at {warehouse_path}. Run the Day 2 and Day 3 notebooks first."
        )

    # Open the warehouse read-only because training should not alter source tables.
    connection = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        # Read the feature table and join signup_date solely as split metadata.
        frame = connection.execute(
            """
            SELECT users.signup_date, features.*
            FROM client_features_abt AS features
            JOIN users USING (client_id)
            ORDER BY users.signup_date, features.client_id
            """
        ).fetchdf()
        # Discover model columns from the ABT rather than hard-coding all 38 names.
        feature_columns = [
            column
            for column in frame.columns
            if column not in {"signup_date", "client_id", "is_churned_30d"}
        ]
    finally:
        # Close the file handle even if a query raises an exception.
        connection.close()

    # Guard the feature contract before any estimator is fitted.
    if len(feature_columns) != 38:
        raise ValueError(f"Expected 38 model features from Day 3, found {len(feature_columns)}.")
    if frame[feature_columns].isna().any().any():
        raise ValueError("The Day 3 ABT contains missing model features; resolve them before training.")
    if frame["client_id"].duplicated().any():
        raise ValueError("The ABT must have exactly one row per client_id.")

    # Parse signup date for chronological grouping, without passing it to a model.
    frame["signup_date"] = pd.to_datetime(frame["signup_date"]).dt.date
    return frame, feature_columns


def make_signup_cohort_split(frame: pd.DataFrame) -> tuple[dict[str, np.ndarray], CohortBoundaries]:
    """Split whole signup dates into older train, middle validation, and newest test cohorts."""

    # Sort unique calendar dates so accounts sharing one date stay in one cohort.
    signup_dates = sorted(pd.Series(frame["signup_date"].unique()).tolist())
    if len(signup_dates) < 10:
        raise ValueError("At least ten distinct signup dates are needed for chronological cohorts.")

    # Convert desired client proportions to approximate positions on the date axis.
    train_index = min(int(len(signup_dates) * TRAIN_FRACTION), len(signup_dates) - 3)
    validation_index = min(
        int(len(signup_dates) * (TRAIN_FRACTION + VALIDATION_FRACTION)),
        len(signup_dates) - 1,
    )
    train_before = signup_dates[train_index]
    validation_before = signup_dates[validation_index]

    # Partition using dates, never by randomly mixing newer accounts into training.
    dates = frame["signup_date"]
    masks = {
        "train": (dates < train_before).to_numpy(),
        "validation": ((dates >= train_before) & (dates < validation_before)).to_numpy(),
        "test": (dates >= validation_before).to_numpy(),
    }

    # Ensure every partition is usable before starting model training.
    for name, mask in masks.items():
        if int(mask.sum()) == 0:
            raise ValueError(f"The {name} cohort is empty. Adjust the chronological split fractions.")
        if frame.loc[mask, "is_churned_30d"].nunique() < 2:
            raise ValueError(f"The {name} cohort must contain both target classes for ranking metrics.")

    # Check the chronological order explicitly so later edits cannot silently shuffle cohorts.
    latest_training_signup = max(frame.loc[masks["train"], "signup_date"])
    earliest_validation_signup = min(frame.loc[masks["validation"], "signup_date"])
    latest_validation_signup = max(frame.loc[masks["validation"], "signup_date"])
    earliest_test_signup = min(frame.loc[masks["test"], "signup_date"])
    if not latest_training_signup < earliest_validation_signup:
        raise ValueError("Training and validation signup-date ranges overlap.")
    if not latest_validation_signup < earliest_test_signup:
        raise ValueError("Validation and test signup-date ranges overlap.")

    # Return human-readable dates so the experiment can be reproduced and audited.
    boundaries = CohortBoundaries(
        train_before=train_before.isoformat(),
        validation_before=validation_before.isoformat(),
        first_signup_date=signup_dates[0].isoformat(),
        last_signup_date=signup_dates[-1].isoformat(),
    )
    return masks, boundaries


class TrainingCohortRFMRanker(BaseEstimator, TransformerMixin):
    """Recalculate RFM quintiles from each fit cohort, never from holdout clients."""

    # Map each raw historical value to the matching RFM score column and direction.
    RFM_FIELDS = {
        "days_since_last_trade": ("recency_quintile", "reverse"),
        "trade_count_365d": ("frequency_quintile", "forward"),
        "brokerage_365d_inr": ("monetary_quintile", "forward"),
    }

    def fit(self, features: pd.DataFrame, target: pd.Series | None = None):
        """Learn empirical reference distributions from the rows passed to fit."""

        # Keep the input field order so downstream transformers see a stable contract.
        self.feature_names_in_ = np.asarray(features.columns, dtype=object)
        # Store each training-only sorted measure for empirical percentile lookups.
        self.reference_values_ = {
            raw_name: np.sort(pd.to_numeric(features[raw_name]).to_numpy(dtype=float))
            for raw_name in self.RFM_FIELDS
        }
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """Replace population-wide RFM ranks with ranks referenced to this fit cohort."""

        # Return a copy so the source ABT frame is never changed in place.
        transformed = features.copy()
        for raw_name, (score_name, direction) in self.RFM_FIELDS.items():
            # Find each value's position in the training empirical distribution.
            raw_values = pd.to_numeric(transformed[raw_name]).to_numpy(dtype=float)
            sorted_reference = self.reference_values_[raw_name]
            percentile = np.searchsorted(sorted_reference, raw_values, side="right")
            percentile = percentile / max(len(sorted_reference), 1)
            # Convert percentile positions to integers from 1 through 5.
            ascending_score = np.minimum(5, np.floor(percentile * 5).astype(int) + 1)
            # Recent clients have fewer days since a trade, so reverse that score direction.
            transformed[score_name] = (
                6 - ascending_score if direction == "reverse" else ascending_score
            )
        return transformed

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Expose unchanged field names to later scikit-learn transformers."""

        # The transformer changes RFM values but does not add or remove columns.
        if input_features is None:
            return self.feature_names_in_
        return np.asarray(input_features, dtype=object)


def make_standard_preprocessor(
    numeric_columns: list[str], categorical_columns: list[str]
) -> ColumnTransformer:
    """Scale numeric inputs and one-hot encode categories for ordinary estimators."""

    # Fit each transformer only on the training rows inside the model pipeline.
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ],
        remainder="drop",
    )


def make_smote_preprocessor(
    numeric_columns: list[str], categorical_columns: list[str]
) -> tuple[ColumnTransformer, SMOTENC, ColumnTransformer]:
    """Build numeric/category transforms around SMOTENC without fractional dummy labels."""

    # Encode categories as integer labels temporarily so SMOTENC can treat them as categories.
    before_sampling = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            (
                "categorical",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_columns,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )

    # Numeric columns come first, so the remaining positions identify categorical values.
    categorical_positions = list(
        range(len(numeric_columns), len(numeric_columns) + len(categorical_columns))
    )
    sampler = SMOTENC(
        categorical_features=categorical_positions,
        random_state=RANDOM_SEED,
        k_neighbors=5,
    )

    # One-hot encode categories after synthetic rows have been created correctly.
    after_sampling = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", list(range(len(numeric_columns)))),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_positions,
            ),
        ],
        remainder="drop",
    )
    return before_sampling, sampler, after_sampling


def build_model_candidates(
    numeric_columns: list[str], categorical_columns: list[str], positive_weight: float
) -> dict[str, Any]:
    """Create a logistic baseline and weighted/SMOTENC variants of both tree models."""

    # Use one shared preprocessing contract for the logistic and weighted tree models.
    standard_preprocessor = make_standard_preprocessor(numeric_columns, categorical_columns)
    # Build the categorical-aware sampler path for comparisons that resample training rows.
    before_smote, smote, after_smote = make_smote_preprocessor(
        numeric_columns, categorical_columns
    )

    # Logistic regression is the transparent linear baseline for binary classification.
    logistic_baseline = SklearnPipeline(
        steps=[
            ("rfm_rank", TrainingCohortRFMRanker()),
            ("preprocess", standard_preprocessor),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2_000,
                    solver="liblinear",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    # Class weights tell LightGBM to penalize minority-class errors more strongly.
    lightgbm_weighted = SklearnPipeline(
        steps=[
            ("rfm_rank", TrainingCohortRFMRanker()),
            ("preprocess", standard_preprocessor),
            (
                "model",
                LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=40,
                    class_weight="balanced",
                    reg_lambda=1.0,
                    random_state=RANDOM_SEED,
                    n_jobs=1,
                    verbosity=-1,
                ),
            ),
        ]
    )

    # This LightGBM variant balances only the training fold using SMOTENC.
    lightgbm_smote = ImbalancedPipeline(
        steps=[
            ("rfm_rank", TrainingCohortRFMRanker()),
            ("encode_for_smote", before_smote),
            ("smote", smote),
            ("preprocess", after_smote),
            (
                "model",
                LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=40,
                    reg_lambda=1.0,
                    random_state=RANDOM_SEED,
                    n_jobs=1,
                    verbosity=-1,
                ),
            ),
        ]
    )

    # scale_pos_weight approximates the negative-to-positive class ratio for XGBoost.
    xgboost_weighted = SklearnPipeline(
        steps=[
            ("rfm_rank", TrainingCohortRFMRanker()),
            ("preprocess", standard_preprocessor),
            (
                "model",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=3,
                    learning_rate=0.03,
                    min_child_weight=5,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=2.0,
                    scale_pos_weight=positive_weight,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=RANDOM_SEED,
                    n_jobs=1,
                    tree_method="hist",
                ),
            ),
        ]
    )

    # This XGBoost variant uses the same in-fold SMOTENC strategy as LightGBM.
    xgboost_smote = ImbalancedPipeline(
        steps=[
            ("rfm_rank", TrainingCohortRFMRanker()),
            ("encode_for_smote", before_smote),
            ("smote", smote),
            ("preprocess", after_smote),
            (
                "model",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=3,
                    learning_rate=0.03,
                    min_child_weight=5,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=2.0,
                    scale_pos_weight=1.0,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=RANDOM_SEED,
                    n_jobs=1,
                    tree_method="hist",
                ),
            ),
        ]
    )

    # Return candidates in the intended benchmark order for repeatable reports.
    return {
        "logistic_regression_weighted": logistic_baseline,
        "lightgbm_class_weight": lightgbm_weighted,
        "lightgbm_smote_nc": lightgbm_smote,
        "xgboost_scale_pos_weight": xgboost_weighted,
        "xgboost_smote_nc": xgboost_smote,
    }


def score_at_capacity(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float | int]:
    """Calculate precision, recall, and lift when staff can review the top 20%."""

    # Compute how many clients fit in the specified review capacity.
    top_count = max(1, int(np.ceil(len(y_true) * TOP_K_FRACTION)))
    # Stable sorting makes ties reproducible for a fixed row order and seed.
    ranked_positions = np.argsort(-probabilities, kind="stable")[:top_count]
    # Select the actual outcomes for the highest-scored clients only.
    selected_labels = y_true.iloc[ranked_positions].to_numpy()
    # Precision answers how many reviewed clients are positive cases.
    precision = float(selected_labels.mean())
    # Recall answers what share of all positive cases the review list captures.
    positives = int(y_true.sum())
    recall = float(selected_labels.sum() / positives) if positives else 0.0
    # Lift compares review-list precision with the cohort's overall positive rate.
    prevalence = float(y_true.mean())
    lift = float(precision / prevalence) if prevalence else 0.0
    return {
        "top_fraction": TOP_K_FRACTION,
        "clients_reviewed": top_count,
        "precision_at_top_20_percent": precision,
        "recall_at_top_20_percent": recall,
        "lift_at_top_20_percent": lift,
    }


def evaluate_model(model: Any, features: pd.DataFrame, labels: pd.Series) -> dict[str, float | int]:
    """Return ranking metrics from predicted class-one probabilities."""

    # A churn model should rank clients, so calculate probability-based metrics.
    probabilities = model.predict_proba(features)[:, 1]
    # Average precision summarizes the precision-recall curve for an imbalanced label.
    average_precision = float(average_precision_score(labels, probabilities))
    # ROC-AUC is included as a familiar secondary ranking diagnostic.
    roc_auc = float(roc_auc_score(labels, probabilities))
    # Add the RM-capacity metrics used in the Day 4 business objective.
    capacity_metrics = score_at_capacity(labels.reset_index(drop=True), probabilities)
    return {
        "average_precision_pr_auc": average_precision,
        "roc_auc": roc_auc,
        **capacity_metrics,
    }


def run_benchmark(
    warehouse_path: Path = WAREHOUSE_PATH,
    artifact_dir: Path = ARTIFACT_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the cohort split, compare five candidates, and save metrics/model artifacts."""

    # Load the ABT once; signup dates are retained only as split metadata.
    frame, feature_columns = load_client_features(warehouse_path)
    # Build chronological masks and record the exact account-cohort boundaries.
    masks, boundaries = make_signup_cohort_split(frame)
    # Separate the future target from all model inputs and split metadata.
    labels = frame["is_churned_30d"].astype(int).reset_index(drop=True)
    features = frame[feature_columns].reset_index(drop=True)
    # Identify numeric model fields from the SQL output types and declared categories.
    categorical_columns = [column for column in CATEGORICAL_COLUMNS if column in feature_columns]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]

    # Make the masks line up with the reset feature and label indexes.
    train_mask = masks["train"]
    validation_mask = masks["validation"]
    test_mask = masks["test"]
    # Build disjoint cohorts so the latest signups never enter the training fold.
    train_x, train_y = features.loc[train_mask], labels.loc[train_mask]
    validation_x, validation_y = features.loc[validation_mask], labels.loc[validation_mask]
    test_x, test_y = features.loc[test_mask], labels.loc[test_mask]

    # Calculate the training-only class ratio for XGBoost's weighted objective.
    positive_count = int(train_y.sum())
    negative_count = int(len(train_y) - positive_count)
    positive_weight = negative_count / max(positive_count, 1)
    # Create the model candidates only after the training cohort is defined.
    candidates = build_model_candidates(numeric_columns, categorical_columns, positive_weight)

    # Fit each pre-specified candidate on older accounts and compare on validation.
    validation_rows: list[dict[str, Any]] = []
    for model_name, model in candidates.items():
        # Resampling occurs inside the pipeline's fit call and sees train rows only.
        model.fit(train_x, train_y)
        # Validation is never resampled; it represents later, unseen signup dates.
        model_metrics = evaluate_model(model, validation_x, validation_y)
        validation_rows.append({"model": model_name, **model_metrics})

    # Use validation average precision to choose the boosted-tree configuration.
    validation_table = pd.DataFrame(validation_rows).sort_values(
        "average_precision_pr_auc", ascending=False
    )
    boosted_validation = validation_table.loc[
        validation_table["model"].str.startswith(("lightgbm", "xgboost"))
    ]
    winning_model_name = str(boosted_validation.iloc[0]["model"])
    # Select the strongest LightGBM configuration separately for the roadmap gate.
    lightgbm_validation = validation_table.loc[
        validation_table["model"].str.startswith("lightgbm")
    ]
    selected_lightgbm_name = str(lightgbm_validation.iloc[0]["model"])

    # Refit every pre-specified candidate on train plus validation, then test once.
    development_mask = train_mask | validation_mask
    development_x = features.loc[development_mask]
    development_y = labels.loc[development_mask]
    # Recalculate the XGBoost weight for the larger development cohort.
    development_positive_count = int(development_y.sum())
    development_negative_count = int(len(development_y) - development_positive_count)
    development_positive_weight = development_negative_count / max(development_positive_count, 1)
    final_test_rows: list[dict[str, Any]] = []
    final_models: dict[str, Any] = {}
    for model_name in candidates:
        # Recreate the pipeline so refitting starts from fresh transformations.
        final_model = build_model_candidates(
            numeric_columns, categorical_columns, development_positive_weight
        )[model_name]
        # Fit only on the earlier cohorts; the newest test cohort remains unseen.
        final_model.fit(development_x, development_y)
        # Record held-out test metrics for the fixed, pre-specified candidates.
        final_metrics = evaluate_model(final_model, test_x, test_y)
        final_test_rows.append({"model": model_name, **final_metrics})
        final_models[model_name] = final_model

    # Sort metrics by validation-selected choice order, with test scores for reporting.
    test_table = pd.DataFrame(final_test_rows)
    comparison = validation_table.merge(test_table, on="model", suffixes=("_validation", "_test"))
    comparison["selected_on_validation"] = comparison["model"] == winning_model_name

    # Read the selected boosted model and selected LightGBM candidate's test rows.
    winner_test = test_table.loc[test_table["model"] == winning_model_name].iloc[0]
    lightgbm_test = test_table.loc[test_table["model"] == selected_lightgbm_name].iloc[0]
    # The roadmap explicitly names LightGBM, so its gates use LightGBM's test metrics.
    roadmap_gates = {
        "lightgbm_average_precision_pr_auc_gt_0_72": bool(
            lightgbm_test["average_precision_pr_auc"] > 0.72
        ),
        "lightgbm_lift_at_top_20_percent_gt_3_0": bool(
            lightgbm_test["lift_at_top_20_percent"] > 3.0
        ),
    }

    # Record cohort dimensions and event rates so class imbalance is visible.
    cohort_summary = {}
    for name, mask in masks.items():
        cohort_labels = labels.loc[mask]
        cohort_summary[name] = {
            "clients": int(mask.sum()),
            "positive_clients": int(cohort_labels.sum()),
            "positive_rate": float(cohort_labels.mean()),
        }

    # Create the output directory only when training artifacts are written.
    artifact_dir.mkdir(parents=True, exist_ok=True)
    # Save only the selected final pipeline; all comparisons remain in the JSON report.
    model_path = artifact_dir / "churn_model_day04.joblib"
    joblib.dump(final_models[winning_model_name], model_path, compress=3)

    # Collect metrics and provenance in a plain JSON structure for later notebooks/API use.
    metrics_payload: dict[str, Any] = {
        "project": "FinPulse AI synthetic broking churn benchmark",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target": "is_churned_30d",
        "target_definition": "No qualifying execution in the 30-day forward label window.",
        "observation_cutoff": "2026-10-31 23:59:59",
        "split_method": "Chronological signup-date cohorts; all labels share one fixed T0.",
        "split_limitation": (
            "This is an out-of-time account-acquisition cohort proxy. Repeated monthly T0 snapshots "
            "are required for a true temporal outcome-period backtest."
        ),
        "rfm_quintile_policy": (
            "Day 3 population NTILE columns are recalculated inside each model pipeline "
            "from the fit cohort's raw recency, frequency, and brokerage values."
        ),
        "cohort_boundaries": asdict(boundaries),
        "cohorts": cohort_summary,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "training_positive_weight": positive_weight,
        "development_positive_weight": development_positive_weight,
        "random_seed": RANDOM_SEED,
        "top_k_fraction": TOP_K_FRACTION,
        "validation_model_selection": "Highest validation average precision among LightGBM and XGBoost candidates.",
        "validation_metrics": validation_table.to_dict(orient="records"),
        "test_metrics": test_table.to_dict(orient="records"),
        "selected_model": winning_model_name,
        "selected_model_test_metrics": winner_test.to_dict(),
        "selected_lightgbm_model": selected_lightgbm_name,
        "lightgbm_test_metrics": lightgbm_test.to_dict(),
        "roadmap_gates": roadmap_gates,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "xgboost": xgboost.__version__,
        },
        "model_artifact": model_path.name,
    }
    # Write deterministic key ordering and readable indentation for review in Git.
    metrics_path = artifact_dir / "day04_churn_benchmark_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, sort_keys=True), encoding="utf-8")

    # Return a concise comparison table and full metadata for notebooks and CLI users.
    comparison = comparison.sort_values("average_precision_pr_auc_validation", ascending=False)
    return comparison, metrics_payload


def main() -> None:
    """Run the benchmark from the command line and print measured results."""

    # Run the same reusable workflow that the Day 4 notebook calls.
    comparison, report = run_benchmark()
    # Display validation and untouched test metrics for every pre-specified candidate.
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    # Print the selected model and explicit target-gate outcomes.
    print(f"Selected model: {report['selected_model']}")
    print(f"Selected test metrics: {report['selected_model_test_metrics']}")
    print(f"Roadmap gates: {report['roadmap_gates']}")
    print(f"Artifacts: {ARTIFACT_DIR}")


# Run this module directly for the same result without requiring notebook cells.
if __name__ == "__main__":
    main()
