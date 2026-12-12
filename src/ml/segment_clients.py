"""Build four probabilistic broking personas with robust scaling, PCA, and GMM."""

# Standard-library helpers keep paths, report timestamps, and saved versions portable.
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# DuckDB reads the source tables and stores the final client score table.
import duckdb

# Joblib stores the preprocessing objects and fitted mixture model together.
import joblib

# NumPy and pandas prepare clustering features and readable persona profiles.
import numpy as np
import pandas as pd

# Scikit-learn scales features, reduces dimensions, fits GMMs, and evaluates groups.
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler

# Reuse shared dates, model input columns, and the Day 5 value calculation.
from src.config import OBSERVATION_CUTOFF, RANDOM_SEED, WAREHOUSE_PATH
from src.ml.clv_engine import calculate_discounted_brokerage_clv
from src.ml.train_churn import (
    ARTIFACT_DIR,
    load_client_features,
    make_signup_cohort_split,
)


# The project asks for five continuous principal components and four personas.
PCA_COMPONENTS = 5
PERSONA_COMPONENTS = 4
# Compare nearby component counts so the four-persona choice has context.
COMPONENT_COUNTS = tuple(range(2, 9))
# Cap silhouette calculations at a reproducible sample to control runtime.
SILHOUETTE_SAMPLE_SIZE = 2_500
# These numeric features describe behavior, investment value, risk, and service needs.
# Demographics and account setup fields are excluded from persona construction.
CLUSTER_FEATURES = [
    "inactive_30d_flag",
    "inactive_60d_flag",
    "inactive_90d_flag",
    "trade_count_365d",
    "days_since_last_trade",
    "avg_inter_trade_gap_days",
    "max_inter_trade_gap_days",
    "rolling_turnover_30d_inr",
    "turnover_90d_inr",
    "brokerage_90d_inr",
    "turnover_365d_inr",
    "brokerage_365d_inr",
    "current_month_trade_count",
    "previous_month_trade_count",
    "mom_order_velocity_change_pct",
    "fno_trade_count_90d",
    "fno_realized_pnl_90d_inr",
    "fno_loss_trade_count_90d",
    "fno_loss_weeks_90d",
    "fno_loss_to_deposit_pct_90d",
    "margin_shortfall_count_90d",
    "holdings_count",
    "portfolio_invested_value_inr",
    "portfolio_current_value_inr",
    "portfolio_unrealized_pnl_pct",
    "open_ticket_count_90d",
    "escalated_ticket_count_90d",
    "recency_quintile",
    "frequency_quintile",
    "monetary_quintile",
    "fo_trade_share_365d",
    "sip_aum_inr",
]
# These non-negative monetary/count fields have long tails, so log1p softens extremes.
LOG_TRANSFORM_FEATURES = [
    "days_since_last_trade",
    "avg_inter_trade_gap_days",
    "max_inter_trade_gap_days",
    "trade_count_365d",
    "rolling_turnover_30d_inr",
    "turnover_90d_inr",
    "brokerage_90d_inr",
    "turnover_365d_inr",
    "brokerage_365d_inr",
    "current_month_trade_count",
    "previous_month_trade_count",
    "fno_trade_count_90d",
    "fno_loss_trade_count_90d",
    "sip_aum_inr",
    "portfolio_current_value_inr",
    "portfolio_invested_value_inr",
    "margin_shortfall_count_90d",
    "holdings_count",
    "fno_loss_weeks_90d",
    "open_ticket_count_90d",
    "escalated_ticket_count_90d",
]
# Signed monetary/percentage fields can have large magnitudes in either direction.
SIGNED_LOG_TRANSFORM_FEATURES = [
    "mom_order_velocity_change_pct",
    "fno_realized_pnl_90d_inr",
    "fno_loss_to_deposit_pct_90d",
    "portfolio_unrealized_pnl_pct",
]


def load_segmentation_frame(
    warehouse_path: Path = WAREHOUSE_PATH,
) -> tuple[pd.DataFrame, list[str]]:
    """Load ABT features and add same-window F&O share and SIP holding value."""

    # Day 4 owns the validated 38-column ABT read and one-row-per-client contract.
    client_frame, model_features = load_client_features(warehouse_path)
    # Open DuckDB for two domain features that were not needed by the churn model.
    connection = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        # Count F&O executions and all executions over the same trailing 365-day window.
        # Using the same cutoff on both counts makes the ratio a like-for-like behavior share.
        trading_mix = connection.execute(
            """
            SELECT
                client_id,
                COUNT(*) FILTER (
                    WHERE segment IN ('FNO_INDEX', 'FNO_STOCK')
                ) AS fno_trade_count_365d,
                COUNT(*) AS trade_count_source_365d
            FROM trades_fno_equity
            WHERE trade_timestamp <= ?
              AND trade_timestamp > CAST(? AS TIMESTAMP) - INTERVAL '365 days'
            GROUP BY client_id
            """,
            [OBSERVATION_CUTOFF, OBSERVATION_CUTOFF],
        ).fetchdf()
        # Sum the current snapshot value of the Mutual_Fund_SIP asset class.
        # This is a point-in-time holding value, not a measured monthly SIP contribution.
        sip_values = connection.execute(
            """
            SELECT
                client_id,
                SUM(current_value_inr) AS sip_aum_inr
            FROM demat_holdings
            WHERE snapshot_date = CAST(? AS DATE)
              AND asset_class = 'Mutual_Fund_SIP'
            GROUP BY client_id
            """,
            [OBSERVATION_CUTOFF[:10]],
        ).fetchdf()
    finally:
        # Close the read handle even if either query fails.
        connection.close()

    # Left joins preserve clients with no F&O trades or no SIP holdings.
    client_frame = client_frame.merge(trading_mix, on="client_id", how="left")
    client_frame = client_frame.merge(sip_values, on="client_id", how="left")
    # Missing child-table matches mean zero observed activity/value in this synthetic snapshot.
    client_frame[["fno_trade_count_365d", "trade_count_source_365d"]] = client_frame[
        ["fno_trade_count_365d", "trade_count_source_365d"]
    ].fillna(0)
    client_frame["sip_aum_inr"] = client_frame["sip_aum_inr"].fillna(0.0)
    # A zero-trade client has no denominator; define its observed F&O share as zero.
    client_frame["fo_trade_share_365d"] = np.divide(
        client_frame["fno_trade_count_365d"],
        client_frame["trade_count_source_365d"],
        out=np.zeros(len(client_frame), dtype="float64"),
        where=client_frame["trade_count_source_365d"].to_numpy() > 0,
    )

    # Confirm the features in the plan exist before constructing the modeling matrix.
    missing_features = sorted(set(CLUSTER_FEATURES) - set(client_frame.columns))
    if missing_features:
        raise ValueError(f"Missing persona features from the warehouse: {missing_features}")
    if client_frame[CLUSTER_FEATURES].isna().any().any():
        raise ValueError("Persona clustering inputs contain NULL values after domain joins.")
    if client_frame["client_id"].duplicated().any():
        raise ValueError("Persona input must contain exactly one row per client_id.")
    return client_frame, model_features


def prepare_clustering_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, RobustScaler, PCA]:
    """Log-compress skew, robust-scale fields, and project them to five components."""

    # Copy only the behavior fields so the source client table remains unchanged.
    feature_frame = frame[CLUSTER_FEATURES].astype("float64").copy()
    # log1p handles zero naturally and reduces the influence of unusually large values.
    feature_frame[LOG_TRANSFORM_FEATURES] = np.log1p(
        feature_frame[LOG_TRANSFORM_FEATURES].clip(lower=0)
    )
    # Signed log keeps negative growth negative and positive growth positive.
    feature_frame[SIGNED_LOG_TRANSFORM_FEATURES] = np.sign(
        feature_frame[SIGNED_LOG_TRANSFORM_FEATURES]
    ) * np.log1p(np.abs(feature_frame[SIGNED_LOG_TRANSFORM_FEATURES]))
    # RobustScaler uses medians and interquartile ranges instead of mean and variance.
    scaler = RobustScaler(quantile_range=(25.0, 75.0))
    robust_features = scaler.fit_transform(feature_frame)
    # PCA compresses correlated feature axes while preserving high-variance directions.
    pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_SEED)
    principal_components = pca.fit_transform(robust_features)
    return principal_components, scaler, pca


def evaluate_component_counts(
    principal_components: np.ndarray,
) -> tuple[pd.DataFrame, dict[int, GaussianMixture]]:
    """Fit nearby GMM sizes and report information criteria and sampled silhouette."""

    # Store each candidate so the planned four-component model can be reused directly.
    candidate_models: dict[int, GaussianMixture] = {}
    diagnostic_rows: list[dict[str, float | int]] = []
    # Compare model complexity rather than assuming every extra cluster is useful.
    for component_count in COMPONENT_COUNTS:
        mixture = GaussianMixture(
            n_components=component_count,
            covariance_type="full",
            reg_covar=1e-5,
            n_init=3,
            max_iter=300,
            random_state=RANDOM_SEED,
        )
        mixture.fit(principal_components)
        # Predict hard assignments only for diagnostics; final rows also keep soft probabilities.
        # Silhouette needs one label per sampled point, while GMM itself remains probabilistic.
        hard_labels = mixture.predict(principal_components)
        sample_size = min(SILHOUETTE_SAMPLE_SIZE, len(principal_components))
        silhouette = silhouette_score(
            principal_components,
            hard_labels,
            sample_size=sample_size,
            random_state=RANDOM_SEED,
        )
        candidate_models[component_count] = mixture
        diagnostic_rows.append(
            {
                "component_count": component_count,
                "bic": float(mixture.bic(principal_components)),
                "aic": float(mixture.aic(principal_components)),
                "silhouette_sampled": float(silhouette),
                "iterations": int(mixture.n_iter_),
                "converged": bool(mixture.converged_),
            }
        )
    diagnostics = pd.DataFrame(diagnostic_rows).sort_values("component_count")
    return diagnostics.reset_index(drop=True), candidate_models


def name_personas(cluster_profiles: pd.DataFrame) -> dict[int, str]:
    """Name four groups from inactivity, trading activity, and F&O behavior."""

    # Assign one group at a time so each behavior label describes a unique component.
    remaining_clusters = set(int(value) for value in cluster_profiles.index)
    persona_names: dict[int, str] = {}
    matching_rules = [
        ("days_since_last_trade", "Low-Engagement / Dormant Clients"),
        ("fo_trade_share_365d", "F&O-Oriented Traders"),
        ("trade_count_365d", "High-Frequency / Multi-Segment Traders"),
    ]
    for profile_column, persona_name in matching_rules:
        # The first rule chooses the largest recency; the next rules choose high activity.
        selected_cluster = max(
            remaining_clusters,
            key=lambda cluster_id: float(cluster_profiles.loc[cluster_id, profile_column]),
        )
        persona_names[selected_cluster] = persona_name
        remaining_clusters.remove(selected_cluster)
    # The final component is the broad portfolio/SIP-oriented group by elimination.
    remaining_cluster = next(iter(remaining_clusters))
    persona_names[remaining_cluster] = "Balanced Retail Investors"
    return persona_names


def build_persona_profiles(
    frame: pd.DataFrame,
    component_labels: np.ndarray,
    persona_names: dict[int, str],
) -> pd.DataFrame:
    """Summarize behavior and held-out outcome rate after clustering is complete."""

    # Copy a profile-only view and append the component label after unsupervised fitting.
    profile_frame = frame[CLUSTER_FEATURES + ["is_churned_30d"]].copy()
    profile_frame["cluster_id"] = component_labels
    # Means compare population tendencies; prefixed medians show a typical row robustly.
    grouped_features = profile_frame.groupby("cluster_id")[CLUSTER_FEATURES]
    profiles = grouped_features.mean()
    median_profiles = grouped_features.median().add_prefix("median_")
    profiles = profiles.join(median_profiles)
    cluster_sizes = profile_frame.groupby("cluster_id").size()
    # Churn rate is a mean of binary labels, not the median label value.
    cluster_churn_rate = profile_frame.groupby("cluster_id")["is_churned_30d"].mean()
    profiles["is_churned_30d"] = cluster_churn_rate
    profiles["client_count"] = cluster_sizes
    profiles["cluster_share_pct"] = 100.0 * profiles["client_count"] / len(frame)
    profiles["churn_rate_pct"] = 100.0 * profiles["is_churned_30d"]
    profiles["sip_client_share_pct"] = 100.0 * profile_frame.groupby("cluster_id")[
        "sip_aum_inr"
    ].apply(lambda values: float((values > 0).mean()))
    profiles["persona_name"] = pd.Series(persona_names)
    return profiles.reset_index()


def run_segmentation_workflow(
    warehouse_path: Path = WAREHOUSE_PATH,
    artifact_dir: Path = ARTIFACT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit four personas, enrich all clients, and persist assignments in DuckDB."""

    # Load every client and attach F&O mix and SIP AUM from the point-in-time source tables.
    frame, model_features = load_segmentation_frame(warehouse_path)
    # Transform behavior fields using only unsupervised inputs, never the churn target.
    principal_components, scaler, pca = prepare_clustering_matrix(frame)
    # Compare k=2..8 using BIC/AIC and a reproducible silhouette sample.
    diagnostics, candidate_models = evaluate_component_counts(principal_components)
    # Four personas are the requested project deliverable; retain their candidate fit.
    selected_model = candidate_models[PERSONA_COMPONENTS]
    component_ids = selected_model.predict(principal_components)
    membership_probabilities = selected_model.predict_proba(principal_components)

    # Profile and name groups after fitting; labels are descriptive, not model inputs.
    raw_profiles = frame.assign(cluster_id=component_ids).groupby("cluster_id")[
        CLUSTER_FEATURES
    ].mean()
    persona_names = name_personas(raw_profiles)
    profiles = build_persona_profiles(frame, component_ids, persona_names)
    # Save one membership probability per component so ambiguity remains visible.
    score_frame = frame.copy()
    score_frame["cluster_id"] = component_ids.astype(int)
    score_frame["persona_name"] = score_frame["cluster_id"].map(persona_names)
    score_frame["persona_probability"] = membership_probabilities.max(axis=1)
    for component_index in range(PERSONA_COMPONENTS):
        score_frame[f"persona_probability_{component_index}"] = membership_probabilities[
            :, component_index
        ]

    # Restore the chronological cohort tag so downstream readers know score provenance.
    cohort_masks, _ = make_signup_cohort_split(frame)
    score_frame["score_cohort_role"] = "test"
    score_frame.loc[cohort_masks["train"], "score_cohort_role"] = "train_in_sample"
    score_frame.loc[cohort_masks["validation"], "score_cohort_role"] = "validation_in_sample"

    # Apply the existing Day 5 calibrated classifier to every client for a complete table.
    # The cohort role below distinguishes which of these predictions are genuinely held out.
    calibrated_model_path = artifact_dir / "day05_calibrated_churn_model.joblib"
    if not calibrated_model_path.exists():
        raise FileNotFoundError(
            f"Day 5 calibrated model not found at {calibrated_model_path}. "
            "Run `python -m src.ml.clv_engine` before Day 6."
        )
    calibrated_model = joblib.load(calibrated_model_path)
    # The fitted scikit-learn pipeline expects the complete original ABT feature order.
    model_inputs = frame[model_features]
    score_frame["calibrated_churn_probability"] = calibrated_model.predict_proba(
        model_inputs
    )[:, 1]
    # Reuse Day 5's documented run-rate value scenario for all 15,000 client rows.
    clv_values = calculate_discounted_brokerage_clv(frame["brokerage_365d_inr"])
    score_frame["brokerage_clv_12m_inr"] = clv_values[
        "discounted_brokerage_clv_12m_inr"
    ].to_numpy()
    # This is an expected exposure proxy: probability of churn times projected CLV.
    # It is not a guaranteed loss amount or a causal estimate of preventable revenue.
    score_frame["brokerage_at_risk_inr"] = (
        score_frame["calibrated_churn_probability"]
        * score_frame["brokerage_clv_12m_inr"]
    )
    # Keep source columns and append the derived ML/business scores and persona membership.
    ordered_score_columns = list(dict.fromkeys([
        *frame.columns,
        "sip_aum_inr",
        "fo_trade_share_365d",
        "cluster_id",
        "persona_name",
        "persona_probability",
        *[f"persona_probability_{index}" for index in range(PERSONA_COMPONENTS)],
        "score_cohort_role",
        "calibrated_churn_probability",
        "brokerage_clv_12m_inr",
        "brokerage_at_risk_inr",
    ]))
    # Keep the two domain join helper counts in the saved table for auditability.
    ordered_score_columns.extend(
        ["fno_trade_count_365d", "trade_count_source_365d"]
    )
    score_frame = score_frame[ordered_score_columns]

    # Confirm all clients have one cluster and valid soft probabilities summing to one.
    probability_columns = [
        f"persona_probability_{index}" for index in range(PERSONA_COMPONENTS)
    ]
    probability_sums = score_frame[probability_columns].sum(axis=1)
    if score_frame["client_id"].duplicated().any() or len(score_frame) != len(frame):
        raise ValueError("The client score output must preserve one row per source client.")
    if not np.allclose(probability_sums, 1.0, atol=1e-6):
        raise ValueError("GMM membership probabilities must sum to one for each client.")
    if score_frame["persona_name"].isna().any():
        raise ValueError("Every assigned GMM component must map to a persona name.")

    # Save the full fitted transform chain so new client rows use the same geometry.
    # A downstream scorer must apply the same feature order, transforms, scaler, and PCA.
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "day06_persona_pipeline.joblib"
    report_path = artifact_dir / "day06_persona_report.json"
    profile_path = artifact_dir / "day06_persona_profiles.csv"
    score_path = artifact_dir / "day06_client_scores.csv"
    joblib.dump(
        {
            "feature_columns": CLUSTER_FEATURES,
            "log_transform_columns": LOG_TRANSFORM_FEATURES,
            "scaler": scaler,
            "pca": pca,
            "gmm": selected_model,
            "persona_names": persona_names,
        },
        model_path,
        compress=3,
    )
    profiles.to_csv(profile_path, index=False)
    score_frame.to_csv(score_path, index=False)

    # Replace the derived table from one registered pandas snapshot in a single SQL statement.
    # This avoids inserting a partially written batch if materialization fails.
    connection = duckdb.connect(str(warehouse_path))
    try:
        connection.register("day06_client_score_frame", score_frame)
        connection.execute(
            "CREATE OR REPLACE TABLE client_scores AS "
            "SELECT * FROM day06_client_score_frame"
        )
        connection.unregister("day06_client_score_frame")
    finally:
        # Always release DuckDB's writable handle after materializing the output table.
        connection.close()

    # Record observed criteria honestly; requested thresholds are not forced outcomes.
    # Keeping the chosen k beside the BIC minimum makes the roadmap trade-off auditable.
    selected_diagnostic = diagnostics.loc[
        diagnostics["component_count"] == PERSONA_COMPONENTS
    ].iloc[0]
    minimum_bic_components = int(
        diagnostics.loc[diagnostics["bic"].idxmin(), "component_count"]
    )
    report: dict[str, Any] = {
        "project": "FinPulse AI synthetic brokerage churn and client personas",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "observation_cutoff": OBSERVATION_CUTOFF,
        "client_count": int(len(score_frame)),
        "cluster_feature_columns": CLUSTER_FEATURES,
        "log1p_feature_columns": LOG_TRANSFORM_FEATURES,
        "signed_log1p_feature_columns": SIGNED_LOG_TRANSFORM_FEATURES,
        "excluded_from_clustering": [
            "client_id",
            "signup_date",
            "age",
            "client_tenure_days",
            "initial_margin_dep",
            "rm_assigned_flag",
            "city_tier",
            "acquisition_channel",
            "kyc_segment",
            "annual_income_band",
            "is_churned_30d",
            "calibrated_churn_probability",
            "brokerage_clv_12m_inr",
            "brokerage_at_risk_inr",
        ],
        "transform": {
            "scaler": "RobustScaler (median and interquartile range)",
            "pca_components": PCA_COMPONENTS,
            "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "pca_cumulative_explained_variance": float(
                pca.explained_variance_ratio_.sum()
            ),
        },
        "model_selection": {
            "selected_persona_components": PERSONA_COMPONENTS,
            "component_counts_compared": list(COMPONENT_COUNTS),
            "bic_minimum_components": minimum_bic_components,
            "four_component_bic_is_minimum": bool(
                minimum_bic_components == PERSONA_COMPONENTS
            ),
            "four_component_bic": float(selected_diagnostic["bic"]),
            "four_component_aic": float(selected_diagnostic["aic"]),
            "four_component_silhouette": float(
                selected_diagnostic["silhouette_sampled"]
            ),
            "four_component_silhouette_above_0_35": bool(
                selected_diagnostic["silhouette_sampled"] > 0.35
            ),
            "silhouette_sample_size": min(
                SILHOUETTE_SAMPLE_SIZE, len(score_frame)
            ),
            "four_component_converged": bool(selected_diagnostic["converged"]),
        },
        "persona_names": {str(key): value for key, value in persona_names.items()},
        "persona_profiles": profiles.to_dict(orient="records"),
        "component_diagnostics": diagnostics.to_dict(orient="records"),
        "persistence": {
            "duckdb_table": "client_scores",
            "model_artifact": model_path.name,
            "persona_profile_csv": profile_path.name,
            "client_score_csv": score_path.name,
        },
        "score_provenance_note": (
            "The calibrated Day 5 model is scored on all clients to populate the table. "
            "Training and validation rows are in-sample for their respective model stages; "
            "the newest signup cohort remains the only untouched test cohort."
        ),
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return score_frame, profiles, report


def main() -> None:
    """Run Day 6 persona segmentation and print profile and model-selection evidence."""

    # Run the complete pipeline and show compact summaries a beginner can inspect.
    client_scores, persona_profiles, report = run_segmentation_workflow()
    print("Scored clients:", len(client_scores))
    print("Component diagnostics:")
    print(pd.DataFrame(report["component_diagnostics"]).round(4).to_string(index=False))
    print("Persona profiles:")
    # Keep the terminal summary focused while the CSV retains all profile statistics.
    summary_columns = [
        "persona_name",
        "client_count",
        "cluster_share_pct",
        "days_since_last_trade",
        "trade_count_365d",
        "fo_trade_share_365d",
        "sip_aum_inr",
        "sip_client_share_pct",
        "churn_rate_pct",
    ]
    print(persona_profiles[summary_columns].round(2).to_string(index=False))
    print("Saved DuckDB table: client_scores")
    print("Persona report:", ARTIFACT_DIR / "day06_persona_report.json")


# Run this module from the repository root with `python -m src.ml.segment_clients`.
if __name__ == "__main__":
    main()
