"""Build deterministic client actions and scenario-based expected-value estimates."""

# Standard-library settings and paths keep the batch workflow easy to reproduce.
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# DuckDB supplies the Day 6 scores and Day 7 attributions and stores the Day 8 result.
import duckdb

# NumPy/pandas implement transparent row calculations and allocation ordering.
import numpy as np
import pandas as pd

# Reuse the established warehouse and artifact paths from the ML package.
from src.ml.train_churn import ARTIFACT_DIR, WAREHOUSE_PATH


# Step 0: Keep policy settings together so reviewers can inspect and version them.
# Fixed score cutoffs make the churn-tier rules readable and versionable.
POLICY_VERSION = "day08-v1"
HIGH_CHURN_PROBABILITY = 0.22
MODERATE_CHURN_PROBABILITY = 0.16
# The campaign budget is a planning scenario, not a broker-approved spend limit.
CAMPAIGN_BUDGET_INR = 500.0
# The first offer waives estimated brokerage for this many calendar days.
ZERO_BROKERAGE_DAYS = 15
# Contact and offer values below are explicit scenario assumptions, not measured costs.
RISK_DESK_CONTACT_COST_INR = 1.50
PORTFOLIO_REVIEW_COST_INR = 2.00
RM_REVIEW_COST_INR = 1.50
DIGITAL_NUDGE_COST_INR = 0.25
# Ignore floating-point dust around zero so a mathematically break-even action is not funded.
NET_VALUE_TOLERANCE_INR = 1e-9
# Relative reductions in modeled churn probability are assumptions for sensitivity analysis.
ACTION_UPLIFT_ASSUMPTIONS = {
    "Zero-Brokerage 15-Day Cashback + Risk Desk Call": 0.20,
    "Portfolio Health Review": 0.20,
    "Relationship Manager Portfolio Review": 0.15,
    "Digital Education Nudge": 0.10,
    "Monitor / No Funded Action": 0.00,
}

# The Day 7 tree attribution fields that describe F&O pressure on the positive class.
FNO_SHAP_COLUMNS = [
    "shap__numeric__fno_loss_to_deposit_pct_90d",
    "shap__numeric__fno_loss_weeks_90d",
    "shap__numeric__fno_loss_trade_count_90d",
    "shap__numeric__fno_realized_pnl_90d_inr",
]


# Step 1: Read the score and explanation tables and join them at client grain.
def _load_policy_inputs(warehouse_path: Path) -> pd.DataFrame:
    """Join client scores to their SHAP evidence while preserving one row per client."""

    # Open the warehouse read-only because policy construction consumes, not rewrites, inputs.
    with duckdb.connect(str(warehouse_path), read_only=True) as connection:
        # Retain the specific score/value fields needed by the decision rules.
        score_frame = connection.execute(
            """
            SELECT
                client_id,
                persona_name,
                score_cohort_role,
                calibrated_churn_probability,
                brokerage_clv_12m_inr,
                brokerage_365d_inr,
                brokerage_at_risk_inr,
                sip_aum_inr,
                fo_trade_share_365d
            FROM client_scores
            """
        ).fetchdf()
        # Keep SHAP's readable local drivers and the numeric attributions used for F&O rules.
        shap_selection = [
            "client_id",
            "positive_risk_drivers",
            "protective_drivers",
            *FNO_SHAP_COLUMNS,
        ]
        available_columns = {
            row[0]
            for row in connection.execute(
                "DESCRIBE client_shap_explanations"
            ).fetchall()
        }
        missing_columns = sorted(set(shap_selection) - available_columns)
        if missing_columns:
            raise ValueError(
                "Day 7 SHAP output is missing required policy fields: "
                f"{missing_columns}"
            )
        shap_frame = connection.execute(
            f"SELECT {', '.join(shap_selection)} FROM client_shap_explanations"
        ).fetchdf()

    # A one-to-one validated join prevents accidental row multiplication.
    policy_frame = score_frame.merge(
        shap_frame,
        on="client_id",
        how="inner",
        validate="one_to_one",
    )
    if len(policy_frame) != len(score_frame):
        raise ValueError("Day 6 scores and Day 7 explanations must cover identical clients.")
    if policy_frame["client_id"].duplicated().any():
        raise ValueError("Day 8 policy input must contain one row per client_id.")

    # A missing SHAP number is treated as no evidence, not as positive risk evidence.
    policy_frame[FNO_SHAP_COLUMNS] = policy_frame[FNO_SHAP_COLUMNS].fillna(0.0)
    return policy_frame


# Step 2: Convert calibrated probabilities into readable policy bands.
def assign_churn_tiers(
    churn_probability: pd.Series,
) -> pd.Series:
    """Apply explicit probability cutoffs and return stable low/moderate/high labels."""

    # Start every row as low; subsequent masks upgrade only rows meeting a threshold.
    tiers = pd.Series("Low", index=churn_probability.index, dtype="object")
    moderate_mask = churn_probability >= MODERATE_CHURN_PROBABILITY
    high_mask = churn_probability >= HIGH_CHURN_PROBABILITY
    tiers.loc[moderate_mask] = "Moderate"
    tiers.loc[high_mask] = "High"
    return tiers


# Step 3: Convert positive client-value estimates into portfolio-relative tiers.
def assign_clv_tiers(clv_value: pd.Series) -> tuple[pd.Series, dict[str, float]]:
    """Use positive-CLV median and upper-quartile cutoffs and report their values."""

    # Zero-value accounts remain Low instead of becoming valuable when quantiles tie at zero.
    positive_values = clv_value.loc[clv_value > 0]
    if positive_values.empty:
        tiers = pd.Series("Low", index=clv_value.index, dtype="object")
        return tiers, {"median_positive_inr": 0.0, "upper_quartile_positive_inr": 0.0}

    # Quantiles adapt to positive portfolio values and are stable for a fixed input dataset.
    median_clv = float(positive_values.quantile(0.50))
    upper_quartile_clv = float(positive_values.quantile(0.75))
    tiers = pd.Series("Low", index=clv_value.index, dtype="object")
    tiers.loc[clv_value.ge(median_clv) & clv_value.gt(0)] = "Moderate"
    tiers.loc[clv_value.ge(upper_quartile_clv) & clv_value.gt(0)] = "High"
    return tiers, {
        "median_positive_inr": median_clv,
        "upper_quartile_positive_inr": upper_quartile_clv,
    }


# Step 4: Create the transparent local SHAP signal used by one specialist rule.
def _assign_fno_shap_signal(frame: pd.DataFrame) -> pd.Series:
    """Sum positive F&O-related SHAP contributions into a transparent local signal."""

    # Only positive terms raise the raw model margin toward the inactivity event.
    positive_fno_values = frame[FNO_SHAP_COLUMNS].clip(lower=0.0)
    return positive_fno_values.sum(axis=1)


# Step 5: Apply ordered business conditions and write a reason beside each proposal.
def _select_proposed_actions(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Map tier, persona, holdings, and local F&O evidence to deterministic proposals."""

    # The default action is to monitor, so rows need clear evidence to receive outreach.
    proposed = pd.Series(
        "Monitor / No Funded Action", index=frame.index, dtype="object"
    )
    reasons = pd.Series("No rule matched; continue standard service.", index=frame.index)

    # Highest priority: a high-value F&O persona with high churn and positive F&O risk evidence.
    fno_priority = (
        frame["churn_tier"].eq("High")
        & frame["clv_tier"].eq("High")
        & frame["persona_name"].eq("F&O-Oriented Traders")
        & frame["fno_positive_shap_score"].gt(0)
    )
    proposed.loc[fno_priority] = "Zero-Brokerage 15-Day Cashback + Risk Desk Call"
    reasons.loc[fno_priority] = (
        "High churn tier + high brokerage CLV + F&O persona + positive local F&O SHAP evidence."
    )

    # SIP holders with meaningful value get an account review before fee incentives.
    sip_review = (
        ~fno_priority
        & frame["sip_aum_inr"].gt(0)
        & frame["clv_tier"].isin(["Moderate", "High"])
        & frame["churn_tier"].isin(["Moderate", "High"])
    )
    proposed.loc[sip_review] = "Portfolio Health Review"
    reasons.loc[sip_review] = (
        "SIP holding + moderate/high CLV + moderate/high churn tier; review portfolio needs."
    )

    # Other valuable clients receive a human review when their score is not low.
    rm_review = (
        ~fno_priority
        & ~sip_review
        & frame["clv_tier"].eq("High")
        & frame["churn_tier"].isin(["Moderate", "High"])
    )
    proposed.loc[rm_review] = "Relationship Manager Portfolio Review"
    reasons.loc[rm_review] = "High CLV + moderate/high churn tier; request a human-led review."

    # Lower-value high-risk clients get a small digital touch before staff-intensive outreach.
    digital_nudge = (
        ~fno_priority
        & ~sip_review
        & ~rm_review
        & frame["churn_tier"].eq("High")
    )
    proposed.loc[digital_nudge] = "Digital Education Nudge"
    reasons.loc[digital_nudge] = "High churn tier with no higher-priority value/persona rule."
    return proposed, reasons


# Step 6: Translate the proposal and its assumptions into per-client scenario values.
def _estimate_action_economics(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate scenario benefits and costs for each proposed action."""

    # Copy before adding policy-only fields so the source score frame stays unchanged.
    result = frame.copy()
    result["assumed_relative_retention_uplift"] = result["proposed_action"].map(
        ACTION_UPLIFT_ASSUMPTIONS
    ).fillna(0.0)
    result["estimated_action_cost_inr"] = 0.0

    # Cost the waived commission from the observed annual brokerage pace for the offer window.
    cashback_action = result["proposed_action"].eq(
        "Zero-Brokerage 15-Day Cashback + Risk Desk Call"
    )
    result.loc[cashback_action, "estimated_action_cost_inr"] = (
        result.loc[cashback_action, "brokerage_365d_inr"]
        * ZERO_BROKERAGE_DAYS
        / 365.0
        + RISK_DESK_CONTACT_COST_INR
    )
    # Staff and digital action costs are explicit planning assumptions in rupees per client.
    action_costs = {
        "Portfolio Health Review": PORTFOLIO_REVIEW_COST_INR,
        "Relationship Manager Portfolio Review": RM_REVIEW_COST_INR,
        "Digital Education Nudge": DIGITAL_NUDGE_COST_INR,
    }
    for action_name, cost_inr in action_costs.items():
        result.loc[result["proposed_action"].eq(action_name), "estimated_action_cost_inr"] = cost_inr

    # Relative uplift means a fraction of current predicted churn probability is reduced.
    result["assumed_absolute_probability_reduction"] = (
        result["calibrated_churn_probability"]
        * result["assumed_relative_retention_uplift"]
    )
    # Expected retained brokerage is probability reduction times the discounted CLV scenario.
    result["expected_retained_brokerage_inr"] = (
        result["assumed_absolute_probability_reduction"]
        * result["brokerage_clv_12m_inr"]
    )
    result["expected_net_value_inr"] = (
        result["expected_retained_brokerage_inr"]
        - result["estimated_action_cost_inr"]
    )
    result["expected_roi"] = np.divide(
        result["expected_net_value_inr"],
        result["estimated_action_cost_inr"],
        out=np.zeros(len(result), dtype="float64"),
        where=result["estimated_action_cost_inr"].to_numpy() > 0,
    )
    return result


# Step 7: Rank positive-net proposals and accept only whole actions within the cap.
def _allocate_campaign_budget(
    economics_frame: pd.DataFrame,
    budget_inr: float,
) -> pd.DataFrame:
    """Fund positive-net actions by deterministic net-value-per-rupee priority."""

    # Initialize every account as monitored until it passes ROI and budget checks.
    result = economics_frame.copy()
    result["recommended_action"] = "Monitor / No Funded Action"
    result["recommendation_status"] = "monitor"
    result["decision_reason"] = result["rule_reason"]
    result["budget_rank"] = pd.Series(pd.NA, index=result.index, dtype="Int64")

    # A positive net value is required before a row competes for limited campaign funds.
    positive_net_mask = (
        result["proposed_action"].ne("Monitor / No Funded Action")
        & result["expected_net_value_inr"].gt(NET_VALUE_TOLERANCE_INR)
    )
    candidates = result.loc[positive_net_mask].copy()
    # Highest value per rupee is prioritized; client ID gives deterministic tie-breaking.
    candidates["net_value_per_cost"] = (
        candidates["expected_net_value_inr"]
        / candidates["estimated_action_cost_inr"].replace(0, np.nan)
    )
    candidates = candidates.sort_values(
        ["net_value_per_cost", "expected_net_value_inr", "client_id"],
        ascending=[False, False, True],
        kind="mergesort",
    )

    # Walk the sorted candidates once, accepting a whole action only if budget remains.
    remaining_budget = float(budget_inr)
    running_spend = 0.0
    for rank, (row_index, candidate) in enumerate(candidates.iterrows(), start=1):
        action_cost = float(candidate["estimated_action_cost_inr"])
        result.loc[row_index, "budget_rank"] = rank
        if action_cost <= remaining_budget + 1e-9:
            running_spend += action_cost
            remaining_budget = max(0.0, budget_inr - running_spend)
            result.loc[row_index, "recommended_action"] = candidate["proposed_action"]
            result.loc[row_index, "recommendation_status"] = "funded"
            result.loc[row_index, "decision_reason"] = candidate["rule_reason"]
        else:
            # A positive-net action may still be deferred when the remaining budget is too small.
            result.loc[row_index, "recommendation_status"] = "budget_deferred"
            result.loc[row_index, "decision_reason"] = (
                "Positive expected net value, but remaining campaign budget is insufficient."
            )

    # Separate negative economics from budget deferrals for an auditable reason code.
    negative_net_mask = (
        result["proposed_action"].ne("Monitor / No Funded Action")
        & result["expected_net_value_inr"].le(NET_VALUE_TOLERANCE_INR)
    )
    result.loc[negative_net_mask, "recommendation_status"] = "non_positive_net_value"
    result.loc[negative_net_mask, "decision_reason"] = (
        "Estimated action cost is greater than or equal to scenario-based retained value."
    )
    return result


# Step 8: Orchestrate, verify, and persist the complete client-level policy output.
def run_nba_workflow(
    warehouse_path: Path = WAREHOUSE_PATH,
    artifact_dir: Path = ARTIFACT_DIR,
    campaign_budget_inr: float = CAMPAIGN_BUDGET_INR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create one recommendation per client and persist scenario metrics and decisions."""

    # Reject nonsensical budgets before touching the warehouse or writing output files.
    if not np.isfinite(campaign_budget_inr) or campaign_budget_inr < 0:
        raise ValueError("campaign_budget_inr must be a finite non-negative amount.")

    # Join model scores with local SHAP and persona/value context.
    policy_frame = _load_policy_inputs(warehouse_path)
    policy_frame["churn_tier"] = assign_churn_tiers(
        policy_frame["calibrated_churn_probability"]
    )
    policy_frame["clv_tier"], clv_cutoffs = assign_clv_tiers(
        policy_frame["brokerage_clv_12m_inr"]
    )
    policy_frame["fno_positive_shap_score"] = _assign_fno_shap_signal(policy_frame)

    # Apply ordered business rules so one client receives at most one proposed action.
    proposed_actions, rule_reasons = _select_proposed_actions(policy_frame)
    policy_frame["proposed_action"] = proposed_actions
    policy_frame["rule_reason"] = rule_reasons
    economics_frame = _estimate_action_economics(policy_frame)

    # Allocate whole actions within the configured campaign budget.
    recommendation_frame = _allocate_campaign_budget(
        economics_frame,
        budget_inr=float(campaign_budget_inr),
    )

    # Confirm the one-client grain, non-negative costs, budget cap, and finite economics.
    if recommendation_frame["client_id"].duplicated().any():
        raise ValueError("NBA output must contain one recommendation per client_id.")
    if recommendation_frame["estimated_action_cost_inr"].lt(0).any():
        raise ValueError("Estimated action costs cannot be negative.")
    funded_spend = float(
        recommendation_frame.loc[
            recommendation_frame["recommendation_status"] == "funded",
            "estimated_action_cost_inr",
        ].sum()
    )
    if funded_spend > campaign_budget_inr + 1e-6:
        raise AssertionError("Funded recommendations exceed the campaign budget.")
    economics_columns = [
        "expected_retained_brokerage_inr",
        "expected_net_value_inr",
        "estimated_action_cost_inr",
        "assumed_relative_retention_uplift",
    ]
    if not np.isfinite(recommendation_frame[economics_columns].to_numpy()).all():
        raise ValueError("NBA value calculations contain non-finite numbers.")

    # Persist one full explanation row per client for the Day 9 API and review notebook.
    artifact_dir.mkdir(parents=True, exist_ok=True)
    recommendation_path = artifact_dir / "day08_nba_recommendations.csv"
    report_path = artifact_dir / "day08_nba_report.json"
    recommendation_frame.to_csv(recommendation_path, index=False)
    with duckdb.connect(str(warehouse_path)) as connection:
        connection.register("day08_nba_frame", recommendation_frame)
        connection.execute(
            "CREATE OR REPLACE TABLE client_nba_recommendations AS "
            "SELECT * FROM day08_nba_frame"
        )
        connection.unregister("day08_nba_frame")

    # Separate funded spend from hypothetical cost if every proposal were accepted.
    recommendation_frame["funded_action_cost_inr"] = np.where(
        recommendation_frame["recommendation_status"].eq("funded"),
        recommendation_frame["estimated_action_cost_inr"],
        0.0,
    )
    recommendation_frame["funded_expected_net_value_inr"] = np.where(
        recommendation_frame["recommendation_status"].eq("funded"),
        recommendation_frame["expected_net_value_inr"],
        0.0,
    )
    # Summarize outcomes by status so deferred value is never reported as realized spend.
    action_summary = (
        recommendation_frame.groupby(
            ["proposed_action", "recommended_action", "recommendation_status"],
            dropna=False,
        )
        .agg(
            client_count=("client_id", "size"),
            proposed_cost_if_all_selected_inr=("estimated_action_cost_inr", "sum"),
            funded_campaign_spend_inr=("funded_action_cost_inr", "sum"),
            scenario_retained_brokerage_if_all_selected_inr=(
                "expected_retained_brokerage_inr",
                "sum",
            ),
            scenario_net_value_if_all_selected_inr=("expected_net_value_inr", "sum"),
            funded_expected_net_value_inr=("funded_expected_net_value_inr", "sum"),
        )
        .reset_index()
    )
    funded_rows = recommendation_frame[
        recommendation_frame["recommendation_status"] == "funded"
    ]
    report: dict[str, Any] = {
        "project": "FinPulse AI deterministic next-best-action scenario",
        "policy_version": POLICY_VERSION,
        "client_count": int(len(recommendation_frame)),
        "campaign_budget_inr": float(campaign_budget_inr),
        "funded_client_count": int(len(funded_rows)),
        "budget_deferred_client_count": int(
            (recommendation_frame["recommendation_status"] == "budget_deferred").sum()
        ),
        "non_positive_net_value_client_count": int(
            (
                recommendation_frame["recommendation_status"]
                == "non_positive_net_value"
            ).sum()
        ),
        "funded_campaign_cost_inr": funded_spend,
        "funded_expected_retained_brokerage_inr": float(
            funded_rows["expected_retained_brokerage_inr"].sum()
        ),
        "funded_expected_net_value_inr": float(
            funded_rows["expected_net_value_inr"].sum()
        ),
        "remaining_campaign_budget_inr": float(campaign_budget_inr - funded_spend),
        "churn_thresholds": {
            "high_probability": HIGH_CHURN_PROBABILITY,
            "moderate_probability": MODERATE_CHURN_PROBABILITY,
        },
        "clv_tier_thresholds_inr": clv_cutoffs,
        "uplift_assumptions_relative": ACTION_UPLIFT_ASSUMPTIONS,
        "cost_assumptions_inr": {
            "portfolio_health_review": PORTFOLIO_REVIEW_COST_INR,
            "relationship_manager_review": RM_REVIEW_COST_INR,
            "digital_education_nudge": DIGITAL_NUDGE_COST_INR,
            "risk_desk_contact": RISK_DESK_CONTACT_COST_INR,
            "zero_brokerage_offer_days": ZERO_BROKERAGE_DAYS,
        },
        "allocation_method": (
            "Deterministic greedy budget allocation by expected net value per rupee, "
            "then expected net value, then ascending client_id."
        ),
        "causal_note": (
            "Uplift and action costs are scenario assumptions, not measured intervention effects. "
            "Expected net value is a planning estimate and must not be presented as guaranteed savings."
        ),
        "action_summary": action_summary.to_dict(orient="records"),
        "persistence": {
            "duckdb_table": "client_nba_recommendations",
            "client_export": recommendation_path.name,
        },
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return recommendation_frame, report


# Step 9: Provide a beginner-friendly command-line summary for a full batch run.
def main() -> None:
    """Run Day 8 policy rules and print budget and action summaries."""

    # Show the portfolio decision totals and a few top-priority funded examples.
    recommendations, report = run_nba_workflow()
    print("Clients evaluated:", report["client_count"])
    print("Funded recommendations:", report["funded_client_count"])
    print("Campaign spend:", round(report["funded_campaign_cost_inr"], 2))
    print("Expected net value scenario:", round(report["funded_expected_net_value_inr"], 2))
    print("Action summary:")
    print(pd.DataFrame(report["action_summary"]).to_string(index=False))
    print("Top funded clients:")
    print(
        recommendations.loc[
            recommendations["recommendation_status"] == "funded",
            [
                "client_id",
                "recommended_action",
                "expected_net_value_inr",
                "expected_roi",
                "decision_reason",
            ],
        ]
        .sort_values("expected_net_value_inr", ascending=False)
        .head(10)
        .to_string(index=False)
    )


# Run from the repository root with `python -m src.ml.nba_engine`.
if __name__ == "__main__":
    main()
