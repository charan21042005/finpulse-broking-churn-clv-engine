"""Create a small, clearly synthetic serving fixture for a clean Compose launch."""

# Step 1: Import only the database and path tools needed for this demo bootstrap.
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from src.config import WAREHOUSE_PATH


# Step 2: Define predictable personas and actions for an illustrative UI dataset.
PERSONAS = [
    "F&O-Oriented Traders",
    "SIP Investors",
    "Long-Term Investors",
    "Digital-First Traders",
]
CHANNELS = ["Organic_App", "Referral", "Paid_Search", "Sub_Broker_AP"]
ACTIONS = [
    "Zero-Brokerage 15-Day Cashback + Risk Desk Call",
    "Portfolio Health Review",
    "Relationship Manager Portfolio Review",
    "Digital Education Nudge",
]
UPLIFTS = [0.20, 0.20, 0.15, 0.10]
COSTS_INR = [20.0, 2.0, 1.5, 0.25]


def _demo_client_rows() -> list[dict[str, object]]:
    """Build sixteen stable examples with four readable persona labels."""

    # A fixed list makes the container demo repeatable instead of random each boot.
    rows = []
    for index in range(16):
        # Cycle across four personas while varying model outputs and portfolio values.
        persona_index = index % len(PERSONAS)
        probability = 0.10 + (index % 8) * 0.045
        clv_inr = 2_500.0 + (index * 725.0)
        # Create soft memberships with a clear but not absolute winning component.
        memberships = [0.08, 0.08, 0.08, 0.08]
        memberships[persona_index] = 0.76
        # Generate signed local values whose sum reconstructs the model margin delta.
        contribution_a = -0.12 + index * 0.01
        contribution_b = 0.08 if index % 2 else -0.03
        contribution_c = 0.04
        base_margin = -0.25
        rows.append(
            {
                "client_id": f"FPDEMO{index + 1:04d}",
                "signup_date": f"2025-{(index % 12) + 1:02d}-15",
                "acquisition_channel": CHANNELS[index % len(CHANNELS)],
                "current_month_trade_count": max(0, 8 - index),
                "portfolio_current_value_inr": 12_000.0 + index * 2_350.0,
                "is_churned_30d": int(index % 6 == 0),
                "score_cohort_role": "demo_fixture",
                "persona_name": PERSONAS[persona_index],
                "persona_probability": memberships[persona_index],
                "kyc_segment": "Full_Suite_MF" if persona_index == 1 else "Equity_FnO",
                "calibrated_churn_probability": probability,
                "brokerage_clv_12m_inr": clv_inr,
                "brokerage_at_risk_inr": probability * clv_inr,
                "persona_probability_0": memberships[0],
                "persona_probability_1": memberships[1],
                "persona_probability_2": memberships[2],
                "persona_probability_3": memberships[3],
                "positive_risk_drivers": "Recent inactivity raises model score (+0.1 log-odds)",
                "protective_drivers": "Trade frequency lowers model score (-0.1 log-odds)",
                "base_value_log_odds": base_margin,
                "model_log_odds": base_margin + contribution_a + contribution_b + contribution_c,
                "additivity_abs_error": 0.0,
                "shap__numeric__days_since_last_trade": contribution_a,
                "shap__numeric__fno_loss_weeks_90d": contribution_b,
                "shap__numeric__open_ticket_count_90d": contribution_c,
                "proposed_action": ACTIONS[persona_index],
                "recommended_action": ACTIONS[persona_index],
                "recommendation_status": "funded" if index < 4 else "proposed",
                "decision_reason": "Illustrative synthetic demo proposal; no outreach is sent.",
                "rule_reason": "Deterministic demo rule selected this example action.",
                "estimated_action_cost_inr": COSTS_INR[persona_index],
                "assumed_relative_retention_uplift": UPLIFTS[persona_index],
                "expected_retained_brokerage_inr": probability * UPLIFTS[persona_index] * clv_inr,
                "expected_net_value_inr": (
                    probability * UPLIFTS[persona_index] * clv_inr
                    - COSTS_INR[persona_index]
                ),
                "expected_roi": 0.0,
                "budget_rank": index + 1 if index < 4 else None,
            }
        )
    return rows


def create_demo_warehouse(database_path: str | Path = WAREHOUSE_PATH) -> bool:
    """Create demo score, explanation, and action tables only when the DB is empty."""

    # Normalize the configured path and create its parent before DuckDB opens it.
    target_path = Path(database_path).expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Inspect existing tables first so the demo never replaces a prepared warehouse.
    with duckdb.connect(str(target_path)) as connection:
        existing_tables = {
            row[0] for row in connection.execute("SHOW TABLES").fetchall()
        }
        if "client_scores" in existing_tables:
            return False
        if existing_tables:
            raise RuntimeError(
                "The warehouse has tables but no client_scores table; "
                "refusing to overwrite existing data."
            )

        # Build one row per client with explicit numeric types for API validation.
        connection.execute("""
            CREATE TABLE client_scores (
                client_id VARCHAR PRIMARY KEY,
                signup_date DATE,
                acquisition_channel VARCHAR,
                current_month_trade_count INTEGER,
                portfolio_current_value_inr DOUBLE,
                is_churned_30d INTEGER,
                score_cohort_role VARCHAR,
                persona_name VARCHAR,
                persona_probability DOUBLE,
                kyc_segment VARCHAR,
                calibrated_churn_probability DOUBLE,
                brokerage_clv_12m_inr DOUBLE,
                brokerage_at_risk_inr DOUBLE,
                persona_probability_0 DOUBLE,
                persona_probability_1 DOUBLE,
                persona_probability_2 DOUBLE,
                persona_probability_3 DOUBLE
            )
        """)
        # Store exact local attribution values using the API's `shap__` convention.
        connection.execute("""
            CREATE TABLE client_shap_explanations (
                client_id VARCHAR PRIMARY KEY,
                positive_risk_drivers VARCHAR,
                protective_drivers VARCHAR,
                base_value_log_odds DOUBLE,
                model_log_odds DOUBLE,
                additivity_abs_error DOUBLE,
                shap__numeric__days_since_last_trade DOUBLE,
                shap__numeric__fno_loss_weeks_90d DOUBLE,
                shap__numeric__open_ticket_count_90d DOUBLE
            )
        """)
        # Provide the proposal fields needed by both the client page and simulator.
        connection.execute("""
            CREATE TABLE client_nba_recommendations (
                client_id VARCHAR PRIMARY KEY,
                calibrated_churn_probability DOUBLE,
                brokerage_clv_12m_inr DOUBLE,
                proposed_action VARCHAR,
                recommended_action VARCHAR,
                recommendation_status VARCHAR,
                decision_reason VARCHAR,
                rule_reason VARCHAR,
                estimated_action_cost_inr DOUBLE,
                assumed_relative_retention_uplift DOUBLE,
                expected_retained_brokerage_inr DOUBLE,
                expected_net_value_inr DOUBLE,
                expected_roi DOUBLE,
                budget_rank INTEGER
            )
        """)

        # Insert all three aligned tables from the same stable demo row list.
        demo_rows = _demo_client_rows()
        score_fields = [
            "client_id", "signup_date", "acquisition_channel",
            "current_month_trade_count", "portfolio_current_value_inr",
            "is_churned_30d", "score_cohort_role", "persona_name",
            "persona_probability", "kyc_segment", "calibrated_churn_probability",
            "brokerage_clv_12m_inr", "brokerage_at_risk_inr",
            "persona_probability_0", "persona_probability_1",
            "persona_probability_2", "persona_probability_3",
        ]
        shap_fields = [
            "client_id", "positive_risk_drivers", "protective_drivers",
            "base_value_log_odds", "model_log_odds", "additivity_abs_error",
            "shap__numeric__days_since_last_trade",
            "shap__numeric__fno_loss_weeks_90d",
            "shap__numeric__open_ticket_count_90d",
        ]
        action_fields = [
            "client_id", "calibrated_churn_probability", "brokerage_clv_12m_inr",
            "proposed_action", "recommended_action", "recommendation_status",
            "decision_reason", "rule_reason", "estimated_action_cost_inr",
            "assumed_relative_retention_uplift", "expected_retained_brokerage_inr",
            "expected_net_value_inr", "expected_roi", "budget_rank",
        ]
        for table_name, fields in (
            ("client_scores", score_fields),
            ("client_shap_explanations", shap_fields),
            ("client_nba_recommendations", action_fields),
        ):
            # Parameter placeholders keep row values separate from SQL text.
            placeholders = ", ".join("?" for _ in fields)
            insert_sql = f"INSERT INTO {table_name} VALUES ({placeholders})"
            values = [tuple(row[field] for field in fields) for row in demo_rows]
            connection.executemany(insert_sql, values)

        # The return value lets the CLI tell a fresh bootstrap from an existing DB.
        return True


def main() -> None:
    """Create the presentation fixture only if no prepared score table exists."""

    # Docker passes this switch to make the fresh checkout usable immediately.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--if-missing", action="store_true")
    arguments = parser.parse_args()
    created = create_demo_warehouse()
    if created:
        print(f"Created 16-row synthetic Compose demo warehouse at {WAREHOUSE_PATH}.")
    else:
        print(f"Using existing prepared warehouse at {WAREHOUSE_PATH}.")


# Step 3: Keep module imports side-effect free for tests and other Python callers.
if __name__ == "__main__":
    main()
