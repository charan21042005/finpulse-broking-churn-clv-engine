"""Contract, fallback, and latency checks for the Day 9 REST API."""

# Step 1: Import the test tools and the application/repository under test.
from __future__ import annotations

import statistics
import time
from pathlib import Path

import duckdb
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.repository import load_snapshot
from src.config import WAREHOUSE_PATH


# Step 2: Build a tiny local warehouse so contract checks are self-contained.
@pytest.fixture
def api_client(tmp_path: Path) -> TestClient:
    """Create three small related Day 6-8 tables for endpoint tests."""

    database_path = tmp_path / "api_fixture.duckdb"
    shap_cache_path = tmp_path / "missing_shap_cache.csv"
    with duckdb.connect(str(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE client_scores (
                client_id VARCHAR,
                signup_date DATE,
                is_churned_30d INTEGER,
                score_cohort_role VARCHAR,
                persona_name VARCHAR,
                persona_probability DOUBLE,
                persona_probability_0 DOUBLE,
                persona_probability_1 DOUBLE,
                persona_probability_2 DOUBLE,
                persona_probability_3 DOUBLE,
                calibrated_churn_probability DOUBLE,
                brokerage_clv_12m_inr DOUBLE,
                brokerage_at_risk_inr DOUBLE
            )
            """
        )
        connection.executemany(
            "INSERT INTO client_scores VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "FP000001", "2026-01-15", 1, "test", "F&O-Oriented Traders",
                    0.70, 0.70, 0.10, 0.10, 0.10, 0.30, 100.0, 30.0,
                ),
                (
                    "FP000002", "2026-01-22", 0, "test", "SIP Investors",
                    0.60, 0.10, 0.60, 0.20, 0.10, 0.20, 50.0, 10.0,
                ),
                (
                    "FP000003", "2026-02-02", 0, "test", "Equity Investors",
                    0.55, 0.10, 0.15, 0.55, 0.20, 0.10, 10.0, 1.0,
                ),
            ],
        )
        # Day 10 metrics come from explicit prepared warehouse fields.
        connection.execute("ALTER TABLE client_scores ADD COLUMN acquisition_channel VARCHAR")
        connection.execute("ALTER TABLE client_scores ADD COLUMN current_month_trade_count INTEGER")
        connection.execute("ALTER TABLE client_scores ADD COLUMN portfolio_current_value_inr DOUBLE")
        connection.execute("UPDATE client_scores SET acquisition_channel = 'Organic'")
        connection.execute("UPDATE client_scores SET current_month_trade_count = 2 WHERE client_id = 'FP000001'")
        connection.execute("UPDATE client_scores SET current_month_trade_count = 0 WHERE client_id <> 'FP000001'")
        connection.execute("UPDATE client_scores SET portfolio_current_value_inr = 1000.0")
        connection.execute(
            """
            CREATE TABLE client_shap_explanations (
                client_id VARCHAR,
                positive_risk_drivers VARCHAR,
                protective_drivers VARCHAR,
                base_value_log_odds DOUBLE,
                model_log_odds DOUBLE,
                additivity_abs_error DOUBLE,
                shap__numeric__age DOUBLE
            )
            """
        )
        connection.execute(
            """
            INSERT INTO client_shap_explanations VALUES
            ('FP000001', 'F&O losses raises model score (+0.2 log-odds)',
             'account age lowers model score (-0.1 log-odds)', 0.01, 0.11, 0.000001, 0.10),
            ('FP000002', 'No material contribution in this direction.',
             'No material contribution in this direction.', 0.01, 0.01, 0.0, 0.0)
            """
        )
        connection.execute(
            """
            CREATE TABLE client_nba_recommendations (
                client_id VARCHAR,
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
                budget_rank INTEGER,
                calibrated_churn_probability DOUBLE,
                brokerage_clv_12m_inr DOUBLE
            )
            """
        )
        connection.executemany(
            "INSERT INTO client_nba_recommendations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "FP000001", "Portfolio Health Review", "Portfolio Health Review",
                    "funded", "SIP-based review rule matched.", "Review rule.",
                    1.0, 0.20, 6.0, 5.0, 5.0, 1, 0.30, 100.0,
                ),
                (
                    "FP000002", "Relationship Manager Portfolio Review",
                    "Monitor / No Funded Action", "non_positive_net_value",
                    "Scenario net value is not positive.", "RM review rule.",
                    2.0, 0.20, 2.0, 0.0, 0.0, None, 0.20, 50.0,
                ),
                (
                    "FP000003", "Digital Education Nudge", "Monitor / No Funded Action",
                    "non_positive_net_value", "Scenario net value is not positive.",
                    "Digital rule.", 0.25, 0.10, 0.1, -0.15, -0.6, None, 0.10, 10.0,
                ),
            ],
        )

    # Clear only this repository's process cache so each fixture uses its own DB.
    load_snapshot.cache_clear()
    return TestClient(create_app(database_path, shap_cache_path))


# Step 3: Verify readiness and executive rollups use explicit response contracts.
def test_health_and_executive_metrics(api_client: TestClient) -> None:
    """Check readiness, synthetic data labeling, and portfolio aggregation."""

    health_response = api_client.get("/health")
    assert health_response.status_code == 200
    assert health_response.json()["status"] == "ok"
    assert health_response.json()["shap_source"] == "duckdb_table"

    metrics_response = api_client.get("/metrics/executive")
    assert metrics_response.status_code == 200
    metrics = metrics_response.json()
    assert metrics["dataset_kind"] == "synthetic"
    assert metrics["client_count"] == 3
    assert metrics["forward_inactivity_label_count"] == 1
    assert metrics["funded_recommendation_count"] == 1
    assert metrics["simulated_campaign_spend_inr"] == 1.0
    assert metrics["active_trader_count"] == 1
    assert metrics["total_aum_inr"] == 3000.0

    # Dashboard segment and filter contracts are built from the same client scores.
    segments = api_client.get("/segments/distribution?grouping=persona")
    assert segments.status_code == 200
    assert sum(row["client_count"] for row in segments.json()["segments"]) == 3
    filtered_cohorts = api_client.get(
        "/cohorts/retention", params={"acquisition_channel": "Organic"}
    )
    assert sum(row["client_count"] for row in filtered_cohorts.json()["cohorts"]) == 3
    empty_filter = api_client.get(
        "/cohorts/retention", params={"acquisition_channel": "Not a channel"}
    )
    assert empty_filter.status_code == 200
    assert empty_filter.json()["cohorts"] == []


# Step 4: Check cohort counts, scores, driver payloads, and 404 behavior.
def test_cohort_and_client_risk_contracts(api_client: TestClient) -> None:
    """Verify cohort semantics, one full risk row, missing SHAP fallback, and 404."""

    cohort_response = api_client.get("/cohorts/retention")
    assert cohort_response.status_code == 200
    cohort_payload = cohort_response.json()
    assert cohort_payload["cohort_basis"].startswith("Signup month")
    assert [item["client_count"] for item in cohort_payload["cohorts"]] == [2, 1]
    assert cohort_payload["cohorts"][0]["forward_inactivity_label_rate"] == 0.5

    client_response = api_client.get("/clients/FP000001/risk")
    assert client_response.status_code == 200
    client_payload = client_response.json()
    assert client_payload["calibrated_churn_probability"] == 0.3
    assert client_payload["persona"]["name"] == "F&O-Oriented Traders"
    assert client_payload["shap"]["available"] is True
    assert client_payload["shap"]["positive_risk_drivers"]
    assert client_payload["shap"]["feature_contributions"] == [
        {"feature_name": "numeric__age", "contribution_log_odds": 0.1}
    ]
    shap = client_payload["shap"]
    reconstructed_margin = shap["base_value_log_odds"] + sum(
        item["contribution_log_odds"] for item in shap["feature_contributions"]
    )
    assert reconstructed_margin == pytest.approx(shap["model_log_odds"], abs=1e-6)
    assert client_payload["next_best_action"]["status"] == "funded"

    # A scored client without an explanation still receives a useful risk response.
    missing_shap = api_client.get("/clients/FP000003/risk")
    assert missing_shap.status_code == 200
    assert missing_shap.json()["shap"]["available"] is False

    # Search results stay bounded and unknown IDs have no matching dropdown rows.
    search_response = api_client.get("/clients/search", params={"query": "FP00000"})
    assert search_response.status_code == 200
    assert search_response.json()["total_matches"] == 3
    assert len(search_response.json()["clients"]) == 3
    assert api_client.get("/clients/search", params={"query": "missing"}).json()["clients"] == []

    unknown_client = api_client.get("/clients/FP999999/risk")
    assert unknown_client.status_code == 404
    assert unknown_client.json()["detail"]["code"] == "client_not_found"


# Step 5: Ensure what-if inputs are validated and the simulator honors the budget.
def test_nba_simulation_is_bounded_and_read_only(api_client: TestClient) -> None:
    """Verify zero budgets, valid candidate funding, and input range validation."""

    zero_budget = api_client.post(
        "/simulate/nba",
        json={"campaign_budget_inr": 0, "relative_uplift_multiplier": 1.0},
    )
    assert zero_budget.status_code == 200
    assert zero_budget.json()["funded_client_count"] == 0
    assert zero_budget.json()["simulated_campaign_spend_inr"] == 0

    funded_scenario = api_client.post(
        "/simulate/nba",
        json={
            "campaign_budget_inr": 10,
            "relative_uplift_multiplier": 1.0,
            "top_client_count": 5,
            "client_id": "FP000001",
        },
    )
    assert funded_scenario.status_code == 200
    assert funded_scenario.json()["funded_client_count"] == 1
    assert funded_scenario.json()["simulated_campaign_spend_inr"] <= 10
    assert funded_scenario.json()["client_scenario"]["client_id"] == "FP000001"
    assert funded_scenario.json()["client_scenario"]["status"] == "funded"

    invalid_budget = api_client.post(
        "/simulate/nba", json={"campaign_budget_inr": -1}
    )
    assert invalid_budget.status_code == 422


# Step 6: Verify a cached CSV keeps explanations available when DuckDB SHAP is absent.
def test_cached_shap_csv_fallback(tmp_path: Path) -> None:
    """Serve risk data and a cached local explanation without a SHAP database table."""

    database_path = tmp_path / "scores_without_shap_table.duckdb"
    shap_cache_path = tmp_path / "cached_shap.csv"
    with duckdb.connect(str(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE client_scores (
                client_id VARCHAR,
                calibrated_churn_probability DOUBLE,
                brokerage_clv_12m_inr DOUBLE,
                brokerage_at_risk_inr DOUBLE
            )
            """
        )
        connection.execute(
            "INSERT INTO client_scores VALUES ('FP000007', 0.25, 80.0, 20.0)"
        )
    shap_cache_path.write_text(
        "client_id,positive_risk_drivers,protective_drivers\n"
        'FP000007,"days inactive raises score (+0.2 log-odds)","No material contribution in this direction."\n',
        encoding="utf-8",
    )
    load_snapshot.cache_clear()
    client = TestClient(create_app(database_path, shap_cache_path))

    response = client.get("/clients/FP000007/risk")
    assert response.status_code == 200
    payload = response.json()
    assert payload["shap"]["source"] == "csv_cache"
    assert payload["shap"]["positive_risk_drivers"] == [
        "days inactive raises score (+0.2 log-odds)"
    ]
    assert payload["next_best_action"]["status"] == "unavailable"


# Step 7: Confirm the app degrades clearly when its local warehouse is not present.
def test_missing_warehouse_has_graceful_readiness_and_service_error(tmp_path: Path) -> None:
    """Keep health readable and data routes explicit when the warehouse is missing."""

    load_snapshot.cache_clear()
    client = TestClient(create_app(tmp_path / "does_not_exist.duckdb"))
    health_response = client.get("/health")
    assert health_response.status_code == 200
    assert health_response.json()["status"] == "degraded"
    assert health_response.json()["data_ready"] is False

    metrics_response = client.get("/metrics/executive")
    assert metrics_response.status_code == 503
    assert metrics_response.json()["detail"]["code"] == "analytics_data_unavailable"


# Step 8: Ensure the documented OpenAPI surface remains available to Swagger UI.
def test_openapi_and_swagger_routes_are_available(api_client: TestClient) -> None:
    """Expose generated OpenAPI JSON and its interactive documentation page."""

    openapi_response = api_client.get("/openapi.json")
    assert openapi_response.status_code == 200
    assert "/clients/{client_id}/risk" in openapi_response.json()["paths"]
    assert api_client.get("/docs").status_code == 200


# Step 9: Measure the warmed single-client request against the roadmap latency gate.
@pytest.mark.skipif(
    not WAREHOUSE_PATH.exists(),
    reason="Run the Day 2-8 workflows to create the local DuckDB warehouse.",
)
def test_real_warehouse_client_risk_p95_under_150ms() -> None:
    """Measure 50 cached lookups against the actual 15K-client project warehouse."""

    # Warm the in-process cache separately; this measures repeated endpoint latency.
    load_snapshot.cache_clear()
    client = TestClient(create_app(WAREHOUSE_PATH))
    warm_response = client.get("/clients/FP000105/risk")
    assert warm_response.status_code == 200

    # Repeated requests use the process-local indexed snapshot, not a table scan.
    request_seconds = []
    for _ in range(50):
        start_time = time.perf_counter()
        response = client.get("/clients/FP000105/risk")
        request_seconds.append(time.perf_counter() - start_time)
        assert response.status_code == 200

    p95_milliseconds = statistics.quantiles(
        request_seconds, n=100, method="inclusive"
    )[94] * 1000
    assert p95_milliseconds < 150, f"Risk endpoint p95 was {p95_milliseconds:.2f} ms."

