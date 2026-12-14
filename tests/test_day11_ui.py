"""Exercise the Day 11 client inspector using small API-shaped fixtures."""

# Step 1: Import Streamlit's page test harness and the HTTP functions patched below.
from __future__ import annotations

from pathlib import Path
from typing import Any

import requests
from streamlit.testing.v1 import AppTest


# Step 2: Return predictable fake responses without needing a running API server.
class FakeResponse:
    """Mimic the successful JSON and status methods used by the page."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        """Treat fixture responses as successful HTTP responses."""

    def json(self) -> dict[str, Any]:
        """Return the selected API-shaped payload."""
        return self.payload


def test_client_inspector_renders_api_data_and_sends_slider_state(monkeypatch) -> None:
    """Show visual components and verify client and scenario controls reach the API."""

    personas = ["F&O-Oriented Traders", "SIP Investors", "Long-Term Investors", "Inactive Clients"]
    clients = [
        {"client_id": f"FP00000{index}", "persona_name": personas[index % 4],
         "calibrated_churn_probability": 0.12 + index * 0.08}
        for index in range(1, 6)
    ]
    request_log: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = []

    def fake_get(url: str, params=None, timeout=None) -> FakeResponse:
        route = url.rsplit("8000", 1)[-1]
        query = dict(params or {})
        request_log.append((route, query, None))
        if route == "/clients/search":
            return FakeResponse({"query": query.get("query", ""), "total_matches": 5, "clients": clients})
        client_id = route.split("/")[2]
        index = int(client_id[-1]) - 1
        return FakeResponse({
            "client_id": client_id,
            "calibrated_churn_probability": clients[index]["calibrated_churn_probability"],
            "brokerage_clv_12m_inr": 1200.0 + index * 100,
            "brokerage_at_risk_inr": 150.0 + index * 10,
            "persona": {"name": personas[index % 4], "winning_probability": 0.7,
                        "component_memberships": {f"component_{item}": 0.1 + item * 0.15 for item in range(4)}},
            "shap": {
                "available": True, "source": "duckdb_table", "base_value_log_odds": 0.0,
                "model_log_odds": 0.2, "additivity_abs_error": 0.0,
                "feature_contributions": [
                    {"feature_name": "numeric__age", "contribution_log_odds": 0.3},
                    {"feature_name": "numeric__trade_count", "contribution_log_odds": -0.1},
                ],
                "positive_risk_drivers": ["age raises score"],
                "protective_drivers": ["trade count lowers score"], "message": "Cached explanation.",
            },
            "next_best_action": {"recommended_action": "Portfolio Health Review", "status": "funded",
                                 "estimated_action_cost_inr": 20.0, "reason": "Review activity.",
                                 "expected_retained_brokerage_inr": 80.0, "expected_net_value_inr": 60.0,
                                 "expected_roi": 3.0},
            "label_definition": "Synthetic forward inactivity label.",
            "interpretation_note": "Attributions are not causes.",
        })

    def fake_post(url: str, json=None, timeout=None) -> FakeResponse:
        route = url.rsplit("8000", 1)[-1]
        payload = dict(json or {})
        request_log.append((route, {}, payload))
        return FakeResponse({
            "client_scenario": {"client_id": payload.get("client_id"), "action": "Portfolio Health Review",
                                "status": "funded", "estimated_action_cost_inr": 20.0,
                                "expected_retained_brokerage_inr": 80.0,
                                "expected_net_value_inr": 60.0, "budget_rank": 1},
            "funded_client_count": 4,
            "scenario_expected_net_value_inr": 240.0 * payload.get("relative_uplift_multiplier", 1.0),
            "simulated_campaign_spend_inr": 80.0,
            "interpretation_note": "Scenario assumption only.",
        })

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)
    page_path = Path(__file__).resolve().parents[1] / "src" / "ui" / "pages" / "2_Client_Risk_Inspector.py"
    app = AppTest.from_file(page_path).run(timeout=30)

    assert not app.exception
    assert len(app.metric) >= 8
    assert len(app.get("plotly_chart")) >= 4
    assert any(route.startswith("/simulate/nba") for route, _, _ in request_log)

    # Search and selection use a different client response; scenario requests retain that ID.
    app.selectbox[0].select(app.selectbox[0].options[1]).run(timeout=30)
    assert not app.exception
    assert any(route.endswith("/risk") and route.startswith("/clients/FP000002") for route, _, _ in request_log)
    assert any(payload and payload.get("client_id") == "FP000002" for _, _, payload in request_log)

