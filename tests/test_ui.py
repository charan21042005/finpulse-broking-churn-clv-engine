"""Smoke-test the Day 10 executive page using API-shaped responses."""

# Step 1: Import the UI test harness and the HTTP module patched by the fixture.
from __future__ import annotations

from pathlib import Path
from typing import Any

import requests
from streamlit.testing.v1 import AppTest


# Step 2: Return small deterministic payloads without requiring a live API process.
class FakeResponse:
    """Mimic the small part of requests.Response used by the page."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        """Treat each test fixture response as a successful HTTP result."""

    def json(self) -> dict[str, Any]:
        """Return the API-shaped data selected for this test request."""
        return self.payload


def test_executive_page_renders_and_sends_server_side_filters(monkeypatch) -> None:
    """Show KPI/chart components and ensure a changed dropdown reaches the API."""

    request_log: list[tuple[str, dict[str, Any]]] = []

    def fake_get(url: str, params=None, timeout=None) -> FakeResponse:
        route = url.rsplit("8000", 1)[-1]
        query = dict(params or {})
        request_log.append((route, query))
        if route == "/metrics/executive":
            return FakeResponse({
                "client_count": 10,
                "active_trader_count": 4,
                "total_aum_inr": 12500.0,
                "forward_inactivity_label_rate": 0.2,
                "total_brokerage_at_risk_inr": 250.0,
                "mean_calibrated_churn_probability": 0.18,
                "label_definition": "Synthetic one-window inactivity label.",
                "interpretation_note": "Scenario measure.",
            })
        if route == "/cohorts/retention":
            cohort_rows = [] if query.get("acquisition_channel") == "No rows" else [{
                "signup_cohort": "2026-01",
                "client_count": 10 if not query else 4,
                "forward_inactivity_label_count": 2 if not query else 1,
                "forward_inactivity_label_rate": 0.2 if not query else 0.25,
                "retention_proxy_rate": 0.8 if not query else 0.75,
            }]
            return FakeResponse({"cohorts": cohort_rows, "interpretation_note": "One window."})
        grouping = query.get("grouping", "persona")
        if grouping == "acquisition_channel":
            segments = [{
                "segment_name": query.get("acquisition_channel", "Organic"),
                "client_count": 4,
                "forward_inactivity_label_rate": 0.25,
                "mean_calibrated_churn_probability": 0.2,
                "total_brokerage_at_risk_inr": 50.0,
            }]
        else:
            segments = [{
                "segment_name": query.get("persona", "F&O-Oriented Traders"),
                "client_count": 4 if query else 10,
                "forward_inactivity_label_rate": 0.25,
                "mean_calibrated_churn_probability": 0.2,
                "total_brokerage_at_risk_inr": 50.0,
            }]
        return FakeResponse({
            "grouping": grouping,
            "acquisition_channels": ["Organic", "Paid_Search"],
            "personas": ["F&O-Oriented Traders", "SIP Investors"],
            "segments": segments,
        })

    monkeypatch.setattr(requests, "get", fake_get)
    page_path = Path(__file__).resolve().parents[1] / "src" / "ui" / "pages" / "1_Executive_Retention.py"
    app = AppTest.from_file(page_path).run()

    assert not app.exception
    assert len(app.metric) == 6
    assert len(app.selectbox) == 2
    assert len(app.get("plotly_chart")) == 3

    # Change the real UI state and verify the next API calls carry that selection.
    app.selectbox[0].select("Organic").run()
    assert not app.exception
    assert any(params.get("acquisition_channel") == "Organic" for _, params in request_log)
