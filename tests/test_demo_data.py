"""Check that the one-command Compose fixture is deterministic and API-compatible."""

# Step 1: Import the demo builder and FastAPI test helpers for an isolated temp DB.
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from src.api.main import create_app
from src.api.repository import load_snapshot
from src.demo_data import create_demo_warehouse


# Step 2: Verify the bootstrap creates useful demo rows and never replaces them.
def test_demo_warehouse_bootstraps_once_and_serves_client_risk(tmp_path: Path) -> None:
    """Create a fresh fixture, call its API, then confirm a second boot is a no-op."""

    # Use temporary storage so the test cannot change a developer's local warehouse.
    database_path = tmp_path / "compose_demo.duckdb"
    assert create_demo_warehouse(database_path) is True

    # Clear process cache so the app reads exactly the temporary test database.
    load_snapshot.cache_clear()
    client = TestClient(create_app(database_path, tmp_path / "not_present.csv"))

    # Health and search verify all three expected demo-serving tables loaded.
    health_payload = client.get("/health").json()
    search_response = client.get("/clients/search", params={"query": "FPDEMO", "limit": 50})
    assert health_payload["status"] == "ok"
    assert search_response.status_code == 200
    assert search_response.json()["total_matches"] == 16

    # The first client's three demo attributions must add to the model's raw margin.
    client_id = search_response.json()["clients"][0]["client_id"]
    risk_payload = client.get(f"/clients/{client_id}/risk").json()
    explanation = risk_payload["shap"]
    rebuilt_margin = explanation["base_value_log_odds"] + sum(
        item["contribution_log_odds"]
        for item in explanation["feature_contributions"]
    )
    assert rebuilt_margin == pytest.approx(explanation["model_log_odds"], abs=1e-9)

    # Re-running the bootstrap should leave the existing 16-row table untouched.
    assert create_demo_warehouse(database_path) is False
    load_snapshot.cache_clear()

