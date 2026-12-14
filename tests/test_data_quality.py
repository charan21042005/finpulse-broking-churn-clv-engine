"""Check warehouse constraints and point-in-time feature rules from a clean fixture."""

# Step 1: Load DuckDB, pytest assertions, and the versioned schema/feature SQL.
from __future__ import annotations

from pathlib import Path

import duckdb
import pytest


# Step 2: Resolve SQL files from this test's location, independent of shell cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_SQL = (PROJECT_ROOT / "src" / "sql" / "01_schema.sql").read_text(encoding="utf-8")
FEATURE_SQL = (PROJECT_ROOT / "src" / "sql" / "02_build_features.sql").read_text(encoding="utf-8")


def test_relational_schema_rejects_invalid_parent_and_child_rows(tmp_path: Path) -> None:
    """Create the schema, accept one valid client, then reject key/domain violations."""

    # A temporary file keeps this quality check isolated from local project data.
    database_path = tmp_path / "schema_contract.duckdb"
    with duckdb.connect(str(database_path)) as connection:
        # Execute the same DDL that initializes a developer's warehouse.
        connection.execute(SCHEMA_SQL)
        # Insert one valid parent so the child-key test has a known reference.
        connection.execute("""
            INSERT INTO users VALUES (
                'FPTEST0001', DATE '2026-01-01', 30, 'Tier-1', 'Organic_App',
                'Equity_Only', '5L-10L', 1000.00, TRUE, 0
            )
        """)

        # An age below the business constraint must be rejected at the database.
        with pytest.raises(duckdb.ConstraintException):
            connection.execute("""
                INSERT INTO users VALUES (
                    'FPTEST0002', DATE '2026-01-01', 17, 'Tier-1', 'Organic_App',
                    'Equity_Only', '5L-10L', 1000.00, TRUE, 0
                )
            """)

        # A valid-looking trade must still point to an existing parent client.
        with pytest.raises(duckdb.ConstraintException):
            connection.execute("""
                INSERT INTO trades_fno_equity VALUES (
                    'TRADE-ORPHAN', 'FPUNKNOWN', TIMESTAMP '2026-01-01 10:00:00',
                    'NSE', 'EQ_DELIVERY', 'Mobile_App', 100.00, 1.00, 2.00, 0
                )
            """)

        # Confirm the valid parent remains the only row after both rejected writes.
        client_count = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        assert client_count == 1


def test_feature_sql_guards_each_event_source_at_the_observation_cutoff() -> None:
    """Require explicit upper bounds for trade, support, and holding observations."""

    # Extract only the relevant CTE bodies to avoid matching explanatory comments alone.
    historical_trade_cte = FEATURE_SQL.split("historical_trades AS (", 1)[1].split("),", 1)[0]
    support_cte = FEATURE_SQL.split("support_summary AS (", 1)[1].split("),", 1)[0]
    holding_cte = FEATURE_SQL.split("holding_summary AS (", 1)[1].split("),", 1)[0]

    # Trades and support events must never occur after T0; holdings use the T0 date.
    assert "t.trade_timestamp <= c.t0" in historical_trade_cte
    assert "s.created_at <= p.t0" in support_cte
    assert "h.snapshot_date = p.t0_date" in holding_cte


def test_feature_cte_excludes_forward_outcome_events() -> None:
    """Keep the feature-side trade CTE separate from the forward label window."""

    # Only the user label is selected after feature aggregation; November rows are not joined.
    feature_source = FEATURE_SQL.split("feature_values AS (", 1)[1].split("ranked_features AS (", 1)[0]
    assert "p.is_churned_30d" in feature_source
    assert "historical_trades" in FEATURE_SQL
    assert "2026-11-01" not in feature_source
    assert "2026-11-30" not in feature_source
