"""Read and cache the prepared Day 6-8 data used by the REST endpoints."""

# Step 1: Import standard helpers, DuckDB, and pandas for local analytics reads.
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

# Reuse the same project warehouse path used by the ML workflows.
from src.config import WAREHOUSE_PATH


# Step 2: Keep the outward-facing score columns small and explicit.
SCORE_COLUMNS = [
    "client_id",
    "signup_date",
    "acquisition_channel",
    "current_month_trade_count",
    "portfolio_current_value_inr",
    "is_churned_30d",
    "score_cohort_role",
    "persona_name",
    "persona_probability",
    "kyc_segment",
    "calibrated_churn_probability",
    "brokerage_clv_12m_inr",
    "brokerage_at_risk_inr",
    "persona_probability_0",
    "persona_probability_1",
    "persona_probability_2",
    "persona_probability_3",
]
SHAP_COLUMNS = [
    "client_id",
    "positive_risk_drivers",
    "protective_drivers",
    "base_value_log_odds",
    "model_log_odds",
    "additivity_abs_error",
]
NBA_COLUMNS = [
    "client_id",
    "calibrated_churn_probability",
    "brokerage_clv_12m_inr",
    "proposed_action",
    "recommended_action",
    "recommendation_status",
    "decision_reason",
    "rule_reason",
    "estimated_action_cost_inr",
    "assumed_relative_retention_uplift",
    "expected_retained_brokerage_inr",
    "expected_net_value_inr",
    "expected_roi",
    "budget_rank",
]
SHAP_DRIVER_COLUMNS = ["positive_risk_drivers", "protective_drivers"]


class RepositoryUnavailable(RuntimeError):
    """Represent a missing warehouse or an incompatible required table."""


@dataclass(frozen=True)
class DataSnapshot:
    """Hold one process-cached, read-only view of the prepared analytics data."""

    clients: dict[str, dict[str, Any]]
    cohort_rows: tuple[dict[str, Any], ...]
    recommendation_rows: tuple[dict[str, Any], ...]
    executive_metrics: dict[str, Any]
    available_tables: tuple[str, ...]
    shap_source: str
    policy_version: str
    client_count: int


# Step 3: Convert database and dataframe scalar types into JSON-safe Python values.
def _python_value(value: Any) -> Any:
    """Normalize common NumPy, pandas, and DuckDB values for Pydantic."""

    if value is None or value is pd.NA:
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.date() if isinstance(value, pd.Timestamp) else value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Normalize a DataFrame into dictionaries with standard Python scalars."""

    return [
        {key: _python_value(value) for key, value in record.items()}
        for record in frame.to_dict(orient="records")
    ]


def _table_columns(connection: duckdb.DuckDBPyConnection, table_name: str) -> set[str]:
    """Return the known column names for a table that already exists."""

    return {
        row[0]
        for row in connection.execute(f'DESCRIBE "{table_name}"').fetchall()
    }


def _read_optional_shap_cache(
    connection: duckdb.DuckDBPyConnection,
    available_tables: set[str],
    csv_path: Path,
) -> tuple[pd.DataFrame, str]:
    """Prefer DuckDB SHAP rows, then fall back to the generated CSV cache."""

    if "client_shap_explanations" in available_tables:
        columns = _table_columns(connection, "client_shap_explanations")
        selected = [name for name in SHAP_COLUMNS if name in columns]
        selected.extend(sorted(name for name in columns if name.startswith("shap__")))
        if "client_id" in selected and any(
            name in selected for name in SHAP_DRIVER_COLUMNS
        ):
            # Quote generated one-hot feature names; categories may contain hyphens.
            quoted_columns = [
                '"' + name.replace('"', '""') + '"'
                for name in selected
            ]
            selected_sql = ", ".join(quoted_columns)
            query = f'SELECT {selected_sql} FROM "client_shap_explanations"'
            return connection.execute(query).fetchdf(), "duckdb_table"

    # A CSV export is a cached payload, so missing database explanations need not
    # prevent the risk endpoint from serving scores and the rest of the response.
    if csv_path.exists():
        try:
            available_csv_columns = set(pd.read_csv(csv_path, nrows=0).columns)
            selected = [name for name in SHAP_COLUMNS if name in available_csv_columns]
            selected.extend(
                sorted(
                    name
                    for name in available_csv_columns
                    if name.startswith("shap__")
                )
            )
            if "client_id" in selected and any(
                name in selected for name in SHAP_DRIVER_COLUMNS
            ):
                return pd.read_csv(csv_path, usecols=selected), "csv_cache"
        except (OSError, ValueError, pd.errors.ParserError):
            # The unavailable explanation is represented explicitly in the response.
            pass

    return pd.DataFrame(columns=SHAP_COLUMNS), "unavailable"


def summarize_cohorts(scores: pd.DataFrame) -> tuple[dict[str, Any], ...]:
    """Aggregate forward-label outcomes by client signup month."""

    usable = scores.dropna(subset=["signup_date"]).copy()
    if usable.empty:
        return ()
    usable["signup_cohort"] = pd.to_datetime(usable["signup_date"]).dt.strftime("%Y-%m")
    rows = []
    for cohort_name, cohort in usable.groupby("signup_cohort", sort=True):
        label_count = int(cohort["is_churned_30d"].fillna(0).sum())
        client_count = int(len(cohort))
        label_rate = label_count / client_count if client_count else 0.0
        rows.append(
            {
                "signup_cohort": cohort_name,
                "client_count": client_count,
                "forward_inactivity_label_count": label_count,
                "forward_inactivity_label_rate": label_rate,
                "retention_proxy_rate": 1.0 - label_rate,
                "mean_calibrated_churn_probability": float(
                    cohort["calibrated_churn_probability"].mean()
                ),
                "mean_brokerage_clv_12m_inr": float(
                    cohort["brokerage_clv_12m_inr"].mean()
                ),
            }
        )
    return tuple(rows)


# Step 4: Load a consistent snapshot once per process for low-latency client lookups.
@lru_cache(maxsize=4)
def load_snapshot(
    database_path: str | Path = WAREHOUSE_PATH,
    shap_csv_path: str | Path | None = None,
) -> DataSnapshot:
    """Read the warehouse once and retain JSON-ready client maps in process memory."""

    database_file = Path(database_path).expanduser().resolve()
    project_root = Path(__file__).resolve().parents[2]
    csv_file = (
        Path(shap_csv_path).expanduser().resolve()
        if shap_csv_path is not None
        else project_root / "models" / "artifacts" / "day07_client_shap_explanations.csv"
    )
    if not database_file.exists():
        raise RepositoryUnavailable(f"DuckDB warehouse not found: {database_file}")

    try:
        # Open read-only so API requests never mutate the prepared analytics tables.
        with duckdb.connect(str(database_file), read_only=True) as connection:
            available_tables = {
                row[0] for row in connection.execute("SHOW TABLES").fetchall()
            }
            if "client_scores" not in available_tables:
                raise RepositoryUnavailable("Required DuckDB table client_scores is missing.")

            # Validate only the columns needed by the published API contract.
            score_columns = _table_columns(connection, "client_scores")
            required_columns = {
                "client_id",
                "calibrated_churn_probability",
                "brokerage_clv_12m_inr",
                "brokerage_at_risk_inr",
            }
            missing = sorted(required_columns - score_columns)
            if missing:
                raise RepositoryUnavailable(
                    f"client_scores is missing API fields: {', '.join(missing)}"
                )
            score_selection = [name for name in SCORE_COLUMNS if name in score_columns]
            score_frame = connection.execute(
                f'SELECT {", ".join(score_selection)} FROM "client_scores"'
            ).fetchdf()

            # Add absent optional values in memory, leaving the source table untouched.
            for optional_name, default_value in {
                "signup_date": None,
                "acquisition_channel": "Unknown",
                "current_month_trade_count": 0,
                "portfolio_current_value_inr": 0.0,
                "kyc_segment": "Unknown",
                "is_churned_30d": 0,
                "score_cohort_role": None,
                "persona_name": None,
                "persona_probability": None,
                "persona_probability_0": None,
                "persona_probability_1": None,
                "persona_probability_2": None,
                "persona_probability_3": None,
            }.items():
                if optional_name not in score_frame:
                    score_frame[optional_name] = default_value

            # Read optional explanation and action payloads with stable fallbacks.
            shap_frame, shap_source = _read_optional_shap_cache(
                connection, available_tables, csv_file
            )
            if "client_nba_recommendations" in available_tables:
                nba_columns = _table_columns(connection, "client_nba_recommendations")
                nba_selection = [name for name in NBA_COLUMNS if name in nba_columns]
                if "client_id" in nba_selection:
                    nba_frame = connection.execute(
                        f'SELECT {", ".join(nba_selection)} '
                        'FROM "client_nba_recommendations"'
                    ).fetchdf()
                else:
                    nba_frame = pd.DataFrame(columns=NBA_COLUMNS)
            else:
                nba_frame = pd.DataFrame(columns=NBA_COLUMNS)
    except RepositoryUnavailable:
        raise
    except (duckdb.Error, OSError) as error:
        raise RepositoryUnavailable(f"Could not read analytics data: {error}") from error

    # Step 5: Fill optional feature columns so older fixtures keep a stable contract.
    for optional_name, default_value in {
        "is_churned_30d": 0,
        "acquisition_channel": "Unknown",
        "current_month_trade_count": 0,
        "portfolio_current_value_inr": 0.0,
        "kyc_segment": "Unknown",
        "signup_date": None,
        "score_cohort_role": None,
        "persona_name": None,
        "persona_probability": None,
        "persona_probability_0": None,
        "persona_probability_1": None,
        "persona_probability_2": None,
        "persona_probability_3": None,
    }.items():
        if optional_name not in score_frame:
            score_frame[optional_name] = default_value

    # Step 6: Build client, SHAP, and NBA maps for constant-time warm lookups.
    shap_by_client = {
        str(record["client_id"]): record
        for record in _records(shap_frame)
        if record.get("client_id") is not None
    }
    nba_by_client = {
        str(record["client_id"]): record
        for record in _records(nba_frame)
        if record.get("client_id") is not None
    }
    clients: dict[str, dict[str, Any]] = {}
    for score_record in _records(score_frame):
        client_id = str(score_record["client_id"])
        clients[client_id] = {
            "score": score_record,
            "shap": shap_by_client.get(client_id),
            "nba": nba_by_client.get(client_id),
        }

    # Step 7: Materialize cohort and policy aggregates from this consistent snapshot.
    cohort_rows = summarize_cohorts(score_frame)
    labels = pd.to_numeric(score_frame["is_churned_30d"], errors="coerce").fillna(0)
    client_count = int(len(score_frame))
    label_count = int(labels.sum())
    recommendation_status_counts: dict[str, int] = {}
    action_count_rows: list[dict[str, Any]] = []
    funded_count = 0
    funded_spend = 0.0
    funded_net_value = 0.0
    if not nba_frame.empty and "recommendation_status" in nba_frame:
        for (action, status), group in nba_frame.groupby(
            ["recommended_action", "recommendation_status"], dropna=False
        ):
            action_count_rows.append(
                {
                    "action": str(action),
                    "status": str(status),
                    "clients": int(len(group)),
                }
            )
        recommendation_status_counts = {
            str(key): int(value)
            for key, value in nba_frame["recommendation_status"].value_counts().items()
        }
        funded_rows = nba_frame[nba_frame["recommendation_status"].eq("funded")]
        funded_count = int(len(funded_rows))
        if "estimated_action_cost_inr" in funded_rows:
            funded_spend = float(funded_rows["estimated_action_cost_inr"].sum())
        if "expected_net_value_inr" in funded_rows:
            funded_net_value = float(funded_rows["expected_net_value_inr"].sum())

    # Step 8: Read the policy version without loading model binaries.
    policy_version = "unavailable"
    report_file = project_root / "models" / "artifacts" / "day08_nba_report.json"
    if report_file.exists():
        try:
            policy_version = str(
                json.loads(report_file.read_text(encoding="utf-8")).get(
                    "policy_version", "unavailable"
                )
            )
        except (OSError, json.JSONDecodeError):
            policy_version = "unavailable"

    # Step 9: Calculate executive measures once, including the Day 10 additions.
    executive_metrics = {
        "client_count": client_count,
        "active_trader_count": int(
            pd.to_numeric(score_frame["current_month_trade_count"], errors="coerce")
            .fillna(0).gt(0).sum()
        ),
        "total_aum_inr": float(
            pd.to_numeric(score_frame["portfolio_current_value_inr"], errors="coerce")
            .fillna(0).sum()
        ),
        "forward_inactivity_label_count": label_count,
        "forward_inactivity_label_rate": label_count / client_count if client_count else 0.0,
        "mean_calibrated_churn_probability": float(
            pd.to_numeric(
                score_frame["calibrated_churn_probability"], errors="coerce"
            ).mean()
        ) if client_count else 0.0,
        "total_brokerage_clv_12m_inr": float(
            pd.to_numeric(score_frame["brokerage_clv_12m_inr"], errors="coerce")
            .fillna(0)
            .sum()
        ),
        "total_brokerage_at_risk_inr": float(
            pd.to_numeric(score_frame["brokerage_at_risk_inr"], errors="coerce")
            .fillna(0)
            .sum()
        ),
        "funded_recommendation_count": funded_count,
        "simulated_campaign_spend_inr": funded_spend,
        "scenario_expected_net_value_inr": funded_net_value,
        "recommendation_counts": action_count_rows,
        "recommendation_status_counts": recommendation_status_counts,
    }

    # Step 10: Return the immutable snapshot shared by all read-only API routes.
    return DataSnapshot(
        clients=clients,
        cohort_rows=cohort_rows,
        recommendation_rows=tuple(_records(nba_frame)),
        executive_metrics=executive_metrics,
        available_tables=tuple(sorted(available_tables)),
        shap_source=shap_source,
        policy_version=policy_version,
        client_count=client_count,
    )

