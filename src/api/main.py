"""Serve explainable churn and retention analytics through typed REST routes."""

# Step 1: Import the API framework and the small contracts returned to callers.
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Path as PathParameter, Query, Request
from fastapi.responses import JSONResponse

from src.api.repository import DataSnapshot, RepositoryUnavailable, summarize_cohorts, load_snapshot
from src.api.schemas import (
    ClientRiskResponse,
    ClientSearchItem,
    ClientSearchResponse,
    CohortRetentionResponse,
    ExecutiveMetricsResponse,
    HealthResponse,
    NBASimulationRequest,
    NBASimulationResponse,
    Recommendation,
    PersonaScores,
    SHAPExplanation,
    SHAPContribution,
    SimulationClient,
    SegmentDistributionItem,
    SegmentDistributionResponse,
)
from src.config import OBSERVATION_CUTOFF, WAREHOUSE_PATH


# Step 2: Define the shared response explanations once to keep wording consistent.
LABEL_DEFINITION = (
    "Synthetic forward label: no qualifying trade during the 30 calendar days "
    "after the 2026-10-31 observation cutoff. It is behavioral inactivity, "
    "not confirmed account closure."
)
COHORT_INTERPRETATION = (
    "Each row groups accounts by signup month and measures the project's single "
    "forward inactivity-label window. The complement is a retention proxy for "
    "that window, not a multi-period survival curve or causal retention effect."
)
RISK_INTERPRETATION = (
    "SHAP drivers explain the fitted XGBoost raw margin before isotonic calibration. "
    "They describe model behavior, not causes or customer intent. A recommendation "
    "marked funded is a saved scenario decision, not a real campaign contact."
)
SIMULATION_INTERPRETATION = (
    "This response reuses the saved deterministic proposals and applies the requested "
    "budget and uplift multiplier. Uplift and action costs are assumptions; values "
    "are scenario estimates, not measured retention or realized savings."
)


# Step 3: Convert optional stored driver text into concise list fields.
def _driver_list(value: Any) -> list[str]:
    """Split a cached semicolon-separated driver summary into JSON list items."""

    if not isinstance(value, str) or not value.strip():
        return []
    if value.startswith("No material contribution"):
        return []
    return [part.strip() for part in value.split("; ") if part.strip()]


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert a stored scalar to a finite float for a typed response."""

    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return default
    return numeric_value if np.isfinite(numeric_value) else default


# Step 4: Create an app factory so tests can point the service at a tiny fixture DB.
def create_app(
    database_path: str | Path = WAREHOUSE_PATH,
    shap_cache_path: str | Path | None = None,
) -> FastAPI:
    """Build the service with a configurable read-only analytics database path."""

    app = FastAPI(
        title="FinPulse AI Analytics API",
        summary="Typed churn, cohort, client explanation, and NBA scenario endpoints.",
        description=(
            "Serves synthetic FinPulse analytics from the prepared DuckDB warehouse. "
            "It does not make trades or contact clients."
        ),
        version="0.9.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.state.database_path = str(Path(database_path).expanduser().resolve())
    app.state.shap_cache_path = (
        str(Path(shap_cache_path).expanduser().resolve())
        if shap_cache_path is not None
        else None
    )

    # Resolve the same path for each request; load_snapshot caches the actual read.
    def get_snapshot(request: Request) -> DataSnapshot:
        """Return the worker-process snapshot or raise a clear service error."""

        try:
            return load_snapshot(
                request.app.state.database_path,
                request.app.state.shap_cache_path,
            )
        except RepositoryUnavailable as error:
            raise HTTPException(
                status_code=503,
                detail={"code": "analytics_data_unavailable", "message": str(error)},
            ) from error

    # Step 5: Return a successful health response even when optional data is missing.
    @app.get("/health", response_model=HealthResponse, tags=["Readiness"])
    def health(request: Request) -> HealthResponse:
        """Report whether required scores and optional explanation tables are ready."""

        try:
            snapshot = load_snapshot(
                request.app.state.database_path,
                request.app.state.shap_cache_path,
            )
        except RepositoryUnavailable as error:
            return HealthResponse(
                status="degraded",
                service="finpulse-analytics-api",
                data_ready=False,
                available_tables=[],
                shap_source="unavailable",
                message=str(error),
            )

        has_recommendations = "client_nba_recommendations" in snapshot.available_tables
        is_degraded = snapshot.shap_source == "unavailable" or not has_recommendations
        message = (
            "Scores, SHAP payloads, and policy decisions are ready."
            if not is_degraded
            else "Scores are available; one or more optional SHAP/policy artifacts are missing."
        )
        return HealthResponse(
            status="degraded" if is_degraded else "ok",
            service="finpulse-analytics-api",
            data_ready=True,
            available_tables=list(snapshot.available_tables),
            shap_source=snapshot.shap_source,
            message=message,
        )

    # Step 6: Serve high-level totals from the cached aggregates, not a live full scan.
    @app.get(
        "/metrics/executive",
        response_model=ExecutiveMetricsResponse,
        tags=["Portfolio analytics"],
        responses={503: {"description": "Required analytics table is unavailable."}},
    )
    def executive_metrics(
        snapshot: DataSnapshot = Depends(get_snapshot),
    ) -> ExecutiveMetricsResponse:
        """Return portfolio-level inactivity, CLV, risk, and action summaries."""

        metrics = snapshot.executive_metrics
        # The current roadmap has one 30-day forward label window after the cutoff.
        return ExecutiveMetricsResponse(
            **{
                key: metrics[key]
                for key in (
                    "client_count",
                    "active_trader_count",
                    "total_aum_inr",
                    "forward_inactivity_label_count",
                    "forward_inactivity_label_rate",
                    "mean_calibrated_churn_probability",
                    "total_brokerage_clv_12m_inr",
                    "total_brokerage_at_risk_inr",
                    "funded_recommendation_count",
                    "simulated_campaign_spend_inr",
                    "scenario_expected_net_value_inr",
                    "recommendation_counts",
                )
            },
            label_definition=LABEL_DEFINITION,
            interpretation_note=(
                "The label rate is descriptive for synthetic observations. Campaign "
                "spend and net value are taken from the saved Day 8 scenario table."
            ),
        )

    # Step 7: Describe signup cohorts without implying a multi-period retention curve.
    @app.get(
        "/cohorts/retention",
        response_model=CohortRetentionResponse,
        tags=["Portfolio analytics"],
        responses={503: {"description": "Required analytics table is unavailable."}},
    )
    def cohort_retention(
        limit: int = Query(default=120, ge=1, le=120),
        acquisition_channel: str | None = Query(default=None, max_length=80),
        persona: str | None = Query(default=None, max_length=100),
        snapshot: DataSnapshot = Depends(get_snapshot),
    ) -> CohortRetentionResponse:
        """Return signup-month aggregates for the defined forward label window."""

        # Apply UI filters to cached score rows, then aggregate with the same API rule.
        filtered_scores = pd.DataFrame([
            row["score"] for row in snapshot.clients.values()
            if (acquisition_channel is None or row["score"].get("acquisition_channel") == acquisition_channel)
            and (persona is None or row["score"].get("persona_name") == persona)
        ])
        filtered_cohorts = summarize_cohorts(filtered_scores) if not filtered_scores.empty else ()
        return CohortRetentionResponse(
            cohort_basis="Signup month from client_scores.signup_date",
            observation_cutoff=OBSERVATION_CUTOFF,
            label_window="2026-11-01 through 2026-11-30 (inclusive)",
            cohorts=list(filtered_cohorts[:limit]),
            interpretation_note=COHORT_INTERPRETATION,
        )

    # Step 8: Serve filtered persona/channel summaries for dashboard charting.
    @app.get(
        "/segments/distribution",
        response_model=SegmentDistributionResponse,
        tags=["Portfolio analytics"],
    )
    def segment_distribution(
        grouping: str = Query(default="persona", pattern="^(persona|acquisition_channel)$"),
        acquisition_channel: str | None = Query(default=None, max_length=80),
        persona: str | None = Query(default=None, max_length=100),
        snapshot: DataSnapshot = Depends(get_snapshot),
    ) -> SegmentDistributionResponse:
        """Aggregate persona or channel distributions after the selected filters."""

        score_rows = [row["score"] for row in snapshot.clients.values()]
        frame = pd.DataFrame(score_rows)
        channels = sorted(frame["acquisition_channel"].dropna().astype(str).unique().tolist())
        personas = sorted(frame["persona_name"].dropna().astype(str).unique().tolist())
        if acquisition_channel is not None:
            frame = frame.loc[frame["acquisition_channel"].eq(acquisition_channel)]
        if persona is not None:
            frame = frame.loc[frame["persona_name"].eq(persona)]
        category_column = "persona_name" if grouping == "persona" else "acquisition_channel"
        rows = []
        if not frame.empty:
            for name, group in frame.groupby(category_column, dropna=False, sort=True):
                label_rate = float(pd.to_numeric(group["is_churned_30d"], errors="coerce").fillna(0).mean())
                rows.append(SegmentDistributionItem(
                    segment_name=str(name),
                    client_count=len(group),
                    forward_inactivity_label_rate=label_rate,
                    mean_calibrated_churn_probability=float(group["calibrated_churn_probability"].mean()),
                    total_brokerage_at_risk_inr=float(group["brokerage_at_risk_inr"].sum()),
                ))
        return SegmentDistributionResponse(
            grouping=grouping,
            acquisition_channels=channels,
            personas=personas,
            segments=rows,
        )

    # Step 9: Provide a searchable, bounded list for the relationship-manager page.
    @app.get(
        "/clients/search",
        response_model=ClientSearchResponse,
        tags=["Client risk"],
    )
    def search_clients(
        query: str = Query(default="", max_length=64),
        limit: int = Query(default=20, ge=1, le=50),
        snapshot: DataSnapshot = Depends(get_snapshot),
    ) -> ClientSearchResponse:
        """Search client IDs without returning every score row to the UI."""

        normalized_query = query.strip().casefold()
        matching_rows = [
            payload["score"]
            for client_id, payload in snapshot.clients.items()
            if normalized_query in client_id.casefold()
        ]
        matching_rows.sort(key=lambda row: str(row["client_id"]))
        return ClientSearchResponse(
            query=query,
            total_matches=len(matching_rows),
            clients=[
                ClientSearchItem(
                    client_id=str(row["client_id"]),
                    persona_name=row.get("persona_name"),
                    calibrated_churn_probability=_safe_float(
                        row.get("calibrated_churn_probability")
                    ),
                )
                for row in matching_rows[:limit]
            ],
        )

    # Step 10: Build one client response from score, cached SHAP, and saved NBA maps.
    @app.get(
        "/clients/{client_id}/risk",
        response_model=ClientRiskResponse,
        tags=["Client risk"],
        responses={
            404: {"description": "The client ID is not present in the scored population."},
            503: {"description": "Required analytics table is unavailable."},
        },
    )
    def client_risk(
        client_id: str = PathParameter(min_length=1, max_length=64),
        snapshot: DataSnapshot = Depends(get_snapshot),
    ) -> ClientRiskResponse:
        """Return one client's probability, value, explanation, and NBA decision."""

        client_payload = snapshot.clients.get(client_id)
        if client_payload is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "client_not_found",
                    "message": f"No scored client was found for ID '{client_id}'.",
                },
            )

        # The requested explanation can be absent even while its local cache is healthy.
        score = client_payload["score"]
        shap_payload = client_payload["shap"]
        if shap_payload is None:
            shap_response = SHAPExplanation(
                available=False,
                source=snapshot.shap_source,
                message=(
                    "No cached SHAP row exists for this client; risk and value scores "
                    "are still available."
                ),
            )
        else:
            shap_response = SHAPExplanation(
                available=bool(
                    shap_payload.get("positive_risk_drivers")
                    or shap_payload.get("protective_drivers")
                ),
                source=snapshot.shap_source,
                explained_output=(
                    "XGBoost raw margin (log-odds), before isotonic calibration"
                ),
                base_value_log_odds=(
                    _safe_float(shap_payload.get("base_value_log_odds"))
                    if shap_payload.get("base_value_log_odds") is not None
                    else None
                ),
                model_log_odds=(
                    _safe_float(shap_payload.get("model_log_odds"))
                    if shap_payload.get("model_log_odds") is not None
                    else None
                ),
                additivity_abs_error=(
                    _safe_float(shap_payload.get("additivity_abs_error"))
                    if shap_payload.get("additivity_abs_error") is not None
                    else None
                ),
                positive_risk_drivers=_driver_list(
                    shap_payload.get("positive_risk_drivers")
                ),
                protective_drivers=_driver_list(
                    shap_payload.get("protective_drivers")
                ),
                feature_contributions=[
                    SHAPContribution(
                        feature_name=column.removeprefix("shap__"),
                        contribution_log_odds=_safe_float(value),
                    )
                    for column, value in shap_payload.items()
                    if column.startswith("shap__") and value is not None
                ],
                message=(
                    "Cached client-level SHAP payload loaded. Contributions explain "
                    "the tree margin and are not causal effects."
                    if snapshot.shap_source != "unavailable"
                    else "SHAP data is unavailable; saved risk scores remain usable."
                ),
            )

        # Missing Day 8 rows do not hide risk scores; emit an explicit monitor fallback.
        nba_payload = client_payload["nba"] or {}
        recommendation = Recommendation(
            proposed_action=str(
                nba_payload.get("proposed_action", "Monitor / No Funded Action")
            ),
            recommended_action=str(
                nba_payload.get("recommended_action", "Monitor / No Funded Action")
            ),
            status=str(nba_payload.get("recommendation_status", "unavailable")),
            reason=str(
                nba_payload.get(
                    "decision_reason", "No saved Day 8 recommendation is available."
                )
            ),
            estimated_action_cost_inr=_safe_float(
                nba_payload.get("estimated_action_cost_inr")
            ),
            expected_retained_brokerage_inr=_safe_float(
                nba_payload.get("expected_retained_brokerage_inr")
            ),
            expected_net_value_inr=_safe_float(
                nba_payload.get("expected_net_value_inr")
            ),
            expected_roi=_safe_float(nba_payload.get("expected_roi")),
        )

        # Keep soft membership probabilities visible instead of returning only a hard label.
        memberships = {
            f"component_{index}": _safe_float(score.get(f"persona_probability_{index}"))
            for index in range(4)
            if score.get(f"persona_probability_{index}") is not None
        }
        persona = PersonaScores(
            name=score.get("persona_name"),
            winning_probability=(
                _safe_float(score.get("persona_probability"))
                if score.get("persona_probability") is not None
                else None
            ),
            component_memberships=memberships,
        )

        # Pydantic serializes the date and validates every numeric response field.
        label_value = score.get("is_churned_30d")
        return ClientRiskResponse(
            client_id=client_id,
            signup_date=score.get("signup_date"),
            score_cohort_role=score.get("score_cohort_role"),
            is_churned_30d=(bool(label_value) if label_value is not None else None),
            calibrated_churn_probability=_safe_float(
                score.get("calibrated_churn_probability")
            ),
            brokerage_clv_12m_inr=_safe_float(score.get("brokerage_clv_12m_inr")),
            brokerage_at_risk_inr=_safe_float(score.get("brokerage_at_risk_inr")),
            persona=persona,
            shap=shap_response,
            next_best_action=recommendation,
            label_definition=LABEL_DEFINITION,
            interpretation_note=RISK_INTERPRETATION,
        )

    # Step 11: Re-run scenario arithmetic against cached proposals without writing data.
    @app.post(
        "/simulate/nba",
        response_model=NBASimulationResponse,
        tags=["What-if simulation"],
        responses={
            503: {"description": "Saved recommendations are unavailable for simulation."}
        },
    )
    def simulate_nba(
        request_body: NBASimulationRequest,
        snapshot: DataSnapshot = Depends(get_snapshot),
    ) -> NBASimulationResponse:
        """Apply requested assumptions to copies of saved proposals, never the DB."""

        if not snapshot.recommendation_rows:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "nba_data_unavailable",
                    "message": "Run the Day 8 NBA workflow before requesting a simulation.",
                },
            )

        # Defer importing the policy module until a simulation is actually requested.
        from src.ml.nba_engine import _allocate_campaign_budget

        # Work on a new frame so one what-if request cannot alter another request.
        scenario = pd.DataFrame(snapshot.recommendation_rows).copy()
        required_columns = {
            "client_id",
            "proposed_action",
            "rule_reason",
            "calibrated_churn_probability",
            "assumed_relative_retention_uplift",
            "brokerage_clv_12m_inr",
            "estimated_action_cost_inr",
        }
        missing_columns = sorted(required_columns - set(scenario.columns))
        if missing_columns:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "nba_schema_unavailable",
                    "message": f"Saved recommendation fields are missing: {missing_columns}",
                },
            )

        # Scale only the assumed relative uplift and keep it within probability bounds.
        scenario["assumed_relative_retention_uplift"] = (
            pd.to_numeric(
                scenario["assumed_relative_retention_uplift"], errors="coerce"
            ).fillna(0.0)
            * request_body.relative_uplift_multiplier
        ).clip(lower=0.0, upper=1.0)
        scenario["assumed_absolute_probability_reduction"] = (
            pd.to_numeric(
                scenario["calibrated_churn_probability"], errors="coerce"
            ).fillna(0.0)
            * scenario["assumed_relative_retention_uplift"]
        )
        scenario["expected_retained_brokerage_inr"] = (
            scenario["assumed_absolute_probability_reduction"]
            * pd.to_numeric(
                scenario["brokerage_clv_12m_inr"], errors="coerce"
            ).fillna(0.0)
        )
        scenario["expected_net_value_inr"] = (
            scenario["expected_retained_brokerage_inr"]
            - pd.to_numeric(
                scenario["estimated_action_cost_inr"], errors="coerce"
            ).fillna(0.0)
        )
        action_cost = scenario["estimated_action_cost_inr"].to_numpy(dtype="float64")
        scenario["expected_roi"] = np.divide(
            scenario["expected_net_value_inr"].to_numpy(dtype="float64"),
            action_cost,
            out=np.zeros(len(scenario), dtype="float64"),
            where=action_cost > 0,
        )

        # Reuse the Day 8 stable allocator with the scenario's new budget limit.
        allocated = _allocate_campaign_budget(
            scenario,
            budget_inr=float(request_body.campaign_budget_inr),
        )
        funded_rows = allocated[allocated["recommendation_status"].eq("funded")]
        funded_rows = funded_rows.sort_values(
            ["budget_rank", "expected_net_value_inr"],
            ascending=[True, False],
            kind="mergesort",
        )
        preview = [
            SimulationClient(
                client_id=str(row["client_id"]),
                action=str(row["recommended_action"]),
                status=str(row["recommendation_status"]),
                estimated_action_cost_inr=_safe_float(
                    row["estimated_action_cost_inr"]
                ),
                expected_retained_brokerage_inr=_safe_float(
                    row["expected_retained_brokerage_inr"]
                ),
                expected_net_value_inr=_safe_float(row["expected_net_value_inr"]),
                budget_rank=(
                    int(row["budget_rank"]) if pd.notna(row["budget_rank"]) else None
                ),
            )
            for _, row in funded_rows.head(request_body.top_client_count).iterrows()
        ]

        # Keep the selected client's scenario visible even when the global budget defers it.
        client_row = None
        if request_body.client_id is not None:
            matching_client = allocated.loc[
                allocated["client_id"].astype(str).eq(request_body.client_id)
            ]
            if matching_client.empty:
                raise HTTPException(
                    status_code=404,
                    detail={
                        "code": "client_not_found",
                        "message": f"No scored client was found for ID '{request_body.client_id}'.",
                    },
                )
            row = matching_client.iloc[0]
            client_row = SimulationClient(
                client_id=str(row["client_id"]),
                action=str(row["recommended_action"]),
                status=str(row["recommendation_status"]),
                estimated_action_cost_inr=_safe_float(row["estimated_action_cost_inr"]),
                expected_retained_brokerage_inr=_safe_float(row["expected_retained_brokerage_inr"]),
                expected_net_value_inr=_safe_float(row["expected_net_value_inr"]),
                budget_rank=int(row["budget_rank"]) if pd.notna(row["budget_rank"]) else None,
            )

        # Aggregate funded economics only; deferred candidates are not campaign spend.
        proposed_mask = allocated["proposed_action"].ne("Monitor / No Funded Action")
        funded_spend = float(funded_rows["estimated_action_cost_inr"].sum())
        funded_retained_value = float(
            funded_rows["expected_retained_brokerage_inr"].sum()
        )
        funded_net_value = float(funded_rows["expected_net_value_inr"].sum())
        return NBASimulationResponse(
            policy_version=snapshot.policy_version,
            campaign_budget_inr=request_body.campaign_budget_inr,
            relative_uplift_multiplier=request_body.relative_uplift_multiplier,
            client_count=int(len(allocated)),
            proposed_client_count=int(proposed_mask.sum()),
            funded_client_count=int(
                allocated["recommendation_status"].eq("funded").sum()
            ),
            budget_deferred_client_count=int(
                allocated["recommendation_status"].eq("budget_deferred").sum()
            ),
            non_positive_net_value_client_count=int(
                allocated["recommendation_status"].eq("non_positive_net_value").sum()
            ),
            simulated_campaign_spend_inr=funded_spend,
            remaining_budget_inr=max(
                0.0, float(request_body.campaign_budget_inr) - funded_spend
            ),
            scenario_expected_retained_brokerage_inr=funded_retained_value,
            scenario_expected_net_value_inr=funded_net_value,
            funded_clients=preview,
            client_scenario=client_row,
            interpretation_note=SIMULATION_INTERPRETATION,
        )

    # Step 12: Convert uncaught repository errors into a small, predictable JSON body.
    @app.exception_handler(RepositoryUnavailable)
    async def repository_error_handler(
        _request: Request, error: RepositoryUnavailable
    ) -> JSONResponse:
        """Return a controlled 503 when required warehouse inputs are missing."""

        return JSONResponse(
            status_code=503,
            content={
                "code": "analytics_data_unavailable",
                "detail": str(error),
            },
        )

    return app


# Step 13: Export the importable ASGI application used by Uvicorn and TestClient.
app = create_app()

