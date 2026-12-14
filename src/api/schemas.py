"""Pydantic v2 contracts for the FinPulse analytics API."""

# Step 1: Import precise typing and Pydantic tools for stable JSON contracts.
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


# Step 2: Reject undeclared fields so API payloads cannot silently drift.
class APIModel(BaseModel):
    """Base contract that keeps response and request fields explicit."""

    model_config = ConfigDict(extra="forbid")


# Step 3: Describe readiness and portfolio-level responses before client details.
class HealthResponse(APIModel):
    """Describe service availability and the artifacts loaded from storage."""

    status: Literal["ok", "degraded"]
    service: str
    data_ready: bool
    available_tables: list[str] = Field(default_factory=list)
    shap_source: Literal["duckdb_table", "csv_cache", "unavailable"]
    message: str


class ActionCount(APIModel):
    """Count clients grouped by their final action and policy status."""

    action: str
    status: str
    clients: int = Field(ge=0)


class ExecutiveMetricsResponse(APIModel):
    """Return portfolio-level model and scenario measures for an overview."""

    dataset_kind: Literal["synthetic"] = "synthetic"
    client_count: int = Field(ge=0)
    active_trader_count: int = Field(ge=0)
    total_aum_inr: FiniteFloat = Field(ge=0)
    forward_inactivity_label_count: int = Field(ge=0)
    forward_inactivity_label_rate: FiniteFloat = Field(ge=0, le=1)
    mean_calibrated_churn_probability: FiniteFloat = Field(ge=0, le=1)
    total_brokerage_clv_12m_inr: FiniteFloat = Field(ge=0)
    total_brokerage_at_risk_inr: FiniteFloat = Field(ge=0)
    funded_recommendation_count: int = Field(ge=0)
    simulated_campaign_spend_inr: FiniteFloat = Field(ge=0)
    scenario_expected_net_value_inr: FiniteFloat
    recommendation_counts: list[ActionCount] = Field(default_factory=list)
    label_definition: str
    interpretation_note: str


# Step 4: Keep signup-month cohort measures grouped in a nested response contract.
class CohortRetentionItem(APIModel):
    """Describe one signup-month cohort's forward inactivity label rate."""

    signup_cohort: str
    client_count: int = Field(ge=0)
    forward_inactivity_label_count: int = Field(ge=0)
    forward_inactivity_label_rate: FiniteFloat = Field(ge=0, le=1)
    retention_proxy_rate: FiniteFloat = Field(ge=0, le=1)
    mean_calibrated_churn_probability: FiniteFloat = Field(ge=0, le=1)
    mean_brokerage_clv_12m_inr: FiniteFloat = Field(ge=0)


class CohortRetentionResponse(APIModel):
    """Return signup cohorts and explain the project's single-window label."""

    cohort_basis: str
    observation_cutoff: str
    label_window: str
    cohorts: list[CohortRetentionItem] = Field(default_factory=list)
    interpretation_note: str


# Step 5: Define nested client explanation and recommendation contracts.
class PersonaScores(APIModel):
    """Expose the best-match persona and its four soft membership scores."""

    name: str | None = None
    winning_probability: FiniteFloat | None = Field(default=None, ge=0, le=1)
    component_memberships: dict[str, FiniteFloat] = Field(default_factory=dict)


class SHAPContribution(APIModel):
    """Represent one exact local tree contribution in raw-margin units."""

    feature_name: str
    contribution_log_odds: FiniteFloat


class SHAPExplanation(APIModel):
    """Carry exact cached attributions plus concise driver summaries."""

    available: bool
    source: Literal["duckdb_table", "csv_cache", "unavailable"]
    explained_output: str | None = None
    base_value_log_odds: FiniteFloat | None = None
    model_log_odds: FiniteFloat | None = None
    additivity_abs_error: FiniteFloat | None = Field(default=None, ge=0)
    positive_risk_drivers: list[str] = Field(default_factory=list)
    protective_drivers: list[str] = Field(default_factory=list)
    feature_contributions: list[SHAPContribution] = Field(default_factory=list)
    message: str


class Recommendation(APIModel):
    """Describe the saved rule proposal and its final budget-gated status."""

    proposed_action: str
    recommended_action: str
    status: str
    reason: str
    estimated_action_cost_inr: FiniteFloat = Field(ge=0)
    expected_retained_brokerage_inr: FiniteFloat
    expected_net_value_inr: FiniteFloat
    expected_roi: FiniteFloat


class ClientRiskResponse(APIModel):
    """Return one client's risk, value, explanation, and policy decision."""

    client_id: str
    signup_date: date | None = None
    score_cohort_role: str | None = None
    is_churned_30d: bool | None = None
    calibrated_churn_probability: FiniteFloat = Field(ge=0, le=1)
    brokerage_clv_12m_inr: FiniteFloat = Field(ge=0)
    brokerage_at_risk_inr: FiniteFloat = Field(ge=0)
    persona: PersonaScores
    shap: SHAPExplanation
    next_best_action: Recommendation
    label_definition: str
    interpretation_note: str


# Step 6: Validate caller-supplied what-if controls and cap the returned preview.
class ClientSearchItem(APIModel):
    """Summarize one matching client in the RM search dropdown."""

    client_id: str
    persona_name: str | None = None
    calibrated_churn_probability: FiniteFloat = Field(ge=0, le=1)


class ClientSearchResponse(APIModel):
    """Return bounded client matches without exposing a full client dump."""

    query: str
    total_matches: int = Field(ge=0)
    clients: list[ClientSearchItem] = Field(default_factory=list)


class NBASimulationRequest(APIModel):
    """Set scenario-only budget, uplift, and optional selected-client context."""

    client_id: str | None = Field(default=None, min_length=1, max_length=64)
    campaign_budget_inr: FiniteFloat = Field(default=500.0, ge=0, le=1_000_000_000)
    relative_uplift_multiplier: FiniteFloat = Field(default=1.0, ge=0, le=5)
    top_client_count: int = Field(default=10, ge=0, le=50)


class SimulationClient(APIModel):
    """Summarize one client selected by a what-if budget simulation."""

    client_id: str
    action: str
    status: str
    estimated_action_cost_inr: FiniteFloat = Field(ge=0)
    expected_retained_brokerage_inr: FiniteFloat
    expected_net_value_inr: FiniteFloat
    budget_rank: int | None = Field(default=None, ge=1)


class NBASimulationResponse(APIModel):
    """Report aggregate what-if outcomes and a bounded client preview."""

    policy_version: str
    campaign_budget_inr: FiniteFloat = Field(ge=0)
    relative_uplift_multiplier: FiniteFloat = Field(ge=0)
    client_count: int = Field(ge=0)
    proposed_client_count: int = Field(ge=0)
    funded_client_count: int = Field(ge=0)
    budget_deferred_client_count: int = Field(ge=0)
    non_positive_net_value_client_count: int = Field(ge=0)
    simulated_campaign_spend_inr: FiniteFloat = Field(ge=0)
    remaining_budget_inr: FiniteFloat = Field(ge=0)
    scenario_expected_retained_brokerage_inr: FiniteFloat = Field(ge=0)
    scenario_expected_net_value_inr: FiniteFloat
    uplift_is_assumption: bool = True
    funded_clients: list[SimulationClient] = Field(default_factory=list)
    client_scenario: SimulationClient | None = None
    interpretation_note: str


class ErrorResponse(APIModel):
    """Provide a predictable error body for missing analytics resources."""

    detail: str
    code: str



# Step 7: Define segment summaries for the interactive executive filters.
class SegmentDistributionItem(APIModel):
    """Aggregate one business segment without returning client-level records."""

    segment_name: str
    client_count: int = Field(ge=0)
    forward_inactivity_label_rate: FiniteFloat = Field(ge=0, le=1)
    mean_calibrated_churn_probability: FiniteFloat = Field(ge=0, le=1)
    total_brokerage_at_risk_inr: FiniteFloat = Field(ge=0)


class SegmentDistributionResponse(APIModel):
    """Return filtered segment rows and the available filter choices."""

    grouping: Literal["persona", "acquisition_channel"]
    acquisition_channels: list[str] = Field(default_factory=list)
    personas: list[str] = Field(default_factory=list)
    segments: list[SegmentDistributionItem] = Field(default_factory=list)
