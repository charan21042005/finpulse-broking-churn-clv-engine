"""Inspect one API-scored client, local SHAP drivers, and offer assumptions."""

# Step 1: Import the page tools and keep the data path connected to FastAPI.
from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


# Step 2: Centralize API requests so every displayed value comes from the service.
API_BASE_URL = os.getenv("FINPULSE_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT_SECONDS = 8


def get_api_payload(route: str, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fetch one JSON endpoint and let the page show a friendly error on failure."""

    response = requests.get(
        f"{API_BASE_URL}{route}", params=parameters, timeout=REQUEST_TIMEOUT_SECONDS
    )
    response.raise_for_status()
    return response.json()


def post_api_payload(route: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Submit scenario controls to the API without changing the saved warehouse."""

    response = requests.post(
        f"{API_BASE_URL}{route}", json=payload, timeout=REQUEST_TIMEOUT_SECONDS
    )
    response.raise_for_status()
    return response.json()


def format_client_option(client: dict[str, Any]) -> str:
    """Make a compact dropdown label from a bounded client-search result."""

    persona = client.get("persona_name") or "Persona unavailable"
    probability = float(client["calibrated_churn_probability"])
    return f"{client['client_id']} | {persona} | {probability:.1%} churn score"


# Step 3: Explain the page purpose and fetch a small searchable set of API matches.
st.title("Client Risk Inspector")
st.caption("Client-level risk review | SHAP explanation | Scenario-only offer simulator")
st.markdown(
    "Use this view to move from a portfolio score to one client's model evidence. "
    "A high score is a prioritization signal, not proof of intent or a guaranteed outcome."
)

search_query = st.text_input(
    "Search client ID",
    value="",
    max_chars=64,
    placeholder="For example: FP000105",
    help="Search is performed by the API and returns at most 20 matching client IDs.",
)

try:
    search_payload = get_api_payload(
        "/clients/search", parameters={"query": search_query, "limit": 20}
    )
except requests.RequestException as error:
    st.error(f"Could not search clients through {API_BASE_URL}. Start the API first.")
    st.code(str(error))
    st.stop()

client_matches = search_payload.get("clients", [])
if not client_matches:
    st.info("No client IDs match this search. Try a shorter prefix such as FP000.")
    st.stop()

# Step 4: Let the RM choose a real result and load its risk explanation contract.
client_by_label = {format_client_option(client): client for client in client_matches}
selected_label = st.selectbox("Matching clients", options=list(client_by_label))
selected_client_id = client_by_label[selected_label]["client_id"]

try:
    risk_payload = get_api_payload(f"/clients/{selected_client_id}/risk")
except requests.RequestException as error:
    st.error("The selected client's risk payload could not be loaded.")
    st.code(str(error))
    st.stop()

# Step 5: Put the decision-relevant probability and value measures first.
st.subheader(f"Client snapshot: {risk_payload['client_id']}")
metric_columns = st.columns(4)
metric_columns[0].metric(
    "Calibrated churn score",
    f"{risk_payload['calibrated_churn_probability']:.1%}",
    help=risk_payload["label_definition"],
)
metric_columns[1].metric(
    "12-month brokerage CLV",
    f"INR {risk_payload['brokerage_clv_12m_inr']:,.0f}",
    help="A discounted brokerage-value scenario from the prepared feature warehouse.",
)
metric_columns[2].metric(
    "Brokerage at risk",
    f"INR {risk_payload['brokerage_at_risk_inr']:,.0f}",
    help="The project scenario combines calibrated churn probability and 12-month CLV.",
)
metric_columns[3].metric(
    "GMM persona",
    risk_payload["persona"].get("name") or "Unavailable",
    help="The name is the most-likely Gaussian Mixture component; memberships are soft scores.",
)
st.caption(risk_payload["interpretation_note"])

# Step 6: Plot probability as a gauge while keeping its one-window label visible.
left_chart, right_chart = st.columns([1, 1])
with left_chart:
    st.markdown("#### Calibrated probability")
    probability = risk_payload["calibrated_churn_probability"]
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%", "valueformat": ".1f"},
        title={"text": "Estimated forward inactivity probability"},
        gauge={
            "axis": {"range": [0, 100], "ticksuffix": "%"},
            "bar": {"color": "#08b5e5"},
            "steps": [
                {"range": [0, 20], "color": "#dcfce7"},
                {"range": [20, 50], "color": "#fef3c7"},
                {"range": [50, 100], "color": "#fee2e2"},
            ],
        },
    ))
    gauge.update_layout(height=290, margin={"l": 25, "r": 25, "t": 55, "b": 15})
    st.plotly_chart(gauge, use_container_width=True)
    st.caption("This is a calibrated estimate for the project's defined 30-day label.")

# Step 7: Show the four soft persona memberships, rather than hiding uncertainty.
with right_chart:
    st.markdown("#### Behavioral persona membership")
    memberships = risk_payload["persona"].get("component_memberships", {})
    if memberships:
        membership_frame = pd.DataFrame(
            [{"Persona component": key, "Membership score": value}
             for key, value in memberships.items()]
        ).sort_values("Membership score", ascending=True)
        persona_chart = go.Figure(go.Bar(
            x=membership_frame["Membership score"],
            y=membership_frame["Persona component"],
            orientation="h",
            marker_color="#805ad5",
            text=membership_frame["Membership score"].map(lambda value: f"{value:.1%}"),
            textposition="outside",
        ))
        persona_chart.update_xaxes(range=[0, 1], tickformat=".0%", title="Membership score")
        persona_chart.update_layout(height=290, margin={"l": 20, "r": 40, "t": 20, "b": 35})
        st.plotly_chart(persona_chart, use_container_width=True)
        st.caption("GMM memberships express model similarity; the winning label is not a fixed identity.")
    else:
        st.info("Persona membership values are unavailable for this client.")

# Step 8: Reconstruct the SHAP waterfall on the exact raw-margin output scale.
st.subheader("Why did the tree model produce this raw score?")
st.markdown(
    "SHAP contributions add to the XGBoost raw margin (log-odds), before the separate "
    "isotonic probability calibration step. Positive bars move the margin upward; "
    "negative bars move it downward. These are model attributions, not causal effects."
)
shap_payload = risk_payload["shap"]
contributions = shap_payload.get("feature_contributions", [])
base_margin = shap_payload.get("base_value_log_odds")
model_margin = shap_payload.get("model_log_odds")
if shap_payload.get("available") and contributions and base_margin is not None and model_margin is not None:
    contribution_frame = pd.DataFrame(contributions)
    contribution_frame = contribution_frame.sort_values(
        "contribution_log_odds", key=lambda values: values.abs(), ascending=False
    )
    visible_count = min(12, len(contribution_frame))
    visible = contribution_frame.head(visible_count).copy()
    hidden = contribution_frame.iloc[visible_count:]
    labels = ["Average model margin"]
    values = [float(base_margin)]
    measures = ["absolute"]
    for row in visible.to_dict(orient="records"):
        labels.append(row["feature_name"].replace("__", " / ").replace("_", " "))
        values.append(float(row["contribution_log_odds"]))
        measures.append("relative")
    if not hidden.empty:
        labels.append("All remaining features")
        values.append(float(hidden["contribution_log_odds"].sum()))
        measures.append("relative")
    labels.append("XGBoost raw margin")
    values.append(float(model_margin))
    measures.append("total")
    waterfall = go.Figure(go.Waterfall(
        name="SHAP contribution",
        orientation="v",
        measure=measures,
        x=labels,
        y=values,
        connector={"line": {"color": "#64748b"}},
        increasing={"marker": {"color": "#e05252"}},
        decreasing={"marker": {"color": "#168a57"}},
        totals={"marker": {"color": "#1d3557"}},
        hovertemplate="%{x}<br>Contribution / margin: %{y:.5f} log-odds<extra></extra>",
    ))
    waterfall.update_layout(
        height=520,
        xaxis_title="Baseline plus local feature contributions",
        yaxis_title="XGBoost raw margin (log-odds)",
        xaxis_tickangle=-35,
        showlegend=False,
        margin={"l": 55, "r": 25, "t": 30, "b": 150},
    )
    st.plotly_chart(waterfall, use_container_width=True)
    reconstructed_margin = float(base_margin) + sum(
        float(item["contribution_log_odds"]) for item in contributions
    )
    st.caption(
        f"Additivity check: baseline + all {len(contributions)} feature contributions "
        f"= {reconstructed_margin:.6f}; stored model margin = {float(model_margin):.6f}; "
        f"absolute stored error = {float(shap_payload.get('additivity_abs_error') or 0):.2e}."
    )
else:
    st.info(shap_payload.get("message", "Exact SHAP contributions are unavailable."))

with st.expander("Read the SHAP waterfall from first principles"):
    st.markdown(
        "The first bar is the model's reference margin. Each following bar adds one "
        "client-specific feature contribution, and the final total is the model margin. "
        "A positive contribution raises the raw score relative to the reference; a "
        "negative contribution lowers it. The probability gauge is calibrated separately, "
        "so the waterfall bars are not percentages."
    )
    st.write(shap_payload.get("positive_risk_drivers", []), "Higher-margin driver summaries")
    st.write(shap_payload.get("protective_drivers", []), "Lower-margin driver summaries")

# Step 9: Display the saved policy action and explain its current scenario status.
st.subheader("Saved Next-Best-Action proposal")
action = risk_payload["next_best_action"]
action_columns = st.columns(3)
action_columns[0].metric("Action", action["recommended_action"])
action_columns[1].metric("Scenario status", action["status"].replace("_", " ").title())
action_columns[2].metric("Estimated action cost", f"INR {action['estimated_action_cost_inr']:,.0f}")
st.write(action["reason"])
st.caption(
    f"Expected retained brokerage: INR {action['expected_retained_brokerage_inr']:,.0f} | "
    f"Expected net scenario value: INR {action['expected_net_value_inr']:,.0f} | "
    f"Expected ROI: {action['expected_roi']:.2f}"
)

# Step 10: Recompute the policy scenario as the user changes offer assumptions.
st.subheader("Simulate offer lift and campaign budget")
st.markdown(
    "This control scales the stored relative retention-uplift assumption and reruns "
    "the deterministic budget allocator. It is a sensitivity analysis, not a trained "
    "causal uplift model or a real offer dispatch."
)
control_columns = st.columns(2)
uplift_multiplier = control_columns[0].slider(
    "Relative uplift assumption multiplier", min_value=0.0, max_value=2.0,
    value=1.0, step=0.1,
    help="1.0 keeps the saved assumption; 0.0 removes modeled incremental retention benefit.",
)
campaign_budget = control_columns[1].slider(
    "Campaign budget (INR)", min_value=0, max_value=100_000,
    value=10_000, step=500,
)
try:
    scenario_payload = post_api_payload(
        "/simulate/nba",
        {
            "client_id": selected_client_id,
            "campaign_budget_inr": campaign_budget,
            "relative_uplift_multiplier": uplift_multiplier,
            "top_client_count": 5,
        },
    )
except requests.RequestException as error:
    st.error("The offer scenario could not be recalculated by the API.")
    st.code(str(error))
    st.stop()

client_scenario = scenario_payload.get("client_scenario")
if client_scenario:
    result_columns = st.columns(4)
    result_columns[0].metric("Selected client status", client_scenario["status"].replace("_", " ").title())
    result_columns[1].metric("Retained brokerage scenario", f"INR {client_scenario['expected_retained_brokerage_inr']:,.0f}")
    result_columns[2].metric("Client net scenario value", f"INR {client_scenario['expected_net_value_inr']:,.0f}")
    result_columns[3].metric("Funded portfolio clients", f"{scenario_payload['funded_client_count']:,}")
    st.caption(
        f"Selected-client action: {client_scenario['action']} | "
        f"Estimated cost: INR {client_scenario['estimated_action_cost_inr']:,.0f} | "
        f"Global budget rank: {client_scenario.get('budget_rank') or 'not funded'}"
    )

# Step 11: Plot funded campaign economics so offer lift has a visible sensitivity curve.
uplift_values = [0.0, 0.5, 1.0, 1.5, 2.0]
try:
    sensitivity_rows = []
    for multiplier in uplift_values:
        result = post_api_payload(
            "/simulate/nba",
            {
                "client_id": selected_client_id,
                "campaign_budget_inr": campaign_budget,
                "relative_uplift_multiplier": multiplier,
                "top_client_count": 0,
            },
        )
        sensitivity_rows.append({
            "uplift_multiplier": multiplier,
            "portfolio_net_value_inr": result["scenario_expected_net_value_inr"],
            "funded_clients": result["funded_client_count"],
            "spend_inr": result["simulated_campaign_spend_inr"],
        })
    sensitivity_frame = pd.DataFrame(sensitivity_rows)
    sensitivity_chart = go.Figure()
    sensitivity_chart.add_trace(go.Scatter(
        x=sensitivity_frame["uplift_multiplier"],
        y=sensitivity_frame["portfolio_net_value_inr"],
        mode="lines+markers",
        name="Expected net scenario value",
        line={"color": "#087e8b", "width": 3},
        hovertemplate="Uplift multiplier %{x:.1f}<br>Net INR %{y:,.0f}<extra></extra>",
    ))
    sensitivity_chart.update_layout(
        height=360,
        xaxis_title="Relative uplift assumption multiplier",
        yaxis_title="Funded portfolio net scenario value (INR)",
        margin={"l": 50, "r": 20, "t": 20, "b": 55},
    )
    st.plotly_chart(sensitivity_chart, use_container_width=True)
    st.caption(
        "Each point is a fresh API allocation using the same budget and a different "
        "uplift assumption. Compare funded counts and spend in the table below."
    )
    st.dataframe(
        sensitivity_frame.style.format({
            "uplift_multiplier": "{:.1f}x",
            "portfolio_net_value_inr": "INR {:,.0f}",
            "spend_inr": "INR {:,.0f}",
        }),
        use_container_width=True,
        hide_index=True,
    )
except requests.RequestException as error:
    st.warning("The sensitivity curve is unavailable; the selected scenario still loaded.")
    st.code(str(error))

# Step 12: Close with the response-level economic and causal interpretation boundary.
st.info(scenario_payload["interpretation_note"])
st.caption(
    "FinPulse AI | Synthetic analytics | Values shown are estimates and policy scenarios, "
    "not client contact, financial advice, or realized brokerage savings."
)
