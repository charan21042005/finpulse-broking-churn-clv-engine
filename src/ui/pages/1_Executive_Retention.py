"""Show live portfolio KPIs, signup cohorts, and persona/channel summaries."""

# Step 1: Import Streamlit, HTTP, and Plotly tools for this interactive page.
from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


# Step 2: Keep API access in one helper so charts never embed business data.
API_BASE_URL = os.getenv("FINPULSE_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT_SECONDS = 8


def get_api_payload(route: str, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    """Request one JSON resource and turn service failures into readable messages."""

    response = requests.get(
        f"{API_BASE_URL}{route}",
        params=parameters,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


# Step 3: Fetch the small filter vocabulary and keep errors visible to the user.
st.title("Executive Retention & Cohort Analytics")
st.caption("Live portfolio view ? Synthetic client data ? Source: FinPulse FastAPI")

try:
    filter_payload = get_api_payload("/segments/distribution")
    executive_payload = get_api_payload("/metrics/executive")
except requests.RequestException as error:
    st.error(
        f"Could not load the FinPulse API at {API_BASE_URL}. "
        "Start the FastAPI service and check its health endpoint."
    )
    st.code(str(error))
    st.stop()

# Step 4: Let users choose real acquisition and persona values returned by the API.
with st.sidebar:
    st.header("Dashboard filters")
    selected_channel = st.selectbox(
        "Acquisition channel",
        options=["All channels", *filter_payload["acquisition_channels"]],
        help="Filters cohort and segment summaries by the client's recorded acquisition channel.",
    )
    selected_persona = st.selectbox(
        "GMM persona",
        options=["All personas", *filter_payload["personas"]],
        help="Filters cohort and segment summaries by the client's most likely persona.",
    )

# Step 5: Convert the UI selections to query parameters understood by the API.
filter_parameters: dict[str, str] = {}
if selected_channel != "All channels":
    filter_parameters["acquisition_channel"] = selected_channel
if selected_persona != "All personas":
    filter_parameters["persona"] = selected_persona

try:
    cohort_payload = get_api_payload(
        "/cohorts/retention",
        parameters={"limit": 120, **filter_parameters},
    )
    persona_payload = get_api_payload(
        "/segments/distribution",
        parameters={"grouping": "persona", **filter_parameters},
    )
    channel_payload = get_api_payload(
        "/segments/distribution",
        parameters={"grouping": "acquisition_channel", **filter_parameters},
    )
except requests.RequestException as error:
    st.error("The dashboard filters could not be loaded from the API.")
    st.code(str(error))
    st.stop()

# Step 6: Display API-backed KPI cards and retain precise label definitions.
st.subheader("Portfolio snapshot")
kpi_columns = st.columns(4)
kpi_columns[0].metric(
    "Scored clients", f"{executive_payload['client_count']:,}",
    help="Clients with a saved Day 6?8 analytical score.",
)
kpi_columns[1].metric(
    "Active traders this month", f"{executive_payload['active_trader_count']:,}",
    help="Clients whose prepared current-month trade count is greater than zero.",
)
kpi_columns[2].metric(
    "Portfolio value / AUM proxy", f"?{executive_payload['total_aum_inr']:,.0f}",
    help="Sum of synthetic current portfolio value from the prepared client feature snapshot; a project AUM proxy.",
)
kpi_columns[3].metric(
    "Forward inactivity label",
    f"{executive_payload['forward_inactivity_label_rate']:.1%}",
    help=executive_payload["label_definition"],
)

value_columns = st.columns(2)
value_columns[0].metric(
    "Brokerage-at-risk scenario",
    f"?{executive_payload['total_brokerage_at_risk_inr']:,.0f}",
    help="Sum of calibrated probability ? discounted 12-month brokerage CLV scenarios.",
)
value_columns[1].metric(
    "Mean calibrated churn score",
    f"{executive_payload['mean_calibrated_churn_probability']:.1%}",
    help="Mean estimated probability for the project's defined forward inactivity label.",
)
st.caption(executive_payload["interpretation_note"])

# Step 7: Build dataframes only from API JSON, then reflect the active filters.
cohort_frame = pd.DataFrame(cohort_payload["cohorts"])
persona_frame = pd.DataFrame(persona_payload["segments"])
channel_frame = pd.DataFrame(channel_payload["segments"])

# Step 8: Plot a one-window cohort heatmap without claiming a retention matrix.
st.subheader("Signup cohort outcome heatmap")
st.markdown(
    "Each row is a signup month; the single color column is the observed synthetic "
    "30-day forward inactivity-label rate. The project has one forward label window, "
    "so this is not a multi-month survival or retention matrix."
)
if cohort_frame.empty:
    st.info("No signup cohorts match the selected filters.")
else:
    cohort_heatmap = cohort_frame.set_index("signup_cohort")[
        ["forward_inactivity_label_rate"]
    ]
    cohort_figure = px.imshow(
        cohort_heatmap,
        aspect="auto",
        color_continuous_scale="RdYlGn_r",
        zmin=0,
        zmax=1,
        labels={
            "x": "Observed forward outcome",
            "y": "Signup month",
            "color": "Label rate",
        },
        title="Forward inactivity-label rate by signup cohort",
    )
    cohort_figure.update_xaxes(
        tickmode="array",
        tickvals=[0],
        ticktext=["30-day forward label"],
    )
    cohort_figure.update_traces(
        texttemplate="%{z:.1%}",
        hovertemplate="Signup cohort: %{y}<br>Forward label rate: %{z:.1%}<extra></extra>",
    )
    cohort_figure.update_layout(coloraxis_colorbar_title="Label rate")
    st.plotly_chart(cohort_figure, use_container_width=True)
    st.caption(cohort_payload["interpretation_note"])

# Step 9: Compare GMM persona sizes and their model-predicted label scores.
st.subheader("Behavioral persona distribution")
st.markdown(
    "Bars show how many clients receive each most-likely GMM persona label; "
    "the color shows that segment's mean calibrated score. The underlying model "
    "stores soft membership probabilities, so persona names are summaries rather "
    "than permanent customer identities."
)
if persona_frame.empty:
    st.info("No persona groups match the selected filters.")
else:
    persona_figure = px.bar(
        persona_frame.sort_values("client_count", ascending=True),
        x="client_count",
        y="segment_name",
        orientation="h",
        color="mean_calibrated_churn_probability",
        color_continuous_scale="OrRd",
        text="client_count",
        hover_data={
            "forward_inactivity_label_rate": ":.1%",
            "total_brokerage_at_risk_inr": ":,.0f",
        },
        labels={
            "client_count": "Clients",
            "segment_name": "Most-likely persona",
            "mean_calibrated_churn_probability": "Mean predicted probability",
        },
        title="Clients by most-likely behavioral persona",
    )
    persona_figure.update_traces(texttemplate="%{text:,}", textposition="outside")
    st.plotly_chart(persona_figure, use_container_width=True)

# Step 10: Show acquisition-channel distribution from the same filtered API contract.
st.subheader("Acquisition channel mix")
st.markdown(
    "This chart counts scored clients by recorded acquisition channel after applying "
    "the selected filters. It describes portfolio composition; it does not compare "
    "marketing-channel effectiveness or causal retention impact."
)
if channel_frame.empty:
    st.info("No acquisition channels match the selected filters.")
else:
    channel_figure = px.treemap(
        channel_frame,
        path=["segment_name"],
        values="client_count",
        color="forward_inactivity_label_rate",
        color_continuous_scale="RdYlGn_r",
        hover_data={
            "mean_calibrated_churn_probability": ":.1%",
            "total_brokerage_at_risk_inr": ":,.0f",
        },
        labels={
            "segment_name": "Acquisition channel",
            "client_count": "Clients",
            "forward_inactivity_label_rate": "Forward label rate",
        },
        title="Scored-client mix by acquisition channel",
    )
    st.plotly_chart(channel_figure, use_container_width=True)

# Step 11: Let the reader inspect the exact cohort values behind the heatmap.
with st.expander("Inspect cohort values and denominators"):
    if cohort_frame.empty:
        st.write("No cohort rows are available under these filters.")
    else:
        display_columns = [
            "signup_cohort",
            "client_count",
            "forward_inactivity_label_count",
            "forward_inactivity_label_rate",
            "retention_proxy_rate",
        ]
        st.dataframe(
            cohort_frame[display_columns].style.format(
                {
                    "forward_inactivity_label_rate": "{:.1%}",
                    "retention_proxy_rate": "{:.1%}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

st.caption(
    f"Data source: {API_BASE_URL} ? Available persona groups: "
    f"{len(filter_payload['personas'])} ? Available acquisition channels: "
    f"{len(filter_payload['acquisition_channels'])}"
)
