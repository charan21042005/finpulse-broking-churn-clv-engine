"""Launch the FinPulse executive and relationship-manager portal."""

# Step 1: Import Streamlit so this file is the application entry point.
import streamlit as st

# Step 2: Set the shared page shell before any content is rendered.
st.set_page_config(
    page_title="FinPulse AI | Broking Retention Portal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Step 3: Explain the purpose of the multipage portal on its landing page.
st.title("FinPulse AI | Broking Retention Portal")
st.caption("A synthetic-data learning project for explainable churn analytics and retention workflows.")
st.markdown(
    "Use the page selector in the sidebar for portfolio analytics or a client-level "
    "risk review. Every operational metric and chart is loaded from the local FastAPI service."
)
st.info(
    "Start the API first with `python -m uvicorn src.api.main:app --reload`, "
    "then launch this portal with `python -m streamlit run src/ui/app.py`."
)
