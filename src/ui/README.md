<div align="center">

<p align="center"><img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FinPulse AI Executive & RM Portal

<p>
  <img src="https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Charts-Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Data_Source-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI data source" />
  <img src="https://img.shields.io/badge/Days_10_11-Two_Views_Built-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Days 10 and 11 views built" />
</p>

---

</div>

## Purpose

This Streamlit portal presents API-backed portfolio analytics and the client-level RM inspector. It requests data from the FastAPI service; it does not access DuckDB or recreate model calculations.

## Views

| View | Status | Main content |
| :--- | :--- | :--- |
| [Executive Retention](./pages/1_Executive_Retention.py) | Day 10 built | Live KPI cards, acquisition/persona filters, signup-cohort heatmap, persona distribution, acquisition-channel treemap |
| [Client Risk Inspector](./pages/2_Client_Risk_Inspector.py) | Day 11 built | Bounded client search, calibrated churn/CLV details, local SHAP waterfall, GMM memberships, NBA action, and what-if simulation |

## Run locally

From the repository root, start FastAPI in one terminal and Streamlit in another:

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
.venv\Scripts\python.exe -m streamlit run src\ui\app.py
```

Set `FINPULSE_API_URL` before launch when the API uses a different local address. The project uses synthetic data. The displayed portfolio-value field is labeled an AUM proxy, and the cohort figure documents its one-window outcome definition.

See [`pages/README.md`](./pages/README.md), the [Day 10 action log](../../docs/Daily_Actions/Sprint_4_Dashboard_and_Delivery/Day_10_Action_Log.md), and the [Day 11 action log](../../docs/Daily_Actions/Sprint_4_Dashboard_and_Delivery/Day_11_Action_Log.md).

---

<div align="center"><img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
