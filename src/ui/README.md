<div align="center">

<p align="center"><img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 📊 FinPulse AI Executive & RM Portal

<p>
  <img src="https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Charts-Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Workflows-Executive_%2B_RM-0891B2?style=flat-square" alt="Executive and RM workflows" />
</p>

---

</div>

## 📌 Purpose

The UI will provide two decision-focused workflows: portfolio-level retention monitoring and client-level RM prioritization. The app is planned; this folder currently holds the page structure only.

## 🗂️ Views

| View | Audience | Planned content |
| :--- | :--- | :--- |
| Executive Retention | Business leadership | Cohort heatmap, active clients, churn outlook, brokerage at risk, personas |
| Client Risk Inspector | Relationship Managers | Client lookup, risk tier, CLV, SHAP waterfall, NBA, offer simulation |

## 🎨 Visualization Guidelines

- Label values, units, time windows, and cohort definitions.
- Use a heatmap for cohort retention and a waterfall for per-client SHAP values.
- Keep risk probability and rupee value distinct and interpretable.
- Source all operational values through the API; avoid hard-coded demo metrics.

See [`pages/README.md`](./pages/README.md) for the page-level guide.

---

<div align="center"><img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
