<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🖥️ Sprint 4 · Dashboard, Validation & Delivery
### Days 10–12 · Build the decision interface and prepare a reproducible project demo

<p>
  <img src="https://img.shields.io/badge/Sprint-4_of_4-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 4" />
  <img src="https://img.shields.io/badge/Days-10_to_12-7C3AED?style=flat-square" alt="Days 10 to 12" />
  <img src="https://img.shields.io/badge/UI-Streamlit_%2B_Plotly-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit and Plotly" />
  <img src="https://img.shields.io/badge/Day_10-Executive_View_Built-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Day 10 executive view built" />
</p>

---

</div>

## 🎯 Sprint Objective

Deliver two coherent stakeholder workflows, validate the application contracts, and document how to run and explain the project end to end.

## 🗺️ Day Index

| Day | Build focus | Planned evidence |
| :---: | :--- | :--- |
| **10** | Executive retention view | Six live KPI values, server-side filters, cohort heatmap, persona/channel charts; 12 notebook visuals |
| **11** | RM client risk inspector | Client search, churn/CLV details, SHAP waterfall, and offer simulation |
| **12** | Quality checks and reproducible delivery | SQL/API/model checks, project run instructions, and interview walkthrough |

## 🧠 Concepts to Cover

- Design dashboard charts around a business decision and a clear question.
- Define cohort denominators, time windows, monetary units, and empty states.
- Connect UI state to API requests without duplicating business calculations.
- Validate behavior and data contracts end to end.
- Communicate the project’s evidence, limits, and next steps accurately.

## 🧰 Expected Artifacts

- `src/ui/app.py` and Day 10 `src/ui/pages/1_Executive_Retention.py` (Day 11 inspector remains planned)
- [`Day_10_Action_Log.md`](./Day_10_Action_Log.md) and [`notebooks/09_executive_retention_dashboard.ipynb`](../../../notebooks/09_executive_retention_dashboard.ipynb)
- `tests/` SQL, leakage, model, explanation, and API checks
- Local run/deployment instructions and screenshots or demo assets when available
- `Day_10_Action_Log.md` through `Day_12_Action_Log.md`
- `COMMANDS_RUNBOOK.md` with clean setup, launch, and verification commands

## ✅ Sprint Gate

Day 10 executive view is implemented and verified through Streamlit AppTest and eight passing API/UI tests. Day 11 client inspection and Day 12 delivery checks remain future sprint work.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
