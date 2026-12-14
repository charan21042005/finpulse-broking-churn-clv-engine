<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🖥️ Sprint 4 · Dashboard, Validation & Delivery
### Days 10–12 · Build the decision interface and prepare a reproducible project demo

<p>
  <img src="https://img.shields.io/badge/Sprint-4_of_4-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 4" />
  <img src="https://img.shields.io/badge/Days-10_to_12-7C3AED?style=flat-square" alt="Days 10 to 12" />
  <img src="https://img.shields.io/badge/UI-Streamlit_%2B_Plotly-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit and Plotly" />
  <img src="https://img.shields.io/badge/Day_10_12-Delivery_Complete-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Days 10 to 12 delivery complete" />
</p>

---

</div>

## 🎯 Sprint Objective

Deliver two coherent stakeholder workflows, validate the application contracts, and document how to run and explain the project end to end.

## 🗺️ Day Index

| Day | Build focus | Planned evidence |
| :---: | :--- | :--- |
| **10** | Executive retention view | Six live KPI values, server-side filters, cohort heatmap, persona/channel charts; 12 notebook visuals |
| **11** | RM client risk inspector | Bounded client search, churn/CLV details, exact SHAP waterfall, and offer sensitivity simulation |
| **12** | Quality checks and reproducible delivery | SQL/API/model checks, Docker Compose demo, GitHub Actions build/smoke workflow, notebook visuals, and interview walkthrough |

## 🧠 Concepts to Cover

- Design dashboard charts around a business decision and a clear question.
- Define cohort denominators, time windows, monetary units, and empty states.
- Connect UI state to API requests without duplicating business calculations.
- Validate behavior and data contracts end to end.
- Communicate the project’s evidence, limits, and next steps accurately.

## 🧰 Expected Artifacts

- `src/ui/app.py`, `src/ui/pages/1_Executive_Retention.py`, and `src/ui/pages/2_Client_Risk_Inspector.py`
- [`Day_10_Action_Log.md`](./Day_10_Action_Log.md), [`Day_11_Action_Log.md`](./Day_11_Action_Log.md), [`Day_12_Action_Log.md`](./Day_12_Action_Log.md), and the Sprint 4 notebooks
- [`Day_12_Action_Log.md`](./Day_12_Action_Log.md) with beginner-oriented testing, packaging, and interview explanations
- [`notebooks/11_delivery_quality_and_interview.ipynb`](../../../notebooks/11_delivery_quality_and_interview.ipynb) with 32 annotated code cells, 18 visualizations, and plain-language chart interpretations
- `tests/` SQL integrity, point-in-time leakage, model report, demo bootstrap, and API checks
- `compose.yaml`, `Dockerfile`, and `.github/workflows/day12-quality.yml` for the reproducible demo and CI smoke run
- [`assets/finpulse_day12_walkthrough.gif`](../../../assets/finpulse_day12_walkthrough.gif) and [`scripts/build_day12_walkthrough.py`](../../../scripts/build_day12_walkthrough.py) for the animated project overview
- Root README commands for local tests and one-command Compose startup

## ✅ Sprint Gate

Days 10 and 11 provide portfolio and single-client workflows. Day 11 adds exact feature-level SHAP data, a raw-margin waterfall, persona memberships, and API-backed offer scenarios. Day 12 adds local quality checks, a clean-clone demo fixture, Compose packaging, and a GitHub Actions build-and-smoke workflow. The currently recorded churn ranking benchmark remains below its roadmap targets; the report and notebook show those measured values without relabeling them as passed.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
