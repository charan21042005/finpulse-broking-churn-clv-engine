<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🔎 Sprint 3 · Explainability, Decisions & API
### Days 07–09 · Make client risk understandable, actionable, and serviceable

<p>
  <img src="https://img.shields.io/badge/Sprint-3_of_4-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 3" />
  <img src="https://img.shields.io/badge/Days-07_to_09-7C3AED?style=flat-square" alt="Days 7 to 9" />
  <img src="https://img.shields.io/badge/Serving-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Day_7-SHAP_Complete-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Day 7 SHAP complete" />
  <img src="https://img.shields.io/badge/Day_8-NBA_Complete-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Day 8 NBA complete" />
  <img src="https://img.shields.io/badge/Day_9-API_Complete-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Day 9 API complete" />
</p>

---

</div>

## 🎯 Sprint Objective

Explain each prediction with client-level SHAP drivers, map the evidence to a deterministic Next-Best-Action (NBA), and expose typed risk and analytics responses through FastAPI.

## 🗺️ Day Index

| Day | Build focus | Planned evidence |
| :---: | :--- | :--- |
| **07** | SHAP TreeExplainer and plain-language driver translation | 15,000 client explanations; max additivity error 1.19e-6 |
| **08** | Deterministic NBA and offer value | 15,000 decisions, ₹500 scenario cap, cost/net-value checks, and sensitivity notebook |
| **09** | FastAPI and Pydantic response contracts | Five routes, typed contracts, 7 passing checks, 15 chart outputs, and 8.57 ms warm p95 |

## 🧠 Concepts to Cover

- Local SHAP attribution versus global feature importance.
- Positive risk contributions versus protective contributions.
- Deterministic policy rules, guardrails, offer cost, and expected net value.
- Typed request/response schemas, error handling, and service boundaries.
- Latency measurement and graceful behavior when artifacts or clients are unavailable.

## 🧰 Expected Artifacts

- `notebooks/06_shap_explainability_and_nba.ipynb`
- `notebooks/07_nba_policy_and_roi.ipynb` with 15 rendered charts and 20 numbered code cells
- `src/ml/explain_shap.py` and `models/artifacts/day07_shap_report.json`
- `src/ml/nba_engine.py` and `models/artifacts/day08_nba_report.json`
- [`Day 7 action log`](./Day_07_Action_Log.md) with beginner-first SHAP theory and code walkthrough
- [`Day 8 action log`](./Day_08_Action_Log.md) with policy, uplift, CLV, ROI, and budget concepts from basics
- [`Day 9 action log`](./Day_09_Action_Log.md) with beginner-first HTTP, API, schema, cache, simulation, latency, and code explanations
- [`notebooks/08_fastapi_api_contracts.ipynb`](../../../notebooks/08_fastapi_api_contracts.ipynb), executed with 15 visual outputs
- `src/api/schemas.py`, `src/api/repository.py`, and `src/api/main.py`
- SHAP/NBA reusable backend helpers where needed
- `Day_07_Action_Log.md` through `Day_09_Action_Log.md`
- [`COMMANDS_RUNBOOK.md`](./COMMANDS_RUNBOOK.md) with reproducible upstream and API commands

## ✅ Sprint Gate

Sprint 3 is implemented. The Day 9 TestClient suite passed 7 checks; the 15,000-client local snapshot measured 8.57 ms warmed p95 across 100 requests against the 150 ms target. TestClient timing is in-process and is not a production network SLA.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
