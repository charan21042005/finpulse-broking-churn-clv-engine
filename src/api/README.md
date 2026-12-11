<div align="center">

<p align="center"><img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🚀 FinPulse AI REST API

<p>
  <img src="https://img.shields.io/badge/Framework-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Contracts-Pydantic_v2-E92063?style=flat-square&logo=pydantic&logoColor=white" alt="Pydantic v2" />
  <img src="https://img.shields.io/badge/Latency_Target-%3C150ms-2563EB?style=flat-square&logo=speedtest&logoColor=white" alt="Latency target" />
</p>

---

</div>

## 📌 Purpose

The API will expose stable, typed analytics and client risk responses so dashboards can consume the same scoring behavior. The FastAPI service is a planned build stage; endpoint modules are not implemented yet.

## 🔌 Planned Endpoints

| Method | Route | Purpose |
| :---: | :--- | :--- |
| `GET` | `/health` | Service and warehouse readiness |
| `GET` | `/metrics/executive` | Retention, segment, and brokerage-at-risk KPIs |
| `GET` | `/cohorts/retention` | Acquisition cohort retention matrix |
| `GET` | `/clients/{client_id}/risk` | Churn, CLV, persona, SHAP drivers, and action |
| `POST` | `/simulate/nba` | Offer cost and expected value scenario |

## 🧱 Contracts & Runtime

Define request and response models in `schemas.py`. Load model artifacts once at application startup, validate client identifiers, and return a clear not-found response for unknown clients. The specification's single-client response latency target is under 150 ms.

---

<div align="center"><img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
