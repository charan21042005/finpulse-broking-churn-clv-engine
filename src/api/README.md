<div align="center">

<p align="center"><img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FinPulse AI REST API

<p>
  <img src="https://img.shields.io/badge/Framework-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Contracts-Pydantic_v2-E92063?style=flat-square&logo=pydantic&logoColor=white" alt="Pydantic v2" />
  <img src="https://img.shields.io/badge/Day_9-Implemented-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Day 9 implemented" />
  <img src="https://img.shields.io/badge/Warm_p95-8.57ms-2563EB?style=flat-square&logo=speedtest&logoColor=white" alt="Measured local warmed p95" />
</p>

---

</div>

## Purpose

This package serves the existing synthetic DuckDB score, explanation, and recommendation tables through typed HTTP responses. It is a small read-only analytics service plus a non-persistent scenario simulator.

## Routes

| Method | Route | Purpose |
| :---: | :--- | :--- |
| `GET` | `/health` | Process and required/optional artifact readiness |
| `GET` | `/metrics/executive` | Portfolio counts, current-month active traders, portfolio-value/AUM proxy, label rate, and scenario values |
| `GET` | `/cohorts/retention` | Signup-month cohort counts/rates; optional acquisition-channel and persona filters |
| `GET` | `/segments/distribution` | Persona or acquisition-channel aggregates and filter choices |
| `GET` | `/clients/{client_id}/risk` | Client churn score, CLV, persona, SHAP drivers, and saved action |
| `POST` | `/simulate/nba` | Reallocate scenario recommendations under a caller budget |

## Contracts and data behavior

`schemas.py` defines Pydantic v2 request and response models. Unknown response fields are rejected, numeric inputs have bounds, and FastAPI publishes the contract at `/openapi.json` and Swagger UI at `/docs`. `repository.py` loads a read-only DuckDB snapshot once per process and keeps indexed records in memory. SHAP is optional: a cached CSV is used when its DuckDB table is unavailable; when neither source exists, the client response remains available with no driver rows. Missing required score data produces degraded readiness and a service-unavailable response. Unknown client IDs return a structured 404.

Day 10 adds `active_trader_count` from current-month trade counts and `total_aum_inr` from the sum of synthetic `portfolio_current_value_inr` snapshots. Cohort queries can filter on `acquisition_channel` and `persona`; `/segments/distribution` supports persona/channel grouping and the same filters.

The scenario endpoint copies saved recommendations and recalculates offer economics for the supplied budget and uplift multiplier. It does not persist the what-if output. The assumed uplift is a scenario input, not a causal estimate learned by an uplift model.

## Run locally

From the repository root with the project environment activated:

```powershell
python -m uvicorn src.api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the generated Swagger UI. The default database location follows `WAREHOUSE_PATH` from `src/config.py`.

## Verify

```powershell
python -m pytest tests/test_api.py tests/test_ui.py -q
```

The Day 9 local TestClient measurement warmed the repository, then sent 100 risk lookups against a 15,000-client snapshot: p50 7.51 ms, p95 8.57 ms, p99 9.19 ms. This is process-local test evidence, not a production-network SLA. See [the Day 9 action log](../../docs/Daily_Actions/Sprint_3_Explainability_and_API/Day_09_Action_Log.md) and [latency report](../../models/artifacts/day09_api_latency_report.json).

---

<div align="center"><img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
