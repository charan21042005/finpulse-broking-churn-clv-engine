<div align="center">

<p align="center"><img src="../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FinPulse AI Validation Suite

<p>
  <img src="https://img.shields.io/badge/Runner-Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest" />
  <img src="https://img.shields.io/badge/Focus-SQL_%2B_ML_%2B_API-7C3AED?style=for-the-badge" alt="SQL ML API" />
  <img src="https://img.shields.io/badge/Day_9_API-7_passed-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Day 9 API checks passed" />
  <img src="https://img.shields.io/badge/Day_12-Suite_15_Passing-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Day 12 suite passed" />
</p>

---

</div>

## Purpose

This folder holds database, leakage, model-report, API, UI, and Compose-fixture checks. Tests use temporary DuckDB files where possible and skip the optional full-warehouse latency check when the generated local warehouse is absent.

## API and Day 10 UI coverage

| Area | What is verified |
| :--- | :--- |
| Readiness and metrics | Health state, executive aggregates, and cohort response contract |
| Client risk | Known client fields, unknown-client 404, and absent individual explanation behavior |
| SHAP fallback | Cached CSV explanations are used if the DuckDB explanation table is absent |
| NBA simulation | Valid scenario response, zero-budget behavior, and invalid-bound rejection |
| Failure mode | Missing score warehouse returns degraded readiness and a useful 503 |
| OpenAPI | Schema document and Swagger UI routes are available |
| Performance | Warmed risk lookup p95 stays below 150 ms on the local 15,000-client snapshot |
| Day 11 SHAP | Exact contribution rows are returned and base plus contributions reconstruct the model margin |
| Day 11 client search | Bounded client search returns matches and clean empty results |
| Day 11 scenario | Selected-client status and scenario controls are returned by the budget simulation route |
| Day 11 UI | Metrics and charts render, and selected-client controls reach the API |
| Database integrity | Primary/foreign keys and domain checks reject invalid fixture rows |
| Leakage guards | Versioned SQL explicitly bounds trade, support, and holding events at T0 |
| Model metric and gates | Average precision is checked on a known example; recorded target booleans match measured AP/lift |
| Compose bootstrap fixture | A fresh demo DB serves client search/risk and preserves its rows on restart |
| Continuous integration | GitHub Actions runs pytest and a Compose build/service health smoke check |

## Run the API checks

From the repository root:

```powershell
python -m pytest -v
```

The Day 12 local suite passed 15 tests. The warmed-latency test deliberately exercises the local warehouse and is skipped when that generated dataset is missing; all other tests use self-contained fixtures or versioned quality reports.

Keep performance numbers associated with the stated environment. TestClient runs in-process and does not include production networking, TLS, load balancing, or concurrent-user effects.

---

<div align="center"><img src="../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
