<div align="center">

<p align="center"><img src="../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FinPulse AI Validation Suite

<p>
  <img src="https://img.shields.io/badge/Runner-Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest" />
  <img src="https://img.shields.io/badge/Focus-SQL_%2B_ML_%2B_API-7C3AED?style=for-the-badge" alt="SQL ML API" />
  <img src="https://img.shields.io/badge/Day_9_API-7_passed-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Day 9 API checks passed" />
  <img src="https://img.shields.io/badge/Day_10_UI-1_smoke_check-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Day 10 UI smoke check" />
</p>

---

</div>

## Purpose

This folder holds automated checks for data contracts and service behavior. The API checks verify behavior with a tiny temporary DuckDB fixture, then check the real local warehouse for the latency gate. The Day 10 Streamlit AppTest uses API-shaped fixtures to verify visible components and server-side query propagation.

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

## Run the API checks

From the repository root:

```powershell
python -m pytest tests/test_api.py tests/test_ui.py -q
```

For the full suite, run `python -m pytest -q`. A local Day 10 run of the API and UI files passed 8 tests. The latency test deliberately exercises the local warehouse; tests that only use the temporary fixture do not depend on the full generated dataset.

Keep performance numbers associated with the stated environment. TestClient runs in-process and does not include production networking, TLS, load balancing, or concurrent-user effects.

---

<div align="center"><img src="../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
