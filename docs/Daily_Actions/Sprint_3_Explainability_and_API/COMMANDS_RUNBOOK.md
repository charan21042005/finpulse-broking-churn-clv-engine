<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FinPulse AI - Sprint 3 Command Runbook
### Days 7-9 - Explainability, Next-Best-Action, and REST serving

<p>
  <img src="https://img.shields.io/badge/Sprint-03_Explain_%26_Serve-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 3" />
  <img src="https://img.shields.io/badge/Commands-PowerShell-5391FE?style=flat-square&logo=powershell&logoColor=white" alt="PowerShell" />
  <img src="https://img.shields.io/badge/Day_9_API-Verified-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Day 9 API verified" />
</p>

---

</div>

## How to use this runbook

Run every command from the repository root in PowerShell. Activate or call the project interpreter explicitly so a different Python installation does not silently miss FastAPI, DuckDB, or notebook dependencies. These are reproducible local development commands; generated predictions and customer-like rows in this project are synthetic.

## 1. Confirm the environment

```powershell
.venv\Scripts\python.exe --version
.venv\Scripts\python.exe -c "import duckdb, fastapi, pydantic, uvicorn; print('DuckDB', duckdb.__version__); print('FastAPI', fastapi.__version__); print('Pydantic', pydantic.__version__); print('Uvicorn', uvicorn.__version__)"
```

Expected: Python 3.10+ and the versions installed from `requirements.txt`. Day 9 was verified locally with FastAPI 0.162.5 and Pydantic 2.14.4.

## 2. Rebuild Sprint 3 data products

Run these in order when the corresponding upstream tables or artifacts are absent. Each command uses the saved synthetic warehouse and writes the outputs described in its day log.

```powershell
.venv\Scripts\python.exe -m src.ml.explain_shap
.venv\Scripts\python.exe -m src.ml.nba_engine
```

- Day 7 creates the client SHAP explanation table and its generated CSV fallback.
- Day 8 creates the deterministic recommendation table and scenario report.
- Day 9 reads these products; it does not retrain the model or rewrite the baseline recommendations.

## 3. Start and explore the API

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

While Uvicorn is running, open `http://127.0.0.1:8000/docs` for Swagger UI or use these PowerShell examples in a second terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/metrics/executive
Invoke-RestMethod "http://127.0.0.1:8000/cohorts/retention?limit=12"
Invoke-RestMethod http://127.0.0.1:8000/clients/FP000105/risk
```

The what-if route accepts JSON scenario inputs and returns the same contract each time:

```powershell
$scenario = @{
    campaign_budget_inr = 250
    relative_uplift_multiplier = 0.75
    top_client_count = 5
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri http://127.0.0.1:8000/simulate/nba `
    -Method Post `
    -ContentType "application/json" `
    -Body $scenario
```

A 404 means that client ID is absent from the scored table. A 422 means the request did not satisfy the Pydantic input contract. A 503 means required analytics data is unavailable. Optional SHAP data can fall back to the Day 7 CSV cache.

## 4. Verify Day 9 contracts and latency

```powershell
.venv\Scripts\python.exe -m pytest tests\test_api.py -q
.venv\Scripts\python.exe -m compileall -q src\api tests\test_api.py
```

The last recorded API run passed all 7 tests. Its notebook measured 100 warmed risk lookups against 15,000 clients: p50 7.51 ms, p95 8.57 ms, p99 9.19 ms. The cold first read took about 1.16 seconds and was kept outside the warmed percentile. This uses in-process TestClient and is not a production network SLA. See [`day09_api_latency_report.json`](../../../models/artifacts/day09_api_latency_report.json).

## 5. Re-execute the Day 9 notebook

The `finpulse-ml` kernel must use the project virtual environment. If Jupyter does not see it, install the kernel into `.venv` and point Jupyter at that local kernels directory:

```powershell
.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name finpulse-ml --display-name "FinPulse ML"
$env:JUPYTER_PATH = (Resolve-Path .venv).Path + "\share\jupyter"
$env:PYTHONPATH = "."
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\08_fastapi_api_contracts.ipynb --ExecutePreprocessor.kernel_name=finpulse-ml --ExecutePreprocessor.timeout=300
```

The executed notebook has 21 numbered code cells and 15 visuals. It records response examples and aggregate latency but does not save client response payloads into the report.

## 6. Day 7-9 quick reference

| Day | Main command | Primary output |
| :---: | :--- | :--- |
| 7 | `python -m src.ml.explain_shap` | SHAP explanation table, CSV fallback, and report |
| 8 | `python -m src.ml.nba_engine` | Baseline client recommendations and policy report |
| 9 | `python -m uvicorn src.api.main:app` | Local typed REST service and Swagger UI |
| 9 | `python -m pytest tests\test_api.py -q` | Contract, fallback, failure, and latency checks |

Use the explicit `.venv\Scripts\python.exe` prefix from PowerShell when working in this repository.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
