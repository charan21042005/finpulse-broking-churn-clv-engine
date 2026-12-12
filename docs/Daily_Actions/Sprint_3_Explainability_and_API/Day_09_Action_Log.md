<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FINPULSE AI · DAY 09
## FastAPI REST Backend & Pydantic v2 Contracts
### From a local DuckDB row to an explainable HTTP response

<p align="center">
  <img src="https://img.shields.io/badge/Sprint-03_Explain_%26_Serve-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 3" />
  <img src="https://img.shields.io/badge/Day-09_of_12-0891B2?style=flat-square&logo=googlecalendar&logoColor=white" alt="Day 9" />
  <img src="https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI API" />
  <img src="https://img.shields.io/badge/Contracts-Pydantic_v2-E92063?style=flat-square&logo=pydantic&logoColor=white" alt="Pydantic v2 contracts" />
  <img src="https://img.shields.io/badge/Latency-p95_under_150ms-2563EB?style=flat-square&logo=speedtest&logoColor=white" alt="Warmed p95 latency target" />
  <img src="https://img.shields.io/badge/Verification-TestClient_PASS-16A34A?style=flat-square&logo=pytest&logoColor=white" alt="TestClient verification" />
</p>

---

</div>

## Table of Contents

1. [Day 9 at a glance](#1-day-9-at-a-glance)
2. [Why an API belongs in this data science project](#2-why-an-api-belongs-in-this-data-science-project)
3. [HTTP and REST from absolute basics](#3-http-and-rest-from-absolute-basics)
4. [FastAPI, ASGI, Uvicorn, and the request lifecycle](#4-fastapi-asgi-uvicorn-and-the-request-lifecycle)
5. [Pydantic v2 contracts and OpenAPI](#5-pydantic-v2-contracts-and-openapi)
6. [The data products served by FinPulse](#6-the-data-products-served-by-finpulse)
7. [API endpoint-by-endpoint contract](#7-api-endpoint-by-endpoint-contract)
8. [One client response traced from warehouse to JSON](#8-one-client-response-traced-from-warehouse-to-json)
9. [SHAP cache fallback and graceful degradation](#9-shap-cache-fallback-and-graceful-degradation)
10. [What-if NBA simulation and its mathematics](#10-what-if-nba-simulation-and-its-mathematics)
11. [Latency engineering and response-time measurement](#11-latency-engineering-and-response-time-measurement)
12. [Technology stack and repository walkthrough](#12-technology-stack-and-repository-walkthrough)
13. [TestClient verification](#13-testclient-verification)
14. [Notebook visualizations](#14-notebook-visualizations)
15. [Measured Day 9 results](#15-measured-day-9-results)
16. [Run the API and call it by hand](#16-run-the-api-and-call-it-by-hand)
17. [Troubleshooting](#17-troubleshooting)
18. [Safety, privacy, and production boundaries](#18-safety-privacy-and-production-boundaries)
19. [Spaced recall and interview practice](#19-spaced-recall-and-interview-practice)
20. [Day 10 handoff](#20-day-10-handoff)

---

## 1. Day 9 at a glance

| Roadmap card | Implementation and evidence |
| :--- | :--- |
| Objective | Serve cohort analytics, client risk + local SHAP, and budget-controlled NBA scenarios through a typed REST API. |
| Core files | src/api/main.py, src/api/schemas.py, src/api/repository.py, and tests/test_api.py. |
| Readiness | GET /health describes whether scores, SHAP, and policy artifacts are available. |
| Analytics | Executive portfolio summary and signup-month forward-label cohorts. |
| Client risk | Probability, brokerage CLV, brokerage-at-risk, soft persona membership, local SHAP, and saved NBA action. |
| Simulation | POST /simulate/nba applies a selected budget and uplift multiplier to a copy of saved proposals; it does not update DuckDB. |
| Validation | Pydantic v2 bounds request values and validates responses; unknown clients return a structured 404. |
| Latency | TestClient warms the repository snapshot, then measures repeated risk lookups against the <150 ms roadmap target. |
| Notebook | 08_fastapi_api_contracts.ipynb uses numbered comments and 15 visualizations. |
| Outcome | Documented API with generated Swagger UI, SHAP cache fallback, typed contracts, and measured local request timing. |

### Files created or updated

| File | Why it exists |
| :--- | :--- |
| [src/api/main.py](../../../src/api/main.py) | FastAPI app factory and five requested HTTP routes. |
| [src/api/schemas.py](../../../src/api/schemas.py) | Pydantic v2 request, success, and error response contracts. |
| [src/api/repository.py](../../../src/api/repository.py) | Read-only DuckDB snapshot, cohort summaries, client indexes, and CSV explanation fallback. |
| [tests/test_api.py](../../../tests/test_api.py) | TestClient contract, fallback, error, simulation, OpenAPI, and latency checks. |
| [notebooks/08_fastapi_api_contracts.ipynb](../../../notebooks/08_fastapi_api_contracts.ipynb) | Executed API walkthrough with responses, charts, and timing output. |
| [models/artifacts/day09_api_latency_report.json](../../../models/artifacts/day09_api_latency_report.json) | Aggregate timing evidence; no client response payload is saved. |
| [src/api/README.md](../../../src/api/README.md) | API route map, local run commands, and response semantics. |
| [tests/README.md](../../../tests/README.md) | Test scope, prerequisites, and verified Day 9 command. |

---

## 2. Why an API belongs in this data science project

Until Day 8, this project mostly ran as scripts and notebooks. Those workflows create tables, train a model, calculate scores, and save artifacts. A notebook is excellent for exploration, but a dashboard should not need to import a training notebook or understand a DuckDB schema that might change.

An Application Programming Interface (API) gives another program a stable set of operations. The dashboard can ask for executive metrics, a signup cohort summary, one client's risk payload, or a what-if scenario. The API translates internal data into a smaller outward-facing JSON contract.

~~~mermaid
flowchart LR
    A[Day 6 client_scores] --> R[Read-only repository]
    B[Day 7 client_shap_explanations] --> R
    C[Day 8 client_nba_recommendations] --> R
    R --> M[In-process client ID maps]
    M --> F[FastAPI route]
    F --> P[Pydantic response validation]
    P --> J[JSON over HTTP]
    J --> U[Day 10 dashboard]
    D[Dashboard or API client] --> F
~~~

The API does not replace the classifier, calibration, SHAP, or NBA policy. It serves prepared results from those stages. Training stays separate from requests, and the same output can power the notebook, API, and dashboard.

### Prediction, explanation, decision, and delivery

| Layer | Project question | Day |
| :--- | :--- | :---: |
| Prediction | How likely is the defined forward no-trade label? | 4–5 |
| Value | What discounted brokerage run-rate scenario is associated with the client? | 5 |
| Persona | Which behavioral mixture component best describes observed activity? | 6 |
| Explanation | Which model inputs moved this tree score up or down? | 7 |
| Policy | Which configured review action passes rule, value, and budget gates? | 8 |
| Delivery | How can another program request the result through a stable JSON shape? | 9 |

Keeping these layers separate avoids presenting a churn probability as both a causal explanation and a promise that an intervention will work.

---

## 3. HTTP and REST from absolute basics

### 3.1 What does a request contain?

HTTP is a request-and-response protocol. A caller sends a method, path, optional query parameters, headers, and sometimes a JSON body. The server chooses a route, does work, and returns a status code and usually a JSON body.

~~~http
GET /clients/FP000105/risk HTTP/1.1
Accept: application/json
~~~

The client ID is in the path, so no request body is required. The scenario endpoint receives settings in a JSON body:

~~~http
POST /simulate/nba HTTP/1.1
Content-Type: application/json

{
  "campaign_budget_inr": 500,
  "relative_uplift_multiplier": 1.0,
  "top_client_count": 10
}
~~~

### 3.2 The HTTP methods used here

| Method | Plain meaning | FinPulse use |
| :---: | :--- | :--- |
| GET | Read a resource; it should not change stored state. | Health, metrics, cohorts, and client risk. |
| POST | Submit a structured request that may perform work. | Run an NBA what-if scenario. |

The simulator uses POST because several related settings define its request. POST does not automatically mean a database write; this simulator does not write to DuckDB.

### 3.3 Path parameters, query parameters, and bodies

- client_id is a path parameter because it identifies a client resource: /clients/FP000105/risk.
- limit is a query parameter because it controls how many cohort rows to return: /cohorts/retention?limit=24.
- campaign_budget_inr and relative_uplift_multiplier are JSON body fields because together they define a scenario.

Keeping each value in the right place makes requests readable and predictable.

### 3.4 Status codes are part of the contract

| Status | What it means here | Example |
| :---: | :--- | :--- |
| 200 OK | The request succeeded. | The risk response contains the requested client. |
| 404 Not Found | The scored population has no row for that ID. | FP999999 was not scored. |
| 422 Unprocessable Content | The body or a constrained value is invalid. | Negative budget or cohort limit. |
| 503 Service Unavailable | Required local data is missing or incompatible. | client_scores table is unavailable. |

An intentional status is better than an empty object or a Python traceback sent to the caller.

### 3.5 What makes an API REST-like?

REST is an architectural style for identifying resources and interacting through a uniform interface. These routes use resource-shaped paths and HTTP semantics: the risk route addresses one client; the cohort route returns a collection of signup-month summaries. A stable resource-oriented interface is useful without implementing every concept from a REST textbook.

---

## 4. FastAPI, ASGI, Uvicorn, and the request lifecycle

### 4.1 FastAPI

FastAPI is the application framework. Route decorators connect an HTTP method and path to a Python function. Type annotations tell FastAPI how to parse parameters, validate bodies, document outputs, and serialize values.

~~~python
@app.get("/clients/{client_id}/risk", response_model=ClientRiskResponse)
def client_risk(client_id: str, snapshot: DataSnapshot = Depends(get_snapshot)):
    ...
~~~

This declaration says the path contains a client ID, the route uses a repository snapshot, and successful output must match ClientRiskResponse.

### 4.2 ASGI and Uvicorn

ASGI means Asynchronous Server Gateway Interface. It is the boundary between a Python web server and application. Uvicorn listens for network requests and calls the FastAPI app using ASGI.

1. Uvicorn listens on an address and port.
2. A browser or dashboard sends an HTTP request.
3. Uvicorn passes it to FastAPI.
4. FastAPI chooses a route and validates input.
5. The route reads cached analytics and creates a response model.
6. FastAPI serializes that model to JSON.
7. Uvicorn sends the status and response back.

FastAPI supports def and async def routes. These handlers use def because DuckDB and pandas work synchronously. FastAPI runs sync handlers in its worker pool. Declaring blocking database work async would not make it nonblocking.

### 4.3 Dependency injection

Depends(get_snapshot) is FastAPI's dependency-injection mechanism. It supplies a reusable data snapshot to each route instead of duplicating connection setup. It also gives tests a seam: the app factory can point identical route code at a temporary DuckDB fixture.

### 4.4 The app factory

create_app(database_path=...) constructs the service. The module exports app = create_app() for Uvicorn. Tests call create_app(temp_path) to use controlled data, rather than opening the real warehouse during module import.

---

## 5. Pydantic v2 contracts and OpenAPI

### 5.1 A response model is a promise about shape

The database has many feature columns. A client-facing response should expose only fields the consumer needs. Pydantic models define that smaller shape, and FastAPI validates it before returning JSON.

~~~text
ClientRiskResponse
├── client_id, signup date, cohort role, label
├── calibrated churn probability
├── brokerage CLV and brokerage-at-risk scenarios
├── PersonaScores
├── SHAPExplanation
└── Recommendation
~~~

### 5.2 Why validate requests and responses?

Request validation protects the service from values it cannot reasonably process. NBASimulationRequest requires a finite non-negative budget, caps uplift multiplier, and limits preview count. Invalid input receives 422 before scenario computation.

Response validation protects consumers from output drift. A missing or wrongly typed required field is a server programming error. Catching it at the boundary is better than letting a dashboard discover it as a rendering bug.

### 5.3 Pydantic v2 details in this repository

- BaseModel defines a structured type that can be checked and serialized.
- ConfigDict(extra="forbid") rejects unrecognized request fields.
- Field(ge=0, le=...) declares numeric bounds in the contract.
- FiniteFloat rejects NaN and infinity, which are not useful JSON business values.
- default_factory=list creates an independent list for each response.
- Literal[...] restricts states such as ok/degraded and documents allowed values.
- response_model=... asks FastAPI to validate and serialize route output against the named model.

Pydantic is not the churn model. It validates data at the API boundary; it does not predict churn or estimate offer uplift.

### 5.4 OpenAPI and Swagger UI

FastAPI builds an OpenAPI document from routes, type annotations, and Pydantic models. The JSON is served at /openapi.json. Swagger UI at /docs reads that document and offers interactive endpoint descriptions. ReDoc is available at /redoc.

Documentation and validation share one contract. When ClientRiskResponse changes, the generated API schema changes with it.

Official references: [FastAPI response models](https://fastapi.tiangolo.com/tutorial/response-model/) and [FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/).

---

## 6. The data products served by FinPulse

### 6.1 client_scores

Day 5/6 persistence puts one row per client in client_scores. Day 9 reads these fields:

| Field | Meaning in the API |
| :--- | :--- |
| client_id | Stable synthetic key for one client row. |
| signup_date | Date used to create signup-month cohorts. |
| is_churned_30d | Defined synthetic forward no-trade label. |
| calibrated_churn_probability | Day 5 calibrated probability for that label. |
| brokerage_clv_12m_inr | Discounted historical brokerage run-rate scenario. |
| brokerage_at_risk_inr | Calibrated probability multiplied by CLV scenario. |
| persona_name | Day 6 best-match human-readable mixture component. |
| persona_probability_0..3 | Soft GMM membership probabilities. |
| score_cohort_role | In-sample train/validation or held-out test role. |

### 6.2 client_shap_explanations

Day 7 persisted local explanations. The API serves readable positive/protective drivers, base and model raw margins, and additivity error when available. SHAP explains the XGBoost raw margin in log-odds before isotonic calibration. It is not a causal account of customer intent.

### 6.3 client_nba_recommendations

Day 8 saved the proposal, final action, status, reason, cost, assumed uplift, expected value, ROI ratio, and budget rank. The API labels campaign spend and net value as scenarios. It does not execute a call or update recommendations.

### 6.4 What is a cohort in this API?

A cohort is a group selected by a shared starting condition. Here that condition is signup month. The endpoint reports client count, forward-label count, label rate, its complement as a one-window retention proxy, mean calibrated score, and mean CLV scenario.

The dataset has one observation cutoff and one 30-day forward label window. It does not contain repeated monthly snapshots for every account. The response therefore describes signup cohorts, not a multi-period survival curve.

~~~text
forward inactivity rate = label count / cohort client count
one-window retention proxy = 1 - forward inactivity rate
~~~

If 20 of 100 accounts receive the synthetic inactivity label, the label rate is 20/100 = 0.20 and its complement is 0.80. This describes one window; it does not show that a campaign produced 80% retention.

---

## 7. API endpoint-by-endpoint contract

| Method | Path | Inputs | Main response | Failure behavior |
| :---: | :--- | :--- | :--- | :--- |
| GET | /health | None | Service status, readiness, tables, SHAP source. | 200 with degraded status if required data cannot load. |
| GET | /metrics/executive | None | Counts, label rate, mean score, value totals, saved action counts. | 503 if required scores are unavailable. |
| GET | /cohorts/retention?limit=24 | limit from 1 to 120. | Signup-month label summaries. | 422 for limit outside range. |
| GET | /clients/{client_id}/risk | Client ID in the path. | Risk, value, persona, SHAP, and saved NBA action. | Structured 404 when ID is absent. |
| POST | /simulate/nba | Budget, uplift multiplier, preview count. | Funded count, spend, scenario value, bounded preview. | 422 invalid values; 503 missing saved proposals. |

### 7.1 GET /health

Readiness is not simply “the Python process started.” A process can be alive while the warehouse or optional SHAP/NBA outputs are missing. The response helps an operator understand which local artifacts loaded.

~~~json
{
  "status": "ok",
  "service": "finpulse-analytics-api",
  "data_ready": true,
  "available_tables": ["client_nba_recommendations", "client_scores", "client_shap_explanations"],
  "shap_source": "duckdb_table",
  "message": "Scores, SHAP payloads, and policy decisions are ready."
}
~~~

If the score table is missing, health remains readable with degraded status and data_ready false. It is a local readiness check; production needs broader monitoring.

### 7.2 GET /metrics/executive

The route returns aggregate values prepared when the repository snapshot loads. It does not send every client row to an executive page. dataset_kind is explicitly synthetic.

Two measures should stay separate:

- forward_inactivity_label_rate is the observed rate of the synthetic target;
- mean_calibrated_churn_probability is the average of model probabilities.

They can be similar but need not match exactly. Calibration is assessed statistically; it does not force exact equality in every snapshot.

### 7.3 GET /cohorts/retention

The query limit bounds the number of signup-month rows. The response includes the observation cutoff and label window so the time meaning stays attached to the values. retention_proxy_rate is the complement of the one-window label rate.

### 7.4 GET /clients/{client_id}/risk

The main RM payload combines four ideas without merging their meanings:

1. Probability for the defined forward inactivity label.
2. Discounted brokerage scenario and probability-weighted brokerage-at-risk.
3. Soft persona memberships and the highest-probability group name.
4. Local SHAP text plus the saved NBA proposal and final status.

score_cohort_role distinguishes held-out clients from development/calibration rows. The response says SHAP is model evidence and funded status is a scenario.

### 7.5 POST /simulate/nba

~~~json
{
  "campaign_budget_inr": 250,
  "relative_uplift_multiplier": 0.75,
  "top_client_count": 5
}
~~~

The simulator returns counts and at most five funded preview rows. The preview count is capped at 50. A zero budget is valid and should fund zero rows. A negative budget is invalid and receives 422.

---

## 8. One client response traced from warehouse to JSON

This response illustrates nesting only. The notebook prints the current response for FP000105.

~~~json
{
  "client_id": "FP000105",
  "signup_date": "2025-03-11",
  "score_cohort_role": "test",
  "is_churned_30d": false,
  "calibrated_churn_probability": 0.24,
  "brokerage_clv_12m_inr": 72.50,
  "brokerage_at_risk_inr": 17.40,
  "persona": {
    "name": "F&O-Oriented Traders",
    "winning_probability": 0.71,
    "component_memberships": {
      "component_0": 0.71,
      "component_1": 0.11,
      "component_2": 0.09,
      "component_3": 0.09
    }
  },
  "shap": {
    "available": true,
    "source": "duckdb_table",
    "explained_output": "XGBoost raw margin (log-odds), before isotonic calibration",
    "positive_risk_drivers": ["..."],
    "protective_drivers": ["..."]
  },
  "next_best_action": {
    "proposed_action": "Digital Education Nudge",
    "recommended_action": "Digital Education Nudge",
    "status": "funded",
    "estimated_action_cost_inr": 0.25,
    "expected_retained_brokerage_inr": 1.74,
    "expected_net_value_inr": 1.49,
    "expected_roi": 5.96
  }
}
~~~

The example values show structure only. Actual values come from saved project tables.

### 8.1 The risk number

calibrated_churn_probability comes from Day 5. It estimates the synthetic 30-day inactivity label. It is not certainty for a particular client or confirmed account closure.

### 8.2 Brokerage-at-risk

~~~text
brokerage_at_risk = calibrated_churn_probability * discounted_12M_brokerage_CLV
~~~

If probability is 0.24 and value is INR 72.50, their product is INR 17.40. This is a planning quantity, not guaranteed lost revenue.

### 8.3 Persona membership is soft

GMM estimates a probability for each component. The response includes memberships, not only persona_name. A winning membership of 0.55 means the largest of four values is 55%; it does not prove exclusive membership.

### 8.4 SHAP values and readable drivers

Day 7 saved readable risk and protective strings. The API converts their semicolon-separated form into JSON arrays. If available, it returns raw-margin base value, model output, and additivity error. The explained_output field names the XGBoost raw margin before calibration.

### 8.5 NBA action is separate

The response includes proposed_action and recommended_action. When a proposal is budget-deferred or non-positive, the final action becomes monitor while the original proposal and reason remain auditable.

---

## 9. SHAP cache fallback and graceful degradation

### 9.1 Why fallback matters

A missing explanation row should not turn a valid probability, CLV, persona, and saved action into an HTTP failure.

~~~text
DuckDB client_shap_explanations
          |
          | table or fields unavailable
          v
Generated day07_client_shap_explanations.csv cache
          |
          | file unavailable or client has no row
          v
shap.available = false + clear message
~~~

The risk route returns 200 if the score row exists. It marks an explanation unavailable and leaves driver lists empty. A scored client is not treated as unknown because optional explanation data is missing.

### 9.2 Overall and per-client availability

/health describes the source overall: duckdb_table, csv_cache, or unavailable. A healthy table can still lack one client's row, so each client response separately reports shap.available.

### 9.3 Warehouse failure is different

The score table is required:

- /health returns 200 with degraded status and data_ready false;
- analytics routes return HTTP 503 with analytics_data_unavailable;
- the API does not invent a zero score or fabricate a client.

This distinguishes a known client with no explanation from an unavailable score store.

---

## 10. What-if NBA simulation and its mathematics

### 10.1 Why simulate rather than save another policy run?

Day 8 has a baseline scenario and persisted recommendations. A dashboard user may ask what would happen with an INR 250 cap or lower uplift assumption. Those questions should not replace the saved baseline. The API copies cached proposals into a fresh DataFrame, recalculates economics, and runs the same allocator on that copy.

### 10.2 Relative uplift multiplier

For client i, Day 8 supplies base action setting u_i. The request supplies multiplier m:

~~~text
scenario relative uplift_i = min(1, max(0, u_i * m))
absolute probability reduction_i = calibrated_probability_i * scenario_relative_uplift_i
expected retained brokerage_i = absolute probability reduction_i * CLV_12M_i
scenario net value_i = expected retained brokerage_i - estimated action cost_i
~~~

The cap at 1.0 prevents this simple model from claiming more than a 100% relative reduction. Uplift remains an assumption; it is not inferred from the client row or learned by an uplift model.

### 10.3 Budget allocation

The saved proposals are re-ranked by the Day 8 allocator. Positive-net candidates sort by expected net per rupee, then net value, then client ID as a stable tie-break. Each action is indivisible and accepted only when its full cost fits the remaining budget.

The response returns funded, deferred, and non-positive counts, simulated spend, remaining budget, and scenario values for funded rows.

### 10.4 Why the simulator does not write to DuckDB

What-if exploration should not overwrite the baseline used by other views. The route creates a new DataFrame from the cached snapshot and passes it to the allocator. It does not issue CREATE OR REPLACE TABLE, write a CSV, or alter the Day 8 report.

### 10.5 Floating-point tolerance at break-even

Binary floating-point arithmetic can represent 0.20 * 0.20 * 50.00 as 2.0000000000000004. Subtracting a cost of 2.00 can leave a tiny positive remainder even though inputs are mathematically break-even. The Day 8 allocator uses a 1e-9 INR tolerance: net value must exceed it to compete; values at or below it count as non-positive.

This tolerance is tiny beside rupee-scale costs and prevents a rounding artifact from turning a break-even proposal into a funded action.

### 10.6 A small hand calculation

Suppose a client has a calibrated forward-inactivity probability of 0.30, a discounted 12-month brokerage CLV scenario of INR 100, an assumed relative uplift of 0.20, and an action cost of INR 1.

1. The assumed absolute probability reduction is `0.30 * 0.20 = 0.06`, or six percentage points.
2. The scenario brokerage expected to be retained is `0.06 * INR 100 = INR 6`.
3. The scenario net value is `INR 6 - INR 1 = INR 5`.
4. The action is a candidate only if that net is greater than the small numerical tolerance.
5. If the campaign budget is limited, the allocator compares candidates by net value per rupee and funds whole actions while each full cost fits.

This arithmetic is useful for checking code by hand. It is not an estimate of the true treatment effect because the 20% uplift is a policy assumption, not a randomized-experiment result. A real uplift model would need treatment assignment, outcomes for treated and control clients, and an evaluation design that accounts for how the offer was assigned.

---

## 11. Latency engineering and response-time measurement

### 11.1 The 150 ms objective

The roadmap sets <150 ms for /clients/{client_id}/risk. Request time is measured from sending the request until its response is received and parsed. The notebook reports warmed p95 over 100 repeated requests. p95 means 95% of measured durations were at or below that value.

### 11.2 Avoiding one warehouse scan per request

A simple but slow implementation would open DuckDB and search 15,000 rows for every lookup. The repository instead:

1. opens DuckDB read-only on the first request;
2. selects only API columns;
3. builds Python dictionaries indexed by client_id;
4. calculates executive and cohort summaries once;
5. caches DataSnapshot with lru_cache.

The warm lookup uses a dictionary instead of scanning every client. The cache uses memory and becomes stale if tables change while a worker is running. This project assumes prepared batch outputs; a live service needs a refresh strategy.

For a direct indexed lookup, the expected search work is approximately constant with client count (`O(1)` average dictionary lookup), after the one-time `O(n)` read and map construction for `n` clients. A repeated full-table scan would do work proportional to the number of rows for each request (`O(n)`). This simplified complexity comparison does not include JSON serialization, Python object size, operating-system scheduling, or network delay. The measured endpoint includes route validation and response serialization inside TestClient, but it does not include a production network.

### 11.3 Cold load versus warm lookup

The first request loads the snapshot and is expected to be slower. The notebook reports it separately. The p95 objective is measured after warm-up because repeated lookups use the process-local cache.

This is local TestClient timing. It excludes network latency, TLS, proxies, concurrent users, remote databases, container startup, and contention. It verifies the local handler lookup path, not production capacity.

### 11.4 Why p95 instead of only average?

An average can hide a slow tail. If 99 requests take 5 ms and one takes 500 ms, the mean is close to 10 ms but one caller waits much longer. A percentile summarizes a point in the sorted duration distribution.

For sorted durations t_1 <= ... <= t_n, p95 is near the duration below which 95% of requests fall. The notebook records p50, p95, p99, and maximum; the roadmap gate uses p95.

---

## 12. Technology stack and repository walkthrough

| Technology | What it is | Day 9 responsibility |
| :--- | :--- | :--- |
| Python | General-purpose language. | Route logic, aggregation, conversion. |
| FastAPI | Type-aware HTTP framework. | Maps paths to handlers; generates OpenAPI/docs. |
| Pydantic v2 | Validation and serialization library. | Checks request ranges and response fields. |
| ASGI | Async server/application interface. | Boundary used by FastAPI and Uvicorn. |
| Uvicorn | ASGI server. | Listens locally and runs the importable app. |
| DuckDB | Embedded analytical database. | Source for scores, SHAP, and recommendations. |
| pandas / NumPy | Tabular and numeric tools. | Cached summaries and scenario arithmetic. |
| FastAPI TestClient | In-process HTTP client. | Exercises routing and validation. |
| pytest | Test runner. | Runs route, fallback, error, simulation, latency checks. |
| Matplotlib / Seaborn | Static chart libraries. | Notebook explanations and timing distribution. |

### 12.1 src/api/schemas.py

This file keeps public data types together. APIModel establishes shared Pydantic configuration. Response classes list fields. Nested PersonaScores, SHAPExplanation, and Recommendation keep the client response legible.

NBASimulationRequest defines safe bounds. FiniteFloat excludes NaN/infinity. Field provides defaults and constraints. The models generate the schemas shown in Swagger.

### 12.2 src/api/repository.py

The repository is the database boundary:

1. Resolve DuckDB and optional CSV paths.
2. Fail clearly if the warehouse or score table is missing.
3. Inspect columns and read only API fields.
4. Read SHAP from DuckDB first; use its CSV export as fallback.
5. Read saved NBA rows when available.
6. Build client maps and prepare summaries.
7. Read policy version from the small JSON report, without model binaries.
8. Cache DataSnapshot for later requests.

DataSnapshot is an immutable container for client maps, cohorts, actions, and readiness. Simulation reconstructs a DataFrame and works on a copy.

### 12.3 src/api/main.py

create_app sets metadata and database paths. A request dependency returns the cached snapshot. Routes convert values into response models. Unknown clients get 404; missing simulation data gets 503; optional SHAP has an explicit unavailable state.

The module exports app for Uvicorn:

~~~powershell
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
~~~

### 12.4 tests/test_api.py

The fixture creates a tiny DuckDB database with three clients. A separate integration check uses the actual warehouse, warms its cache, measures 50 requests, and asserts the latency target.

### 12.5 Commenting style

The source modules and notebook use numbered Step comments. Comments explain why a transformation exists: why reads are read-only, why simulation uses a copy, and why cold-load timing is separate. They avoid repeating syntax that variable names already explain.

---

## 13. TestClient verification

FastAPI TestClient calls the application in-process. It exercises route matching and Pydantic validation without launching Uvicorn or binding a port.

| Check | Expected behavior |
| :--- | :--- |
| Readiness and executive metrics | 200; synthetic label; fixture totals. |
| Cohort contract | Signup-month order and expected counts/rates. |
| Client risk | Typed probability, persona, SHAP, and action. |
| Missing one-client SHAP | 200 with available=false while risk remains present. |
| Unknown client | Structured 404 with client_not_found. |
| Zero-budget simulation | Zero funded and zero spend. |
| Positive scenario | Only positive-net actions fund, within budget. |
| Negative budget | 422 from request validation. |
| CSV SHAP fallback | Cached drivers served when DuckDB SHAP table is absent. |
| Missing warehouse | Health degrades; analytics route returns 503. |
| OpenAPI and Swagger | /openapi.json and /docs expose routes. |
| Real warehouse latency | Warm risk p95 stays below 150 ms. |

Small fixtures and the full warehouse answer different questions. The fixture gives predictable edge cases. The 15,000-client database checks the lookup strategy at project scale.

---

## 14. Notebook visualizations

The executed notebook 08_fastapi_api_contracts.ipynb explains each chart after it appears. Figures use typed API responses and the same read-only cached warehouse snapshot that backs the endpoints, except the conceptual request-flow drawing.

| # | Visualization | What it teaches | Interpretation boundary |
| :---: | :--- | :--- | :--- |
| 1 | Request lifecycle diagram | Caller → route → cache → Pydantic → JSON. | Static architecture, not timing. |
| 2 | Executive population/label/action counts | Separates client rows, labels, funded scenarios. | Funded does not mean contacted. |
| 3 | Signup-month cohort size | Shows support behind each rate. | Cohort sizes differ. |
| 4 | Forward inactivity rate by cohort | Describes label rate with an overall reference. | Not causal or survival analysis. |
| 5 | Client score and tier boundaries | Shows a probability beside Day 8 thresholds. | Score refers to the synthetic label. |
| 6 | CLV and brokerage-at-risk | Separates value from probability-weighted value. | Both inherit assumptions. |
| 7 | Local SHAP contribution bars | Shows positive/protective raw-margin movement. | Model evidence, not cause or intent. |
| 8 | Saved action counts by status | Displays final policy outcomes. | Not intervention performance. |
| 9 | Budget sensitivity | Compares cap, funded count, and scenario net. | Uses assumed uplift and greedy allocation. |
| 10 | Warmed latency histogram | Shows p50/p95/p99 and 150 ms reference. | Local TestClient, not production time. |
| 11 | Held-out test score distributions | Compares model scores for the observed inactive and active synthetic outcomes. | A distribution view, not a calibration curve or causal result. |
| 12 | Client CLV versus brokerage-at-risk | Connects business value, probability-weighted exposure, and persona label. | Scenario values inherit upstream assumptions. |
| 13 | Cohort rate versus client count | Shows cohort outcome rate alongside its sample support. | No confidence interval is calculated. |
| 14 | Persona mean score versus mean CLV | Compares average score, value, and persona population size. | Persona names summarize probabilistic clusters. |
| 15 | Budget-by-uplift sensitivity heatmap | Repeatedly calls the API to vary both scenario inputs. | Uplift remains an assumption, not measured causal ROI. |

The request diagram separates transport from storage and validation. The executive chart uses counts rather than blending denominators. Cohort support belongs beside rates. The client score plot marks configured thresholds, and the value chart keeps INR values together.

The SHAP chart parses signed log-odds contributions from response text and shows the zero baseline. The action chart shows final statuses. The simulator repeats with several budgets. The latency histogram excludes the separately reported snapshot load.

The added held-out score distributions pair the prediction with the observed synthetic test label without mixing training rows into the visual. The value scatter shows why the same CLV can produce different brokerage-at-risk when predicted probability differs. The cohort bubble plot puts support next to rates; it does not manufacture confidence bounds. The persona profile adds client count as bubble size so a small group is not confused with a large segment. The two-input sensitivity heatmap reuses the POST contract for each budget/uplift pair, making the assumption dependence visible instead of presenting a single scenario as a fact. Every chart has its own short interpretation directly beside it in the notebook.

---

## 15. Measured Day 9 results

The notebook writes aggregate evidence to [models/artifacts/day09_api_latency_report.json](../../../models/artifacts/day09_api_latency_report.json). Use measured values, not the target, when discussing results.

| Gate | Current evidence |
| :--- | :--- |
| Score, SHAP, and NBA rows | 15,000 in the current local DuckDB snapshot for each table. |
| Unknown ID | HTTP 404 with client_not_found. |
| Negative budget | HTTP 422 through request validation. |
| Zero scenario budget | Zero funded rows and zero spend. |
| API suite | Seven TestClient checks passed against fixture and warehouse. |
| Warm latency sample | Notebook uses 100 requests; pytest gate uses 50. The executed notebook has 21 numbered code cells and 15 visual outputs. |
| Warm p95 | 8.57 ms over 100 local TestClient requests; target is below 150 ms. |
| First request | Reported separately because it loads the process snapshot. |
| Swagger | /docs and /openapi.json return HTTP 200. |

The measured report covers 15,000 clients and stores request count, warm-up time, p50 (7.51 ms), p95 (8.57 ms), p99 (9.19 ms), max (10.18 ms), threshold, pass/fail, and method. It contains aggregate timing only, not a client response.

The 50-request test and 100-request notebook can have slightly different percentile values because local scheduling and machine load vary.

---

## 16. Run the API and call it by hand

Run commands from the repository root in PowerShell. Days 2–8 must have populated the score, SHAP, and NBA tables.

### Install or verify dependencies

The project requirements declare FastAPI, Pydantic v2, Uvicorn, pytest, and HTTPX.

~~~powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import fastapi, pydantic, uvicorn; print(fastapi.__version__, pydantic.__version__, uvicorn.__version__)"
~~~

### Run TestClient checks

~~~powershell
.venv\Scripts\python.exe -m pytest tests\test_api.py -q
~~~

### Start Uvicorn

~~~powershell
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
~~~

While it is running, open:

- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000/openapi.json

### Call read routes

~~~powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/metrics/executive
Invoke-RestMethod "http://127.0.0.1:8000/cohorts/retention?limit=12"
Invoke-RestMethod http://127.0.0.1:8000/clients/FP000105/risk
~~~

### Submit a what-if request

~~~powershell
$scenarioBody = @{
    campaign_budget_inr = 250
    relative_uplift_multiplier = 0.75
    top_client_count = 5
} | ConvertTo-Json

Invoke-RestMethod -Uri http://127.0.0.1:8000/simulate/nba -Method Post -ContentType "application/json" -Body $scenarioBody
~~~

The response is a scenario. It does not send a message, place an offer, or rewrite the Day 8 baseline.

### Re-execute the notebook

~~~powershell
$env:JUPYTER_PATH = (Resolve-Path .venv).Path + "\share\jupyter"
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks/08_fastapi_api_contracts.ipynb --output 08_fastapi_api_contracts.ipynb --output-dir notebooks --ExecutePreprocessor.kernel_name=finpulse-ml --ExecutePreprocessor.timeout=1800
~~~

---

## 17. Troubleshooting

| Symptom | Likely reason | What to inspect |
| :--- | :--- | :--- |
| Health degraded and data_ready false | Warehouse or client_scores is absent. | Run upstream Days 2–8 and check the DuckDB path. |
| Risk returns 503 | Required score fields are missing or incompatible. | Compare DESCRIBE client_scores with the API fields. |
| Risk has shap.available=false | No explanation row or usable cache for that client. | Inspect the SHAP table and generated Day 7 CSV. |
| Health names csv_cache | DuckDB explanation table is missing or incomplete. | Check cache path and required columns. |
| Risk returns 404 | ID is absent from client_scores. | Check the ID against scored clients. |
| Simulation returns 503 | Day 8 recommendation table is missing. | Run python -m src.ml.nba_engine. |
| Negative budget returns 422 | Request model rejects values below zero. | Send a finite non-negative amount. |
| Response validation fails | A value is non-finite or has the wrong type. | Inspect the row and normalization. |
| Warm latency exceeds 150 ms | Process load or uncached lookup regression. | Compare cold-load time and verify client ID maps are cached. |
| Swagger docs unavailable | OpenAPI generation or app import failed. | Inspect /openapi.json and the import error. |
| Notebook cannot import FastAPI | Jupyter uses a different environment. | Select finpulse-ml and inspect sys.executable. |

---

## 18. Safety, privacy, and production boundaries

- All current rows are synthetic.
- The API opens DuckDB read-only and exposes an intentional subset of feature fields.
- What-if requests operate on an in-memory copy and do not persist caller assumptions.
- SHAP describes fitted model behavior; it does not identify a causal reason for a person's behavior.
- The churn outcome is the inactivity label, not confirmed account closure.
- CLV, brokerage-at-risk, uplift, action cost, and net value inherit earlier assumptions.
- Funded means selected in a simulated budget allocation. It is not approval or actual client contact.
- The app has no authentication, authorization, rate limiting, consent state, or production audit logging. It is a local learning service.
- Production would need identity controls, network policy, data-minimizing logs, monitoring, operational ownership, and approved contact workflows.

These boundaries are visible in the API: label definition, SHAP output space, explanation availability, recommendation status, and scenario assumptions are explicit fields.

---

## 19. Spaced recall and interview practice

1. What problem does an API solve that a notebook does not solve for a dashboard?
2. Which work belongs to FastAPI, Pydantic, Uvicorn, and DuckDB?
3. How does a path parameter differ from query and JSON-body values?
4. Why is an unknown client a 404 while a missing warehouse is 503?
5. What does a Pydantic response model protect a consumer from?
6. Why can a client lookup use a process-local dictionary after one table read?
7. What is the cost of caching 15,000 rows in process memory?
8. What does the cohort retention proxy mean, and what does it not mean?
9. Why return GMM memberships with a persona name?
10. In what output space are Day 7 SHAP drivers calculated?
11. Why use a CSV cache when a DuckDB SHAP table is unavailable?
12. How does the uplift multiplier change expected-value arithmetic?
13. Why must what-if calls not overwrite the saved baseline?
14. What does p95 mean, and why separate cold load from warm latency?
15. What evidence is needed before calling this a production latency guarantee?

<details>
<summary>Check your reasoning</summary>

1. A notebook is analyst-oriented; an API gives programs a stable request/response interface.
2. FastAPI routes; Pydantic validates/serializes; Uvicorn serves ASGI; DuckDB stores prepared analytics.
3. A path identifies a resource, query controls a read, and a JSON body carries operation inputs.
4. The resource is absent (404); required analytics storage is unavailable (503).
5. It enforces fields/types, generates docs, and filters accidental fields.
6. An indexed map avoids scanning every client for each warm lookup.
7. It uses memory and may be stale until refresh or restart.
8. It complements one forward-label rate; it is not an experiment effect or survival curve.
9. A mixture allows ambiguity; highest probability is not exclusive truth.
10. XGBoost raw margin/log-odds before isotonic calibration.
11. DuckDB is primary; CSV retains cached explanations as fallback.
12. It scales assumed relative reduction and changes scenario value.
13. Exploration must not replace the auditable baseline.
14. p95 is the 95th-percentile duration; cold startup should not hide warm timing.
15. Network, concurrency, load, deployment, and monitoring evidence.

</details>

---

## 20. Day 10 handoff

Day 10 can build the executive and Relationship Manager interface on these contracts. The executive view can use /metrics/executive and /cohorts/retention. A client detail page can render /clients/{client_id}/risk. A what-if panel can submit /simulate/nba and label the response as a scenario.

The UI should preserve distinctions from Days 5–9: calibrated probability versus observed label, local SHAP evidence versus cause, GMM membership versus a hard segment, and simulated funding versus actual outreach. If a contract changes, update the Pydantic schema, TestClient checks, OpenAPI output, action log, and dashboard together.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
