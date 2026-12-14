<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FINPULSE AI - DAY 12
## Automated Quality, Docker Compose & Interview Defense
### From a working local project to a reproducible, reviewable delivery

<p>
  <img src="https://img.shields.io/badge/Sprint-04_Dashboard-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 4" />
  <img src="https://img.shields.io/badge/Day-12_of_12-0891B2?style=flat-square&logo=googlecalendar&logoColor=white" alt="Day 12" />
  <img src="https://img.shields.io/badge/Tests-Pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="Pytest" />
  <img src="https://img.shields.io/badge/Runtime-Docker_Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Compose" />
  <img src="https://img.shields.io/badge/CI-GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white" alt="GitHub Actions" />
</p>

---

</div>

## Table of Contents

1. [Day 12 at a glance](#1-day-12-at-a-glance)
2. [Why delivery work is part of data science](#2-why-delivery-work-is-part-of-data-science)
3. [Testing concepts from absolute basics](#3-testing-concepts-from-absolute-basics)
4. [The test pyramid and this project's checks](#4-the-test-pyramid-and-this-projects-checks)
5. [SQL integrity and point-in-time leakage](#5-sql-integrity-and-point-in-time-leakage)
6. [Classification metrics and the PR-AUC target](#6-classification-metrics-and-the-pr-auc-target)
7. [Docker and Compose from first principles](#7-docker-and-compose-from-first-principles)
8. [The clean-checkout Compose demo fixture](#8-the-clean-checkout-compose-demo-fixture)
9. [GitHub Actions continuous integration](#9-github-actions-continuous-integration)
10. [Files and implementation walkthrough](#10-files-and-implementation-walkthrough)
11. [Reproduce the Day 12 delivery](#11-reproduce-the-day-12-delivery)
12. [Notebook charts and how to read them](#12-notebook-charts-and-how-to-read-them)
13. [Observed results and honest gate status](#13-observed-results-and-honest-gate-status)
14. [Three-minute presentation and interview defense](#14-three-minute-presentation-and-interview-defense)
15. [Troubleshooting guide](#15-troubleshooting-guide)
16. [Day 12 boundaries and final handoff](#16-day-12-boundaries-and-final-handoff)

---

## 1. Day 12 at a glance

| Roadmap item | Day 12 implementation |
| :--- | :--- |
| Objective | Add repeatable database, temporal leakage, model-report, API, and UI checks; package API/UI for a one-command local demo; prepare delivery and interview material. |
| Python test suite | 15 checks across DuckDB constraints, SQL cutoff clauses, PR-AUC/gate report truth, API contracts, Streamlit behavior, and demo warehouse startup. |
| ML evidence | Test verifies metric calculation and that roadmap-gate booleans agree with the versioned measured AP/lift. It does not require an unmet model target to pass. |
| Container | One Python image runs two isolated services: FastAPI and Streamlit. Docker Compose wires their network, health checks, ports, and persistent demo warehouse. |
| Clean checkout behavior | An empty Compose warehouse receives a 16-row deterministic synthetic presentation fixture. A pre-existing database with `client_scores` is preserved. |
| CI | GitHub Actions runs `pytest -v`, validates Compose configuration, builds the images, waits for healthy API/UI services, and checks a client-search response. |
| Demo asset | `assets/finpulse_day12_walkthrough.gif` is an animated architecture and metric walkthrough for GitHub; it is not a recording of live browser interaction. |
| Notebook | `11_delivery_quality_and_interview.ipynb` explains test scope and renders 18 Plotly figures for split composition, signup chronology, PR-AUC, capacity lift, gates, calibration, latency, API coverage, architecture, policy status, and handoff. |
| Known environment limit | Docker Engine was unavailable in the local Windows session. Compose YAML validation passed locally; the GitHub Actions job performs the actual image-build and service smoke test after push. |

### Day 12 files

| File | Responsibility |
| :--- | :--- |
| [`tests/test_data_quality.py`](../../../tests/test_data_quality.py) | Executes the versioned DDL in a temporary database and checks key, domain, and cutoff behavior. |
| [`tests/test_model_quality.py`](../../../tests/test_model_quality.py) | Checks average precision on a known ranking and validates measured model gates. |
| [`tests/test_demo_data.py`](../../../tests/test_demo_data.py) | Verifies the clean-Compose fixture serves API risk/search fields and does not overwrite an existing database. |
| [`src/demo_data.py`](../../../src/demo_data.py) | Creates the explicitly synthetic 16-client presentation fixture only if no score table exists. |
| [`Dockerfile`](../../../Dockerfile) | Builds the shared non-root Python runtime for the API and Streamlit containers. |
| [`compose.yaml`](../../../compose.yaml) | Starts the API and UI, waits on API readiness, exposes local ports, and retains warehouse data in a named volume. |
| [`.dockerignore`](../../../.dockerignore) | Keeps notebooks, local environments, generated warehouse data, and model binaries out of the image build context. |
| [`.github/workflows/day12-quality.yml`](../../../.github/workflows/day12-quality.yml) | Runs Python quality checks and a Compose build/health/client-search smoke job on pushes and pull requests to `main`. |
| [`notebooks/11_delivery_quality_and_interview.ipynb`](../../../notebooks/11_delivery_quality_and_interview.ipynb) | Executed beginner walkthrough with 32 commented code cells and 18 rendered interactive Plotly charts. |
| [`README.md`](../../../README.md) | Quickstart, Compose launch, current quality-gate evidence, and animated walkthrough. |

## 2. Why delivery work is part of data science

A model is not useful to a team if another person cannot install it, run it, check its assumptions, or understand its limitations. The Day 12 work connects four forms of evidence:

1. **Data evidence:** database keys and SQL date rules keep rows relationally valid and prevent post-cutoff events from becoming features.
2. **Model evidence:** metrics report how a classifier ranks held-out positives, and gates compare measured values with declared targets.
3. **Application evidence:** API and UI checks confirm the user's request reaches the correct service and returns usable results.
4. **Delivery evidence:** containers and continuous integration make startup and validation more repeatable for a reviewer.

This changes how the project should be presented. We can say which components are implemented and tested, but we must also state that the Day 4 LightGBM ranking thresholds were not reached. Delivery quality does not convert a weak measured model result into a successful predictive gate.

### What does “end to end” mean here?

For this repository, the chain is:

```text
synthetic source records
  -> relational DuckDB tables
  -> point-in-time SQL feature table
  -> held-out churn model benchmark
  -> calibrated score + CLV + GMM + SHAP + NBA
  -> FastAPI response contracts
  -> executive and relationship-manager Streamlit views
  -> tests, documentation, Compose demo, and CI
```

The Compose fixture is a small serving example for a clean clone. It is not the warehouse generated by Days 1–8, and it does not train or produce the saved 15,000-client model results. That distinction keeps the demo startup simple without misrepresenting what was modeled.

## 3. Testing concepts from absolute basics

### 3.1 What is a test?

A test is an executable statement about behavior. It arranges known input, performs an operation, and checks an expected result:

```text
Arrange: create a temporary DuckDB and insert one valid client
Act: attempt to insert a trade with an unknown client_id
Assert: DuckDB rejects that foreign-key violation
```

If a future code change breaks the relationship constraint, the assertion fails before the mistake is hidden in a chart or model. Tests are repeatable checks; they are not a proof that software can never fail.

### 3.2 Unit, integration, and smoke checks

- A **unit test** checks a small rule in isolation. The average-precision test uses four labels and scores with a known ranking.
- An **integration test** checks components together. The demo-data test writes a DuckDB fixture, creates the FastAPI app, and requests a client explanation.
- A **smoke test** asks whether the packaged system starts and responds to a basic request. The Compose CI job waits for API/UI health, then searches for a demo client.
- A **regression test** preserves behavior that worked before. The endpoint and UI tests preserve the Day 9–11 response and interaction contracts.

These categories can overlap. Their purpose is to say which boundary each test protects, not to assign a prestigious label to every test.

### 3.3 Arrange, Act, Assert (AAA)

The common test structure is:

1. **Arrange:** prepare deterministic input and an isolated environment.
2. **Act:** call the function, execute SQL, or request an endpoint.
3. **Assert:** compare the observed output with a precise expectation.

`tmp_path` is a pytest fixture that supplies a fresh temporary directory. It means a database test does not need to delete or mutate the developer's local warehouse.

### 3.4 Why deterministic fixtures matter

If a test samples new random values on each run, a failure may be difficult to reproduce. A small fixed fixture isolates the rule under test. The Compose demo generator also uses fixed client IDs, persona order, and formula-based scores. It is predictable, inspectable, and visibly labeled as a presentation fixture.

### 3.5 Why one test should check one main claim

If a test fails because it simultaneously checks database keys, API JSON, Streamlit layout, and Docker health, the location of the defect is unclear. Day 12 separates data, model, API, demo-bootstrap, and UI tests so a failing check points toward one boundary.

## 4. The test pyramid and this project's checks

```mermaid
flowchart BT
    A["Many small checks<br/>SQL constraints · cutoff rules · metric math"] --> B["Service integration<br/>FastAPI + DuckDB fixtures"]
    B --> C["UI interaction<br/>Streamlit AppTest"]
    C --> D["Packaged smoke test<br/>Docker Compose API + UI"]
```

Lower layers are faster and focus on a narrow rule. Higher layers verify more components together and take more setup. A robust suite uses both: a passing Compose check cannot tell us whether one F&O feature has a leakage bug, while a hundred unit checks cannot prove that the browser-facing services launch together.

### Day 12 test map

| Test file | Boundary | Main assertions |
| :--- | :--- | :--- |
| `test_data_quality.py` | DuckDB schema and SQL source | Invalid ages and orphan foreign keys fail; trade/support/holding sources have T0 guards; outcome window is not joined into features. |
| `test_model_quality.py` | Metric implementation and report | AP calculation is correct for a known ranking; values are bounded; reported target flags equal calculations from reported scores. |
| `test_api.py` | FastAPI and temporary DuckDB | Health, cohorts, metrics, client risk, SHAP, search, NBA simulation, OpenAPI, error behavior, and optional local performance. |
| `test_ui.py` | Day 10 Streamlit page | Metrics, charts, filters, and API query state. |
| `test_day11_ui.py` | Day 11 Streamlit page | Client selection, charts, and scenario request state. |
| `test_demo_data.py` | Container startup data path | A fresh DB receives sixteen examples; risk/search work; a repeat bootstrap does not rewrite it. |

The local run returned **15 passing tests**. The real-warehouse latency test is conditional: it runs when generated project data exists and skips on clean clones without that local artifact.

## 5. SQL integrity and point-in-time leakage

### 5.1 Relational constraints

Day 1 defined four related tables. A primary key gives each entity row a unique identity. A foreign key requires a child record to refer to an existing parent. A `CHECK` constraint rejects values outside the domain contract.

The Day 12 test creates the versioned schema inside a temporary DuckDB file. It inserts one valid parent client, then checks two invalid cases:

- An account age of 17 violates the schema's adult age range.
- A trade whose `client_id` does not exist violates the parent relationship.

This proves those database rules run in DuckDB, rather than only appearing in a diagram or README.

### 5.2 Point-in-time leakage from first principles

The project has an observation timestamp `T0 = 2026-10-31 23:59:59`. A feature is eligible only if it could have been known by the end of T0. The target is measured later, from November 1 through November 30.

If a model input includes an event after T0, it can contain information from the future outcome window. The model may then appear to predict inactivity when it is actually reading evidence recorded after inactivity began. This is **target leakage**.

The feature SQL handles each event source separately:

```sql
-- Historical executions cannot be later than T0.
WHERE t.trade_timestamp <= c.t0

-- Support events are included only through T0.
AND s.created_at <= p.t0

-- Holdings come from the snapshot date corresponding to T0.
AND h.snapshot_date = p.t0_date
```

The data-quality test extracts these source CTEs and checks that the explicit predicates remain present. The integration data may also have an audit table recording latest feature timestamps. Both kinds of checks are useful: the SQL source guard prevents a future edit from silently removing a predicate; a data audit checks the built result.

### 5.3 What this leakage test does not prove

A source-text test can confirm required clauses exist, but it does not formally prove every possible rewrite is leakage-free. Stronger evidence also comes from executing the pipeline, inspecting the `client_features_build_audit` table, comparing its source maxima with T0, and ensuring held-out model preparation does not use target-derived features. A mature system can combine static checks, runtime assertions, and data lineage.

## 6. Classification metrics and the PR-AUC target

### 6.1 Binary classification recap

The target has two values: 1 for the defined forward inactivity label, 0 otherwise. A classifier assigns each client a score. The score can be used to sort clients from higher to lower predicted risk. It is not automatically a calibrated probability; Day 5 handles probability calibration separately.

The held-out dataset is imbalanced: about 16% of the test cohort has the positive label. Accuracy can look high by predicting “not inactive” for every row: at 16% prevalence, that trivial classifier would be correct roughly 84% of the time while finding no positive clients. That is why ranking-sensitive metrics are important.

### 6.2 Precision and recall

For a selected score threshold:

```text
Precision = true positives / (true positives + false positives)
Recall    = true positives / (true positives + false negatives)
```

Precision asks, “Of the people flagged, how many had the label?” Recall asks, “Of all clients with the label, how many did we flag?” Raising the threshold usually flags fewer clients, which can increase precision and lower recall.

### 6.3 Average precision / PR-AUC

The project report uses `average_precision_score`, often described in project notes as PR-AUC. Average precision summarizes precision at positive-recall increments across ranking thresholds:

```text
AP = sum_k (Recall_k - Recall_(k-1)) * Precision_k
```

The no-skill reference is related to positive prevalence. With approximately 16% positives, an AP around 0.16 is near that prevalence reference. AP is particularly useful when the positive class is relatively rare because it emphasizes the precision/recall trade-off for positive cases.

The precise area under a step-wise precision-recall curve may be calculated with a different interpolation convention. This project reports scikit-learn average precision consistently; metric names in an interview should say “average precision” when describing the implementation.

### 6.4 Top-20% lift

An RM team may have capacity to review only the highest-scored fifth of the portfolio. Precision at top 20% measures the label rate in that reviewed fifth. Lift compares it with the overall positive rate:

```text
Lift@20% = positive rate among highest-scored 20% / overall test positive rate
```

A lift of 1 means the reviewed fifth has the same positive rate as the full cohort. A lift of 3 means it has three times the cohort prevalence. It still does not guarantee that a specific account will become inactive.

### 6.5 The current metric gate

The Day 4 roadmap card specified LightGBM average precision greater than 0.72 and top-20% lift greater than 3.0. The stored report measures LightGBM test average precision at approximately `0.1781` and lift at approximately `1.1073`. Its gate booleans are false. The selected XGBoost test average precision is approximately `0.2074`, and lift is approximately `1.2849`.

Day 12 adds a **truth-consistency test**, not a test that forces a bad metric to become a good one. It checks that each boolean equals the comparison of its metric with its threshold. That way the dashboard and report cannot say a gate passed when the recorded values say otherwise.

This is a meaningful quality gate even when it identifies a shortfall. A failed target should initiate data/label review, feature and split analysis, and model iteration. It should not be hidden by changing the test to accept any value.

### 6.6 Why ROC-AUC is not enough here

ROC-AUC measures how often a randomly selected positive receives a higher score than a randomly selected negative. It is useful, but with many negatives, the false-positive-rate axis may make a weak positive-class precision profile look reasonable. AP and top-capacity lift are more aligned with an imbalanced RM prioritization workflow. We report metrics together rather than claiming one scalar captures all model quality.

### 6.7 Read the model result as a decision, not just as a score

The test cohort's positive rate is approximately 0.1636. If a model assigned random rankings, its expected average precision would be around that prevalence. The selected XGBoost average precision is about 0.2074, above that reference, but the improvement is modest and does not meet the 0.72 roadmap target. LightGBM's result is about 0.1781, also only slightly above prevalence.

The top-20% lift translates ranking into a limited RM-capacity question. The test metric report covers 585 scored clients for these model comparisons; twenty percent is 117 clients. LightGBM's top slice has precision near 0.1812, compared with overall test prevalence near 0.1636:

```text
Lift@20% = Precision in the selected 20% / Overall positive rate
         = 0.1812 / 0.1636
         about 1.11x
```

If 117 clients are the available outreach capacity, a lift of 1.11 means that this slice contains only a little more churn concentration than selecting at random. It does **not** mean outreach prevents 1.11 times as much churn. That would require a randomized or otherwise credible intervention-effect study.

AP and lift answer different questions. AP summarizes how positives rise through the ranked list across thresholds. Lift@20% evaluates one specific staffing capacity. The operating team must choose metrics that match intervention budget and the cost of missed or unnecessary calls.

Three added notebook views deepen the diagnosis: signup chronology shows the ordered train, validation, and test cohorts; an AP chart compares model scores with test prevalence and the roadmap target; a capacity-slice chart reconstructs precision and lift from the saved report. These visuals improve interpretation but add no evidence beyond that report.

### 6.8 Classification is not causal uplift modeling

The model output answers: which clients resemble historical clients who became inactive?

It does not answer: which clients will stay active because they receive an offer? For a client, we cannot observe both possible outcomes at once:

```text
Y(1) = outcome if the client receives the offer
Y(0) = outcome if the client does not receive the offer
Treatment effect = Y(1) - Y(0)
```

This missing alternative is the **counterfactual problem**. A churn classifier estimates risk under the historical data-generating process; it does not estimate the difference between treatment and no treatment. A causal uplift study usually needs randomized treatment/control assignments or a defensible quasi-experimental design with explicit assumptions.

The policy engine's financial quantities should therefore be read in stages:

```text
Brokerage-at-Risk = calibrated P(churn) * estimated 12-month brokerage CLV
Expected Retained Brokerage = P(churn) * assumed action uplift * CLV
Expected Net Value = Expected Retained Brokerage - campaign cost
```

The probability is calibrated on the Day 5 validation experiment; the CLV is a forecast; and the action uplift is a business assumption in this version. Multiplying those values creates a useful **scenario ranking** for policy exploration, but the result is not realized savings, an observed causal effect, or a guaranteed return. Calibration cannot make a wrong causal assumption correct.

A mature follow-up would record eligible clients, randomized assignment, offer delivery, actual cost, and future brokerage over a fixed horizon. It would compare outcomes by assigned group, quantify uncertainty, check non-compliance, and monitor whether the treatment effect varies by client segment. The resulting measured uplift could then replace the current assumption.

## 7. Docker and Compose from first principles

### 7.1 Image, container, and service

- A **Docker image** is a built filesystem and runtime definition. It includes the Python interpreter, installed serving dependencies, and application source.
- A **container** is a running instance of an image with its own process and filesystem view.
- A **service** is the named role Compose manages. FinPulse has an `api` service and a `ui` service, both built from the same image definition but started with different commands.
- A **volume** stores mutable database data outside a disposable container layer. Recreating the API container does not erase the named warehouse volume.

The project does not need PostgreSQL for this demo: DuckDB is embedded and runs inside the API process. Compose's multi-service boundary is between the API and Streamlit UI.

### 7.2 Why two services?

FastAPI owns data contracts and business calculations. Streamlit owns page layout and widgets. They communicate over Compose's private network using `http://api:8000`; the UI does not connect directly to DuckDB. Exposing only their local host ports makes the demo convenient while keeping the service-to-service request inside Compose's network.

```mermaid
flowchart LR
    Browser["Browser<br/>127.0.0.1:8501"] --> UI["ui service<br/>Streamlit + Plotly"]
    UI -->|"http://api:8000"| API["api service<br/>FastAPI + Pydantic"]
    API --> Warehouse[("Named DuckDB volume")]
    API -->|"health check"| API
```

### 7.3 Dockerfile layers

The Dockerfile is read from top to bottom:

1. Select Python 3.11 slim as the base image.
2. Install `libgomp1`, the shared OpenMP runtime used by LightGBM.
3. Copy `requirements-serving.txt` and install the libraries needed at runtime. Jupyter, Faker, and other notebook-only dependencies stay outside the image.
4. Copy source code and the Day 8 policy report.
5. Create a writable warehouse path and run as a non-root numeric user.
6. Expose the API and UI ports for their Compose service commands.

Docker caches an image layer while its inputs remain unchanged. Copying the dependency file before application code means a small source edit does not inherently require reinstalling all packages.

### 7.4 Compose startup order and health checks

Starting a process is not the same as the process being ready. The API may need to bootstrap a fresh demo warehouse and import its service dependencies before it answers requests. The UI declares `depends_on` with `condition: service_healthy`, so Compose waits until the API health check succeeds before starting Streamlit. Docker's documentation explains the distinction between a service being started and satisfying a health check ([Compose startup order](https://docs.docker.com/compose/how-tos/startup-order/)).

The health check makes a short standard-library HTTP request to `/health`. The UI health check requests Streamlit's `/_stcore/health`. GitHub CI waits for both to reach the healthy state, then checks a real API search response.

### 7.5 Why `.dockerignore` matters

The Docker build context is the set of files sent to the image builder. Without ignore rules, it may include a developer's virtual environment, a large generated DuckDB, model binaries, notebooks, or temporary output. These files make builds slower and may expose local data accidentally. `.dockerignore` keeps the context to versioned source and configuration needed by the runtime.

### 7.6 Compose volume lifecycle

The API uses a named volume at `/var/lib/finpulse`. When empty, the startup command creates the fixed demo warehouse. `docker compose down` stops and removes containers but retains this named volume. `docker compose down --volumes` also removes the stored database. The latter is useful for resetting the demo but deletes the persisted container data, so it is intentionally an explicit command.

### 7.7 Trace one clean startup

```mermaid
sequenceDiagram
    participant D as Docker Compose
    participant A as API container
    participant V as Named warehouse volume
    participant U as Streamlit container
    D->>A: Build image and create API service
    A->>V: Open configured DuckDB path
    A->>V: Seed demo clients only if no score table exists
    A-->>D: /health begins responding
    D->>U: Start UI after API health is healthy
    U->>A: Request dashboard and client data over service DNS
    D-->>D: Check both health endpoints
```

The health check confirms whether the process is serving the expected route. `depends_on: condition: service_healthy` waits for that signal. It does not guarantee that every downstream query or chart succeeds, which is why the API/UI tests and CI client-search request remain separate checks.

## 8. The clean-checkout Compose demo fixture

### 8.1 Why is a fixture needed?

The generated 15,000-client DuckDB and trained `.joblib` pipelines are local build artifacts and are not committed. A clean Git clone therefore has no scored warehouse. An API container could start in degraded state, but a reviewer would not be able to click through the client and cohort pages.

`src/demo_data.py` addresses only this presentation problem. It writes 16 static, deterministic synthetic score rows, four GMM labels, small SHAP contribution columns, and illustrative recommendation rows. These let the existing API and UI contract work immediately in Compose.

### 8.2 Guardrails in the demo bootstrap

The bootstrap checks table names before writing. If `client_scores` already exists, it leaves the database intact. If there are other tables but no score table, it raises an error instead of replacing an unknown database. It only creates the demo tables in an empty database.

This guard is important because a startup convenience should not destroy an analyst's prepared data. The `test_demo_data.py` integration check verifies the fresh path, API response, SHAP additive identity, and second-run no-op.

### 8.3 These are serving examples, not trained predictions

The 16 demo values are fixed display data. They do not come from the Day 4 fitted classifier or Day 7 TreeSHAP calculation. The action log, page interpretation notes, and README must preserve that distinction. The local full-data workflow remains the source for measured model metrics and client scoring.

## 9. GitHub Actions continuous integration

### 9.1 What is continuous integration?

Continuous integration (CI) is an automated workflow that runs a repeatable set of checks when code is pushed or a pull request is opened. It gives reviewers evidence that the committed version still meets the tested contracts. It does not automatically deploy a public service or prove the analysis is correct.

### 9.2 Day 12 CI stages

The workflow `.github/workflows/day12-quality.yml` has two jobs:

1. **Python quality suite:** check out code, set up Python 3.11, install the project requirements, and run `python -m pytest -v`.
2. **Compose smoke:** validate `compose.yaml`, build both services, launch them, poll health status, search for five of the 16 demo clients, then stop the temporary stack and remove its CI volume.

The Compose job depends on the test job, so image startup is attempted after the Python contracts pass. `if: always()` on teardown asks the runner to clean up even if a previous smoke step fails.

### 9.3 Permissions and CI scope

The workflow grants read-only repository contents. It does not publish a Docker image, modify GitHub Pages, or deploy to a cloud. It validates the source in the repository. Publishing would require a registry, credentials, and a deployment target, none of which are configured by this project.

### 9.4 What each pipeline stage proves

| Stage | What a pass supports | What it cannot establish by itself |
| :--- | :--- | :--- |
| Python dependencies install | Declared packages resolve in the selected CI Python version. | Compatibility with every Python version or operating system. |
| `pytest -v` | Authored assertions pass for their fixtures and saved reports. | That every production edge case is represented. |
| `docker compose config` | The Compose document parses and normalizes. | That image layers build or the app starts. |
| `docker compose up --build` | The Dockerfile and build context produce runnable containers. | Performance under realistic concurrent load. |
| Health polling | API and UI readiness routes respond inside the Compose network. | Correctness of every screen, route, or query. |
| Demo client search | The clean fixture is queryable through one HTTP route. | Accuracy of example values as trained predictions. |
| `down --volumes` | The CI runner is cleaned after the job. | Persistence behavior in a user-managed environment. |

A green CI result means these engineering contracts passed. It does not certify that the churn model meets its target, that intervention uplift is causal, or that the app has been deployed to production.

## 10. Files and implementation walkthrough

### 10.1 SQL and metric tests

`test_data_quality.py` locates SQL relative to `__file__`, not the active terminal directory. It applies the exact DDL to a `tmp_path` database. Negative test rows use `pytest.raises(duckdb.ConstraintException)`, which says that failure is expected and local to the statement.

The point-in-time tests inspect the relevant source CTE bodies for the trade, support, and holding upper bounds. This guards the critical date contract without depending on the 15,000-row local database. The feature-side test checks that outcome-window date literals are not being joined into the feature aggregation.

`test_model_quality.py` uses `average_precision_score` on a small perfectly ranked binary example. It then reads the committed Day 4 JSON report and recalculates whether the named LightGBM thresholds passed. This is deliberately a test of metric/report consistency, not a promise that the metric reaches the desired target.

### 10.2 Demo data creation

`_demo_client_rows()` produces stable dicts in memory. Its fields intentionally match the serving schema: client ID, signup cohort, persona name and memberships, calibrated score, CLV, risk scenario, SHAP baseline and contributions, and action assumption. `create_demo_warehouse()` checks the current table state, creates the three required serving tables, and uses parameterized `executemany` inserts.

The CLI uses `python -m src.demo_data --if-missing`. Its output distinguishes a newly created fixture from an existing warehouse. The database builder is not called when importing the module, so test collection and ordinary Python imports have no write side effect.

### 10.3 Compose service definitions

`compose.yaml` declares the two service commands, internal API base URL, exposed host ports, named volume, readiness checks, restart behavior, and dependency condition. The API runs the demo bootstrap before Uvicorn. The UI waits until the API health check succeeds.

### 10.4 CI workflow

The YAML workflow has separate Python and Compose jobs. Each action is named so the GitHub run log reads like a short runbook. The smoke job does not depend on local workstation artifacts: the API startup creates its fixture in a new volume and the test requests the generated `FPDEMO` IDs.

### 10.5 README, action log, and interview notebook

The root README now gives local tests and container commands, explains the clean-clone demo behavior, points to the honest quality-gate result, and embeds the animated project walkthrough. This Day 12 log explains concepts and code. The notebook presents numeric evidence and visual rehearsal material.

### 10.6 Walk through the new code from input to result

#### Shared path configuration: `src/config.py`

`PROJECT_ROOT` is computed from the file location instead of the shell's current folder. `WAREHOUSE_PATH` defaults to `data/warehouse/finpulse_broking.duckdb`, while `FINPULSE_WAREHOUSE_PATH` can supply a container path. `Path.expanduser()` expands a home-directory marker. Local scripts and the API share the same default, and Compose redirects both to the mounted volume.

#### Demo fixture: `src/demo_data.py`

1. Constant lists define four personas, channels, action names, assumed relative uplifts, and example campaign costs. Fixed values keep the fixture deterministic.
2. `_demo_client_rows()` loops over 16 indexes and builds a dictionary per synthetic client. Modulo (`index % 4`) cycles through personas; arithmetic varies probabilities, balances, and contribution values.
3. `create_demo_warehouse()` resolves its path and opens DuckDB. It checks `SHOW TABLES` before writing. If `client_scores` exists, it returns `False`; unrelated existing tables without a score table cause a safe error instead of an overwrite.
4. The function creates score, SHAP-explanation, and NBA-proposal tables using fields expected by the API repository.
5. Field lists define insert order. SQL uses `?` placeholders and `executemany` passes values separately. This keeps values separate from SQL text and aligns records by `client_id`.
6. The function returns whether it seeded data. `main()` parses the command line and reports the configured path. The `if __name__ == "__main__"` guard prevents imports from unexpectedly modifying a database.

Rows carry `score_cohort_role="demo_fixture"`. Their probabilities, personas, SHAP attributions, ROI, and action assumptions are hand-built display examples, not fitted model outputs. No client contact or campaign occurs.

#### Constraint and leakage tests: `tests/test_data_quality.py`

`tmp_path` creates a unique temporary directory for each test. DuckDB executes the repository's actual DDL there. One valid parent client is inserted, then invalid age and orphan-trade writes are expected to raise `ConstraintException`. These are negative tests: they prove invalid states are rejected.

Leakage checks load SQL source, isolate selected CTE sections, and assert that each event source retains its cutoff. This is fast protection against removing a guard. It is not a complete semantic proof: a future query rewrite could alter aliases or formatting. Runtime feature audits and repeated cutoff-based backtests provide additional validation.

#### Metric report tests: `tests/test_model_quality.py`

The first test sends known labels and scores into scikit-learn. Since positives rank ahead of negatives, expected average precision is 1.0. The report test checks AP and ROC-AUC bounds and recalculates each gate boolean from the saved metric and threshold. A failed target remains failed. This is a report-truth test, not proof of strong model performance.

#### Demo API test: `tests/test_demo_data.py`

The test creates a warehouse under `tmp_path`, clears the cached API snapshot, and creates a FastAPI app pointed at that file. It calls health, search, and risk routes. For SHAP, it reconstructs the model margin as `base_value + sum(contributions)` and checks a small floating-point tolerance. A second bootstrap must return `False`, proving the same database is not seeded twice.

#### Compose, Docker, and runtime dependencies

`Dockerfile` uses Python 3.11 slim, installs the Linux `libgomp` runtime required by tree-model dependencies, installs the smaller serving dependency list, copies API/UI source and the NBA policy report, and runs as a non-root user. `EXPOSE` documents service ports; Compose publishes them to loopback.

`compose.yaml` creates two processes from that image. The API bootstraps the demo DB and starts Uvicorn. The UI calls `http://api:8000`; `api` is a Compose DNS name on the private project network. The persistent DuckDB volume belongs to the API. Python's standard-library HTTP client powers the health checks.

`requirements-serving.txt` lists packages imported in direct API/UI code and the NBA policy's lazy model path. A separate file keeps notebook packages out of the image while installing dependencies needed only when an endpoint is called.

#### CI workflow and project animation

The first workflow job installs `requirements.txt` under Python 3.11 and runs pytest. The second waits for that job, parses Compose YAML, builds both services, polls health for up to three minutes, and asks the live API to find the 16 `FPDEMO` records. `if: always()` runs cleanup even after failure. The workflow has no image-publish credential.

`scripts/build_day12_walkthrough.py` draws six Pillow frames with one palette and layout, then exports an optimized looping GIF. Its metric values are static text in the script, so they should be reviewed if the benchmark report changes. The GIF is an explanatory overview, not captured browser footage.

## 11. Reproduce the Day 12 delivery

### 11.1 Python tests

From the repository root with the project virtual environment activated:

```powershell
# Run the complete suite and show each test name as it executes.
.venv\Scripts\python.exe -m pytest -v

# Compile application and test source files to check Python syntax.
.venv\Scripts\python.exe -m compileall -q src tests

# Ask Git to report whitespace mistakes in the current patch.
git diff --check
```

Expected local result for this Day 12 state: **15 passed**. The local warehouse performance check runs only when `data/warehouse/finpulse_broking.duckdb` exists. The other checks use fixtures or versioned reports.

### 11.2 Docker Compose

Docker Engine/Desktop must be running before the stack can build or launch.

```powershell
# Validate interpolation and service structure without starting containers.
docker compose -f compose.yaml config --quiet

# Build the shared runtime image and start both services.
docker compose -f compose.yaml up --build
```

In another terminal, verify services and the API contract:

```powershell
# Show service states and health status.
docker compose -f compose.yaml ps

# Search the 16-row synthetic container fixture through FastAPI.
Invoke-RestMethod "http://127.0.0.1:8000/clients/search?query=FPDEMO&limit=5"
```

Open the UI at `http://127.0.0.1:8501`. To stop while retaining the named database volume, press `Ctrl+C` in the foreground Compose terminal or run `docker compose down`.

### 11.3 Run on the local prepared warehouse

For real project-generated scores, run the existing Day 2–8 notebook/workflows to materialize the warehouse before starting local FastAPI and Streamlit with the commands in the README. Compose uses its own named volume; it does not silently copy local generated data into the container.

### 11.4 GitHub workflow

Push a branch or open a pull request targeting `main`. The workflow then runs unit/integration checks and a separate Compose health/search smoke. The branch protection settings are repository administration; adding a workflow alone does not force all PRs to require it.

## 12. Notebook charts and how to read them

The Day 12 notebook uses 32 numbered code cells and has been executed successfully with 18 rendered Plotly figures. It builds interactive views for test coverage, test distribution, cohort size and churn prevalence, signup chronology, AP versus prevalence, capacity-slice lift reconstruction, model AP and lift targets, ranking metrics, gate attainment, Brier calibration, latency, API coverage, CI stages, architecture, NBA policy status, and a final metric scorecard. Each chart has an explanatory note and explicit units where applicable.

| Figure | Question | Interpretation rule |
| :--- | :--- | :--- |
| Test coverage map | Which layers have automated checks? | Test categories are a plan/traceability map; it is not line coverage. |
| Train/validation/test size bars | How many accounts are in each chronological cohort? | Each test row represents the saved signup-date cohort split. |
| Positive-label rate bars | How imbalanced are those cohorts? | Compare each prevalence with the overall test baseline; denominator is cohort clients. |
| AP model comparison | How did ranking AP compare across benchmark candidates? | Use a visible 0.72 target line; all test values sit below it. |
| Top-20% lift | Did high-score capacity ranking concentrate labels? | Compare to the 3x target and 1x no-lift reference. |
| AP versus ROC-AUC | Do threshold-free ranking measures tell the same story? | Both values are bounded metrics; PR relevance is stronger for rare positives. |
| Test prevalence reference | How does AP compare with a no-skill prevalence guide? | The prevalence guide is a reference, not a required model gate. |
| Gate scorecard | Which roadmap targets passed? | Red/false means unmet; it must not be rendered as a green success. |
| Calibration score chart | What did Day 5 calibrate achieve? | Brier improvement is separate from churn-ranking performance. |
| Latency chart | What were recorded local risk endpoint timings? | TestClient in-process timings do not represent a production network. |
| API/test map | Which endpoints are covered by tests? | It records coverage by behavior, not every code line or every concurrency case. |
| Pipeline Sankey | How do project layers feed the final interface? | Widths are a visual sequence, not measured data volume. |
| Day 8 policy summary | How many actions funded/deferred/rejected? | Scenario assumptions are not realized customer retention. |
| Demo acceptance checklist | Which pieces of the Day 12 demo path exist? | Checklist is delivery traceability, not a claim of deployment to public infrastructure. |

### Why use a chart for the failed AP target?

The horizontal target line makes the distance between the measured benchmark and roadmap target visible. It is better evidence than a badge that says “PR-AUC passed” without support. The accompanying text gives the test population, average precision values, and interpretation caveat.

### Why include an architecture flow visual?

Interviewers often ask how data and predictions reach the user. A flow visual rehearses the path from a database schema through SQL, model, API, and UI. It helps explain boundaries: the UI does not perform model training, and the API does not receive an exchange feed.

## 13. Observed results and honest gate status

| Measure | Recorded value | Target | Day 12 statement |
| :--- | ---: | ---: | :--- |
| Selected XGBoost test average precision | `0.2074` | Roadmap selected LightGBM AP `> 0.72` | Different model; value is recorded, not a target pass. |
| LightGBM class-weight test average precision | `0.1781` | `> 0.72` | Not met. |
| LightGBM top-20% lift | `1.1073x` | `> 3.0x` | Not met. |
| Test positive-label rate | `16.36%` | No numeric target | Required context for interpreting AP. |
| Day 5 calibrated Brier score | `0.1365` | `< 0.14` | Met in its held-out calibration experiment. |
| Day 9 local warmed lookup p95 | `8.57 ms` | `< 150 ms` | Met in process-local TestClient evidence; not a production SLA. |
| Day 12 Python tests | `15 passed` | Suite passes | Passed locally. |
| Compose configuration parse | Valid | Config parses | Passed locally; daemon was unavailable for local image startup. |

Metrics from different stages or targets should not be conflated. Brier score measures probability accuracy, average precision summarizes positive-class ranking, and p95 latency measures local request time. Passing one does not imply passing another.

## 14. Three-minute presentation and interview defense

### Timed project pitch

**0:00–0:25 — Problem and scope**  
“FinPulse AI is a synthetic-data portfolio project for identifying retail broking clients who may become inactive under a defined 30-day forward label. It connects SQL behavioral features, churn ranking, CLV, personas, SHAP, deterministic actions, and a two-view portal.”

**0:25–0:55 — Data and feature design**  
“Four related entities preserve client, holding, trade, and support grains. DuckDB builds one client row with 38 features. T0 is October 31, 2026; event features are bounded at T0, and the November label window remains outcome-only.”

**0:55–1:25 — Model evidence**  
“We benchmarked a weighted logistic baseline, LightGBM, and XGBoost using signup cohorts as an out-of-time proxy. The selected XGBoost test average precision is about 0.207; the LightGBM PR-AUC and lift targets were not met. The report preserves that result rather than presenting the roadmap target as achieved.”

**1:25–1:55 — Value and explanation**  
“Calibrated churn probability is combined with discounted 12-month brokerage CLV for brokerage-at-risk. PCA/GMM gives soft persona membership. TreeSHAP attributes the XGBoost raw margin additively; its bars are log-odds, not causal effects.”

**1:55–2:25 — Application**  
“FastAPI serves typed metrics and client-level explanation contracts. Streamlit has an executive cohort view and a client inspector with a SHAP waterfall and scenario slider. The offer simulator applies explicit assumptions and a deterministic budget policy; it does not dispatch an offer.”

**2:25–3:00 — Quality and next step**  
“Fifteen tests cover database constraints, cutoff rules, metric reports, APIs, UI interactions, and a clean demo bootstrap. Compose starts both services, and GitHub Actions builds and smoke-tests them. The next model step is to improve the label and feature signal, then validate across repeated temporal snapshots.”

### Interview questions to practice

1. **Why use a signup cohort split?** It holds out newer signup groups as a temporal proxy and avoids random mixing, but because all clients share one T0 it is not a full repeated-period backtest.
2. **What does AP mean at 16% prevalence?** It summarizes precision over recall for the positive class. A naive random ranking has AP near the positive prevalence, so compare model AP against that baseline and operational lift.
3. **Did the churn benchmark meet the PR-AUC gate?** No. The recorded LightGBM AP is about 0.178 and top-20% lift about 1.107, below targets 0.72 and 3.0. The report and tests preserve that truth.
4. **Why report both AP and ROC-AUC?** ROC-AUC compares positive/negative ranking pairs; AP emphasizes positive-class precision/recall under imbalance.
5. **What is the distinction between SHAP and a causal effect?** SHAP allocates model-output differences across features under an explanation convention; it does not estimate what would happen if we intervened on a feature.
6. **What does Docker Compose provide?** It defines local services, their commands, network, health dependencies, ports, and persistent storage in one versioned file.
7. **Why is the demo fixture separate from training data?** A clean repository omits generated data/model binaries. The fixture makes the UI explorable but is clearly identified as fixed synthetic presentation rows.
8. **Does CI deploy this application publicly?** No. It tests the repository and builds/runs a Compose smoke stack. Public deployment needs a target environment, registry, and credentials.
9. **What does the health check guarantee?** Only that the specified HTTP route returns successfully. It does not prove every endpoint, prediction, or model gate is valid.
10. **How would you improve model performance?** Validate label semantics and signal strength, use repeated time-window backtests, inspect leakage and cohort shift, tune models within train/validation only, and report uncertainty and capacity metrics.

## 15. Troubleshooting guide

| Symptom | Likely reason | First check |
| :--- | :--- | :--- |
| `docker compose` cannot connect to daemon | Docker Desktop/Engine is stopped or inaccessible | Start Docker Engine, then retry `docker info`. |
| Compose builds but API is unhealthy | Demo bootstrap/import failed or port is occupied | Run `docker compose logs api` and inspect the first traceback. |
| UI starts but charts show API errors | API hostname/health or endpoint mismatch | Check `FINPULSE_API_URL` is `http://api:8000` inside Compose and inspect API logs. |
| Bootstrap refuses to create a fixture | Volume contains tables but no `client_scores` | Inspect the volume before removal; the bootstrap intentionally refuses destructive replacement. |
| Tests say warehouse performance test skipped | Clean clone has no generated full data warehouse | This is expected; run data preparation workflows for the integration timing check. |
| PR-AUC target test is false | Recorded benchmark did not meet the roadmap threshold | Treat it as a measured model-development gap, not a pytest infrastructure failure. |
| Docker image cannot load LightGBM | Native OpenMP runtime missing | The Dockerfile installs `libgomp1`; inspect whether the intended image is being built. |
| Compose UI waits indefinitely for API | API health check is failing | `docker compose ps` and `docker compose logs api`; the UI waits on `service_healthy`. |
| Host cannot access app | Port binding or local firewall issue | Confirm ports 8000/8501 are free and use `127.0.0.1`. |

## 16. Day 12 boundaries and final handoff

1. The model benchmark's specified LightGBM PR-AUC and lift gates are **not met**.
2. The signup-date cohort split is an out-of-time proxy, not repeated T0 backtesting.
3. Compose's 16-row data is a deterministic interface fixture, not fitted model output or the full 15,000-client warehouse.
4. The GitHub workflow validates and smoke-tests; it does not publish a container image or deploy to a public cloud.
5. Docker configuration was parsed locally, but Docker Engine was not available for a local container build. The committed GitHub Actions job is configured to run that build and health test on GitHub.
6. Test count is not code coverage. Fifteen passing tests indicate the listed assertions passed, not that every branch or production condition has been tested.

### Final build map

```mermaid
flowchart LR
    A["Days 1–3<br/>Schema + SQL"] --> B["Days 4–6<br/>Churn + CLV + GMM"]
    B --> C["Days 7–9<br/>SHAP + NBA + API"]
    C --> D["Days 10–11<br/>Executive + RM UI"]
    D --> E["Day 12<br/>Tests + Compose + CI + demo"]
    E --> F["Next: repeated temporal model validation"]
```

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
