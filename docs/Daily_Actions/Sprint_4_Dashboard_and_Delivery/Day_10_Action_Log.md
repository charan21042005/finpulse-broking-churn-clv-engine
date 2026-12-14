<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FINPULSE AI - DAY 10
## Executive Retention & Cohort Analytics Dashboard
### From HTTP JSON to an interactive, decision-focused portfolio view

<p align="center">
  <img src="https://img.shields.io/badge/Sprint-04_Dashboard-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 4 dashboard" />
  <img src="https://img.shields.io/badge/Day-10_of_12-0891B2?style=flat-square&logo=googlecalendar&logoColor=white" alt="Day 10" />
  <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Charts-Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Data-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI data source" />
</p>

---

</div>

## Table of Contents

1. [Day 10 at a glance](#1-day-10-at-a-glance)
2. [Why an executive dashboard belongs here](#2-why-an-executive-dashboard-belongs-here)
3. [Dashboard and data concepts from zero](#3-dashboard-and-data-concepts-from-zero)
4. [How the UI, API, and warehouse fit together](#4-how-the-ui-api-and-warehouse-fit-together)
5. [Business definitions and mathematics](#5-business-definitions-and-mathematics)
6. [The Day 10 API contracts](#6-the-day-10-api-contracts)
7. [The Streamlit application walkthrough](#7-the-streamlit-application-walkthrough)
8. [Chart-by-chart reading guide](#8-chart-by-chart-reading-guide)
9. [End-to-end filter interaction](#9-end-to-end-filter-interaction)
10. [Code style and numbered comments](#10-code-style-and-numbered-comments)
11. [Reproduce the build](#11-reproduce-the-build)
12. [Verification and measured results](#12-verification-and-measured-results)
13. [Troubleshooting](#13-troubleshooting)
14. [Boundaries and interpretation limits](#14-boundaries-and-interpretation-limits)
15. [Spaced recall and interview practice](#15-spaced-recall-and-interview-practice)
16. [Day 11 handoff](#16-day-11-handoff)

---

## 1. Day 10 at a glance

| Roadmap item | Day 10 implementation |
| :--- | :--- |
| Objective | Build the first interactive stakeholder page for portfolio retention and cohort analysis. |
| UI framework | Streamlit multipage application launched from `src/ui/app.py`. |
| Chart library | Plotly Express figures embedded in Streamlit with hover details. |
| Data boundary | The page makes HTTP requests to the Day 9 FastAPI service. It does not query DuckDB or recompute ML outputs. |
| Executive measures | Scored clients, current-month active traders, synthetic portfolio-value/AUM proxy, forward-label rate, brokerage-at-risk scenario, mean calibrated score. |
| Interactive filters | Acquisition channel and most-likely GMM persona. Values come from the API. |
| Cohort view | Signup month by the one observed 30-day forward label rate, rendered as a one-column heatmap. |
| Segment views | Persona size and mean score; acquisition-channel composition; filter-aware cohort and persona summaries. |
| Artifacts | `src/ui/app.py`, `src/ui/pages/1_Executive_Retention.py`, Day 10 notebook, expanded API, tests, and this action log. |
| Reproduction | Start Uvicorn, then Streamlit. Run API/UI tests and execute `09_executive_retention_dashboard.ipynb`. |

### Files created or updated

| File | Responsibility |
| :--- | :--- |
| [`src/ui/app.py`](../../../src/ui/app.py) | Streamlit entry point and shared page configuration. |
| [`src/ui/pages/1_Executive_Retention.py`](../../../src/ui/pages/1_Executive_Retention.py) | Live KPI cards, server-backed filters, cohort heatmap, persona and channel charts. |
| [`src/api/schemas.py`](../../../src/api/schemas.py) | Typed AUM/activity fields and grouped-segment response models. |
| [`src/api/repository.py`](../../../src/api/repository.py) | Reads only selected prepared fields and calculates portfolio aggregates once. |
| [`src/api/main.py`](../../../src/api/main.py) | Exposes typed segment grouping and filtered cohort query parameters. |
| [`tests/test_api.py`](../../../tests/test_api.py) | Verifies AUM, activity, grouping, filters, and empty filter behavior. |
| [`notebooks/09_executive_retention_dashboard.ipynb`](../../../notebooks/09_executive_retention_dashboard.ipynb) | API-first walkthrough with twelve interactive Plotly figures, numbered code, and chart-by-chart interpretation notes. |
| [`docs/Daily_Actions/Sprint_4_Dashboard_and_Delivery/README.md`](./README.md) | Sprint status and Day 10 index. |

---

## 2. Why an executive dashboard belongs here

Days 1 through 9 created tables, features, model scores, client explanations, policy recommendations, and a REST API. Those components answer analytical questions, but executives need a compact view that helps them ask where the portfolio is concentrated and which groups may merit further review.

A dashboard is a **presentation layer**. It arranges information and interaction for a particular user. It should not quietly train a model, redefine churn, or calculate a second version of AUM. In this project:

1. The synthetic warehouse stores the prepared data products.
2. FastAPI owns public response definitions and aggregation behavior.
3. Streamlit requests those responses and presents them.
4. A person uses filters and charts to inspect the portfolio.

This separation gives each layer one main job. If the model or database changes, the UI can keep working as long as the API contract remains compatible. If a chart needs another measure, the service adds a field deliberately rather than having the page reach into internal tables.

The dashboard is an educational portfolio view. It is not a brokerage operations console and does not send offers, make trades, or contact a client.

---

## 3. Dashboard and data concepts from zero

### 3.1 What is a dashboard?

A dashboard is a screen that groups a small set of related measures and visual summaries. A useful dashboard starts from a question rather than a chart type. For example:

- How many scored clients are in this snapshot?
- How many had a trade in the prepared current-month field?
- Which signup cohorts have higher observed forward inactivity labels?
- How does the scored portfolio divide across behavioral personas and acquisition channels?

A KPI is a summarized value meant to answer one of these questions quickly. A chart adds shape, comparison, or distribution. Neither is automatically useful just because it is colorful. Every chart on this page has a title, units, data definition, and an interpretation note.

### 3.2 What does it mean for the UI to consume an API?

The browser-facing Python page sends an HTTP request such as `GET /metrics/executive`. The service returns JSON. A JSON object is a structured set of key/value pairs, for example:

~~~json
{
  "client_count": 15000,
  "active_trader_count": 4300,
  "total_aum_inr": 1250000000.0
}
~~~

The numbers above only illustrate JSON shape; the dashboard does not use them as mock data. Actual values are requested from the running local service. The page converts lists of response objects to a DataFrame only to make the rows convenient for plotting.

### 3.3 Why use a separate API process?

The API is the service boundary. It centralizes data access, filtering, validation, and definitions so another client (a future React UI, a notebook, or a command-line tool) can reuse the same contract. It also keeps the dashboard from depending directly on DuckDB internals.

The API is locally hosted with Uvicorn. The dashboard's HTTP client is `requests`. The default base address is `http://127.0.0.1:8000`; `FINPULSE_API_URL` can point the page to a different service address without editing its source.

### 3.4 What is a filter?

A filter chooses a subset of records for a question. Selecting an acquisition channel changes the cohort and persona summaries to include only matching clients. Selecting a persona adds a second condition. The page sends these choices as query parameters, for example:

~~~text
GET /cohorts/retention?limit=120&acquisition_channel=Organic&persona=SIP%20Investors
~~~

A filter is genuine when the rows returned by the server change. Merely changing a title or hiding bars on the frontend would make the screen look interactive without changing its analytical denominator.

### 3.5 What is a multipage Streamlit app?

Streamlit runs Python top-to-bottom whenever the user changes a widget. The sidebar selectboxes return current values. The page then makes fresh API requests with those values and renders the resulting charts. The file under `src/ui/pages/` is automatically discovered as a page beside `app.py`.

Streamlit is useful here because it lets a Python data-science project build a small interactive portal without a separate JavaScript build system. It is not the same as a custom React application: component control, multi-user architecture, and production deployment patterns differ.

### 3.6 Why Plotly?

Plotly represents a chart as a figure specification that Streamlit can render interactively. Hover tooltips reveal exact values without permanently placing every label on the chart. Plotly Express supplies concise chart constructors for bars, heatmaps, and treemaps. The same chart can be inspected in the browser and generated from the API-derived DataFrame.

---

## 4. How the UI, API, and warehouse fit together

~~~mermaid
flowchart LR
    U[Executive using page] --> W[Streamlit widgets]
    W -->|HTTP GET with filters| F[FastAPI route]
    F --> P[Pydantic response model]
    F --> C[Cached score snapshot]
    C --> D[(DuckDB prepared tables)]
    P -->|JSON| W
    W --> V[Plotly figures and KPI cards]
~~~

### Request lifecycle in plain language

1. The Streamlit page starts and requests executive metrics plus filter choices.
2. FastAPI receives each request and validates the query values.
3. The API repository loads the selected score fields from DuckDB in read-only mode and builds an in-process snapshot. Once prepared, later requests use the cache.
4. The API groups the cached rows according to the requested channel/persona and returns a Pydantic-validated response.
5. Streamlit parses JSON, places aggregate rows into DataFrames, and renders KPI cards and charts.
6. When a filter changes, Streamlit reruns the page and requests filtered data again.

A chart is not live merely because it has hover. Its values are live to the local API snapshot because the page fetches responses on each run. The API cache means edits to DuckDB do not automatically appear until the worker cache is cleared or the service is restarted.

---

## 5. Business definitions and mathematics

### 5.1 Scored clients

`client_count` is the number of rows in the prepared `client_scores` table that the API loaded. One row represents one synthetic client score. It is not the number of all real-world brokerage clients.

### 5.2 Active traders this month

The new `active_trader_count` is:

~~~text
active_trader_count = count(current_month_trade_count > 0)
~~~

This is a current-month activity indicator from the prepared feature row. It is not an account status. It should not be substituted for the forward inactivity label: one counts trades in the current feature period; the other indicates no qualifying trade during the separate future label window.

### 5.3 Portfolio value / AUM proxy

The API calculates:

~~~text
total_aum_inr = sum(portfolio_current_value_inr across scored clients)
~~~

The source feature is a synthetic portfolio current-value snapshot. The page calls it a **portfolio value / AUM proxy** because the project does not build a custody-grade holdings ledger or reconcile all client assets. It may reflect only generated holdings and the most recent modeled snapshot. A production AUM report would require a defined valuation timestamp, eligible asset coverage, deduplication, reconciliation, and operational controls.

### 5.4 Forward inactivity-label rate

For a selected set of clients:

~~~text
forward inactivity label rate = sum(is_churned_30d) / client_count
~~~

The project calls this a behavioral churn label for convenience, but the outcome means no qualifying trade during the specified 30-day window after the observation cutoff. It does not mean the account was closed. The API includes the label definition in its response.

### 5.5 Brokerage-at-risk scenario

At the client level, Day 5 defines:

~~~text
brokerage_at_risk_i = calibrated_churn_probability_i ? discounted_brokerage_CLV_12M_i
~~~

The portfolio executive measure sums this estimate over clients. It answers the question: how much modeled brokerage value is weighted by predicted inactivity probability? It does not represent recognized accounting loss or a guaranteed preventable amount. Calibration quality, future brokerage assumptions, and synthetic data design all affect it.

### 5.6 Persona and acquisition-channel summaries

For each segment, the API returns:

- `client_count`: rows grouped into that category;
- `forward_inactivity_label_rate`: mean of the binary forward label;
- `mean_calibrated_churn_probability`: average model probability;
- `total_brokerage_at_risk_inr`: sum of client scenario estimates.

The persona name is the maximum-probability GMM component for display. GMM itself gives soft memberships across groups. This view does not show every component membership for all clients, and it does not claim personas are permanent or causal.

### 5.7 A rate is an estimate with a denominator

A group label rate is a sample proportion. If `n` clients are in a cohort and `x` have the forward label, the observed proportion is `p_hat = x / n`. For example, 16 labels among 100 clients gives an observed proportion of `16 / 100 = 0.16`, or 16 percent.

If the rows were independent samples from a stable population, a rough standard error for a proportion would be:

~~~text
SE(p_hat) = sqrt(p_hat * (1 - p_hat) / n)
~~~

The expression gets smaller as `n` grows. This gives intuition for why we pair rates with cohort sizes: a fraction from 20 clients is usually more variable than the same fraction from 2,000 clients. We do not plot confidence intervals here because the synthetic data-generation process, client dependence, temporal selection, and label design need a careful inferential treatment first. Do not treat the formula alone as proof that observations meet those assumptions.

### 5.8 Predicted probability and observed label are different quantities

A calibrated churn probability is a model output: it estimates the frequency of the defined inactivity label for comparable cases. `is_churned_30d` is a saved binary outcome for an individual row. One is continuous and uncertain; the other is a recorded 0/1 label. They should not be used interchangeably.

The portfolio average probability and the portfolio observed label rate can be compared as broad diagnostics, but they need the same population and outcome window. Equality in one generated snapshot is not proof of calibration. Day 5 calibration plots and held-out scores provide more appropriate model-level diagnostics.

### 5.9 Choose a visual mark for the question

- A **bar chart** compares quantities on a shared scale. It is useful for persona sizes or channel risk totals.
- A **heatmap** uses color to compare values in a grid. The cohort chart has one outcome column, so it is intentionally a strip rather than a full time-since-signup triangle.
- A **treemap** uses tile area to show part-to-whole volume. It helps show channel mix, but humans compare lengths more precisely than irregular areas.
- A **bubble chart** uses position for two values and area for a third. Here cohort x-position is client count, y-position is label rate, and size also reinforces support.
- A **stacked bar** preserves a total while separating its parts. The label/no-label cohort chart makes the numerator and denominator composition visible.
- A **categorical heatmap** compares channel-persona intersections. Blank means no support, not a 0% rate.

Color is an additional encoding, not a substitute for labels. Hover text gives exact values, while titles and axis labels state the units. A red or green mark is not a judgment about an individual client.

### 5.10 Why the filter can change the apparent rate

The overall label rate is a weighted average of subgroup rates:

~~~text
overall rate = sum_g(n_g * p_g) / sum_g(n_g)
~~~

where `n_g` is the number of clients in segment `g` and `p_g` is that segment's rate. Filtering to one acquisition channel or persona changes both the subgroup mix and the denominator. Rates can therefore change even when no individual client's label changes. This is a composition effect, not a causal effect of a channel or persona.

### 5.11 Missing groups are not zero-valued groups

When no client matches a combination, the API returns no aggregate row. A 0% label rate would claim that clients existed and none had the label. An empty result says no evidence rows were available for the combination. Keeping those states separate prevents false visual certainty.

---

## 6. The Day 10 API contracts

### 6.1 `GET /metrics/executive`

The response now includes `active_trader_count` and `total_aum_inr` beside Day 9 measures. The repository reads `current_month_trade_count` and `portfolio_current_value_inr` when available and calculates both aggregate values once as part of the cached snapshot.

### 6.2 `GET /cohorts/retention`

Existing `limit` remains bounded from 1 to 120. Optional `acquisition_channel` and `persona` query parameters filter the scored rows before signup-month aggregation. If the combination has no clients, the route returns HTTP 200 with an empty `cohorts` list.

### 6.3 `GET /segments/distribution`

`grouping` can be `persona` or `acquisition_channel`. Optional `acquisition_channel` and `persona` filters select the input population. The response includes the full available values for both filters and grouped aggregate rows for the current selection.

### 6.4 Why return aggregates rather than all clients?

The page needs group totals, not client-level records. Aggregate responses reduce data transfer and avoid exposing unnecessary client identifiers. The client inspector will have its own lookup contract in Day 11. The dashboard asks only for measures required for its visual tasks.

### 6.5 Error behavior

- The Streamlit page reports when it cannot reach the API and shows the service exception details.
- A successful but empty filter returns empty arrays; the page displays a short empty-state message.
- The API returns a validation error for unsupported grouping values or invalid parameter lengths.
- The page never substitutes hard-coded portfolio metrics when the service is unavailable.

### 6.6 `src/api/repository.py`: prepare the data once

The repository reads selected columns from `client_scores`. A column allow-list is used to keep API responses narrow and predictable. The required Day 9 model fields still determine whether the service can build risk responses; Day 10 dashboard fields have safe fallback values for small older fixtures.

After reading the scores, the code performs these operations:

1. **Normalize optional columns.** A fixture that predates Day 10 receives an in-memory default for channel, current-month trade count, or portfolio value. DuckDB is not modified.
2. **Build a client map.** Each row becomes a plain Python dictionary keyed by `client_id`. The API's warm individual lookup avoids repeatedly searching the DataFrame.
3. **Calculate cohort rows.** `summarize_cohorts` drops records with no signup date, derives `YYYY-MM` from the signup date, groups rows by that value, sums the binary label, and divides by each group's count.
4. **Calculate active trader count.** Numeric coercion protects against nulls; `fillna(0)` treats a missing prepared trade count as no recorded trade; `.gt(0).sum()` counts rows with one or more current-month trades.
5. **Calculate portfolio value.** Numeric coercion and `fillna(0)` precede summation of `portfolio_current_value_inr`.
6. **Keep the response compact.** Aggregates are stored inside the cached `DataSnapshot`; each route returns only the model it needs.

The `.gt(0).sum()` expression works because Python/pandas treats `True` as 1 and `False` as 0 when summing a Boolean mask. This is a count of qualifying rows, not a sum of trade quantities.

### 6.7 `src/api/main.py`: accept filters and return contracts

FastAPI turns the function signature into a request contract. `Query(default=..., ge=..., le=...)` bounds the cohort limit. The `acquisition_channel` and `persona` parameters are optional strings. Unsupported segment grouping values fail validation before the handler runs.

For a filtered cohort request, the handler selects score records satisfying **both** chosen conditions. In set notation, a row is retained when:

~~~text
(channel is not selected OR row.channel equals selected_channel)
AND
(persona is not selected OR row.persona equals selected_persona)
~~~

It passes those rows to the same cohort summary function used for unfiltered groups. The segment route applies the same intersection, then groups by either persona or acquisition channel. That keeps aggregation behavior in the API while allowing Streamlit to choose the presentation.

Pydantic response classes validate that counts are non-negative, rates lie from 0 to 1, and money values are finite. The `SegmentDistributionResponse` also returns the filter vocabularies, so Streamlit options come from the service data instead of a copied list.

### 6.8 `tests/test_api.py`: prove the contract with a small fixture

The tests create a temporary DuckDB with three client scores and related explanation/recommendation rows. Day 10 adds current-month trade count, portfolio current value, and acquisition channel to this fixture. The contract check verifies:

- one out of three fixture clients is active this month;
- the three synthetic portfolio values sum to the expected total;
- persona segment counts reconcile to the three scored clients;
- filtering to a known channel preserves the matching cohort denominator;
- an impossible channel returns an empty list rather than raising an error.

A tiny fixture is useful because the expected numbers are hand-checkable. The real 15,000-client database is used by the other integration path for the warmed latency gate; a fixture alone cannot demonstrate behavior at the full local snapshot size.

---

## 7. The Streamlit application walkthrough

### 7.1 `src/ui/app.py`

This is the Streamlit entry point. `st.set_page_config` establishes page title, icon, wide layout, and sidebar behavior before rendering content. The file explains how to start API and UI processes. Streamlit discovers page scripts from the adjacent `pages/` directory.

### 7.2 `src/ui/pages/1_Executive_Retention.py`

#### Step 1: Imports and API address

The page imports Streamlit, requests, pandas, and Plotly. `FINPULSE_API_URL` configures the service address. The eight-second timeout prevents a silent indefinite wait when the service is stopped.

#### Step 2: One request helper

`get_api_payload` forms the URL, attaches optional query parameters, sets a timeout, calls `raise_for_status`, and parses JSON. A non-2xx response becomes a `requests.RequestException` and is shown as an error. Centralizing this behavior prevents each chart from handling transport in a different way.

#### Step 3: Initial request and empty states

The page requests `/segments/distribution` and `/metrics/executive`. The segment response gives real values for selectbox options. If either call fails, the page explains how to start the API and calls `st.stop()` to avoid rendering incomplete charts.

#### Step 4: Filters

The sidebar selectboxes contain `All` plus values returned from the API. Selected values are converted to query parameters. `All` is omitted instead of sent as a special server value.

#### Step 5: Filtered requests

Three endpoint calls retrieve cohort, persona, and acquisition-channel summaries using identical filter parameters. This keeps denominators aligned. The API, not Streamlit, does the filtering and grouping.

#### Step 6: KPI cards

`st.columns` creates a row of related metrics. Each `st.metric` displays an API value; help text explains the definition and limitations. INR and percentage formatting happens in presentation only. The numeric value itself comes from the response.

#### Step 7: Prepare chart rows

`pd.DataFrame` converts the list under `cohorts` or `segments` to columns. This is a display transformation, not a second model computation. If the API returns an empty list, the page uses a named empty state.

#### Step 8: Cohort heatmap

The page indexes the response by `signup_cohort` and plots one rate field. This creates a single outcome column. Its text above the chart explains why this is not a conventional month-since-acquisition retention triangle.

#### Step 9: Persona chart

Bar length represents clients. Color maps to mean calibrated score. Hover data includes observed label rate and brokerage-at-risk scenario. Sorting ascending lets the largest segment appear visually high in the horizontal layout.

#### Step 10: Channel treemap

Each tile area represents scored client count. Color represents forward-label rate. Hover adds score and risk context. Treemaps are useful for composition; they are less precise for comparing similarly sized rectangles, so the table/API is authoritative for exact values.

#### Step 11: Exact cohort table

An expander exposes counts, label totals, label rates, and the one-window retention proxy. Percentages are formatted for reading. Keeping denominators visible helps prevent a rate from being interpreted without sample size.

---

## 8. Chart-by-chart reading guide

| Visualization | Visual encoding | Question it helps answer | Main caution |
| :--- | :--- | :--- | :--- |
| Cohort heatmap | Signup month rows; one color cell for label rate | Which signup cohorts show higher or lower observed inactivity labels? | One outcome window only; not survival analysis. |
| Persona bar chart | Bar length is client count; color is mean calibrated score | How is the scored population divided across display personas? | Persona is a probabilistic clustering summary. |
| Acquisition treemap | Tile area is clients; color is forward-label rate | Which channels make up the scored population? | Size is volume, not channel quality or causal lift. |
| Cohort table | Counts and fractions | What denominator supports each heatmap cell? | Cohort differences are descriptive. |
| Channel risk ranking | Sum of brokerage-at-risk scenario by channel; color is label rate | Which channel has more aggregate modeled exposure? | Total depends on population size as well as client-level values. |
| Cohort outcome stack | Label counts and zero-label counts sum to cohort size | What numerator and complement produce the plotted rate? | Zero label does not prove verified activity. |
| Policy status bars | Number of saved clients in each final Day 8 status | How were saved proposals classified? | A funded scenario is not actual outreach or uplift. |
| Channel-persona heatmap | Cell color is label rate; text gives support count | How do two filters intersect in this snapshot? | Small intersections are unstable; empty means no rows, not zero rate. |

The notebook now has twelve Plotly figures. It adds teaching visuals alongside the three UI charts:

1. UI/API/warehouse request-path diagram.
2. Unit-normalized portfolio KPI comparison, with raw values labeled.
3. Cohort population support bars.
4. One-column cohort outcome heatmap.
5. Cohort rate versus support bubble chart.
6. Persona population and mean-score bars.
7. Acquisition-channel treemap.
8. A server-filtered persona chart proving that the chosen channel changes the population.
9. Channel brokerage-at-risk ranking, with population and label-rate context.
10. Stacked forward-label counts by signup cohort.
11. Saved policy status counts.
12. Channel-by-persona label-rate heatmap with the count for every intersection.

Every notebook chart is followed by an explanation that describes axes or marks and what conclusion is outside its scope.

---

## 9. End-to-end filter interaction

1. The user selects an acquisition channel in the sidebar.
2. Streamlit reruns the page and includes the selected string in `filter_parameters`.
3. The page sends that value to both `/cohorts/retention` and `/segments/distribution`.
4. The API filters cached score records and returns only matching aggregates.
5. Streamlit recreates the DataFrames and Plotly figures from those response rows.
6. If nothing matches, the API returns an empty list and the page shows ?No ... match?.

This is a server-side aggregation pattern. It keeps one definition of the label rate and grouping behavior in the backend. It also means each widget change sends new HTTP calls; a very large production app might add caching, request batching, pagination, and an explicit refresh cadence.

---

## 10. Code style and numbered comments

The Python files follow the numbered-step style used in the earlier project work:

- `# Step 1:` introduces imports or the initial setup purpose.
- `# Step 2:` introduces the next logical block.
- Comments explain a choice when the reason is not obvious from the code.
- Function docstrings state the responsibility in plain language.
- Variable names include the measure or unit when that avoids ambiguity.
- User-visible text explains what a number means and what it cannot establish.

The Streamlit page uses explicit `*_payload`, `*_frame`, and `*_figure` names so it is easier to follow JSON-to-chart flow. It does not add comments to every punctuation mark; beginner-friendly comments should explain intent rather than restate Python syntax. The notebook follows the same numbered coding convention.

---

## 11. Reproduce the build

Run commands from the repository root in PowerShell.

### 11.1 Install the declared project requirements

~~~powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Streamlit and Plotly are already declared under the dashboard dependencies in `requirements.txt`.

### 11.2 Run the API tests

~~~powershell
.venv\Scripts\python.exe -m pytest tests\test_api.py -q
~~~

### 11.3 Start the API

In terminal one:

~~~powershell
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
~~~

### 11.4 Start Streamlit

In terminal two:

~~~powershell
.venv\Scripts\python.exe -m streamlit run src\ui\app.py
~~~

The page opens at Streamlit's local URL. If the API uses a different host or port, set `FINPULSE_API_URL` before starting Streamlit:

~~~powershell
$env:FINPULSE_API_URL = "http://127.0.0.1:8000"
~~~

### 11.5 Execute the Day 10 notebook

~~~powershell
$env:PYTHONPATH = "."
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\09_executive_retention_dashboard.ipynb --ExecutePreprocessor.kernel_name=finpulse-ml --ExecutePreprocessor.timeout=300
~~~

The notebook uses the FastAPI `TestClient`, so it does not require a separate Uvicorn process. The Streamlit browser page does require the API process.

---

## 12. Verification and measured results

The local warehouse returned **15,000 scored clients**, **5,254 current-month active traders**, **INR 2,333,812,327.34 portfolio-value/AUM proxy**, **16.25% forward inactivity-label rate**, and **INR 115,417.51 aggregate brokerage-at-risk scenario** on the checked run. The cohort endpoint returned 49 signup-month groups. These numbers describe the current generated snapshot and may change if upstream synthetic data is regenerated.

| Check | Verified result |
| :--- | :--- |
| API metrics contract | Includes active trader count and total synthetic portfolio-value proxy. |
| Segment route | Returns grouped persona/channel aggregates and available filter choices. |
| Filtered cohorts | Channel/persona conditions change the aggregate denominator. |
| Empty selection | Returns an empty cohort list with HTTP 200. |
| API suite | 7 API checks pass, including the Day 10 metrics, segment and filter contract assertions. |
| Streamlit AppTest | 1 UI smoke test renders six metric cards, two selectboxes, and three Plotly charts; a selected channel is sent as an API query. |
| Notebook | Executes without cell errors; 16 numbered code cells render 12 Plotly figures with nearby interpretations. |
| Hard-coded portfolio values | None are used as data in the UI; labels and thresholds are definitions, not data. |

The API can be correct while the browser cannot reach it, so a local launch still requires both service and UI processes to be running.

---

## 13. Troubleshooting

| Symptom | Likely reason | What to do |
| :--- | :--- | :--- |
| Dashboard says API cannot be reached | Uvicorn is stopped or URL is wrong. | Start the API and inspect `FINPULSE_API_URL`. |
| 503 response | Required warehouse data is unavailable. | Check Day 6?8 tables and the API console. |
| KPI field missing | API/UI versions do not share the same contract. | Restart the API from the current source and inspect `/openapi.json`. |
| Dropdown has only `All` | Filter vocabularies are missing from the scores. | Check the saved `acquisition_channel` and `persona_name` fields. |
| Cohort chart is empty | The selected channel/persona combination has no clients. | Reset one filter; the empty state is expected behavior. |
| Filter changes nothing | Wrong query key or API is still serving old code. | Inspect the browser request and restart Uvicorn. |
| Plotly module error | Project environment is not the active interpreter. | Run Streamlit with `.venv\Scripts\python.exe`. |
| AUM looks too large or small | Synthetic values and unit conversion deserve inspection. | Compare `total_aum_inr` with the current-value source feature; do not rescale silently. |
| Label rate is mistaken for closed accounts | ?Churn? shorthand was read literally. | Read the response label definition: it is forward inactivity, not account closure. |
| Cohort visual expected multiple periods | The project does not persist repeated future outcomes. | Keep one-window visualization or create a valid multi-period label dataset in a later scope. |

---

## 14. Boundaries and interpretation limits

- The warehouse rows are synthetic.
- Current-month active trader is based on the prepared current-month trade count.
- Portfolio value is an AUM proxy based on the scored feature snapshot, not a reconciled custody statement.
- The forward outcome is a 30-day inactivity label, not confirmed account closure.
- Signup cohorts are descriptive and may differ in sample size and composition.
- The cohort heatmap has one outcome column; it is not a lifecycle retention matrix.
- Persona colors and labels describe a GMM result; they do not establish fixed customer types.
- Brokerage-at-risk inherits probability calibration and CLV assumptions.
- Acquisition-channel volume is not channel attribution or incremental marketing return.
- The Streamlit app has no user login, role permissions, production audit, or real customer data controls.
- This dashboard does not recommend a security, execute an offer, or contact a client.

---

## 15. Spaced recall and interview practice

1. Why does the Streamlit page call the API rather than load DuckDB itself?
2. What is the difference between a path parameter and a query parameter?
3. What exactly defines an active trader on this page?
4. Why is the current-value total described as an AUM proxy?
5. How is a forward inactivity label rate calculated?
6. What would be needed for a conventional cohort retention triangle?
7. Why does the cohort heatmap have only one data column?
8. How does a Streamlit widget cause updated data to appear?
9. Where does grouping logic live: the UI or the API?
10. What do the area and color encode in the acquisition treemap?
11. Why does GMM persona membership remain probabilistic?
12. Can channel size be interpreted as channel effectiveness? Why not?
13. Why should an API return an empty list instead of invented categories?
14. Which checks prove that a filter changed a denominator?
15. What additional evidence is required before publishing these metrics for real brokerage users?

<details>
<summary>Check your reasoning</summary>

1. It preserves a stable service boundary and avoids duplicated data logic.
2. A path parameter identifies a resource; a query parameter adjusts a request.
3. More than zero trades in the prepared current-month count field.
4. The generated snapshot is not a reconciled, complete custody AUM ledger.
5. Forward label count divided by clients in the relevant group.
6. Repeated, consistently defined outcomes at multiple months since signup.
7. Only one 30-day forward outcome window is available.
8. Streamlit reruns the script, sends new API query parameters, and redraws from the returned rows.
9. The API owns filtering and aggregation; the UI presents responses.
10. Area encodes client count; color encodes forward inactivity label rate.
11. A mixture model returns probabilities across components; the largest one is a display summary.
12. No. Volume lacks a causal comparison and may reflect different acquisition volumes or populations.
13. Empty results are valid and let the UI show a truthful empty state.
14. Compare filtered and unfiltered totals, verify selected rows, and test an impossible filter.
15. Validated real data, reconciled metric definitions, privacy/access controls, production monitoring, and suitability/legal approval for use.

</details>

---

## 16. Day 11 handoff

Day 11 can build the Relationship Manager client risk inspector using `GET /clients/{client_id}/risk` and `POST /simulate/nba`. The page should search by client ID, show probability separately from brokerage value, explain SHAP in its raw output space, display GMM membership, and label NBA calculations as scenario assumptions. It should share the same HTTP helper and API base URL configuration while keeping client-level details out of the executive aggregate view.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
