<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FINPULSE AI - DAY 11
## Client Risk Inspector, SHAP Waterfall & What-If Simulator
### From one API response to a careful relationship-manager decision

<p>
  <img src="https://img.shields.io/badge/Sprint-04_Dashboard-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 4" />
  <img src="https://img.shields.io/badge/Day-11_of_12-0891B2?style=flat-square&logo=googlecalendar&logoColor=white" alt="Day 11" />
  <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Explainability-SHAP-805AD5?style=flat-square" alt="SHAP explanations" />
  <img src="https://img.shields.io/badge/Charts-Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Service-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
</p>

---

</div>

## Table of Contents

1. [Day 11 at a glance](#1-day-11-at-a-glance)
2. [The business question and user journey](#2-the-business-question-and-user-journey)
3. [The model concepts from absolute scratch](#3-the-model-concepts-from-absolute-scratch)
4. [Probability, log-odds, and calibration](#4-probability-log-odds-and-calibration)
5. [SHAP mathematics and the waterfall](#5-shap-mathematics-and-the-waterfall)
6. [Persona membership, CLV, and brokerage at risk](#6-persona-membership-clv-and-brokerage-at-risk)
7. [Next-Best-Action and the what-if economics](#7-next-best-action-and-the-what-if-economics)
8. [Architecture and request journey](#8-architecture-and-request-journey)
9. [Files and code walkthrough](#9-files-and-code-walkthrough)
10. [Visual guide to the inspector](#10-visual-guide-to-the-inspector)
11. [Run the build](#11-run-the-build)
12. [Verification checklist](#12-verification-checklist)
13. [Known interpretation boundaries](#13-known-interpretation-boundaries)
14. [Spaced recall and interview practice](#14-spaced-recall-and-interview-practice)
15. [Day 12 handoff](#15-day-12-handoff)

---

## 1. Day 11 at a glance

| Roadmap item | Day 11 implementation |
| :--- | :--- |
| Objective | Let an RM find a scored client, inspect risk and value, read the local model explanation, and vary a retention-offer scenario. |
| Search | `GET /clients/search` returns at most 50 ID matches with a persona label and calibrated probability. |
| Client view | `GET /clients/{client_id}/risk` supplies the saved score, 12-month brokerage CLV, brokerage-at-risk, persona memberships, explanation, and action. |
| Explanation | DuckDB or cached CSV `shap__*` columns are returned as exact local contributions in XGBoost raw-margin/log-odds units. |
| Waterfall | Plotly starts at the stored base margin, adds the top 12 values and a sum of the remaining values, then ends at the model margin. |
| Scenario | `POST /simulate/nba` accepts a client ID, budget, and uplift multiplier; it reports the selected client's current allocation and portfolio totals. |
| UI | Streamlit searchable client inspector with a probability gauge, persona membership bars, SHAP waterfall, saved NBA card, and uplift sensitivity chart. |
| Validation | API contract assertions verify SHAP additivity and search/scenario responses; Streamlit AppTest checks charts, metrics, client selection, and posted controls. |
| Notebook | `10_client_risk_inspector.ipynb` walks through contracts and renders client, model, explanation, persona, value, and scenario visuals. |

### Day 11 files

| File | Job |
| :--- | :--- |
| [`src/ui/pages/2_Client_Risk_Inspector.py`](../../../src/ui/pages/2_Client_Risk_Inspector.py) | Day 11 Streamlit page; contains only presentation and HTTP calls. |
| [`src/api/main.py`](../../../src/api/main.py) | Bounded client search, exact SHAP response fields, and optional selected-client scenario details. |
| [`src/api/schemas.py`](../../../src/api/schemas.py) | Explicit Pydantic models for feature contributions, search results, and scenario client output. |
| [`src/api/repository.py`](../../../src/api/repository.py) | Loads all generated `shap__*` fields from the prepared DuckDB table or CSV cache. |
| [`tests/test_api.py`](../../../tests/test_api.py) | Checks exact values, additive reconstruction, client search, and selected-client simulation. |
| [`tests/test_day11_ui.py`](../../../tests/test_day11_ui.py) | Tests Streamlit rendering and verifies selected client/control values reach FastAPI. |
| [`notebooks/10_client_risk_inspector.ipynb`](../../../notebooks/10_client_risk_inspector.ipynb) | Numbered API-first educational analysis with interactive Plotly visuals. |

## 2. The business question and user journey

Day 10 answered portfolio questions: how large are the cohorts, what is their label rate, and how does the portfolio divide across segments? An RM often needs the next level of detail: **what should I review for this particular account, and what assumptions make an offer look worthwhile?**

The page follows that human workflow:

1. Type all or part of a client ID. The API returns a bounded set of matches, rather than sending all 15,000 rows to the browser.
2. Choose a result. The page requests that client's saved API risk response.
3. Read the calibrated probability and value measures before interpreting the explanation.
4. Inspect soft persona membership and the feature-level waterfall.
5. Read the already saved policy action and its budget status.
6. Change an uplift multiplier and budget. The API recomputes the deterministic scenario and returns both selected-client and portfolio outcomes.

The separation of responsibilities matters. Streamlit owns widgets and charts. FastAPI validates inputs and owns the response contract. The repository loads prepared artifacts. The UI does not train a model, query DuckDB directly, or silently invent missing values.

## 3. The model concepts from absolute scratch

### 3.1 What kind of machine learning project is this?

The churn component is **supervised binary classification**. “Binary” means the target has two values. “Supervised” means historical examples include both feature inputs and a target label, so a model can learn a mapping from client behavior to the chance of the defined future label.

For client *i*, the feature vector is `x_i = (x_i1, x_i2, ..., x_ip)`. It contains point-in-time fields such as trade frequency, inactivity, support escalation, tenure, or F&O behavior. The target `y_i` is 1 when the project-defined forward inactivity label is present and 0 otherwise. A fitted model produces a score `f(x_i)`, which is later mapped to a probability.

This is a **prediction** task. It estimates how similar a row's observed feature pattern is to patterns associated with the training label. Prediction alone does not say what intervention will change an outcome. That distinction becomes important when reading the offer slider.

### 3.2 What does “churn” mean here?

This project uses a single forward 30-day inactivity label after its observation cutoff. The label is not confirmed account closure. It does not mean the client left the broker, transferred assets, or permanently stopped investing. A high predicted probability means the model estimates a higher chance of this narrowly defined inactivity outcome under the synthetic project data.

### 3.3 Why gradient-boosted trees?

FinPulse Day 4 benchmarked boosted trees for tabular client features. A decision tree repeatedly asks questions such as “is recent trade count below a learned threshold?” Gradient boosting builds a sequence of trees; each new tree improves the current ensemble's fit to the training objective. The final raw score is the sum of the tree contributions plus a baseline term.

Tree ensembles can represent nonlinear thresholds and interactions without requiring every relationship to be manually specified. That flexibility is useful for tabular behavioral patterns, but it makes a single score harder to explain by reading model coefficients. The cached SHAP values provide a consistent additive attribution for an individual prediction.

### 3.4 Why do we need an out-of-time cohort?

Randomly shuffling rows can place later observations in training and earlier ones in test. In a time-dependent business problem that can create an overly optimistic estimate. FinPulse uses signup-time cohorts as its project split design. The individual client view consumes already saved predictions; it does not retrain or change that evaluation.

## 4. Probability, log-odds, and calibration

### 4.1 Raw margin is not a probability

Tree models often output an unconstrained real number called a **margin** or **logit**. It can range below zero or above zero. The logistic function transforms a raw margin `m` into a probability:

```text
p = 1 / (1 + exp(-m))
```

For instance, margin 0 maps to probability 0.5; a positive margin maps above 0.5; and a negative margin maps below 0.5. The inverse is log-odds:

```text
log-odds(p) = ln(p / (1 - p))
```

The SHAP source in this build explains the XGBoost raw margin. Day 5 separately applies isotonic calibration to the prediction probabilities. Isotonic calibration is a monotonic, data-fitted mapping that attempts to align predicted confidence with observed frequency on validation data. It can adjust probability values without changing the stored SHAP margin decomposition. Therefore, **the waterfall's y-axis is log-odds, while the gauge is calibrated percent**.

### 4.2 What does calibration mean intuitively?

Imagine 100 held-out clients each assigned a calibrated score around 0.20. If calibration is good for this population and time window, roughly 20 of those clients should have the defined label. It does not mean that a particular client has “20% of a churn.” It is a population-frequency interpretation of a probability estimate.

The project measured a held-out Brier score of 0.1365 after isotonic calibration versus 0.2398 before it. Brier score is the mean squared probability error:

```text
Brier = (1 / n) * sum((p_i - y_i)^2)
```

Lower is better for this metric. Calibration does not prove that the feature relationships are causal, that the future will match the validation cohort, or that an RM action will prevent inactivity.

## 5. SHAP mathematics and the waterfall

### 5.1 The simple additive promise

SHAP stands for SHapley Additive exPlanations. It connects a model prediction to a reference prediction by assigning each feature a contribution. For one client the local explanation has this form:

```text
model margin = base value + contribution_1 + contribution_2 + ... + contribution_p
```

The base value is a reference output for the explained model population/output. A positive contribution moves from the current running total toward a higher model margin. A negative contribution moves the running total downward. The final total should match the explained model output within floating-point tolerance.

The full cooperative-game Shapley value for feature *j* can be written:

```text
phi_j = sum over S not containing j of
        weight(S) * [f(S union {j}) - f(S)]
weight(S) = |S|! * (p - |S| - 1)! / p!
```

Here `S` is a subset of the other features and `f(S)` means the model evaluated with that subset present under the chosen missing-feature convention. The formula averages the feature's marginal change over possible feature orderings. TreeSHAP uses tree structure to compute an efficient exact attribution for supported tree outputs; we read the precomputed Day 7 results rather than recompute them in the web request.

### 5.2 How to read the bars

The waterfall begins at the base margin. Feature bars are relative changes from the current running level, not standalone scores. A red/upward bar adds a positive raw-margin contribution. A green/downward bar subtracts a contribution. The final dark total is the model raw margin. Positive contributions increase the model's raw churn score; they do not establish that the feature caused a client to become inactive.

The page displays up to twelve largest absolute contributions for readability. If there are more, it sums every hidden contribution into `All remaining features`. This preserves exact additivity while reducing visual clutter:

```text
sum(top displayed phi) + sum(hidden phi) = sum(all phi)
```

The caption separately reports the reconstructed margin and the stored Day 7 additivity error. API tests check the same relationship on the fixture.

### 5.3 Why not show SHAP as a percent?

The cached values explain a raw margin, not the calibrated probability. In general, adding a log-odds contribution and then applying a nonlinear sigmoid/calibration map is not the same as adding percentage-point changes. Displaying those bars as “percent risk” would imply incorrect units. The dashboard explicitly labels the waterfall as raw log-odds and keeps calibrated probability in a separate gauge.

## 6. Persona membership, CLV, and brokerage at risk

### 6.1 A GMM persona is probabilistic

Day 6 used PCA and a Gaussian Mixture Model to describe four behavioral groups. GMM models a distribution as weighted Gaussian components. For a client feature vector `x`, it estimates component responsibilities `gamma_ik = P(component k | x_i)`. These memberships sum approximately to 1.0 for a complete four-component response.

The API also has a winning persona name, which is the component with the largest responsibility. The bar chart shows all component scores because a winning label can hide ambiguity. A 0.40 / 0.35 / 0.15 / 0.10 membership is less certain than 0.90 / 0.04 / 0.03 / 0.03 even though both have a single winner.

### 6.2 What is brokerage CLV in this project?

Customer Lifetime Value is an estimate of future economic value. Here the project estimates **12-month brokerage value**, using prepared historical behavior and a discounted forward projection. It is a modeled value proxy, not the broker's full profit: it does not imply all service, exchange, tax, acquisition, or capital costs have been modeled.

### 6.3 Brokerage at risk

The project combines calibrated inactivity probability with 12-month brokerage CLV:

```text
Brokerage-at-Risk_i = P(label_i within the defined horizon) * Brokerage-CLV-12M_i
```

This is an expected-value-style ranking aid. If a client has 0.25 probability and INR 4,000 CLV, the scenario measure is INR 1,000. It is not a guaranteed loss and does not include the effect of an offer unless the policy scenario separately models that assumption.

## 7. Next-Best-Action and the what-if economics

### 7.1 A deterministic policy is not another ML model

The NBA engine maps saved risk, value, personas, and explanation summaries into a rule-based candidate action. It is deterministic: with the same input rows and policy rules, it gives the same proposal. The page displays the saved recommended action and status before opening a scenario.

### 7.2 Expected-value arithmetic

The scenario allocator uses assumed costs and a relative uplift parameter. For a client with baseline probability `p`, CLV `V`, action cost `C`, and relative retention uplift `u`, the simplified arithmetic is:

```text
assumed probability reduction = p * u
expected retained brokerage = (p * u) * V
expected net scenario value = expected retained brokerage - C
```

The implementation multiplies the stored uplift assumption by the UI multiplier and clips the result into the valid `[0, 1]` interval. It then re-evaluates candidates and applies the campaign budget allocator. The slider multiplier is a **sensitivity control**; it is not a causal uplift estimate learned from a randomized experiment.

### 7.3 Budget allocation and selected-client context

The API returns portfolio totals for the requested budget and one `client_scenario` result for the selected client. The selected client may be budget-deferred even though its own expected net value is positive: higher-ranked candidates may have consumed the shared budget. This is why the client scenario includes status and budget rank, while the page also reports portfolio-funded count, spend, and net scenario value.

The sensitivity curve issues five bounded scenario requests at multipliers 0.0, 0.5, 1.0, 1.5, and 2.0. The line shows the allocator's portfolio expected net scenario value for a fixed budget. It visualizes policy response to the assumption; it is not a forecast of observed campaign performance.

## 8. Architecture and request journey

```mermaid
sequenceDiagram
    actor RM as Relationship Manager
    participant UI as Streamlit Client Inspector
    participant API as FastAPI
    participant Repo as Cached DataSnapshot
    participant Policy as Day 8 Budget Allocator
    RM->>UI: Search a client ID prefix
    UI->>API: GET /clients/search?query=FP000
    API->>Repo: Filter cached score IDs; bound result count
    Repo-->>API: Matching IDs, personas, calibrated scores
    API-->>UI: Typed search response
    RM->>UI: Select one client
    UI->>API: GET /clients/{id}/risk
    API->>Repo: Read score, SHAP, persona and saved action maps
    Repo-->>API: One client's prepared payload
    API-->>UI: Typed risk response with exact SHAP rows
    UI-->>RM: Metrics, membership bars, SHAP waterfall and action
    RM->>UI: Change budget / uplift assumption
    UI->>API: POST /simulate/nba with selected client context
    API->>Policy: Recalculate copied proposal rows and allocate budget
    Policy-->>API: Portfolio aggregates and selected-client status
    API-->>UI: Typed scenario response
    UI-->>RM: Scenario cards and sensitivity visualization
```

The process cache makes client lookups dictionary-based after startup. Search still scans the in-memory IDs, which is appropriate for this bounded local synthetic project. A production deployment would normally use indexed database search, identity authorization, audit logs, role-based access, and a more deliberate cache-refresh strategy.

## 9. Files and code walkthrough

### 9.1 Repository and API contracts

`repository.py` inspects the available columns in `client_shap_explanations`, selects the standard summary fields, and includes generated columns beginning with `shap__`. It has a CSV-cache fallback. Prefix selection matters because the Day 7 generator stores one contribution column per encoded feature; a fixed small allowlist would discard the actual bars needed for exact reconstruction.

`schemas.py` defines `SHAPContribution`, whose value is explicitly named `contribution_log_odds`. The response type tells callers both what the number is and its unit. `ClientSearchResponse` bounds the dropdown payload. `NBASimulationRequest.client_id` is optional, preserving compatibility for Day 8 and Day 9 callers that only ask for portfolio totals. The response's `client_scenario` is likewise optional.

`main.py` adds a case-insensitive substring search over cached IDs, capped at 50 rows. The risk handler serializes all non-null `shap__*` fields. The simulation route copies saved recommendation rows, recomputes the assumption-based value, reruns allocation, and returns one selected-client row if requested. No scenario writes into DuckDB.

### 9.2 Streamlit page, numbered-comment style

The inspector uses numbered `# Step N:` comments to explain the order of work, with plain-language docstrings on helpers. This matches the earlier project scripts and notebooks: a beginner can identify the block's role before reading each operation.

1. **Steps 1-2:** imports and API helpers. Helpers make HTTP calls and propagate failures rather than quietly showing stale numbers.
2. **Steps 3-4:** search and selection. The UI only offers server-returned IDs and requests the matching risk contract.
3. **Steps 5-7:** metric cards, probability gauge, and soft membership bars. Titles and help text define units and interpretation.
4. **Step 8:** builds a sorted feature contribution frame and a Plotly waterfall. Hidden features are summed instead of discarded.
5. **Step 9:** presents the saved NBA proposal as policy output, with cost and scenario value.
6. **Steps 10-11:** exposes the budget/uplift controls and requests portfolio/selected-client results. The sensitivity chart compares multiple multipliers.
7. **Step 12:** repeats the scenario interpretation boundary at the end of the page.

Every bar/chart uses the selected client's API response or a scenario response. The page contains no fitted ML estimator and does not read the source warehouse.

### 9.3 Why use a bounded search route?

Sending the whole score table to a browser wastes bandwidth and exposes fields the UI does not need. `GET /clients/search` returns only ID, top persona, and calibrated probability for up to 50 matches. A typed, bounded response is easier to validate and keeps the data contract narrow.

## 10. Visual guide to the inspector

| Visual | Question answered | Reading guidance |
| :--- | :--- | :--- |
| Calibrated score gauge | What probability did the saved model estimate? | Read as the chance of the specific synthetic 30-day inactivity label, not account closure. |
| Persona membership bars | How strongly does this client match each GMM component? | Compare all component memberships; the largest is only the winning label. |
| SHAP waterfall | How did feature values move the tree model's raw margin from its reference? | Upward is higher raw score; downward is lower; units are log-odds, not percentage points. |
| Saved action cards | What did the deterministic policy recommend and what was its saved status? | “Funded” is a simulated budget outcome, not evidence an offer was sent. |
| Uplift sensitivity line | How does the policy's scenario net value change if an assumed uplift changes? | Compare the curve at fixed budget; it is a scenario, not measured causal response. |
| Sensitivity detail table | How many candidates were funded and how much budget was spent? | Use the table to see allocation changes that a net-value line alone can hide. |

### Chart design choices

- The gauge is suitable for one bounded probability and displays a numeric value alongside the arc.
- Horizontal bars make persona component labels easy to compare.
- A waterfall matches additive feature attribution: each bar starts at the previous running total.
- A line is appropriate for ordered sensitivity multipliers. The multiplier is numeric and fixed test points make the direction easy to inspect.
- Monetary units appear as INR, while the SHAP margin uses log-odds. Separate units prevent a common visual misreading.

## 11. Run the build

Open two PowerShell terminals in the project root.

```powershell
# Terminal 1: activate the project environment and serve the prepared-data API.
.venv\Scripts\Activate.ps1
python -m uvicorn src.api.main:app --reload
```

```powershell
# Terminal 2: activate the same environment and launch the two-page portal.
.venv\Scripts\Activate.ps1
streamlit run src\ui\app.py
```

Open the Streamlit URL printed in the terminal and choose **Client Risk Inspector** in its navigation. The API documentation is available at `http://127.0.0.1:8000/docs` while Uvicorn is running.

Set `FINPULSE_API_URL` if the API is not on the default local address:

```powershell
$env:FINPULSE_API_URL = "http://127.0.0.1:8000"
streamlit run src\ui\app.py
```

Run the focused checks and notebook from the project environment:

```powershell
python -m pytest tests\test_api.py tests\test_day11_ui.py -q
jupyter nbconvert --to notebook --execute notebooks\10_client_risk_inspector.ipynb --output 10_client_risk_inspector.executed.ipynb
```

## 12. Verification checklist

- [ ] `/clients/search` returns known IDs and respects its 1-to-50 result bound.
- [ ] Unknown IDs return a structured 404 from the risk and selected-client simulation routes.
- [ ] The risk response contains the full cached feature-contribution set where the artifact is available.
- [ ] `base_value_log_odds + sum(feature contributions)` agrees with `model_log_odds` within the recorded floating-point tolerance.
- [ ] Probability gauge is sourced from the calibrated probability field, not the raw margin.
- [ ] Scenario controls are included in the POST body and do not mutate the saved warehouse.
- [ ] Selected-client scenario status agrees with its allocation under the same budget and multiplier.
- [ ] AppTest confirms the client page renders without exceptions, shows chart components, and changes API calls when the client selection changes.
- [ ] Notebook executes against the available project warehouse and reports its figures from API-shaped responses.

## 13. Known interpretation boundaries

1. The dataset is synthetic, so the dashboard demonstrates an engineering workflow rather than validating real customer behavior.
2. “Churn” is the project-defined forward inactivity label, not account closure.
3. SHAP explains model behavior on the raw XGBoost margin; it does not identify causal customer motivations.
4. The calibrated probability belongs to the project label definition and validation population. Calibration can drift when behavior or data changes.
5. Brokerage CLV and brokerage-at-risk are project estimates and do not equal profit or a guaranteed loss.
6. Offer uplift and action costs are assumptions in a deterministic policy scenario. A real incremental treatment effect requires experimental or credible causal evidence.
7. A funded policy status is a simulation result. The application does not send a call, cashback, or client message.
8. The local demo does not include production identity, access controls, audit events, or distributed rate limits.

## 14. Spaced recall and interview practice

Try answering these aloud before reading the key idea:

1. **Why is the waterfall y-axis not labeled probability?** The saved SHAP values are additive contributions to the XGBoost raw margin. A nonlinear logistic/calibration mapping separates that margin from calibrated probability.
2. **What does a positive SHAP value tell you?** It moved this model output higher relative to the reference under the explanation convention. It does not prove a feature caused behavior.
3. **Why sum undisplayed SHAP features?** Dropping them would make the displayed final total fail to reconstruct the full model margin. Summing preserves the additive endpoint.
4. **Why show all GMM component memberships?** The hard winning persona hides uncertainty; soft scores reveal whether the client is clearly assigned or between components.
5. **Why does the simulator accept client ID and budget together?** Portfolio budget allocation can defer an individually positive candidate. The UI needs the selected client's allocation status in its shared budget context.
6. **What evidence would be needed to call offer uplift causal?** A treatment/control experiment (or justified causal design), clear treatment definition, outcome window, adequate sample, and uncertainty analysis.
7. **Why is the UI separate from the warehouse repository?** The API centralizes contracts and business logic; the UI stays a presentation client and can evolve without direct database access.

### Three-minute demo sequence

1. Start on the Day 10 executive page and state the synthetic label window.
2. Switch to Client Risk Inspector and search for a client ID.
3. Explain that the gauge is calibrated probability and the bars are raw-margin SHAP contributions.
4. Point out the additivity check and the soft persona memberships.
5. Read the saved recommendation, then change the uplift assumption and budget.
6. Explain that the selected client can be deferred by portfolio budget and the sensitivity curve is assumption-based.
7. Close with the next validation step: test coverage, reproducible setup, and a concise honest project demo.

## 15. Day 12 handoff

The two stakeholder workflows now exist: executive cohort/segment analysis and single-client risk inspection with SHAP and scenario controls. Day 12 should consolidate test and data-quality evidence, make setup reproducible from a clean checkout, inspect the app's failure states, and prepare a short demo that clearly labels synthetic outputs and scenario assumptions.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
