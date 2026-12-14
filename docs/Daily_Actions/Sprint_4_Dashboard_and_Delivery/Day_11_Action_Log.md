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
15. [From the browser event to the final decision card](#15-from-the-browser-event-to-the-final-decision-card)
16. [Worked examples and unit checks](#16-worked-examples-and-unit-checks)
17. [Notebook visual lab and chart interpretation](#17-notebook-visual-lab-and-chart-interpretation)
18. [Code walkthrough at function level](#18-code-walkthrough-at-function-level)
19. [Verification evidence and troubleshooting](#19-verification-evidence-and-troubleshooting)
20. [Day 12 handoff](#20-day-12-handoff)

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

## 15. From the browser event to the final decision card

This section follows one complete interaction as if we were tracing it with a debugger. It is useful because a working chart can hide a broken contract. Following the same selected ID through the request path lets us check that every displayed quantity belongs to the same client and scenario.

### 15.1 Search is a small read operation

The Streamlit page starts with a text input. When the user types `FP000105`, Streamlit reruns the page with that widget value. The page calls `GET /clients/search` with the string as a query parameter and requests a maximum of 20 matches. FastAPI trims whitespace, uses a case-insensitive substring match against the cached identifier keys, sorts the matches, and returns only three fields per row.

That endpoint is a **read model**: its shape is designed for the UI search task, not as a general-purpose export. The limit is validated from 1 through 50 by FastAPI. The response has both `total_matches` and the bounded `clients` list: total tells the UI whether more results exist; the page only renders the bounded subset.

### 15.2 Selection resolves an ID to a full response

The visible dropdown label combines ID, persona, and probability for convenient disambiguation. The selected label maps back to the original API object, and its `client_id` is inserted into the risk route path. A 404 is a normal domain response when an ID was typed incorrectly or is no longer in the scored snapshot. The page catches a transport or HTTP exception and presents a helpful state rather than drawing a stale figure.

The response contains nested objects. `persona` groups a winning name and membership scores. `shap` groups availability, source, output scale, base and model margins, exact feature rows, and driver summaries. `next_best_action` groups the saved rule proposal and economics. Nesting gives one resource a coherent shape and keeps unrelated portfolio aggregates out of this endpoint.

### 15.3 The dashboard does presentation work

The page formats the API's numeric values. Formatting a float such as `0.173` as `17.3%` changes only its display, not its value. It uses INR formatting for money fields and labels SHAP contributions as log-odds. It does not multiply churn probability by CLV again; the API already returns the brokerage-at-risk measure.

This prevents two definitions of a measure from drifting. If the risk formula changes, the authoritative API response changes and every consumer can use that same field. A UI should not maintain its own private version of feature or business arithmetic.

### 15.4 What changes when a slider moves?

Streamlit reruns its script when a slider changes. The page sends the selected ID, current budget, uplift multiplier, and preview limit to `POST /simulate/nba`. Pydantic checks the request fields and bounds. The API then creates a fresh DataFrame copy from the saved recommendation rows; copying prevents one request's scenario edits from changing the cached snapshot used by another request.

The simulation route recalculates expected retained brokerage and net value under the requested assumption. It calls the existing deterministic budget allocator. The API returns two levels of result:

1. **Portfolio level:** candidate/funded/deferred counts, spend, remaining budget, retained-value scenario, and expected net scenario value.
2. **Selected-client level:** action, allocation status, estimated cost, expected retained brokerage, expected net scenario value, and budget rank.

This distinction explains a potentially surprising result: the selected client can show `budget_deferred` even if its own expected net value is positive. A shared budget is allocated across candidates; an individual value does not guarantee selection.

### 15.5 Why scenario calls should be treated as temporary

The API uses an in-memory copy and returns a response. It does not update the recommendation table, add a campaign event, or contact a client. When the page reruns, the scenario is calculated from the saved baseline proposals and new widget values. This makes the control reproducible and safe for exploration, but it is not an operational campaign launcher.

## 16. Worked examples and unit checks

### 16.1 Convert one raw margin to a probability

Suppose a tree model's raw margin is `m = 0.80`. The logistic transform is:

```text
sigmoid(0.80) = 1 / (1 + exp(-0.80)) = approximately 0.690
```

That is the uncalibrated probability corresponding to the raw margin under the logistic link. If the validation-fitted isotonic calibrator maps it to `0.63`, the served calibrated probability is 63%. The Day 11 gauge should display 63%. SHAP still sums to the margin `0.80`, because the stored feature attributions explain the raw tree output before this later calibration mapping.

The logit link is nonlinear. For example, adding `+0.2` raw margin to `0.0` changes sigmoid probability from 50.0% to about 55.0%, while adding `+0.2` to a margin of `2.0` changes probability from about 88.1% to 90.0%. The same margin contribution does not mean the same percentage-point change everywhere.

### 16.2 A small SHAP reconstruction

Assume the reference margin is `-0.20` and three features contribute `+0.50`, `-0.10`, and `+0.05`:

```text
base margin                  -0.20
recent F&O loss               +0.50
trade frequency               -0.10
support escalation            +0.05
                              -----
reconstructed raw margin      +0.25
```

The final model margin is `0.25`. Its logistic probability is about 56.2%, before calibration. A waterfall expresses the running sum in this order. Attribution values do not depend on the visual bar order; sorting by absolute magnitude is only a display choice.

### 16.3 Why aggregate hidden features by signed sum

Imagine the full SHAP values include twelve visible and forty hidden feature contributions. The waterfall must keep:

```text
base + sum(12 visible values) + sum(40 hidden values) = full model margin
```

Summing the forty **signed** values into one remainder bar preserves the endpoint. Summing their absolute values would not preserve the endpoint. Dropping the hidden group would also break additivity. The notebook separately uses absolute magnitude when ranking, because positive and negative effects should both count as large for display selection.

### 16.4 Brokerage-at-risk example

Suppose calibrated inactivity probability is `0.18` and estimated 12-month brokerage CLV is INR 2,500:

```text
Brokerage at risk = 0.18 * INR 2,500 = INR 450
```

This expected-value-style number is not a bill or certain future loss. It helps compare accounts on a common probability-times-value scale. The same probability for a client with INR 20,000 CLV would produce INR 3,600, which shows why probability alone is not a revenue prioritization rule.

### 16.5 Offer-scenario example with a budget gate

Assume the rule engine proposes a review costing INR 25. The saved relative uplift assumption is 0.20 and calibrated probability is 0.30. At multiplier 1.5:

```text
scenario uplift = 0.20 * 1.5 = 0.30
assumed probability reduction = 0.30 * 0.30 = 0.09
if CLV is INR 2,000, retained brokerage scenario = 0.09 * INR 2,000 = INR 180
net scenario value = INR 180 - INR 25 = INR 155
```

The `0.20` uplift is a configured assumption, not observed causal evidence. If this candidate is ranked after the budget is exhausted, the allocator still reports the client-level arithmetic but marks the action deferred. Status is a separate decision dimension from expected net value.

### 16.6 Units and basic invariants

| Field | Unit or range | Useful check |
| :--- | :--- | :--- |
| `calibrated_churn_probability` | probability `[0, 1]` | Must be between 0 and 1 inclusive. |
| `brokerage_clv_12m_inr` | INR, nonnegative project estimate | Must not be negative under the API schema. |
| `brokerage_at_risk_inr` | INR, nonnegative expected-value scenario | Usually equals calibrated probability times CLV, within rounding. |
| `contribution_log_odds` | signed raw-margin contribution | Can be positive or negative; it is not currency or percent. |
| `base_value_log_odds` | signed raw reference margin | Same model-output scale as each contribution. |
| `model_log_odds` | signed XGBoost raw margin | Base plus all contributions should reconstruct it. |
| `relative_uplift_multiplier` | scenario multiplier `[0, 5]` | 1.0 preserves the saved assumption, 0.0 removes its benefit. |
| `campaign_budget_inr` | INR, nonnegative | Funded cost total must not exceed it. |

## 17. Notebook visual lab and chart interpretation

The notebook contains numbered code cells and places interpretation notes beside the outputs. A useful habit is to read each chart title, axes, units, cohort/client population, and then the explanatory paragraph. Do not infer more than the chart measures.

### API and data-shape visuals

The opening cells show readiness and a sample of bounded client-search matches. These are not decorative charts: the result table establishes exactly what the UI receives and demonstrates that the search contract does not contain raw training features. The selected-client summary then shows the full nested payload in a beginner-readable series.

### Probability and value visuals

The gauge presents one calibrated score on a fixed 0–100% axis. The color bands are illustrative regions and are explicitly not policy thresholds. The value chart compares the client's CLV and brokerage-at-risk scenario. Because risk is calculated from probability times CLV, the two bars are mathematically related; the figure should not be described as independent measures.

The expanded comparison section samples clients until it has representatives from the available GMM personas. It adds:

1. A horizontal probability chart, which compares saved client scores without implying calibrated scores are rankings of guaranteed outcomes.
2. A CLV versus brokerage-at-risk scatter, where color identifies most-likely persona and point size encodes probability. Brokerage-at-risk is structurally related to both axes, so a rising pattern partly follows the formula itself.
3. A membership heatmap, which makes the four soft GMM component scores comparable across example clients. Each row should sum approximately to one when all components are available.

### Model-explanation visuals

The waterfall shows the additively ordered path from base to raw margin. The signed bar chart separates upward and downward local effects. The reconstruction comparison shows the full model margin beside the sum rebuilt from the base and all contributions. The SHAP magnitude chart ranks absolute effects and shows the cumulative share of total absolute attribution; it is a local explanation for the selected client and must not be presented as population-wide feature importance.

The margin-link plot places the raw margin on the x-axis and its sigmoid transform on the y-axis, then marks the client's raw-margin probability and separately calibrated probability. It teaches why the SHAP plot and probability gauge differ. The isotonic mapping may be a step-like empirical curve; a single client point cannot reveal the shape of that calibration function.

### Policy-scenario visuals

The existing uplift chart keeps the budget fixed while changing the assumed multiplier. Additional scenario charts vary budget at a fixed multiplier and show selected-client status/value across the multiplier grid. These visuals demonstrate allocator behavior: more budget can fund additional candidates, while larger assumed uplift can change eligibility and rank. They are not lift curves measured from actual treatment outcomes.

### Figure checklist

| Figure family | What it teaches | What it does not establish |
| :--- | :--- | :--- |
| Search-result and client summary | API response shape and client selection | General population quality by itself |
| Probability gauge and margin link | Probability scale versus raw-margin scale | Individual certainty or causal risk |
| CLV/risk bars and client comparison | Value-adjusted prioritization | Broker profit or guaranteed loss |
| Persona bars/heatmap | Soft clustering membership and overlap | Permanent demographic identity |
| SHAP waterfall/signed bars | Local model decomposition and direction | Causes of inactivity |
| Scenario lines/bars | Sensitivity to policy assumptions and budget | Real treatment effectiveness |

## 18. Code walkthrough at function level

### 18.1 API repository: why inspect the actual columns?

The SHAP artifact is wide: each feature contribution is stored in a column whose name begins with `shap__`. The repository asks DuckDB for the table's actual schema, selects known summary fields, and appends all columns with that prefix. It quotes each discovered identifier before placing it into the SELECT statement. This is essential because generated one-hot category names may contain punctuation such as hyphens. Quoting treats a feature name as an identifier instead of letting SQL interpret punctuation as an operator.

The CSV fallback reads the header first, selects the same wanted columns, and then loads only those columns. If a SHAP artifact is missing, the rest of risk data can still load; the response says that explanation is unavailable. This is a deliberate graceful-degradation contract: a cached probability is useful even if a local explanation file has been removed.

### 18.2 API model: make units part of the name

`SHAPContribution` pairs `feature_name` with `contribution_log_odds`. A generic field called `value` would force every consumer to guess its unit. Pydantic's `FiniteFloat` rejects infinity and NaN, while the `extra="forbid"` base class catches undeclared payload drift. `feature_contributions` has an empty-list default so older fixtures and unavailable explanations remain valid API objects.

`ClientSearchItem` intentionally omits CLV, trade history, support fields, and attribution data. The search endpoint returns enough to identify a row, and the user must explicitly select a client before receiving the detailed risk response.

### 18.3 API route: protect optional scenario context

The selected `client_id` field on `NBASimulationRequest` is optional so existing portfolio-only simulation callers remain compatible. The handler first runs the normal allocation over all candidates. Only after that does it look up the selected row in the allocated copy. Returning its actual post-allocation status is more informative than running an isolated one-client allocator, because the portfolio budget is shared.

### 18.4 UI helper functions

`get_api_payload` and `post_api_payload` centralize URL construction, timeout use, HTTP status handling, and JSON decoding. A timeout prevents the UI from waiting forever if the local API is down. `format_client_option` makes a readable dropdown caption while the dictionary maps that caption to the original `client_id`.

This helper layer also gives tests a narrow seam: AppTest replaces `requests.get` and `requests.post` with deterministic fake responses, so interface behavior can be checked without depending on a live server.

### 18.5 UI waterfall aggregation in order

1. Convert the returned contribution rows to a DataFrame.
2. Sort by absolute contribution magnitude, not signed contribution, so strong negative and positive values both appear.
3. Keep twelve rows for display and slice the remaining rows into a separate frame.
4. Begin with an absolute bar at the baseline margin.
5. Append each visible SHAP value as a relative bar.
6. Append the signed sum of hidden contributions if any remain.
7. Append a total bar using the stored model margin.
8. Recompute the sum from all exact API rows and show the reconstruction beside the stored additivity error.

The chart's visible bars and check use the same raw response values. The check is informative: it catches missing columns, accidental percentage conversion, and serialization issues before a user relies on the display.

### 18.6 UI sensitivity grid

The slider uses 0.1 increments from 0.0 to 2.0 to make interactive inspection practical. The chart uses a fixed five-point grid so the shape remains comparable after a rerun. Each point sends a fresh scenario request with identical budget and client ID; only the uplift multiplier changes. The detail table includes funded count and spend because net value alone can hide a different allocation mix.

## 19. Verification evidence and troubleshooting

### Completed checks

| Check | Result | Why it matters |
| :--- | :--- | :--- |
| API contract and scenario tests | 9 repository tests passed | Includes API fixtures, client search, exact SHAP reconstruction, UI state, and the local warehouse performance check. |
| Real warehouse client lookup | Passed | Exercises the wide generated SHAP schema and a scored client from the prepared data. |
| Streamlit AppTest | Passed | Confirms metrics and charts render, then checks that selecting another client sends its ID to the API. |
| Notebook execution | Passed | 26 numbered code cells executed with 16 Plotly chart outputs, including the expanded multi-client, margin-link, SHAP concentration, and budget-sensitivity visuals. |
| Python compile check | Passed | Confirms edited Python source parses and compiles. |
| Whitespace check | Passed | `git diff --check` found no patch whitespace errors. |

### Troubleshooting by symptom

| Symptom | Likely cause | Check or correction |
| :--- | :--- | :--- |
| Search shows no matches | Query prefix does not exist or search has whitespace | Try a shorter ID prefix; API matches IDs case-insensitively after trimming. |
| Page says API unavailable | Uvicorn is stopped, wrong URL, or API startup cannot read the warehouse | Open `/health`, inspect terminal output, and set `FINPULSE_API_URL` if needed. |
| Risk cards render but waterfall is absent | That client has no cached SHAP row or artifact is unavailable | Read the response's `shap.available`, `source`, and `message` fields. |
| DuckDB reports missing/invalid identifier | A generated feature column contains punctuation | Confirm discovered columns are double-quoted in the SHAP SELECT list. |
| Waterfall endpoint differs from stored margin | Contribution columns were omitted or altered | Compare count, raw values, `base + sum(phi)`, model margin, and additivity error. |
| Slider scenario returns 503 | Day 8 recommendation artifact is missing or incomplete | Run the policy preparation workflow and confirm its expected columns exist. |
| Client status is budget-deferred | Other candidates consumed the fixed shared budget | Increase the scenario budget or inspect the policy rank; do not infer that the client has negative net value. |
| Notebook imports fail | Kernel is not using the project root/environment | Launch Jupyter from the repository root using the `.venv` kernel and execute from top to bottom. |
| Notebook charts are blank | Plotly renderer or output state issue | Re-run the chart cells and confirm their input response/dataframe is non-empty. |

### Re-run commands

```powershell
# Run every current project test from the same virtual environment.
.venv\Scripts\python.exe -m pytest -q

# Compile the application and test modules to catch syntax/import parsing issues.
.venv\Scripts\python.exe -m compileall -q src tests

# Verify the committed patch has no trailing whitespace errors.
git diff --check
```

## 20. Day 12 handoff

The two stakeholder workflows now exist: executive cohort/segment analysis and single-client risk inspection with SHAP and scenario controls. Day 12 should consolidate test and data-quality evidence, make setup reproducible from a clean checkout, inspect both application failure states, make the notebook and environment setup straightforward for a new learner, and prepare a short demo that clearly labels synthetic outputs and scenario assumptions.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
