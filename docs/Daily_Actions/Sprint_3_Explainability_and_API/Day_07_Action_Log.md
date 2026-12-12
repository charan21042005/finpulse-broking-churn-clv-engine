<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FinPulse AI · DAY 07
## SHAP Explainability & Human-Readable Churn Drivers
### From cooperative game theory to an audited client-level explanation

<p align="center">
  <img src="https://img.shields.io/badge/Sprint-03_Explain_%26_Serve-0284C7?style=for-the-badge&logo=gitbook&logoColor=white" alt="Sprint 3" />
  <img src="https://img.shields.io/badge/Day-07_of_12-0891B2?style=for-the-badge&logo=googlecalendar&logoColor=white" alt="Day 7" />
  <img src="https://img.shields.io/badge/Explainability-TreeSHAP-7C3AED?style=for-the-badge" alt="TreeSHAP" />
  <img src="https://img.shields.io/badge/Additivity-PASS-16A34A?style=for-the-badge&logo=checkmarx&logoColor=white" alt="Additivity check passed" />
</p>

---

</div>

## ðŸ“‘ Table of Contents

1. [Day 7 at a glance](#1-day-7-at-a-glance)
2. [Business problem and project connection](#2-business-problem-and-project-connection)
3. [Prediction, probability, and explanation from basics](#3-prediction-probability-and-explanation-from-basics)
4. [Shapley values from cooperative game theory](#4-shapley-values-from-cooperative-game-theory)
5. [TreeSHAP and the Day 5 model pipeline](#5-treeshap-and-the-day-5-model-pipeline)
6. [Log-odds, the additivity equation, and a worked example](#6-log-odds-the-additivity-equation-and-a-worked-example)
7. [Human-readable driver translation](#7-human-readable-driver-translation)
8. [Architecture and artifact flow](#8-architecture-and-artifact-flow)
9. [Python implementation walkthrough](#9-python-implementation-walkthrough)
10. [Notebook visualization guide](#10-notebook-visualization-guide)
11. [Measured verification](#11-measured-verification)
12. [Reproduction commands](#12-reproduction-commands)
13. [Limits, careful language, and responsible use](#13-limits-careful-language-and-responsible-use)
14. [Common troubleshooting](#14-common-troubleshooting)
15. [Spaced recall and interview practice](#15-spaced-recall-and-interview-practice)
16. [Day 8 handoff](#16-day-8-handoff)

---

## 1. Day 7 at a glance

| Roadmap card | Day 7 build and observed result |
| :--- | :--- |
| **Objective** | Explain each client row with local Shapley values and plain-language risk/protective drivers. |
| **Prediction being explained** | The Day 5 XGBoost model's raw margin, which is the tree's log-odds before isotonic calibration. |
| **Explainer** | SHAP `TreeExplainer` with tree-path-dependent feature perturbation. |
| **Population** | All 15,000 clients; the 2,921 most recent signup-cohort clients are separately identified as the untouched test cohort. |
| **Encoded model inputs** | 48 transformed columns produced by the existing training-only RFM ranker and preprocessing pipeline. |
| **Mathematical check** | `base_value + sum(SHAP values) = XGBoost raw margin` for each row within `1e-4`. |
| **Observed maximum error** | `0.0000011921`, substantially below the `0.0001` tolerance. |
| **Persistent output** | DuckDB table `client_shap_explanations`; complete local CSV and aggregate report under `models/artifacts/`. |
| **Learning outcome** | A feature-attribution explanation of model behavior, with score provenance and limits kept visible. |

> **Interpretation boundary:** a SHAP contribution explains how this fitted tree arrived at a score relative to its baseline. It does not prove a customer will churn, prove why a person behaved a certain way, or show that changing a feature will prevent churn.

## 2. Business problem and project connection

On Day 4 the project compared classifiers for the synthetic 30-day no-trade label. On Day 5 the selected XGBoost pipeline received isotonic calibration and a 12-month brokerage value scenario. Day 6 grouped clients by behavior. A model score and a persona name are useful for organizing work, but neither says which input fields pushed one client's tree score upward or downward. Day 7 adds that local explanation layer.

For a relationship manager, a useful explanation might say:

> “This client's tree score is higher than its baseline mainly because recent trading gaps are longer and F&O losses relative to deposits are elevated. Account tenure is pulling the score down.”

The statement describes model evidence. It is more useful than “risk score = 0.81” for reviewing the case, but it still does not establish that those facts caused the client to stop trading. The model learned associations in synthetic data, and interventions are not part of today's experiment.

### The exact target in this project

The binary label `is_churned_30d = 1` means that the client met the project's defined future inactivity proxy: no qualifying trade during the forward 30-day label period. It is not a verified account closure. SHAP explains the fitted classifier's score for that label definition.

### Where Day 7 sits in the pipeline

```mermaid
flowchart LR
    A[Day 3 client feature ABT] --> B[Day 4 fitted XGBoost pipeline]
    B --> C[Day 5 isotonic calibrator]
    B --> D[Day 7 TreeSHAP on raw tree margin]
    C --> E[Calibrated churn probability]
    D --> F[Per-feature log-odds contributions]
    F --> G[Top positive and protective drivers]
    E --> H[Later NBA and API]
    G --> H
    I[Newest signup cohort] --> J[Held-out diagnostic charts]
    J --> D
```

The calibrator is shown separately because it transforms the probability scale after the tree. TreeSHAP's exact additive property applies to the tree margin explained here; it does not automatically pass through a nonlinear calibration function.

## 3. Prediction, probability, and explanation from basics

### 3.1 What is a machine-learning prediction?

The Day 5 classifier is a **supervised binary classification model**. During training, it saw feature rows `x` and a binary target `y`. A row includes measures such as trading recency, turnover, F&O loss patterns, support activity, and profile categories. The target is one when the defined 30-day inactivity event occurred.

The trained pipeline is a function:

```text
features for one client  ->  model score  ->  predicted class or probability
```

XGBoost builds many decision trees in sequence. Each tree adds a correction to a running score. A single tree can create thresholds such as “days since last trade > threshold”; later trees refine the score for more combinations. The end result can rank or score clients well, but its many interacting branches are not naturally readable as one sentence.

### 3.2 A score is not automatically a probability

For a binary logistic objective, the tree first emits a **raw margin** `m`, also called a logit or log-odds score. The logistic function maps it to an uncalibrated probability:

```text
p = sigmoid(m) = 1 / (1 + exp(-m))
```

For example, `m = 0` maps to `p = 0.50`; a positive margin maps above 0.50; a negative margin maps below 0.50. The Day 5 isotonic model then applies a learned monotone mapping to the base probability. That is the calibrated probability used in the CLV and brokerage-at-risk workflow.

The distinction matters because “SHAP value = 0.2” has no direct meaning as a 20 percentage-point probability change in this notebook. The Day 7 contributions are in raw **log-odds units**.

### 3.3 Global importance versus local explanation

- **Global feature importance** summarizes model behavior across a population. Day 4's tree gain importance reports how a feature participated in splits.
- **Local explanation** describes one row's score relative to a baseline. Day 7's SHAP values can differ from client to client and can have either sign.
- **Global SHAP summary** aggregates the magnitudes and directions of local values across a selected cohort. It remains a summary of model behavior, not a causal ranking of business levers.

### 3.4 Feature contributions versus causal effects

A model contribution answers: “Under this model and this feature-attribution setup, how does this feature value allocate part of this row's score relative to the baseline?” A causal effect answers: “What would happen if we deliberately changed this feature or took an action?” The second question requires a causal design, a valid intervention, and appropriate assumptions. SHAP alone answers only the first.

## 4. Shapley values from cooperative game theory

SHAP abbreviates **SHapley Additive exPlanations**. Its foundation is a solution from cooperative game theory.

### 4.1 The players and the payout

Imagine a game in which:

- each model input feature is a **player**;
- a coalition `S` is a subset of features already known;
- the **payout** is the model output for the client under that known-feature setup;
- each Shapley value allocates part of the difference between a baseline payout and this client's payout.

The difficult question is how much credit one feature deserves when features can interact. SHAP averages that feature's marginal contribution over every possible order in which features could join the coalition.

### 4.2 The Shapley formula

For feature `j` among `M` features, its Shapley value is:

```text
phi_j = sum over S not containing j of
        [ |S|! (M - |S| - 1)! / M! ]
        * [ f(S union {j}) - f(S) ]
```

Where:

- `S` is a coalition that does not contain feature `j`;
- `f(S)` is the model output when the coalition's feature information is available under the explainer's missing-feature rule;
- `f(S union {j}) - f(S)` is feature `j`'s marginal contribution in that context;
- the factorial weight counts how often that coalition size appears across all feature orderings.

The averaging is important. A feature may help in one interaction and hurt in another. Its final attribution shares those effects across possible contexts rather than assigning all interaction credit to whichever feature happened to be evaluated first.

### 4.3 Four useful allocation properties

1. **Efficiency / additivity:** all feature values sum to the difference between this row's model output and the baseline.
2. **Symmetry:** features that contribute identically in every coalition receive equal credit.
3. **Dummy feature:** a feature that never changes the modeled output receives zero contribution.
4. **Consistency:** if a model change increases a feature's marginal contribution across coalitions, its attribution should not decrease.

TreeSHAP computes Shapley attributions efficiently for tree ensembles without enumerating every subset explicitly. A naive enumeration would consider `2^M` subsets; the tree-specific algorithm uses the structure of tree paths to calculate the values far more efficiently.

### 4.4 What does “missing” mean for a feature?

The formula needs a rule for evaluating a coalition that has not revealed every feature. Different explainers use different background distributions or path assumptions. Today's code sets `feature_perturbation="tree_path_dependent"`: missing-feature behavior follows the training counts along tree paths. This matches the fitted tree's structure and enables exact TreeSHAP for its raw output. It is a modeling assumption, not a universal definition of what a feature being unknown means.

## 5. TreeSHAP and the Day 5 model pipeline

### 5.1 Why explain the tree inside a pipeline?

The saved Day 5 object is not a bare XGBoost model. It is a calibrated wrapper around a scikit-learn / imbalanced-learn pipeline:

```text
raw 38-column ABT row
  -> TrainingCohortRFMRanker
  -> ColumnTransformer (numeric scaling + categorical one-hot encoding)
  -> XGBoost classifier
  -> isotonic probability calibration (Day 5 wrapper)
```

SHAP TreeExplainer specializes in the tree stage. To give it the correct input, Day 7 reuses the exact already-fitted training RFM ranker and column transformer, then passes the transformed matrix to the XGBoost tree. Reimplementing preprocessing by hand would risk explaining a different feature matrix than the one that produced the original prediction.

### 5.2 Why are there 48 encoded inputs rather than 38?

The ABT contract has 38 source feature columns. Numeric columns remain single columns after scaling. Four categorical source fields are one-hot encoded into indicator columns: a category like `kyc_segment = Equity_FnO` becomes a binary feature such as `categorical__kyc_segment_Equity_FnO`. These expansions produce 48 transformed tree inputs in this fitted model.

Scaling numeric inputs does not change which tree thresholds the fitted pipeline applies; the fitted pipeline is reused exactly. One-hot indicators make category membership machine-readable. For human-readable explanations, the implementation **adds contributions from a source categorical field's one-hot columns together** and prints the actual category value on that client row. This prevents a sentence from describing an absent category as though the client belonged to it.

### 5.3 Why raw tree margin?

SHAP TreeExplainer supports the model's raw additive output. For this XGBoost classifier, that is the raw log-odds margin. The isotonic calibrator learned a non-linear, piecewise mapping from base probability to calibrated probability using validation data. Applying that mapping after summing the tree contributions would not preserve a simple sum of the same feature attributions. Day 7 therefore makes the explained output explicit and also keeps the Day 5 calibrated scores available elsewhere in the project.

### 5.4 Test cohort versus all-client coverage

The workflow computes explanations for all 15,000 clients because the roadmap asks for per-client output. It marks each row with a score cohort role:

| Cohort role | Meaning for this model |
| :--- | :--- |
| `train_in_sample` | The base tree learned from these older signup cohorts. Their explanations describe fitted model behavior on seen rows. |
| `validation_in_sample` | The calibrator learned from this middle signup cohort. Tree explanations are from the fitted tree; Day 5 calibration also used these labels. |
| `test` | The newest signup cohort was reserved for final out-of-time evaluation and is the correct subset for held-out diagnostic charts. |

Computing all rows is useful for the later API and client inspector. It does not mean all explanations are independent test evidence. The notebook uses the untouched newest cohort for population-level evaluation visuals.

## 6. Log-odds, the additivity equation, and a worked example

### 6.1 The local explanation equation

For a client with `M` transformed tree features:

```text
raw_tree_margin(client) = base_value + phi_1 + phi_2 + ... + phi_M
```

`base_value` is the expected raw model output under the explainer's tree-path background convention. A positive `phi_j` moves the client's raw margin upward from the baseline; a negative `phi_j` moves it downward. This is a decomposition of one model score, not a decomposition of the client's real-world behavior.

### 6.2 A small worked numeric example

Suppose a made-up row has:

```text
base value                                +0.10 log-odds
longer time since last trade              +0.35 log-odds
larger F&O losses relative to deposit     +0.20 log-odds
long account tenure                       -0.15 log-odds
all remaining feature contributions       +0.05 log-odds
                                           ----------------
tree raw margin                            +0.55 log-odds
```

The check is `0.10 + 0.35 + 0.20 - 0.15 + 0.05 = 0.55`. Applying the logistic function to `0.55` gives an uncalibrated tree probability of about `0.634`. The SHAP values above still sum in log-odds space; they do not sum to `0.634` or to the later isotonic-calibrated probability.

### 6.3 The project's row-by-row check

For every client `i`, the implementation calculates:

```text
reconstructed_margin_i = expected_value + sum_j(SHAP_ij)
absolute_error_i = abs(reconstructed_margin_i - XGBoost_margin_i)
```

The run fails loudly if the maximum absolute error exceeds `1e-4`. This checks the actual array used for the per-client persisted output rather than inspecting only one example.

### 6.4 What the tolerance means

Floating-point arithmetic stores approximations of real numbers. Different summation orders can create tiny numerical differences even when the explanation is correct. The `1e-4` tolerance permits small rounding noise but rejects a meaningful mismatch. This run's maximum difference was `1.1920928955078125e-06`, roughly 84 times smaller than the threshold.

## 7. Human-readable driver translation

### 7.1 Positive and protective directions

The binary model's positive class is `is_churned_30d = 1`. A **positive raw-margin contribution** moves the model's underlying score toward that positive class. A **negative contribution** moves it away. The module stores two separate summaries:

- `positive_risk_drivers`: up to three largest positive source-feature contributions;
- `protective_drivers`: up to two largest negative source-feature contributions.

“Protective” is shorthand for a contribution that lowers this model's score for the defined label. It does not mean the feature protects a real person from churn.

### 7.2 Grouping and naming algorithm

The translation follows this sequence:

1. Read the fitted preprocessor's feature names so the labels match the tree's actual matrix columns.
2. Remove the ColumnTransformer prefix (for example, `numeric__` or `categorical__`).
3. Map the source name to a small business glossary (`days_since_last_trade` becomes “days since last trade”).
4. Group one-hot contributions back to their original categorical field.
5. Use the row's observed category value, such as `KYC segment (Equity_FnO)`, instead of naming a one-hot indicator that is zero for the row.
6. Sort source-field contributions by absolute magnitude and select up to three values of the requested sign.
7. Display the signed log-odds contribution so the reader can see direction and strength.

For numeric features the explanation shows a business label and signed attribution. For a later customer-facing explanation, include the client's actual numeric value, unit, transformation caveats, and appropriate formatting; do not expose a raw standardized value as a rupee amount.

### 7.3 Why choose three drivers?

Showing all 48 transformed inputs in a client card would overwhelm a reader. Three positive and two protective drivers offer a compact starting point while the full attribution table preserves every SHAP value for analyst inspection. These display limits are presentation settings, not a claim that other inputs had no effect.

### 7.4 Dynamic text is not a rule engine

Day 7 formats evidence into readable strings. It does **not** choose an offer, contact a customer, predict intervention success, or calculate return on investment. Those are separate Day 8 policy and value questions. Keeping attribution and action policy separate lets us change business rules without changing the explanation math.

## 8. Architecture and artifact flow

```mermaid
flowchart TD
    A[DuckDB client_features_abt] --> B[load_client_features]
    B --> C[Day 5 calibrated joblib]
    B --> D[signup cohort masks]
    C --> E[Reuse fitted RFM ranker]
    E --> F[Reuse fitted ColumnTransformer]
    F --> G[XGBoost base tree]
    G --> H[TreeExplainer raw margin]
    H --> I[48 SHAP values per client]
    I --> J[Additivity validation]
    I --> K[Aggregate one-hot at source-field level]
    K --> L[Plain-English driver strings]
    J --> M[client_shap_explanations table]
    L --> M
    D --> M
    M --> N[Notebook charts and future client API]
```

### Files built today

| File or table | Responsibility |
| :--- | :--- |
| [`src/ml/explain_shap.py`](../../../src/ml/explain_shap.py) | Reuses the trained pipeline, computes TreeSHAP, validates additivity, translates drivers, and persists outputs. |
| [`notebooks/06_shap_explainability_and_nba.ipynb`](../../../notebooks/06_shap_explainability_and_nba.ipynb) | Numbered, commented lesson with model theory, diagnostic charts, and held-out client examples. |
| `data/warehouse/finpulse_broking.duckdb` → `client_shap_explanations` | Queryable row-level attribution, translated drivers, target, and cohort provenance. |
| `models/artifacts/day07_client_shap_explanations.csv` | Complete local client-level explanation export; generated output. |
| [`models/artifacts/day07_shap_report.json`](../../../models/artifacts/day07_shap_report.json) | Versioned aggregate counts, test summaries, global attribution ranking, and math diagnostics. |
| [`docs/Daily_Actions/Sprint_3_Explainability_and_API/Day_07_Action_Log.md`](./Day_07_Action_Log.md) | First-principles theory, implementation notes, visual guide, and reproducibility instructions. |

## 9. Python implementation walkthrough

### 9.1 Imports, fixed settings, and glossary

The module imports `shap`, `numpy`, and `pandas` for the explanation operation, `joblib` for the fitted model, and DuckDB for persistence. `TOP_POSITIVE_DRIVER_COUNT = 3` and `TOP_PROTECTIVE_DRIVER_COUNT = 2` control only readable summary length. `ADDITIVITY_TOLERANCE = 1e-4` is a numeric verification gate. `FEATURE_LABELS` maps stable model column names to plain language; it does not alter any model feature or attribution.

### 9.2 `_model_parts`

The fitted object has wrapper layers. `_model_parts` follows `CalibratedClassifierCV.estimator.estimator` to reach the saved pipeline, then returns its already-fitted `rfm_rank`, `preprocess`, and `model` stages. This keeps explanation-time feature engineering aligned with Day 5 training. The calibrator itself is not used by TreeExplainer because today's additive output is the raw tree margin.

### 9.3 `_make_compatible_tree_explainer`

This environment stores a scalar XGBoost base score in a one-element array string (`[5E-1]`), while the installed SHAP model reader expects a scalar string. A narrowly scoped compatibility helper normalizes only a one-element serialized scalar while TreeExplainer is being constructed, then restores the original SHAP reader immediately. It does not change the fitted tree, its predictions, its feature data, or multi-value base-score formats. The actual margin additivity check is the safeguard that verifies the resulting explanation against the untouched fitted model.

### 9.4 `_explain_rows`

1. Pass raw feature rows through the saved ranker and preprocessor.
2. Obtain the 48 transformed feature names from `get_feature_names_out()`.
3. Construct `TreeExplainer` with `model_output="raw"` and tree-path-dependent perturbation.
4. Compute SHAP values; normalize the result shape for binary-classifier versions that return a class axis.
5. Read the expected/base value and obtain XGBoost's raw margin with `output_margin=True`.
6. Reconstruct each margin and enforce the maximum error threshold.
7. Group one-hot indicators to source fields and create positive/protective driver strings.
8. Return one row of readable metadata and one SHAP column for every encoded model input.

The implementation writes all 48 per-row contributions, not only the 6 values shown in the compact driver strings. This is important for charts, future audits, and later API responses.

### 9.5 `run_shap_workflow`

This is the end-to-end orchestrator. It loads the same ABT as training, derives chronological cohort roles, loads the saved Day 5 model, explains all rows, attaches client IDs and labels for analysis, and writes a queryable DuckDB table. It computes global mean-absolute attribution summaries on the newest test cohort so the report doesn't quietly mix training explanations into held-out evidence.

Mean absolute SHAP is calculated as:

```text
mean_abs_shap_j = (1 / N) * sum_i(abs(phi_ij))
```

The absolute value prevents positive and negative contributions from canceling. It answers “how much does this feature move scores on average in magnitude?” It does not retain direction, prove causal importance, or imply an operational lever.

### 9.6 `main`

The command-line entry point prints row counts, additivity diagnostics, and five example explanations. Full values remain in the CSV and DuckDB table. A reader can reproduce the data and see concise terminal evidence without printing every client row.

## 10. Notebook visualization guide

The notebook adds more than one way to inspect the same explanation logic. All population summaries intended as model-evaluation views use the newest signup cohort; a selected client waterfall demonstrates the local additive decomposition.

| Visualization | What to inspect | Correct interpretation |
| :--- | :--- | :--- |
| Test-cohort mean absolute SHAP bar chart | Largest average attribution magnitudes among 2,921 newest-cohort rows. | Relative model-score movement in this cohort; no direction and no causal meaning. |
| SHAP beeswarm summary | Each dot is a row; horizontal position is signed contribution and color encodes feature value. | Shows spread, direction, and heterogeneity; one feature can push different clients in opposite directions. |
| Feature value versus SHAP dependence scatter | How the selected feature's value relates to its local contribution. | Displays model association; patterns can reflect correlated inputs and tree thresholds. |
| Positive versus negative label attribution comparison | Mean signed SHAP by test target class for top features. | Descriptive separation on held-out rows; not proof that the feature caused the outcome. |
| Highest test-margin local waterfall | Baseline, largest row contributions, and final tree margin for one held-out example. | An auditable local decomposition; raw margin is not calibrated probability. |
| Additivity absolute-error histogram | Numerical difference for every explained row. | Values should lie below the configured tolerance; tiny values are normal floating-point error. |
| Raw margin versus uncalibrated probability | Relationship `sigmoid(margin)` and margin distribution. | A monotone transform; margins can be negative or positive while probability lies in `[0, 1]`. |
| Driver-direction balance | Counts of positive and negative top drivers in the test cohort. | A presentation-level summary; omitted lower-ranked contributions still exist. |

### How to read a SHAP beeswarm

Each row is a feature; each dot is a test client. The horizontal axis is a SHAP contribution in log-odds. Dots to the right push the underlying tree margin upward; dots to the left push it downward. Color indicates low-to-high feature value when supported by SHAP's plot. Wide horizontal spread indicates the feature's contribution varies across clients. A mixed color pattern can indicate non-monotonic behavior, interactions, or correlation with other features.

### How to read a waterfall

The waterfall starts from the base value and adds each feature's signed contribution until it reaches that client's raw model margin. Features near the top of the chart typically have the largest absolute effects for that one client. The client is selected from the held-out cohort for display; the chart is not a representative average client.

### Why show both a bar and a beeswarm?

The bar chart compresses each feature into one magnitude. The beeswarm preserves sign and distribution. A feature can rank highly in the bar while helping some clients and hurting others. Presenting both discourages the mistaken takeaway that global ranking implies one universal direction.

## 11. Measured verification

The workflow ran against the existing local warehouse and saved Day 7 outputs.

| Verification | Measured result | Meaning |
| :--- | ---: | :--- |
| Client rows explained | 15,000 | Full per-client output contract populated. |
| Newest signup test cohort | 2,921 | Used for held-out global visual diagnostics. |
| Positive / negative test labels | 478 / 2,443 | The test cohort contains both target values. |
| Fitted tree inputs | 48 | Encoded features matching the saved preprocessor. |
| Expected base value | `0.0170925874` log-odds | Tree-path-dependent expected raw output. |
| Mean absolute additivity error | `0.0000000776` | Mean row-level reconstruction difference. |
| Maximum absolute additivity error | `0.0000011921` | Less than `0.0001` tolerance; gate passed. |
| Highest listed test mean-absolute encoded contribution | KYC category `Full_Suite_MF`: about `0.0987` log-odds | Magnitude ranking for this fitted synthetic model, not a treatment recommendation. |

The run also produced a high positive-label average total absolute contribution of about `0.7267` and a negative-label value of about `0.6744` on the test cohort. These are summary magnitudes across all encoded inputs; they are not accuracy metrics. Model predictive performance remains the Day 4/Day 5 evaluation result.

## 12. Reproduction commands

Run in PowerShell from the repository root after completing Days 2–5:

```powershell
# Install project dependencies if this environment has not been prepared.
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Rebuild client explanations, run the additivity gate, and persist the DuckDB table.
.venv\Scripts\python.exe -m src.ml.explain_shap

# Execute the numbered learning notebook and save chart outputs into the notebook.
$env:JUPYTER_PATH = (Resolve-Path .venv).Path + "\share\jupyter"
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks/06_shap_explainability_and_nba.ipynb --output 06_shap_explainability_and_nba.ipynb --output-dir notebooks --ExecutePreprocessor.kernel_name=finpulse-ml --ExecutePreprocessor.timeout=1800

# Inspect the aggregate additive check and test-cohort explanation coverage.
.venv\Scripts\python.exe -c "import json; d=json.load(open('models/artifacts/day07_shap_report.json',encoding='utf-8')); print(d['client_count'],d['test_client_count'],d['diagnostics'])"

# Confirm every client appears once in DuckDB.
.venv\Scripts\python.exe -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb',read_only=True); print(c.execute('SELECT COUNT(*) rows, COUNT(DISTINCT client_id) clients, MAX(additivity_abs_error) max_error FROM client_shap_explanations').fetchone()); c.close()"
```

The workflow requires the Day 3 warehouse and the Day 5 calibrated model. `requirements.txt` already declares SHAP. In this environment SHAP 0.49.1 required the scoped scalar-base-score compatibility helper because XGBoost 3.2 stores the scalar in a one-element array representation.

## 13. Limits, careful language, and responsible use

- SHAP attributes the fitted model output; it does not explain a person's intent or establish causality.
- The tree margin is before isotonic calibration. Do not label the raw SHAP total as calibrated log-odds or convert each contribution independently to percentage points.
- Training and validation cohort explanations are not held-out estimates. Use `score_cohort_role` when analyzing explanations.
- Synthetic features and labels encode generator assumptions. A real brokerage model would need validated data definitions, governance, monitoring, and review.
- One-hot contributions are grouped for readable summaries; retain the full encoded attribution matrix for audit and visualization.
- Correlated features can share or redistribute attribution. A small SHAP value does not prove the feature is unimportant in another model or population.
- A positive contribution only raises the fitted score relative to the explainer baseline. It does not promise churn will happen.
- A risk-driver string is not a Next-Best-Action. A high-risk indicator does not say which contact or offer will help.
- The waterfall's selected row is illustrative, not representative. Population summaries should identify their cohort and aggregation rule.
- The compatibility helper is scoped to TreeExplainer construction and only converts a one-element JSON scalar representation. The row-level additivity assertion remains mandatory.

## 14. Common troubleshooting

| Symptom | Likely reason | Resolution |
| :--- | :--- | :--- |
| `Day 5 calibrated model not found` | The calibration step has not generated its fitted artifact. | Run the Day 5 workflow, then rerun Day 7. |
| `No module named shap` | Environment dependencies are not installed in the active interpreter. | Activate `.venv` and run the requirements install command above. |
| TreeExplainer cannot parse `[5E-1]` | XGBoost serialized its scalar base score as a one-element vector string, which this installed SHAP reader doesn't parse as a float. | The Day 7 helper normalizes this representation only while SHAP constructs its reader; verify the additivity gate after the change. |
| Additivity assertion fails | Feature transform order, output space, SHAP return shape, or library compatibility differs. | Confirm the fitted pipeline stages are used, compare the raw margin, and do not use calibrated probabilities for this raw-output explanation. |
| Feature labels appear unfamiliar | A preprocessor changed naming conventions or the model feature contract changed. | Inspect `get_feature_names_out()` and update the glossary without changing feature values. |
| Notebook charts look unlike the action log | The generated data/model version or dependencies changed. | Re-run the module, read the current JSON report, then execute all notebook cells from the top. |

## 15. Spaced recall and interview practice

1. What is a feature's marginal contribution in the Shapley-value formula?
2. Why does a Shapley value average across many feature coalitions?
3. What does the efficiency property guarantee for this row?
4. Why is TreeSHAP an appropriate algorithm for this boosted-tree model?
5. Why must the saved RFM ranker and column transformer be applied before explaining the tree?
6. Why does this implementation explain raw margin rather than calibrated probability?
7. What does a positive contribution mean for `is_churned_30d = 1`?
8. Why are one-hot contributions grouped back to a source category before writing text?
9. Why does full-population explanation not make every row held out?
10. Why is mean absolute SHAP different from directional impact?
11. What does the `1e-4` additivity tolerance protect against?
12. Why can't a risk driver tell a Relationship Manager which offer will work?

<details>
<summary>Check your reasoning</summary>

1. It is the change in model output when a feature joins one particular coalition of already-known features.
2. Feature effects can depend on context and interactions; averaging over orderings gives a fair allocation under the Shapley axioms.
3. The baseline plus every feature contribution equals the model output in the explained output space.
4. TreeSHAP exploits tree structure to calculate Shapley contributions efficiently and exactly for supported tree outputs.
5. Otherwise the tree would receive a different matrix from the one used at training and the explanation wouldn't match its real prediction.
6. The isotonic map is nonlinear, while TreeSHAP additivity is being checked in the tree's raw additive margin space.
7. It moves the underlying tree margin toward the positive class relative to the baseline, not a causal increase in real-world churn.
8. Otherwise a zero-valued one-hot category could be mislabeled as the client's actual category.
9. The model and calibrator learned from older and middle cohorts; those rows have different provenance from the untouched newest cohort.
10. Absolute values summarize magnitude and discard direction; signed SHAP is needed to see whether a contribution raises or lowers a score.
11. It allows tiny floating-point summation differences while failing a materially incorrect reconstruction.
12. Prediction evidence does not measure intervention effects, offer acceptance, or incremental benefit; those need policy design and evaluation.

</details>

## 16. Day 8 handoff

Day 8 will translate model evidence into a deterministic, human-reviewed Next-Best-Action policy. Keep action rules separate from TreeSHAP: SHAP reports how the current model assembled a score; NBA applies versioned business rules to risk, persona, value, and engagement signals. Day 8 must define eligibility, contact frequency, cost, expected value assumptions, and a reason for every recommendation. It must not claim an action reduces churn unless an experiment measures that effect.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
