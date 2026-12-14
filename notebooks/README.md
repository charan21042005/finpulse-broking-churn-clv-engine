<div align="center">

<p align="center"><img src="../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 📓 FinPulse AI Data Science Notebooks

<p>
  <img src="https://img.shields.io/badge/Format-Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter notebooks" />
  <img src="https://img.shields.io/badge/Style-Step_by_Step-2563EB?style=flat-square" alt="Step by step" />
  <img src="https://img.shields.io/badge/Visuals-Matplotlib_%2B_Seaborn-0891B2?style=flat-square" alt="Matplotlib and Seaborn" />
</p>

---

</div>

## 📌 Purpose

This folder will hold the end-to-end visual data science and machine learning walkthroughs. Notebooks are the primary interface for data generation, exploratory analysis, feature validation, model comparison, CLV, segmentation, and explainability.

## 🗂️ Planned Notebook Sequence

| Notebook | Workflow | Stage |
| :--- | :--- | :---: |
| [`01_data_generation_and_eda.ipynb`](./01_data_generation_and_eda.ipynb) | Student-style generation walkthrough, table quality checks, 25 EDA panels, Pandera contracts, and DuckDB audits | **Day 2 complete** |
| [`02_sql_feature_engineering_eda.ipynb`](./02_sql_feature_engineering_eda.ipynb) | Student-style SQL CTE/window walkthrough, 38-feature ABT verification, RFM, and visual EDA | **Day 3 complete** |
| [`03_churn_modeling_and_clv.ipynb`](./03_churn_modeling_and_clv.ipynb) | Student-style supervised churn benchmark, chronological cohorts, class imbalance, PR metrics, and feature importance | **Day 4 benchmark complete; roadmap gates unmet** |
| [`04_probability_calibration_and_clv.ipynb`](./04_probability_calibration_and_clv.ipynb) | Isotonic calibration, discounted brokerage CLV, brokerage-at-risk, and nine diagnostic views | **Day 5 complete** |
| [`05_gmm_personas.ipynb`](./05_gmm_personas.ipynb) | Robust scaling, PCA, GMM model selection, four soft personas, 13 rendered charts, and persisted client scores | **Day 6 complete; BIC prefers larger k** |
| [`06_shap_explainability_and_nba.ipynb`](./06_shap_explainability_and_nba.ipynb) | TreeSHAP theory, 15,000 client explanations, held-out diagnostics, 12 visualizations, and local waterfall | **Day 7 complete** |
| [`07_nba_policy_and_roi.ipynb`](./07_nba_policy_and_roi.ipynb) | Deterministic rules, expected-value scenarios, SHAP/persona routing, budget guardrails, and 15 visualizations | **Day 8 complete; uplift is assumption-based** |
| [`08_fastapi_api_contracts.ipynb`](./08_fastapi_api_contracts.ipynb) | Typed REST contracts, live TestClient responses, cohort/client-risk analysis, scenario simulation, and 15 visualizations | **Day 9 complete; warm p95 8.57 ms** |
| [`09_executive_retention_dashboard.ipynb`](./09_executive_retention_dashboard.ipynb) | API-first Streamlit dashboard data walkthrough, signup cohort heatmap, persona/channel summaries, server-filter checks, and 12 Plotly visuals | **Day 10 complete** |
| [`10_client_risk_inspector.ipynb`](./10_client_risk_inspector.ipynb) | API-first client lookup, probability and value plots, GMM memberships, exact SHAP waterfall/additivity, action economics, and uplift sensitivity | **Day 11 complete** |
| [`11_delivery_quality_and_interview.ipynb`](./11_delivery_quality_and_interview.ipynb) | Executed, beginner-commented test strategy, signup chronology, AP baseline, capacity-slice lift reconstruction, calibration, API/CI architecture, latency, and 18 rendered Plotly visuals | **Day 12 complete** |

## ✍️ Notebook Conventions

- Follow the `INT234` reference style: numbered steps, plain readable code, and short explanations between analysis blocks.
- Show intermediate checks such as shape, sample rows, data types, and missing values.
- Use clear labeled Matplotlib, Seaborn, and Plotly visuals to explain findings.
- Fix and report random seeds; avoid duplicating reusable serving logic from `src/`.
- Do not calculate SQL-owned temporal features in Python.

## Day 2 result

The executed generation workflow produced 15,000 clients, 30,000 holdings, 93,776 historical and forward execution rows, and 8,000 tickets (146,776 rows total). Pandera validation passed, all child-table client keys matched, and the sampled 30-day inactivity label was 16.25%. The artifacts are generated locally and remain ignored by Git.

## Day 3 result

DuckDB now materializes `client_features_abt` with one row per 15,000 clients, 38 model features, and the separate forward label. The executed notebook verified zero NULL feature rows, exact 1–5 RFM score bounds, no point-in-time violations, and zero label mismatches.

## Day 4 result

The workflow compares logistic regression, LightGBM, and XGBoost using class weights or training-fold SMOTENC. The selected boosted model reached 0.2074 test average precision and 1.285x top-20% lift; the specified LightGBM thresholds were not met. Split boundaries and measured metrics are recorded in `models/artifacts/day04_churn_benchmark_metrics.json`; the notebook and action log explain the results and single-snapshot temporal limitation.

## Day 5 result

Isotonic calibration reduced held-out Brier score from 0.2398 to 0.1365, passing the requested `< 0.14` gate and the development-prevalence baseline. The notebook executed with no cell errors across nine code cells and rendered eight plot outputs. It shows calibration reliability and bin support, probability distributions, discounted cash flows, top brokerage-at-risk clients, portfolio risk concentration, value distributions, and discount-rate sensitivity. Average precision moved from 0.2049 to 0.1972, so improved probability quality should not be presented as an improvement in every ranking measure.

## Day 6 result

The executed Day 6 notebook created four GMM personas for 15,000 clients and persisted soft memberships, calibrated churn probability, brokerage CLV, and brokerage-at-risk to DuckDB's `client_scores` table. It runs 16 code cells and renders 13 chart outputs covering PCA, model-selection diagnostics, persona profiles, behavioral distributions, SIP participation, membership certainty, aggregate churn comparison, and brokerage-at-risk. The four-component silhouette was 0.4101, above the 0.35 reference. BIC continued to decrease through `k=8`, so the chosen four-group solution follows the roadmap taxonomy rather than the BIC minimum. The action log explains the trade-off, how to read each chart, feature derivations, PCA and GMM math, and limitations.

## Day 7 result

TreeSHAP explained the raw XGBoost margin for all 15,000 client rows and persisted the full encoded-feature contributions plus readable positive/protective drivers to DuckDB's `client_shap_explanations` table. The newest signup cohort contains 2,921 held-out clients and is used for population diagnostic charts. Maximum absolute additivity error was 0.0000011921, below the 0.0001 gate. The executed notebook includes 18 beginner-commented code cells and 12 chart outputs: global importance, beeswarm, source-feature dependence and outcome distributions, persona attribution heatmap, held-out label comparison, a local waterfall, additivity error, raw/calibrated score comparison, cohort attribution magnitude, and margin distributions. Explanations are in raw log-odds before Day 5 isotonic calibration; the action log explains the distinction and the underlying Shapley math.

## Day 8 result

The deterministic policy produced 15,000 client decisions and persisted them to DuckDB's `client_nba_recommendations` table. Under the current ₹500 scenario budget, 343 proposed actions were funded at an estimated cost of ₹499.92; 2,728 positive-net candidates were budget-deferred and 1,259 were rejected for non-positive scenario value. The resulting ₹1,137.04 expected net value depends on the report's explicit uplift and cost assumptions and is not measured retention or realized savings. The expanded executed notebook has 20 numbered, beginner-commented code cells and 15 visual outputs covering the original policy analysis plus decision funnel, funding-rate grid, uplift arithmetic, and candidate value-versus-cost views.

---

<div align="center"><img src="../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>

## Day 9 result

The executed API notebook inspects all five routes and renders 15 charts: a request lifecycle diagram, portfolio counts, cohort sizes and forward-label rates, one-client risk and value, local SHAP contributions, action statuses, scenario budget sensitivity, warmed latency, held-out score distributions, client CLV versus risk, cohort support, persona profiles, and budget/uplift sensitivity. It contains 21 numbered-comment code cells and 15 chart outputs. On the saved 15,000-client warehouse, 100 warmed `/clients/{client_id}/risk` TestClient requests measured p50 7.51 ms, p95 8.57 ms, p99 9.19 ms, and maximum 10.18 ms. Initial snapshot loading took 1162 ms and is reported separately. These timings do not include a production network.

## Day 10 result

The executive portal renders six API-backed KPI values, two server-backed filters, a one-window cohort heatmap, persona bars, and an acquisition treemap. The executed Day 10 notebook contains 16 numbered code cells and 12 interactive Plotly figures. Its API-first checks compare filtered and unfiltered cohort denominators and verify that impossible filters return an empty list cleanly. A Streamlit AppTest smoke check confirms six metrics, two selectboxes, and three charts render and that a changed channel reaches the API query parameters.

## Day 11 result

The client inspector provides bounded API search, calibrated probability and value cards, four soft GMM membership bars, a feature-level SHAP waterfall that preserves additivity, the saved NBA proposal, and an interactive budget/uplift scenario. The API reads all generated `shap__*` columns and safely quotes encoded feature names in DuckDB SQL. The Day 11 notebook contains 26 numbered code cells and 16 Plotly visuals covering probability, CLV/risk, persona uncertainty, local contribution direction, margin reconstruction, and scenario sensitivity.

## Day 12 result

The delivery pass adds 15 automated checks across schema constraints, SQL cutoff/leakage rules, model-report gate consistency, API/UI behavior, and a deterministic Compose demo fixture. The beginner notebook visualizes temporal cohort sizes, observed label prevalence, model average precision and top-20% lift against roadmap targets, latency, test coverage, and system architecture. The recorded selected XGBoost test average precision is 0.2074 and LightGBM average precision is 0.1781; the specified LightGBM PR-AUC and lift targets remain unmet. No metric is relabeled as a pass to satisfy the roadmap card.
