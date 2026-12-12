<div align="center">
<p><img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FinPulse AI Machine Learning

<p>
  <img src="https://img.shields.io/badge/Workflow-Supervised%20Classification-2563EB?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Supervised classification" />
  <img src="https://img.shields.io/badge/Models-LightGBM%20%2B%20XGBoost-16A34A?style=for-the-badge" alt="LightGBM and XGBoost" />
  <img src="https://img.shields.io/badge/Imbalance-Class%20Weight%20%2B%20SMOTENC-7C3AED?style=for-the-badge" alt="Class weighting and SMOTENC" />
  <img src="https://img.shields.io/badge/Segmentation-PCA%20%2B%20GMM-F97316?style=for-the-badge" alt="PCA and Gaussian mixture personas" />
</p>
</div>

---

## Purpose

This package contains reusable training workflows for the FinPulse churn and client-value project. Day 4 builds and compares binary classifiers for the synthetic forward no-trade label. Day 5 calibrates the selected model's probabilities and turns a trailing brokerage feature into an explicit discounted value scenario.

## Day 4 workflow

| File | Responsibility |
| :--- | :--- |
| [`train_churn.py`](./train_churn.py) | Load the 38-feature DuckDB ABT, create signup-date cohorts, preprocess fields inside pipelines, compare logistic/LightGBM/XGBoost candidates, calculate capacity metrics, and save a metrics report plus fitted model. |
| [`clv_engine.py`](./clv_engine.py) | Refit the selected estimator on training clients, fit isotonic calibration on validation only, evaluate the untouched test cohort, calculate 12-month discounted brokerage CLV and probability-weighted brokerage-at-risk, and write an aggregate JSON report. |
| [`segment_clients.py`](./segment_clients.py) | Build point-in-time F&O/SIP behavior features, apply signed/log compression, RobustScaler and 5-component PCA, compare GMM sizes with BIC/AIC/silhouette, score all clients, and persist persona memberships to DuckDB `client_scores`. |
| [`explain_shap.py`](./explain_shap.py) | Reuse the fitted Day 5 preprocessing and XGBoost tree, calculate TreeSHAP values for all clients, verify raw-margin additivity, translate local drivers, and persist `client_shap_explanations`. |
| [`nba_engine.py`](./nba_engine.py) | Join scores with local SHAP evidence, apply ordered client-level rules, calculate assumption-based action economics, allocate a finite budget, and persist recommendations plus a versioned report. |

Run the module from the repository root:

```powershell
.venv\Scripts\python.exe -m src.ml.train_churn
.venv\Scripts\python.exe -m src.ml.clv_engine
.venv\Scripts\python.exe -m src.ml.segment_clients
.venv\Scripts\python.exe -m src.ml.explain_shap
.venv\Scripts\python.exe -m src.ml.nba_engine
```

## Evaluation contract

- `client_id`, `signup_date`, and `is_churned_30d` are not model predictors.
- Train, validation, and test cohorts follow signup-date order.
- Encoders, scalers, RFM rank references, and SMOTENC are fitted on development data only.
- Validation average precision selects the boosted model; the newest cohort is reserved for final evaluation.
- The JSON report records cohort boundaries, class prevalence, PR/ROC metrics, top-20% capacity metrics, package versions, and roadmap gates.

The current synthetic dataset has one feature observation date and one future label month. The signup-date split is an account-cohort temporal proxy; a multi-month backtest requires repeated historical snapshots.

Day 5 uses a 10% effective annual discount-rate scenario and repeats trailing 365-day brokerage as twelve equal end-of-month cash flows. Brokerage-at-risk multiplies calibrated 30-day no-trade probability by this 12-month present value; it is a planning proxy, not an intervention-effect or survival model. See the Day 5 action log for equations, worked examples, metrics, and interpretation limits.

Day 6 assigns four probabilistic behavioral personas using five PCA components. It compares `k=2..8`; the four-component silhouette is 0.4101, while BIC is lowest at `k=8`. The workflow records that trade-off and marks rows `train_in_sample`, `validation_in_sample`, or `test` when attaching Day 5 scores to the full `client_scores` table.

## Day 8 decision policy

Day 8 uses a deterministic decision policy rather than fitting a new predictive model. Its uplift and action-cost settings are explicit scenario inputs; the aggregate report separates simulated funded spend from hypothetical totals. See the Day 8 action log and executed notebook for the beginner walkthrough, formulas, budget guardrails, and chart interpretations.

---

<div align="center"><img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
