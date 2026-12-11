<div align="center">
<p><img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FinPulse AI Machine Learning

<p>
  <img src="https://img.shields.io/badge/Workflow-Supervised%20Classification-2563EB?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Supervised classification" />
  <img src="https://img.shields.io/badge/Models-LightGBM%20%2B%20XGBoost-16A34A?style=for-the-badge" alt="LightGBM and XGBoost" />
  <img src="https://img.shields.io/badge/Imbalance-Class%20Weight%20%2B%20SMOTENC-7C3AED?style=for-the-badge" alt="Class weighting and SMOTENC" />
</p>
</div>

---

## Purpose

This package contains reusable training workflows for the FinPulse churn and client-value project. Day 4 starts with a binary classifier that ranks clients by their synthetic forward no-trade label.

## Day 4 workflow

| File | Responsibility |
| :--- | :--- |
| [`train_churn.py`](./train_churn.py) | Load the 38-feature DuckDB ABT, create signup-date cohorts, preprocess fields inside pipelines, compare logistic/LightGBM/XGBoost candidates, calculate capacity metrics, and save a metrics report plus fitted model. |

Run the module from the repository root:

```powershell
.venv\Scripts\python.exe -m src.ml.train_churn
```

## Evaluation contract

- `client_id`, `signup_date`, and `is_churned_30d` are not model predictors.
- Train, validation, and test cohorts follow signup-date order.
- Encoders, scalers, RFM rank references, and SMOTENC are fitted on development data only.
- Validation average precision selects the boosted model; the newest cohort is reserved for final evaluation.
- The JSON report records cohort boundaries, class prevalence, PR/ROC metrics, top-20% capacity metrics, package versions, and roadmap gates.

The current synthetic dataset has one feature observation date and one future label month. The signup-date split is an account-cohort temporal proxy; a multi-month backtest requires repeated historical snapshots.

---

<div align="center"><img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
