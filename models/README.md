<div align="center">

<p align="center"><img src="../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🧠 FinPulse AI Model Artifacts

<p>
  <img src="https://img.shields.io/badge/Models-LightGBM_%2B_XGBoost-16A34A?style=flat-square&logo=scikitlearn&logoColor=white" alt="Churn models" />
  <img src="https://img.shields.io/badge/Explainability-SHAP-7C3AED?style=flat-square" alt="SHAP" />
  <img src="https://img.shields.io/badge/Status-Days_4--9_Built-16A34A?style=flat-square" alt="Days 4 through 8 built" />
</p>

---

</div>

## 📌 Purpose

Store model outputs produced by the notebooks, including serialized estimators and machine-readable evaluation summaries. Day 4 benchmarks churn candidates. Day 9 adds aggregate API latency evidence for the served client-risk route. Day 5 freezes the selected base pipeline, fits validation-only isotonic calibration, and calculates a discounted brokerage value scenario for held-out clients.

## 📦 Expected Artifacts

| Artifact | Contents |
| :--- | :--- |
| `churn_model_*.joblib` | Fitted model and calibration pipeline |
| `model_metrics.json` | Split definition, PR-AUC, recall, Brier score, and model metadata |
| `clv_parameters.json` | Documented assumptions for 12-month brokerage estimation |
| `persona_model_*.joblib` | Scaler, PCA transform, and GMM model |
| `artifacts/day04_churn_benchmark_metrics.json` | Signup-cohort boundaries, candidate validation/test metrics, package versions, and roadmap gate results |
| `artifacts/churn_model_day04.joblib` | Selected fitted preprocessing and churn-estimator pipeline, generated locally |
| `artifacts/day05_clv_report.json` | Calibration metrics and gates, 10% effective annual discount assumption, cohort sizes, and aggregate brokerage-at-risk checks |
| `artifacts/day05_calibrated_churn_model.joblib` | Locally generated fitted base model with isotonic calibration; ignored by Git |
| `artifacts/day05_test_brokerage_at_risk.csv` | Ranked synthetic test clients; generated locally and ignored by Git |
| `artifacts/day06_persona_report.json` | PCA variance, BIC/AIC/silhouette diagnostics, persona profiles, and persistence metadata |
| `artifacts/day06_persona_pipeline.joblib` | RobustScaler, PCA, four-component GMM, and persona-name mapping; generated locally |
| `artifacts/day06_persona_profiles.csv` | Mean/median behavioral profiles for the four personas; generated locally and ignored |
| `artifacts/day06_client_scores.csv` | Full synthetic client score export; generated locally and ignored |
| `artifacts/day07_shap_report.json` | Full-population SHAP additivity check, held-out cohort coverage, and mean absolute feature attribution summary |
| `artifacts/day07_client_shap_explanations.csv` | Complete 15,000-row attribution export; generated locally and ignored |
| `artifacts/day08_nba_report.json` | Versioned policy thresholds, cost/uplift assumptions, budget allocation, and scenario value totals |
| `artifacts/day08_nba_recommendations.csv` | Complete client-level proposal, final action, reason, economics, and budget status; generated locally and ignored |

## 🔐 Reproducibility

Every artifact should record the training cutoff, feature version, random seed, dependency versions, and evaluation cohort. Never commit credentials or real customer records alongside model files.

---

<div align="center"><img src="../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
