<div align="center">

<p align="center"><img src="../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🧠 FinPulse AI Model Artifacts

<p>
  <img src="https://img.shields.io/badge/Models-LightGBM_%2B_XGBoost-16A34A?style=flat-square&logo=scikitlearn&logoColor=white" alt="Churn models" />
  <img src="https://img.shields.io/badge/Explainability-SHAP-7C3AED?style=flat-square" alt="SHAP" />
  <img src="https://img.shields.io/badge/Status-Day_4_Benchmark-16A34A?style=flat-square" alt="Day 4 benchmark" />
</p>

---

</div>

## 📌 Purpose

Store model outputs produced by the notebooks, including serialized estimators and machine-readable evaluation summaries. Day 4 writes a local fitted churn pipeline and a JSON benchmark report from the versioned training code and synthetic DuckDB warehouse.

## 📦 Expected Artifacts

| Artifact | Contents |
| :--- | :--- |
| `churn_model_*.joblib` | Fitted model and calibration pipeline |
| `model_metrics.json` | Split definition, PR-AUC, recall, Brier score, and model metadata |
| `clv_parameters.json` | Documented assumptions for 12-month brokerage estimation |
| `persona_model_*.joblib` | Scaler, PCA transform, and GMM model |
| `artifacts/day04_churn_benchmark_metrics.json` | Signup-cohort boundaries, candidate validation/test metrics, package versions, and roadmap gate results |
| `artifacts/churn_model_day04.joblib` | Selected fitted preprocessing and churn-estimator pipeline, generated locally |

## 🔐 Reproducibility

Every artifact should record the training cutoff, feature version, random seed, dependency versions, and evaluation cohort. Never commit credentials or real customer records alongside model files.

---

<div align="center"><img src="../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
