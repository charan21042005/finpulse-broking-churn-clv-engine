<div align="center">

<p align="center"><img src="../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🧠 FinPulse AI Model Artifacts

<p>
  <img src="https://img.shields.io/badge/Models-LightGBM_%2B_XGBoost-16A34A?style=flat-square&logo=scikitlearn&logoColor=white" alt="Churn models" />
  <img src="https://img.shields.io/badge/Explainability-SHAP-7C3AED?style=flat-square" alt="SHAP" />
  <img src="https://img.shields.io/badge/Status-Training_Planned-2563EB?style=flat-square" alt="Training planned" />
</p>

---

</div>

## 📌 Purpose

Store versioned model outputs produced by the notebooks, including serialized estimators and machine-readable evaluation summaries. Training and artifact persistence are planned; no trained FinPulse model is currently checked in.

## 📦 Expected Artifacts

| Artifact | Contents |
| :--- | :--- |
| `churn_model_*.joblib` | Fitted model and calibration pipeline |
| `model_metrics.json` | Split definition, PR-AUC, recall, Brier score, and model metadata |
| `clv_parameters.json` | Documented assumptions for 12-month brokerage estimation |
| `persona_model_*.joblib` | Scaler, PCA transform, and GMM model |

## 🔐 Reproducibility

Every artifact should record the training cutoff, feature version, random seed, dependency versions, and evaluation cohort. Never commit credentials or real customer records alongside model files.

---

<div align="center"><img src="../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
