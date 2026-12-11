<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 📈 Sprint 2 · Churn, Brokerage CLV & Personas
### Days 04–06 · Turn point-in-time features into calibrated business priorities

<p>
  <img src="https://img.shields.io/badge/Sprint-2_of_4-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 2" />
  <img src="https://img.shields.io/badge/Days-04_to_06-7C3AED?style=flat-square" alt="Days 4 to 6" />
  <img src="https://img.shields.io/badge/Models-LightGBM_%2B_XGBoost-16A34A?style=flat-square&logo=scikitlearn&logoColor=white" alt="Churn models" />
  <img src="https://img.shields.io/badge/Status-Planned-64748B?style=flat-square" alt="Planned" />
</p>

---

</div>

## 🎯 Sprint Objective

Build an out-of-time churn evaluation, calibrate client risk probabilities, estimate expected 12-month brokerage, and create probabilistic client personas.

## 🗺️ Day Index

| Day | Build focus | Planned evidence |
| :---: | :--- | :--- |
| **04** | Temporal split and imbalanced model benchmark | Logistic baseline, LightGBM/XGBoost, class weights versus training-fold SMOTE |
| **05** | Probability calibration and 12-month brokerage CLV | Brier score comparison and per-client brokerage-at-risk calculation |
| **06** | PCA and four-component GMM segmentation | BIC/silhouette diagnostics, soft memberships, and persona profiles |

## 🧠 Concepts to Cover

- Why accuracy can mislead when churn is a minority class.
- Precision-recall trade-offs and Recall@Top-20% as an RM-capacity metric.
- Chronological validation and avoiding resampling leakage.
- Calibration and the business meaning of probability-weighted brokerage CLV.
- PCA, Gaussian mixture distributions, soft assignments, BIC, and silhouette score.

## 🧰 Expected Artifacts

- `notebooks/03_churn_modeling_and_clv.ipynb`
- Model metrics JSON and serialized model artifacts under `models/`
- `notebooks/04_gmm_personas_and_shap_xai.ipynb` (continued in Sprint 3)
- `Day_04_Action_Log.md` through `Day_06_Action_Log.md`
- `COMMANDS_RUNBOOK.md` with commands verified during the sprint

## ✅ Sprint Gate

Compare measured PR-AUC, recall capacity, and Brier score on the held-out time cohort. Document actual performance and calibration; specification values remain targets until achieved and verified.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
