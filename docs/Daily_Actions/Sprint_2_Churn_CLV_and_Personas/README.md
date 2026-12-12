<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 📈 Sprint 2 · Churn, Brokerage CLV & Personas
### Days 04–06 · Turn point-in-time features into calibrated business priorities

<p>
  <img src="https://img.shields.io/badge/Sprint-2_of_4-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 2" />
  <img src="https://img.shields.io/badge/Days-04_to_06-7C3AED?style=flat-square" alt="Days 4 to 6" />
  <img src="https://img.shields.io/badge/Models-LightGBM_%2B_XGBoost-16A34A?style=flat-square&logo=scikitlearn&logoColor=white" alt="Churn models" />
  <img src="https://img.shields.io/badge/Status-Days_4--6_Built-16A34A?style=flat-square" alt="Days 4 through 6 built" />
</p>

---

</div>

## 🎯 Sprint Objective

Build a chronological signup-cohort churn benchmark, calibrate client risk probabilities, estimate expected 12-month brokerage, and create probabilistic client personas. A true outcome-period backtest needs multiple historical feature snapshots; the current Day 4 split is an account-cohort proxy.

## 🗺️ Day Index

| Day | Build focus | Planned evidence |
| :---: | :--- | :--- |
| **04** | Temporal split and imbalanced model benchmark | [Day 4 action log](./Day_04_Action_Log.md) · Logistic baseline, LightGBM/XGBoost, class weights versus training-fold SMOTENC |
| **05** | Probability calibration and 12-month brokerage CLV | [Day 5 action log](./Day_05_Action_Log.md) · isotonic calibration, discounted brokerage scenario, expanded notebook visuals |
| **06** | PCA and four-component GMM segmentation | [Day 6 action log](./Day_06_Action_Log.md) · 15,000 assignments in DuckDB; silhouette and BIC caveat documented |

## 🧠 Concepts to Cover

- Why accuracy can mislead when churn is a minority class.
- Precision-recall trade-offs and Recall@Top-20% as an RM-capacity metric.
- Chronological validation and avoiding resampling leakage.
- Calibration and the business meaning of probability-weighted brokerage CLV.
- PCA, Gaussian mixture distributions, soft assignments, BIC, and silhouette score.

## 🧰 Expected Artifacts

- `notebooks/03_churn_modeling_and_clv.ipynb`
- Model metrics JSON and serialized model artifacts under `models/`
- `notebooks/04_probability_calibration_and_clv.ipynb`
- `notebooks/05_gmm_personas.ipynb`
- Day 7 explainability and action policy continue in Sprint 3.
- `Day_04_Action_Log.md` through `Day_06_Action_Log.md`
- `COMMANDS_RUNBOOK.md` with commands verified during the sprint

Day 4 provides `src/ml/train_churn.py` and [`notebooks/03_churn_modeling_and_clv.ipynb`](../../../notebooks/03_churn_modeling_and_clv.ipynb). The benchmark uses chronological signup cohorts because the current warehouse contains one feature snapshot and one forward label month. See the [Day 4 action log](./Day_04_Action_Log.md) for the split limitation, algorithm math, metrics, and measured gates.

The measured LightGBM candidate reached 0.1781 average precision and 1.107x lift at the top-20% review capacity on the newest signup cohort, below the roadmap thresholds. The XGBoost class-weight candidate was selected among the boosted models at validation and scored 0.2074 test average precision with 1.285x lift. The report records these outcomes without tuning against the final cohort.

Day 4 commands are collected in [`COMMANDS_RUNBOOK.md`](./COMMANDS_RUNBOOK.md).

Day 5 adds [`src/ml/clv_engine.py`](../../../src/ml/clv_engine.py), an executed calibration and CLV notebook, and the detailed [Day 5 action log](./Day_05_Action_Log.md). On the held-out signup cohort, isotonic calibration reduced Brier score from 0.2398 to 0.1365, passing the requested `< 0.14` gate and beating the constant development-prevalence reference (0.1369). Brokerage-at-risk totals ₹23,200.02 under the documented 10% annual effective discount scenario. Average precision decreased slightly after isotonic calibration; the log records the ranking/calibration distinction and the single-snapshot cohort limitation.

Run the Day 5 module and notebook using the PowerShell commands in [`COMMANDS_RUNBOOK.md`](./COMMANDS_RUNBOOK.md).

Day 6 adds [`src/ml/segment_clients.py`](../../../src/ml/segment_clients.py), an executed persona notebook, a four-component GMM pipeline, and the detailed [Day 6 action log](./Day_06_Action_Log.md). All 15,000 clients are assigned to one persona and retain four soft membership probabilities in the DuckDB `client_scores` table. The sampled silhouette is 0.4101; BIC continues decreasing through `k=8`, so the report does not claim that four is BIC-optimal.

Run Day 6 after Day 5 using the commands in [`COMMANDS_RUNBOOK.md`](./COMMANDS_RUNBOOK.md).

## ✅ Sprint Gate

Day 4's roadmap ranking targets were not met. Day 5's Brier target below 0.14 and Day 6's silhouette reference above 0.35 were met. The four-persona choice is the roadmap's business taxonomy; BIC favors a larger tested component count. The churn cohorts remain a signup-date proxy, not a repeated outcome-period backtest.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
