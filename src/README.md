<div align="center">

<p align="center"><img src="../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# ⚙️ FinPulse AI Application Source

<p>
  <img src="https://img.shields.io/badge/Language-Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Data_Access-DuckDB_SQL-FDE047?style=flat-square&logo=duckdb&logoColor=black" alt="DuckDB SQL" />
  <img src="https://img.shields.io/badge/Structure-API_%2B_UI-0891B2?style=flat-square" alt="API and UI" />
</p>

---

</div>

## 📌 Purpose

`src/` contains reusable Python components for application serving. Notebook experiments live in `notebooks/`; put shared backend/UI logic here only when it prevents duplicated production behavior.

## 🗂️ Modules

| Path | Responsibility | Guide |
| :--- | :--- | :--- |
| [`config.py`](./config.py) | Repository paths, observation cutoff, label horizon, and seed | — |
| [`sql/`](./sql/README.md) | Relational DDL and SQL analytical views | [SQL guide](./sql/README.md) |
| [`api/`](./api/README.md) | Typed FastAPI contracts and endpoints | [API guide](./api/README.md) |
| [`ui/`](./ui/README.md) | Streamlit portal and page-level workflows | [UI guide](./ui/README.md) |
| [`ml/`](./ml/README.md) | Reusable churn model training and evaluation | [ML guide](./ml/README.md) |

## 🧭 Engineering Rules

- Keep business constants in `config.py` and temporal transformations in SQL.
- Keep API payloads typed and stable for the UI.
- Keep client actions deterministic and explainable.
- Validate changes against the project contracts in [`docs/`](../docs/README.md).

## Machine learning

- [`ml/train_churn.py`](./ml/train_churn.py) loads the Day 3 ABT, creates chronological signup-date cohorts, compares a logistic baseline with weighted and SMOTENC LightGBM/XGBoost pipelines, and writes a metrics report.
- The student notebook is [`notebooks/03_churn_modeling_and_clv.ipynb`](../notebooks/03_churn_modeling_and_clv.ipynb).
- The current single-snapshot warehouse supports a signup-cohort holdout, not a multi-month outcome-time backtest.

---

<div align="center"><img src="../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
