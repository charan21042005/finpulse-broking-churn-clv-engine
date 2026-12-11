<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🏗️ Sprint 1 · Broking Data & SQL Warehouse
### Days 01–03 · Establish the relational and point-in-time data foundation

<p>
  <img src="https://img.shields.io/badge/Sprint-1_of_4-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 1" />
  <img src="https://img.shields.io/badge/Days-01_to_03-7C3AED?style=flat-square" alt="Days 1 to 3" />
  <img src="https://img.shields.io/badge/Stack-DuckDB_%2B_SQL-FDE047?style=flat-square&logo=duckdb&logoColor=black" alt="DuckDB SQL" />
  <img src="https://img.shields.io/badge/Status-Day_1_Scaffold-0891B2?style=flat-square" alt="Day 1 scaffold" />
</p>

---

</div>

## 🎯 Sprint Objective

Build the data backbone for FinPulse AI: a normalized four-table broking schema, realistic synthetic records, and point-in-time client features computed in DuckDB SQL.

## 🗺️ Day Index

| Day | Build focus | Planned evidence |
| :---: | :--- | :--- |
| **01** | Repository scaffold and relational schema | [Day 1 action log](./Day_01_Action_Log.md) · Four tables, keys/checks, and successful schema creation in a fresh DuckDB database |
| **02** | Synthetic data generation and visual EDA | At least 100K linked records, data-quality checks, and documented plots |
| **03** | SQL feature pipeline and RFM | CTE/window feature query, ABT checks, and cutoff leakage verification |

The Day 1 action log is complete. Logs and the command runbook for Days 2–3 will be added as those builds are developed. The Day 1 scaffold and four-table schema have been executed and verified in DuckDB 1.5.6; the generated database contains the empty schema, with synthetic record generation scheduled for Day 2.

## 🧠 Concepts to Cover

- Entity grain, primary keys, foreign keys, and domain constraints.
- Indian retail broking activity: holdings, NSE/BSE executions, F&O P&L, margin events, and support interactions.
- SQL window functions such as `LAG` and `NTILE` for temporal gaps and RFM ranks.
- Observation cutoff `T0 = 2026-10-31 23:59:59` and the separate 30-day forward label window.
- Why SQL pushdown helps keep analytical transformations close to the warehouse.

## 🧰 Expected Artifacts

- [`src/sql/01_schema.sql`](../../../src/sql/01_schema.sql)
- [`Day_01_Action_Log.md`](./Day_01_Action_Log.md)
- `notebooks/01_data_generation_and_eda.ipynb`
- `notebooks/02_sql_feature_engineering_eda.ipynb`
- `src/sql/02_feature_pipeline.sql`
- `data/warehouse/finpulse_broking.duckdb`
- `Day_01_Action_Log.md` through `Day_03_Action_Log.md` (written during their respective builds)
- `COMMANDS_RUNBOOK.md` (commands added after verification)

## ✅ Sprint Gate

Sprint 1 is complete when the synthetic tables pass relational and row-count checks, SQL feature output matches its contract, and all feature timestamps are at or before T0. Record measured results in the day logs; do not copy target metrics as achieved results.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
