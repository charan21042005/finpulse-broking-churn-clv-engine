<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🏗️ Sprint 1 · Broking Data & SQL Warehouse
### Days 01–03 · Establish the relational and point-in-time data foundation

<p>
  <img src="https://img.shields.io/badge/Sprint-1_of_4-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 1" />
  <img src="https://img.shields.io/badge/Days-01_to_03-7C3AED?style=flat-square" alt="Days 1 to 3" />
  <img src="https://img.shields.io/badge/Stack-DuckDB_%2B_SQL-FDE047?style=flat-square&logo=duckdb&logoColor=black" alt="DuckDB SQL" />
  <img src="https://img.shields.io/badge/Status-Sprint_1_Complete-16A34A?style=flat-square" alt="Sprint 1 complete" />
</p>

---

</div>

## 🎯 Sprint Objective

Build the data backbone for FinPulse AI: a normalized four-table broking schema, realistic synthetic records, and point-in-time client features computed in DuckDB SQL.

## 🗺️ Day Index

| Day | Build focus | Planned evidence |
| :---: | :--- | :--- |
| **01** | Repository scaffold and relational schema | [Day 1 action log](./Day_01_Action_Log.md) · Four tables, keys/checks, and successful schema creation in a fresh DuckDB database |
| **02** | Synthetic data generation and visual EDA | [Day 2 action log](./Day_02_Action_Log.md) · 146,776 rows, validated keys/labels, and executed plots |
| **03** | SQL feature pipeline and RFM | [Day 3 action log](./Day_03_Action_Log.md) · 38 features, 15,000 client rows, null/RFM/cutoff/label assertions passed |

Sprint 1 is complete. Day 2 generated 15,000 clients, 30,000 holdings, 93,776 executions, and 8,000 tickets. Day 3 built a point-in-time ABT with 38 SQL features for 15,000 clients. The notebook verified zero NULL feature rows, 1–5 RFM bounds, no cutoff violations, and zero label mismatches. See the [Day 2 log](./Day_02_Action_Log.md), [Day 3 log](./Day_03_Action_Log.md), and [verified command runbook](./COMMANDS_RUNBOOK.md).

## 🧠 Concepts to Cover

- Entity grain, primary keys, foreign keys, and domain constraints.
- Indian retail broking activity: holdings, NSE/BSE executions, F&O P&L, margin events, and support interactions.
- SQL window functions such as `LAG` and `NTILE` for temporal gaps and RFM ranks.
- Observation cutoff `T0 = 2026-10-31 23:59:59` and the separate 30-day forward label window.
- Why SQL pushdown helps keep analytical transformations close to the warehouse.

## 🧰 Expected Artifacts

- [`src/sql/01_schema.sql`](../../../src/sql/01_schema.sql)
- [`Day_01_Action_Log.md`](./Day_01_Action_Log.md)
- [`Day_02_Action_Log.md`](./Day_02_Action_Log.md)
- [`Day_03_Action_Log.md`](./Day_03_Action_Log.md)
- [`COMMANDS_RUNBOOK.md`](./COMMANDS_RUNBOOK.md)
- `notebooks/01_data_generation_and_eda.ipynb`
- `notebooks/02_sql_feature_engineering_eda.ipynb`
- [`src/sql/02_build_features.sql`](../../../src/sql/02_build_features.sql)
- `data/warehouse/finpulse_broking.duckdb`
- `Day_01_Action_Log.md` through `Day_03_Action_Log.md` (written during their respective builds)
- `COMMANDS_RUNBOOK.md` (commands added after verification)

## ✅ Sprint Gate

Sprint 1 is complete when the synthetic tables pass relational and row-count checks, SQL feature output matches its contract, and all feature timestamps are at or before T0. Record measured results in the day logs; do not copy target metrics as achieved results.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
