<div align="center">

<p align="center"><img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🧮 FinPulse AI SQL Warehouse Scripts

<p>
  <img src="https://img.shields.io/badge/Engine-DuckDB-FDE047?style=flat-square&logo=duckdb&logoColor=black" alt="DuckDB SQL" />
  <img src="https://img.shields.io/badge/Design-CTEs_%2B_Window_Functions-7C3AED?style=flat-square" alt="CTEs and windows" />
  <img src="https://img.shields.io/badge/Features-Point_in_Time-0891B2?style=flat-square" alt="Point in time" />
</p>

---

</div>

## 📌 Purpose

This folder is the source of truth for relational schema and SQL feature computation. Heavy temporal joins and client-level behavior features belong in DuckDB SQL, not duplicated Pandas logic.

## 🗂️ Script Index

| Script | Responsibility | Status |
| :--- | :--- | :---: |
| [`01_schema.sql`](./01_schema.sql) | Four broking entities, keys, domain checks, composite trade index, and resolved-ticket state | Day 2 schema extension, executed |
| `02_feature_pipeline.sql` | CTE/window feature pipeline and client ABT | Planned |
| `03_cohort_analytics.sql` | Acquisition retention and brokerage-at-risk views | Planned |

## ⏱️ Temporal Contract

Feature source rows must satisfy timestamp `<= TIMESTAMP '2026-10-31 23:59:59'`. The churn label is observed after the cutoff in the next 30 calendar days. Include an explicit cutoff predicate in every feature-source branch and retain a clear label window.

## 🪟 Feature Patterns

Expected SQL patterns include `LAG` for inter-trade gaps, `NTILE(5)` for RFM ranks, conditional aggregates for activity windows, and guarded division for F&O loss-to-deposit ratios. Feature definitions should be accompanied by query-level verification in the SQL notebook and test suite.

---

<div align="center"><img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
