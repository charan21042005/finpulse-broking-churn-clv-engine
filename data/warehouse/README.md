<div align="center">

<p align="center"><img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🏦 DuckDB Analytical Warehouse

<p>
  <img src="https://img.shields.io/badge/Engine-DuckDB-FDE047?style=flat-square&logo=duckdb&logoColor=black" alt="DuckDB" />
  <img src="https://img.shields.io/badge/Database-finpulse__broking.duckdb-2563EB?style=flat-square" alt="Warehouse database" />
  <img src="https://img.shields.io/badge/Schema-4_Source_%2B_ABT-0891B2?style=flat-square" alt="Four source tables and derived ABT" />
</p>

---

</div>

## 📌 Purpose

This directory stores the local DuckDB database used for SQL feature engineering and cohort analytics. The schema is defined in [`src/sql/01_schema.sql`](../../src/sql/01_schema.sql); build features and analytics from versioned SQL scripts rather than ad hoc notebook transformations.

## 🧱 Current Warehouse Contract

| Table | Key | Description |
| :--- | :--- | :--- |
| `users` | `client_id` | Client profile and forward 30-day label |
| `demat_holdings` | `holding_id` | Dated client asset and margin snapshot |
| `trades_fno_equity` | `trade_id` | NSE/BSE execution, brokerage, P&L, and margin flag |
| `support_tickets` | `ticket_id` | Client support, explicit resolved state, and resolution outcome |

The Day 2 notebook creates `finpulse_broking.duckdb` locally, applies the versioned schema, and loads the four validated tables. The generated DuckDB file is ignored by Git because the warehouse is a local artifact; the notebook and SQL recreate it. The notebook refuses to replace a non-empty existing warehouse.

The Day 3 SQL script materializes the derived `client_features_abt` table and a one-row `client_features_build_audit` table. The ABT has one row per client, 38 model features, and a separate forward label. Re-run `src/sql/02_build_features.sql` to rebuild these derived tables from the Day 2 source relations.

## ⚙️ Initialize

From the repository root, install project dependencies and run:

```bash
make schema
```

The command creates `finpulse_broking.duckdb` in this folder and executes the schema script.

## ⏱️ Point-in-Time Contract

Feature queries must exclude records after `2026-10-31 23:59:59`. The forward churn label covers November 1 through November 30, 2026. Keep these windows separate in every view and materialization.

---

<div align="center"><img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
