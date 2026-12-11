<div align="center">

<p align="center"><img src="../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 💾 FinPulse AI Data Layer

<p>
  <img src="https://img.shields.io/badge/Warehouse-DuckDB-FDE047?style=flat-square&logo=duckdb&logoColor=black" alt="DuckDB" />
  <img src="https://img.shields.io/badge/Source-Synthetic-0891B2?style=flat-square" alt="Synthetic data" />
  <img src="https://img.shields.io/badge/Scale-100K%2B_Target-2563EB?style=flat-square" alt="Target scale" />
</p>

---

</div>

## 📌 Purpose

`data/` holds generated source snapshots and the local analytical warehouse. Data is synthetic and follows the four-entity broking model defined in the archived SRS.

## 🗂️ Directory Map

| Folder | Responsibility | Guide |
| :--- | :--- | :--- |
| [`raw/`](./raw/README.md) | Generated CSV or Parquet input snapshots | [Raw data guide](./raw/README.md) |
| [`warehouse/`](./warehouse/README.md) | DuckDB database built from source records | [Warehouse guide](./warehouse/README.md) |

## 🔒 Data Handling

- Store reproducible synthetic records here; document their generation seed and schema.
- Preserve client relationships with the foreign keys declared in [`src/sql/01_schema.sql`](../src/sql/01_schema.sql).
- Keep observations used for model features at or before `2026-10-31 23:59:59`.
- Do not commit real client data, credentials, or environment-specific exports.

---

<div align="center"><img src="../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
