<div align="center">

<p align="center"><img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 📥 Raw Synthetic Broking Snapshots

<p>
  <img src="https://img.shields.io/badge/Inputs-CSV_%2F_Parquet-2563EB?style=flat-square&logo=files&logoColor=white" alt="CSV and Parquet" />
  <img src="https://img.shields.io/badge/Records-Synthetic-0891B2?style=flat-square" alt="Synthetic records" />
  <img src="https://img.shields.io/badge/Stage-Generation_Planned-7C3AED?style=flat-square" alt="Generation planned" />
</p>

---

</div>

## 📌 Purpose

This folder is the landing area for generated source snapshots before they are loaded into the DuckDB warehouse. The data generator is a planned Sprint 1 deliverable; no generated snapshot is currently checked in.

## 📄 Expected Source Tables

| Snapshot | Row grain | Primary identifier |
| :--- | :--- | :--- |
| `users` | One retail broking client | `client_id` |
| `demat_holdings` | One asset holding snapshot | `holding_id` |
| `trades_fno_equity` | One executed trade | `trade_id` |
| `support_tickets` | One support interaction | `ticket_id` |

Use CSV or Parquet with explicit date/timestamp types. Record the generator seed and snapshot date in the accompanying data manifest when generation is implemented.

## 🔒 Handling Rules

Only synthetic records belong here. Keep source snapshots reproducible and aligned with the schema and the SRS observation cutoff.

---

<div align="center"><img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
