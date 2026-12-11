<div align="center">

<p align="center"><img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 📥 Raw Synthetic Broking Snapshots

<p>
  <img src="https://img.shields.io/badge/Inputs-CSV_%2F_Parquet-2563EB?style=flat-square&logo=files&logoColor=white" alt="CSV and Parquet" />
  <img src="https://img.shields.io/badge/Records-Synthetic-0891B2?style=flat-square" alt="Synthetic records" />
  <img src="https://img.shields.io/badge/Stage-Day_2_Generated-16A34A?style=flat-square" alt="Day 2 generated" />
</p>

---

</div>

## 📌 Purpose

This folder is the landing area for generated source snapshots before they are loaded into the DuckDB warehouse. Day 2 creates four local Parquet files from the notebook. The generated snapshots are ignored by Git; only this guide and `.gitkeep` are versioned.

## 📄 Expected Source Tables

| Snapshot | Row grain | Primary identifier |
| :--- | :--- | :--- |
| `users` | One retail broking client | `client_id` |
| `demat_holdings` | One asset holding snapshot | `holding_id` |
| `trades_fno_equity` | One executed trade | `trade_id` |
| `support_tickets` | One support interaction | `ticket_id` |

Day 2 writes Parquet with explicit date/timestamp types using seed `20261031`. The holdings snapshot date is `2026-10-31`; the 30-day inactivity label uses executions from November 1 through November 30, 2026. See the [Day 2 action log](../../docs/Daily_Actions/Sprint_1_Data_and_SQL/Day_02_Action_Log.md) for meanings, counts, and validation evidence.

## 🔒 Handling Rules

Only synthetic records belong here. Keep source snapshots reproducible and aligned with the schema and the SRS observation cutoff.

---

<div align="center"><img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
