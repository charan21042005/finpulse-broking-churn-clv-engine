<div align="center">

<p><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# Sprint 1 · Verified Commands

<p>
  <img src="https://img.shields.io/badge/SPRINT-1-1D3557?style=for-the-badge" alt="Sprint 1" />
  <img src="https://img.shields.io/badge/COMMANDS-Verified-16A34A?style=for-the-badge" alt="Verified commands" />
  <img src="https://img.shields.io/badge/SHELL-PowerShell-2563EB?style=for-the-badge&logo=powershell&logoColor=white" alt="PowerShell" />
</p>

</div>

Commands in this file were run from the repository root. Use PowerShell unless the command is explicitly described otherwise. Paths are relative to the repository root.

## Environment and notebook

Install the pinned-by-range project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Open JupyterLab:

```powershell
python -m jupyter lab
```

Execute Day 2 from the command line and save a separate executed notebook:

```powershell
python -m jupyter nbconvert --to notebook --execute notebooks/01_data_generation_and_eda.ipynb --output day2_executed.ipynb --output-dir notebooks --ExecutePreprocessor.timeout=600
```

The notebook itself is also checked in with execution outputs. Running all cells in Jupyter is the recommended learning path.

## Verify warehouse counts

```powershell
python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb', read_only=True); print(c.execute('SELECT \'users\' AS table_name, COUNT(*) AS rows FROM users UNION ALL SELECT \'demat_holdings\', COUNT(*) FROM demat_holdings UNION ALL SELECT \'trades_fno_equity\', COUNT(*) FROM trades_fno_equity UNION ALL SELECT \'support_tickets\', COUNT(*) FROM support_tickets').fetchdf().to_string(index=False)); c.close()"
```

Expected Day 2 results: 15,000 users, 30,000 holdings, at least 65,000 trades, 8,000 tickets, and more than 115,000 total records. The successful build produced 93,776 trade rows and 146,776 total rows.

## Verify orphan client keys

```powershell
python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb', read_only=True); q='SELECT (SELECT COUNT(*) FROM demat_holdings h LEFT JOIN users u USING(client_id) WHERE u.client_id IS NULL) AS holding_orphans, (SELECT COUNT(*) FROM trades_fno_equity t LEFT JOIN users u USING(client_id) WHERE u.client_id IS NULL) AS trade_orphans, (SELECT COUNT(*) FROM support_tickets s LEFT JOIN users u USING(client_id) WHERE u.client_id IS NULL) AS ticket_orphans'; print(c.execute(q).fetchdf().to_string(index=False)); c.close()"
```

Expected: all three values are zero.

## Initialize an empty schema only

```powershell
make schema
```

This creates the schema in DuckDB. It does not generate records. To create the dataset, use the notebook. The Day 2 notebook refuses to overwrite any non-empty existing warehouse.

## Build and verify Day 3 SQL features

From the repository root, execute the notebook. It runs `src/sql/02_build_features.sql`, materializes the client ABT, and performs the roadmap assertions:

```powershell
python -m jupyter nbconvert --to notebook --execute notebooks/02_sql_feature_engineering_eda.ipynb --output day3_executed.ipynb --output-dir notebooks --ExecutePreprocessor.timeout=900
```

Inspect the result counts and cutoff audit:

```powershell
python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb', read_only=True); print(c.execute('SELECT COUNT(*) AS rows, COUNT(DISTINCT client_id) AS clients FROM client_features_abt').fetchdf().to_string(index=False)); print(c.execute('SELECT * FROM client_features_build_audit').fetchdf().to_string(index=False)); c.close()"
```

Expected Day 3 shape: 15,000 client rows and 40 columns (client key + 38 model features + label). The notebook also checks zero NULL features, 1–5 RFM ranges, cutoff compliance, and exact label agreement.

## Evidence files

- Detailed concepts and implementation: [`Day_02_Action_Log.md`](./Day_02_Action_Log.md)
- Detailed SQL feature walkthrough: [`Day_03_Action_Log.md`](./Day_03_Action_Log.md)
- Generator and validation workflow: [`01_data_generation_and_eda.ipynb`](../../../notebooks/01_data_generation_and_eda.ipynb)
- Feature engineering and visual EDA: [`02_sql_feature_engineering_eda.ipynb`](../../../notebooks/02_sql_feature_engineering_eda.ipynb)
- Table contract: [`01_schema.sql`](../../../src/sql/01_schema.sql)
- Feature pipeline: [`02_build_features.sql`](../../../src/sql/02_build_features.sql)

