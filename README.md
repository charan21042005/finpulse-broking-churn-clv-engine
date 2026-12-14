<div align="center">

<!-- Native project banner -->
<p align="center">
  <img src="assets/banner.svg" alt="FinPulse AI banner" width="100%" />
</p>

<p align="center">
  <strong>An explainable retention and revenue intelligence engine for Indian retail broking — combining SQL-first behavioral features, churn prediction, 12-month brokerage CLV, and practical RM actions.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Project-Day_12_Delivery_Ready-16A34A?style=for-the-badge&logo=checkbox&logoColor=white" alt="Project stage: Day 12 delivery" />
  <img src="https://img.shields.io/badge/Data-100K%2B_Target_Rows-0EA5E9?style=for-the-badge&logo=duckdb&logoColor=white" alt="Data target: 100K plus rows" />
  <br />
  <img src="https://img.shields.io/badge/Feature_Store-SQL_First-7C3AED?style=for-the-badge&logo=postgresql&logoColor=white" alt="SQL first feature store" />
  <img src="https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge&logo=git&logoColor=white" alt="MIT License" />
  <br />
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/DuckDB-1.1%2B-FFF000?style=for-the-badge&logo=duckdb&logoColor=black" alt="DuckDB" />
  <img src="https://img.shields.io/badge/LightGBM_%2B_XGBoost-Churn_Models-16A34A?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Machine learning" />
  <img src="https://img.shields.io/badge/FastAPI_%2B_Streamlit-Serving-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI and Streamlit" />
</p>

---

</div>

## 📌 Executive Overview

**FinPulse AI** is a portfolio project for predicting behavioral churn, estimating 12-month brokerage Customer Lifetime Value (CLV), and flagging margin risk for Indian retail broking clients across NSE/BSE equities, F&O, mutual funds, and MTF.

Clients often become inactive well before formally closing a demat account. FinPulse combines a relational DuckDB warehouse, SQL window features, calibrated churn models, probabilistic client personas, and local SHAP explanations. Each risk score is paired with expected brokerage at risk and a deterministic Next-Best-Action (NBA) recommendation for a Relationship Manager (RM).

The project uses synthetic data. It does not connect to an exchange or contain real brokerage customer information.

### 🎯 Project Quality Gates

| Metric | Target | How it is assessed |
| :--- | :--- | :--- |
| Warehouse scale | `100,000+` linked rows | Four relational tables with referential integrity |
| SQL feature pipeline | `38` client features | CTEs and window functions, including `LAG` and `NTILE` |
| Churn ranking | PR-AUC `> 0.72` | Out-of-time evaluation of LightGBM and XGBoost |
| RM capacity | Recall@Top-20% `> 0.65` | Evaluate the highest-risk fifth of clients |
| Probability calibration | Brier score `< 0.14` | Compare calibrated probability estimates with observed churn |
| API response | `< 150 ms` target | Single-client risk, CLV, and explanation response |

These are build targets from the project specification, not claimed achieved results.

---

## 🏛️ End-to-End System Architecture

```mermaid
flowchart LR
    A["Synthetic broking data<br/>15K clients · 4 tables"] --> B[("DuckDB warehouse")]
    B --> C["SQL CTEs + Window Features<br/>Point-in-time ABT"]
    C --> D["Churn models<br/>LightGBM + XGBoost"]
    C --> E["Brokerage CLV<br/>12-month estimate"]
    C --> F["PCA + GMM<br/>4 client personas"]
    D --> G["Calibration + SHAP<br/>Risk drivers"]
    E --> H["Brokerage-at-Risk<br/>P(churn) × CLV"]
    F --> I["Next-Best-Action<br/>Policy"]
    G --> I
    H --> J["FastAPI service"]
    I --> J
    J --> K["Streamlit + Plotly<br/>Executive and RM views"]
```

### Point-in-Time Data Contract

The observation cutoff is **T0 = 2026-10-31 23:59:59**. SQL features use observations at or before T0. The 30-day forward churn label is measured from **2026-11-01 through 2026-11-30**, inclusive. Keeping feature and label windows separate prevents future behavior from leaking into model inputs.

### Core Workflows

1. **Build the warehouse:** Generate synthetic client, holding, trade, and support records and persist them in DuckDB.
2. **Engineer behavior in SQL:** Calculate recency, frequency, brokerage, inter-trade gaps, inactivity windows, F&O loss-to-deposit ratios, and RFM quintiles.
3. **Train and assess models:** Use chronological splits, compare class weighting with training-fold SMOTE, and report precision-recall, ranking, and calibration metrics.
4. **Estimate value and explain risk:** Combine churn probability with 12-month brokerage CLV, profile GMM personas, and present client-level SHAP drivers.
5. **Support decisions:** Serve executive cohort views and RM client lookups with a deterministic action and offer ROI estimate.

---

## 🧠 How FinPulse AI Works

| Stage | What happens |
| :---: | :--- |
| **1. Observe** | Collect synthetic signup, holdings, trade execution, margin, and support activity. |
| **2. Summarize** | DuckDB SQL computes point-in-time recency, frequency, monetary value, inactivity, and loss features. |
| **3. Predict** | Gradient-boosted models estimate 30-day behavioral churn and are assessed on a later time cohort. |
| **4. Value** | 12-month expected brokerage is estimated and weighted by churn probability to rank brokerage at risk. |
| **5. Explain** | SHAP identifies client-level risk drivers; PCA + GMM provides soft persona membership. |
| **6. Act** | The NBA policy maps risk, value, persona, and drivers to a practical RM intervention. |

---

## 🗂️ Repository Structure

```text
finpulse-broking-churn-clv-engine/
├── assets/                       # Native SVG banner and footer artwork
├── docs/                         # Specifications and daily build journals
│   └── Daily_Actions/             # Sprint vaults and day-by-day action logs
├── data/
│   ├── raw/                       # Generated Parquet/CSV snapshots
│   └── warehouse/                 # DuckDB database
├── notebooks/                     # Visual data science and ML workflows
├── models/                        # Versioned model artifacts and metrics
├── src/
│   ├── config.py                  # Paths, cutoff, seed, and constants
│   ├── sql/                       # Schema, feature, and cohort SQL
│   ├── api/                       # FastAPI contracts and endpoints
│   └── ui/                        # Streamlit portal and pages
├── tests/                         # SQL, leakage, ML, and API checks
├── requirements.txt
├── Makefile
└── README.md
```

### 📖 Folder Guides

Each working area has a focused README with its purpose, contents, conventions, and planned workflow:

| Area | Guide |
| :--- | :--- |
| Visual identity | [assets](assets/README.md) |
| Specifications & daily build journal | [docs](docs/README.md) · [Daily Actions](docs/Daily_Actions/README.md) |
| Data snapshots and warehouse | [data](data/README.md) · [raw](data/raw/README.md) · [warehouse](data/warehouse/README.md) |
| Analysis and artifacts | [notebooks](notebooks/README.md) · [models](models/README.md) |
| Application source | [src](src/README.md) · [SQL](src/sql/README.md) · [API](src/api/README.md) |
| User interface | [UI](src/ui/README.md) · [pages](src/ui/pages/README.md) |
| Quality checks | [tests](tests/README.md) |

### Implementation Roadmap

| Sprint | Days | Deliverables | Status |
| :---: | :---: | :--- | :---: |
| **1 · Data & SQL** | 1–3 | Schema, synthetic dataset, SQL feature warehouse | Days 1–3 complete |
| **2 · Churn & CLV** | 4–6 | Temporal model benchmark, calibration, CLV, personas | Days 4–6 built; BIC prefers larger tested k |
| **3 · Explain & Serve** | 7–9 | SHAP, NBA policy, typed FastAPI endpoints | Days 7–9 built |
| **4 · UI & Delivery** | 10–12 | Executive/RM portal, validation, reproducible demo | Days 10–12 implemented; model quality targets remain transparent |

---

## 🚀 Quickstart & Local Setup

### Prerequisites

- Python 3.11 or later
- Git

The local environment layout and rebuild notes are in [`.venv/README.md`](.venv/README.md). Only its README guides are versioned; the interpreter and installed packages remain local generated files.

### 1. Clone the repository

```bash
git clone https://github.com/charan21042005/finpulse-broking-churn-clv-engine.git
cd finpulse-broking-churn-clv-engine
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Initialize the schema

```bash
python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb'); c.execute(open('src/sql/01_schema.sql').read()); print(c.execute('show tables').fetchall()); c.close()"
```

### One-command container demo

With Docker Desktop or another Docker Engine running, build and launch the API and UI:

```bash
docker compose up --build
```

Open `http://127.0.0.1:8501`. A fresh Compose volume receives a small, deterministic **demo fixture** for exploring the endpoints and pages. An existing prepared warehouse is preserved. The fixture is not the 15,000-client model-training dataset and does not contain fitted-model predictions. Stop the app with `Ctrl+C`, or run `docker compose down` in another terminal.

### Run the validation suite

```bash
python -m pytest -v
```

GitHub Actions runs the Python suite and builds/smoke-tests the Compose services. The Day 4 LightGBM PR-AUC target (`> 0.72`) and top-20% lift target (`> 3.0x`) remain unmet in the recorded benchmark; see the [model report](models/artifacts/day04_churn_benchmark_metrics.json) and [Day 12 action log](docs/Daily_Actions/Sprint_4_Dashboard_and_Delivery/Day_12_Action_Log.md) for measured values and evaluation limits.

### Day 12 animated walkthrough

![FinPulse AI project walkthrough](assets/finpulse_day12_walkthrough.gif)

The GIF is an animated architecture and metric walkthrough for GitHub. It is not a screen recording of the live Streamlit interface.

### Notebook Style

Notebooks follow the project's `INT234` reference: short numbered steps, direct pandas and scikit-learn workflows, printed checks, and clear visualizations with Matplotlib and Seaborn. Explanations sit between analysis sections so the notebook can be read top to bottom.

---

## 🧱 Data Model

| Table | Grain | Key fields |
| :--- | :--- | :--- |
| `users` | One row per client | Signup, segment, acquisition, initial deposit, forward churn label |
| `demat_holdings` | One client asset snapshot | Asset class, invested/current value, unrealized P&L, pledged margin |
| `trades_fno_equity` | One executed trade | Timestamp, exchange, segment, turnover, brokerage, realized P&L, margin flag |
| `support_tickets` | One CRM support interaction | Issue category, resolution time, CSAT, escalation flag |

Primary and foreign keys preserve entity relationships. Domain checks validate categories and numeric ranges. Trades use a composite `(client_id, trade_timestamp)` index for per-client time-ordered access.

---

## 🔒 Responsible Data & Scope

- All records are synthetic and intended for learning and demonstration.
- No live NSE/BSE feed, real customer PII, or production Choice Equity Broking data is included.
- Predictions support prioritization and human review; they are not financial advice or automated trading instructions.
- External SMS, WhatsApp, email dispatch, and production exchange integrations are out of scope.

---

## 📄 Specification & License

The source blueprints are archived in [`docs/`](docs/): the FinPulse AI Software Requirements Specification and 12-Day Build Roadmap. They define the relational model, business and model quality gates, and phased implementation tasks.

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

<div align="center">

<img src="assets/footer.svg" alt="FinPulse AI footer" width="100%" />

</div>
