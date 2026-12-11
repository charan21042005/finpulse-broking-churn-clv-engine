<div align="center">
<p><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# Day 2 · Synthetic Broking Data & Behavioral Signals

<p>
  <img src="https://img.shields.io/badge/SPRINT-1%20%7C%20DATA%20%26%20SQL-1D3557?style=for-the-badge" alt="Sprint 1 data and SQL" />
  <img src="https://img.shields.io/badge/DAY-02-00B4D8?style=for-the-badge" alt="Day 2" />
  <img src="https://img.shields.io/badge/ROWS-146%2C776-2A9D8F?style=for-the-badge" alt="146,776 generated rows" />
  <img src="https://img.shields.io/badge/CHURN%20LABEL-16.25%25-F4A261?style=for-the-badge" alt="Measured churn label 16.25 percent" />
  <img src="https://img.shields.io/badge/VALIDATION-PASSED-16A34A?style=for-the-badge" alt="Validation passed" />
</p>

### A beginner-friendly, reproducible walkthrough from client grain to a validated DuckDB warehouse
</div>

---

## Day 2 at a glance

| Checkpoint | Plan | Measured result |
| :--- | :--- | :--- |
| Synthetic clients | 15,000 retail/HNI-like profiles | **15,000** client rows |
| Point-in-time positions | 2 holdings per client | **30,000** holding rows |
| Executions | At least 65,000 | **93,776** including the forward window |
| Support | 8,000 linked tickets | **8,000** tickets |
| Total across four tables | More than 115,000 | **146,776** rows |
| Referential integrity | No orphan client keys | **0** orphans across all three child tables |
| Forward inactivity label | Approximately 16% | **16.25%** sampled |
| Label/event agreement | No mismatch | **0** mismatches |

> **How to read these results:** row totals count records in separate tables, not unique people. One client appears once in `users`, twice in `demat_holdings`, and may have multiple trades and tickets. All records are synthetic; the measured churn percentage is a generator output calibrated to a learning target, not a real broker statistic.

## Contents

1. [Purpose and business context](#1-purpose-and-business-context)
2. [Domain foundations](#2-domain-foundations)
3. [The four-table model and grain](#3-the-four-table-model-and-grain)
4. [The technology stack](#4-the-technology-stack)
5. [The Day 2 generation design](#5-the-day-2-generation-design)
6. [Behavioral signals and churn label](#6-behavioral-signals-and-churn-label)
7. [Mermaid architecture and timeline](#7-mermaid-architecture-and-timeline)
8. [Notebook walkthrough](#8-notebook-walkthrough)
   - [Python objects and code reading](#81-a-beginners-map-of-the-python-objects)
   - [Vectorized sampling](#83-why-vectorized-sampling-is-used)
   - [Probability calibration](#85-understanding-the-probability-calibration-loop)
   - [Database types and SQL joins](#88-database-and-data-type-fundamentals)
9. [Validation and measured evidence](#9-validation-and-measured-evidence)
10. [Commands to reproduce the build](#10-commands-to-reproduce-the-build)
11. [Troubleshooting and operating notes](#11-troubleshooting-and-operating-notes)
12. [What the build means—and its limits](#12-what-the-build-meansand-its-limits)
13. [Recall questions and interview defense](#13-recall-questions-and-interview-defense)
14. [Day 3 handoff](#14-day-3-handoff)

---

## 1. Purpose and business context

Day 1 created the repository structure and the relational DDL. Day 2 fills that structure with linked records so future work can practice SQL, exploratory data analysis (EDA), churn modeling, and point-in-time validation. Empty tables can prove that a schema parses; they cannot show whether joins work, whether business categories are valid, or whether temporal features can be computed. A populated dataset makes those questions testable.

The source of truth for the generation workflow is the step-by-step notebook [`01_data_generation_and_eda.ipynb`](../../../notebooks/01_data_generation_and_eda.ipynb). It creates data with a fixed seed, validates each DataFrame, writes local Parquet snapshots, loads DuckDB, plots the generated patterns, and runs SQL audits. Notebook-first keeps the data science decisions visible and learnable in one place.

### Day objective

Generate 15,000 client profiles and more than 100,000 linked holdings, executions, and support interactions with plausible Indian broking categories. Make the data useful for later feature engineering by embedding interpretable behavior such as consecutive losing F&O weeks, margin-shortfall events, and unresolved tickets. Verify the data before treating it as a warehouse input.

### Outcome

The completed run produced **146,776** records across four relational tables. Pandera accepted all four DataFrames; all client foreign-key audits returned zero; the forward label matched forward trade presence for every client; and the measured label rate was **16.25%**.

---

## 2. Domain foundations

This section introduces the project language before discussing implementation. The data intentionally simplifies real brokerage operations; the distinctions below prevent the synthetic fields from being mistaken for official calculations.

### 2.1 What is a broking client?

A client here means one synthetic brokerage account represented by a stable `client_id`. The user table contains account-level properties that are treated as relatively stable: age band input, acquisition source, KYC/product segment, income band, initial margin deposit, and relationship-manager assignment. The generator does not create real names, phone numbers, account identifiers, or financial records.

The roadmap uses “retail/HNI” informally to describe a range of account sizes. This schema has no formal regulatory client-classification field, so the notebook does **not** claim to determine whether a person is officially retail, high-net-worth, accredited, or otherwise classified. Initial margin and income band are synthetic numerical/category proxies only.

### 2.2 What is a demat holding?

A dematerialized (demat) account records securities electronically. In this learning schema, a row in `demat_holdings` means one asset-class position belonging to a client at the **T0 snapshot date**. `invested_value_inr` is the synthetic cost basis, `current_value_inr` is the synthetic marked value, `unrealized_pnl_pct` is a generated percentage change, and `pledged_margin_inr` is an illustrative amount assigned as collateral.

Two rows per client allow portfolio aggregation practice. The rows are not exchange-traded instrument lots: there is no symbol, quantity, ISIN, buy date, or price history. “Mutual_Fund_SIP” is a portfolio category for the exercise, even though mutual fund units are not the same thing as exchange-listed demat securities in every account setup.

### 2.3 What is a trade and what is F&O?

An execution row represents one synthetic trade fill. The allowed segments distinguish equity intraday, equity delivery, index futures/options, and stock futures/options. `turnover_inr` is a generated traded notional amount. `realized_pnl_inr` is the simplified profit or loss attached to that execution, where a negative amount means a loss.

**Futures and options (F&O)** are derivative contracts whose value depends on an underlying asset or index. A trader can gain or lose quickly and may need to maintain collateral called **margin**. This project uses a boolean-like integer `margin_shortfall_flag` to mark a synthetic event. It is not computed from a contract portfolio and is not a reproduction of exchange span/exposure margin, broker peak-margin collection, penalties, or regulatory reporting.

The schema identifies trades, not orders. Therefore the notebook treats one synthetic execution row as one fee-bearing order for the flat F&O brokerage exercise. If one real order were split into multiple partial fills, fees and order counts could differ. The project’s ₹20 assumption applies to each F&O execution row and is for demonstration only. Statutory levies and a broker’s complete tariff are outside this dataset.

### 2.4 What is a support ticket?

A ticket records one service interaction. Issue categories cover margin penalties, withdrawal delays, application crashes, and brokerage disputes. An unresolved ticket represents a service request with no completion time yet. Day 1’s first schema draft could not express that state because it required `resolution_hours` for every ticket. Day 2 extended the schema so unresolved rows have `resolved_flag = false` and `resolution_hours = NULL`; resolved rows require a non-null, non-negative duration. CSAT may be missing, but when present it belongs to a resolved ticket.

### 2.5 What does churn mean in this build?

“Churn” has multiple business definitions. A brokerage account could be formally closed, remain open but inactive, transfer assets, or stop generating brokerage while still holding investments. This dataset defines a single measurable learning label:

> `is_churned_30d = 1` when the client has **zero trade-execution rows** from November 1 through November 30, 2026; otherwise it is `0`.

This is forward **trading inactivity**, not account closure, asset withdrawal, or a claim about an actual customer. Holdings and support activity may continue during the label window; the label is based only on executions.

---

## 3. The four-table model and grain

**Grain** answers “what does one row represent?” Defining it prevents double-counting. The parent table `users` has one row per client. Each other table can have multiple rows for the same client and points back through `client_id`.

| Table | One row represents | Primary key | Relationship to client |
| :--- | :--- | :--- | :--- |
| `users` | One synthetic brokerage client and the forward label | `client_id` | Parent/entity table |
| `demat_holdings` | One asset-class position at the T0 snapshot | `holding_id` | Many holdings belong to one client |
| `trades_fno_equity` | One execution in an exchange segment | `trade_id` | Many executions belong to one client |
| `support_tickets` | One service ticket and its resolution state | `ticket_id` | Many tickets belong to one client |

### Why keys matter

A **primary key (PK)** uniquely identifies a row. It lets us refer to a specific client, holding, execution, or ticket without ambiguity. A **foreign key (FK)** is a child-table value that must refer to an existing parent key. For example, `trades_fno_equity.client_id` must exist in `users.client_id`.

If a holding refers to a client key that does not exist, it is an *orphan*. Orphans can disappear from inner joins or inflate unmatched counts. The notebook checks child keys against the users keys in Pandera-adjacent assertions and again with SQL `LEFT JOIN` audits after loading.

### Why four tables instead of one flat spreadsheet?

One giant table would repeat client attributes once for every trade and ticket. That repetition costs space and creates inconsistency risks: an acquisition channel could accidentally differ across the same client’s records. Separate entities keep each fact at its natural grain; queries can join or aggregate them when needed. The trade-off is that analysis must understand one-to-many joins. Joining raw trades to raw tickets before aggregation can multiply rows (for example, 5 trades × 2 tickets becomes 10 joined rows) and overstate sums. Aggregate each child table at client grain first, then join client-level summaries.

### Relational map

```mermaid
erDiagram
    USERS ||--o{ DEMAT_HOLDINGS : owns_at_T0
    USERS ||--o{ TRADES_FNO_EQUITY : executes
    USERS ||--o{ SUPPORT_TICKETS : contacts_support
    USERS {
        varchar client_id PK
        date signup_date
        int age
        varchar kyc_segment
        int is_churned_30d
    }
    DEMAT_HOLDINGS {
        varchar holding_id PK
        varchar client_id FK
        date snapshot_date
        varchar asset_class
        decimal current_value_inr
    }
    TRADES_FNO_EQUITY {
        varchar trade_id PK
        varchar client_id FK
        timestamp trade_timestamp
        varchar segment
        decimal realized_pnl_inr
        int margin_shortfall_flag
    }
    SUPPORT_TICKETS {
        varchar ticket_id PK
        varchar client_id FK
        timestamp created_at
        boolean resolved_flag
        decimal resolution_hours
    }
```

---

## 4. The technology stack

| Stack component | What it is | Why Day 2 uses it |
| :--- | :--- | :--- |
| **Python 3.11+ (project target)** | General-purpose programming language | Expresses the generator and notebook workflow in readable steps. The successful local execution used Python 3.10.11, so the notebook metadata’s generic Python kernel is more accurate than claiming 3.11 was tested. |
| **Jupyter Notebook** | Interactive document combining Markdown, code, outputs, and plots | Makes the data-generation reasoning auditable cell by cell and supports the project’s notebook-first learning workflow. |
| **NumPy** | Fast numerical arrays and random sampling | Generates reproducible vectorized values for thousands of clients and executions without a Python loop per row. |
| **pandas** | Labeled tables (DataFrames) | Shapes rows into the exact table contracts, provides readable group-by operations, and moves frames to DuckDB/Parquet. |
| **Faker (`en_IN`)** | Locale-aware fake-data helper | Demonstrates plausible synthetic Indian names/cities in a transient example; these values are not written to the schema. Faker does not classify a city tier for us. |
| **Pandera** | DataFrame contract-validation library | Checks in-memory columns, categories, uniqueness, types, null rules, and ranges before data reaches storage. It complements rather than replaces SQL foreign-key checks. |
| **DuckDB** | Embedded analytical SQL database | Loads the four related tables locally and executes row-count, relationship, and temporal audits without running a separate database service. |
| **SQL DDL** | `CREATE TABLE`, constraints, and indexes | Keeps the relational contract versioned in `src/sql/01_schema.sql`; primary/foreign keys and checks protect stored data. |
| **PyArrow / Parquet** | Columnar storage format and Parquet engine | Stores reproducible local table snapshots efficiently for analytical reads. The generated Parquet files are local artifacts and are Git-ignored. |
| **Matplotlib** | Python plotting foundation | Produces explicit, customizable charts to inspect distributions and event patterns. |
| **Seaborn** | Statistical plotting interface built on Matplotlib | Makes grouped counts and relationship comparisons easier to read with consistent labels and styling. |

### How the pieces fit together

```mermaid
flowchart LR
    A[Seed + assumptions] --> B[NumPy vectorized draws]
    B --> C[pandas DataFrames]
    C --> D[Pandera contracts]
    D --> E[Parquet snapshots]
    D --> F[DuckDB tables]
    F --> G[SQL row, key and label audits]
    C --> H[Matplotlib + Seaborn EDA]
    G --> I[Recorded Day 2 evidence]
    H --> I
```

---

## 5. The Day 2 generation design

### 5.1 Reproducibility and random seed

`SEED = 20261031` initializes NumPy’s `default_rng`. A seed fixes the pseudo-random sequence for the same implementation and package behavior, making comparisons repeatable. It is not a guarantee that every later version of the code or every library will generate byte-for-byte identical files. Faker is seeded separately. When the generator changes, record the code revision and seed together.

### 5.2 Client archetypes

The generator assigns each account one behavior profile:

| Archetype | Main synthetic behavior |
| :--- | :--- |
| `Equity_Delivery` | Primarily delivery trades, some intraday activity, few derivatives |
| `FNO_Trader` | Higher F&O execution share and higher chance of shortfall/loss events |
| `Balanced_Active` | Mix of delivery, intraday, and F&O activity |
| `MF_SIP_Builder` | More delivery/fund-oriented positions and a modest synthetic protective churn adjustment |

Archetypes are generator segments, not user-entered facts or inferred real personas. Day 6’s clustering work will derive personas from features separately.

### 5.3 Holdings construction

Each of 15,000 clients receives exactly two holdings rows, yielding 30,000. Asset-class labels are selected from equity delivery, mutual fund SIP, gold ETF, and sovereign gold bond categories. Invested value is sampled from a right-skewed log-normal distribution because monetary balances often have many smaller accounts and a smaller high-value tail. Current value is computed from the generated P&L percentage and floored at zero to satisfy the schema’s non-negative value constraint.

This is not a market simulation: the price movements are not tied to an instrument, market index, or real date series. The point is to provide valid portfolio values for aggregation and visual inspection.

### 5.4 Trade construction and archetype mix

The generator creates a baseline of 65,000 executions with timestamps before or at T0 and samples NSE more frequently than BSE. Segment probabilities vary by archetype. It then appends explicit structured loss and margin-event rows. The reported final table includes both these historical records and November forward-window activity.

For the selected three-week-loss clients, random baseline F&O segments in the planted weeks are represented as equity delivery. This leaves the three inserted negative F&O observations readable in a weekly F&O ledger aggregate. It is a deliberate synthetic control to preserve the pedagogical pattern, rather than an attempt to reproduce every real trading coincidence.

### 5.5 Support ticket construction

The notebook creates 8,000 ticket identifiers, with a weighted choice of client so riskier synthetic profiles are more likely to contact support. It samples issue types and creates both open and resolved tickets. The `resolved_flag` / `resolution_hours` constraint is enforced twice: once in the in-memory checks and again in the DuckDB table DDL. A real service dataset would also need explicit ticket status timestamps, reopen history, SLA calendars, and potentially multiple events per ticket.

### 5.6 Brokerage assumption

For F&O, `brokerage_inr` is ₹20 on each synthetic execution row. For equity, it uses a small synthetic percentage of turnover capped at ₹20. This gives the later CLV workflow a fee field to aggregate, but it omits taxes and other charges. It should be called an exercise assumption in presentations, not a live pricing rule.

---

## 6. Behavioral signals and churn label

### 6.1 Why independent random labels are weak

Suppose a generator independently assigns a churn coin flip to every client, without connecting it to any observed history. A classifier cannot learn a stable financial relationship from the features; apparent performance can hover near random and will vary by sample. The exercise instead plants known relationships between observable behavior and forward activity, so Day 3 SQL and later model explanations have patterns to recover.

### 6.2 Constructing the F&O loss pattern

For a subset of F&O-oriented clients, the notebook inserts one negative F&O execution in each of three consecutive October weeks. The feature itself should eventually be recomputed from the trade ledger, for example by summing weekly F&O P&L per client and checking three adjacent weeks with negative totals. The generator’s `loss_streak_weeks` array is hidden control state and is **not** written as a model feature.

### 6.3 Margin-shortfall event

A synthetic shortfall marker is attached to an actual historical trade row. At the client level, the churn-risk input is derived from `MAX(margin_shortfall_flag)` over the historical rows. This means the downstream SQL can reproduce the event from the table. It is still a generator flag—not an actual computed margin deficit.

### 6.4 Unresolved service signal

Open tickets are weighted toward clients with loss or margin-risk profiles. The churn calculation uses an indicator for at least one unresolved ticket, derived from the ticket rows. That makes the combination visible without adding a hidden per-client label column. Repeated open tickets can be counted later in SQL, too.

### 6.5 Logistic risk and approximate target calibration

The notebook first computes a score, then applies the logistic function:

`p(churn) = 1 / (1 + exp(-(intercept + score)))`

The score includes `0.60 × three_loss_weeks`, `0.30 × margin_shortfall`, `0.60 × (three_loss_weeks × margin_shortfall)`, `0.65 × open_ticket`, and a `−0.25` SIP-builder adjustment. When both the three-week-loss and shortfall flags are present, their combined coefficient is 1.50; the odds ratio for that combination is `exp(1.50) ≈ 4.48`, holding the other signals fixed. This coefficient is chosen to demonstrate an interpretable interaction, not estimated from customer outcomes.

A short binary search chooses the intercept so the **mean probability** is 16%. Individual labels are then sampled as Bernoulli outcomes. Therefore the observed sample can differ slightly from 16%; this run measured **16.25%**. The notebook reports both the calibrated expected rate and the sampled result instead of forcing the sample to an exact quota.

### 6.6 Point-in-time separation

```mermaid
timeline
    title Observation history and forward label window
    2025-11 : Synthetic history begins
    2026-10-05 : First planted F&O loss week
    2026-10-12 : Second planted F&O loss week
    2026-10-19 : Third planted F&O loss week
    2026-10-31 : T0 cutoff; features stop here
    2026-11-01 : 30-day label window begins
    2026-11-30 : Label window ends; activity determines inactivity label
```

Day 3 must not accidentally use a November row as an input feature. The label may use those future rows because it describes the outcome. This is the core idea behind **temporal leakage**: using information that would not have been known at prediction time makes an offline model look better than it could be in real use.

---

## 7. Mermaid architecture and timeline

The build has a simple directed flow: profiles establish segment behavior; actual event tables contain the risk signals; the sampled label controls forward activity; validation protects persistence; the database is then audited.

```mermaid
flowchart TD
    A[15,000 client profiles] --> B[Archetype and latent generator controls]
    B --> C[65,000 baseline historical executions]
    B --> D[8,000 support tickets]
    B --> E[30,000 T0 holdings]
    B --> F[Three-week loss and margin events]
    C --> G[Historical risk signals from event rows]
    D --> G
    F --> G
    G --> H[Calibrated and sampled 30-day inactivity label]
    H --> I[Forward trades only for active clients]
    E --> J[Pandera validation]
    C --> J
    D --> J
    I --> J
    J --> K[Parquet + DuckDB]
    K --> L[Counts, FK and label audits]
```

---

## 8. Notebook walkthrough

Open [`notebooks/01_data_generation_and_eda.ipynb`](../../../notebooks/01_data_generation_and_eda.ipynb) from the repository root. The cells are numbered in order and include explanatory Markdown around the code.

The code now includes section comments and inline explanations near the key operations. The notebook has **47 cells, including 19 code cells**, with numbered steps and Markdown explanations between analysis blocks. Across the code cells, **136 comment lines** explain purpose and important transformations. The EDA code cells use concise `Step 9.1`, `Step 10.1`, and similar headings, following the user's classroom notebook style.

| Notebook step | What happens | Beginner concept |
| :--- | :--- | :--- |
| 1 | Imports libraries and fixes the random seed | A seed makes pseudo-random sampling repeatable |
| 2 | Sets paths, population sizes, T0, and label dates | Keep assumptions visible and use one cutoff consistently |
| 3 | Explains entities, then samples client profile attributes | Define the business concepts before generating fields |
| 4 | Generates historical executions and structured events | Behavioral patterns must exist in observable source rows |
| 5 | Generates support tickets and samples churn probabilities | State the synthetic causal assumptions explicitly |
| 6 | Adds forward trades and portfolio holdings | Keep future outcomes separate from historical features |
| 7 | Runs four Pandera schemas and client-key checks | Validate before saving, close to the source of errors |
| 8 | Reviews shapes, samples, types, missingness, and IDs | Check the tables before interpreting plots |
| 9 | Explores labels, client cohorts, and archetypes | Counts and rates answer different questions |
| 10 | Explores trade segments, time, and P&L | Match a chart to the shape of the question |
| 11 | Explores asset classes and client portfolio values | Aggregate holdings to client grain before comparing |
| 12 | Explores ticket state and resolved-ticket duration | Missing duration on open work is meaningful |
| 13 | Compares risk signals, correlations, and RFM-style history | Correlation and synthetic patterns are descriptive |
| 14 | Saves Parquet and loads the empty DuckDB warehouse | Keep generated snapshots and schema source separate |
| 15 | Audits row counts, foreign keys, and label agreement | Verify persisted facts with SQL |

### Why use both Pandera and SQL checks?

Pandera checks the DataFrame contract before data is loaded. SQL verifies that inserted records survived conversion and persistence and that foreign keys and labels agree across tables. The two layers catch different failure modes: a DataFrame may be valid alone but contain a client key that is absent from the parent table; a valid in-memory frame may be written to the wrong database or table.

### Why store Parquet and DuckDB?

Parquet is a portable analytical file snapshot. DuckDB provides relational tables and SQL constraints/indexes for the next workflow. Both are generated locally and ignored by Git. The notebook and SQL DDL are the reproducible, version-controlled recipe.

---

### 8.1 A beginner’s map of the Python objects

The notebook uses a few recurring Python shapes. Once these are familiar, most of the code reads as transformations from one shape to another:

| Object | Example variable | Plain-language meaning |
| :--- | :--- | :--- |
| Integer | `N_CLIENTS`, `future_n` | A whole-number count, such as the number of clients or generated rows. |
| Float | `TARGET_CHURN`, `intercept` | A number that can contain a decimal point, such as a rate or model coefficient. |
| String | `client_id`, `segment` | Text values such as `FP000001` or `FNO_INDEX`. |
| NumPy array | `client_ids`, `archetypes`, `initial_margin` | A compact ordered collection; all items can be sampled or transformed together. |
| Boolean array | `resolved`, `reserved_weeks`, `mask` | A collection of `True`/`False` answers, often used to select rows. |
| pandas Series | `archetype`, `portfolio` | One labeled column of values, with an index that can identify its rows. |
| pandas DataFrame | `users`, `trades`, `tickets` | A labeled table with rows and columns, similar to a spreadsheet or SQL table. |
| DuckDB connection | `con` | A Python handle through which SQL statements are sent to the local database. |

The variable names are intentionally close to the business concepts. When debugging, print a shape (`frame.shape`), a few rows (`frame.head()`), and types (`frame.dtypes`) before assuming the object contains what you expect.

### 8.2 Reading the code from top to bottom

The notebook uses numbered steps. Each code cell now starts with a comment describing its job; detailed teaching text between cells explains the business decision behind that job. Read a cell in this order: comments, inputs, transformation, result. The table below translates key expressions into everyday language.

| Expression | What it does | Small mental example |
| :--- | :--- | :--- |
| `np.random.default_rng(SEED)` | Starts a deterministic sequence of pseudo-random draws | Same seed and same draw order produce the same generated values. |
| `rng.choice(values, n, p=weights)` | Selects `n` values using the supplied probabilities | If NSE has weight `.82`, it is selected more often than BSE at `.18`. |
| `np.where(condition, A, B)` | Chooses A where a condition is true and B otherwise | Higher income band → larger chance of an RM assignment. |
| `np.select(conditions, choices, default=...)` | Applies the first matching rule from several conditions | F&O archetypes map to `Equity_FnO`; SIP maps to full-suite MF. |
| `np.clip(x, low, high)` | Caps values to a permitted interval | Age draws below 18 become 18; draws above 75 become 75. |
| `np.repeat(client_ids, 2)` | Repeats each identifier two times | `A, B` becomes `A, A, B, B`, giving two holdings per client. |
| `np.isin(x, categories)` | Returns true for values matching a set of categories | It identifies rows whose segment is one of the two F&O types. |
| `frame.loc[mask, column] = value` | Updates selected rows and a named column | Change only selected baseline F&O rows to the reserved segment. |
| `pd.concat([a, b], ignore_index=True)` | Stacks tables with matching columns vertically | Baseline trades followed by event trades form one ledger. |
| `groupby(...).size()` | Counts rows in each group | Count tickets per client or executions per month. |
| `groupby(...).sum()` | Adds numeric values within each group | Compute a client’s value across multiple holdings. |
| `reindex(client_ids, fill_value=0)` | Aligns a grouped result to every client and fills missing groups | Clients with no unresolved ticket receive a count of zero. |
| `.astype(int)` | Converts a boolean or numeric array to integer form | `True/False` becomes `1/0` for a simple model feature. |
| `.mean()` on a 0/1 column | Calculates the fraction of ones | The mean of the churn column is the churn rate. |

### 8.3 Why vectorized sampling is used

A Python loop can create rows one at a time, but a loop for every one of 100,000 records is harder to follow and often slower. NumPy can draw a whole array at once. For example, `rng.integers(0, 365, N_BASE_TRADES)` returns 65,000 day offsets in one call. The resulting array has one value per baseline execution.

Some loops remain because the generation rule is naturally grouped: each archetype needs a different distribution, and each planted loss client needs three weekly events. The outer loop only walks a few profile groups or risk clients; the large ordinary population is sampled in arrays. This balance keeps the logic understandable without pretending every operation is purely vectorized.

### 8.4 Understanding the row-generation function

`make_trade_frame(...)` is a helper function. A helper packages repeated work behind a name so the same trade-column logic is not copied into the baseline, loss-event, margin-event, and forward-event sections.

| Parameter | Purpose |
| :--- | :--- |
| `client_idx` | Integer positions into the client array; the function turns these into client IDs. |
| `timestamps` | The event time for each execution. |
| `segments` | The segment category used to choose F&O/equity behavior. |
| `pnl=None` | If a caller supplies no P&L, the helper samples it; structured events supply explicit P&L. |
| `shortfall=None` | If no event flags are supplied, every row defaults to no shortfall. |
| `prefix="H"` | A short identifier prefix differentiates historical, loss, margin, and future generated IDs. |

Inside the function, `n = len(client_idx)` becomes the expected row count for the other arrays. `np.isin(segments, [...])` identifies F&O rows. Turnover uses a log-normal draw so it stays positive and can have a long upper tail. Brokerage is assigned conditionally: the F&O branch gets the exercise’s flat ₹20 amount and the equity branch gets a percentage with a cap. Finally, `pd.DataFrame({...})` aligns every same-length array under the schema’s column names.

When adding a new trade field, update the helper, the Pandera schema, the SQL table, and any data dictionary together. Otherwise a DataFrame column may not fit the database table, or a new field may enter storage without being validated.

### 8.5 Understanding the probability calibration loop

The helper `sigmoid(x)` is the logistic function. Its output is always between 0 and 1, which allows a score to be read as a probability. A positive coefficient increases the score and therefore raises the probability; a negative coefficient lowers it.

The notebook does not tune every coefficient. It holds the teaching signals constant and searches for one intercept. In each of 60 iterations:

1. Take the midpoint of a low and high intercept bound.
2. Add the midpoint to every client’s signal score.
3. Convert each score to a probability and calculate the population average.
4. If the average exceeds 16%, move the high bound down; otherwise move the low bound up.
5. Repeat with a narrower interval.

This is binary search over a monotone function: raising a common intercept raises every client’s probability. The final expected mean is close to 16%, but the random 0/1 draw can land above or below that mean. Also, changing category proportions or signal coefficients changes the intercept found by the search.

For the combined three-week-loss and shortfall terms, the score contribution is `0.60 + 0.30 + 0.60 = 1.50`. Odds are `p/(1-p)`. Adding 1.50 to a log-odds score multiplies odds by `exp(1.50) ≈ 4.48`. This comparison holds the unresolved-ticket and archetype terms constant. It describes a designed simulation rule, not a causal estimate from customers.

### 8.6 Reading a Pandera schema

Pandera’s `DataFrameSchema` maps column names to `Column` rules. `unique=True` requires values not to repeat in that column. `nullable=False` rejects missing values. `Check.isin([...])` restricts a category to known labels. `Check.ge(0)` means values must be greater than or equal to zero. `Check.in_range(18, 100)` bounds a numeric value. `strict=True` rejects columns that are not declared, which helps catch accidental extras and misspelled names.

`coerce=True` permits Pandera to convert a compatible value into the declared type before checking. Coercion is convenient for generated values, but it should not be used to disguise a semantic problem. For example, a text string containing an invalid amount should be fixed at its source, not repeatedly cast and ignored.

The SQL schema adds checks at persistence time. One subtle difference: table-level relationships such as “every ticket client is in users” need a cross-table check, so the notebook uses set comparisons in Python and `LEFT JOIN` counts in SQL. A DataFrame column rule on the ticket table alone cannot establish the parent table contains the key.

### 8.7 Reading the plots as questions

Each visualization should answer one question, not just decorate the notebook:

1. **Archetype count chart:** Did all planned behavior profiles receive clients? Are their proportions plausible for this synthetic setup?
2. **Churn-by-archetype chart:** Does the sampled label vary by profile, and how does it compare with the 16% target line?
3. **Risk-combination chart:** Does the relationship encoded by the generator appear in the observed 0/1 outcomes?
4. **Monthly segment area chart:** Are there rows in the historical months and in the November forward month? Is one segment unexpectedly absent?
5. **Ticket-state chart:** Are both open and resolved tickets represented across issue types?
6. **Portfolio histogram:** Is the right-skew visible, and does the log scale make lower and higher synthetic balances readable together?

The average of a binary label is a percentage only when interpreted as a fraction. Multiply by 100 for a percent display. A count chart and a rate chart answer different questions: a large segment can have a low rate while a small segment has a high rate.

### 8.8 Database and data-type fundamentals

The SQL schema uses several types because data has different meanings:

| Type | Meaning | Why it is used here |
| :--- | :--- | :--- |
| `VARCHAR(n)` | Text with a maximum declared length | Client IDs, channel names, and categories are textual identifiers. |
| `INTEGER` | Whole-number value | Age, label, or a 0/1 event flag. |
| `BOOLEAN` | True or false | A clear two-state field such as `resolved_flag`. |
| `DATE` | Calendar day without a time | Signup and snapshot dates. |
| `TIMESTAMP` | Date and time | Trades and support events must be ordered precisely. |
| `DECIMAL(p, s)` | Exact decimal value with precision and scale | INR values are represented to two decimal places in the database. |

For financial amounts, binary floating point can create tiny representation errors because many decimal fractions cannot be represented exactly in base 2. The schema therefore declares money columns as `DECIMAL`; NumPy/pandas use floating-point values during synthetic sampling and DuckDB converts them when inserting. If this were an accounting ledger, integer paise or carefully controlled decimal arithmetic would be preferable. This analytics exercise is not a settled cash ledger.

`NOT NULL` means a value is required. A `CHECK` is a rule that every inserted row must satisfy. A `DEFAULT` supplies a value when an insert omits that column. `CREATE TABLE IF NOT EXISTS` makes initial setup repeatable by name, but it does **not** migrate an old table to a changed definition. That is why the notebook only replaces an empty database and asks for a deliberate migration or backup when rows exist.

### 8.9 A tiny join example

The user table contains client attributes; trades contain repeated events. A join attaches a profile to its trades:

```sql
SELECT
    u.client_id,
    u.kyc_segment,
    t.segment,
    t.realized_pnl_inr
FROM users AS u
JOIN trades_fno_equity AS t
    ON t.client_id = u.client_id
WHERE t.trade_timestamp <= TIMESTAMP '2026-10-31 23:59:59'
LIMIT 5;
```

Read it in this order: `FROM` names the left-side client table; `JOIN` adds execution rows; `ON` says which key connects the rows; `WHERE` filters to the information available by T0; `LIMIT` keeps the learning example short. One client can match many trades, so the result contains one row per matching execution, not one row per client.

To restore one row per client, aggregate the trade events first:

```sql
SELECT
    client_id,
    COUNT(*) AS execution_count,
    SUM(brokerage_inr) AS brokerage_inr,
    SUM(realized_pnl_inr) AS realized_pnl_inr
FROM trades_fno_equity
WHERE trade_timestamp <= TIMESTAMP '2026-10-31 23:59:59'
GROUP BY client_id;
```

`GROUP BY client_id` creates one output group per client. `COUNT(*)` counts rows in that group; `SUM(...)` totals the requested numeric column. The `WHERE` filter must appear before aggregation so forward-window events do not leak into historical features.

### 8.10 Why a time cutoff must be exact

The cutoff is not just a date label: it is an exact timestamp. `2026-10-31` in a timestamp comparison can be interpreted as midnight at the beginning of October 31, excluding trades later that day. This project specifies `2026-10-31 23:59:59`, allowing all rows through the final second. The forward interval begins at `2026-11-01 00:00:00`, so there is no overlap or gap between historical observations and labels.

When using timezone-aware production data, a timestamp also needs a timezone convention. This synthetic dataset uses naive timestamps with an agreed project-local convention. Never silently mix UTC with exchange-local time: a trade near midnight can land on the wrong reporting day or in the wrong feature window.

### 8.11 Null values are information

`NULL` does not mean numeric zero. It means the value is missing or not applicable. An unresolved ticket has no completed resolution duration, so `resolution_hours = NULL` is semantically correct; assigning zero would falsely claim it was resolved instantly. Similarly, CSAT is absent when no survey response exists. SQL comparisons with `NULL` use three-valued logic (true, false, unknown), so use `IS NULL` and `IS NOT NULL` rather than `= NULL`.

In pandas, a nullable numeric field may appear as `NaN`; when written to DuckDB it becomes SQL `NULL`. Pandera’s nullable-column setting allows that missing value, while the row-level state assertions make sure nullability follows the ticket’s resolution state.

### 8.12 Data-quality layers and when to use them

| Layer | Example check | Failure caught |
| :--- | :--- | :--- |
| Generator assertion | Every holding snapshot equals T0 | Incorrect date logic while assembling rows |
| Pandera schema | Every `segment` belongs to its allowed category list | Typo or unexpected category before storage |
| SQL constraint | A child `client_id` references an existing user | Broken relationship at insert time |
| Warehouse audit query | Count child rows with no matching parent | Cross-table quality after data has been stored |
| Label consistency query | Compare label against forward trade existence | Misaligned churn definition or bad date boundary |
| Plot | Inspect monthly rows and category composition | Unexpected shape or distribution not captured by a simple schema |

No one check proves the dataset is realistic. Together, the checks show that it is internally consistent with the documented synthetic rules.

## 9. Validation and measured evidence

### 9.1 In-memory checks

- Exactly 15,000 unique client identifiers.
- 30,000 unique holding identifiers, all with an existing client key and a T0 snapshot date.
- Trade and ticket identifiers are unique; every child `client_id` belongs to `users`.
- Category values match the DDL enumerations.
- Monetary values that must be non-negative are checked; trade P&L may be negative.
- Resolved tickets have a duration; unresolved tickets have no duration; CSAT is only populated for resolved tickets.
- Every holding, trade, and ticket DataFrame passed its Pandera schema.

### 9.2 Persisted SQL audit

| Audit | Actual result | Pass condition |
| :--- | :---: | :--- |
| `users` rows | 15,000 | Exactly 15,000 |
| `demat_holdings` rows | 30,000 | At least 30,000 |
| `trades_fno_equity` rows | 93,776 | At least 65,000 |
| `support_tickets` rows | 8,000 | Exactly 8,000 |
| Total rows | 146,776 | Greater than 115,000 |
| Orphan holding clients | 0 | Zero |
| Orphan trade clients | 0 | Zero |
| Orphan ticket clients | 0 | Zero |
| Label mismatches against November trade existence | 0 | Zero |
| November forward executions | 27,736 | Positive; only non-churn labels have activity |
| Sampled inactivity rate | 16.25% | Close to 16% target; report actual |

The checks are assertions in the notebook. If one fails, the workflow stops rather than logging a successful outcome.

### 9.3 Visual EDA

The notebook now follows a numbered, first-person classroom flow with **47 cells and 19 code cells**. Its exploratory sections include table previews and quality checks, label count and donut charts, archetype counts and outcome rates, age distributions, city/acquisition/income cohorts, segment and exchange counts, monthly trade volume, weekday/hour heatmap, P&L and brokerage views, asset mix and invested/current scatter plots, client portfolio distributions, ticket state and resolution-time charts, a risk-combination heatmap, numeric correlations, and historical recency/frequency/brokerage views. Together these sections contain **25 plotted panels**.

Each chart section explains why I chose that chart and what to look for, following the user’s CodeAlpha and INT234 notebook conventions. Titles, axis labels, percentage annotations, mean/median lines, reference lines, readable category colors, and log scales are used where they help interpret the data. The RFM scatter adds one only for its log-scale display so clients with zero historical trades or brokerage are not silently dropped; the underlying table values remain zero.

These charts should be interpreted as **generator diagnostics**. Since the rules intentionally plant the relationships, a visible relationship confirms that the pipeline generated the designed pattern; it does not establish that the relationship holds for real clients.

These charts should be interpreted as **generator diagnostics**. Since the rules intentionally plant the relationships, a visible relationship confirms that the pipeline generated the designed pattern; it does not establish that the relationship holds for real clients.

---

## 10. Commands to reproduce the build

Run from the repository root in PowerShell. Python environment activation is omitted because environment names vary by machine.

```powershell
python -m pip install -r requirements.txt
python -m jupyter lab
```

In Jupyter, open `notebooks/01_data_generation_and_eda.ipynb` and run all cells from top to bottom. To execute it headlessly and save cell outputs back to an executed copy:

```powershell
python -m jupyter nbconvert --to notebook --execute notebooks/01_data_generation_and_eda.ipynb --output day2_executed.ipynb --output-dir notebooks --ExecutePreprocessor.timeout=600
```

The notebook is intentionally guarded: if a warehouse file already exists and contains rows, it refuses to delete or replace it. To intentionally rebuild, first make a backup of the generated database, verify that it is the local generated artifact, then remove or rename it yourself. The next clean notebook run creates a fresh database from `src/sql/01_schema.sql`. This prevents a rerun from silently destroying a populated local warehouse.

Inspect row counts directly:

```powershell
python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb', read_only=True); print(c.execute('SELECT \'users\' AS table_name, COUNT(*) AS rows FROM users UNION ALL SELECT \'demat_holdings\', COUNT(*) FROM demat_holdings UNION ALL SELECT \'trades_fno_equity\', COUNT(*) FROM trades_fno_equity UNION ALL SELECT \'support_tickets\', COUNT(*) FROM support_tickets').fetchdf().to_string(index=False)); c.close()"
```

Generated artifacts:

- `data/raw/users.parquet`
- `data/raw/demat_holdings.parquet`
- `data/raw/trades_fno_equity.parquet`
- `data/raw/support_tickets.parquet`
- `data/warehouse/finpulse_broking.duckdb`

These files are ignored by Git. Do not commit the generated database or data snapshots; commit the notebook, schema, documentation, and any future reusable source code.

---

## 11. Troubleshooting and operating notes

### `ModuleNotFoundError` for a notebook library

Install the project requirements from the repository root. If a Jupyter kernel was already running during installation, restart the kernel so it can discover the newly installed package.

### Notebook writes under `notebooks/data`

The notebook resolves the repository root by checking for `src/sql/01_schema.sql`. Keep that DDL path in the project; running the notebook from `notebooks/` or the repository root should both resolve to the same warehouse location.

### The database recreation guard raises an error

The guard is protecting non-empty work. Back up the database before an intentional rebuild. Do not weaken the guard to unconditionally unlink a database file. A schema change on a populated database should use a planned migration or a verified export-and-rebuild procedure.

### A category or constraint check fails

Compare the in-memory category values against the allowed values in `src/sql/01_schema.sql`. Change the generator or schema deliberately and keep the Pandera and SQL contracts in sync. Do not “fix” a failed check by dropping the invalid records without understanding why they were generated.

### A churn label mismatch appears

Confirm the boundaries are inclusive and use the same timezone convention in the notebook and SQL. The expected interval is November 1, 2026 00:00:00 through November 30, 2026 23:59:59. Verify that each `is_churned_30d = 0` client has at least one trade in this interval and each label `1` client has none.

### Generated data differs after a change

The seed provides repeatability for a fixed implementation, but inserting a new random draw earlier in the notebook changes later draws. Record significant generator changes in Git and re-run every validation cell after edits.

---

## 12. What the build means—and its limits

### Demonstrated

- A normalized four-table relational dataset can be generated from a reproducible notebook.
- Source rows can represent known categories and referential links at the requested scale.
- Behavioral event patterns can be expressed in actual source records and audited from those records.
- A forward-window label can be separated cleanly from an observation cutoff.
- DataFrame-level contracts and persisted SQL audits provide complementary evidence.
- DuckDB supports local SQL-first work without requiring a separate database server.

### Not demonstrated

- Real investor behavior or real-world churn prevalence.
- A production-grade account closure definition.
- Exchange-accurate prices, order lifecycle, trade settlement, or F&O margin calculations.
- A customer support SLA analysis with business calendars and ticket event history.
- A validated ₹20 fee schedule or net revenue calculation including statutory charges.
- A predictive model that generalizes to future or real brokerage cohorts.

The distinction is important: this project uses synthetic data to practice engineering and explainability, and later model metrics must be presented as synthetic demonstration results.

---

## 13. Recall questions and interview defense

### Recall

1. What does one row in `trades_fno_equity` represent, and why does that matter when calculating brokerage?
2. Why can a primary key not replace a foreign key?
3. What is the difference between an open ticket with a null resolution duration and a resolved ticket with a duration?
4. Why do all feature queries stop at T0 while label generation uses November?
5. What does an orphan FK mean, and how did this notebook check for one?
6. Why is a random churn label independent of behavior less useful for a feature/model learning exercise?
7. What does calibrating an intercept to 16% expected probability guarantee—and what does it not guarantee?
8. Why are raw one-to-many child tables dangerous to join before aggregation?

### Sample interview answers

**Why use Pandera if the database already has constraints?**  
Pandera checks the generated DataFrames before persistence and gives a Python-level contract near the point where values are created. SQL constraints protect stored relational rows. Neither fully replaces the other; I also run SQL audits for cross-table foreign keys and the forward label.

**How did you avoid label leakage?**  
I fixed T0 at October 31, 2026. Features must only use events on or before T0. The inactivity target is defined by whether any trade occurs in the separate November 1–30 forward window. The SQL audit compares the stored label with actual forward-trade existence.

**Is the 16.25% churn figure a business finding?**  
No. The generator’s logistic intercept targets a 16% expected synthetic prevalence. Sampling yields 16.25% for this seed. It demonstrates a pipeline and is not an estimate from real customers.

**How do you know the loss-streak signal exists in the data rather than only in code?**  
The generator writes negative F&O execution rows in three adjacent weeks, while reserving those clients’ baseline F&O segments in those weeks. The signal is available to later SQL from weekly realized P&L; the hidden generator control is not persisted.

**What would you improve before using real broking data?**  
Agree on an operational churn definition with the business, use secure governed sources, model orders separately from fills, source actual broker/exchange charge components and margin events, define event-time and timezone semantics, validate against source systems, and establish privacy and access controls.

---

## 14. Day 3 handoff

Day 3 will build SQL-first client features from the persisted tables. Recommended initial feature families:

| Feature family | Example | Allowed source window |
| :--- | :--- | :--- |
| Recency | Days since last execution | Trades at or before T0 |
| Frequency | Number of executions in recent 30/90/365 days | Trades at or before T0 |
| Monetary | Turnover and brokerage totals | Trades at or before T0 |
| Temporal | Average days between executions; active-month count | Trades at or before T0 |
| F&O risk | Negative weekly P&L streak, loss-to-deposit ratio | F&O trades at or before T0 |
| Margin | Shortfall count and recency | Trade flags at or before T0 |
| Service | Open-ticket count, unresolved-ticket age, resolution time | Tickets created at or before T0 |
| Portfolio | Current value, unrealized P&L, pledged share | Holdings snapshot at T0 |

Use CTEs to keep steps readable, aggregate each child table to one row per client before joining, and use window functions such as `LAG` for time ordering. Keep November trades out of feature CTEs. Compare the resulting ABT’s client count and churn target with this Day 2 contract.

### Files produced or updated

- [`notebooks/01_data_generation_and_eda.ipynb`](../../../notebooks/01_data_generation_and_eda.ipynb) — reproducible generation, plotting, validation, and DuckDB audit.
- [`src/sql/01_schema.sql`](../../../src/sql/01_schema.sql) — explicit support resolution status and null rules.
- [`src/config.py`](../../../src/config.py) — commented shared project paths, cutoff values, and random seed.
- [`requirements.txt`](../../../requirements.txt) and [`Makefile`](../../../Makefile) — commented dependency roles and setup targets.
- [`data/raw/README.md`](../../../data/raw/README.md) — snapshot layout and handling.
- [`data/warehouse/README.md`](../../../data/warehouse/README.md) — generated warehouse and temporal contract.
- [`notebooks/README.md`](../../../notebooks/README.md) — notebook index and Day 2 status.
- [`COMMANDS_RUNBOOK.md`](./COMMANDS_RUNBOOK.md) — commands retained after successful verification.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
