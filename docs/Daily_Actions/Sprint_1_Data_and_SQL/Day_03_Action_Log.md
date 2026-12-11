<div align="center">
<p><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# Day 3 · SQL Feature Engineering and RFM

<p>
  <img src="https://img.shields.io/badge/SPRINT-1%20%7C%20DATA%20%26%20SQL-1D3557?style=for-the-badge" alt="Sprint 1 Data and SQL" />
  <img src="https://img.shields.io/badge/DAY-03-00B4D8?style=for-the-badge" alt="Day 3" />
  <img src="https://img.shields.io/badge/FEATURES-38-7C3AED?style=for-the-badge" alt="38 model features" />
  <img src="https://img.shields.io/badge/ABT-15K%20CLIENTS-0284C7?style=for-the-badge" alt="15,000 clients" />
  <img src="https://img.shields.io/badge/POINT--IN--TIME-PASSED-16A34A?style=for-the-badge" alt="Point-in-time checks passed" />
</p>

### A beginner-friendly walkthrough of building one SQL feature row per broking client
</div>

---

## Day 3 at a glance

| Roadmap check | Measured result |
| :--- | :--- |
| Client rows in the ABT | **15,000** |
| Unique client IDs | **15,000** |
| Model feature columns | **38**, plus `client_id` and `is_churned_30d` |
| Rows with any NULL feature | **0** |
| Recency, frequency, monetary quintile bounds | **1–5** for all three |
| Latest historical trade used | **2026-10-31 15:28:00**, before T0 |
| Latest historical ticket used | **2026-10-31 22:47:00**, before T0 |
| Latest holdings snapshot used | **2026-10-31**, the T0 snapshot date |
| Label mismatches against `users` | **0** |
| SQL notebook errors | **0** |

The ABT contains 40 physical columns: one client key, 38 model features, and one outcome label. The key and label are not counted among the 38 predictors.

## Contents

1. [Purpose and outcome](#1-purpose-and-outcome)
2. [First principles: feature rows, CTEs, and windows](#2-first-principles-feature-rows-ctes-and-windows)
3. [Feature contract: all 38 fields](#3-feature-contract-all-38-fields)
4. [The SQL pipeline map](#4-the-sql-pipeline-map)
5. [How to read the SQL file](#5-how-to-read-the-sql-file)
6. [Point-in-time and missing-value decisions](#6-point-in-time-and-missing-value-decisions)
7. [Notebook walkthrough and visual EDA](#7-notebook-walkthrough-and-visual-eda)
8. [Verification evidence](#8-verification-evidence)
9. [Commands to reproduce and inspect the build](#9-commands-to-reproduce-and-inspect-the-build)
10. [SQL learning examples](#10-sql-learning-examples)
11. [Known limits and interpretation](#11-known-limits-and-interpretation)
12. [Recall and interview practice](#12-recall-and-interview-practice)
13. [Day 4 handoff](#13-day-4-handoff)

---

## 1. Purpose and outcome

Day 2 created the source warehouse: synthetic clients, portfolio holdings, trade executions, and support tickets. Day 3 turns those events into a **client-level analytical base table (ABT)**. Each ABT row summarizes what was known about one client by the observation cutoff, so the next stage can train and evaluate churn models from a stable feature set.

The implementation is SQL-first. The complete feature pipeline lives in [`src/sql/02_build_features.sql`](../../../src/sql/02_build_features.sql); the notebook [`02_sql_feature_engineering_eda.ipynb`](../../../notebooks/02_sql_feature_engineering_eda.ipynb) runs that file, displays the feature dictionary, verifies the results, and visualizes selected distributions. Python is used to orchestrate DuckDB and make plots. Feature creation itself is not implemented with Pandas loops.

### Outcome

DuckDB materialized `client_features_abt` with 15,000 unique clients, 38 non-key/non-label model features, and the separate `is_churned_30d` outcome. The executed Day 3 notebook passed every assertion: no NULLs in model features, RFM score bounds 1–5, timestamps at or before T0, and exact label agreement with the source `users` table.

---

## 2. First principles: feature rows, CTEs, and windows

### 2.1 What is an ABT?

An analytical base table is a modeling-ready table with a defined row grain. This one has **one row per `client_id`**. Child events such as executions and support tickets can have many rows per client, so the SQL first summarizes each event table to client grain and only then joins those summaries to the profile row.

This order prevents join fan-out. If a client has 4 trades and 3 tickets, a raw trade-to-ticket join can create 12 rows. Summing turnover after that join would count each trade three times. Aggregating trades and tickets independently first avoids that multiplication.

### 2.2 A CTE is a named query step

A **common table expression (CTE)** is a temporary named result declared with `WITH`. The Day 3 SQL reads like a sequence of small transformations:

1. Define the cutoff and month boundaries.
2. Select one client profile per account.
3. Filter trades to the historical observation window.
4. Calculate neighboring-event gaps and rolling activity.
5. Aggregate trades, F&O outcomes, holdings, and support independently.
6. Join the summaries at client grain.
7. Assign RFM quintile scores.
8. Materialize the final table.

CTEs do not create permanent intermediate tables unless explicitly materialized. Their main benefit here is to let a beginner inspect one named transformation at a time and let a reviewer follow the data lineage.

### 2.3 Window functions preserve event rows

A **window function** calculates a result using a related set of rows while leaving the current row present. `GROUP BY` collapses several rows into one group; a window function can calculate a prior timestamp, running sum, or rank for each row in the original grain.

`LAG(value)` looks backward within an ordered client partition. `LEAD(value)` looks forward within that same historical partition. The SQL orders by both timestamp and trade ID to make equal-time executions deterministic. Both neighbors are drawn only from the historical CTE filtered at T0, so `LEAD` never looks into November.

The CTE uses `LAG` to calculate the gap from the previous trade and `LEAD` to calculate the gap to the next trade. The average of one set of adjacent gaps and the maximum of the other describe the same within-history intervals. This demonstrates both functions while keeping each result interpretable.

### 2.4 `RANGE` measures time distance; `ROWS` counts records

`ROWS BETWEEN 9 PRECEDING AND CURRENT ROW` means the current row plus the previous nine ordered rows. Those rows could cover ten minutes or ten months. A `RANGE` frame instead applies a distance to its ordering value. The rolling-turnover CTE orders by calendar date and uses `RANGE BETWEEN INTERVAL 29 DAYS PRECEDING AND CURRENT ROW`, covering the 30 calendar dates ending at T0.

The SQL adds one T0 anchor date for each client. That detail matters: without an anchor, a rolling window ending on each client’s last active trade date would end before T0 for an inactive client. The anchor ensures the rolling sum is evaluated at the same cutoff for everyone.

DuckDB documents `LAG`, `LEAD`, `NTILE`, and interval-based `RANGE` frames in its [window function guide](https://duckdb.org/docs/stable/sql/functions/window_functions). PostgreSQL also documents these window functions and frame behavior in its [window function reference](https://www.postgresql.org/docs/current/functions-window.html) and [SQL expression/frame reference](https://www.postgresql.org/docs/current/sql-expressions.html). Function behavior is conceptually similar, but SQL dialects differ; this delivered query is verified on DuckDB 1.5.6.

### 2.5 What does RFM mean?

RFM stands for **recency, frequency, and monetary value**:

- **Recency:** how long since a client last traded. Lower days means more recent activity.
- **Frequency:** how many execution rows a client had over 365 days.
- **Monetary value:** synthetic brokerage accumulated over 365 days.

`NTILE(5)` splits the ordered client population into five near-equal groups. Here score 5 always means the higher/better side of the measure: most recent for recency, highest trade count for frequency, and highest brokerage for monetary value. The client ID is a stable tie-breaker; tied values can therefore be split between adjacent tiles to keep groups balanced.

---

## 3. Feature contract: all 38 fields

`client_id` identifies the row and `is_churned_30d` is the outcome. Neither is one of the 38 model features.

| # | Feature | Group | Definition |
| :---: | :--- | :--- | :--- |
| 1 | `age` | Profile | Synthetic client age in years. |
| 2 | `client_tenure_days` | Profile | Calendar days from signup date to T0. |
| 3 | `initial_margin_dep` | Profile | Synthetic initial margin deposit in INR. |
| 4 | `rm_assigned_flag` | Profile | 1 when a relationship manager is assigned. |
| 5 | `city_tier` | Profile | Synthetic city-tier category. |
| 6 | `acquisition_channel` | Profile | Synthetic account-acquisition category. |
| 7 | `kyc_segment` | Profile | Simplified synthetic KYC/product segment. |
| 8 | `annual_income_band` | Profile | Synthetic annual income category. |
| 9 | `inactive_30d_flag` | Activity | 1 when there are no executions in the 30-day lookback. |
| 10 | `inactive_60d_flag` | Activity | 1 when there are no executions in the 60-day lookback. |
| 11 | `inactive_90d_flag` | Activity | 1 when there are no executions in the 90-day lookback. |
| 12 | `trade_count_365d` | Activity | Execution-row count in the 365-day lookback. |
| 13 | `days_since_last_trade` | Activity | Calendar days between the last historical execution and T0. If there is no trade, client tenure is used as the no-observed-trade proxy. |
| 14 | `avg_inter_trade_gap_days` | Activity | Average interval between adjacent historical executions, in days. |
| 15 | `max_inter_trade_gap_days` | Activity | Largest interval between neighboring historical executions, in days. |
| 16 | `rolling_turnover_30d_inr` | Activity | Turnover summed across the 30 calendar dates ending at T0. |
| 17 | `turnover_90d_inr` | Activity | Turnover during the 90-day historical lookback. |
| 18 | `brokerage_90d_inr` | Activity | Synthetic brokerage during the 90-day historical lookback. |
| 19 | `turnover_365d_inr` | Activity | Turnover during the 365-day historical lookback. |
| 20 | `brokerage_365d_inr` | Activity | Synthetic brokerage during the 365-day historical lookback. |
| 21 | `current_month_trade_count` | Activity | Execution count for October 2026 through T0. |
| 22 | `previous_month_trade_count` | Activity | Execution count for September 2026. |
| 23 | `mom_order_velocity_change_pct` | Activity | Percentage change in October execution count versus September. When September is zero, the undefined change is represented as zero and the prior-month count remains available separately. |
| 24 | `fno_trade_count_90d` | F&O risk | F&O execution count in the 90-day lookback. |
| 25 | `fno_realized_pnl_90d_inr` | F&O risk | Net realized F&O P&L in INR for the 90-day lookback. |
| 26 | `fno_loss_trade_count_90d` | F&O risk | Number of F&O executions with negative realized P&L. |
| 27 | `fno_loss_weeks_90d` | F&O risk | Number of weeks with a net-negative F&O P&L total. |
| 28 | `fno_loss_to_deposit_pct_90d` | F&O risk | Gross realized F&O losses divided by initial margin deposit, expressed as a percentage. |
| 29 | `margin_shortfall_count_90d` | F&O risk | Number of flagged execution rows in the 90-day lookback. |
| 30 | `holdings_count` | Portfolio | Number of holdings in the T0 snapshot. |
| 31 | `portfolio_invested_value_inr` | Portfolio | Sum of invested values in the T0 holdings snapshot. |
| 32 | `portfolio_current_value_inr` | Portfolio | Sum of current values in the T0 holdings snapshot. |
| 33 | `portfolio_unrealized_pnl_pct` | Portfolio | Portfolio-level return: total current-minus-invested value divided by total invested value. |
| 34 | `open_ticket_count_90d` | Support | Unresolved tickets created in the 90-day lookback. |
| 35 | `escalated_ticket_count_90d` | Support | Escalated tickets created in the 90-day lookback. |
| 36 | `recency_quintile` | RFM | 1 = least recent; 5 = most recent. |
| 37 | `frequency_quintile` | RFM | 1 = fewest 365-day executions; 5 = most. |
| 38 | `monetary_quintile` | RFM | 1 = lowest 365-day brokerage; 5 = highest. |

### Definitions that matter

- The inactivity flags above are **historical lookback features**. The target label is different: it describes whether a client traded in the forward November window.
- Turnover is synthetic traded notional, not net cash flow or portfolio value.
- Brokerage follows Day 2 assumptions; it is not total revenue after statutory charges.
- Margin shortfall count counts flagged execution rows in the simplified schema, not an official margin call or penalty count.
- F&O loss-to-deposit uses gross negative P&L magnitude so profitable executions do not cancel loss exposure in the numerator.
- All windows are relative to the fixed T0. No feature is calculated from an event after T0.

---

## 4. The SQL pipeline map

```mermaid
flowchart TD
    U[users: profile + separate target] --> P[client_profile]
    T[trades_fno_equity] --> HT[historical_trades filtered at T0]
    H[demat_holdings] --> HS[holding_summary at T0]
    S[support_tickets] --> SS[support_summary before T0]
    HT --> O[ordered events]
    O --> G[LAG / LEAD gaps]
    HT --> TS[trade and F&O summaries]
    HT --> D[daily turnover]
    D --> A[T0 anchor for every client]
    A --> R[RANGE 30-day turnover]
    P --> F[feature_values: one row per client]
    TS --> F
    G --> F
    R --> F
    HS --> F
    SS --> F
    F --> Q[NTILE RFM scores]
    Q --> ABT[(client_features_abt)]
```

The pipeline first filters and summarizes at the source table’s natural grain. `feature_values` is where those per-client summaries meet the profile. RFM ranking occurs after one row per client has been established, so each client receives exactly one score for each RFM dimension.

---

## 5. How to read the SQL file

Open [`02_build_features.sql`](../../../src/sql/02_build_features.sql). It has comments before the table build and each major CTE. Read each section in this order: purpose comment, input grain, transformation, output grain.

| SQL section | Input grain | Output grain | Why it exists |
| :--- | :--- | :--- | :--- |
| `cutoff` | One constant row | One constant row | Centralizes T0 and September/October boundaries. |
| `client_profile` | One user row per client | One client row | Provides profile columns and the separate outcome. |
| `historical_trades` | One execution per row | One historical execution per row | Excludes every trade timestamp after T0. |
| `ordered_trade_events` | Historical execution | Historical execution | Adds previous and next timestamps using `LAG`/`LEAD`. |
| `trade_gap_summary` | Historical execution with neighbors | One client row | Reduces inter-trade gaps to average and maximum. |
| `trade_summary` | Client joined to historical events | One client row | Calculates lookback activity, money, velocity inputs, and F&O outcomes. |
| `fno_weekly_pnl` | Historical F&O execution | One client-week row | Totals net F&O result within a calendar week. |
| `fno_weekly_summary` | Client-week | One client row | Counts weeks whose aggregate F&O P&L is negative. |
| `daily_turnover` | Historical trade | One client-date row | Reduces turnover before applying the time range. |
| `cutoff_turnover_anchor` | Client profile | One client row | Adds a common date where each rolling window ends. |
| `rolling_turnover_by_day` | Client-date plus anchor | Client-date | Uses a 30-calendar-day `RANGE` window. |
| `rolling_turnover_summary` | Client-date | One client row | Keeps the T0 anchor result. |
| `holding_summary` | Holding snapshot rows | One client row | Aggregates only the snapshot dated T0. |
| `support_summary` | Historical tickets | One client row | Counts open and escalated tickets created in 90 days. |
| `feature_values` | One row from each summary | One client row | Coalesces absent event aggregates to zero and derives ratios. |
| `ranked_features` | One feature row per client | One client row | Applies three `NTILE(5)` windows. |
| Final `SELECT` | Ranked client row | One ABT row per client | Publishes ID, exactly 38 features, and target. |
| `client_features_build_audit` | Source table timestamps | One audit row | Records maximum eligible event dates for notebook assertions. |

### Why summarize before joining?

`trade_summary`, `holding_summary`, and `support_summary` each return at most one row per client. Joining these summaries cannot multiply one client’s trade sums by their number of tickets. This is a core analytical SQL pattern: reduce many-side facts to the target grain before combining them.

### Why `COALESCE` and guarded division?

Some clients have no event in a lookback. SQL `SUM` over no matching values can return `NULL`, even when a count expression is zero. `COALESCE(value, 0)` makes the model feature explicit. Ratios guard against a zero denominator. Those rules are why the notebook can assert that all 38 model feature columns have zero NULL rows.

### Why materialize an audit row?

The `client_features_build_audit` table records the maximum eligible timestamp from each temporal source. It gives the notebook concrete values to compare with T0. The SQL feature source itself also includes explicit `<= T0` predicates; the audit supports review and regression checking.

---

## 6. Point-in-time and missing-value decisions

### Historical and forward windows

T0 is **October 31, 2026 at 23:59:59**. Every feature event must satisfy timestamp `<= T0`. Day 2’s target is based on trade activity from November 1 through November 30. The query reads `is_churned_30d` from `users` only to carry the outcome to the ABT; it never joins November executions into feature CTEs.

```mermaid
timeline
    title Model observation and outcome periods
    2025-11 : Historical synthetic source period begins
    2026-08 : 90-day lookback begins approximately
    2026-09 : Previous calendar month for velocity
    2026-10 : Current calendar month through T0
    2026-10-31 : T0; feature information stops
    2026-11-01 : Forward target window begins
    2026-11-30 : Forward target window ends
```

### Handling inactivity and recency when there is no trade

The 30/60/90-day flags are 1 when their matching historical trade count is zero. `days_since_last_trade` uses the latest eligible execution date. If there is no observed trade, the SQL uses client tenure as a proxy so the field stays defined. This is an explicit synthetic convention, not a claim that tenure equals a real account’s inactivity age.

### Handling zero denominators

The monthly velocity formula is `(current_month_count - previous_month_count) / previous_month_count × 100`. When September’s count is zero, that percentage has no finite value. To meet the non-null model contract, this pipeline records `0.0` and retains the September count as a separate feature so the model can distinguish the cases.

The F&O loss/deposit ratio becomes zero when the synthetic initial deposit is zero. Portfolio return becomes zero if total invested value is zero. Both decisions are explicit in SQL rather than hidden behind a later imputer.

### RFM direction

`recency_quintile` orders days-since-trade from worst to best so score 5 is the most recent. Frequency and monetary scores are ordered low to high. `NTILE` produces integer scores from 1 through 5; checks confirmed all three ranges are exactly 1–5.

---

## 7. Notebook walkthrough and visual EDA

The executed notebook has numbered sections and short code comments in the same style as Day 2. It now contains 29 cells and 16 code cells, including two added visual-analysis sections.

| Notebook step | What I do | What I learn |
| :--- | :--- | :--- |
| 1 | Connect to the Day 2 DuckDB and run the SQL file | SQL remains the feature-engineering source of truth. |
| 2 | Explain CTE, window, `RANGE`, and RFM concepts | The query syntax connects to the event model. |
| 3 | List and display the 38-feature dictionary | Every field has an explicit meaning and group. |
| 4 | Check client grain, columns, nulls, quintiles, cutoff, and label | The materialized result satisfies the roadmap contract. |
| 5 | Compare target rates across RFM quintiles | Understand the direction of each score. |
| 6 | Plot inactivity windows and monthly trade velocity | See short-window activity and month change. |
| 7 | Plot F&O loss risk, portfolio, and support outcomes | Compare event and snapshot feature distributions. |
| 8 | Plot a selected numeric correlation matrix | Use correlation as a descriptive screening tool. |

The visualization cells query DuckDB into small result frames for plotting. They do not rebuild features in Python. Charts include RFM outcome rates, a recency-by-frequency heatmap with cell counts, inactivity shares, monthly velocity, turnover and brokerage distributions, a 30-day-versus-90-day turnover scatter, F&O loss metrics, portfolio values, support counts, and selected feature correlations.

### What to look for in each visual

- **RFM rate plots:** score 5 should represent the more recent, more frequent, or higher-brokerage side by design. The churn rate is still a sampled synthetic outcome.
- **Inactivity flags:** 90-day inactivity should not be less common than 30-day inactivity because the longer window is harder to satisfy with recent activity.
- **Monthly velocity:** high positive or negative values can occur when the prior month has a small non-zero count. Rows with zero prior-month count use the documented zero sentinel.
- **F&O risk:** compare weekly loss count and gross loss/deposit ratio with the outcome; these were intentionally part of the synthetic churn mechanism.
- **Portfolio:** use a log axis to keep a right-skewed synthetic value distribution readable.
- **Support:** open and escalated counts are descriptive indicators, not an SLA or customer-service causality study.
- **Correlation:** the 0/1 label and heavy-tailed amounts can make Pearson correlation incomplete; do not interpret it causally.

---

## 8. Verification evidence

The notebook ran all cells successfully and completed its SQL assertions.

| Check | Query/result | Observed |
| :--- | :--- | :---: |
| ABT row count | `COUNT(*)` | 15,000 |
| Unique client grain | `COUNT(DISTINCT client_id)` | 15,000 |
| ABT columns | 1 ID + 38 features + 1 target | 40 |
| Model features | Exclude key and target | 38 |
| Model feature NULL rows | Any of the 38 columns NULL | 0 |
| Recency quintile min/max | `MIN`, `MAX` | 1, 5 |
| Frequency quintile min/max | `MIN`, `MAX` | 1, 5 |
| Monetary quintile min/max | `MIN`, `MAX` | 1, 5 |
| Latest trade feature timestamp | From audit table | 2026-10-31 15:28:00 |
| Latest support feature timestamp | From audit table | 2026-10-31 22:47:00 |
| Latest holding snapshot | From audit table | 2026-10-31 |
| Label mismatches | Join to `users` on client ID | 0 |
| Stored notebook execution errors | Error outputs in code cells | 0 |

The measured label share in this generated dataset remains **16.25%**. That is a synthetic sample outcome, not an observed brokerage churn rate.

### Why 40 columns means 38 model features

The ABT needs a row key to join to clients and an outcome to evaluate supervised learning. `client_id` is an identifier, not a behavioral predictor. `is_churned_30d` is the target, not a feature. Removing those two columns from the 40-column table leaves exactly 38 model features.

---

## 9. Commands to reproduce and inspect the build

Run commands from the repository root in PowerShell.

Execute the Day 3 notebook:

```powershell
python -m jupyter nbconvert --to notebook --execute notebooks/02_sql_feature_engineering_eda.ipynb --output day3_executed.ipynb --output-dir notebooks --ExecutePreprocessor.timeout=900
```

The notebook opens the existing Day 2 warehouse and reruns the idempotent feature-table build. It does not recreate the source tables.

Inspect the materialized table in Python:

```powershell
python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb', read_only=True); print(c.execute('SELECT COUNT(*) AS rows, COUNT(DISTINCT client_id) AS clients FROM client_features_abt').fetchdf().to_string(index=False)); print(c.execute('SELECT * FROM client_features_build_audit').fetchdf().to_string(index=False)); c.close()"
```

Inspect a small sample:

```powershell
python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb', read_only=True); print(c.execute('SELECT client_id, inactive_30d_flag, trade_count_365d, days_since_last_trade, fno_loss_weeks_90d, recency_quintile, frequency_quintile, monetary_quintile, is_churned_30d FROM client_features_abt LIMIT 10').fetchdf().to_string(index=False)); c.close()"
```

Inspect the SQL source directly:

```powershell
Get-Content src/sql/02_build_features.sql
```

The derived ABT and audit are local database tables. The versioned SQL and executed notebook are the reproducible build record.

---

## 10. SQL learning examples

### 10.1 Compare one trade with its previous trade

```sql
SELECT
    client_id,
    trade_timestamp,
    LAG(trade_timestamp) OVER (
        PARTITION BY client_id
        ORDER BY trade_timestamp, trade_id
    ) AS previous_trade_timestamp
FROM trades_fno_equity
WHERE trade_timestamp <= TIMESTAMP '2026-10-31 23:59:59';
```

`PARTITION BY client_id` restarts the ordered history for each client. `ORDER BY` defines which trade is earlier. `LAG` returns the previous timestamp, or NULL for a client’s first eligible trade. Filtering before the window ensures the function only sees the historical event set.

### 10.2 Make a rolling time window end on the same date

```sql
SUM(daily_turnover_inr) OVER (
    PARTITION BY client_id
    ORDER BY trade_date
    RANGE BETWEEN INTERVAL 29 DAYS PRECEDING AND CURRENT ROW
)
```

Because the ordering value is a date, `RANGE` uses elapsed calendar distance. A `ROWS` frame would instead count a fixed number of daily records; a client with missing activity dates could cover a different number of days. The query’s per-client cutoff anchor makes the current row date T0.

### 10.3 Assign an RFM score

```sql
NTILE(5) OVER (
    ORDER BY brokerage_365d_inr ASC, client_id
) AS monetary_quintile
```

This orders clients from the lower 365-day brokerage totals to the higher totals and splits the ordered rows into five near-equal buckets. Client ID is used as a deterministic tie-breaker. Higher score means a higher brokerage bucket.

---

## 11. Known limits and interpretation

- All inputs are synthetic; feature relationships and churn prevalence are generator choices.
- F&O margin shortfalls are flags in the source table, not official exchange/broker calculations.
- Brokerage fields follow the Day 2 teaching assumption and omit statutory charges.
- `trade_count` counts execution rows because the schema does not model a parent order ID.
- `fno_loss_weeks_90d` counts calendar weeks with generated F&O rows whose net weekly P&L is negative. It does not assign zero-trade weeks as gains or losses.
- A zero prior-month trade count makes percentage change undefined; the chosen zero sentinel is paired with previous-month count.
- Quintiles are relative to this generated population. They are not fixed business thresholds and may change when the cohort changes.
- Feature columns include categoricals such as `city_tier`; a later model pipeline must encode categorical columns inside the training workflow.
- The window functions are documented by both DuckDB and PostgreSQL, but dialect-specific date functions and syntax still require translation if moving this SQL to PostgreSQL.

---

## 12. Recall and interview practice

1. Why can joining raw trades directly to raw support tickets inflate turnover?
2. How is a window function different from `GROUP BY`?
3. Why does `LEAD` not introduce future leakage in this query?
4. What does the T0 anchor row do for a rolling turnover window?
5. Why use a time-based `RANGE` rather than a fixed `ROWS` frame here?
6. How does a 30-day inactivity flag differ from the 30-day churn target?
7. Why is F&O loss-to-deposit based on gross losses rather than net P&L?
8. What do RFM scores 1 and 5 mean in this project?
9. Why are `client_id` and `is_churned_30d` excluded from the 38 model predictors?
10. What is the documented fallback when September trade count is zero?

### Short interview answer

“I created a client-grain ABT with 38 SQL features. I used separate CTEs to filter historical events, calculate LAG/LEAD inter-trade gaps, aggregate each child table before joining, anchor a 30-day RANGE turnover window at T0, and assign three RFM quintiles with NTILE. I kept the future label separate, then asserted client grain, zero feature NULLs, 1–5 quintile bounds, cutoff timestamps, and target agreement.”

---

## 13. Day 4 handoff

Day 4 can use `client_features_abt` as its modeling input. Before training:

1. Exclude `client_id` from predictors and keep it for row tracking.
2. Separate `is_churned_30d` as the target.
3. Encode categorical columns inside a pipeline fit only on the training fold.
4. Use a time-aware validation strategy and prevent transforms from seeing future holdout data.
5. Inspect imbalance and compare model metrics against a simple baseline.
6. Re-check that every model feature remains within T0 when the feature query evolves.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>


---

## 14. Learn the financial data vocabulary used in this build

A new data scientist can read the SQL more confidently by separating the four business ideas represented by the source tables.

| Term | Plain-language meaning in this project | Why it matters to the feature table |
| :--- | :--- | :--- |
| Client / account | One brokerage customer represented by `client_id`. | This is the final row grain: one ABT row per client. |
| Demat holding | A position in a security stored in an account, captured here as a date-stamped snapshot. | Many positions belong to one client, so they are aggregated at the T0 snapshot. |
| Execution | A synthetic completed trade row, with segment, timestamp, turnover, brokerage, and realized P&L. | One client can have many executions; these are the primary behavioral events. |
| Turnover | The notional value of executed activity. | It measures trading volume, not portfolio wealth or cash deposited. |
| Brokerage | The simplified synthetic transaction fee recorded by this generator. | It is a teaching proxy for activity value; it is not the broker's full net revenue. |
| Realized P&L | Profit or loss recorded for an execution after it is closed in this simplified data. | Negative values can be summed into loss measures for the F&O risk features. |
| Initial margin deposit | A synthetic starting deposit used as the denominator for one risk ratio. | It scales gross losses to the client's deposit size. It is not a live margin balance. |
| F&O | Futures and options, represented by `FNO_INDEX` and `FNO_STOCK` segments. | These rows have realized P&L and simplified margin-shortfall signals. |
| Support escalation | A ticket marked for escalated handling in the synthetic service table. | The historical count can describe service friction known by T0. |
| Churn label | In this project, no execution in the forward 30-day label period. | It is the outcome to learn later, not a feature to feed into training. |

These are project-specific definitions. Real brokerage systems may distinguish orders, partial fills, exchange trades, settlements, charges, collateral, and customer-service states in more detail.

### 14.1 Why a trade row is not necessarily an order

The source table records synthetic execution rows. One submitted order can produce several partial fills in a production brokerage system, but the teaching schema does not contain a parent `order_id`. Consequently, `trade_count_365d` means the number of execution rows, not the number of customer decisions or submitted orders. This is why the feature name says trade count rather than claiming to count orders.

### 14.2 Why turnover is not account value

A client may trade the same capital several times. Summing notional turnover can therefore be much larger than the client's assets. The holdings table instead captures an asset snapshot. This build keeps turnover, brokerage, and portfolio value as separate measures because they answer different questions:

- Turnover describes the scale of executed activity.
- Brokerage describes the synthetic fees associated with activity.
- Portfolio value describes the marked value of holdings at a snapshot.
- Initial margin deposit is a synthetic risk denominator.

Combining them under one vague label such as ?client value? would hide important differences in both units and business meaning.

---

## 15. Follow one client through the transformations

The following small example shows why the query is staged. Imagine client `FP000123` has three historical executions, one holding row, and two support tickets by T0. The numbers are illustrative and are not a second dataset.

| Source event | Example value | What the SQL does |
| :--- | :--- | :--- |
| Trade A | 2026-09-05, turnover ?10,000 | Keeps it because it is before T0. |
| Trade B | 2026-10-04, turnover ?20,000 | Keeps it and measures its gap from Trade A. |
| Trade C | 2026-10-25, turnover ?5,000 | Keeps it; the T0 rolling window includes it. |
| Holding snapshot | 2026-10-31, invested ?40,000, current ?42,000 | Includes it because its snapshot date equals T0. |
| Open support ticket | 2026-10-20 | Counts it if created inside the 90-day lookback. |
| Escalated support ticket | 2026-07-01 | Excludes it if it is outside the 90-day lookback. |
| Forward November execution | 2026-11-08 | Never enters a feature CTE; it belongs to the outcome period. |

The trade summary can then report 3 executions over the 365-day window, ?35,000 turnover across those three example rows, the last trade date of October 25, and 6 calendar days since that trade at T0. The holding summary reports one position and a portfolio return of `(?42,000 - ?40,000) / ?40,000 = 5%`. The support summary reports one open ticket and no in-window escalations. Those summaries join once to the profile row. The row is then assigned RFM scores relative to the other clients in this cohort.

The example makes a key distinction visible: a September trade can contribute to 365-day RFM while not contributing to the last 30-day turnover. Each feature has its own explicitly defined window.

---

## 16. Deeper walkthrough of the SQL calculations

### 16.1 Window order and tie handling

For each client, the event sequence is ordered by `trade_timestamp, trade_id`. A timestamp alone might not be unique: two synthetic executions could share the same second. `trade_id` provides a stable second sort key, so the previous/next event relationship is repeatable. This does not claim that the trade ID encodes market sequence; it is simply a deterministic tie-breaker.

For timestamps `10:00`, `10:10`, and `10:40`, `LAG` sees previous gaps of `NULL`, 10 minutes, and 30 minutes. `LEAD` sees next gaps of 10 minutes, 30 minutes, and `NULL`. Aggregation ignores the missing edge gaps. With only one historical trade, both average and maximum gap become missing at the summary stage and are then set to zero in `feature_values`. Here zero means ?no measurable pair of trades,? not ?the client traded twice at the same instant.?

### 16.2 Nested time windows

The 30-, 60-, and 90-day flags are nested. If a client has no trade in the 90-day window, that client must also have no trade in 60 days or 30 days. If the 30-day flag is 1, the 60- and 90-day flags should also be 1. The reverse does not have to hold: a client might have traded 45 days ago, which gives 30-day inactivity but not 60-day inactivity.

That nesting gives a useful sanity check for future changes. The current SQL definitions use the same strict lower-bound style (`timestamp > T0 - interval`) and the same inclusive upper cutoff, so they use consistent boundaries. An event exactly at the lower boundary is not counted by the current predicates; this is a deliberate half-open lookback convention.

### 16.3 Month-over-month velocity

The monthly counts use calendar boundaries rather than ?the last 30 days.? For this October 31 cutoff, the current month is October 1 through October 31 at T0, and the prior month is September 1 through September 30. If September has 10 execution rows and October has 15, the change is `(15 - 10) / 10 ? 100 = 50%`. If September has 0, a percentage is undefined. The query uses a zero sentinel and keeps the prior count as its own feature; the notebook's distribution plot will therefore contain a visible pile at zero that includes both genuine flat activity and the zero-prior-count convention. Always inspect the two month-count columns before interpreting a velocity value of zero.

### 16.4 F&O loss features

Net realized P&L answers ?what remained after positive and negative realized outcomes were combined?? Gross loss answers ?how large were the negative outcomes before profitable trades offset them?? For losses of ??2,000 and ??3,000, plus a gain of ?4,000:

- Net P&L is `??1,000`.
- Gross loss magnitude is `?5,000`.
- With an initial deposit of ?50,000, gross loss-to-deposit is `10%`.

These measures are related, but not interchangeable. The loss-week count adds a time-bunched view: each calendar week is first netted, then a week counts when its total is below zero. A week with several trades is still one loss week. These are synthetic teaching signals, not a regulatory risk calculation.

### 16.5 Portfolio return aggregation

For multiple holdings, the SQL computes a portfolio-level weighted return as total unrealized P&L divided by total invested value. It does not average each holding's percentage return, because that would give a ?1,000 position the same weight as a ?100,000 position. If the total invested amount is zero, the SQL uses 0 to satisfy the numeric feature contract. Real systems would typically inspect why a zero-investment row exists before deciding how to model it.

### 16.6 RFM score direction and ties

Traditional RFM discussions can use different score directions. This project defines the meaning directly: score 5 is favorable/high for every field, including recency. Since a larger `days_since_last_trade` is worse, the recency ordering is reversed; the highest score goes to the lowest number of days. Frequency and monetary order from low to high. The `client_id` secondary sort makes ties deterministic, but it also means a block of equal values can be split across neighboring quintiles. `NTILE(5)` prioritizes similarly sized groups rather than preserving ties intact.

---

## 17. Expanded Day 3 visual reading guide

The notebook now includes additional views intended to answer concrete questions about feature behavior, not simply to increase the chart count.

| Visual | Question it helps answer | How I read it carefully |
| :--- | :--- | :--- |
| Inactivity by each RFM quintile | Do event and value ranks separate the forward label in this synthetic cohort? | Check the axis direction first. Score 5 means most recent, most frequent, or highest brokerage. A pattern is descriptive only. |
| Recency-by-frequency heatmap | How do two behavioral dimensions combine? | Read the printed cell counts alongside each rate; small groups can swing sharply. |
| Inactivity by 30/60/90-day flags | Does the expected nested pattern appear? | The longer lookback can only identify at least as many inactive clients as a shorter one under these shared cutoff rules. |
| Month-over-month velocity histogram | How are changes distributed? | Check the zero pile and prior-month count because zero can include the undefined-growth sentinel. The long tail may be dominated by small denominators. |
| Turnover and brokerage histograms | Are monetary features concentrated or long-tailed? | `log1p` is only a display transform. Read labels carefully; the ABT itself remains in original INR units. |
| 30-day vs 90-day turnover scatter | Is recent activity concentrated within the longer historical total? | A 30-day value should not exceed the 90-day value for nonnegative synthetic turnover. Points on the diagonal indicate most of the 90-day total is recent. |
| Loss-week rate and loss/deposit histogram | Do the generated F&O risk features vary across the cohort? | Separate negative weekly totals from gross loss size; they measure different patterns. |
| Portfolio and support panels | What do snapshot value, return, and ticket groups look like? | Portfolio distribution can be skewed. Ticket rates need client counts and should not be read as causal evidence. |
| Correlation heatmap | Which numeric measures move together linearly? | Correlation does not establish cause, and repeated/derived measures can correlate by construction. |

### Reading the scatter plot edge cases

All turnover amounts in the generated source are nonnegative, so the 30-day rolling turnover should be at most the 90-day turnover for each client, assuming the 30-day and 90-day interval boundaries are interpreted consistently. A point above that line would be a useful bug signal. Zero-zero points are clients with no activity in either period; they overlap at the origin and can hide a dense population. Consider a log scale or a separate no-activity count if the chart is difficult to read.

### Reading the correlation heatmap

The heatmap includes binary indicators, counts, skewed monetary quantities, quintile ranks, and the label. Pearson correlation summarizes linear association and may understate non-linear patterns. It can also look strong because one feature is derived from another: `days_since_last_trade` and `recency_quintile`, for example, are intentionally related. The heatmap is an exploratory aid, not a feature-selection decision.

### Why visual checks complement assertions

An assertion can prove a contract such as ?no model feature is NULL,? but it cannot show whether a histogram is dominated by one extreme outlier or whether a group comparison is based on 3 clients. The notebook combines both: SQL checks catch structural failures; plots help a human notice odd distributions and interpretation traps. Neither alone is a complete data-quality review.

---

## 18. Beginner practice: trace a value without changing the pipeline

Try each task after running the notebook. These exercises use read-only queries and are meant to build confidence with the actual column names.

### Exercise A: Find clients with zero current and prior month trades

```sql
SELECT client_id, current_month_trade_count, previous_month_trade_count,
       mom_order_velocity_change_pct
FROM client_features_abt
WHERE current_month_trade_count = 0
  AND previous_month_trade_count = 0
ORDER BY client_id
LIMIT 10;
```

Before looking at the output, predict why the velocity is zero. Then check whether the prior count explains the sentinel convention.

### Exercise B: Compare a client-level total with a source aggregation

```sql
SELECT f.client_id,
       f.turnover_90d_inr AS feature_turnover,
       SUM(t.turnover_inr) AS recomputed_turnover
FROM client_features_abt AS f
LEFT JOIN trades_fno_equity AS t
  ON t.client_id = f.client_id
 AND t.trade_timestamp > TIMESTAMP '2026-10-31 23:59:59' - INTERVAL 90 DAYS
 AND t.trade_timestamp <= TIMESTAMP '2026-10-31 23:59:59'
GROUP BY f.client_id, f.turnover_90d_inr
ORDER BY f.client_id
LIMIT 10;
```

This query is a useful concept check, but its join includes the date rules explicitly. Omitting either bound would compare different populations and could create a false mismatch.

### Exercise C: Confirm nested inactivity flags

```sql
SELECT COUNT(*) AS impossible_flag_combinations
FROM client_features_abt
WHERE (inactive_30d_flag = 1 AND inactive_60d_flag = 0)
   OR (inactive_60d_flag = 1 AND inactive_90d_flag = 0);
```

Under the shared nested windows, the expected count is zero. If it is nonzero after a future change, inspect window boundaries and event timestamps before changing the flags.

### Exercise D: Explain one row in words

Choose one client from the five-row preview and describe their profile, last trade timing, recent turnover, F&O risk, T0 portfolio, service counts, RFM scores, and outcome. Keep the outcome separate: the goal is to narrate the information available at T0 and then state the later label.

---

## 19. How to extend Day 3 safely

If a later sprint needs a new feature, add it in a sequence that keeps the row grain and time contract clear:

1. State the business definition in one sentence, including unit and time window.
2. Identify the source table and its row grain.
3. Add a timestamp filter at or before T0 before calculating the feature.
4. Aggregate the source to one row per `client_id` in its own CTE.
5. Join that summary into `feature_values` only after verifying it is unique by client.
6. Add the feature to the final select and the notebook feature catalog in the same order.
7. Add a check for its expected range, null behavior, and temporal boundary.
8. Add a plot only when it helps inspect a distribution, relationship, or business question.
9. Update this action log with the meaning, formula, zero/missing rule, and a measured result.

A good feature contract says what should happen when source events are absent. It also says whether the value is a count, currency, percentage, date gap, or category. Those details help prevent later model code from treating unlike columns as interchangeable.

---

## 20. Expanded takeaway

Day 3 is the bridge between normalized event data and supervised learning. The normalized source schema is good for storing clients, executions, holdings, and tickets without repeating client details on every event. A model, however, needs a stable client-level row. The CTE pipeline performs that controlled change in grain, making each transformation inspectable.

The central engineering decisions are:

- Define the row grain before joining data.
- Keep historical feature events and future outcome events on opposite sides of T0.
- Reduce each many-row source to client grain before joining summaries.
- Use window functions for within-client sequence and date-range calculations.
- Document the meaning and unit of every feature.
- Make no-event and zero-denominator behavior explicit.
- Verify structural contracts with SQL assertions and inspect distributions with plots.
- Treat generated correlations as evidence that the simulation rules appeared in the sample, not as evidence about real investors.

The finished ABT is therefore a reproducible teaching artifact and a clean input contract for the next modeling day. It is not yet a production risk score, customer recommendation, or broker decision system.
