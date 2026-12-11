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

The executed notebook has numbered sections and short code comments in the same style as Day 2. It contains 25 cells and 14 code cells.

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

The visualization cells query DuckDB into small result frames for plotting. They do not rebuild features in Python. Charts include RFM outcome rates, inactivity shares, velocity distributions, F&O loss metrics, portfolio values, support counts, and selected feature correlations.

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
