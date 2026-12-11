-- ============================================================================
-- FINPULSE AI | DAY 3 CLIENT FEATURE PIPELINE
-- Build a point-in-time analytical base table (ABT) in DuckDB SQL.
--
-- Grain: one row per client_id.
-- Feature cutoff: 2026-10-31 23:59:59, inclusive.
-- Label: generated 30-day inactivity outcome stored on the users table.
-- The November label window is never read by a feature CTE below.
-- ============================================================================

-- Rebuilding this derived table is safe: the four source tables are not changed.
CREATE OR REPLACE TABLE client_features_abt AS
WITH
-- One place for the date boundary and the two calendar months used for velocity.
cutoff AS (
    SELECT
        TIMESTAMP '2026-10-31 23:59:59' AS t0,
        DATE '2026-10-31' AS t0_date,
        DATE_TRUNC('month', DATE '2026-10-31') AS current_month_start,
        DATE_TRUNC('month', DATE '2026-10-31') - INTERVAL 1 MONTH AS previous_month_start
),

-- Keep the client profile at its natural grain: exactly one row per account.
client_profile AS (
    SELECT
        u.client_id,
        u.age,
        DATE_DIFF('day', u.signup_date, c.t0_date)::INTEGER AS client_tenure_days,
        u.initial_margin_dep,
        u.rm_assigned_flag::INTEGER AS rm_assigned_flag,
        u.city_tier,
        u.acquisition_channel,
        u.kyc_segment,
        u.annual_income_band,
        u.is_churned_30d,
        c.t0,
        c.t0_date,
        c.current_month_start,
        c.previous_month_start
    FROM users AS u
    CROSS JOIN cutoff AS c
),

-- This is the only trade source used for model features.
-- The explicit upper bound prevents November outcome events from leaking in.
historical_trades AS (
    SELECT
        t.trade_id,
        t.client_id,
        t.trade_timestamp,
        CAST(t.trade_timestamp AS DATE) AS trade_date,
        t.segment,
        t.turnover_inr,
        t.brokerage_inr,
        t.realized_pnl_inr,
        t.margin_shortfall_flag
    FROM trades_fno_equity AS t
    CROSS JOIN cutoff AS c
    WHERE t.trade_timestamp <= c.t0
),

-- LAG and LEAD compare each execution with its previous and next historical row.
-- The stable trade_id tie-breaker makes same-timestamp ordering deterministic.
ordered_trade_events AS (
    SELECT
        h.*,
        LAG(h.trade_timestamp) OVER (
            PARTITION BY h.client_id
            ORDER BY h.trade_timestamp, h.trade_id
        ) AS previous_trade_timestamp,
        LEAD(h.trade_timestamp) OVER (
            PARTITION BY h.client_id
            ORDER BY h.trade_timestamp, h.trade_id
        ) AS next_trade_timestamp
    FROM historical_trades AS h
),

-- Convert timestamp gaps into decimal days. First/last rows have no neighbor;
-- aggregate functions ignore those NULL gap values.
trade_gap_summary AS (
    SELECT
        client_id,
        AVG(
            DATE_DIFF('second', previous_trade_timestamp, trade_timestamp) / 86400.0
        ) AS avg_inter_trade_gap_days,
        MAX(
            DATE_DIFF('second', trade_timestamp, next_trade_timestamp) / 86400.0
        ) AS max_inter_trade_gap_days
    FROM ordered_trade_events
    GROUP BY client_id
),

-- Aggregate trade behavior into one row per client. FILTER applies a condition
-- to one aggregate without removing rows needed by other aggregate expressions.
trade_summary AS (
    SELECT
        p.client_id,
        COUNT(*) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 30 DAYS
        ) AS trade_count_30d,
        COUNT(*) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 60 DAYS
        ) AS trade_count_60d,
        COUNT(*) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 90 DAYS
        ) AS trade_count_90d,
        COUNT(*) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 365 DAYS
        ) AS trade_count_365d,
        MAX(h.trade_timestamp) AS last_trade_timestamp,
        SUM(h.turnover_inr) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 90 DAYS
        ) AS turnover_90d_inr,
        SUM(h.brokerage_inr) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 90 DAYS
        ) AS brokerage_90d_inr,
        SUM(h.turnover_inr) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 365 DAYS
        ) AS turnover_365d_inr,
        SUM(h.brokerage_inr) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 365 DAYS
        ) AS brokerage_365d_inr,
        COUNT(*) FILTER (
            WHERE h.trade_date >= p.current_month_start
              AND h.trade_date < p.current_month_start + INTERVAL 1 MONTH
        ) AS current_month_trade_count,
        COUNT(*) FILTER (
            WHERE h.trade_date >= p.previous_month_start
              AND h.trade_date < p.current_month_start
        ) AS previous_month_trade_count,
        COUNT(*) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 90 DAYS
              AND h.segment IN ('FNO_INDEX', 'FNO_STOCK')
        ) AS fno_trade_count_90d,
        SUM(h.realized_pnl_inr) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 90 DAYS
              AND h.segment IN ('FNO_INDEX', 'FNO_STOCK')
        ) AS fno_realized_pnl_90d_inr,
        COUNT(*) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 90 DAYS
              AND h.segment IN ('FNO_INDEX', 'FNO_STOCK')
              AND h.realized_pnl_inr < 0
        ) AS fno_loss_trade_count_90d,
        SUM(GREATEST(-h.realized_pnl_inr, 0)) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 90 DAYS
              AND h.segment IN ('FNO_INDEX', 'FNO_STOCK')
        ) AS fno_gross_loss_90d_inr,
        SUM(h.margin_shortfall_flag) FILTER (
            WHERE h.trade_timestamp > p.t0 - INTERVAL 90 DAYS
        ) AS margin_shortfall_count_90d
    FROM client_profile AS p
    LEFT JOIN historical_trades AS h
        ON h.client_id = p.client_id
    GROUP BY
        p.client_id,
        p.t0,
        p.current_month_start,
        p.previous_month_start
),

-- Each negative weekly F&O total counts as one loss week. The week is included
-- only when it overlaps the client's 90-day lookback and ends by the cutoff.
fno_weekly_pnl AS (
    SELECT
        h.client_id,
        DATE_TRUNC('week', h.trade_timestamp) AS week_start,
        SUM(h.realized_pnl_inr) AS weekly_fno_pnl_inr
    FROM historical_trades AS h
    CROSS JOIN cutoff AS c
    WHERE h.segment IN ('FNO_INDEX', 'FNO_STOCK')
      AND h.trade_timestamp > c.t0 - INTERVAL 90 DAYS
    GROUP BY h.client_id, DATE_TRUNC('week', h.trade_timestamp)
),

-- Count weeks with a net negative F&O result for each client.
fno_weekly_summary AS (
    SELECT
        client_id,
        COUNT(*) FILTER (WHERE weekly_fno_pnl_inr < 0) AS fno_loss_weeks_90d
    FROM fno_weekly_pnl
    GROUP BY client_id
),

-- Sum turnover by client and day before applying a time-based RANGE window.
daily_turnover AS (
    SELECT
        client_id,
        trade_date,
        SUM(turnover_inr) AS daily_turnover_inr,
        0 AS is_cutoff_anchor
    FROM historical_trades
    GROUP BY client_id, trade_date
),

-- Add one T0 row for every client. The rolling frame then ends exactly at T0,
-- including clients whose most recent trade happened weeks or months earlier.
cutoff_turnover_anchor AS (
    SELECT
        p.client_id,
        p.t0_date AS trade_date,
        0.00 AS daily_turnover_inr,
        1 AS is_cutoff_anchor
    FROM client_profile AS p
),

-- RANGE uses calendar distance on the date ordering, not a fixed number of rows.
-- The inclusive 29-day preceding frame covers the 30 calendar dates ending T0.
rolling_turnover_by_day AS (
    SELECT
        client_id,
        trade_date,
        is_cutoff_anchor,
        SUM(daily_turnover_inr) OVER (
            PARTITION BY client_id
            ORDER BY trade_date
            RANGE BETWEEN INTERVAL 29 DAYS PRECEDING AND CURRENT ROW
        ) AS rolling_turnover_30d_inr
    FROM (
        SELECT * FROM daily_turnover
        UNION ALL
        SELECT * FROM cutoff_turnover_anchor
    ) AS daily_rows
),

-- Keep the anchor row, which contains the rolling 30-day result at T0.
rolling_turnover_summary AS (
    SELECT client_id, rolling_turnover_30d_inr
    FROM rolling_turnover_by_day
    WHERE is_cutoff_anchor = 1
),

-- Snapshot holdings are restricted to the observation date before aggregation.
holding_summary AS (
    SELECT
        p.client_id,
        COUNT(h.holding_id) AS holdings_count,
        SUM(h.invested_value_inr) AS portfolio_invested_value_inr,
        SUM(h.current_value_inr) AS portfolio_current_value_inr,
        CASE
            WHEN SUM(h.invested_value_inr) = 0 THEN 0.0
            ELSE 100.0 * SUM(h.current_value_inr - h.invested_value_inr)
                 / SUM(h.invested_value_inr)
        END AS portfolio_unrealized_pnl_pct
    FROM client_profile AS p
    LEFT JOIN demat_holdings AS h
        ON h.client_id = p.client_id
       AND h.snapshot_date = p.t0_date
    GROUP BY p.client_id
),

-- Summarize only tickets created during the 90-day historical lookback.
support_summary AS (
    SELECT
        p.client_id,
        COUNT(s.ticket_id) FILTER (
            WHERE s.resolved_flag = FALSE
        ) AS open_ticket_count_90d,
        COUNT(s.ticket_id) FILTER (
            WHERE s.escalated_flag = 1
        ) AS escalated_ticket_count_90d
    FROM client_profile AS p
    LEFT JOIN support_tickets AS s
        ON s.client_id = p.client_id
       AND s.created_at > p.t0 - INTERVAL 90 DAYS
       AND s.created_at <= p.t0
    GROUP BY p.client_id
),

-- Bring each already-aggregated child table to client grain before joining.
-- Coalesce event counts and sums to zero for clients with no matching events.
feature_values AS (
    SELECT
        p.client_id,
        p.age,
        p.client_tenure_days,
        p.initial_margin_dep,
        p.rm_assigned_flag,
        p.city_tier,
        p.acquisition_channel,
        p.kyc_segment,
        p.annual_income_band,
        CASE WHEN COALESCE(t.trade_count_30d, 0) = 0 THEN 1 ELSE 0 END AS inactive_30d_flag,
        CASE WHEN COALESCE(t.trade_count_60d, 0) = 0 THEN 1 ELSE 0 END AS inactive_60d_flag,
        CASE WHEN COALESCE(t.trade_count_90d, 0) = 0 THEN 1 ELSE 0 END AS inactive_90d_flag,
        COALESCE(t.trade_count_365d, 0) AS trade_count_365d,
        COALESCE(
            DATE_DIFF('day', CAST(t.last_trade_timestamp AS DATE), p.t0_date),
            p.client_tenure_days
        ) AS days_since_last_trade,
        COALESCE(g.avg_inter_trade_gap_days, 0.0) AS avg_inter_trade_gap_days,
        COALESCE(g.max_inter_trade_gap_days, 0.0) AS max_inter_trade_gap_days,
        COALESCE(r.rolling_turnover_30d_inr, 0.0) AS rolling_turnover_30d_inr,
        COALESCE(t.turnover_90d_inr, 0.0) AS turnover_90d_inr,
        COALESCE(t.brokerage_90d_inr, 0.0) AS brokerage_90d_inr,
        COALESCE(t.turnover_365d_inr, 0.0) AS turnover_365d_inr,
        COALESCE(t.brokerage_365d_inr, 0.0) AS brokerage_365d_inr,
        COALESCE(t.current_month_trade_count, 0) AS current_month_trade_count,
        COALESCE(t.previous_month_trade_count, 0) AS previous_month_trade_count,
        CASE
            -- A zero prior-month count makes percentage growth undefined.
            -- Use zero as a safe value; the prior count remains a separate feature.
            WHEN COALESCE(t.previous_month_trade_count, 0) = 0 THEN 0.0
            ELSE 100.0 * (t.current_month_trade_count - t.previous_month_trade_count)
                 / t.previous_month_trade_count
        END AS mom_order_velocity_change_pct,
        COALESCE(t.fno_trade_count_90d, 0) AS fno_trade_count_90d,
        COALESCE(t.fno_realized_pnl_90d_inr, 0.0) AS fno_realized_pnl_90d_inr,
        COALESCE(t.fno_loss_trade_count_90d, 0) AS fno_loss_trade_count_90d,
        COALESCE(w.fno_loss_weeks_90d, 0) AS fno_loss_weeks_90d,
        CASE
            -- Guard against a zero deposit; gross loss is negative P&L magnitude.
            WHEN p.initial_margin_dep = 0 THEN 0.0
            ELSE 100.0 * COALESCE(t.fno_gross_loss_90d_inr, 0.0) / p.initial_margin_dep
        END AS fno_loss_to_deposit_pct_90d,
        COALESCE(t.margin_shortfall_count_90d, 0) AS margin_shortfall_count_90d,
        COALESCE(h.holdings_count, 0) AS holdings_count,
        COALESCE(h.portfolio_invested_value_inr, 0.0) AS portfolio_invested_value_inr,
        COALESCE(h.portfolio_current_value_inr, 0.0) AS portfolio_current_value_inr,
        COALESCE(h.portfolio_unrealized_pnl_pct, 0.0) AS portfolio_unrealized_pnl_pct,
        COALESCE(s.open_ticket_count_90d, 0) AS open_ticket_count_90d,
        COALESCE(s.escalated_ticket_count_90d, 0) AS escalated_ticket_count_90d,
        p.is_churned_30d
    FROM client_profile AS p
    LEFT JOIN trade_summary AS t USING (client_id)
    LEFT JOIN trade_gap_summary AS g USING (client_id)
    LEFT JOIN rolling_turnover_summary AS r USING (client_id)
    LEFT JOIN fno_weekly_summary AS w USING (client_id)
    LEFT JOIN holding_summary AS h USING (client_id)
    LEFT JOIN support_summary AS s USING (client_id)
),

-- NTILE splits the client population into five nearly equal-sized groups.
-- Higher scores are better: recent clients score 5; high frequency/value score 5.
ranked_features AS (
    SELECT
        f.*,
        NTILE(5) OVER (
            ORDER BY f.days_since_last_trade DESC, f.client_id
        ) AS recency_quintile,
        NTILE(5) OVER (
            ORDER BY f.trade_count_365d ASC, f.client_id
        ) AS frequency_quintile,
        NTILE(5) OVER (
            ORDER BY f.brokerage_365d_inr ASC, f.client_id
        ) AS monetary_quintile
    FROM feature_values AS f
)

-- Keep identifiers and the target alongside, but outside, the 38 model features.
SELECT
    client_id,
    age,
    client_tenure_days,
    initial_margin_dep,
    rm_assigned_flag,
    city_tier,
    acquisition_channel,
    kyc_segment,
    annual_income_band,
    inactive_30d_flag,
    inactive_60d_flag,
    inactive_90d_flag,
    trade_count_365d,
    days_since_last_trade,
    avg_inter_trade_gap_days,
    max_inter_trade_gap_days,
    rolling_turnover_30d_inr,
    turnover_90d_inr,
    brokerage_90d_inr,
    turnover_365d_inr,
    brokerage_365d_inr,
    current_month_trade_count,
    previous_month_trade_count,
    mom_order_velocity_change_pct,
    fno_trade_count_90d,
    fno_realized_pnl_90d_inr,
    fno_loss_trade_count_90d,
    fno_loss_weeks_90d,
    fno_loss_to_deposit_pct_90d,
    margin_shortfall_count_90d,
    holdings_count,
    portfolio_invested_value_inr,
    portfolio_current_value_inr,
    portfolio_unrealized_pnl_pct,
    open_ticket_count_90d,
    escalated_ticket_count_90d,
    recency_quintile,
    frequency_quintile,
    monetary_quintile,
    is_churned_30d
FROM ranked_features;

-- Record the effective event boundaries used by the feature build.
-- This small audit table lets the notebook verify point-in-time compliance.
CREATE OR REPLACE TABLE client_features_build_audit AS
WITH cutoff AS (
    SELECT TIMESTAMP '2026-10-31 23:59:59' AS t0
)
SELECT
    c.t0 AS observation_cutoff,
    (SELECT MAX(t.trade_timestamp)
     FROM trades_fno_equity AS t
     WHERE t.trade_timestamp <= c.t0) AS max_feature_trade_timestamp,
    (SELECT MAX(s.created_at)
     FROM support_tickets AS s
     WHERE s.created_at <= c.t0) AS max_feature_ticket_timestamp,
    (SELECT MAX(h.snapshot_date)
     FROM demat_holdings AS h
     WHERE h.snapshot_date <= CAST(c.t0 AS DATE)) AS max_feature_holding_date
FROM cutoff AS c;
