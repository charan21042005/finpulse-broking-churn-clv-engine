-- ============================================================================
-- FINPULSE AI: SYNTHETIC INDIAN BROKING DATA WAREHOUSE
-- Initial relational schema for the four entities used in Sprint 1.
-- Monetary columns use Indian rupees (INR); this is a learning dataset.
-- ============================================================================

-- Table 1: one row per synthetic broking client.
-- This is the parent table: holdings, trades, and tickets point to client_id.

CREATE TABLE IF NOT EXISTS users (
    -- Stable account key; primary keys must be unique and cannot be NULL.
    client_id           VARCHAR(16) PRIMARY KEY,
    -- Account opening date; DATE stores a calendar day without a time.
    signup_date         DATE NOT NULL,
    -- Age is constrained to a plausible adult/account-holder range.
    age                 INTEGER NOT NULL CHECK (age BETWEEN 18 AND 100),
    -- Synthetic geographic grouping; it is not inferred from a real address.
    city_tier           VARCHAR(10) NOT NULL CHECK (city_tier IN ('Tier-1', 'Tier-2', 'Tier-3')),
    -- How the synthetic account was acquired; allowed labels are controlled.
    acquisition_channel VARCHAR(24) NOT NULL CHECK (acquisition_channel IN ('Organic_App', 'Sub_Broker_AP', 'Referral', 'Paid_Search')),
    -- Simplified KYC/product engagement segment for downstream grouping.
    kyc_segment         VARCHAR(20) NOT NULL CHECK (kyc_segment IN ('Equity_Only', 'Equity_FnO', 'Full_Suite_MF')),
    -- Categorical annual income range; values are synthetic bands.
    annual_income_band  VARCHAR(20) NOT NULL CHECK (annual_income_band IN ('<5L', '5L-10L', '10L-25L', '>25L')),
    -- Initial cash/collateral proxy in INR, stored to two decimal places.
    initial_margin_dep  DECIMAL(12, 2) NOT NULL CHECK (initial_margin_dep >= 0),
    -- TRUE means an account has a synthetic assigned relationship manager.
    rm_assigned_flag    BOOLEAN NOT NULL,
    -- Forward label: 1 means zero executions in the following 30-day window.
    is_churned_30d      INTEGER NOT NULL CHECK (is_churned_30d IN (0, 1))
);

-- Table 2: one row per client asset-class holding at a snapshot date.
CREATE TABLE IF NOT EXISTS demat_holdings (
    -- Unique identifier for this individual holding snapshot row.
    holding_id          VARCHAR(20) PRIMARY KEY,
    -- Foreign key guarantees that the owning client exists in `users`.
    client_id           VARCHAR(16) NOT NULL REFERENCES users(client_id),
    -- Snapshot date lets later queries select the correct portfolio as-of time.
    snapshot_date       DATE NOT NULL,
    -- Simplified asset class, constrained to known project categories.
    asset_class         VARCHAR(20) NOT NULL CHECK (asset_class IN ('Equity_Delivery', 'Mutual_Fund_SIP', 'ETF_Gold', 'SGB')),
    -- Synthetic cost basis in rupees; negative invested amounts are invalid.
    invested_value_inr  DECIMAL(14, 2) NOT NULL CHECK (invested_value_inr >= 0),
    -- Synthetic marked value in rupees; negative values are not stored here.
    current_value_inr   DECIMAL(14, 2) NOT NULL CHECK (current_value_inr >= 0),
    -- Percentage change from cost basis; losses may be represented as negative.
    unrealized_pnl_pct  DECIMAL(8, 4) NOT NULL,
    -- Part of the holding value pledged as synthetic collateral; defaults to zero.
    pledged_margin_inr  DECIMAL(14, 2) NOT NULL DEFAULT 0.00 CHECK (pledged_margin_inr >= 0)
);

-- Table 3: one row per synthetic execution (not a parent order or partial-fill group).
CREATE TABLE IF NOT EXISTS trades_fno_equity (
    -- Unique execution identifier; it is not an exchange-issued order ID.
    trade_id              VARCHAR(24) PRIMARY KEY,
    -- Parent account foreign key; each execution belongs to one known client.
    client_id             VARCHAR(16) NOT NULL REFERENCES users(client_id),
    -- Exact event time supports ordering, lookback windows, and point-in-time filters.
    trade_timestamp       TIMESTAMP NOT NULL,
    -- Synthetic exchange category, restricted to the two exchanges in scope.
    exchange              VARCHAR(8) NOT NULL CHECK (exchange IN ('NSE', 'BSE')),
    -- Instrument/trading segment; FNO abbreviates futures and options.
    segment               VARCHAR(16) NOT NULL CHECK (segment IN ('EQ_INTRADAY', 'EQ_DELIVERY', 'FNO_INDEX', 'FNO_STOCK')),
    -- Channel used to place the synthetic execution.
    order_channel         VARCHAR(16) NOT NULL CHECK (order_channel IN ('Mobile_App', 'Web_Terminal', 'Dealer_Desk')),
    -- Gross synthetic traded notional in INR; kept non-negative.
    turnover_inr          DECIMAL(14, 2) NOT NULL CHECK (turnover_inr >= 0),
    -- Simplified brokerage assumption in INR; other levies are not modeled.
    brokerage_inr         DECIMAL(10, 2) NOT NULL CHECK (brokerage_inr >= 0),
    -- Realized profit/loss can be positive (gain), zero, or negative (loss).
    realized_pnl_inr      DECIMAL(12, 2) NOT NULL,
    -- Synthetic event indicator; this is not an exchange margin calculation.
    margin_shortfall_flag INTEGER NOT NULL DEFAULT 0 CHECK (margin_shortfall_flag IN (0, 1))
);

-- Table 4: one row per support request and its current resolution outcome.
CREATE TABLE IF NOT EXISTS support_tickets (
    -- Unique key for a single support interaction.
    ticket_id         VARCHAR(20) PRIMARY KEY,
    -- Parent client must exist, preventing a ticket with an unknown owner.
    client_id         VARCHAR(16) NOT NULL REFERENCES users(client_id),
    -- When the client opened the request.
    created_at        TIMESTAMP NOT NULL,
    -- Controlled reason categories support clean grouping and chart labels.
    issue_category    VARCHAR(32) NOT NULL CHECK (issue_category IN ('Margin_Penalty', 'Withdrawal_Delay', 'App_Crash', 'Brokerage_Dispute')),
    -- Elapsed resolution duration; NULL means no completion duration yet.
    resolution_hours  DECIMAL(8, 2) CHECK (resolution_hours >= 0),
    -- Explicit lifecycle state distinguishes open work from completed work.
    resolved_flag     BOOLEAN NOT NULL,
    -- Optional 1-to-5 satisfaction response; open tickets cannot have CSAT.
    csat_score        INTEGER CHECK (csat_score BETWEEN 1 AND 5),
    -- 1 marks a synthetic escalation; 0 means it was not escalated.
    escalated_flag    INTEGER NOT NULL DEFAULT 0 CHECK (escalated_flag IN (0, 1)),
    -- Resolved rows need a duration; unresolved rows must not claim one.
    CHECK (
        (resolved_flag AND resolution_hours IS NOT NULL)
        OR (NOT resolved_flag AND resolution_hours IS NULL)
    ),
    -- Satisfaction is only available after the service interaction is resolved.
    CHECK (csat_score IS NULL OR resolved_flag)
);

-- Composite index speeds up a client's chronological trade history scans.
CREATE INDEX IF NOT EXISTS idx_trades_client_timestamp
    ON trades_fno_equity (client_id, trade_timestamp);
-- These indexes speed up client-level joins from child records to profiles.
CREATE INDEX IF NOT EXISTS idx_holdings_client_id ON demat_holdings (client_id);
CREATE INDEX IF NOT EXISTS idx_tickets_client_id ON support_tickets (client_id);
