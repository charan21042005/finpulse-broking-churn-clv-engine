-- FinPulse AI relational schema for Indian retail broking data.
-- Monetary values are denominated in INR. Execute this file against DuckDB.

CREATE TABLE IF NOT EXISTS users (
    client_id           VARCHAR(16) PRIMARY KEY,
    signup_date         DATE NOT NULL,
    age                 INTEGER NOT NULL CHECK (age BETWEEN 18 AND 100),
    city_tier           VARCHAR(10) NOT NULL CHECK (city_tier IN ('Tier-1', 'Tier-2', 'Tier-3')),
    acquisition_channel VARCHAR(24) NOT NULL CHECK (acquisition_channel IN ('Organic_App', 'Sub_Broker_AP', 'Referral', 'Paid_Search')),
    kyc_segment         VARCHAR(20) NOT NULL CHECK (kyc_segment IN ('Equity_Only', 'Equity_FnO', 'Full_Suite_MF')),
    annual_income_band  VARCHAR(20) NOT NULL CHECK (annual_income_band IN ('<5L', '5L-10L', '10L-25L', '>25L')),
    initial_margin_dep  DECIMAL(12, 2) NOT NULL CHECK (initial_margin_dep >= 0),
    rm_assigned_flag    BOOLEAN NOT NULL,
    is_churned_30d      INTEGER NOT NULL CHECK (is_churned_30d IN (0, 1))
);

CREATE TABLE IF NOT EXISTS demat_holdings (
    holding_id          VARCHAR(20) PRIMARY KEY,
    client_id           VARCHAR(16) NOT NULL REFERENCES users(client_id),
    snapshot_date       DATE NOT NULL,
    asset_class         VARCHAR(20) NOT NULL CHECK (asset_class IN ('Equity_Delivery', 'Mutual_Fund_SIP', 'ETF_Gold', 'SGB')),
    invested_value_inr  DECIMAL(14, 2) NOT NULL CHECK (invested_value_inr >= 0),
    current_value_inr   DECIMAL(14, 2) NOT NULL CHECK (current_value_inr >= 0),
    unrealized_pnl_pct  DECIMAL(8, 4) NOT NULL,
    pledged_margin_inr  DECIMAL(14, 2) NOT NULL DEFAULT 0.00 CHECK (pledged_margin_inr >= 0)
);

CREATE TABLE IF NOT EXISTS trades_fno_equity (
    trade_id              VARCHAR(24) PRIMARY KEY,
    client_id             VARCHAR(16) NOT NULL REFERENCES users(client_id),
    trade_timestamp       TIMESTAMP NOT NULL,
    exchange              VARCHAR(8) NOT NULL CHECK (exchange IN ('NSE', 'BSE')),
    segment               VARCHAR(16) NOT NULL CHECK (segment IN ('EQ_INTRADAY', 'EQ_DELIVERY', 'FNO_INDEX', 'FNO_STOCK')),
    order_channel         VARCHAR(16) NOT NULL CHECK (order_channel IN ('Mobile_App', 'Web_Terminal', 'Dealer_Desk')),
    turnover_inr          DECIMAL(14, 2) NOT NULL CHECK (turnover_inr >= 0),
    brokerage_inr         DECIMAL(10, 2) NOT NULL CHECK (brokerage_inr >= 0),
    realized_pnl_inr      DECIMAL(12, 2) NOT NULL,
    margin_shortfall_flag INTEGER NOT NULL DEFAULT 0 CHECK (margin_shortfall_flag IN (0, 1))
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id         VARCHAR(20) PRIMARY KEY,
    client_id         VARCHAR(16) NOT NULL REFERENCES users(client_id),
    created_at        TIMESTAMP NOT NULL,
    issue_category    VARCHAR(32) NOT NULL CHECK (issue_category IN ('Margin_Penalty', 'Withdrawal_Delay', 'App_Crash', 'Brokerage_Dispute')),
    resolution_hours  DECIMAL(8, 2) CHECK (resolution_hours >= 0),
    resolved_flag     BOOLEAN NOT NULL,
    csat_score        INTEGER CHECK (csat_score BETWEEN 1 AND 5),
    escalated_flag    INTEGER NOT NULL DEFAULT 0 CHECK (escalated_flag IN (0, 1)),
    CHECK (
        (resolved_flag AND resolution_hours IS NOT NULL)
        OR (NOT resolved_flag AND resolution_hours IS NULL)
    ),
    CHECK (csat_score IS NULL OR resolved_flag)
);

-- Supports the roadmap's per-client, time-ordered trade access pattern.
CREATE INDEX IF NOT EXISTS idx_trades_client_timestamp
    ON trades_fno_equity (client_id, trade_timestamp);
CREATE INDEX IF NOT EXISTS idx_holdings_client_id ON demat_holdings (client_id);
CREATE INDEX IF NOT EXISTS idx_tickets_client_id ON support_tickets (client_id);
