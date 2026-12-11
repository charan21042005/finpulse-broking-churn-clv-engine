<div align="center">

<!-- FinPulse AI Day 1 banner -->
<p align="center">
  <img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" />
</p>

# 📖 FINPULSE AI · DAY 01
## Project Scaffolding & Relational Broking Schema
### From database basics to an executable DuckDB foundation

<p align="center">
  <img src="https://img.shields.io/badge/Sprint-01_Data_%26_SQL-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="Sprint 1: Data and SQL" />
  <img src="https://img.shields.io/badge/Day-01_of_12-0891B2?style=flat-square&logo=googlecalendar&logoColor=white" alt="Day 1 of 12" />
  <img src="https://img.shields.io/badge/Database-DuckDB-FDE047?style=flat-square&logo=duckdb&logoColor=black" alt="DuckDB" />
  <img src="https://img.shields.io/badge/Verification-PASS-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Schema verification passed" />
</p>

---

</div>

## 📑 Table of Contents

1. [Day 1 at a glance](#1-day-1-at-a-glance)
2. [The business problem behind the schema](#2-the-business-problem-behind-the-schema)
3. [Indian retail broking concepts from basics](#3-indian-retail-broking-concepts-from-basics)
4. [The end-to-end FinPulse build map](#4-the-end-to-end-finpulse-build-map)
5. [Database concepts from first principles](#5-database-concepts-from-first-principles)
6. [What the repository contains](#6-what-the-repository-contains)
7. [The four-table data model](#7-the-four-table-data-model)
8. [Schema code walkthrough](#8-schema-code-walkthrough)
9. [Indexes and the client-time query pattern](#9-indexes-and-the-client-time-query-pattern)
10. [Python configuration and technology stack](#10-python-configuration-and-technology-stack)
11. [How to reproduce the Day 1 build](#11-how-to-reproduce-the-day-1-build)
12. [Verification laboratory and observed results](#12-verification-laboratory-and-observed-results)
13. [Decisions, boundaries, and known limitations](#13-decisions-boundaries-and-known-limitations)
14. [Interview defense](#14-interview-defense)
15. [Day 2 handoff](#15-day-2-handoff)

---

## 1. Day 1 at a Glance

| Roadmap card | Day 1 result |
| :--- | :--- |
| **Objective** | Initialize a modular Python repository and define four normalized Indian broking tables. |
| **Core work** | Archive the source specifications, scaffold directories, write DuckDB DDL, create shared project configuration, and document setup. |
| **Database** | `data/warehouse/finpulse_broking.duckdb` created locally from the versioned schema. |
| **Verification environment** | Python `3.10.11` with DuckDB `1.5.6`; schema bootstrap passed. The documented target for full project work remains Python 3.11+. |
| **Verification** | DuckDB 1.5.6 created all four tables, keys, checks, and indexes. Representative invalid age, duplicate primary key, and orphan foreign key inserts were rejected. |
| **Outcome** | **Day 1 schema verification passed.** The database is an empty schema; synthetic rows are the Day 2 deliverable. |

### Files Created or Updated

| File or folder | Responsibility |
| :--- | :--- |
| [`src/sql/01_schema.sql`](../../../src/sql/01_schema.sql) | DDL for the four entities, constraints, and indexes |
| [`src/config.py`](../../../src/config.py) | Canonical project paths, observation cutoff, label horizon, and seed |
| [`requirements.txt`](../../../requirements.txt) | Python notebook, data, modeling, serving, and development dependencies |
| [`Makefile`](../../../Makefile) | Short install and local schema initialization commands |
| [`.gitignore`](../../../.gitignore) | Excludes local environments, raw generated data, and DuckDB artifacts |
| [`docs/`](../../README.md) | Archived SRS and 12-day roadmap |
| [`README.md`](../../../README.md) and [folder guides](../../../README.md#-folder-guides) | Project overview and purpose of each working area |
| [`data/warehouse/finpulse_broking.duckdb`](../../../data/warehouse/README.md) | Local DuckDB database created during verification; reproducible from SQL |

---

## 2. The Business Problem Behind the Schema

FinPulse AI is designed to help a retail broking team notice behavioral churn before a client formally closes a demat account. A client might stop placing orders after F&O losses, move assets away, or lose confidence after a support issue. To analyze that journey, the system needs related records about who the client is, what they hold, how they trade, and what support they needed.

The database is therefore divided by **business entity and event grain**:

```text
users
  ├── demat_holdings       one client → many dated asset snapshots
  ├── trades_fno_equity    one client → many executed orders
  └── support_tickets      one client → many support interactions
```

This structure supports questions such as:

- How recently did each client trade, and how has their activity changed?
- Which F&O clients have significant realized losses compared with their initial margin deposit?
- Does a margin shortfall or unresolved support issue tend to occur before dormancy?
- How much brokerage is generated by a client cohort or behavioral segment?

The source records are synthetic. The schema models the domain; it does not contain real brokerage-customer information.

---

## 3. Indian Retail Broking Concepts from Basics

This section builds the product vocabulary needed to read the table names and understand why the project stores each kind of data. These are domain explanations for analytics engineering; they are not trading, investment, tax, or regulatory advice.

### 3.1 What is a stockbroker in this project?

A stockbroker is the intermediary through which a client accesses exchange trading and related services. The client uses a trading interface to place an order; the broker routes eligible orders to an exchange and provides records and account services. SEBI’s investor material describes registered brokers and services that can include securities trading, MTF, mutual fund access, and account statements. See [SEBI Investor: Stock Brokers](https://investor.sebi.gov.in/Brokers.html).

FinPulse models the *client behavior and revenue signals* that may appear in the broker’s records. It does not connect to a broker’s order-management system, exchange, depository, or clearing corporation.

### 3.2 A synthetic client journey

Picture a synthetic client who joins a broker, invests in delivery equities, starts trading index derivatives, experiences a margin event, contacts support, and later reduces activity. The tables store observations along this story:

```mermaid
flowchart LR
    A["Client joins<br/>users"] --> B["Builds portfolio<br/>demat_holdings"]
    B --> C["Trades in exchange segments<br/>trades_fno_equity"]
    C --> D["Possible modeled margin event"]
    D --> E["May contact broker support<br/>support_tickets"]
    E --> F["May become behaviorally inactive<br/>forward churn label"]
```

This is a **synthetic signal-design hypothesis**, not a claim that a loss or ticket causes churn. The generator will plant understandable patterns so we can check whether our modeling workflow can recover them. Real-world causal claims require separate evidence and study design.

### 3.3 Exchange, security, order, and trade

| Term | Plain-English definition | Example in FinPulse |
| :--- | :--- | :--- |
| **Exchange** | A regulated marketplace that matches orders under its trading rules. The schema records NSE or BSE. | `exchange = 'NSE'` |
| **Security / underlying** | The share or index whose price or ownership is relevant. | A listed equity share or an index used by a derivative contract |
| **Order** | A client instruction to buy or sell with terms such as price and quantity. It can remain unfilled or fill in parts. | An order is not necessarily one completed trade. |
| **Trade / execution** | A completed match of some quantity. One order may result in one or more executions. | One row in `trades_fno_equity` represents one synthetic execution. |
| **Segment** | A product/market category under which an order is handled. | `EQ_DELIVERY`, `EQ_INTRADAY`, `FNO_INDEX`, `FNO_STOCK` |

This distinction matters for counting: the current Day 1 table has **execution grain**, not order-submission grain. It has no order ID, instrument identifier, quantity, price, expiry, or option strike, so it is an analytics-learning schema rather than a complete exchange audit ledger.

### 3.4 Trading account versus demat account

A **trading account** is used to place market orders through a broker. A **demat account** records eligible securities in electronic form through a depository and a Depository Participant. A client can trade derivatives without receiving the underlying shares into a demat account, whereas a delivery purchase may result in securities being held there after settlement.

CDSL describes a depository as a system for holding/transacting securities in book-entry form and explains that a demat account is opened through a Depository Participant. See [CDSL Demat FAQs](https://www.cdslindia.com/Investors/faqs.html) and [NSDL’s SEBI depository FAQ](https://nsdl.co.in/downloadables/pdf/SEBI_FAQ_on_Depository_System.pdf).

That is why FinPulse separates executions (`trades_fno_equity`) from portfolio observations (`demat_holdings`). A trade is an event. A holding row is a dated view of what the client owns or has pledged at a snapshot point.

### 3.5 Equity delivery and intraday

- **Delivery-style equity** generally refers to a position intended to be carried beyond the trading day and settled into securities holdings, subject to settlement rules.
- **Intraday equity** refers to a position opened and closed within the same trading session under the broker’s product/risk rules.

The project segment labels are simplified analytical categories. NSE’s investor order guide distinguishes delivery product codes from intraday product codes and describes their different position handling. See [NSE: Place Order — Types of Orders](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/How_to_buy_and_sell_shares_in_Stock_Exchange.pdf).

The project does not model order modifications, partial fills, settlement cycles, corporate actions, or a client’s tax-lot accounting.

### 3.6 Futures and Options (F&O)

Futures and options are **derivative contracts**: their value is linked to an underlying security or index. A futures contract creates an obligation according to contract terms; an option gives its holder a right under the contract, while the option writer takes the other side of that obligation. Exchange contracts have expiry, lot-size, strike, premium, and risk-management details that change by instrument and rules. NSE provides equity derivatives on indexes and eligible securities; see [NSE: About Equity Derivatives](https://www.nseindia.com/static/products-services/about-equity-derivatives).

In this schema, `FNO_INDEX` and `FNO_STOCK` deliberately compress many contract details into two broad segments. `realized_pnl_inr` is a signed synthetic outcome field. Because there is no contract ID, position lifecycle, quantity, or fee allocation, it is not possible to reconstruct exact contract-level P&L from this table.

F&O outcomes can be highly variable, and derivatives involve substantial risk. NSE advises investors to trade derivatives cautiously and only when familiar with product risk; see [NSE: Be a Smart Investor](https://betanseapi.nseindia.com/static/invest/be-a-smart-investor). FinPulse uses simulated historical behavior to illustrate retention analytics; it is not a signal to trade or a measure of a client’s suitability.

### 3.7 Margin, deposit, shortfall, and pledged value

**Margin** is collateral or funds required to support a position or a financing facility. It is not the same thing as the market value of a holding. The amount and collection rules depend on product, position, broker policy, exchange/clearing rules, and current regulation.

| Schema field | Project meaning | Important interpretation limit |
| :--- | :--- | :--- |
| `initial_margin_dep` | Synthetic client-level starting margin deposit, per the SRS | It is not the live required margin for a specific position. |
| `margin_shortfall_flag` | Synthetic 0/1 marker that a modeled shortfall/call event occurred on an execution | It does not store the shortfall amount, time to cure, or the rule that triggered it. |
| `pledged_margin_inr` | Synthetic rupee value of assets designated as pledged/used as collateral in a snapshot | It is not a complete pledge instruction or collateral-eligibility record. |

A **margin shortfall** in this learning project means the simulation says the available support was below the configured scenario requirement. It should not be interpreted as a universal regulatory penalty calculation. NSE publishes member guidance on margin collection and reporting; see [NSE: Margin Collection and Reporting FAQs](https://www.nseindia.com/trade/members-faqs-margin-collection-and-reporting).

### 3.8 Margin Trading Facility (MTF)

MTF is a broker financing arrangement where the client contributes margin and the broker funds the remaining eligible exposure under applicable conditions. It is distinct from the ordinary meaning of an F&O position margin. SEBI’s investor FAQ describes MTF as a facility using the client’s margin and broker resources for the rest of an eligible purchase; see [SEBI’s stockbroker FAQ](https://www.sebi.gov.in/sebi_data/faqfiles/sep-2024/1727418208774.pdf).

The Day 1 SRS schema does **not** contain an MTF facility/loan table, funded-stock balance, interest accrual, collateral haircuts, or repayment schedule. `pledged_margin_inr` is only a coarse snapshot feature, not a full MTF ledger. The dashboard and feature logic must not claim to calculate a client’s actual leverage or MTF liability from this field alone.

### 3.9 Mutual funds and SIP

A **mutual fund** pools investor money in a scheme and issues units according to its rules. A **Systematic Investment Plan (SIP)** is a method of investing a chosen amount periodically; SIP is an investment schedule/method, not a separate asset class. AMFI explains SIP as periodic investing at fixed intervals in a mutual fund scheme. See [AMFI: Systematic Investment Plan](https://www.amfiindia.com/investor/become-mf-distributor?zoneName=sip).

The SRS uses `Mutual_Fund_SIP` as one `asset_class` value. We preserve that blueprint for Day 1, but it combines an asset product (mutual fund) with an investment method (SIP). A more normalized future model could store `asset_class = 'Mutual_Fund'` and a separate acquisition/holding method such as `investment_mode = 'SIP'`.

### 3.10 Brokerage, turnover, and revenue at risk

- **Turnover** is the gross executed value represented by a trade row in the synthetic dataset.
- **Brokerage** is the broker fee attributed to that execution. It is not the same as all statutory charges, taxes, duties, or exchange levies.
- The SRS says the synthetic data should reflect a flat ₹20-per-order model in some cases and a percentage-based delivery brokerage model in others. Those are **simulation assumptions**, not a universal tariff; real tariffs differ by broker, product, and time.
- `brokerage_inr` stores the synthetic fee revenue. The schema has no separate statutory charge columns, so it cannot be used as a complete client contract note or total trading cost.
- **12-month brokerage CLV** is a model estimate of future brokerage revenue for a client under stated assumptions. **Brokerage-at-Risk** is the project prioritization measure `P(churn) × expected 12-month brokerage CLV`. It is not realized revenue or guaranteed savings.

This distinction prevents a common business-language error: a client can have high trading turnover without producing the same amount of brokerage, and a high churn probability by itself does not say how much revenue is at stake.

### 3.11 Support interactions and behavioral churn

Support records add a service-experience view alongside financial activity. Issue type, resolution time, CSAT, and escalation may help describe friction. They are candidate explanatory signals, not proof that a ticket caused a client to leave.

In this project, **behavioral churn** is intended to mean a synthetic forward-window attrition outcome, not formal demat-account closure. The column `is_churned_30d` stores the generated label, but the DDL alone does not define the label rule. Day 2 must document the exact future-window rule and how the synthetic regimes create it.

The SRS table has `resolution_hours NOT NULL` but no ticket status or resolution timestamp. Therefore it cannot directly distinguish an open ticket from a resolved ticket. The Day 2 generator must not describe a ticket as “unresolved” unless the schema is extended or a clearly documented proxy is agreed. This is a real SRS/roadmap modeling gap to resolve before generating tickets.

### 3.12 Indian-market values in this synthetic model

`NSE`, `BSE`, INR-denominated fields, the four trading segments, and the acquisition/channel labels are domain cues that make the dataset understandable in an Indian broking context. They do **not** make the generated rows exchange data, regulatory records, real market prices, or a compliant broker ledger. The model should be described as synthetic portfolio analytics.

### 3.13 A naming detail: KYC versus product segment

In Indian financial services, **KYC** means “Know Your Customer”: identity and due-diligence information collected as part of onboarding and ongoing account requirements. SEBI’s broker guidance calls out KYC compliance as a broker responsibility; see [SEBI Investor: Stock Brokers](https://investor.sebi.gov.in/Brokers.html).

The SRS column named `kyc_segment` contains `Equity_Only`, `Equity_FnO`, and `Full_Suite_MF`. Those values describe a client’s product suite or trading eligibility, not whether their identity documents have passed KYC checks. Day 1 keeps the SRS column and values, but analytics and the UI must not display them as “KYC verified/unverified.” A future schema revision could rename this field to `product_segment` while leaving a true KYC status in its own protected field if the use case requires it.

Likewise, `city_tier` and `annual_income_band` are synthetic categories used for segmentation. They are not verified client attributes, official urban classifications, or eligibility determinations.

### 3.14 The analytics language this schema will support

| Term | Meaning in this project |
| :--- | :--- |
| **AUM** | Assets Under Management: the rupee value of client assets represented in holdings at a stated snapshot date. It is not the same thing as broker revenue. |
| **Cohort** | A group of clients sharing a defined starting event or period, such as signup month or acquisition channel. Retention is compared across consistent cohort ages. |
| **Recency** | How many days have elapsed since a client’s most recent trade, measured against a named observation date. Smaller recency means more recent activity. |
| **Frequency** | Number of execution rows in a stated observation window. Until an order ID exists, do not call this a count of unique orders. |
| **Monetary value** | RFM’s “M” dimension. The FinPulse pipeline uses brokerage generated in the window as its revenue measure; other projects may choose turnover or spend, so the definition must always be stated. |
| **RFM score** | A quintile-based ranking of recency, frequency, and monetary behavior. `NTILE(5)` creates five approximately equal-sized row groups, not five equal-width numeric ranges. Tie-breaking and score direction must be explicit. |
| **Inter-trade gap** | Time between consecutive executions for one client. SQL `LAG(trade_timestamp)` can retrieve the previous execution timestamp after ordering events. A historic maximum gap is not automatically the client’s current inactivity. |
| **F&O loss-to-deposit ratio** | The project’s synthetic stress feature: absolute net loss, floored at zero, divided by the initial margin deposit when the denominator is non-zero. This is a project risk signal, not an exchange margin formula. |
| **Churn probability** | Model estimate that the defined behavioral churn label occurs within the chosen forward horizon. It is not a statement that the account was closed. |
| **12-month brokerage CLV** | Expected brokerage revenue over a stated forward 12-month horizon, based on model assumptions and expected activity. It is not a guaranteed amount. |
| **Brokerage-at-Risk** | `estimated churn probability × expected 12-month brokerage CLV`; a ranking estimate for prioritizing attention. It is not guaranteed saveable revenue. |
| **Persona** | A behavioral segment summarized from multiple features. A GMM later gives soft membership probabilities; a persona is not a permanent client identity. |
| **SHAP value** | A feature’s contribution to a model prediction relative to a baseline prediction, under the model/explainer setup. It helps explain a score; it does not establish causality. |
| **Next-Best-Action (NBA)** | A deterministic project policy that maps risk, value, persona, and evidence into a suggested RM action. The suggestion requires human review and is not automatically sent. |
| **RM** | Relationship Manager: a human broker employee who manages client service and may review a prioritized retention queue. |

#### A small brokerage-at-risk calculation

Suppose a synthetic client has a **25% estimated churn probability** and an estimated **₹24,000 12-month brokerage CLV**. The project calculation is:

```text
Brokerage-at-Risk = 0.25 × ₹24,000 = ₹6,000
```

₹6,000 is an expected-value prioritization signal under the model assumptions. It does not mean the RM will save ₹6,000, and it should not be presented as certain future revenue.

### 3.15 How SQL window features connect to the domain

The feature pipeline is planned for Day 3, but understanding its vocabulary helps explain why Day 1 stores client keys and timestamps:

```mermaid
flowchart LR
    A["Execution rows"] --> B["Partition by client_id"]
    B --> C["Order by trade_timestamp"]
    C --> D["LAG gets previous trade time"]
    D --> E["Calculate inter-trade gap"]
    B --> F["Aggregate window activity and brokerage"]
    E --> G["Join client behavioral signals"]
    F --> G
    G --> H["RFM quintiles and analytical base table"]
```

`LAG` looks backward within the ordered history of one client. `NTILE(5)` assigns sorted client rows into five groups. The direction matters: if the largest `recency_days` values get the lowest rank, that rank must be translated consistently before it is called a “high recency score.” Add a stable tie-breaker such as `client_id` so repeated runs produce deterministic bucket membership when values are equal.

Calendar inactivity windows also need an explicit convention. “No trades in 30 days” can mean a trailing 30×24-hour window or 30 calendar dates in the client/business timezone. Day 3 must choose one interpretation and test boundary timestamps around T0.

---

## 4. The End-to-End FinPulse Build Map

Day 1 creates only the repository and the relational database contract. The planned application uses each technology for a distinct part of the pipeline:

```mermaid
flowchart LR
    A["Synthetic client, holdings,<br/>trade and support records"] --> B[("DuckDB warehouse")]
    B --> C["SQL CTEs and window functions<br/>Point-in-time feature ABT"]
    C --> D["Python notebooks<br/>EDA and model experiments"]
    D --> E["Calibrated churn + brokerage CLV<br/>PCA/GMM + SHAP"]
    E --> F["FastAPI contracts<br/>risk, cohorts, simulation"]
    F --> G["Streamlit + Plotly<br/>executive and RM workflows"]
    H["Pytest checks"] -.->|validates| B
    H -.->|validates| E
    H -.->|validates| F
```

### 4.1 Day 1 versus the later build days

| Stage | Day(s) | What it adds |
| :--- | :---: | :--- |
| Relational foundation | **01** | Paths, schema, keys, checks, indexes, and a verified empty database |
| Synthetic population and EDA | 02 | Linked realistic records and notebook visuals |
| SQL feature ABT | 03 | RFM, `LAG`, inactivity windows, F&O ratios, and cutoff guards |
| Churn, CLV, personas | 04–06 | Time-based model evaluation, calibration, brokerage value, and GMM |
| Explanation and API | 07–09 | SHAP, NBA rules, and typed endpoints |
| Dashboard and delivery | 10–12 | Executive/RM pages, validation, and reproducible demo |

The arrows describe the planned architecture. They are not a claim that the later modules already exist.

---

## 5. Database Concepts from First Principles

### 5.1 What is a relational database?

A relational database stores information in tables. A table has named columns, and each row represents one instance of a defined thing. A row in `users` is one client. A row in `trades_fno_equity` is one execution.

The **grain** is the sentence that describes what one row means. Being precise about grain prevents a common analytics error: combining tables at different grains and accidentally counting or summing one event multiple times.

### 5.2 Why split data across tables?

Suppose every trade row repeated a client's age, city, acquisition channel, and KYC segment. Those facts would be duplicated thousands of times. If the segment changed, some rows could be updated while others were missed. Keeping client attributes once in `users` and linking events to that row reduces duplication and update inconsistencies.

This is a practical form of **normalization**: keep facts about one entity in the table whose row represents that entity, and connect related entities using keys.

### 5.3 Primary key

A **primary key (PK)** uniquely identifies a row and cannot be missing. For example, `trade_id` identifies one execution. The key lets the database reject duplicate trade records.

### 5.4 Foreign key

A **foreign key (FK)** says that a value must refer to a row in another table. `demat_holdings.client_id` references `users.client_id`. This prevents a holding from being attached to a client who does not exist in the client table.

### 5.5 `NOT NULL`, `DEFAULT`, and `CHECK`

- `NOT NULL` means the value is required. A trade needs a timestamp and segment to be analytically useful.
- `DEFAULT` supplies a value when an insert omits that column. Pledged margin and binary flags default to zero.
- `CHECK` restricts a value to a business-valid range or set. Churn must be 0 or 1; a CSAT score must be from 1 to 5 when one is supplied.

Constraints make bad data fail at insertion time, close to its source, rather than silently contaminating a later notebook.

### 5.6 `DECIMAL` versus floating point for money

Money columns use fixed-precision `DECIMAL(p, s)`. Here `p` is the total number of digits and `s` is the number after the decimal point. For example, `DECIMAL(14, 2)` allows rupee amounts with two paise digits and up to twelve integer digits.

Binary floating-point values are approximations for many decimal fractions. Fixed precision avoids carrying those approximation artifacts into monetary totals. P&L can be negative, so `realized_pnl_inr` intentionally has no non-negative check; turnover and brokerage cannot be negative and do have checks.

### 5.7 Index

An **index** is a database structure that helps locate rows for a common query without scanning every row. It consumes storage and adds write work, so indexes should serve real access patterns. Day 1 indexes client lookups for holdings and tickets and client-plus-time lookups for trades.

---

## 6. What the Repository Contains

The scaffold separates source data, analytical SQL, interactive research, model artifacts, and serving code:

```text
finpulse-broking-churn-clv-engine/
├── assets/                         # README SVG banner and footer
├── docs/                           # SRS, roadmap, and daily action journal
├── data/
│   ├── raw/                        # Future synthetic source snapshots
│   └── warehouse/                  # Local DuckDB file
├── notebooks/                     # EDA, feature checks, model workflows
├── models/                        # Future serialized models and metrics
├── src/
│   ├── config.py                  # Shared paths and business constants
│   ├── sql/                       # Versioned DDL and analytical queries
│   ├── api/                       # Future FastAPI contracts and endpoints
│   └── ui/                        # Future Streamlit portal and pages
├── tests/                         # Future SQL, leakage, ML, and API checks
├── requirements.txt
├── Makefile
└── README.md
```

Each main folder has its own README describing its purpose and planned contents. The Python and notebook style follows the supplied `INT234` examples: explicit steps, direct readable code, visible checks, and clear visualizations.

---

## 7. The Four-Table Data Model

### 7.1 `users` — one row per client

| Column | Type | Meaning and rule |
| :--- | :--- | :--- |
| `client_id` | `VARCHAR(16)` | Primary key; stable synthetic client identifier such as `CHB-100492` |
| `signup_date` | `DATE` | Date the client registered; required |
| `age` | `INTEGER` | Required client age, constrained to 18–100 |
| `city_tier` | `VARCHAR(10)` | One of `Tier-1`, `Tier-2`, `Tier-3` |
| `acquisition_channel` | `VARCHAR(24)` | `Organic_App`, `Sub_Broker_AP`, `Referral`, or `Paid_Search` |
| `kyc_segment` | `VARCHAR(20)` | `Equity_Only`, `Equity_FnO`, or `Full_Suite_MF` |
| `annual_income_band` | `VARCHAR(20)` | One of `<5L`, `5L-10L`, `10L-25L`, `>25L` |
| `initial_margin_dep` | `DECIMAL(12,2)` | Initial margin deposit in INR; required and non-negative |
| `rm_assigned_flag` | `BOOLEAN` | Whether a Relationship Manager is assigned |
| `is_churned_30d` | `INTEGER` | Forward churn label, constrained to 0 or 1 |

The label lives with the client in this first version because it is a single forward-window outcome per synthetic client. Feature queries still need to keep the label window separate from the observation features.

### 7.2 `demat_holdings` — one row per client asset snapshot

| Column | Type | Meaning and rule |
| :--- | :--- | :--- |
| `holding_id` | `VARCHAR(20)` | Primary key for a snapshot row |
| `client_id` | `VARCHAR(16)` | Required FK to `users.client_id` |
| `snapshot_date` | `DATE` | Date of the portfolio snapshot |
| `asset_class` | `VARCHAR(20)` | Equity delivery, MF SIP, gold ETF, or SGB |
| `invested_value_inr` | `DECIMAL(14,2)` | Cost/invested value; non-negative |
| `current_value_inr` | `DECIMAL(14,2)` | Current marked value; non-negative |
| `unrealized_pnl_pct` | `DECIMAL(8,4)` | Signed percentage return; may be negative |
| `pledged_margin_inr` | `DECIMAL(14,2)` | Pledged value in INR; defaults to zero and cannot be negative |

Keeping `snapshot_date` makes holdings historical observations rather than an overwritable “current balance” row. The snapshot timestamp/date must be considered when producing point-in-time features.

### 7.3 `trades_fno_equity` — one row per execution

| Column | Type | Meaning and rule |
| :--- | :--- | :--- |
| `trade_id` | `VARCHAR(24)` | Primary key for the execution |
| `client_id` | `VARCHAR(16)` | Required FK to the client |
| `trade_timestamp` | `TIMESTAMP` | Execution time used for time windows and ordered gaps |
| `exchange` | `VARCHAR(8)` | `NSE` or `BSE` |
| `segment` | `VARCHAR(16)` | Equity intraday/delivery or index/stock F&O |
| `order_channel` | `VARCHAR(16)` | Mobile app, web terminal, or dealer desk |
| `turnover_inr` | `DECIMAL(14,2)` | Executed turnover; non-negative |
| `brokerage_inr` | `DECIMAL(10,2)` | Brokerage revenue; non-negative |
| `realized_pnl_inr` | `DECIMAL(12,2)` | Signed realized profit or loss |
| `margin_shortfall_flag` | `INTEGER` | 0/1 margin event flag, default 0 |

The timestamp is a real event time. Later SQL uses it to sort each client’s trade history and to exclude future observations beyond T0.

### 7.4 `support_tickets` — one row per client support interaction

| Column | Type | Meaning and rule |
| :--- | :--- | :--- |
| `ticket_id` | `VARCHAR(20)` | Primary key for a support interaction |
| `client_id` | `VARCHAR(16)` | Required FK to the client |
| `created_at` | `TIMESTAMP` | When the ticket was created |
| `issue_category` | `VARCHAR(32)` | Margin penalty, withdrawal delay, app crash, or brokerage dispute |
| `resolution_hours` | `DECIMAL(8,2)` | Time to resolve; non-negative |
| `csat_score` | `INTEGER` | Optional customer satisfaction score; 1–5 if present |
| `escalated_flag` | `INTEGER` | 0/1 escalation flag, default 0 |

`csat_score` is nullable because a customer may not provide a rating. A SQL check permits `NULL` while rejecting any supplied score outside the 1–5 range.

### 7.5 Relationship diagram

The crow’s-foot end means a client can have zero or many child records. The foreign key on each child points back to exactly one parent client.

```mermaid
erDiagram
    USERS ||--o{ DEMAT_HOLDINGS : owns_snapshot
    USERS ||--o{ TRADES_FNO_EQUITY : places
    USERS ||--o{ SUPPORT_TICKETS : raises

    USERS {
        VARCHAR client_id PK
        DATE signup_date
        INTEGER age
        VARCHAR city_tier
        VARCHAR acquisition_channel
        VARCHAR kyc_segment
        DECIMAL initial_margin_dep
        BOOLEAN rm_assigned_flag
        INTEGER is_churned_30d
    }
    DEMAT_HOLDINGS {
        VARCHAR holding_id PK
        VARCHAR client_id FK
        DATE snapshot_date
        VARCHAR asset_class
        DECIMAL invested_value_inr
        DECIMAL current_value_inr
        DECIMAL pledged_margin_inr
    }
    TRADES_FNO_EQUITY {
        VARCHAR trade_id PK
        VARCHAR client_id FK
        TIMESTAMP trade_timestamp
        VARCHAR exchange
        VARCHAR segment
        DECIMAL turnover_inr
        DECIMAL brokerage_inr
        DECIMAL realized_pnl_inr
        INTEGER margin_shortfall_flag
    }
    SUPPORT_TICKETS {
        VARCHAR ticket_id PK
        VARCHAR client_id FK
        TIMESTAMP created_at
        VARCHAR issue_category
        DECIMAL resolution_hours
        INTEGER csat_score
        INTEGER escalated_flag
    }
```

### 7.6 One client across the four tables

The example is illustrative only; it is not a generated client record:

| Record | Example |
| :--- | :--- |
| Client profile | `CHB-100492`, Tier-1, `Equity_FnO`, synthetic starting deposit of ₹50,000 |
| Holding snapshot | One dated equity-delivery holding with current value and signed unrealized P&L |
| Trade history | Several NSE `FNO_INDEX` executions with turnover, brokerage, signed P&L, and a 0/1 margin flag |
| Support history | A `Margin_Penalty` ticket with a resolution-time measure and optional CSAT |
| Forward target | `is_churned_30d = 1` only when the documented synthetic label rule evaluates to churn in the future window |

This explains why `client_id` repeats in child tables. It is the join key that ties separate events to a client, not a repeated copy of the full profile.

### 7.7 Constraint checklist

| Table | Database-enforced checks |
| :--- | :--- |
| `users` | Age 18–100; valid city, acquisition, KYC, and income categories; non-negative starting deposit; churn label is 0/1 |
| `demat_holdings` | Valid asset category; invested, current, and pledged values are non-negative |
| `trades_fno_equity` | Exchange, segment, and channel are in allowed categories; turnover and brokerage are non-negative; margin flag is 0/1 |
| `support_tickets` | Valid issue category; non-negative resolution hours; optional CSAT is 1–5; escalation flag is 0/1 |

The schema does not enforce every possible relationship between fields. For example, it does not compare pledged value with a holding’s current value or ensure a negative P&L appears only in an F&O segment. Such rules need a clear business definition before they can become constraints.

---

## 8. Schema Code Walkthrough

The full, executable DDL is in [`src/sql/01_schema.sql`](../../../src/sql/01_schema.sql). It contains four `CREATE TABLE IF NOT EXISTS` statements followed by index declarations.

### 8.1 The complete Day 1 DDL

This listing mirrors the source SQL so the daily log can be studied on its own. If this excerpt and the source file ever differ, [`01_schema.sql`](../../../src/sql/01_schema.sql) is the executable source of truth.

```sql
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
    resolution_hours  DECIMAL(8, 2) NOT NULL CHECK (resolution_hours >= 0),
    csat_score        INTEGER CHECK (csat_score BETWEEN 1 AND 5),
    escalated_flag    INTEGER NOT NULL DEFAULT 0 CHECK (escalated_flag IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_trades_client_timestamp
    ON trades_fno_equity (client_id, trade_timestamp);
CREATE INDEX IF NOT EXISTS idx_holdings_client_id ON demat_holdings (client_id);
CREATE INDEX IF NOT EXISTS idx_tickets_client_id ON support_tickets (client_id);
```

### 8.2 How to read this DDL

1. `CREATE TABLE IF NOT EXISTS users (` starts a table definition. The name `users` is followed by one comma-separated definition per column.
2. `client_id VARCHAR(16) PRIMARY KEY` says the client ID is a short text value and uniquely identifies a client row.
3. `age INTEGER NOT NULL CHECK (...)` combines a whole-number type, a required-value rule, and a valid-range rule. A row outside the allowed range is rejected.
4. `client_id ... REFERENCES users(client_id)` on the three child tables establishes the parent-child relationship. A child cannot reference an unknown client.
5. `DECIMAL(14, 2)` stores a fixed-scale rupee amount. `CHECK (value >= 0)` prevents negative values where the domain says they cannot occur.
6. `DEFAULT 0` supplies a zero when a flag or pledged value is omitted; it does not replace the need to validate the flag’s domain.
7. `csat_score INTEGER CHECK (...)` allows a missing score because the column is nullable. If supplied, the score must be between one and five.
8. `CREATE INDEX ... (client_id, trade_timestamp)` creates the composite access path required by the roadmap; the remaining indexes support client history lookups.

### 8.3 Why `CREATE TABLE IF NOT EXISTS`?

It allows the setup command to be run again without failing solely because a table with the same name already exists. It does **not** migrate a pre-existing table if the schema changes later; schema evolution needs explicit migrations or a fresh database.

### 8.4 Why `VARCHAR` identifiers?

Synthetic identifiers have readable prefixes and may include letters and hyphens. `VARCHAR` represents those values directly. The database’s primary key constraint guarantees uniqueness regardless of the chosen string format.

### 8.5 Why separate integer flags from booleans?

`rm_assigned_flag` is naturally true/false, so it uses `BOOLEAN`. The SRS defines churn and several event flags as integer 0/1 fields; their existing interface is preserved and a `CHECK` limits values to that binary set.

### 8.6 Why does `client_id` repeat in event tables?

That repetition is the relationship key. It does not duplicate the client profile; it says which client owns a specific holding, execution, or support ticket. The FK provides referential integrity, while an index makes client history lookups efficient.

### 8.7 Why do event timestamps have different names?

`trade_timestamp` and `created_at` describe different business events. Explicit names reduce ambiguity when joining multiple event types and make SQL predicates easier to read.

---

## 9. Indexes and the Client-Time Query Pattern

Day 1 defines these indexes:

| Index | Columns | Intended lookup |
| :--- | :--- | :--- |
| `idx_trades_client_timestamp` | `(client_id, trade_timestamp)` | Fetch one client’s trades in time order or over a time range |
| `idx_holdings_client_id` | `(client_id)` | Fetch a client’s holding snapshots |
| `idx_tickets_client_id` | `(client_id)` | Fetch a client’s support history |

The trade index is deliberately **composite**: it stores the client identifier first, followed by the event time. That order matches queries that first select one client and then inspect that client’s events in time order. An index only helps when the query shape uses its leading column(s); it is not a general substitute for good query design.

The composite index was executed and inspected in DuckDB 1.5.6. See the verification output below.

The query shape it is intended to support looks like this:

```sql
SELECT trade_id, trade_timestamp, segment, realized_pnl_inr
FROM trades_fno_equity
WHERE client_id = ?
  AND trade_timestamp <= TIMESTAMP '2026-10-31 23:59:59'
ORDER BY trade_timestamp;
```

The question mark is a parameter placeholder for a bound client ID. Application code should bind values instead of joining untrusted values into SQL text.

### 9.1 Point-in-time timeline for the later feature pipeline

The cutoff is a boundary between information the model may use and behavior it is asked to predict. Both sides are time-ordered; they must never overlap.

```mermaid
flowchart LR
    A["Historical source events<br/>trades, holdings, support"] --> B["Feature window<br/>timestamps <= T0"]
    B --> C{"T0<br/>2026-10-31 23:59:59"}
    C --> D["Forward label window<br/>2026-11-01 through 2026-11-30"]
    B --> E["Feature values available<br/>to the model"]
    D --> F["is_churned_30d<br/>target only"]
```

At Day 1, this contract is a shared constant in [`src/config.py`](../../../src/config.py) and a rule for the next SQL pipeline. It is **not yet enforced by any feature SQL**, because `02_feature_pipeline.sql` is a planned Day 3 artifact.

---

## 10. Python Configuration and Technology Stack

### 10.1 `src/config.py`

```python
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
WAREHOUSE_PATH = DATA_DIR / "warehouse" / "finpulse_broking.duckdb"
SQL_DIR = PROJECT_ROOT / "src" / "sql"

OBSERVATION_CUTOFF = "2026-10-31 23:59:59"
OBSERVATION_CUTOFF_DATE = "2026-10-31"
CHURN_LABEL_DAYS = 30
RANDOM_SEED = 42
```

| Code | Why it is written this way |
| :--- | :--- |
| `Path(__file__)` | Anchors paths to the file’s location rather than whichever folder launched Python. |
| `.resolve().parents[1]` | `config.py` is one level below `src/`, so its second parent is the repository root. |
| `DATA_DIR / "warehouse" / ...` | `pathlib` joins path parts using the current operating system’s separator. |
| `OBSERVATION_CUTOFF` | One shared timestamp avoids subtly different feature cutoffs across scripts. |
| `CHURN_LABEL_DAYS` | Names the forward horizon once rather than repeating an unexplained literal `30`. |
| `RANDOM_SEED` | Gives later synthetic generation and model workflows a shared reproducibility seed. |

### 10.2 `requirements.txt`

The dependency list is grouped by workflow so future contributors can see why a library is included:

- **Data and notebooks:** DuckDB, Pandas, NumPy, PyArrow, JupyterLab, Matplotlib, Seaborn, Plotly, Faker, and Pandera.
- **Machine learning:** scikit-learn, imbalanced-learn, LightGBM, XGBoost, SHAP, and joblib.
- **Serving and UI:** FastAPI, Pydantic, Uvicorn, and Streamlit.
- **Development:** Pytest and HTTPX for application tests.

Version ranges express supported minimum versions, not a fully locked reproducible environment. A lockfile or pinned environment can be added when delivery packaging is built.

### 10.3 Technology stack: what each tool does

| Stack / tool | What it is | How FinPulse uses it | Build stage |
| :--- | :--- | :--- | :---: |
| **Python 3.11+** | Main programming language and runtime | Data generation support, notebook analysis, modeling, API, and UI | Project target |
| **JupyterLab / `.ipynb`** | Interactive documents combining code, output, and Markdown | Primary workspace for data generation, visual EDA, feature checks, model workflows, personas, and SHAP | Days 2–7, 10–11 |
| **DuckDB** | Embedded analytical SQL database | Local relational warehouse and execution engine for DDL and SQL feature/cohort queries | Day 1 onward |
| **SQL** | Declarative language for relational data definitions and queries | DDL, joins, CTEs, `LAG`, `NTILE`, rolling windows, and cohort aggregation | Day 1 onward |
| **Pandas** | Labeled in-memory tabular analysis library | Inspect sampled data and model-ready frames in notebooks; does not replace SQL-owned temporal features | Days 2–7 |
| **NumPy** | Array and numerical computation library | Efficient vectorized synthetic generation and numerical operations | Days 2, 4–6 |
| **Faker** | Synthetic profile/value generator | Generate plausible but fake demographic-like and categorical client attributes | Day 2 |
| **PyArrow / Parquet** | Columnar file format and Python interchange tools | Persist generated snapshots in compact columnar files and move them between Python and DuckDB | Day 2 onward |
| **Pandera** | DataFrame schema validation library | Check generated/in-memory data types, ranges, null rules, and allowed categories before warehouse loading | Day 2 onward |
| **Matplotlib** | Python plotting library | Build labeled foundational charts and static diagnostic figures in notebooks | Day 2 onward |
| **Seaborn** | Statistical plotting layer built on Matplotlib | Compact distribution, relationship, and heatmap views for visual EDA | Day 2 onward |
| **Plotly** | Interactive charting library | Interactive cohort heatmaps, risk views, and SHAP/ROI figures in the portal | Days 10–11 |
| **scikit-learn** | General machine-learning toolkit | Baselines, chronological splitting utilities, preprocessing, calibration, metrics, PCA, and GMM | Days 4–7 |
| **LightGBM / XGBoost** | Gradient-boosted tree learners | Compare tabular churn classifiers on the time-based held-out cohort | Days 4–5 |
| **imbalanced-learn** | Imbalanced classification utilities | Compare SMOTE inside training folds with native class weighting; never resample validation/test rows | Day 4 |
| **SHAP** | Model explanation toolkit | Compute per-client feature contributions for the tree model | Day 7 |
| **joblib** | Python object serialization utilities | Persist fitted Python model/preprocessing artifacts for later loading by the API | Days 4–7 |
| **FastAPI** | Python ASGI web framework | Serve typed client-risk, executive, cohort, and intervention endpoints | Day 9 |
| **Pydantic v2** | Typed data validation and serialization library | Define validated API request/response contracts | Day 9 |
| **Uvicorn** | ASGI server | Run the FastAPI application locally | Day 9 onward |
| **Streamlit** | Python application framework | Build the chosen multipage executive and RM portal without a separate frontend codebase | Days 10–11 |
| **Pytest** | Python test runner | Verify schema behavior, time leakage guards, model outputs, explanations, and API contracts | Days 9–12 |
| **HTTPX** | Python HTTP client | Exercise FastAPI routes through application tests | Days 9–12 |
| **Git / GitHub** | Version control and hosted collaboration | Track SQL, notebooks, documentation, model metrics, and coherent implementation changes | Every day |
| **Make** | Build-command launcher | Expose repeatable setup tasks such as `make install` and `make schema` | Day 1 onward |

#### Related technologies in the wider blueprint

| Technology | Relationship to the chosen build |
| :--- | :--- |
| **PostgreSQL 16 / SQLAlchemy** | The SRS lists these for a server-backed relational option. Day 1 is implemented and verified with DuckDB; PostgreSQL is not required to initialize the current local warehouse. |
| **React** | The architecture allows a React frontend alternative. The roadmap’s simplest chosen UI route is Streamlit, so no React app is part of Day 1. |
| **Docker / Compose** | The roadmap proposes containerized delivery later. The Day 1 schema runs as a local embedded DuckDB file and does not need a database container. |
| **MLflow** | Mentioned as an optional metrics/model tracking route in the SRS. The initial design can write metrics JSON; MLflow is not installed or used on Day 1. |

### 10.4 Why DuckDB is the Day 1 database

DuckDB runs inside the Python process and writes a local database file, so the schema can be initialized without first operating a database server. That keeps laptop setup simple while still letting the project use relational DDL, joins, CTEs, and analytical window functions.

This makes DuckDB a convenient local analytics warehouse for a synthetic portfolio project; it does not make it a production broker transaction platform. Production requirements around concurrent writers, access control, recovery, audit, and deployment need their own design. PostgreSQL is a server-backed option named by the SRS, but it is not used for the Day 1 verification.

### 10.5 `Makefile`

`make install` installs `requirements.txt`. `make schema` connects to the configured warehouse path, reads the schema SQL file, executes it, and prints the table names. The direct Python equivalent is shown in the runbook below.

### 10.6 `.gitignore`

The local DuckDB file and generated raw snapshots are ignored because they are generated data artifacts. The SQL definition is versioned, so the warehouse can be recreated without committing a binary database. Python virtual environments, bytecode, notebook checkpoints, local secrets, and editor settings are also excluded from version control.

---

## 11. How to Reproduce the Day 1 Build

### 11.1 Create and activate a virtual environment (PowerShell)

```powershell
Set-Location "C:\Users\Tokachichu SriCharan\OneDrive\Documents\GitHub\finpulse-broking-churn-clv-engine"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks local activation scripts, either use the machine’s approved execution policy or call the environment interpreter directly as `\.venv\Scripts\python.exe`.

### 11.2 Create or initialize the warehouse

With GNU Make installed:

```powershell
make schema
```

Equivalent direct command:

```powershell
python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb'); c.execute(open('src/sql/01_schema.sql', encoding='utf-8').read()); print(c.execute('show tables').fetchall()); c.close()"
```

On Bash, run the same `python -c` command from the repository root. DuckDB creates the database file on first connection. Re-running the schema is safe for an existing Day 1 database because each table and index uses `IF NOT EXISTS`.

### 11.3 Inspect tables, indexes, and constraints

```powershell
python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb', read_only=True); print(c.execute('show tables').fetchall()); print(c.execute('select index_name, table_name, expressions from duckdb_indexes() order by table_name').fetchall()); print(c.execute('select table_name, constraint_type, constraint_text from duckdb_constraints() order by table_name, constraint_type').fetchall()); c.close()"
```

The expected table names are `users`, `demat_holdings`, `trades_fno_equity`, and `support_tickets`.

---

## 12. Verification Laboratory and Observed Results

The schema was run against a fresh local database using DuckDB **1.5.6**. The database file is present at `data/warehouse/finpulse_broking.duckdb` and is ignored by Git as a reproducible generated artifact.

### 12.1 Schema creation checks

| Check | Observed result |
| :--- | :--- |
| `SHOW TABLES` | `demat_holdings`, `support_tickets`, `trades_fno_equity`, `users` |
| Column inspection | All four tables contain the columns specified in the schema |
| Primary keys | One primary key recorded for each table |
| Foreign keys | Holdings, trades, and tickets reference `users(client_id)` |
| Check constraints | Domain and numeric checks are present in DuckDB constraint metadata |
| Trade access index | `idx_trades_client_timestamp` has expressions `[client_id, trade_timestamp]` |
| Other client indexes | Holdings and tickets each have an index on `client_id` |

### 12.2 Representative constraint behavior

Invalid records were tried in a separate in-memory database so the deliverable warehouse stayed empty:

| Attempt | Result |
| :--- | :--- |
| Insert user with age `17` | Rejected by the age check |
| Insert the same `client_id` twice | Rejected by the primary key |
| Insert a support ticket for a missing client | Rejected by the foreign key |

The other `CHECK` clauses were inspected in DuckDB’s constraint metadata. The schema contains **no generated sample rows** yet; data generation is Day 2.

### 12.3 Why use a separate in-memory database for negative checks?

The negative checks test that invalid inserts fail, but they are not part of the production warehouse. An in-memory connection keeps those experiments isolated and leaves `finpulse_broking.duckdb` in the intended fresh, empty state.

### 12.4 Day 1 Gate

**PASS — schema instantiates in fresh DuckDB 1.5.6.** The four tables and their keys, checks, and requested trade index are present. Representative primary-key, foreign-key, and check failures behave as expected.

---

## 13. Decisions, Boundaries, and Known Limitations

1. **DuckDB is the Day 1 execution target.** The project uses an embedded analytical database so a developer can initialize the schema locally without running a database server.
2. **The roadmap’s requested composite index is implemented.** `(client_id, trade_timestamp)` is defined as one composite index and was verified against the installed DuckDB version.
3. **Schema creation is not schema migration.** `IF NOT EXISTS` does not alter an older table definition. If the schema changes after data exists, use an explicit migration or rebuild a disposable synthetic warehouse.
4. **The database has zero business rows on Day 1.** The 100K+ synthetic relational records and referential-integrity audit are Day 2 work.
5. **The model feature ABT is not built yet.** RFM quintiles, `LAG` gaps, inactivity windows, F&O loss ratios, and the 38-feature table belong to Day 3 SQL.
6. **Date types carry no timezone.** The schema uses the SRS’s `TIMESTAMP`/`DATE` definitions. The generator and feature pipeline must agree on timezone interpretation and cutoff boundaries.
7. **Domain checks encode current synthetic categories.** If new channels, asset classes, or product segments are introduced, update the schema, generator, and documentation together.
8. **The generated database is ignored by Git.** Recreate it from the versioned SQL to avoid binary warehouse churn; source snapshots and trained models will have their own handling rules.
9. **The project target is Python 3.11+, while this schema verification ran on Python 3.10.11.** The DDL passed with DuckDB 1.5.6; full project setup and notebook/model dependencies should be verified in the documented Python 3.11+ environment.
10. **The roadmap calls for unresolved tickets, but the SRS table has no status field.** The current `resolution_hours NOT NULL` field cannot distinguish open from resolved tickets. Resolve this with a documented schema extension or adjust the synthetic signal before claiming to model unresolved tickets.
11. **The flat fee is described per order, but the table has trade/execution IDs and no order ID.** Day 2 must define whether one synthetic row equals one fee-bearing order or add an order identifier before simulating split fills.
12. **The F&O and MTF records are simplified.** No contract/expiry/strike/quantity, MTF balance, interest, pledge event, or statutory fee breakdown exists in this schema; avoid presenting these synthetic flags and totals as complete account statements.
13. **`kyc_segment` is named more broadly than its values.** Its current categories describe the product suite; they do not encode KYC verification status.

---

## 14. Interview Defense

### Q1. Why use four tables instead of one wide table?

**Answer:** Each table has a clear row grain. Client attributes belong to one client row, holdings represent asset snapshots, trades represent executions, and tickets represent support interactions. Primary and foreign keys keep relationships intact while preventing repeated profile fields from being copied onto every event.

### Q2. What does a foreign key protect here?

**Answer:** It prevents an event from referring to a nonexistent client. For example, a support interaction with a misspelled or missing `client_id` is rejected rather than becoming an orphan row that disappears from client-level joins.

### Q3. Why is `realized_pnl_inr` allowed to be negative?

**Answer:** A realized loss is a valid financial outcome and is central to the F&O risk analysis. Turnover and brokerage are non-negative measures, but P&L is signed by definition.

### Q4. Why add a composite index on client and timestamp?

**Answer:** The feature pipeline reads each client’s executions in chronological order and over date windows. An index ordered by `(client_id, trade_timestamp)` fits that access pattern and was confirmed in DuckDB metadata.

### Q5. Does creating the four tables mean the warehouse is complete?

**Answer:** No. Day 1 establishes the structure and verifies it can be created. Day 2 generates and audits linked synthetic records. Day 3 builds the point-in-time analytical features in SQL.

### Q6. How do you prevent leakage with this schema?

**Answer:** The schema stores both event time and a forward churn label, but the schema alone does not prevent leakage. Every Day 3 feature query must filter source events at or before `2026-10-31 23:59:59`, while the label is measured only in the subsequent 30-day window.

### Q7. Why use constraints if Pandera will validate generated data too?

**Answer:** They protect different boundaries. SQL constraints protect data at warehouse insertion time. Pandera can validate an in-memory frame before loading or training. Keeping both catches errors at the point where they are easiest to diagnose.

---

## 15. Day 2 Handoff

Day 2 will create synthetic data that satisfies the Day 1 schema:

1. Before generating, settle the churn-label rule and the support-ticket status gap documented above.
2. Decide whether a trade row represents one fee-bearing synthetic order or whether the schema needs an order identifier for fills.
3. Generate 15,000 client profiles with deterministic seeds.
4. Generate linked holdings, trade executions, and support interactions.
5. Embed understandable behavioral patterns that influence forward churn without using future data as a feature.
6. Validate categories, types, null behavior, row counts, and foreign-key integrity.
7. Use notebook cells to show dataset shape, examples, quality checks, and clear EDA visuals in the `INT234` step-by-step style.
8. Load the validated records into the local DuckDB warehouse and record actual row counts and label prevalence.

Day 2 is now complete. See the [Day 2 action log](./Day_02_Action_Log.md) for the generated dataset, causal signal design, stack walkthrough, and validation evidence.

### Day 2 schema evolution note

Day 2 addressed the unresolved-ticket gap identified above by adding `resolved_flag` and allowing `resolution_hours` to be `NULL` only while a ticket remains unresolved. The original Day 1 verification remains a record of the Day 1 schema state; the current executable schema has the added Day 2 contract. The Day 2 build and current record counts are documented in [Day_02_Action_Log.md](./Day_02_Action_Log.md).

---

<div align="center">
  <img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" />
</div>
