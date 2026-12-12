<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FinPulse AI · DAY 08
## Next-Best-Action Policy & Expected Brokerage Value
### From model evidence to a deterministic, budget-aware review recommendation

<p align="center">
  <img src="https://img.shields.io/badge/Sprint-03_Explain_%26_Serve-0284C7?style=for-the-badge&logo=gitbook&logoColor=white" alt="Sprint 3" />
  <img src="https://img.shields.io/badge/Day-08_of_12-0891B2?style=for-the-badge&logo=googlecalendar&logoColor=white" alt="Day 8" />
  <img src="https://img.shields.io/badge/Policy-Deterministic-7C3AED?style=for-the-badge" alt="Deterministic action policy" />
  <img src="https://img.shields.io/badge/Budget-Guardrail_Active-16A34A?style=for-the-badge&logo=checkmarx&logoColor=white" alt="Budget guardrail active" />
  <img src="https://img.shields.io/badge/Notebook-15_Visuals-0891B2?style=for-the-badge&logo=jupyter&logoColor=white" alt="Fifteen notebook charts" />
</p>

---

</div>

## 📑 Table of Contents

1. [Day 8 at a glance](#1-day-8-at-a-glance)
2. [Why a broker needs an action policy](#2-why-a-broker-needs-an-action-policy)
3. [The data science concepts behind Next-Best-Action](#3-the-data-science-concepts-behind-next-best-action)
4. [The Day 8 input contract](#4-the-day-8-input-contract)
5. [Decision matrix and rule precedence](#5-decision-matrix-and-rule-precedence)
6. [Expected retained brokerage, cost, and net value](#6-expected-retained-brokerage-cost-and-net-value)
7. [Campaign budget allocation](#7-campaign-budget-allocation)
8. [Human-readable decision reasons](#8-human-readable-decision-reasons)
9. [End-to-end architecture and technology stack](#9-end-to-end-architecture-and-technology-stack)
10. [Python code walkthrough from inputs to saved recommendations](#10-python-code-walkthrough-from-inputs-to-saved-recommendations)
11. [Notebook charts: what each view teaches](#11-notebook-charts-what-each-view-teaches)
12. [One client worked from first principles](#12-one-client-worked-from-first-principles)
13. [How to read the four new notebook views](#13-how-to-read-the-four-new-notebook-views)
14. [Measured results and Day 8 verification](#14-measured-results-and-day-8-verification)
15. [Reproduce the build](#15-reproduce-the-build)
16. [Assumptions, boundaries, and responsible use](#16-assumptions-boundaries-and-responsible-use)
17. [Troubleshooting](#17-troubleshooting)
18. [Spaced recall and interview practice](#18-spaced-recall-and-interview-practice)
19. [Day 9 handoff](#19-day-9-handoff)

---

## 1. Day 8 at a glance

| Roadmap card | Day 8 implementation and result |
| :--- | :--- |
| **Objective** | Combine calibrated churn probability, brokerage CLV, GMM persona, SIP holding evidence, and client-level SHAP into one deterministic review decision. |
| **Policy outputs** | Proposed action, final action, reason, churn/CLV tiers, SHAP F&O signal, estimated cost, assumed uplift, expected retained brokerage, expected net value, ROI ratio, budget rank, and status. |
| **Offer example** | High-value F&O clients with a high churn tier and positive local F&O SHAP evidence can qualify for a 15-day zero-brokerage offer plus a risk-desk call. |
| **Budget** | A configurable **₹500** campaign scenario is used for this run; this is a code setting for analysis, not an external authorization to spend. |
| **Economics** | `expected retained brokerage = calibrated churn probability × assumed relative uplift × discounted 12M brokerage CLV`. |
| **Guardrails** | Non-positive expected net value is rejected; funded actions stay within budget; every client receives exactly one final recommendation status. |
| **Persistence** | DuckDB table `client_nba_recommendations`, local CSV, and aggregate JSON scenario report. |
| **Notebook** | 16 original policy code cells plus 4 added teaching visualizations (20 code cells and 15 chart outputs) with explanations. |
| **Interpretation** | Uplift and contact costs are planning assumptions, not experimentally measured effects. The policy produces a review recommendation, not a promise of retention. |

### Day 8 build card: Objective → Resource → Lab → Verify → Outcome

| Roadmap field | What it means for today's build |
| :--- | :--- |
| **Objective** | Make the existing model evidence usable through a stable decision matrix, while preserving assumptions and review reasons. |
| **Resource** | Decision rules, expected-value arithmetic, budget allocation, GMM segment labels, Day 5 CLV, and Day 7 local SHAP evidence. |
| **Lab** | Create `src/ml/nba_engine.py`; map clients into action proposals; calculate scenario value/cost; apply a total budget; save one row per client. |
| **Verify** | Check zero-budget behavior, tier boundaries, positive-net eligibility, campaign spend ≤ budget, unique client grain, and saved row counts. |
| **Outcome** | **A reproducible Next-Best-Action scenario is integrated with SHAP, persona, churn probability, and CLV, with cost and budget gates.** |

### Files and artifacts built or updated

| File or table | Responsibility |
| :--- | :--- |
| [`src/ml/nba_engine.py`](../../../src/ml/nba_engine.py) | Input joins, fixed churn tiers, positive-CLV tiers, ordered rules, cost/value estimates, deterministic budget allocation, persisted outputs. |
| [`notebooks/07_nba_policy_and_roi.ipynb`](../../../notebooks/07_nba_policy_and_roi.ipynb) | Beginner-first explanations, rule inspection, expected-value examples, sensitivity analysis, and 15 executed charts. |
| DuckDB `client_nba_recommendations` | One recommendation and explanation/economics record per scored client. |
| [`models/artifacts/day08_nba_report.json`](../../../models/artifacts/day08_nba_report.json) | Scenario assumptions, thresholds, action counts, budget totals, and output metadata. |
| `models/artifacts/day08_nba_recommendations.csv` | Full local row-level recommendation export; generated locally. |
| [`models/README.md`](../../../models/README.md) | Day 8 report/export documentation. |
| [`docs/Daily_Actions/Sprint_3_Explainability_and_API/README.md`](./README.md) | Sprint index updated to show Day 8 status and deliverables. |

---

## 2. Why a broker needs an action policy

Days 4–5 built a classifier for a defined 30-day no-trade outcome and calibrated the score. Day 5 also formed a discounted 12-month brokerage CLV scenario. Day 6 described behavior with probabilistic personas. Day 7 explained the selected tree's local score contributions. A broker-facing workflow still needs a careful answer to: **what should a human review next, and what assumptions support that recommendation?**

If a list simply sorts all clients by churn probability, it may prioritize low-value accounts over clients where potential brokerage exposure is larger. If it sorts only by CLV, it can over-prioritize accounts with no near-term inactivity signal. A decision rule can combine both dimensions, add relevant behavioral evidence, estimate offer cost, and state why each row received an action.

An NBA engine here means **Next-Best-Action policy engine**. It is a deterministic set of versioned conditions. It does not learn a new ML model, invent a probability of offer acceptance, or prove an offer will change behavior. When the same inputs and policy settings are supplied, it returns the same action.

### A small service journey

```mermaid
flowchart LR
    A[Client score from Day 5] --> C[Churn tier]
    B[Discounted CLV from Day 5] --> D[CLV tier]
    E[Behavioral persona from Day 6] --> F[Ordered business rules]
    G[Local F&O SHAP values from Day 7] --> F
    H[SIP holding state] --> F
    C --> F
    D --> F
    F --> I[Proposed action]
    I --> J[Expected retained value minus estimated cost]
    J --> K{Net positive?}
    K -->|No| L[Monitor; no funded action]
    K -->|Yes| M[Budget priority queue]
    M --> N{Budget remains?}
    N -->|No| O[Budget deferred]
    N -->|Yes| P[Funded review recommendation]
    P --> Q[Human review / Day 9 API]
```

### Why decisions need a reason

A numeric score does not tell an RM why the row entered a campaign. The policy saves a `decision_reason` alongside the action. Examples include:

- `High churn tier + high brokerage CLV + F&O persona + positive local F&O SHAP evidence.`
- `SIP holding + moderate/high CLV + moderate/high churn tier; review portfolio needs.`
- `Positive expected net value, but remaining campaign budget is insufficient.`
- `Estimated action cost is greater than or equal to scenario-based retained value.`

The reason string is deliberately tied to rule conditions. It is not a free-form generative explanation and cannot silently make up a factor.

---

## 3. The data science concepts behind Next-Best-Action

### 3.1 Classification and policy answer different questions

The Day 5 classifier answers a predictive question: **given the features, how likely is the defined label under the fitted model?** The Day 8 policy answers a prescriptive question: **given the score and configured rules, which review option should be considered?**

| System | Question | Example output |
| :--- | :--- | :--- |
| Churn classifier | What is the modeled probability of the 30-day no-trade label? | `0.31` calibrated probability. |
| CLV scenario | What discounted 12-month brokerage run-rate value is estimated? | `₹110` conditional value scenario. |
| Persona model | Which behavioral mixture component is the strongest match? | `F&O-Oriented Traders`, plus soft memberships. |
| SHAP | Which features raised or lowered the tree's raw score for this client? | Positive F&O-loss contribution. |
| NBA rules | Which configured review action follows from these inputs? | Portfolio review or monitor. |
| Causal uplift model | How much would an action change outcomes compared with no action? | **Not estimated in this build.** |

### 3.2 What is deterministic policy logic?

A deterministic policy can be read as a series of `if` conditions. For example:

```python
if high_churn and high_clv and fno_persona and positive_fno_shap:
    action = "Zero-Brokerage 15-Day Cashback + Risk Desk Call"
elif sip_holder and valuable and moderate_or_high_churn:
    action = "Portfolio Health Review"
else:
    action = "Monitor / No Funded Action"
```

The phrase “Next-Best-Action” is a business label; it does not mean a mathematical optimizer discovered the globally best intervention. Here, it means an ordered and reproducible set of eligibility rules followed by explicit economics and budget checks.

### 3.3 Churn probability tiers

The implementation uses two fixed cutoffs:

| Tier | Rule | Current setting | Interpretation |
| :--- | :--- | ---: | :--- |
| **High** | `P(churn) >= 0.22` | `0.22` | High-priority probability band for the scenario. |
| **Moderate** | `0.16 <= P(churn) < 0.22` | `0.16` | Middle band for review eligibility. |
| **Low** | `P(churn) < 0.16` | — | Does not meet the moderate threshold. |

These are deterministic policy cutoffs, not confidence intervals and not proof that the client will churn. They are visible constants so a policy owner can review and version them deliberately.

### 3.4 CLV tiers

CLV tiers use the median and upper quartile of **positive CLV values** in the current portfolio. Values of zero remain Low. For this run, the thresholds are stored in `day08_nba_report.json` so a reader can see the actual rupee cutoffs used.

- Below the positive-value median: **Low**.
- At or above the positive-value median: **Moderate**.
- At or above the positive-value 75th percentile: **High**.
- A zero-value client remains **Low**, even if the portfolio has many zero values and quantiles tie.

These relative tiers adapt to the scored portfolio. That means their threshold can move when the client mix changes. For production, a business owner may prefer approved fixed rupee thresholds once reliable multi-period CLV distributions exist.

### 3.5 Personas as behavior context

Day 6's GMM discovered overlapping statistical groups. Day 8 uses the most likely persona name to route one specialized rule for the `F&O-Oriented Traders` group. The persona is not a risk score and does not replace the soft membership probabilities. It adds behavioral context to a decision that also requires churn, value, and SHAP evidence.

### 3.6 Local SHAP evidence and global importance

Global feature importance summarizes model behavior across many rows. It can say which features the model relies on on average. It cannot tell the RM why a particular client received a high score today. Day 7 supplies local SHAP values for each client.

Day 8 uses four F&O-related local SHAP columns. It clips negative values to zero and sums positive contributions:

```text
FNO_SHAP_SIGNAL_i = sum_j(max(phi_ij, 0))
```

If the sum is greater than zero, at least one of those local F&O inputs raises the underlying tree margin toward the positive no-trade class. The signal is not a causal score, and it only controls whether the F&O-specific rule can match.

### 3.7 Predictive risk versus causal uplift

The classifier estimates a probability under observational synthetic data. A causal uplift quantity would compare a client's outcome under two possible states: action and no action. For client `i`, a causal effect could be represented as:

```text
uplift_i = P(churn_i = 1 | no action) - P(churn_i = 1 | action)
```

We observe only one of those outcomes for a real client. Estimating the difference requires randomized experiments or a defensible causal method with adequate data and assumptions. The project has no intervention outcomes, so its uplift values are explicit assumptions for sensitivity analysis only.

### 3.8 Why decision rules are ordered

More than one condition can apply. A high-value F&O client may also hold SIP assets. Without rule order, the system could emit two actions or choose inconsistently. The code checks the most specific, highest-priority rule first, then suppresses later matches with negated masks. This produces exactly one proposal per client.

---

## 4. The Day 8 input contract

The policy joins `client_scores` with `client_shap_explanations` on `client_id`, validating a one-to-one relationship. The core fields are:

| Input | Source | What it means in the policy |
| :--- | :--- | :--- |
| `calibrated_churn_probability` | Day 5 `client_scores` | Calibrated probability of the modeled forward no-trade label. |
| `brokerage_clv_12m_inr` | Day 5 `client_scores` | Discounted historical brokerage run-rate value scenario. |
| `brokerage_365d_inr` | Day 3 analytical base table carried by Day 6 | Used to estimate a 15-day brokerage concession. |
| `brokerage_at_risk_inr` | Day 5 value attached in Day 6 | Retained for context and inspection; it is not added again to the net-value equation. |
| `persona_name` | Day 6 `client_scores` | Most likely GMM persona for a compact policy rule. |
| `sip_aum_inr` | Day 6 `client_scores` | Current SIP-related holding snapshot; positive value marks an observed holder. |
| `positive_risk_drivers`, `protective_drivers` | Day 7 explanations | Human-readable local evidence shown to a reviewer. |
| Four F&O SHAP columns | Day 7 explanations | Numeric local contributions used to gate the F&O-specific recommendation. |
| `score_cohort_role` | Day 6 `client_scores` | Train/validation/test score provenance, retained for evaluation and reporting. |

The target label is not used by the policy rules. It is retained in the warehouse for later evaluation only. This prevents a future outcome from leaking into a recommendation that is supposed to be made before that outcome is known.

### One-to-one grain requirement

One `client_scores` row represents one client. One `client_shap_explanations` row also represents one client. An inner join is accepted only if its result has the same row count as the score table and remains unique by `client_id`. If an explanation is missing, the workflow fails rather than silently generating a recommendation with incomplete evidence.

---

## 5. Decision matrix and rule precedence

The rules run in this order:

| Priority | Conditions | Proposed action | Reason the rule exists |
| :---: | :--- | :--- | :--- |
| 1 | High churn + High CLV + `F&O-Oriented Traders` persona + positive F&O SHAP signal | **Zero-Brokerage 15-Day Cashback + Risk Desk Call** | Specific financial-risk evidence and high modeled value justify a targeted review scenario. |
| 2 | SIP AUM > 0 + Moderate/High CLV + Moderate/High churn | **Portfolio Health Review** | A client with observed SIP holdings receives a portfolio-focused human review. |
| 3 | High CLV + Moderate/High churn and no earlier rule | **Relationship Manager Portfolio Review** | Preserve a human review path for other valuable clients. |
| 4 | High churn and no earlier rule | **Digital Education Nudge** | Lower-cost outreach proposal for a high score without the higher-priority criteria. |
| 5 | No prior rule matches | **Monitor / No Funded Action** | Avoid inventing an action when policy conditions are not met. |

### Priority prevents conflicting actions

Let `F` mean that the F&O-specific rule matched, `S` mean that the SIP review rule matched, and `R` mean that the RM review rule matched. The masks for later rules include `not F`, `not S`, and `not R` as appropriate. This means a row can only occupy one proposal branch. The final output still contains two fields:

- `proposed_action`: result of this decision matrix before expected value and budget.
- `recommended_action`: final result after net-value and budget gates.

### Why use SHAP numerically instead of matching words?

The Day 7 text fields show up to three positive and two protective drivers for readability. They are a presentation summary and can omit other SHAP features. The F&O condition therefore reads the underlying numeric F&O contribution columns. That makes the rule more stable than searching a sentence for words such as “loss” or “F&O”.

### Why SIP AUM means “observed SIP holding” here

`sip_aum_inr` is a value from a current holdings snapshot. Positive value supports a simple “SIP holder observed” rule. It does not prove that a recurring SIP mandate is active or that the client wants a mutual fund conversation. The action text says “Portfolio Health Review” rather than promising an investment recommendation.

---

## 6. Expected retained brokerage, cost, and net value

### 6.1 Start with a clear unit

`brokerage_clv_12m_inr` is a discounted 12-month brokerage scenario from Day 5. It is expressed in rupees. The model probability describes the next 30-day no-trade label. These periods differ, so the policy formula treats the churn probability as an exposure weight on the 12-month value scenario. That simplification is transparent but does not create a validated survival model.

### 6.2 Relative uplift and absolute probability change

Let:

- `p_i` = client's calibrated Day 5 no-trade probability;
- `u_a` = assumed relative retention uplift for action `a`;
- `V_i` = Day 5 discounted 12-month brokerage CLV for client `i`;
- `C_ia` = estimated rupee cost of action `a` for client `i`.

The scenario says an action reduces current churn probability by a fraction `u_a`:

```text
assumed probability reduction = p_i * u_a
```

For example, `p = 0.40` and `u = 0.20` gives an assumed reduction `0.08`, or eight percentage points; the scenario's post-action probability would be `0.32`. It does **not** mean the action has been measured to cause that reduction.

### 6.3 Gross retained value

The estimated expected brokerage value associated with that probability change is:

```text
gross expected retained brokerage_i = p_i * u_a * V_i
```

This multiplies an absolute probability delta by the 12-month value scenario. If `p = 0.40`, `u = 0.20`, and `V = ₹200`, gross expected retained brokerage is `0.40 * 0.20 * ₹200 = ₹16`.

### 6.4 Action cost assumptions

| Action | Estimated cost formula in this run | Scenario setting |
| :--- | :--- | :--- |
| Zero-brokerage 15-day offer + risk-desk call | `brokerage_365d_inr * 15 / 365 + ₹1.50` | Waived brokerage estimated from historical daily average plus a small call-cost assumption. |
| Portfolio health review | `₹2.00` per selected client | Assumed variable review/contact cost. |
| RM portfolio review | `₹1.50` per selected client | Assumed variable contact cost. |
| Digital education nudge | `₹0.25` per selected client | Assumed message delivery cost. |
| Monitor / no funded action | `₹0.00` | No campaign cost is assigned. |

The small fixed values keep the synthetic portfolio scenario analyzable and are not audited operating costs. A real brokerage team should replace them with finance-approved incremental costs. The zero-brokerage action estimates a concession using observed recent brokerage pace; the actual future commission waived could be lower or higher.

### 6.5 Net value and ROI ratio

```text
expected net value = gross expected retained brokerage - estimated action cost
expected ROI ratio = expected net value / estimated action cost
```

Only strictly positive expected net value enters the budget candidate list. Zero or negative scenarios become `Monitor / No Funded Action` with status `non_positive_net_value`.

For the example above, if action cost is `₹5.50`:

```text
gross expected retained brokerage = ₹16.00
estimated action cost              = ₹5.50
expected net value                 = ₹10.50
expected ROI ratio                 = ₹10.50 / ₹5.50 ≈ 2.60
```

That ratio is net scenario value divided by estimated cost. It can be written as `2.60` or `191%`, but it is not a measured investment return. It relies on the hypothetical uplift.

### 6.6 Action-specific uplift settings

| Proposed action | Relative uplift assumption |
| :--- | ---: |
| Zero-brokerage offer + risk desk call | 20% |
| Portfolio health review | 20% |
| RM portfolio review | 15% |
| Digital education nudge | 10% |
| Monitor | 0% |

These values are named constants in the module and written into the JSON report. They exist to demonstrate how uplift assumptions flow through the calculation. They are **not** fitted from data, selected by an experiment, or validated as likely response rates.

### 6.7 Why add sensitivity analysis?

If a 5% assumption funds almost nobody but a 20% assumption funds many clients, the policy's output is sensitive to an uncertain input. The notebook varies a multiplier on the action uplift and recalculates the funded set. This does not discover the true uplift; it tells us how much the current plan depends on that guess.

---

## 7. Campaign budget allocation

### 7.1 Why a budget guardrail is necessary

An action can have positive estimated net value but still exceed the campaign budget when many clients qualify. The engine therefore:

1. Keeps proposed actions whose scenario net value is greater than zero.
2. Calculates `expected_net_value / estimated_action_cost` for each candidate.
3. Sorts by that net-value-per-rupee ratio, then by net value, then ascending `client_id`.
4. Walks the candidates once and funds a complete action if its cost fits the remaining budget.
5. Marks an action `budget_deferred` if it is positive-net but does not fit at that point.
6. Verifies the total funded spend is no more than the configured cap.

The secondary keys make ties reproducible. `client_id` is not used to decide business value; it is only a stable tie-breaker after the numeric criteria are equal.

### 7.2 Why this is a greedy heuristic, not a global optimum

The method prioritizes the largest expected net benefit for each rupee of cost. For indivisible actions with different costs, a greedy ordering is not guaranteed to maximize the total net value across every possible combination. Exact knapsack optimization would require a separate approved objective, a cost granularity, operational constraints, and a solver. This build uses an easy-to-audit heuristic and records its name in the report instead of claiming a mathematical global optimum.

### 7.3 Budget statuses

| Status | Meaning | Final action |
| :--- | :--- | :--- |
| `funded` | Rule matched, scenario net is positive, and the cost fit within the campaign cap. | The proposed action. |
| `budget_deferred` | Rule matched and net value is positive, but the action did not fit the remaining budget. | Monitor / no funded action. |
| `non_positive_net_value` | Proposed action cost was greater than or equal to scenario retained value. | Monitor / no funded action. |
| `monitor` | No action rule matched. | Monitor / no funded action. |

“Funded” only means that the hypothetical budget allocator accepted the row. It is not payment authorization, a client contact, or confirmation that a campaign exists.

---

## 8. Human-readable decision reasons

Each row carries both `rule_reason` and final `decision_reason`. Before the economic checks, `rule_reason` states why a proposal matched. The final reason can change to describe a non-positive net scenario or budget deferral. That gives Day 9's client-risk endpoint a clean response explanation.

| Example field | Explanation |
| :--- | :--- |
| `rule_reason` | Why the deterministic action rule was selected. |
| `decision_reason` | Why the final funded/monitor/deferred outcome occurred. |
| `positive_risk_drivers` | Day 7 local model evidence that raises the tree's raw churn margin. |
| `protective_drivers` | Day 7 local model evidence that lowers the tree's raw churn margin. |
| `assumed_relative_retention_uplift` | The explicit scenario input used in expected value; not observed response. |
| `expected_roi` | Scenario net value divided by estimated action cost. |

The action string and its reason are different things. “Portfolio Health Review” is the recommendation; “SIP holding + moderate/high CLV + moderate/high churn tier” records the conditions that selected it.

---

## 9. End-to-end architecture and technology stack

```mermaid
flowchart TD
    A[DuckDB client_scores] --> C[One-to-one client join]
    B[DuckDB client_shap_explanations] --> C
    C --> D[Assign churn and CLV tiers]
    C --> E[Sum positive F&O SHAP evidence]
    D --> F[Ordered rule matrix]
    E --> F
    F --> G[Proposed action + reason]
    G --> H[Expected benefit - estimated cost]
    H --> I{Net value positive?}
    I -->|No| J[Monitor / no funded action]
    I -->|Yes| K[Net value per cost sort]
    K --> L[Greedy ₹500 budget gate]
    L --> M[Final recommendation table]
    M --> N[DuckDB + CSV + JSON report]
    M --> O[Day 8 notebook charts]
    M --> P[Day 9 typed API]
```

| Technology | What it is | How Day 8 uses it |
| :--- | :--- | :--- |
| Python | General-purpose language. | Implements the explicit conditions and arithmetic. |
| pandas | Labeled tabular data library. | Joins one-row-per-client inputs, assigns tiers, summarizes decisions. |
| NumPy | Array and numeric computing library. | Handles clipping, finite-value checks, and safe cost/ROI arithmetic. |
| DuckDB | Embedded analytical database. | Supplies Day 6 scores and Day 7 explanations and stores Day 8 decisions. |
| Matplotlib / Seaborn | Visualization tools. | Show policy counts, value/cost, persona coverage, budget, and sensitivity. |
| Jupyter / nbconvert | Executable notebook workflow. | Combines theory, numbered commented code, outputs, and plots. |
| Git / JSON | Versioned code and structured scenario report. | Keeps policy source reviewable and assumptions/results machine-readable. |

### Artifacts built today

| Artifact | Purpose | Version-control behavior |
| :--- | :--- | :--- |
| `src/ml/nba_engine.py` | Reusable deterministic decision and budget workflow. | Tracked source. |
| `notebooks/07_nba_policy_and_roi.ipynb` | Executed, commented learning document with 15 visual outputs and 20 numbered code cells. | Tracked. |
| `client_nba_recommendations` | Queryable row-level recommendations in DuckDB. | Local generated warehouse is ignored. |
| `day08_nba_recommendations.csv` | Local full client export. | Generated CSV is ignored. |
| `day08_nba_report.json` | Aggregate thresholds, assumptions, counts, spend, and scenario values. | Aggregate JSON is tracked. |
| `Day_08_Action_Log.md` | Beginner-first policy and expected-value guide. | Tracked documentation. |

---

## 10. Python code walkthrough from inputs to saved recommendations

### 10.1 Constants at the top of the module

The constants put thresholds and scenario assumptions in one visible place:

- `HIGH_CHURN_PROBABILITY` and `MODERATE_CHURN_PROBABILITY` set churn tiers.
- Campaign budget sets the portfolio-wide hypothetical spend cap.
- Offer days and call/review/nudge costs define cost scenarios.
- `ACTION_UPLIFT_ASSUMPTIONS` maps each proposal to a relative scenario uplift.
- `FNO_SHAP_COLUMNS` names the exact Day 7 local attribution columns used by the specialized rule.

Changing a constant changes the deterministic output, so a real deployment should version the policy settings and return a policy version in API responses.

### 10.2 `_load_policy_inputs`

1. Connect to the warehouse read-only.
2. Select only the needed score/value fields from `client_scores`.
3. inspect `client_shap_explanations` for each required SHAP column.
4. Raise a readable error if Day 7 fields are missing.
5. Join by `client_id` and validate one-to-one cardinality.
6. Fail when the join drops a score row or creates duplicate clients.
7. Fill missing numeric F&O SHAP values with zero only after schema checks. Zero here means “no positive evidence available for that feature,” not a positive contribution.

The read-only source connection prevents policy creation from changing the upstream score or explanation tables.

### 10.3 `assign_churn_tiers`

The function begins every row as Low, upgrades rows at the moderate threshold, and finally upgrades high-threshold rows. Assigning High last is important: a high probability also meets the moderate cutoff, so the more specific High label must win.

### 10.4 `assign_clv_tiers`

The function filters to positive values before computing the median and 75th percentile. This avoids a portfolio with many zero values turning a zero-value client into a High CLV client because quantiles tied at zero. If no client has positive CLV, all rows stay Low and the report records zero thresholds.

### 10.5 `_assign_fno_shap_signal`

`clip(lower=0.0)` replaces negative contributions with zero. Summing the resulting four fields preserves only evidence that raises the raw tree margin. A positive sum gates the specialized F&O rule. Other policies still use churn and CLV without requiring F&O evidence.

### 10.6 `_select_proposed_actions`

The function initializes every row as monitor, then computes each boolean mask. It applies the F&O action first. Each later mask excludes earlier matches so a client cannot receive two proposed actions. `rule_reason` is assigned in the same mask as the action, keeping condition and reason in sync.

### 10.7 `_estimate_action_economics`

The function maps proposed action strings to relative uplift assumptions. It sets costs for the chosen actions and leaves monitor cost at zero. The zero-brokerage concession uses the trailing annual brokerage divided by 365 and multiplied by 15 days, plus a small assumed desk-call cost. Then the vectorized arithmetic computes:

```text
assumed absolute probability reduction = calibrated P × relative uplift
gross value = absolute probability reduction × discounted CLV
net value = gross value − action cost
ROI ratio = net value / cost, or zero when cost is zero
```

The calculations are performed for all proposed actions so the notebook can compare positive and negative scenarios. Only the positive-net rows are eligible for budget allocation.

### 10.8 `_allocate_campaign_budget`

The allocator resets final recommendation to monitor. It filters proposals to strictly positive net value, computes net value per unit cost, and sorts with stable tie-breakers. It walks the sorted table, decrements remaining budget when a complete action fits, and marks positive-net rows as budget-deferred when they do not fit. It separately labels non-positive scenarios. A final assertion in the orchestrator checks total funded spend against the cap.

### 10.9 `run_nba_workflow`

This is the orchestration function:

1. Validate the supplied budget is finite and non-negative.
2. Load score and explanation inputs.
3. Derive churn tier, positive-value CLV tier, and F&O SHAP signal.
4. Assign one proposal and reason per client.
5. Calculate scenario cost and value.
6. Allocate the budget.
7. Verify client grain, cost signs, finite amounts, and spend cap.
8. Save CSV, replace `client_nba_recommendations` in DuckDB, and write JSON.

The output includes all intermediate values. A reviewer can reconstruct why an action was proposed and see why it was funded, deferred, rejected, or left at monitor.

### 10.10 Report aggregation

The report distinguishes:

- total proposed costs if every proposal were selected;
- actual funded spend;
- hypothetical retained brokerage for each proposal group;
- funded expected net value;
- non-positive net counts and budget-deferred counts.

This matters because summing every proposal's estimated cost and calling it campaign spend would incorrectly include clients who were never funded.

---

## 11. Notebook charts: what each view teaches

The executed notebook now includes **15 chart outputs**: the original 11 policy views plus four additional teaching views. The first group explains portfolio segments and guardrails; the later views explain economics and uncertainty.

| # | Visualization | What to inspect | Careful interpretation |
| :---: | :--- | :--- | :--- |
| 1 | Churn probability and CLV distributions | Score thresholds and rupee-value spread. | Two separate input measures, not one combined score. |
| 2 | Churn tier × CLV tier heatmap | Client counts in the 3×3 matrix. | A count matrix for policy review, not an outcome-rate chart. |
| 3 | Proposed action vs final status stacked bars | How many proposals were funded, deferred, non-positive, or monitored. | Shows the effect of the economic and budget gates. |
| 4 | Estimated action cost vs gross expected retained brokerage | Which candidates fall above/below break-even and their value bubble. | Scenario estimates depend on assumed uplift and estimated costs. |
| 5 | Scenario net ROI by funded action | Spread of estimated net-to-cost ratio among funded rows. | Not realized investment performance. |
| 6 | Persona × recommendation mix heatmap | Within-persona share assigned each final recommendation. | A direct result of policy logic, not a causal property of personas. |
| 7 | Cumulative campaign spend and expected net value | How greedy priority consumes the budget. | Audits spend cap; sorting is a heuristic, not an exact optimizer. |
| 8 | Positive F&O SHAP signal by rule group | Whether the F&O-specific rule has positive local evidence. | Audits one rule condition; does not establish causality. |
| 9 | Uplift-assumption sensitivity | Funded rows and value scenario as assumed uplift changes. | More optimism can alter policy decisions; it does not measure response. |
| 10 | Budget sensitivity | Funded count and net-value scenario under alternative caps. | Helps compare policy settings, not authorize expenditure. |
| 11 | One funded client's value-cost bridge | Gross scenario value, assumed action cost, and net value. | Illustrates arithmetic for one row; not a representative client. |
| 12 | Client decision funnel | Counts passing proposal, positive-net, and budget gates. | Counts are policy stages, not customer outcomes. |
| 13 | Funded share by churn x CLV tier | Funding percentages plus funded/total counts by grid cell. | Rates depend on the shared budget and current costs. |
| 14 | Relative uplift vs absolute probability reduction | Shows `p * u` at different baseline probabilities. | Curves visualize assumptions, not measured uplift. |
| 15 | Positive-net candidate value vs cost | Separates funded from budget-deferred eligible candidates. | Positive net does not guarantee affordability. |

### Visual reading order

1. Use Charts 1–2 to understand who sits in each risk/value segment.
2. Use Chart 3 to see the sequence of rule proposal and guardrail status.
3. Use Charts 4–5 to inspect scenario economics, not observed outcomes.
4. Use Charts 6–8 to check persona routing and the local F&O evidence.
5. Use Charts 9–10 to test how fragile the decision list is to assumptions.
6. Use Chart 11 to manually audit one funded record from benefit through cost to net.
7. Use Charts 12-15 to trace the gates, compare tier funding shares, learn the uplift equation, and inspect affordable candidates.

Every chart has labeled axes, units, legends where needed, and a Markdown interpretation immediately after the code that creates it.

---

## 12. One client worked from first principles

The formulas become easier to understand when we follow one fictional client all the way through the pipeline. These values are chosen for teaching; they are not an additional row from the production-like synthetic cohort.

### 12.1 Begin with the prediction

Suppose the calibrated churn classifier assigns a client `p = 0.30`. Read this as: among comparable examples under the model's calibration conditions, an estimated 30 out of 100 would meet the project's defined forward inactivity label. It does **not** mean this named client has a 30% certainty of closing an account, nor does it tell us what a retention call will do.

The policy uses fixed bands:

| Example score | Tier | Why |
| :---: | :--- | :--- |
| `0.159` | Low | It is below the moderate cutoff `0.16`. |
| `0.160` | Moderate | The boundary is inclusive. |
| `0.219` | Moderate | It has not reached `0.22`. |
| `0.220` | High | The high boundary is inclusive and takes precedence. |

A threshold turns a continuous number into a category so a rule can be read and acted on. Information is lost at the boundary: `0.219` and `0.220` receive different labels despite nearly identical scores. That is why the raw probability stays in the output alongside the tier. The tier is an operational convenience, not new model evidence.

### 12.2 Add business value without confusing it with risk

Assume the client's discounted 12-month brokerage CLV scenario is `V = INR 120`. Churn probability and CLV answer different questions:

- `p = 0.30`: how likely is the modeled inactivity label?
- `V = INR 120`: what is the estimated brokerage value under Day 5's run-rate and discounting assumptions?

A client can have high probability and low value, low probability and high value, or any combination. Combining the two only happens when the policy explicitly computes an expected-value expression. Keeping both columns separate helps an RM understand whether a rule reacted to risk, value, or both.

### 12.3 Convert relative uplift into a probability scenario

Suppose an action has an assumed relative retention uplift `u = 0.20`. The scenario says that the action reduces the baseline churn probability by 20% *of that baseline*:

```text
absolute probability reduction = p * u
                               = 0.30 * 0.20
                               = 0.06

scenario probability after action = p - (p * u)
                                  = 0.30 - 0.06
                                  = 0.24
```

So the assumed decrease is six percentage points, from 30% to 24%. It is **not** a decrease from 30% to 10%. This distinction between a relative percentage and a percentage-point change is important whenever a business estimate is translated into probability arithmetic.

### 12.4 Translate the scenario probability change into rupees

Under the policy's simplified expected-value model:

```text
gross expected retained brokerage = p * u * V
                                   = 0.30 * 0.20 * INR 120
                                   = INR 7.20
```

Why multiply? `p * u` is the assumed probability reduction; `V` is the brokerage value associated with the modeled client value horizon. The result is an expected amount across repeated comparable scenarios under the assumptions. It is not a prediction that this one client will produce exactly INR 7.20 more brokerage.

Suppose a portfolio review has assumed contact cost `C = INR 2.00`:

```text
expected net value = gross expected retained brokerage - action cost
                   = INR 7.20 - INR 2.00
                   = INR 5.20

net value per rupee of cost = INR 5.20 / INR 2.00
                            = 2.60
```

This policy's `expected_roi` field is the last ratio: scenario net value divided by estimated action cost. In this notebook, `expected_roi = expected_net_value_inr / estimated_action_cost_inr`; it is a scenario ratio, not measured campaign performance. A value of `2.60` means the scenario net amount is INR 2.60 for each modeled rupee of action cost. It does not mean a realized 260% campaign return.

### 12.5 Decide whether the action is eligible

The client passes the economic screen because `INR 5.20 > 0`. If gross value had been `INR 1.80` against a `INR 2.00` cost, the net would be `-INR 0.20`; the policy would mark it `non_positive_net_value` and would not let it compete for the campaign budget.

This is a *screen under assumptions*. If the uplift assumption changes, the same client can cross the zero-net boundary. The notebook therefore varies the uplift assumptions and shows how the candidate set changes. That sensitivity analysis helps reveal dependency on the assumption; it does not make the assumption more empirically true.

### 12.6 Apply the shared budget

Assume the portfolio has a `INR 500` scenario cap and this client is ranked among the next candidates. The allocator accepts the action only if its whole `INR 2` cost fits in the remaining balance. If only `INR 1.50` remains, it defers the client even though the action had positive scenario value. The policy does not partially fund a call or split one client's offer into fractional units.

The status therefore answers a narrower question than the proposed action:

- `funded`: the rule matched, the modeled net was positive, and the action fit in the simulated budget;
- `budget_deferred`: the rule matched and net was positive, but the remaining simulated cap could not cover the whole cost;
- `non_positive_net_value`: the proposal failed its scenario value screen;
- `monitor`: no outreach rule matched.

Funded describes a row selected by this local simulation. It must not be communicated as a real customer contact, approved offer, accounting entry, or completed campaign.

### 12.7 Why the expected-value equation is only a first model

A more complete decision model might include treatment response, action costs, margin impact, service capacity, customer preferences, legal constraints, and uncertainty in the estimated effects. Day 8 deliberately uses a simple equation so each assumption is visible and the flow is teachable. The equation is useful as a *policy prototype* because it exposes the quantities required for a stronger model; it is not evidence that the intervention works.

The conceptual quantity we would like to know is the treatment effect for a client: the difference between that client's outcome if offered an action and the same client's outcome if not offered. In ordinary data, only one of those outcomes is observed. The missing alternate outcome is called the counterfactual. Random assignment can estimate an average effect across groups; it does not reveal both individual outcomes for the same person. This is why an observed churn classifier and a policy uplift number must remain distinct.

## 13. How to read the four new notebook views

The notebook adds four charts after the first sensitivity views. Each one answers a question that a single portfolio total cannot answer.

| New view | Question it answers | Reading guide | What not to infer |
| :--- | :--- | :--- | :--- |
| Client decision funnel | How many rows remain after proposal, positive-net, and funding gates? | Read the decreasing counts from all clients through funded candidates. | A decline at a gate is not a measured treatment failure. |
| Funded share by churn x CLV tier | What fraction of each tier cell made it into the budget? | Each cell shows funded percentage and funded/total count; color is the rate. | A low rate does not mean a persona or tier has a low causal response. |
| Relative uplift vs absolute change | How does `p * u` vary with baseline risk? | Each line is an assumption; a 30% baseline and 20% relative uplift gives six percentage points. | The curve is not trained or estimated from campaign results. |
| Positive-net candidate value vs cost | Which positive candidates were selected or deferred? | Funded points are distinguished from positive-net budget deferrals. | A point above break-even does not guarantee that the policy can afford it. |

### Reading the funnel chart carefully

The first stage is all scored clients, including people who receive the default monitor action. The second counts only rows with a non-monitor proposal. The third counts funded plus budget-deferred rows, because both categories passed the positive-net gate. The fourth counts only clients accepted by the allocation loop. This makes the rule, economics, and budget stages explicit. It also helps catch a logic bug: later stages should not have more clients than their upstream stage.

### Reading the funded-share heatmap carefully

The notebook displays the rate and its numerator/denominator together. For example, a cell label such as `4.0%` on the first line and `2 / 50` on the second means two of the 50 clients in that risk/value cell were funded. The rates are affected by the global campaign cap and the within-cell cost mix. The same tier cell could have a different funding rate under a different budget or action cost scenario.

### Reading the uplift teaching curve carefully

The x-axis is the starting probability; the y-axis is the absolute reduction. Since the assumed reduction is `p * u`, all curves begin at `(0, 0)` and rise linearly. At a fixed baseline, a larger relative uplift gives a larger assumed probability change. This visualization is intentionally mathematical rather than empirical: it teaches how the configured parameter is interpreted.

### Reading the value-versus-cost candidate view carefully

The chart filters out monitor rows and non-positive net proposals. Its vertical value is **net** value after estimated action cost. Points can still remain unfunded because the budget is a shared constraint. The greedy allocator ranks on expected net per unit cost, then net value, then client ID as a stable tie-break. A scatter plot is useful for spotting clusters and outliers, but the exact chosen set should always be reconciled with the exported `budget_rank` and final status columns.

### Visual design and reproducibility

Every chart now follows the notebook convention: a numbered code cell creates a plot; the following Markdown cell explains its axes, interpretation, and limitation. All amounts are labeled in INR, probability axes are formatted as percentages where the chart is about probability, and the same category order is used for tier grids. Re-execution from the top uses saved upstream tables and the same policy workflow rather than a hand-maintained plot-only result.

## 14. Measured results and Day 8 verification

The build ran against 15,000 joined client score/explanation rows. The exact current results are stored in `models/artifacts/day08_nba_report.json`; the table below describes the workflow gate rather than implying the assumed value is realized.

| Check | Current observed result | What it verifies |
| :--- | :--- | :--- |
| Joined client count | 15,000 | Day 6 and Day 7 inputs align. |
| Unique recommendations | 15,000 unique client IDs | Output grain remains one row per client. |
| Missing final actions | 0 | Every row receives a final recommendation string. |
| Funded spend | At most ₹500 for this run | Total cost of funded actions respects the cap. |
| Positive expected-net candidates | Recorded in report by status counts. | No non-positive scenario is funded. |
| Funded client count | Recorded in report. | Rows passing rule, positive-net, and budget checks. |
| Expected retained brokerage | Scenario amount for funded rows. | `p × assumed uplift × discounted CLV`; not realized savings. |
| Expected net value | Scenario amount after funded action costs. | Scenario retained value minus estimated costs. |
| Reasons | Non-empty rule and decision reasons. | The recommendation remains reviewable. |
| Budget edge case | A zero budget funds zero actions. | The allocator does not spend beyond the cap. |
| Zero CLV edge case | Zero-value rows remain Low CLV. | A tied zero quantile cannot elevate zero value. |

### Interpreting action counts correctly

The final status matters. A large count of `Portfolio Health Review` in `proposed_action` does not mean every one is funded. Some may be rejected for non-positive value; others may be deferred because the campaign cap has already been reached. Use `recommended_action` and `recommendation_status` for the final policy result.

### A note on expected-value totals

The total expected value of funded rows is computed under the uplift assumptions in the report. It is appropriate to call this **scenario expected net value**. It is not appropriate to call it “revenue saved,” “campaign ROI achieved,” or “retention impact” until a valid experiment measures the intervention effect and actual cost.

---

## 15. Reproduce the build

Run commands from the repository root in PowerShell after Days 2–7 have produced the warehouse, score table, and SHAP table.

```powershell
# Rebuild one recommendation per client and persist the row-level table and report.
.venv\Scripts\python.exe -m src.ml.nba_engine

# Execute the numbered notebook and save all rendered figures into the notebook.
$env:JUPYTER_PATH = (Resolve-Path .venv).Path + "\share\jupyter"
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks/07_nba_policy_and_roi.ipynb --output 07_nba_policy_and_roi.ipynb --output-dir notebooks --ExecutePreprocessor.kernel_name=finpulse-ml --ExecutePreprocessor.timeout=1800

# Inspect tier thresholds and the report's funded totals.
.venv\Scripts\python.exe -c "import json; d=json.load(open('models/artifacts/day08_nba_report.json',encoding='utf-8')); print(d['churn_thresholds']); print(d['clv_tier_thresholds_inr']); print(d['funded_client_count'],d['funded_campaign_cost_inr'],d['funded_expected_net_value_inr'])"

# Query the final action distribution directly from DuckDB.
.venv\Scripts\python.exe -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb',read_only=True); print(c.execute('SELECT recommended_action,recommendation_status,COUNT(*) clients FROM client_nba_recommendations GROUP BY 1,2 ORDER BY 2,3 DESC').fetchdf().to_string(index=False)); c.close()"
```

If the DuckDB tables are absent, run the Day 6 segmentation and Day 7 explainability modules first. `run_nba_workflow` raises clear errors for missing upstream tables/fields and invalid campaign budgets.

---

## 16. Assumptions, boundaries, and responsible use

- Churn probability is calibrated for the project's defined synthetic no-trade label, not verified account closure.
- Day 5 CLV is a discounted historical run-rate scenario, not a survival-model forecast.
- The 20%, 15%, and 10% relative uplift assumptions are unmeasured settings used for sensitivity analysis.
- Contact costs and estimated 15-day brokerage concessions are scenario costs, not accounting data.
- `expected_retained_brokerage_inr` is an expected-value calculation under those assumptions.
- `expected_net_value_inr` can be positive because of assumptions; it is not a guarantee of realized savings.
- A funded status is a policy simulation, not actual action approval, execution, or customer contact.
- Day 6 persona names summarize a synthetic mixture; customers can have ambiguous soft memberships.
- Local SHAP values explain the XGBoost raw margin before isotonic calibration; positive values are not causal levers.
- The budget allocator uses a deterministic greedy heuristic and does not claim a globally optimal knapsack solution.
- The action matrix is not a suitability determination, investment recommendation, or assessment of a client's financial needs.
- Real use would require validated uplift experiments, approved cost inputs, policy governance, consent and contact controls, monitoring, and human review.

### What would establish real uplift?

A simple randomized controlled campaign could randomly assign eligible, consented clients to a treatment offer or a comparable control group, then compare a predeclared outcome over a fixed horizon. The analysis would need enough sample size, correct randomization, outcome definitions, treatment compliance, and a cost ledger. If effects vary by client, heterogeneous treatment effect methods require more careful assumptions and validation. Day 8 prepares a transparent policy scenario; it does not perform that experiment.

---

## 17. Troubleshooting

| Symptom | Likely cause | What to check |
| :--- | :--- | :--- |
| Day 6 score table is missing | Segmentation workflow has not run. | Run `python -m src.ml.segment_clients`. |
| Day 7 explanation table is missing | TreeSHAP workflow has not run. | Run `python -m src.ml.explain_shap`. |
| Required F&O SHAP field is missing | Upstream feature contract changed. | Compare `DESCRIBE client_shap_explanations` with `FNO_SHAP_COLUMNS`. |
| Joined row count is smaller than score count | One or more clients lack SHAP output. | Inspect IDs in both tables; do not waive the join check. |
| No clients are funded | Net scenarios are non-positive or the budget is zero/too small. | Inspect proposed cost, assumed uplift, value, and status counts. |
| Budget spend is above the cap | Allocator or cost input regression. | The workflow raises an assertion; review candidate ordering and funded-cost sum. |
| Every nonzero client is classified high CLV | Positive-value quantiles may tie. | Inspect report cutoffs and the value distribution; zero-value rows remain Low by design. |
| Notebook output differs from the JSON report | Notebook was partially executed or stale. | Restart the kernel and execute all cells from the top. |

---

## 18. Spaced recall and interview practice

1. How is an NBA rule engine different from the Day 5 churn classifier?
2. Why can a high churn probability still lead to monitor/no action?
3. What is the difference between relative uplift and absolute probability reduction?
4. Why does `p × uplift × CLV` represent a scenario value rather than measured savings?
5. Why do we calculate action cost before budget allocation?
6. Why is local F&O SHAP evidence more specific than global importance for the F&O action?
7. Why are negative-net and budget-deferred statuses separate?
8. What does the `2.60` ROI ratio in the worked example mean?
9. Why does the greedy budget allocator not guarantee a globally optimal action set?
10. What does a zero campaign budget do?
11. Why does a zero CLV client remain in the Low value tier?
12. What experiment would help estimate whether a contact action causes retention?

<details>
<summary>Check your reasoning</summary>

1. The classifier estimates a label probability; the rules map available evidence and configured assumptions to a review action.
2. The account may have low CLV, no persona/SHAP match, non-positive expected net value, or an exhausted budget.
3. Relative uplift is a fraction of current predicted probability; absolute reduction is `p × relative uplift`.
4. Uplift is assumed rather than measured, and CLV itself is a run-rate scenario.
5. A positive rule proposal can cost more than its expected scenario benefit; budget should only be spent on positive-net candidates.
6. Local SHAP describes a particular client's tree score; global importance is an across-client average.
7. One has bad scenario economics, the other has positive scenario economics but cannot fit remaining funds.
8. Net scenario value is about 2.60 times the assumed action cost; it is not observed return.
9. It ranks candidates by net value per cost and accepts whole actions; different indivisible costs can make another combination yield a larger total.
10. No action is funded; positive-net proposals are marked budget-deferred.
11. CLV tiers are computed among positive values, and zero always starts Low.
12. A well-designed randomized treatment/control campaign with a defined outcome and cost measurement.

</details>

---

## 19. Day 9 handoff

Day 9 will expose saved client scores, explanations, personas, and NBA decisions through typed FastAPI responses. The response should include the proposed/final action, status, reason, estimated cost, expected net value, policy assumptions, and model-data provenance. It must distinguish a funded simulation from an executed customer contact and return a clear response when a client ID is unknown.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
