<div align="center">
<p><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# Day 5 · Probability Calibration and Brokerage CLV

<p>
  <img src="https://img.shields.io/badge/SPRINT-2%20%7C%20CHURN%20%26%20CLV-1D3557?style=for-the-badge" alt="Sprint 2 churn and CLV" />
  <img src="https://img.shields.io/badge/DAY-05-00B4D8?style=for-the-badge" alt="Day 5" />
  <img src="https://img.shields.io/badge/CALIBRATION-ISOTONIC-7C3AED?style=for-the-badge" alt="Isotonic probability calibration" />
  <img src="https://img.shields.io/badge/CLV-12%20MONTH%20DCF-0284C7?style=for-the-badge" alt="12 month discounted brokerage CLV" />
  <img src="https://img.shields.io/badge/BROKERAGE--AT--RISK-VERIFIED-16A34A?style=for-the-badge" alt="Brokerage at risk verified" />
</p>

### A beginner-first walkthrough from model scores to calibrated probability and discounted brokerage value
</div>

---

## Day 5 at a glance

| Roadmap objective | Implementation | Measured result |
| :--- | :--- | :--- |
| Calibration method | `CalibratedClassifierCV` with isotonic regression | Calibrator fit on validation cohort; base model frozen |
| Test probability quality | Brier score, log loss, reliability diagram | Raw Brier **0.2398**; calibrated Brier **0.1365** |
| Brier gate | Improve over raw and remain below 0.14 | **Passed**: 0.1365 is lower than 0.2398 and below 0.14 |
| CLV basis | Trailing 365-day synthetic brokerage, equal monthly run rate | 12 month cash-flow scenario |
| Discount assumption | 10% effective annual rate | Effective monthly rate **0.7974%** |
| Brokerage-at-risk | Calibrated 30-day no-trade probability × discounted 12-month CLV | **₹23,200.02** across 2,921 held-out clients |
| Highest-risk review capacity | Top 20% of held-out clients | 585 clients; **₹11,561.98** combined brokerage-at-risk |
| Financial sanity | Probabilities in [0,1]; risk no greater than client CLV | **Passed** |

> **Scope note:** the churn probability describes one forward 30-day no-trade outcome. CLV is a separate 12-month run-rate projection from trailing brokerage. Their multiplication is the requested planning proxy; the data does not contain twelve future brokerage outcomes or customer survival histories.

## Contents

1. [Purpose and business question](#1-purpose-and-business-question)
2. [First principles: scores and probabilities](#2-first-principles-scores-and-probabilities)
3. [Calibration math](#3-calibration-math)
4. [Chronological fitting plan](#4-chronological-fitting-plan)
5. [Brokerage CLV math](#5-brokerage-clv-math)
6. [Brokerage-at-risk intuition](#6-brokerage-at-risk-intuition)
7. [Code walkthrough](#7-code-walkthrough)
8. [Notebook visuals and interpretation](#8-notebook-visuals-and-interpretation)
9. [Measured verification](#9-measured-verification)
10. [Reproduce the run](#10-reproduce-the-run)
11. [Assumptions and limits](#11-assumptions-and-limits)
12. [Practice questions](#12-practice-questions)
13. [Day 6 handoff](#13-day-6-handoff)

---

## 1. Purpose and business question

Day 4 created a supervised binary churn classifier. The selected boosted model ranks client rows, but its raw `predict_proba` scores are affected by class-weighted training and are not necessarily trustworthy probabilities. Day 5 checks and adjusts those scores, then combines calibrated risk with an explicit value scenario.

The reusable workflow is [`src/ml/clv_engine.py`](../../../src/ml/clv_engine.py). The step-by-step notebook is [`04_probability_calibration_and_clv.ipynb`](../../../notebooks/04_probability_calibration_and_clv.ipynb). The script loads the Day 3 ABT, follows Day 4's chronological cohorts, fits the selected estimator, calibrates using validation, evaluates on test, and calculates per-client discounted brokerage CLV and risk.

### Business question

> Among newer held-out synthetic clients, how reliable are the churn scores as probabilities, and how much recent brokerage value is associated with each calibrated risk score under a documented 12-month cash-flow scenario?

The outputs are learning estimates. They do not prove that a relationship-manager contact prevents inactivity or recovers brokerage.

### Workflow diagram

```mermaid
flowchart LR
    A[Day 3 client ABT] --> B[Day 4 signup-date split]
    B --> C[Oldest train cohort]
    B --> D[Later validation cohort]
    B --> E[Newest held-out test cohort]
    C --> F[Fit selected XGBoost pipeline]
    F --> G[Raw validation scores]
    D --> H[Fit isotonic mapping]
    G --> H
    F --> I[Raw test probabilities]
    H --> J[Calibrated test probabilities]
    E --> I
    E --> J
    K[Trailing 365-day brokerage] --> L[Monthly run rate]
    L --> M[12 monthly cash flows]
    M --> N[Discount to present value]
    J --> O[Probability x discounted CLV]
    N --> O
    O --> P[Client Brokerage-at-Risk ranking]
```

---

## 2. First principles: scores and probabilities

### 2.1 What is a model score?

A classifier calculates a score from historical features. The score can rank one client above another without matching the real-world event frequency at that score. For example, if a model assigns 0.70 to 100 clients, it may still be that only 35 of them receive the positive outcome. The ordering might be useful, while the numerical probabilities are too high.

**Discrimination** asks whether positive cases tend to receive higher scores than negative cases. Average precision and ROC-AUC measure ranking behavior. **Calibration** asks whether probabilities agree with observed frequencies. These are different qualities: a model can rank well and be overconfident, or be calibrated around the base rate while having little ability to separate clients.

### 2.2 What is the positive event in this project?

The Day 2 target `is_churned_30d = 1` means the synthetic client has no qualifying execution in the generated 30-day period after the feature cutoff. It does not mean account closure or confirmed customer departure.

Consequently, the Day 5 probability means:

`P(no qualifying trade during the next 30 days | information in the Day 3 ABT)`

It is not a probability of being inactive for a whole year. The notebook and report keep this 30-day horizon visible.

### 2.3 Why Day 4 scores need calibration

Day 4 compared class-weighted models and SMOTENC models. Weighting changes the loss contribution from positive rows; resampling changes the training distribution. Both can produce scores that are useful for ranking but shifted from the natural cohort prevalence. Calibration learns a mapping from those held-out scores to empirical event frequencies.

Scikit-learn describes probability calibration with reliability diagrams and `CalibratedClassifierCV` in its [calibration user guide](https://scikit-learn.org/stable/modules/calibration.html). This build uses an isotonic mapping and wraps the already-fitted Day 5 base model with `FrozenEstimator` when that API is available.

---

## 3. Calibration math

### 3.1 Brier score

For `N` labeled clients, predicted probability `pᵢ`, and observed binary outcome `yᵢ`, the Brier score is mean squared probability error:

`Brier = (1/N) × Σᵢ (pᵢ - yᵢ)²`

Each `yᵢ` is either 0 or 1. If a client is positive (`y=1`) and receives probability 0.80, that client's squared error is `(0.80 - 1)² = 0.04`. If the model instead assigns 0.20, the error is `(0.20 - 1)² = 0.64`. A confident wrong estimate is much more costly.

The score ranges from 0 to 1, and smaller is better. A Brier score is a **proper scoring rule**, but it reflects more than calibration alone: it combines probability reliability, the model's ability to resolve different-risk groups, and outcome uncertainty. Therefore Day 5 also inspects the reliability curve and test prevalence. Scikit-learn documents this interpretation in its [probability calibration guide](https://scikit-learn.org/stable/modules/calibration.html).

### 3.2 Reliability diagram

The test predictions are divided into ten equal-count (quantile) bins. For each bin:

- Horizontal coordinate: average predicted probability in that bin.
- Vertical coordinate: actual share of positive labels in that bin.
- Ideal behavior: points lie near the 45-degree diagonal.

If points sit below the diagonal, probabilities tend to be too high in those bins. If points sit above it, probabilities tend to be too low. The chart summarizes groups; it does not prove every individual's probability is correct.

### 3.3 Isotonic regression intuition

Isotonic regression finds a non-decreasing step function that maps raw score `s` to calibrated probability `g(s)`. “Non-decreasing” means a larger raw score cannot map to a smaller calibrated probability. It does not assume a logistic curve or a particular S-shape.

The algorithm starts from observed score/outcome pairs. If neighboring score groups violate the required order, it pools adjacent groups until their average outcomes are monotone. This is the pool-adjacent-violators (PAV) idea. The result can have flat sections, so several different raw scores may map to the same probability. That creates ties and can slightly change ranking metrics such as average precision.

Isotonic calibration is flexible, but that flexibility can overfit a small calibration set. Here validation contains 1,505 clients and 251 positive labels; the final test contains 2,921 clients and remains unused while fitting the mapping.

### 3.4 The `CalibratedClassifierCV` fitting pattern

The workflow follows these steps:

1. Fit the selected XGBoost pipeline on the older training signup cohort.
2. Freeze the fitted base pipeline.
3. Give validation rows and labels to `CalibratedClassifierCV(method="isotonic")` so it learns only the mapping.
4. Predict raw and calibrated scores on the newest test cohort.

The frozen estimator prevents calibration from silently refitting the base model on validation. Older scikit-learn versions use the compatible `cv="prefit"` form when `FrozenEstimator` is unavailable.

---

## 4. Chronological fitting plan

Day 4 established these signup-date cohorts:

| Cohort | Signup boundary | Clients | Use on Day 5 |
| :--- | :--- | ---: | :--- |
| Train | Before 2025-07-07 | 10,574 | Fit base XGBoost and its preprocessing. |
| Validation | 2025-07-07 through 2025-11-29 | 1,505 | Fit the isotonic probability mapping. |
| Test | From 2025-11-30 | 2,921 | Evaluate raw/calibrated probabilities and brokerage-at-risk. |

The data has one feature cutoff and one forward label month, so these are chronological **signup cohorts**, not repeated calendar prediction months. This is not a true multi-month outcome-period backtest. The limitation carries forward from Day 4 and is included in the JSON report.

### Leakage checks

- The base estimator sees training rows only.
- The calibration mapping sees validation scores and labels only.
- The test cohort is not used to fit the estimator or calibrator.
- The `is_churned_30d` outcome is never an input to the estimator.
- Brokerage CLV uses the historical `brokerage_365d_inr` feature only.
- Per-client test outcomes are used for evaluation, not risk ranking.

---

## 5. Brokerage CLV math

### 5.1 What is CLV in this lab?

Customer lifetime value (CLV) is the present value of expected future contribution from a customer over a chosen horizon. This teaching version uses brokerage as the value stream, because the synthetic data records brokerage per execution. It does not subtract infrastructure, servicing, rebates, taxes, or acquisition costs, so it is **brokerage CLV**, not profit CLV.

### 5.2 Convert the historical year to a monthly run rate

For client `i`, let `Bᵢ,365` be recorded brokerage in the trailing 365-day window. The simple monthly run rate is:

`Cᵢ = Bᵢ,365 / 12`

The scenario repeats this amount at the end of months 1 through 12. The undiscounted sum is:

`Nominal12Mᵢ = Σ[t=1..12] Cᵢ = Bᵢ,365`

This equality is a useful sanity check: before discounting, a flat run-rate projection sums back to the trailing-year amount.

### 5.3 Discount each future month

The project assumes a **10% effective annual discount rate** for demonstration. The corresponding effective monthly rate is:

`rₘ = (1 + rₐ)^(1/12) - 1`

At `rₐ = 0.10`, `rₘ ≈ 0.007974`, or **0.7974% per month**. Month `t` cash flow is discounted by `(1 + rₘ)^t`. Therefore:

`CLVᵢ,12M = Σ[t=1..12] Cᵢ / (1 + rₘ)^t`

With a constant monthly run rate this is an annuity present value. A larger discount rate lowers present value, which the notebook checks with 0%, 10%, and 20% scenarios.

### 5.4 Worked currency example

Suppose trailing brokerage is ₹1,200:

1. Monthly run rate: `₹1,200 / 12 = ₹100`.
2. Nominal 12-month total: `12 × ₹100 = ₹1,200`.
3. Discount months 1–12 using monthly rate `0.7974%`.
4. Present value is approximately `₹1,138` under the 10% annual effective assumption.

This is an example of the formula, not a claim that a client will generate exactly ₹100 each future month.

### 5.5 What zero brokerage means

If trailing brokerage is zero, the simple historical run-rate scenario returns zero monthly brokerage, zero nominal 12-month brokerage, and zero discounted CLV. It does not mean the customer has no future potential; it means this specific historical run-rate method has no recorded brokerage from which to project.

---

## 6. Brokerage-at-risk intuition

Let `qᵢ` be calibrated probability of the synthetic no-trade event over the next 30 days, and `CLVᵢ,12M` be the conditional discounted brokerage scenario. Then:

`BrokerageAtRiskᵢ = qᵢ × CLVᵢ,12M`

For `q = 0.25` and CLV `₹1,000`, expected brokerage-at-risk is `₹250`. It is an expected value, not a guaranteed loss. Because `0 ≤ q ≤ 1` and `CLV ≥ 0`, we should always have:

`0 ≤ BrokerageAtRiskᵢ ≤ CLVᵢ,12M`

This also explains why ranking by churn probability alone differs from ranking by brokerage-at-risk. A high-risk client with ₹0 historical brokerage has ₹0 under this CLV scenario. Another client with moderate risk and higher CLV may have a larger expected amount at risk.

### Horizon mismatch and interpretation

The probability describes a 30-day inactivity label, while CLV summarizes 12 months of hypothetical brokerage if the client continues the historical run rate. The multiplication assumes that the 30-day signal is relevant to the whole 12-month value scenario. It does not model whether the client returns in month two, the time of churn, changing trading patterns, or an intervention's success.

For a production financial forecast, I would need repeated monthly observations, a survival/retention model, a brokerage contribution model, an approved discount rate, and validation on later periods. This simple formula is a transparent learning bridge from classification probabilities to expected value.

---

## 7. Code walkthrough: `src/ml/clv_engine.py`

The script is organized as small functions so each part has one job and can be read independently.

### 7.1 Project paths and configuration

The module imports shared paths and column names from `src.config` rather than scattering machine-specific paths through the code. Constants name the selected Day 4 estimator, target column, annual discount rate, forecast horizon, and desired review fraction. This makes the assumptions visible near the top of the file and lets a beginner change a scenario without hunting through the calculations.

### 7.2 Load the analytical base table and cohort split

`load_modeling_data` reads the Day 3 analytical base table (ABT), which has one row per client, plus the Day 4 cohort assignment. It checks the expected files and columns and joins by `client_id`. A join key is the field used to associate records that refer to the same entity; joining by row position would be unsafe because independent tables can be sorted differently.

The loader keeps the churn outcome available for evaluation but removes identifiers, dates, and the outcome from the predictor matrix. This distinction is essential: labels are needed to score the held-out predictions, but the model must not use the answer as an input.

### 7.3 Fit the base model and calibrator

`fit_calibrated_model` reproduces the chosen Day 4 XGBoost pipeline using training clients. The pipeline includes the preprocessing learned on that cohort. It then freezes the fitted base estimator and fits the isotonic calibration layer using validation clients. The module intentionally evaluates the newest test clients only after both fitting steps have finished.

The calibrated model is persisted as a joblib artifact for local reproduction. It is a generated binary file, so it is ignored by Git; the source code and JSON metrics report are the reviewable record of how it was produced.

### 7.4 Score the held-out clients

`predict_test_cohort` calculates raw base-model probabilities and calibrated probabilities for the same test rows. A probability is clipped only where needed for numerically safe logarithms; the exported calibrated probability itself is validated to lie between zero and one.

The comparison table records Brier score, log loss, average precision, precision and recall within the highest-risk 20%, and lift. Brier and log loss assess probability quality; average precision, precision, recall, and lift assess ranking and operational capacity. They answer related but distinct questions.

### 7.5 Convert brokerage history into a discounted value scenario

`calculate_discounted_brokerage_clv` starts with `brokerage_365d_inr`, divides by twelve to create an equal monthly scenario, converts the annual effective rate to its monthly equivalent, and discounts the twelve end-of-month cash flows. It returns auditable intermediate columns such as historical brokerage, monthly run rate, and discounted 12-month CLV instead of hiding the math in a single opaque number.

This is deliberately a run-rate scenario. It does not forecast trading volume with another model, and it does not label brokerage as net revenue or profit. Every output amount is in nominal Indian rupees under the report's declared rate assumption.

### 7.6 Calculate and rank brokerage-at-risk

`score_brokerage_at_risk` multiplies calibrated churn probability by discounted CLV for each held-out client, then sorts descending by expected amount. The report's top-20% cohort means the highest 20% of **clients** by this combined score, rounded up to a whole client. It is a review-capacity illustration, not a claim that those accounts will churn or that a specific intervention will save the displayed amount.

### 7.7 Verify and write outputs

`verify_financial_outputs` checks probability bounds, nonnegative CLV, risk bounds, and the requested Brier gates. The workflow writes:

| Output | Purpose |
| :--- | :--- |
| `models/artifacts/day05_clv_report.json` | Cohort sizes, assumptions, test metrics, gates, and aggregate value checks. |
| `models/artifacts/day05_test_brokerage_at_risk.csv` | Test clients sorted by brokerage-at-risk for inspection. |
| `models/artifacts/day05_calibrated_churn_model.joblib` | Local fitted model and calibration object; reproducible from source. |

The client-level CSV and model binary are generated artifacts. The CSV is excluded from commits because it is a row-level synthetic client scoring export; the aggregate report is versioned for reproducibility.

---

## 8. Notebook visuals and interpretation

Open [`notebooks/04_probability_calibration_and_clv.ipynb`](../../../notebooks/04_probability_calibration_and_clv.ipynb) and run it from the repository root. The notebook uses numbered cells and inline explanations to match the earlier project notebooks.

1. **Reliability diagram:** compares average predicted probability with the observed positive fraction. A diagonal reference is perfect group calibration. The chart uses test labels only for evaluation after the mapping is fitted.
2. **Probability distributions:** overlays raw and calibrated test scores. Isotonic steps can compress ranges and create ties; this is expected from a non-parametric monotone mapping.
3. **Monthly cash-flow chart:** shows how equal projected monthly brokerage is reduced by discounting. Later cash flows have smaller present values.
4. **Top brokerage-at-risk bar chart:** ranks the accounts by the combined probability-and-value score. It is designed to explain why a high-risk, low-value row can rank below a moderate-risk, higher-value row.
5. **CLV and risk distributions:** reveal skew and concentration. A few high historical brokerage clients can drive a long right tail.
6. **Discount-rate sensitivity:** compares 0%, 10%, and 20% effective annual assumptions. The ranking may remain similar while each present value decreases as the rate rises.

Charts are diagnostic summaries, not proof of individual-level certainty. With synthetic data, patterns reflect the generator's rules and are teaching examples rather than estimates of a real brokerage population.

---

## 9. Measured verification

The workflow was run with the project's Python environment and the current generated dataset. The saved report records the exact versions and figures.

| Check | Result | Interpretation |
| :--- | ---: | :--- |
| Raw test Brier | 0.2398 | The class-weighted raw scores were poorly aligned as probabilities. |
| Isotonic test Brier | **0.1365** | Improved over raw and passed the requested `< 0.14` threshold. |
| Development-prevalence reference Brier | 0.1369 | Calibrated score is also slightly better than the constant development-rate baseline. |
| Raw → calibrated log loss | 0.6725 → 0.4433 | Average probabilistic penalty decreased. |
| Raw → calibrated average precision | 0.2049 → 0.1972 | Ranking metric moved slightly down as calibration introduced ties. |
| Raw → calibrated lift at top 20% | 1.2431 → 1.3162 | The calibrated ordering's highest-value review fifth had modestly higher observed lift. |
| Held-out clients | 2,921 | Newest signup cohort under Day 4's split definition. |
| Positive-CLV clients | 2,887 | Remaining rows have zero historical brokerage run rate under this scenario. |
| Test discounted CLV total | ₹127,899.37 | Sum of the per-client 12-month present-value scenarios. |
| Test brokerage-at-risk total | ₹23,200.02 | Sum of calibrated probability times discounted CLV. |
| Highest-risk review fifth | 585 clients; ₹11,561.98 | Combined brokerage-at-risk for the selected capacity group. |
| Financial bounds | Passed | All probabilities are valid, CLV is nonnegative, and risk does not exceed CLV. |

Do not describe every metric as improved: calibration substantially improved probability scores, but average precision decreased slightly. The notebook exposes both outcomes so the trade-off is visible.

---

## 10. Reproduce the run

From the repository root in PowerShell:

```powershell
.venv\Scripts\python.exe -m src.ml.clv_engine
```

The notebook can be run in Jupyter after the project kernel is installed. Review the aggregate output with:

```powershell
.venv\Scripts\python.exe -c "import json; from pathlib import Path; p=Path('models/artifacts/day05_clv_report.json'); print(json.dumps(json.loads(p.read_text(encoding='utf-8')), indent=2))"
```

To inspect the ranked synthetic test clients in Python:

```python
import pandas as pd

ranked_clients = pd.read_csv(
    "models/artifacts/day05_test_brokerage_at_risk.csv"
)
print(ranked_clients.head(20).to_string(index=False))
```

The workflow expects Day 2 generated records and the Day 3 ABT/Day 4 cohort artifacts to exist. It is not a standalone script over an empty checkout.

---

## 11. Assumptions and limits

- Synthetic records only; no real client account data is included.
- The churn target is 30-day no-trade behavior, not account closure.
- Signup-date cohorts are an account-age proxy because this dataset has one feature snapshot and one outcome month.
- Isotonic calibration is learned on a single validation cohort. Repeated time periods are needed to establish stability.
- Brokerage CLV assumes the trailing-year run rate continues evenly for twelve end-of-month periods.
- The 10% annual effective rate is illustrative and needs business/finance approval before any operational or financial use.
- Brokerage is not contribution margin, net revenue, or profit.
- Brokerage-at-risk uses a 30-day event probability against a 12-month CLV scenario and does not estimate churn timing, return behavior, or intervention impact.
- Synthetic data makes the workflow reproducible, but its calibration quality is not evidence of real-world performance.

---

## 12. Practice questions

1. Why can a model rank clients well while assigning probabilities that are too high?
2. If 100 clients each receive predicted churn probability 0.20, what aggregate number of positive outcomes would be expected if calibration holds?
3. Why must the calibrator be fitted on validation rather than the held-out test cohort?
4. If the effective annual discount rate rises, what happens to the present value of the same monthly cash flows, and why?
5. Two clients have the same CLV but probabilities 0.10 and 0.40. Compare their brokerage-at-risk.
6. Why is trailing brokerage divided by twelve an assumption rather than a forecast learned from future evidence?
7. Which additional data would let the team align 30-day risk with a full 12-month survival-based value estimate?

<details>
<summary>Check your reasoning</summary>

1. Ranking measures order; probability calibration measures agreement with observed frequencies.
2. About 20 positive outcomes in aggregate, not necessarily exactly 20 in a small sample.
3. Fitting on test would leak test labels into the procedure and make the reported score optimistic.
4. Present value falls because future cash flows are divided by larger discount factors.
5. Risk is 10% versus 40% of that CLV; the second is four times as large.
6. The future months are not observed in this single snapshot. Repeating the historical run rate is a transparent scenario assumption.
7. Repeated monthly snapshots, outcomes, trade/brokerage histories, and intervention records would support survival and causal evaluation.

</details>

---

## 13. Day 6 handoff

Day 6 can build probabilistic trader personas from the same SQL feature table. Persona membership should be treated as a soft description of behavior, not a churn label. The Day 5 calibrated probability and brokerage-at-risk can later be combined with a persona profile for a human-reviewed action policy. Keep identifiers and target labels out of clustering inputs, standardize suitable numeric features, inspect cluster stability and profiles, and explain why each segment is useful before proposing interventions.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>

