<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# Day 6 · Behavioral Persona Segmentation

<p>
  <img src="https://img.shields.io/badge/SPRINT-2%20%7C%20PERSONAS-1D3557?style=for-the-badge" alt="Sprint 2 personas" />
  <img src="https://img.shields.io/badge/DAY-06-00B4D8?style=for-the-badge" alt="Day 6" />
  <img src="https://img.shields.io/badge/TRANSFORM-RobustScaler%20%2B%20PCA-7C3AED?style=for-the-badge" alt="Robust scaling and PCA" />
  <img src="https://img.shields.io/badge/SEGMENTATION-Gaussian%20Mixture-2563EB?style=for-the-badge" alt="Gaussian mixture segmentation" />
  <img src="https://img.shields.io/badge/CLIENTS-15K%20SCORED-16A34A?style=for-the-badge" alt="Fifteen thousand client rows" />
</p>

### A from-scratch walkthrough of scaling, PCA, Gaussian mixtures, model selection, and behavioral profiles
</div>

---

## Day 6 at a glance

| Roadmap task | Implementation | Observed result |
| :--- | :--- | :--- |
| Behavioral feature set | 30 numeric historical ABT measures plus 2 engineered domain measures (32 clustering inputs total) | Client demographics, IDs, labels, and Day 5 scores are excluded from clustering. |
| Skew and scale handling | `log1p` for nonnegative long tails, signed `log1p` for signed measures, then `RobustScaler` | Transformation and model objects are saved together. |
| Dimensionality reduction | Five-component PCA | **89.2%** of robust-scaled input variance retained in this run. |
| Persona model | Full-covariance Gaussian Mixture Model with four components | Four components converge; every client receives four membership probabilities. |
| Model diagnostics | Compare `k=2..8` using BIC, AIC, and a fixed 2,500-row silhouette sample | Four-component silhouette **0.4101**, above 0.35. BIC is lowest at `k=8`, so the requested four is not the BIC minimum. |
| Group profile | F&O share, SIP AUM and holder share, execution frequency, inactivity, value, and observed label rate | Four readable working personas are produced from the measured profiles. |
| Persisted output | DuckDB `client_scores`, model pipeline, JSON diagnostics, profile CSV, client score CSV | **15,000 unique clients**, no missing persona, membership probabilities sum to 1. |

> **Interpretation:** four components are retained because the roadmap requests four actionable personas and the four-component silhouette exceeds its reference. BIC continues to improve through the largest tested model (`k=8`), so it does not support claiming that four is the statistical optimum. The persona names are summaries of synthetic group profiles, not validated labels for real brokerage customers.

<div style="border-left: 5px solid #7C3AED; background: #F5F3FF; padding: 14px 18px; margin: 18px 0;">
<strong>SPACED RECALL — Before Explainability &amp; APIs</strong><br />
Can you explain why PR-AUC is more informative than accuracy for an imbalanced churn label? Can you trace how SQL <code>LAG</code> compares one execution with a client's previous execution? Day 6 adds an unsupervised question: how do behavior groups differ when no answer label is given to the clustering algorithm?
</div>

<div style="border-left: 5px solid #1D4ED8; background: #EFF6FF; padding: 14px 18px; margin: 18px 0;">
<strong>PROJECT — Sprint 2: Predictive ML &amp; Brokerage Value</strong><br />
Day 4 benchmarked Logistic Regression, LightGBM, and XGBoost on signup-date cohorts; its roadmap ranking targets were not met. Day 5 met the Brier target after isotonic calibration. Day 6 persisted four soft persona memberships for all 15,000 clients and passed the sampled silhouette reference. BIC preferred a larger tested component count, which remains documented as an open model-selection decision.
</div>

## Contents

1. [Purpose and end-to-end flow](#1-purpose-and-end-to-end-flow)
2. [What segmentation is and is not](#2-what-segmentation-is-and-is-not)
3. [Feature design and domain measures](#3-feature-design-and-domain-measures)
4. [Scaling and skew transformations](#4-scaling-and-skew-transformations)
5. [PCA from first principles](#5-pca-from-first-principles)
6. [Gaussian Mixture Models from first principles](#6-gaussian-mixture-models-from-first-principles)
7. [Choosing component count: BIC, AIC, and silhouette](#7-choosing-component-count-bic-aic-and-silhouette)
8. [Naming and profiling the four groups](#8-naming-and-profiling-the-four-groups)
9. [Code walkthrough](#9-code-walkthrough)
10. [DuckDB output contract](#10-duckdb-output-contract)
11. [Measured verification and limitations](#11-measured-verification-and-limitations)
12. [Run commands and reproduce](#12-run-commands-and-reproduce)
13. [Practice recall and Day 7 handoff](#13-practice-recall-and-day-7-handoff)

---

## 1. Purpose and end-to-end flow

Day 4 trained a supervised binary classifier for the next-30-day no-trade label. Day 5 calibrated that classifier and paired its probabilities with a documented brokerage value scenario. Day 6 asks a different question: **what kinds of observed trading and investment behavior appear in the client population?**

The implementation is [`src/ml/segment_clients.py`](../../../src/ml/segment_clients.py). The numbered learning notebook is [`notebooks/05_gmm_personas.ipynb`](../../../notebooks/05_gmm_personas.ipynb). The reusable workflow reads the Day 3 analytical base table (ABT), derives two additional domain features, transforms the behavior matrix, fits PCA and candidate mixtures, profiles four groups, attaches Day 5 scores, and materializes the result in DuckDB.

```mermaid
flowchart LR
    A[Day 3 client_features_abt] --> B[Historical behavior feature selection]
    C[Trades through T0] --> D[F&O share over matching 365-day window]
    E[Holdings at T0] --> F[Mutual Fund SIP current value]
    B --> G[32 numeric behavior fields]
    D --> G
    F --> G
    G --> H[log1p / signed log1p]
    H --> I[RobustScaler]
    I --> J[5-component PCA]
    J --> K[Compare GMM k=2 through 8]
    K --> L[Four-component requested model]
    L --> M[Hard persona + four soft memberships]
    N[Day 5 calibrated model + CLV logic] --> O[Probability and brokerage-at-risk]
    M --> P[DuckDB client_scores]
    O --> P
    P --> Q[Post-fit persona profiles]
```

The segmentation fit does **not** use `is_churned_30d`, calibrated churn probability, CLV, brokerage-at-risk, client ID, or signup date. The churn label is joined into a profile only after clusters are assigned so we can describe their observed label rates. This separation prevents the clustering algorithm from forming groups merely to reproduce the target.

---

## 2. What segmentation is and is not

### 2.1 Supervised versus unsupervised learning

In supervised learning, examples have an answer column. Day 4's classifier sees client features `x` with a known target `y` and learns to estimate `P(y=1 | x)`. The algorithm can be trained against a loss that rewards matching the target.

In unsupervised learning, there is no target to predict. The algorithm receives only feature rows and searches for structure, such as dense regions or repeated patterns. Here the GMM tries to explain the transformed client feature distribution as a mixture of four probability distributions. It does not know what an “F&O trader” or “SIP investor” means. Humans inspect the profile and choose an understandable label afterward.

### 2.2 Segmentation versus classification

The churn classifier answers: **how likely is this defined future event for this client, under the fitted model?** The persona model answers: **which groups of clients have similar measured behavior under these selected inputs?** A persona is not a churn prediction, a customer type permanently attached to a person, or a causal explanation for behavior.

The label names in the output are working summaries. The underlying GMM component numbers are arbitrary: one run can call a component 0 while another equally good run calls the same shape component 3. We attach names based on measured aggregate recency, F&O trade share, and trade frequency, not on the raw integer ID.

### 2.3 Why a broker might use personas

If used carefully, a persona helps organize analysis and propose different **human-reviewed** service conversations. For example, frequent derivatives clients and clients with long inactivity gaps may need different product education or service checks. The label can help an analyst summarize a portfolio, but it should not by itself decide eligibility, price, credit, margin, or a customer communication.

A segment only earns its name when the profile supports it. If all four groups had almost the same F&O share or SIP holding rate, it would be misleading to call one “F&O” or “SIP” based only on a small numerical difference. Day 6 reports the profiles so the name can be questioned, and explicitly records that SIP ownership is not the main separator in these outputs.

---

## 3. Feature design and domain measures

### 3.1 Unit of analysis

The modeling row is one `client_id`, not one holding or one trade. The ABT has one row per client, and both derived tables are grouped by client before joining. If a user had four holdings and five trades, joining raw holdings and trades together would produce twenty rows for that one client (`4 × 5`). Aggregating children to client grain first avoids that row multiplication and keeps one person's behavior from being counted repeatedly.

### 3.2 Selected inputs

The 32 clustering measures cover the following themes:

| Theme | Example inputs | What the measurements represent |
| :--- | :--- | :--- |
| Inactivity and recency | `inactive_30d_flag`, `inactive_60d_flag`, `inactive_90d_flag`, `days_since_last_trade`, `recency_quintile` | Recent absence of a qualifying execution and elapsed time since the latest historical trade. |
| Trading frequency and rhythm | `trade_count_365d`, `current_month_trade_count`, `previous_month_trade_count`, `avg_inter_trade_gap_days`, `max_inter_trade_gap_days`, `frequency_quintile` | Execution-row counts and gaps between recorded executions. |
| Trading value | `turnover_90d_inr`, `turnover_365d_inr`, `rolling_turnover_30d_inr`, `brokerage_365d_inr`, `monetary_quintile` | Synthetic gross traded value and brokerage from the specified lookbacks. |
| Derivatives activity and risk | `fno_trade_count_90d`, `fo_trade_share_365d`, `fno_loss_weeks_90d`, `fno_loss_to_deposit_pct_90d`, `margin_shortfall_count_90d` | F&O presence, losses, and synthetic margin-shortfall history. |
| Portfolio | `holdings_count`, `portfolio_invested_value_inr`, `portfolio_current_value_inr`, `portfolio_unrealized_pnl_pct`, `sip_aum_inr` | Current snapshot values for holdings, with SIP AUM separately identified. |
| Support | `open_ticket_count_90d`, `escalated_ticket_count_90d` | Historical support workload and escalation counts. |
| Recent direction | `mom_order_velocity_change_pct` | Percentage change in current versus previous month execution volume. |

Age, tenure, acquisition channel, city tier, income band, initial deposit, RM assignment flag, identifiers, and label are excluded. The goal is to find behavioral groups instead of groups that primarily reflect demographic or account setup columns. The four Day 5 risk/value outputs are added to the table after clustering, so they can later be compared with personas without influencing the persona boundaries.

### 3.3 F&O execution share

The source schema distinguishes `FNO_INDEX` and `FNO_STOCK` from equity segments. We count all historical executions and F&O executions over the same interval, ending at observation cutoff `T0 = 2026-10-31 23:59:59`:

`F&O share = F&O execution rows during trailing 365 days / all execution rows during trailing 365 days`

The result ranges from zero to one. A client with no recorded executions receives zero because the share is undefined without a denominator; it does **not** mean we observed a balanced non-F&O portfolio. A trade row is an execution in this synthetic schema, not necessarily a submitted parent order or a customer's decision. The metric is an execution share, not an investment-value share.

### 3.4 SIP AUM

The holdings table stores a one-date asset snapshot and uses the `Mutual_Fund_SIP` asset class for the simplified SIP holding records. We group rows by `client_id` and sum `current_value_inr` at the observation snapshot:

`SIP AUM_i = sum(current_value_inr for client i, asset_class = Mutual_Fund_SIP, snapshot_date = T0)`

This is the current value of the synthetic holdings marked with that asset class. It is not a SIP contribution schedule, a mutual fund transaction history, or a future investment commitment. It is retained in the profile so we can check whether it meaningfully distinguishes groups.

---

## 4. Scaling and skew transformations

### 4.1 Why scale matters

The clustering geometry treats each feature axis as a dimension. Without scaling, a feature measured in hundreds of thousands of rupees can dominate another feature measured as a count from zero to ten. The resulting cluster boundaries would mostly answer “which clients have larger numbers in the biggest unit?” rather than combine trading behaviors.

For feature values `x`, `RobustScaler` calculates:

`x_scaled = (x - median(x)) / IQR(x)`

where `IQR = Q_75 - Q_25`. The median centers a typical observation at zero, and the interquartile range expresses a typical spread. Compared with standard scaling `(x - mean) / standard_deviation`, isolated very large values have less impact on the center and scale. It does not make the feature distributions normal, and it does not delete legitimate high-value clients.

### 4.2 Log compression

Financial counts and monetary values often have right-skewed distributions. One client may trade a handful of times while a few clients produce hundreds of executions. Direct Euclidean distance between the raw values can make the extreme clients dominate.

For nonnegative fields the pipeline uses:

`x_log = log(1 + x)`

The `+1` allows zero values: `log(1) = 0`. At small values this is close to a linear transform; at large values the growth slows. For example, the gap from 1 to 10 becomes `log(11)-log(2)`, while the gap from 100,000 to 100,009 becomes very small in log space. The order of positive values is preserved, but distances are compressed.

### 4.3 Signed log compression

Order-velocity change and P&L can be negative or positive. Applying `log(1+x)` to a negative value is not defined for values less than or equal to -1. The signed version is:

`x_signed_log = sign(x) * log(1 + abs(x))`

Negative inputs remain negative, zero remains zero, and positive inputs remain positive. Large changes in either direction are compressed symmetrically. This is a scale treatment, not a statement that a 100% decline is equivalent to a 100% rise in business meaning.

### 4.4 What transformation cannot fix

Scaling and logs do not remove correlation, data errors, label drift, or poor feature choices. A robust scaling object is fitted on the full client population because Day 6 is descriptive segmentation of that current population. For a prospective deployment, the scaler and PCA would be frozen on a defined development cohort and used unchanged for later clients; refitting them changes the meaning of the persona geometry.

---

## 5. PCA from first principles

### 5.1 The intuition

Many behavior columns overlap. For instance, trade count, brokerage, and turnover may rise together. PCA replaces correlated axes with a smaller set of orthogonal axes called principal components. A component is a weighted sum of input columns, so it can represent a shared direction such as overall trading scale.

PCA does not know the target, does not assign personas, and does not guarantee that components correspond to clean business concepts. It finds directions of variance. A high variance direction might be caused by useful behavior, a skewed measure, or an artifact of the data generator. We inspect the retained variance and the resulting persona profiles.

### 5.2 The linear algebra view

After transforming and scaling the data, denote the matrix as `Z`, with `n` client rows and `d` feature columns. PCA centers each column, calculates the covariance matrix `C = Z^T Z / (n - 1)`, and finds eigenvectors `v_j` and eigenvalues `lambda_j` satisfying:

`C v_j = lambda_j v_j`

An eigenvector gives the direction of a component. Its eigenvalue gives the variance along that direction. The first five eigenvectors form a projection matrix `V_5`, and each client's reduced vector is:

`PC = Z V_5`

The explained-variance ratio for component `j` is `lambda_j / sum(lambda)`. The cumulative ratio for five components is their sum. This build retained approximately **89.2%** of scaled-input variance, so about **10.8%** was discarded to reduce the mixture model's working dimension.

### 5.3 Why reduce dimensions before GMM?

A full-covariance GMM in `d` dimensions estimates `d(d+1)/2` covariance values per component. At `d=32`, each component needs 528 covariance terms. At `d=5`, it needs 15. Reducing dimensions can make the mixture easier to fit, reduce redundant correlations, and lower the number of parameters. It also loses information, which is why the explained-variance chart is part of the notebook.

The five components are selected by the build plan, not by a proof that five is the uniquely correct dimension. Future work could compare reconstruction error, stability, and downstream usefulness for other dimensions.

---

## 6. Gaussian Mixture Models from first principles

### 6.1 A Gaussian curve in multiple dimensions

A one-dimensional Gaussian (normal distribution) is a bell curve described by a mean `mu` and variance `sigma^2`. In multiple dimensions, the mean becomes a vector and variance becomes a covariance matrix. The covariance matrix describes each axis's spread and how pairs of axes move together.

A GMM assumes the population can be approximated as a weighted sum of `K` Gaussian distributions:

`p(x) = sum(k=1..K) pi_k * Normal(x | mu_k, Sigma_k)`

The mixture weights `pi_k` are nonnegative and sum to one. They represent each Gaussian's share of the modeled population. `mu_k` is the component center, and `Sigma_k` describes its shape and orientation. A full covariance can represent tilted ellipses and correlated component dimensions rather than insisting all groups be round.

### 6.2 Soft membership by Bayes' rule

For a client vector `x_i`, the model calculates the posterior responsibility of component `k`:

`r_ik = pi_k * Normal(x_i | mu_k, Sigma_k) / sum(j=1..K)[pi_j * Normal(x_i | mu_j, Sigma_j)]`

Each responsibility lies from zero to one, and for one client the K responsibilities sum to one. If they are `[0.85, 0.10, 0.03, 0.02]`, the leading group is a fairly clear assignment. If they are `[0.28, 0.26, 0.24, 0.22]`, the client lies near overlapping groups. The output preserves all four probabilities and also records the maximum as a compact confidence indicator.

This confidence is **not** a churn probability. A GMM membership probability answers “how much does this fitted mixture assign the point to this component?” It is not a calibrated probability of churn, retention, or success.

### 6.3 How expectation-maximization fits the mixture

The model parameters are not known ahead of time, and we do not know which component generated each client. Scikit-learn fits the model using expectation-maximization (EM), which alternates two steps:

1. **Expectation step (E-step):** use the current component weights, means, and covariances to calculate each client's responsibilities `r_ik`.
2. **Maximization step (M-step):** update weights, means, and covariance matrices using those fractional memberships.

For example, the effective membership count for component `k` is `N_k = sum_i r_ik`. Its weight is `pi_k = N_k / n`, and its mean is the responsibility-weighted average `mu_k = sum_i(r_ik x_i) / N_k`. Covariance is likewise calculated around that weighted mean. The algorithm repeats until log likelihood stops improving enough or the maximum iteration count is reached.

EM finds a local optimum, not necessarily the best possible global solution. `n_init=3` tries three initial parameterizations and keeps the best likelihood. `random_state=42` makes the initializations repeatable. `reg_covar=1e-5` adds a small value to covariance diagonals to reduce numerical problems when a component is narrow or features are nearly dependent. `converged_` and `n_iter_` are recorded for every candidate.

### 6.4 Hard persona versus soft persona

For a compact table or chart, `cluster_id = argmax_k(r_ik)` chooses the most probable component. That is a **hard assignment**. It is convenient, but it hides uncertainty. Day 6 therefore stores both `cluster_id`/`persona_name` and the four `persona_probability_0` through `_3` columns. A future action policy can defer action or request human review when membership is ambiguous, instead of pretending every client fits one label perfectly.

---

## 7. Choosing component count: BIC, AIC, and silhouette

### 7.1 Why not always add more components?

Each added Gaussian gives the model another way to fit pockets in the data. With enough components, a model can split a broad group into many smaller shapes. That may describe density better but can produce personas too small, unstable, or hard to act on. Model selection weighs fit against complexity and should also consider whether a segment is useful and stable.

### 7.2 BIC derivation and interpretation

For maximized likelihood `L`, parameter count `p`, and sample size `n`:

`BIC = -2 * log(L) + p * log(n)`

The first term rewards a model that assigns higher likelihood to the observed data. The second term penalizes models with more free parameters. **Lower is preferred** among the candidates under the BIC approximation. AIC is `AIC = -2 * log(L) + 2p`; it also rewards likelihood but generally penalizes complexity less strongly than BIC for these sample sizes.

With `d=5` and full covariance, a component has 5 mean values and `5*6/2 = 15` unique covariance values. The mixture weights add `K-1` free values because the weights must sum to one. The total parameter count is:

`p = (K-1) + K * [d + d(d+1)/2] = (K-1) + 20K = 21K - 1`

So even a four-component model has 83 free mixture parameters. This helps explain why component count matters, even after PCA.

### 7.3 Silhouette from first principles

For client `i`, let `a(i)` be the average distance from `i` to other points assigned to its own group. Let `b(i)` be the smallest average distance from `i` to points in another group. The silhouette is:

`s(i) = [b(i) - a(i)] / max(a(i), b(i))`

It is near `+1` when a point is closer to its own group than the next-nearest group, near zero at a boundary, and can be negative when another group is closer. The overall score is the mean across sampled points. Higher values indicate better separation under the chosen distance and representation.

GMM is probabilistic and can describe overlapping ellipses, while silhouette evaluates hard labels with a distance metric. It is therefore one diagnostic, not a complete GMM goodness measure. Day 6 calculates it on a reproducible sample of 2,500 clients in the five PCA dimensions to keep it practical. Do not compare values from different metrics, different representations, or different sample rules as if they were identical tests.

### 7.4 What the measured diagnostics say

The four-component sampled silhouette is **0.4101**, above the screenshot's `0.35` reference. The model converged. But BIC is **135,968.95** at four components and decreases through the tested range to approximately **95,172.84** at eight. BIC's lowest tested value is at `k=8`, so the build does **not** claim a BIC elbow or minimum at four.

The observed profile summary is:

| Working persona | Clients | Mean days since trade | Mean trade rows / year | Mean F&O share | Mean SIP AUM | SIP holders | Observed churn rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low-Engagement / Dormant Clients | 8,472 | 121.2 | 3.89 | 21.9% | ₹25,972 | 34.2% | 15.08% |
| F&O-Oriented Traders | 2,618 | 24.1 | 5.15 | 62.7% | ₹25,453 | 33.2% | 20.17% |
| High-Frequency / Multi-Segment Traders | 1,963 | 32.2 | 5.17 | 61.8% | ₹26,001 | 35.7% | 16.56% |
| Balanced Retail Investors | 1,947 | 43.3 | 4.86 | 12.1% | ₹25,285 | 32.6% | 15.77% |

The SIP-holder share is relatively similar across the groups (about 33–36%), so SIP ownership is a useful profile column but is not a strong differentiator in these four assignments. The “Balanced Retail” name is intentionally broad. The two active groups also have similar average trade counts; their F&O mix and other profile columns should be reviewed alongside the names rather than relying on one number.

The four-group solution remains the chosen deliverable because the roadmap explicitly asks for four actionable personas, it exceeds the silhouette reference in this representation, and the resulting group profiles can be interpreted. The appropriate conclusion is “four is a useful fixed business taxonomy in this build, while BIC suggests evaluating more components,” not “all model-selection metrics prove four is optimal.”

---

## 8. Naming and profiling the four groups

The algorithm returns components, not English names. The code profiles the assigned groups after fitting, then applies deterministic profile-based naming:

1. The group with the largest mean `days_since_last_trade` is named **Low-Engagement / Dormant Clients**.
2. Among the remaining groups, the group with the largest same-window F&O execution share is named **F&O-Oriented Traders**.
3. Among the remaining groups, the group with the largest annual trade count is named **High-Frequency / Multi-Segment Traders**.
4. The remaining group is named **Balanced Retail Investors**.

This is a simple transparent naming rule. It can change when the data changes, and it is not a rule that the GMM itself learned. Profile numbers remain available for review. The output also records average and median values for every clustering feature, group size, group share, SIP-holder share, and observed 30-day churn rate.

### Group measures to examine

- **F&O trade share:** whether derivatives executions are a larger part of the historical mix.
- **SIP AUM and holder share:** both the average current SIP holding value and how many clients have a positive value. A mean alone can be driven by a small number of accounts.
- **Order frequency:** here, number of synthetic execution rows in the prior year. The source schema does not contain parent-order IDs.
- **Recency:** days since the latest historical trade, with larger values meaning less recent activity.
- **Churn rate:** the observed share of the generated forward 30-day no-trade label within that assigned group. This is a descriptive group statistic, not a causal property of the persona.

When one persona's SIP-holder share is similar to the population average, I should not present SIP behavior as the reason that group exists. The profile table allows the business label to remain modest and evidence-led.

---

## 9. Code walkthrough

The code file uses one function per responsibility and comments each stage in the same explain-as-I-build style as Day 2. Read the module from imports and constants downward, then follow this order.

### 9.1 Constants and feature lists

`PCA_COMPONENTS`, `PERSONA_COMPONENTS`, and `COMPONENT_COUNTS` make the roadmap design and comparison range visible. `CLUSTER_FEATURES` lists only numeric historical behavior and value fields plus the two engineered domain fields. The target and future Day 5 predictions do not occur in that list. `LOG_TRANSFORM_FEATURES` and `SIGNED_LOG_TRANSFORM_FEATURES` document how each long-tailed field is prepared.

### 9.2 `load_segmentation_frame`

This function first calls Day 4's `load_client_features`, reusing its checks that the ABT contains 38 features, one row per client, and no missing model predictors. It then opens DuckDB read-only and performs two grouped queries:

1. Count F&O executions and all execution rows from the same trailing year ending at T0.
2. Sum current holding value for the SIP asset class at the snapshot date.

The child queries return no more than one row per client. Left joins preserve clients who had no child record; those missing activity sums become zero. The ratio uses `numpy.divide` with an explicit zero-denominator output so no-trade clients get a defined zero share. Finally, the function checks feature presence, NULLs, and duplicate client IDs.

### 9.3 `prepare_clustering_matrix`

This function copies the selected columns, applies nonnegative and signed log transformations, fits `RobustScaler`, and fits a five-dimensional PCA. The scaler and PCA are returned along with transformed values so the exact same operations can be saved and applied to later clients. No label column is passed into these steps.

### 9.4 `evaluate_component_counts`

For each `k` from 2 through 8, the function fits a full-covariance `GaussianMixture`, calculates BIC and AIC for the same transformed matrix, predicts temporary hard labels for silhouette, and stores convergence information. Silhouette uses the same 2,500-row sample and random seed for each candidate. The candidate models are returned so the four-component fit does not need a different set of parameters.

### 9.5 `name_personas` and `build_persona_profiles`

The naming function uses measured component means to attach one distinct name per group. `build_persona_profiles` then reports feature means and median-prefixed columns. It calculates churn rate as the mean of the binary label multiplied by 100; it does not use the median binary label, which would only produce zero or one and would not be a rate. SIP-holder share is separately calculated from the fraction whose AUM is positive.

### 9.6 `run_segmentation_workflow`

This is the orchestrator. It obtains the PCA representation, evaluates candidates, retains `k=4`, predicts hard component IDs and `predict_proba` memberships, builds names and profiles, and attaches Day 5 probability/CLV/risk values. It tags each row as `train_in_sample`, `validation_in_sample`, or `test` so users can see the role of the churn score. For later interpretation, the label is present in the resulting table, but it was not used to fit the scaler, PCA, or mixture model.

The workflow validates one row per client, no missing persona names, probability bounds from the classifier, and GMM membership sums of one. It then saves a joblib dictionary with the feature names, log-transform lists, scaler, PCA, GMM, and persona-name mapping. Keeping the transforms beside the estimator prevents future scoring from using a different feature geometry.

### 9.7 Why Day 5 scoring is attached to all rows

Day 5's assessment was held out on the newest cohort. The Day 6 table is a full-population operational analysis table, so the saved Day 5 calibrated model is applied to all client rows to populate probability, CLV, and risk columns. This gives 15,000 rows but does **not** make all 15,000 scores out-of-sample. Training predictions are in-sample for the base estimator, and validation labels were used to fit the calibrator. Only test rows remain untouched and should be used for final performance reporting.

---

## 10. DuckDB output contract

The workflow creates or replaces `client_scores` in the local warehouse. It contains the Day 3 ABT columns plus engineered F&O share and SIP AUM, four cluster probabilities, cluster ID and persona name, score-cohort role, calibrated churn probability, discounted 12-month brokerage CLV, and brokerage-at-risk. The table grain stays one row per `client_id`.

| Artifact | Purpose | Version control |
| :--- | :--- | :--- |
| `data/warehouse/finpulse_broking.duckdb` table `client_scores` | Queryable scores and assignments for every client | Local generated warehouse is ignored. |
| `models/artifacts/day06_persona_pipeline.joblib` | Fitted robust scaler, PCA, four-component GMM, feature definitions, and names | Local generated model is ignored. |
| `models/artifacts/day06_persona_report.json` | Feature contract, variance ratios, component diagnostics, group profiles, gates, and versions | Aggregate report is versioned. |
| `models/artifacts/day06_persona_profiles.csv` | Compact group-level profile export | Generated CSV is ignored. |
| `models/artifacts/day06_client_scores.csv` | Client-level persona and risk score export | Generated CSV is ignored. |

The `client_scores` SQL table is the requested persistent deliverable. The two local CSV files support notebook inspection; the persisted DuckDB table is the one to query from subsequent project code.

---

## 11. Measured verification and limitations

The current synthetic warehouse contains 15,000 clients. The final Day 6 run records the exact metrics in `models/artifacts/day06_persona_report.json`.

| Check | Observed result | Interpretation |
| :--- | ---: | :--- |
| Rows in `client_scores` | 15,000 | Every input client received a scored row. |
| Unique client IDs | 15,000 | One-row-per-client grain preserved. |
| Null persona names | 0 | Every component maps to a working name. |
| Membership sum | 1.0 per row, within floating-point tolerance | Four soft assignments form a probability distribution. |
| Four-component GMM convergence | Passed | EM reached its stopping condition for this fit. |
| PCA dimensions | 5 | Roadmap target used. |
| Cumulative PCA variance | Approximately 89.2% | About 10.8% of scaled variance is not represented in these five axes. |
| Four-component sampled silhouette | Approximately 0.410 | Exceeds the 0.35 reference under the documented sample and PCA-space metric. |
| Lowest tested BIC | `k=8` | Four components is not BIC's preferred model in the tested range. |

### Limits to keep in view

- All people, trades, holdings, F&O outcomes, and support tickets are synthetic.
- One feature snapshot and one forward outcome month do not establish future persona stability.
- BIC continues to decline at the tested maximum; compare more values of `k` and multiple seeds before treating four as a stable population structure.
- Silhouette depends on the transformed representation, distance, and sampling rule. It is not an external validation of usefulness.
- GMM components can be sensitive to initialization and outliers; convergence alone does not prove business meaning.
- The 30-day label is a no-trade behavior proxy, not account closure or verified customer attrition.
- SIP AUM is a current snapshot value, not a transaction-derived recurring investment commitment.
- F&O share counts execution records, not notional value or unique submitted orders.
- No experiment measures whether contacting a persona changes churn, brokerage, or customer satisfaction.
- Churn score values outside the final test cohort are in-sample for some model stages; `score_cohort_role` preserves that distinction.

---

## 12. Run commands and reproduce

Run from the repository root in PowerShell after completing Days 2–5:

```powershell
.venv\Scripts\python.exe -m src.ml.segment_clients
```

Execute the notebook in the installed Jupyter kernel:

```powershell
$env:JUPYTER_PATH = (Resolve-Path .venv).Path + "\share\jupyter"
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks/05_gmm_personas.ipynb --output 05_gmm_personas.ipynb --output-dir notebooks --ExecutePreprocessor.kernel_name=finpulse-ml --ExecutePreprocessor.timeout=1800
```

Inspect the saved selection summary:

```powershell
.venv\Scripts\python.exe -c "import json; from pathlib import Path; d=json.loads(Path('models/artifacts/day06_persona_report.json').read_text(encoding='utf-8')); print(d['model_selection']); print(d['persona_names'])"
```

Query the resulting persona counts:

```powershell
.venv\Scripts\python.exe -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb', read_only=True); print(c.execute('SELECT persona_name, COUNT(*) AS clients FROM client_scores GROUP BY persona_name ORDER BY clients DESC').fetchdf().to_string(index=False)); c.close()"
```

The workflow expects the generated DuckDB warehouse, Day 3 ABT, and Day 5 calibrated model artifact. It fails with a direct prerequisite message if the Day 5 model is absent.

---

## 13. Practice recall and Day 7 handoff

1. Why must the churn outcome be excluded while fitting personas if we want an unsupervised segmentation?
2. What goes wrong when raw rupees and raw execution counts are combined without scaling?
3. Why does `log1p(0)` remain valid, and why use a signed version for percentage change?
4. In PCA, what does an eigenvector represent and what does its eigenvalue measure?
5. How do the GMM E-step and M-step alternate?
6. Why can a client have a soft membership vector even though the database also stores one hard persona name?
7. Which way is better for BIC and silhouette, and why can they disagree?
8. What does the observed churn rate in a persona profile mean, and what does it not prove?
9. Why are only the newest signup cohort's Day 5 predictions untouched test estimates?

<details>
<summary>Check your reasoning</summary>

1. Including the outcome would let clusters form partly to reproduce the answer, defeating the goal of discovering behavior structure without labels.
2. The largest numeric units can dominate the distance calculation, regardless of business importance.
3. Adding one means zero maps to zero; sign times log magnitude compresses both positive and negative tails without changing direction.
4. The eigenvector is a direction/weighted combination of input columns; its eigenvalue is variance along that direction.
5. E calculates fractional component membership; M updates mixture weights, means, and covariance from those memberships.
6. The hard label is the largest probability for convenient grouping; the soft vector retains overlap and uncertainty.
7. Lower BIC is preferred after fit-complexity tradeoff; higher silhouette is preferred for geometric separation. They score different properties and use different penalties.
8. It is the observed share of the generated 30-day label among clients assigned to that profile. It does not show that persona membership caused churn.
9. The train cohort fitted the base model and validation labels fitted calibration; only the newest cohort was held back from both steps.

</details>

### Day 7 handoff

Day 7 can add SHAP explanations for individual churn estimates and a first-pass Next-Best-Action policy. Keep three ideas separate: **persona** describes a similarity group, **churn probability** estimates a defined future event, and **brokerage-at-risk** combines that probability with a value scenario. A responsible action policy should use these as evidence for human review, record uncertainty, and avoid claiming that an action will prevent churn until intervention effects are measured.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
