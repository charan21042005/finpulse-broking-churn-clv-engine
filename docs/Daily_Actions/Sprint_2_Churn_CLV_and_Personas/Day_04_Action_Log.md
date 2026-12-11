<div align="center">
<p><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# Day 4 · Churn Classification and Temporal Evaluation

<p>
  <img src="https://img.shields.io/badge/SPRINT-2%20%7C%20PREDICTIVE%20ML-1D3557?style=for-the-badge" alt="Sprint 2 predictive ML" />
  <img src="https://img.shields.io/badge/DAY-04-00B4D8?style=for-the-badge" alt="Day 4" />
  <img src="https://img.shields.io/badge/TASK-BINARY%20CLASSIFICATION-7C3AED?style=for-the-badge" alt="Binary classification" />
  <img src="https://img.shields.io/badge/MODELS-LIGHTGBM%20%2B%20XGBOOST-0284C7?style=for-the-badge" alt="LightGBM and XGBoost" />
  <img src="https://img.shields.io/badge/PIPELINE-TRAIN%20ONLY%20RESAMPLING-16A34A?style=for-the-badge" alt="Resampling only inside training" />
</p>

### A beginner-first path from a labeled client table to a measured churn-ranking model
</div>

---

## Day 4 at a glance

| Roadmap requirement | Implementation | Measured outcome |
| :--- | :--- | :--- |
| Problem type | Supervised binary classification | Completed |
| Source | Day 3 DuckDB `client_features_abt` | 15,000 clients; 38 predictors |
| Positive label | No qualifying execution during the generated forward 30-day window | 16.25% overall in the Day 2 sample |
| Split | Signup-date-ordered train / validation / test cohorts | See measured results below |
| Candidate models | Logistic regression; LightGBM; XGBoost | Five weighted / SMOTENC candidates |
| Main ranking measure | Average precision / PR-AUC summary | 0.2074 on test; test prevalence 0.1636 |
| RM review capacity | Precision, recall, lift among highest-risk 20% | 21.03% precision; 25.73% recall; 1.285x lift for selected XGBoost |
| LightGBM target | PR-AUC > 0.72 and Lift@Top-20% > 3.0x | Not met: selected LightGBM AP 0.1781; lift 1.107x |

> **Important dataset constraint:** all clients currently share one feature observation cutoff and one future label month. A chronological signup-date cohort split can test transfer to newer accounts, but it is not a true later-month outcome backtest. A genuine out-of-time backtest requires repeated snapshots and labels at multiple historical dates.

## Contents

1. [Purpose and project framing](#1-purpose-and-project-framing)
2. [Beginner foundations: labels, features, and learning type](#2-beginner-foundations-labels-features-and-learning-type)
3. [Data contract and label meaning](#3-data-contract-and-label-meaning)
4. [Why the split is chronological](#4-why-the-split-is-chronological)
5. [The model pipeline and leakage controls](#5-the-model-pipeline-and-leakage-controls)
6. [Algorithms from first principles](#6-algorithms-from-first-principles)
7. [Class imbalance and SMOTENC](#7-class-imbalance-and-smotenc)
8. [Metrics and business interpretation](#8-metrics-and-business-interpretation)
9. [Code walkthrough](#9-code-walkthrough)
10. [Notebook visuals and reading guide](#10-notebook-visuals-and-reading-guide)
11. [Measured results and verification](#11-measured-results-and-verification)
12. [Reproduce the run](#12-reproduce-the-run)
13. [Interpretation limits and next work](#13-interpretation-limits-and-next-work)
14. [Practice questions and answers](#14-practice-questions-and-answers)
15. [Day 5 handoff](#15-day-5-handoff)

---

## 1. Purpose and project framing

Day 3 produced one client-level analytical base table (ABT) with 38 historical predictors, one identifier, and the separate outcome. Day 4 asks whether those predictors can rank future no-trade clients above active clients, while holding later signup cohorts aside from model fitting.

The training implementation is [`src/ml/train_churn.py`](../../../src/ml/train_churn.py). The beginner notebook is [`03_churn_modeling_and_clv.ipynb`](../../../notebooks/03_churn_modeling_and_clv.ipynb). The Python module is the reusable workflow; the notebook calls it, explains each stage, displays intermediate cohorts, and visualizes the metrics.

### The question in business language

> Given only information available by 31 October 2026, can a model prioritize accounts that will have no qualifying execution during the next 30 days, so an RM team can review a limited high-risk list?

The model estimates an ordering signal from historical synthetic data. It does not show that contacting a client prevents inactivity, and it is not a production decision policy.

### Day 4 workflow map

```mermaid
flowchart LR
    A[Day 3 ABT<br/>38 features + label] --> B[Signup-date ordering]
    B --> C[Oldest 70%<br/>training cohort]
    B --> D[Next 10%<br/>validation cohort]
    B --> E[Newest 20%<br/>test cohort]
    C --> F[Fit preprocessing]
    F --> G[Optional SMOTENC<br/>training rows only]
    G --> H[Logistic / LightGBM / XGBoost]
    D --> I[Choose model by validation AP]
    H --> I
    I --> J[Evaluate locked test cohort]
    J --> K[Metrics JSON + fitted pipeline]
```

---

## 2. Beginner foundations: labels, features, and learning type

### 2.1 What does “machine learning” mean here?

A program receives examples with known answers and adjusts internal parameters so its predictions match those examples better. The known answer is called the **target** or **label**. The input fields available to the program are **features** or **predictors**.

For this build, each example is a client:

- Input: 38 profile, activity, F&O-risk, holdings, support, and RFM fields from the Day 3 ABT.
- Target: `is_churned_30d`, a 0/1 label derived from the forward synthetic activity window.
- Output: a real-valued score, often interpreted as estimated probability by the classifier API, used primarily to rank clients.

### 2.2 Which machine-learning family is this project using?

This is **supervised learning** because a target label is provided during fitting. More specifically, it is **binary classification** because there are two target classes: positive (1) and negative (0). It is not clustering; clustering is introduced on Day 6 for behavior personas. It is not regression because the Day 4 target is not a continuous amount.

The churn model can be written as a function:

`f(x) -> p`, where `x` is the 38-feature client vector and `p` is a score between 0 and 1.

A later policy could use a threshold or a fixed review capacity. Day 4 focuses first on how well the function ranks held-out clients.

### 2.3 What exactly is “churn” in this dataset?

The positive label means **no qualifying trade execution was generated during the forward 30-day label window**. It does not mean the person closed an account, left the broker, moved assets, or declared an intention to leave. In real financial services, “churn” needs a product-specific business definition and evidence from account status or multiple activity types.

This synthetic proxy is useful for learning supervised modeling because it is explicit and reproducible. It should always be called a forward inactivity label or synthetic churn proxy when discussing results.

### 2.4 Why is the label kept out of model inputs?

The target is the answer the model is asked to predict. If `is_churned_30d` is accidentally included among `X`, a model can simply copy the answer. This is target leakage and yields meaningless high scores. The loader explicitly excludes both `client_id` and `is_churned_30d`; signup date is also excluded from the predictor matrix and used only to form chronological cohorts.

---

## 3. Data contract and label meaning

### 3.1 Input dimensions

The Day 3 build was checked to have exactly 15,000 unique clients and 38 non-null model features. The model code queries the ABT and separately joins `signup_date` as split metadata. The row key, signup date, and target are excluded from the 38 model inputs.

Categorical inputs are `city_tier`, `acquisition_channel`, `kyc_segment`, and `annual_income_band`. Other feature fields are numeric, including indicator flags that take values 0 or 1. The features already obey the Day 3 point-in-time cutoff contract.

### 3.2 Positive-class convention

The code uses `1` as the positive class, so `predict_proba(X)[:, 1]` gives the score for the no-trade label. All formulas below use this same definition.

A mistake on a positive example is a **false negative**: the model fails to rank an inactive client high enough. A mistake on a negative example is a **false positive**: an active client is placed in the review group. In an RM setting, false positives consume review capacity; false negatives leave some future inactive clients unreviewed.

### 3.3 Why row grain matters for model evaluation

The ABT has one row per client, so every account contributes once to a split and once to cohort metrics. If event-level trade rows were used directly, clients with many trades would appear multiple times and could dominate the evaluation. Day 3's grain contract prevents this duplication.

---

## 4. Why the split is chronological

### 4.1 Random splitting versus future-like evaluation

A random split mixes earlier and later examples into both training and test sets. That can be useful when examples are independent and identically distributed, but it does not mimic deployment where tomorrow's clients have not yet been observed. A chronological split trains on older cohorts and evaluates on newer cohorts, making the direction of information flow more realistic.

The code sorts distinct signup dates and uses whole dates so clients who signed up on the same calendar day stay together:

1. Oldest approximately 70% of signup dates → training.
2. Next approximately 10% → validation.
3. Newest approximately 20% → final test.

The exact boundaries and counts are written to the metrics report. Cohort sizes may not be exactly 70/10/20 because dates, rather than individual rows, are kept intact.

### 4.2 Critical limitation: signup time is not outcome time

The Day 2 generator created one snapshot at T0 and labels for one forward month. It does not contain labels for multiple historical T0 dates. Therefore the only available chronological axis for creating cohorts is account signup date. This asks whether the model generalizes to newer signups under the same outcome month, not whether it generalizes from one calendar outcome month to the next.

A genuine temporal backtest would need a table like:

| client_id | observation_date | feature values known then | forward label window | label |
| :--- | :--- | :--- | :--- | :---: |
| FP000123 | 2026-06-30 | June history only | July | 0/1 |
| FP000123 | 2026-07-31 | July history only | August | 0/1 |
| FP000123 | 2026-08-31 | August history only | September | 0/1 |

Then older observation dates train the model and newer observation dates form validation/test. Repeated clients require extra care: evaluation may need a client-level holdout as well as a date holdout depending on the intended deployment question.

### 4.3 Why validation and test are separate

Validation is a development aid. We use it to choose among the predeclared candidate configurations. Test is the final untouched check after that choice. If we keep changing features, split boundaries, or model settings based on test scores, test becomes another validation set and its score becomes optimistic.

In this implementation every candidate is specified before execution. Average precision on the validation cohort chooses the boosted-tree candidate. The newest cohort is then used to report the final comparison and the selected model's roadmap gates.

---

## 5. The model pipeline and leakage controls

A model workflow is more than an estimator. It includes transformations needed to turn raw columns into values the estimator can use. These transformations must be fitted only on training data.

### 5.1 Numeric scaling

Numeric columns use standardization:

`z = (x - mean_train) / standard_deviation_train`

The mean and standard deviation are learned from the training cohort. Validation and test values use those saved training statistics. This helps logistic regression because large-unit fields such as INR turnover should not dominate optimization only due to their scale. Tree splits are less sensitive to monotonic scaling, but using a shared numeric preprocessing contract keeps the comparisons understandable.

### 5.2 Category encoding

A category such as `city_tier` is text; most estimators need numbers. One-hot encoding creates indicator columns such as `city_tier_Tier-1`, `city_tier_Tier-2`, and `city_tier_Tier-3`. `handle_unknown="ignore"` lets an unseen validation/test category become all zeros for that source field instead of causing a runtime error.

The encoder is inside the model pipeline, so the category vocabulary is learned from training rows only.

### 5.3 Pipeline order

For class-weighted models:

`training rows → fit scaler/encoder → fit estimator`

For SMOTENC models:

`training rows → temporary categorical codes → SMOTENC → scale/one-hot → fit estimator`

At evaluation time the sampler is skipped. Validation and test rows are transformed with fitted encoders/scalers and are never resampled.

### 5.4 Leakage checklist

- The target column is not part of `feature_columns`.
- `client_id` is retained for traceability but excluded as a predictor.
- `signup_date` makes split masks only; it is not model input.
- Scaling and category vocabularies are fitted through the pipeline on training data.
- SMOTENC runs inside `.fit()` on training rows only.
- Day 3's whole-population RFM ranks are recalculated using only each fit cohort's raw historical measures; validation/test ranks use learned training references.
- Validation rows select a candidate; test rows remain outside that decision.
- Model input features originate from the Day 3 T0-filtered ABT.

---

## 6. Algorithms from first principles

### 6.1 Logistic regression: the simple baseline

For `p` input values, logistic regression first forms a linear score:

`z = b + w₁x₁ + w₂x₂ + … + wₚxₚ`

Here `b` is the intercept and each `wⱼ` is a learned coefficient. The sigmoid function maps any real score to a value between zero and one:

`σ(z) = 1 / (1 + exp(-z))`

So the estimated positive-class probability is:

`p̂ = σ(z)`

The model learns weights by minimizing binary cross-entropy:

`L = -(1/N) Σᵢ [ yᵢ log(p̂ᵢ) + (1-yᵢ) log(1-p̂ᵢ) ]`

When a positive example gets a low score, its `log(p̂)` term incurs a large penalty. When a negative example gets a high score, its `log(1-p̂)` term incurs a large penalty. Regularization discourages unnecessarily large weights. Logistic regression is a good baseline because it is fast and its linear form is easier to inspect than a large tree ensemble.

A limitation is that a linear score does not automatically model interactions. If the effect of a margin shortfall depends on whether a client also had repeated F&O losses, that interaction must be represented through additional terms or learned by a nonlinear model.

### 6.2 Decision trees: asking sequential questions

A decision tree divides the feature space with rules such as:

- Is `fno_loss_weeks_90d > 1`?
- If yes, is `open_ticket_count_90d > 0`?
- If no, is `days_since_last_trade > 30`?

Each terminal leaf stores a class score learned from the training rows that reach it. Trees naturally represent thresholds and feature interactions. A single deep tree can overfit, so boosted ensembles add many small, regularized trees.

### 6.3 Gradient boosting: improving residual errors in stages

Let the current ensemble score for example `i` be `Fᵢ`. At boosting step `m`, a new tree `fₘ(x)` is added:

`Fᵢ(new) = Fᵢ(old) + η fₘ(xᵢ)`

`η` is the learning rate. Small values make each tree's contribution modest, so more rounds may be needed but updates are gentler. The next tree is fitted to information about the loss gradient, which points toward the direction that reduces prediction error.

For logistic loss, a model transforms `Fᵢ` through a sigmoid to obtain a class probability. Boosting uses first- and second-order information about the loss to evaluate candidate splits. A simplified regularized tree objective is:

`Objective(tree) = Σᵢ loss(yᵢ, Fᵢ) + γ × number_of_leaves + (λ/2) × Σ_leaf weight²`

The leaf penalty and weight regularization discourage overly complex trees. Row/column subsampling adds further control by using only a fraction of rows or features for some trees.

### 6.4 LightGBM intuition

LightGBM bins continuous values into histograms so candidate split search is efficient. It grows the leaf with the largest expected loss reduction, often called leaf-wise growth. This can fit complex patterns quickly, but can overfit small data if leaves grow without constraint. Day 4 uses a modest `num_leaves`, a minimum leaf sample count, shrinkage (`learning_rate`), and L2 regularization (`reg_lambda`).

### 6.5 XGBoost intuition

XGBoost builds regularized trees using gradient and Hessian summaries and exposes explicit controls such as tree depth, child weight, row subsampling, and feature subsampling. The Day 4 configuration limits depth, samples rows/features, uses a positive-class weight, and sets L2 regularization. These are fixed demonstration settings rather than a hyperparameter search.

### 6.6 Why compare more than one algorithm?

The logistic baseline answers: “Do simple additive relationships carry ranking signal?” LightGBM and XGBoost answer: “Do nonlinear thresholds and interactions improve held-out ranking?” Class-weight and SMOTENC variants answer: “Does changing the minority-class learning treatment help this particular cohort?”

A benchmark does not prove one algorithm is universally best. Model choice should follow the evaluation question, sample size, deployment constraints, interpretability needs, probability calibration, and stability across later time periods.

---

## 7. Class imbalance and SMOTENC

### 7.1 Why 16% positive prevalence matters

If a cohort has 1,000 clients and 160 positive labels, predicting every client as negative gives 84% accuracy. Yet it catches none of the 160 positive clients. Accuracy alone can make that useless model appear successful.

The positive class is therefore treated as the event of interest. We examine precision and recall, which focus on the positive-class ranking.

### 7.2 Native class weighting

For XGBoost, the starting positive weight is:

`scale_pos_weight = negative_training_rows / positive_training_rows`

If there were 5,880 negatives and 1,120 positives, the ratio would be `5.25`. The actual ratio is calculated from the training fold only. This increases the loss contribution from positive examples. LightGBM's `class_weight="balanced"` uses a similar inverse-frequency idea; logistic regression is also class-weighted as a baseline.

Weights do not alter the number of observed rows. They tell the optimizer that positive mistakes carry more training loss.

### 7.3 SMOTE and categorical values

Basic SMOTE chooses a minority example and one of its nearest positive neighbors. For numeric features, it can create a point along the segment between them:

`x_new = xᵢ + λ(x_neighbor - xᵢ)`, with `λ` between 0 and 1.

Interpolating one-hot categories can create invalid values such as `0.4` for “Tier-1” and `0.6` for “Tier-2.” This project uses **SMOTENC**, which treats designated columns as categorical while generating mixed-type synthetic rows. Temporary ordinal codes tell the sampler which inputs are categories. After sampling, one-hot encoding is applied for the classifier.

### 7.4 Where SMOTE belongs

Resampling before splitting is a serious evaluation error. A synthetic training example could be created using a neighbor that later lands in validation or test. That leaks information across the boundary and inflates scores.

Here the sampler lives inside an imbalanced-learn pipeline. Calling `fit(train_x, train_y)` resamples only the training cohort. Calling `predict_proba(validation_x)` or `predict_proba(test_x)` applies transformations but does not call the sampler to create validation/test rows.

### 7.5 Weighting versus sampling

Class weighting changes the cost of errors. SMOTENC changes the training sample distribution. Both can help or hurt ranking. Sampling can alter probability calibration because the model sees a training prevalence different from the natural client population. This is one reason Day 5 includes calibration work.

---

## 8. Metrics and business interpretation

### 8.1 Confusion matrix terms

| Actual / predicted | Predicted positive | Predicted negative |
| :--- | :--- | :--- |
| Actual positive | True positive (TP) | False negative (FN) |
| Actual negative | False positive (FP) | True negative (TN) |

A score threshold creates these counts. Different thresholds yield different precision/recall trade-offs.

### 8.2 Precision

`Precision = TP / (TP + FP)`

Among the clients selected for review, precision is the share that later receives the positive label. Higher precision means less RM time spent reviewing clients who stayed active under this label definition.

### 8.3 Recall

`Recall = TP / (TP + FN)`

Among all positive clients, recall is the share captured by the review group. Higher recall means fewer positive clients are missed, but generally requires reviewing a larger or less selective list.

### 8.4 Precision-recall curve and average precision

As the threshold decreases, the model predicts more clients positive. Recall usually rises; precision may fall as more false positives enter the selected set. The precision-recall curve plots these values over thresholds.

The code reports `average_precision_score`, an area-like weighted summary of precision at recall increments. It is a common single-number PR ranking summary for imbalanced classification. It is prevalence-sensitive: the baseline differs when cohorts have different positive rates. The notebook labels it **average precision / PR-AUC summary** to avoid treating all numerical integration conventions as identical.

A random ranking has expected average precision near the positive prevalence. In a test set with 16% positives, a score around 0.16 has little ranking value; a score well above prevalence is better. Dataset size and uncertainty still matter.

### 8.5 ROC-AUC

ROC-AUC is the probability that a random positive is ranked above a random negative, with tie handling. A random ranking is around 0.50. ROC-AUC is useful as a secondary ranking measure, but with many negatives it can obscure poor precision for the minority class. That is why the roadmap emphasizes PR performance.

### 8.6 Recall@Top-20%

Suppose the RM team can review `K = ceil(0.20 × N)` accounts. Sort predicted scores descending and take the first `K`.

`Recall@Top-20% = positive labels among selected K / all positive labels`

This answers: “What share of all future positive cases would be in the review list if capacity were one fifth of clients?”

### 8.7 Lift@Top-20%

`Precision@Top-20% = positive labels among selected K / K`

`Lift@Top-20% = Precision@Top-20% / overall positive prevalence`

If the cohort base rate is 0.16 and selected-list precision is 0.48, lift is `0.48 / 0.16 = 3`. This means the top list has three times the positive-label concentration of a random same-sized list. It does not mean the intervention prevents three times the churn.

### 8.8 Why not report accuracy as the headline?

Accuracy weights both classes according to their count. In this imbalanced project, the majority class dominates the result. A model could score highly by predicting “active” for everyone but have zero recall for the positive class. Accuracy may be included in a broader diagnostic suite, but it is not the Day 4 decision metric.




---

## 9. Code walkthrough

### 9.1 `load_client_features`

The loader opens DuckDB read-only, joins `signup_date` from `users`, and checks three contracts before training: exactly 38 predictors, no missing predictor values, and one row per `client_id`. It excludes signup date, the ID, and the target from the model columns.

### 9.2 `make_signup_cohort_split`

The split function sorts distinct signup dates and selects approximate 70th and 80th percentile date boundaries. It builds masks without shuffling. Whole calendar dates stay on one side of each boundary, and every cohort is checked to contain both label classes so ranking metrics are defined.

### 9.3 Preprocessing and model candidates

The standard `ColumnTransformer` scales numeric features and one-hot encodes four categorical columns. Scikit-learn pipelines fit those transformations from training rows. The SMOTENC path scales numeric values before nearest-neighbor search, temporarily ordinal-encodes categories, samples mixed-type rows, and then one-hot encodes the categorical values. One logistic baseline and four weighted/SMOTENC tree candidates use fixed, documented settings rather than a parameter search.

`TrainingCohortRFMRanker` also replaces the Day 3 full-population NTILE scores using empirical distributions learned only from the rows passed to `.fit()`. The model keeps the 38-column contract while preventing validation/test clients from changing the rank references.

### 9.4 `score_at_capacity`

This sorts probabilities descending, selects `ceil(20% x cohort_size)` rows, then calculates precision, recall, and lift from observed labels. Stable sorting makes tied-score ordering repeatable for a fixed row order.

### 9.5 `run_benchmark`

The workflow fits candidates on the oldest cohort, compares validation metrics, selects among tree models by validation average precision, fits each fixed candidate on the combined development cohorts, and evaluates the newest test cohort. It saves a model and JSON report with split boundaries, cohort prevalence, library versions, features, and roadmap-gate booleans.

The final test table includes the five predeclared candidates for transparent comparison. The selected model is still chosen on validation, not by searching the test results.

### 9.6 Metrics artifact fields

`day04_churn_benchmark_metrics.json` stores the observation cutoff and label definition; split method, boundaries, counts, and rates; predictor names and type groups; training-fold class weight; random seed; validation and test metrics; selected model; gate results; package versions; and model filename.

---

## 10. Notebook visuals and reading guide

| Chart | What it helps me inspect | Caution while reading |
| :--- | :--- | :--- |
| Cohort count/rate table | Train/validation/test sample sizes and label prevalence | Average-precision baseline changes with prevalence. |
| Average precision comparison | Minority-class ranking across models and cohorts | The dashed base-rate line is cohort-specific. |
| ROC-AUC comparison | Positive-versus-negative ranking ability | High ROC-AUC does not guarantee high top-list precision. |
| Top-20% precision/recall/lift panels | RM capacity trade-off | Lift is relative concentration, not saved clients. |
| Precision-recall curve | Threshold trade-off for selected model | A score between 0 and 1 is not automatically calibrated. |
| Train-only RFM recalculation | Rank features use only the fit cohort as reference | Test clients do not define the rank cut points. |
| Tree gain-importance bars | Which transformed fields were used in splits | Importance is not causal direction or a SHAP explanation. |
| Cohort summary and gate printout | Whether measured results meet roadmap targets | Failed targets remain documented; test is not repeatedly tuned. |

The plots use held-out cohorts. The model pipeline receives no label or signup date as a predictor. Charts help interpret results but do not replace split and leakage checks.

---

## 11. Measured results and verification

This section will be populated with the executed local benchmark values rather than roadmap target assumptions.

| Check | Measured result |
| :--- | :--- |
| ABT clients and predictors | **15,000 clients; 38 predictors** |
| Signup-date train / validation / test boundaries | **Train before 2025-07-07; validation before 2025-11-30; test from 2025-11-30** |
| Positive prevalence in each cohort | **Train 16.16% (10,574); validation 16.68% (1,505); test 16.36% (2,921)** |
| Validation-selected boosted model | **`xgboost_scale_pos_weight`; best validation AP overall was logistic regression (0.2226), while XGBoost was selected among boosted candidates** |
| Selected model test average precision | **0.2074** |
| Selected model test ROC-AUC | **0.5494** |
| Recall@Top-20% | **0.2573 for selected XGBoost** |
| Lift@Top-20% | **1.285x for selected XGBoost; selected LightGBM: 1.107x** |
| LightGBM PR-AUC > 0.72 target | **Not met (0.1781); selected XGBoost was 0.2074** |
| LightGBM Lift > 3.0x target | **Not met (1.107x); selected XGBoost was 1.285x** |
| Pipeline and metrics JSON saved | **Yes; fitted pipeline saved locally and metrics JSON versioned** |

### Candidate test-set comparison

| Candidate | Average precision | ROC-AUC | Recall@Top-20% | Lift@Top-20% |
| :--- | ---: | ---: | ---: | ---: |
| Logistic regression, balanced weights | 0.2053 | 0.5483 | 0.2615 | 1.306x |
| LightGBM, class weights | 0.1781 | 0.5175 | 0.2218 | 1.107x |
| LightGBM, SMOTENC | 0.1753 | 0.5244 | 0.2238 | 1.118x |
| XGBoost, positive-class weight | 0.2074 | 0.5494 | 0.2573 | 1.285x |
| XGBoost, SMOTENC | 0.1778 | 0.5355 | 0.2322 | 1.160x |

The validation set selected `xgboost_scale_pos_weight` among the boosted candidates. Logistic regression had the strongest validation average precision overall (0.2226), but it is retained as a baseline rather than the gradient-boosted roadmap candidate. The selected LightGBM variant was `lightgbm_class_weight` based on LightGBM validation average precision (0.1842); it is used for the named LightGBM gates. Neither LightGBM target was met on the newest cohort. The result is recorded as measured; the test cohort was not used to revise the model.

### Verification rules

- Training, validation, and test masks are disjoint and ordered by signup date.
- All three cohorts contain both label classes.
- Feature count is 38; IDs, target, and signup metadata are excluded from `X`.
- SMOTENC is a pipeline step used during fit only.
- Validation chooses the candidate; test reports final held-out performance.
- Test metric gates are recorded as booleans; a missed target is not hidden.

---

## 12. Reproduce the run

Create the project environment and install declared requirements:

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the Day 2 and Day 3 notebooks first so DuckDB contains `client_features_abt`. Then train from the repository root:

```powershell
.venv\Scripts\python.exe -m src.ml.train_churn
```

Execute the student-style notebook:

```powershell
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks/03_churn_modeling_and_clv.ipynb --output 03_churn_modeling_and_clv.ipynb --output-dir notebooks --ExecutePreprocessor.timeout=1800
```

Inspect the result JSON:

```powershell
.venv\Scripts\python.exe -c "import json; from pathlib import Path; p=Path('models/artifacts/day04_churn_benchmark_metrics.json'); d=json.loads(p.read_text()); print(d['selected_model']); print(d['selected_model_test_metrics']); print(d['roadmap_gates'])"
```

The source code and notebook regenerate local model outputs from the ignored DuckDB warehouse.

---

## 13. Interpretation limits and next work

- The label is a synthetic no-trade proxy, not confirmed customer attrition.
- The feature and label mechanisms were created by the same synthetic generator; model performance does not establish real-world validity.
- Signup-date cohorts are only a temporal proxy because there is one observation date. Results cannot answer month-to-month drift.
- The newest cohort may have shorter tenure by design; distribution shift is part of this cohort test and should be inspected.
- Fixed model parameters make this a teaching benchmark, not a production tuning exercise.
- SMOTE changes the training distribution and can make scores poorly calibrated. Day 5 must assess calibration before multiplying scores by CLV.
- Feature importance is a split-usage summary, not causal evidence. SHAP is planned later.
- A score does not show that an RM intervention changes client behavior; intervention effectiveness needs separate evidence.
- Top-20% capacity is a planning scenario, not a validated operational workload assumption.

---

## 14. Practice questions and answers

1. **Why is this supervised learning?** Training rows include a known binary future label.
2. **Why is it binary classification?** The label is 0 or 1, not a continuous amount or unlabeled group.
3. **Why not use accuracy alone?** A majority-only prediction can be accurate while recalling no positive clients.
4. **What does the positive label mean here?** No qualifying execution in the synthetic forward 30-day window.
5. **Why sort signup dates?** Newer accounts remain outside the older training cohort.
6. **Is this a true later-month backtest?** No. Every row shares one observation cutoff and target month.
7. **Why fit an encoder only on training rows?** To avoid using validation/test information to learn scaling or category values.
8. **Why is SMOTENC inside the pipeline?** Synthetic rows use training examples only, never holdout data.
9. **Why SMOTENC instead of plain SMOTE?** It preserves categorical semantics instead of interpolating one-hot values into fractions.
10. **What does lift of 3 mean?** The top review group has three times the cohort's positive-label rate.
11. **Does lift of 3 mean the model saves three times more clients?** No. It says nothing about intervention effectiveness.
12. **What does average precision depend on?** Ranking quality and positive prevalence in the evaluated cohort.
13. **Why keep validation and test separate?** Validation supports selection; test estimates final performance after choices are made.
14. **What would improve temporal evaluation?** Generate repeated historical snapshots and forward labels across observation months.

### Short interview answer

> I framed the synthetic no-trade outcome as supervised binary classification. From the Day 3 38-feature ABT, I split signup-date cohorts chronologically because only one observation month exists. I compared logistic regression with class-weighted and SMOTENC LightGBM/XGBoost pipelines, keeping preprocessing and sampling inside training. I selected a boosted configuration on validation average precision and reported PR ranking plus precision, recall, and lift at 20% review capacity on the newest cohort. This is a signup-cohort proxy, not a true multi-month temporal backtest.

---

## 15. Day 5 handoff

Day 5 should check whether model scores agree with observed outcome frequencies and estimate 12-month brokerage CLV:

1. Compare reliability curves and Brier scores before and after calibration.
2. Fit calibration on development/validation data while keeping the final cohort isolated.
3. Derive 12-month brokerage value with an explicit projection assumption.
4. Calculate expected brokerage at risk as calibrated risk probability multiplied by projected brokerage value.
5. Keep score, calibrated probability, monetary projection, and intervention value conceptually separate.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
