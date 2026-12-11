# Sprint 2 Commands Runbook

These commands are run from the repository root in PowerShell. Day 4 uses the local DuckDB warehouse created during Days 2 and 3.

## Prepare the project environment

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the Day 4 churn benchmark

```powershell
.venv\Scripts\python.exe -m src.ml.train_churn
```

The command validates the 38-feature ABT, builds chronological signup cohorts, compares logistic regression, LightGBM, and XGBoost, and writes the metrics JSON plus selected local model pipeline under `models/artifacts/`.

## Execute the Day 4 notebook

```powershell
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks/03_churn_modeling_and_clv.ipynb --output 03_churn_modeling_and_clv.ipynb --output-dir notebooks --ExecutePreprocessor.kernel_name=finpulse-ml --ExecutePreprocessor.timeout=1800
```

If Jupyter does not have the project kernel registered, create it from the project environment and expose the project kernelspec directory:

```powershell
.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name finpulse-ml --display-name "FinPulse ML"
$env:JUPYTER_PATH = (Resolve-Path .venv).Path + "\share\jupyter"
```

## Inspect the latest metric gates

```powershell
.venv\Scripts\python.exe -c "import json; from pathlib import Path; d=json.loads(Path('models/artifacts/day04_churn_benchmark_metrics.json').read_text()); print(d['selected_model']); print(d['selected_model_test_metrics']); print(d['lightgbm_test_metrics']); print(d['roadmap_gates'])"
```

The reported split is a chronological signup-cohort proxy because the current synthetic warehouse contains one feature snapshot and one forward label month. See the [Day 4 action log](./Day_04_Action_Log.md) for the interpretation and measured result.

## Run the Day 5 calibration and CLV workflow

```powershell
.venv\Scripts\python.exe -m src.ml.clv_engine
```

This refits the selected Day 4 estimator on the training cohort, calibrates on validation, evaluates on test, and writes `day05_clv_report.json`, a local calibrated model, and a ranked synthetic client CSV under `models/artifacts/`.

## Execute the Day 5 notebook

```powershell
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks/04_probability_calibration_and_clv.ipynb --output 04_probability_calibration_and_clv.ipynb --output-dir notebooks --ExecutePreprocessor.kernel_name=finpulse-ml --ExecutePreprocessor.timeout=1800
```

The notebook includes a reliability diagram, raw/calibrated score distributions, monthly discounted cash flows, top brokerage-at-risk clients, CLV/risk distributions, and discount-rate sensitivity. The generated report's test Brier score was 0.1365 (raw: 0.2398), meeting the requested `< 0.14` threshold.

## Inspect the Day 5 report

```powershell
.venv\Scripts\python.exe -c "import json; from pathlib import Path; d=json.loads(Path('models/artifacts/day05_clv_report.json').read_text(encoding='utf-8')); print(d['test_raw_metrics']); print(d['test_calibrated_metrics']); print(d['calibration_gates']); print(d['clv_summary'])"
```

See the [Day 5 action log](./Day_05_Action_Log.md) for derivations, beginner-first code walkthrough, results, and limits. The 30-day no-trade probability multiplied by 12-month brokerage CLV is explicitly a planning proxy, not a survival forecast.
