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
