"""Shared paths and business constants for the FinPulse AI project."""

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
