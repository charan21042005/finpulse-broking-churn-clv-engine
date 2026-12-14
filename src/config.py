"""Shared paths and business constants for the FinPulse AI project.

Keeping these values in one module prevents notebooks, SQL helpers, and serving
code from quietly inventing different file locations or date boundaries.
"""

# `Path` joins filesystem paths safely across Windows, macOS, and Linux.
import os
from pathlib import Path

# This file is in `src/`, so its parent directory is the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Keep all project data beneath one predictable root folder.
DATA_DIR = PROJECT_ROOT / "data"
# Raw Parquet/CSV inputs are kept separate from the query-ready database.
RAW_DATA_DIR = DATA_DIR / "raw"
# DuckDB is an embedded database stored as a local file in this project.
# Containers may mount the warehouse elsewhere; local development keeps this default.
WAREHOUSE_PATH = Path(
    os.getenv(
        "FINPULSE_WAREHOUSE_PATH",
        str(DATA_DIR / "warehouse" / "finpulse_broking.duckdb"),
    )
).expanduser()
# Versioned SQL lives here so setup and feature logic can be reviewed in Git.
SQL_DIR = PROJECT_ROOT / "src" / "sql"

# Features may only observe events at or before this exact timestamp.
OBSERVATION_CUTOFF = "2026-10-31 23:59:59"
# Date-only form is useful for daily snapshots and date comparisons.
OBSERVATION_CUTOFF_DATE = "2026-10-31"
# The label looks forward this many calendar days after the cutoff.
CHURN_LABEL_DAYS = 30
# Shared default for repeatable sampling in project workflows.
RANDOM_SEED = 42
