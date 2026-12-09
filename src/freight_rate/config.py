"""Paths, constants and model settings."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SCORER_DIR = ROOT / "scorer_results"

TRAIN_CSV = DATA_DIR / "train_test.csv"
VALIDATION_CSV = DATA_DIR / "validation.csv"
VALIDATION_TEMPLATE_CSV = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_CSV = DATA_DIR / "december_chart_inputs.csv"

PREDICTIONS_CSV = ROOT / "validation_predictions.csv"
DECEMBER_PREDICTIONS_CSV = ROOT / "december_chart_predictions.csv"

SEED = 42
EPOCH = "2025-01-01"  # origin of the linear trend term

EQUIPMENT_CODES = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}

# A row is flagged as a bad rate if log(rate / robust baseline) is further than this.
# Normal rows stay within about +-0.22 and bad ones start beyond +-0.75, so any
# value in between works (see experiments/01_eda.py).
OUTLIER_LOG_THRESHOLD = 0.40

# Quarter-end ramp: how many days before quarter end the surge begins.
RAMP_WINDOW_DAYS = 50

# Gradient boosting settings for the load part.
GBM_PARAMS = dict(
    max_iter=500,
    learning_rate=0.05,
    max_leaf_nodes=31,
    min_samples_leaf=30,
    l2_regularization=1.0,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
)
ROUTE_SHRINKAGE = 1.0          # route effect = sum of residuals / (n + k)
BACKFIT_ITERATIONS = 3

# Rolling-origin validation: train on everything up to the origin, then score the
# next CV_HORIZON_MONTHS months. Six origins so that no single month decides the result.
CV_ORIGINS = ["2025-04-30", "2025-05-31", "2025-06-30", "2025-07-31", "2025-08-31", "2025-09-30"]
CV_HORIZON_MONTHS = 2
