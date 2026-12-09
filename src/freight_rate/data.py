"""Loading and cleaning.

All cleaning is done in one place and applied the same way to the training and
validation loads.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


@dataclass
class CleaningReport:
    """Counts of what was fixed, used in the run log and the report."""

    counts: dict = field(default_factory=dict)

    def add(self, key: str, value) -> None:
        self.counts[key] = value


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = [p.name for p in (config.TRAIN_CSV, config.VALIDATION_CSV, config.VALIDATION_TEMPLATE_CSV, config.DECEMBER_CSV)
               if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing input files in {config.DATA_DIR}: {', '.join(missing)}. See data/README.md.")
    train = pd.read_csv(config.TRAIN_CSV, parse_dates=["date"])
    valid = pd.read_csv(config.VALIDATION_CSV, parse_dates=["date"])
    return train, valid


def clean_features(train: pd.DataFrame, valid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, CleaningReport]:
    """Fix problems in the input features. No prices are used here.

    1. weight: about 0.6% of loads have a negative weight whose size matches the
       positives, so it is a sign error and the absolute value is used. Missing
       weights get the median of their truck type.
    2. market_index: a small share is missing. It is one value per day plus noise, so
       a missing value is replaced by the median of that day's other loads.
    3. mi_dev: a load's market_index minus that day's median (0 where imputed).
    4. route_distance_mean and distance_dev: a load's distance compared with the mean
       distance of its route.
    5. equipment_code: truck type as an integer.
    """
    report = CleaningReport()
    both = pd.concat([train.assign(_split="train"), valid.assign(_split="valid")], ignore_index=True)

    by_split = lambda mask: {k: int(mask[both._split == k].sum()) for k in ("train", "valid")}  # noqa: E731
    report.add("negative_weight_rows", by_split(both.weight < 0))
    report.add("missing_weight_rows", by_split(both.weight.isna()))
    both["weight"] = both["weight"].abs()
    both["weight"] = both["weight"].fillna(both.groupby("equipment")["weight"].transform("median"))

    report.add("missing_market_index_rows", by_split(both.market_index.isna()))
    daily_mi = both.groupby("date")["market_index"].transform("median")
    both["market_index"] = both["market_index"].fillna(daily_mi)
    # A load's own deviation from that day's market-wide value: a *time-free* signal
    # (centred within each day, so it cannot work as a calendar).
    both["mi_dev"] = both["market_index"] - daily_mi

    # Per-load distances scatter ~2% around each route's typical distance. Route
    # means use features only (train + validation pooled), so they are leak-free.
    route = both["pickup"] + ">" + both["delivery"]
    both["route_distance_mean"] = both.groupby(route)["distance"].transform("mean")
    both["distance_dev"] = both["distance"] / both["route_distance_mean"] - 1

    both["equipment_code"] = both["equipment"].map(config.EQUIPMENT_CODES)
    assert both["equipment_code"].notna().all(), "unknown equipment type"
    assert both[["weight", "market_index", "distance"]].notna().all().all()

    cleaned_train = both[both._split == "train"].drop(columns="_split").reset_index(drop=True)
    cleaned_valid = both[both._split == "valid"].drop(columns=["_split", "posted_rate"]).reset_index(drop=True)
    return cleaned_train, cleaned_valid, report


def robust_log_residuals(train: pd.DataFrame, threshold: float = config.OUTLIER_LOG_THRESHOLD) -> pd.Series:
    """log(rate) minus a robust baseline.

    The baseline is a cubic in log(distance) fitted to log(rate per mile) for each
    truck type. After every pass, points further than threshold from the curve are left
    out of the next fit, so the bad rates cannot bend it."""
    resid_all = pd.Series(np.nan, index=train.index)
    log_rpm = np.log(train["posted_rate"] / train["distance"])
    log_dist = np.log(train["distance"])
    for _, idx in train.groupby("equipment_code").groups.items():
        idx = pd.Index(idx)
        keep = pd.Series(True, index=idx)
        for _ in range(4):
            coef = np.polyfit(log_dist[idx][keep], log_rpm[idx][keep], 3)
            resid = log_rpm[idx] - np.polyval(coef, log_dist[idx])
            keep = resid.abs() < threshold
        resid_all[idx] = resid
    return resid_all


def flag_label_outliers(train: pd.DataFrame, threshold: float = config.OUTLIER_LOG_THRESHOLD) -> pd.Series:
    """Flag rows whose rate is far from what distance and truck type suggest.

    About 1.4% of rows are priced x0.17-0.47 or x2.1-5.3 of normal, while normal
    variation stays within about +-22% (log 0.22), so any threshold in that gap works.
    These rows are left out of training. They cannot be found in the validation file
    (no prices), so nothing is dropped there."""
    return robust_log_residuals(train, threshold).abs() >= threshold
