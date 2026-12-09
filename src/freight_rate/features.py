"""Feature construction.

Load features (distance, truck type, weight, location) go to the boosted trees.
Market features (market index, quarter-end position, trend) go to the market
formula in market.py. quote_signal is not used; see regime.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Columns a standard model would use.
BASE_FEATURES = [
    "log_distance", "distance", "equipment_code", "weight",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "mid_lat", "mid_lon", "delta_lat", "delta_lon",
]
# Final feature set. Price follows the route's typical distance (a load's own distance
# is a noisy reading of it), so raw distance is replaced by the route's mean distance
# plus the load's relative deviation. The load's market-index offset is also added.
STATIC_FEATURES = [f for f in BASE_FEATURES if f not in ("log_distance", "distance")] + [
    "route_distance_mean", "distance_dev", "mi_dev",
]


def static_features(df: pd.DataFrame) -> pd.DataFrame:
    """All load features; each model picks the subset it uses.

    City names are not used: 8 validation cities never appear in training, but their
    coordinates still carry information."""
    out = pd.DataFrame(index=df.index)
    out["log_distance"] = np.log(df["distance"])
    out["distance"] = df["distance"]
    out["equipment_code"] = df["equipment_code"]
    out["weight"] = df["weight"]
    for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        out[col] = df[col]
    out["mid_lat"] = (df["pickup_lat"] + df["delivery_lat"]) / 2
    out["mid_lon"] = (df["pickup_lon"] + df["delivery_lon"]) / 2
    out["delta_lat"] = df["delivery_lat"] - df["pickup_lat"]
    out["delta_lon"] = df["delivery_lon"] - df["pickup_lon"]
    out["mi_dev"] = df["mi_dev"]
    out["route_distance_mean"] = df["route_distance_mean"]
    out["distance_dev"] = df["distance_dev"]
    return out


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Market index per day, taken as the median over all loads of that day.

    market_index is one market-wide value per day plus small per-load noise (~0.025),
    so the daily median recovers it. Only features are used, never prices, so
    including the validation rows does not leak anything."""
    both = pd.concat([f[["date", "market_index"]] for f in frames], ignore_index=True)
    return both.groupby("date")["market_index"].median().rename("mi_day")
