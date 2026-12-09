"""Time-based validation.

The validation loads come after the training period, so a random K-fold split would
give overly optimistic scores. Instead this uses rolling-origin evaluation: train on
everything up to an origin date, score the next two months, then move the origin
forward. Origins run from Apr-30 to Sep-30, giving six folds (the last one covers
only October, the final month with labels).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import config


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {
        "MAPE_%": float(np.mean(np.abs(err) / y_true) * 100),
        "MAE_$": float(np.mean(np.abs(err))),
        "RMSE_$": float(np.sqrt(np.mean(err**2))),
        "WAPE_%": float(np.abs(err).sum() / y_true.sum() * 100),
        "bias_%": float(np.mean(err / y_true) * 100),
    }


def rolling_origin_cv(train: pd.DataFrame, outlier: pd.Series, daily_mi: pd.Series,
                      make_model: Callable, origins=config.CV_ORIGINS,
                      horizon_months: int = config.CV_HORIZON_MONTHS) -> pd.DataFrame:
    """Return one row of metrics per origin and scope.

    Models train on clean rows only. Scope "clean" scores exclude the mislabelled
    rows; scope "all" includes them, as the real validation data will."""
    rows = []
    for origin in origins:
        origin = pd.Timestamp(origin)
        end = origin + pd.DateOffset(months=horizon_months)
        fit_mask = (train["date"] <= origin) & (~outlier)
        test_mask = (train["date"] > origin) & (train["date"] <= end)
        model = make_model().fit(train[fit_mask], daily_mi)
        pred = model.predict(train[test_mask], daily_mi)
        y = train.loc[test_mask, "posted_rate"].to_numpy()
        clean = ~outlier[test_mask].to_numpy()
        for scope, m in (("clean", clean), ("all", np.ones_like(clean))):
            rows.append({"origin": origin.date(), "scope": scope, "n_test": int(m.sum()),
                         **regression_metrics(y[m], pred[m])})
    return pd.DataFrame(rows)


def summarise(cv: pd.DataFrame) -> pd.DataFrame:
    return cv.groupby("scope")[["MAPE_%", "MAE_$", "RMSE_$", "WAPE_%", "bias_%"]].mean().round(3)


def unseen_city_check(train: pd.DataFrame, outlier: pd.Series, daily_mi: pd.Series, make_model: Callable,
                      n_reps: int = 3, n_held: int = 8, origin: str = "2025-08-31", seed: int = config.SEED) -> dict:
    """Check how the model does on cities it has never seen.

    validation.csv has 8 cities that are absent from training (12% of its loads
    touch one). To simulate this, hold out n_held random cities, train on loads that
    touch none of them, and score the next two months separately for loads that do
    and do not touch a held-out city."""
    rng = np.random.default_rng(seed)
    cities = np.array(sorted(set(train["pickup"]) | set(train["delivery"])))
    origin = pd.Timestamp(origin)
    end = origin + pd.DateOffset(months=config.CV_HORIZON_MONTHS)
    seen, unseen = [], []
    for _ in range(n_reps):
        held = set(rng.choice(cities, n_held, replace=False))
        touches = train["pickup"].isin(held) | train["delivery"].isin(held)
        fit = (train["date"] <= origin) & ~outlier & ~touches
        test = (train["date"] > origin) & (train["date"] <= end) & ~outlier
        model = make_model().fit(train[fit], daily_mi)
        pred = model.predict(train[test], daily_mi)
        y, t = train.loc[test, "posted_rate"].to_numpy(), touches[test].to_numpy()
        mape = lambda a, b: float(np.mean(np.abs(a - b) / a) * 100)  # noqa: E731
        seen.append(mape(y[~t], pred[~t]))
        unseen.append(mape(y[t], pred[t]))
    return {"MAPE_seen_cities_%": round(float(np.mean(seen)), 3), "MAPE_unseen_cities_%": round(float(np.mean(unseen)), 3)}
