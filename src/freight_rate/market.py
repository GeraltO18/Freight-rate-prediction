"""Model of the market level: how the overall price level moves with the date.

After the load-specific part is removed, the daily price level is explained by
three things:

1. market_index    price rises about 0.14 (log points) per unit of index; this also
                   produces the weekly cycle.
2. quarter-end rise  prices climb over the last ~7 weeks of each quarter (about 3%
                   for dry van up to 8% for flatbed) and drop back on the 1st.
3. trend           a slow rise of about 0.6% per month.

This is a 5-parameter linear model on purpose. A tree model would treat these as a
calendar and fail on dates it has not seen; a linear formula extends to Nov-Dec and
each coefficient can be read directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def days_to_quarter_end(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    idx = pd.DatetimeIndex(dates)
    quarter_end = idx.to_period("Q").end_time.normalize()
    return np.asarray((quarter_end - idx.normalize()).days, dtype=float)


class MarketLevelModel:
    """level(date) = a + b*market_index + c*trend + d1*ramp + d2*ramp^2."""

    def __init__(self, use_market_index=True, use_ramp=True, use_trend=True, ridge=1e-6):
        self.use_market_index = use_market_index
        self.use_ramp = use_ramp
        self.use_trend = use_trend
        self.ridge = ridge
        self.coef_: np.ndarray | None = None
        self.names_: list[str] = []

    def _design(self, dates, market_index) -> np.ndarray:
        dates = pd.DatetimeIndex(dates)
        cols, names = [np.ones(len(dates))], ["intercept"]
        if self.use_market_index:
            cols.append(np.asarray(market_index, dtype=float))
            names.append("market_index")
        if self.use_trend:
            months = (dates - pd.Timestamp(config.EPOCH)).days.to_numpy() / 30.4375
            cols.append(months)
            names.append("trend_per_month")
        if self.use_ramp:
            ramp = np.clip((config.RAMP_WINDOW_DAYS - days_to_quarter_end(dates)) / config.RAMP_WINDOW_DAYS, 0, 1)
            cols += [ramp, ramp**2]
            names += ["ramp", "ramp_sq"]
        self.names_ = names
        return np.column_stack(cols)

    def fit(self, dates, market_index, level, weights=None) -> "MarketLevelModel":
        X = self._design(dates, market_index)
        w = np.ones(len(X)) if weights is None else np.asarray(weights, dtype=float)
        sw = np.sqrt(w)[:, None]
        Xw, yw = X * sw, np.asarray(level, dtype=float) * sw[:, 0]
        # einsum (not @) on purpose: these matrices are tiny, and BLAS matmul on some
        # macOS builds of numpy 2.0 raises spurious floating-point warnings.
        A = np.einsum("ij,ik->jk", Xw, Xw) + self.ridge * np.eye(X.shape[1])
        b = np.einsum("ij,i->j", Xw, yw)
        self.coef_ = np.linalg.solve(A, b)
        return self

    def predict(self, dates, market_index) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("fit() first")
        return np.einsum("ij,j->i", self._design(dates, market_index), self.coef_)

    def summary(self) -> dict[str, float]:
        return dict(zip(self.names_, np.round(self.coef_, 5)))
