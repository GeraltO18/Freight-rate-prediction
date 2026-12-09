"""The freight-rate model.

The log of the rate is built from three parts that are added together:

    log(rate) = load part + market part + route part

load part    gradient-boosted trees on distance, weight, truck type and location.
             The trees are never given the date.
market part  a small linear formula per truck type (market index, quarter-end rise,
             monthly trend). Being a formula, it can be extended to future dates.
route part   the average leftover error of each route, shrunk towards zero when a
             route has few loads.

The parts are fitted by taking turns (back-fitting): fit the trees, estimate the
daily market effect and the route effect from what the trees missed, then refit the
trees on what is left. Three rounds are enough.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config
from .features import BASE_FEATURES, STATIC_FEATURES, static_features
from .market import MarketLevelModel


def route_key(df: pd.DataFrame) -> pd.Series:
    """Route id. Direction matters: A to B and B to A are priced differently."""
    return df["pickup"] + ">" + df["delivery"]


class FreightRateModel:
    """Parameters:

    use_market       add the date-dependent market part.
    market_by        column that gets its own market formula (truck type), or None
                     for a single shared formula.
    route_shrinkage  k in the route effect sum / (n + k), or None to switch it off.
    features         subset of static features (default: all).
    """

    def __init__(self, use_market: bool = True, market_by: str | None = "equipment_code",
                 route_shrinkage: float | None = config.ROUTE_SHRINKAGE, features: list[str] | None = None,
                 gbm_params: dict | None = None, n_backfit: int = config.BACKFIT_ITERATIONS, seed: int = config.SEED):
        self.use_market = use_market
        self.market_by = market_by if use_market else None
        self.route_shrinkage = route_shrinkage
        self.features = features or STATIC_FEATURES
        self.gbm_params = gbm_params or config.GBM_PARAMS
        self.n_backfit = n_backfit if (use_market or route_shrinkage is not None) else 1
        self.seed = seed
        self.gbm_: HistGradientBoostingRegressor | None = None
        self.markets_: dict = {}
        self.daily_effect_: pd.Series | None = None   # indexed by (date, truck type)
        self.route_effect_: pd.Series = pd.Series(dtype=float)

    # -------------------------------------------------------------- helpers
    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        return static_features(df)[self.features]

    def _segments(self, df: pd.DataFrame) -> np.ndarray:
        if self.market_by is None:
            return np.zeros(len(df), dtype=int)
        return df[self.market_by].to_numpy()

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame, daily_mi: pd.Series) -> "FreightRateModel":
        X = self._X(train)
        y = np.log(train["posted_rate"].to_numpy())
        dates = pd.DatetimeIndex(train["date"])
        seg = self._segments(train)
        routes = route_key(train).to_numpy()
        keys = pd.MultiIndex.from_arrays([dates, seg], names=["date", "segment"])

        u_row, v_row = np.zeros(len(train)), np.zeros(len(train))
        daily = pd.Series(dtype=float)
        for _ in range(self.n_backfit):
            self.gbm_ = HistGradientBoostingRegressor(random_state=self.seed, **self.gbm_params)
            self.gbm_.fit(X, y - u_row - v_row)
            resid = y - self.gbm_.predict(X)

            if self.use_market:
                daily = pd.Series(resid - v_row, index=keys).groupby(level=[0, 1]).mean()
                u_row = daily.reindex(keys).to_numpy()
            if self.route_shrinkage is not None:
                g = pd.Series(resid - u_row).groupby(routes).agg(["sum", "size"])
                self.route_effect_ = g["sum"] / (g["size"] + self.route_shrinkage)
                v_row = pd.Series(routes).map(self.route_effect_).to_numpy()

        self.daily_effect_ = daily
        if self.use_market:
            counts = pd.Series(1.0, index=keys).groupby(level=[0, 1]).sum()
            self.markets_ = {}
            for s in sorted(set(seg)):
                d, n = daily.xs(s, level="segment"), counts.xs(s, level="segment").reindex(daily.xs(s, level="segment").index)
                self.markets_[s] = MarketLevelModel().fit(
                    d.index, daily_mi.reindex(d.index).to_numpy(), d.to_numpy(), weights=n.to_numpy())
        return self

    # -------------------------------------------------------------- predict
    def market_level(self, df: pd.DataFrame, daily_mi: pd.Series) -> np.ndarray:
        """Market part of the log-rate for every row of df."""
        level = np.zeros(len(df))
        if not self.use_market:
            return level
        dates, seg = pd.DatetimeIndex(df["date"]), self._segments(df)
        mi = daily_mi.reindex(dates).to_numpy()
        for s, model in self.markets_.items():
            m = seg == s
            if m.any():
                level[m] = model.predict(dates[m], mi[m])
        return level

    def predict(self, df: pd.DataFrame, daily_mi: pd.Series) -> np.ndarray:
        log_pred = self.gbm_.predict(self._X(df)) + self.market_level(df, daily_mi)
        if self.route_shrinkage is not None:
            log_pred = log_pred + route_key(df).map(self.route_effect_).fillna(0.0).to_numpy()
        return np.exp(log_pred)

    def market_summary(self) -> dict:
        return {int(s): m.summary() for s, m in self.markets_.items()}


class RatePerMileBaseline:
    """Simplest reference: distance times the median rate per mile of the truck type."""

    def fit(self, train, daily_mi=None):
        rpm = train["posted_rate"] / train["distance"]
        self.rpm_ = rpm.groupby(train["equipment_code"]).median()
        return self

    def predict(self, df, daily_mi=None):
        return (df["distance"] * df["equipment_code"].map(self.rpm_)).to_numpy()


class NaiveGBM:
    """A single boosted model that sees every column, as a standard approach would."""

    def __init__(self, extra_cols=("market_index",), use_time=False, gbm_params=None, seed=config.SEED):
        self.extra_cols, self.use_time = list(extra_cols), use_time
        self.gbm_params = gbm_params or config.GBM_PARAMS
        self.seed = seed

    def _X(self, df):
        X = static_features(df)[BASE_FEATURES]
        for c in self.extra_cols:
            X[c] = df[c].to_numpy()
        if self.use_time:
            X["t"] = (pd.DatetimeIndex(df["date"]) - pd.Timestamp(config.EPOCH)).days
            X["dow"] = pd.DatetimeIndex(df["date"]).dayofweek
        return X

    def fit(self, train, daily_mi=None):
        self.gbm_ = HistGradientBoostingRegressor(random_state=self.seed, **self.gbm_params)
        self.gbm_.fit(self._X(train), np.log(train["posted_rate"].to_numpy()))
        return self

    def predict(self, df, daily_mi=None):
        return np.exp(self.gbm_.predict(self._X(df)))
