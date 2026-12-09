"""Fast unit tests on synthetic data (no dependence on the real CSVs)."""
import numpy as np
import pandas as pd
import pytest

from freight_rate import config, data, regime
from freight_rate.market import MarketLevelModel, days_to_quarter_end
from freight_rate.validation import regression_metrics


def test_days_to_quarter_end():
    d = pd.to_datetime(["2025-03-31", "2025-03-01", "2025-12-31", "2025-10-01"])
    assert days_to_quarter_end(d).tolist() == [0, 30, 0, 91]


def test_market_model_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2025-01-01", "2025-10-31")
    mi = rng.normal(1, 0.1, len(dates))
    truth = MarketLevelModel(ridge=0).fit(dates, mi, np.zeros(len(dates)))  # builds the design
    X = truth._design(dates, mi)
    beta = np.array([-0.19, 0.14, 0.006, -0.02, 0.05])
    y = np.einsum("ij,j->i", X, beta) + rng.normal(0, 0.002, len(dates))
    fit = MarketLevelModel().fit(dates, mi, y)
    assert np.allclose(fit.coef_, beta, atol=0.01)


def test_market_model_extrapolates_quarter_end_ramp_into_unseen_months():
    rng = np.random.default_rng(1)
    train_dates = pd.date_range("2025-01-01", "2025-10-31")
    new_dates = pd.date_range("2025-11-01", "2025-12-31")
    mi = pd.Series(1.0, index=train_dates.union(new_dates))
    m = MarketLevelModel()
    beta = np.array([0.0, 0.1, 0.0, 0.0, 0.08])
    y_all = np.einsum("ij,j->i", m._design(mi.index, mi.to_numpy()), beta)
    m.fit(train_dates, mi[train_dates], pd.Series(y_all, index=mi.index)[train_dates])
    pred = m.predict(new_dates, mi[new_dates])
    assert np.abs(pred - pd.Series(y_all, index=mi.index)[new_dates]).max() < 1e-3
    assert pred[-1] > pred[0]  # December ends higher: the ramp is being extrapolated


def test_regime_fingerprint_separates_leak_inverted_noise():
    rng = np.random.default_rng(2)
    rows = []
    for day, kind in zip(pd.date_range("2025-01-01", periods=3), ["leak", "inverted", "noise"]):
        dist = rng.uniform(100, 2500, 400)
        rpm = 6 * dist ** -0.3
        qs = {"leak": rpm, "inverted": 4.12 - rpm, "noise": rng.normal(2, 1, 400)}[kind]
        rows.append(pd.DataFrame({"date": day, "distance": dist, "quote_signal": qs}))
    got = regime.classify(regime.daily_fingerprint(pd.concat(rows)))
    assert got.tolist() == ["leak", "inverted", "noise"]


def _toy_train(n=3000, outlier_frac=0.02, seed=3):
    rng = np.random.default_rng(seed)
    dist = rng.uniform(80, 2500, n)
    rpm = np.exp(2.0 - 0.35 * np.log(dist) + rng.normal(0, 0.03, n)) * 4
    rate = rpm * dist
    bad = rng.random(n) < outlier_frac
    rate[bad] *= rng.choice([3.4, 0.28], bad.sum())
    return pd.DataFrame({"distance": dist, "posted_rate": rate, "equipment_code": rng.integers(0, 3, n)}), bad


def test_label_outlier_detector_finds_planted_errors():
    df, bad = _toy_train()
    flagged = data.flag_label_outliers(df).to_numpy()
    assert flagged[bad].mean() > 0.97          # recall
    assert flagged[~bad].mean() < 0.01         # false positives


def test_regression_metrics_known_values():
    m = regression_metrics(np.array([100.0, 200.0]), np.array([110.0, 180.0]))
    assert m["MAPE_%"] == pytest.approx(10.0)
    assert m["MAE_$"] == pytest.approx(15.0)
    assert m["bias_%"] == pytest.approx(0.0, abs=1e-9)  # +10% and -10% cancel


def test_config_cv_origins_precede_validation_period():
    assert max(pd.Timestamp(o) for o in config.CV_ORIGINS) < pd.Timestamp("2025-11-01")
