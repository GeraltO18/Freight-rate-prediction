"""Check on the quote_signal column.

In the training data quote_signal behaves in three different ways:

    leak      it tracks the rate per mile
    inverted  it mirrors the rate per mile
    noise     it is unrelated to the rate

A model trained on it would break as soon as the behaviour changes. The behaviour can
be read without prices from the daily correlation between quote_signal and log
distance, which is about -0.8, +0.8 and 0 in the three cases. Every validation day
comes out as noise, so the column is dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_fingerprint(df: pd.DataFrame) -> pd.Series:
    """Daily correlation of quote_signal with log distance (needs no prices)."""
    log_d = np.log(df["distance"])
    return (
        df.assign(_ld=log_d)
        .groupby("date")
        .apply(lambda g: np.corrcoef(g["quote_signal"], g["_ld"])[0, 1], include_groups=False)
        .rename("qs_distance_corr")
    )


def classify(fingerprint: pd.Series, tol: float = 0.4) -> pd.Series:
    """Label each day: leak (corr < -tol), inverted (corr > +tol) or noise."""
    return pd.Series(
        np.where(fingerprint < -tol, "leak", np.where(fingerprint > tol, "inverted", "noise")),
        index=fingerprint.index, name="regime",
    )


def leakage_table(train: pd.DataFrame) -> pd.DataFrame:
    """Rank correlation of quote_signal with rate per mile, by regime.

    Spearman is used because the mislabelled rates distort Pearson."""
    regime = classify(daily_fingerprint(train))
    work = train.assign(rpm=train["posted_rate"] / train["distance"], regime=train["date"].map(regime))
    rows = []
    for r in ("leak", "inverted", "noise"):
        g = work[work.regime == r]
        rows.append({
            "regime": r,
            "days": int(regime.eq(r).sum()),
            "loads": len(g),
            "spearman(quote_signal, rate_per_mile)": round(float(g["quote_signal"].corr(g["rpm"], method="spearman")), 3),
        })
    return pd.DataFrame(rows)
