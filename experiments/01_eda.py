"""Exploratory data analysis: the findings that shaped the model.

Run:  python experiments/01_eda.py
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from freight_rate import config, data, features, regime  # noqa: E402

pd.set_option("display.width", 160)
raw_train, raw_valid = data.load_raw()


def section(title):
    print(f"\n{'=' * 8} {title} {'=' * 8}")


section("1. Shape and the shape of the problem")
print(f"train {raw_train.shape}  {raw_train.date.min().date()} -> {raw_train.date.max().date()}")
print(f"valid {raw_valid.shape}  {raw_valid.date.min().date()} -> {raw_valid.date.max().date()}  (the future: the split must be by time)")
print(f"distance vs rate correlation: {raw_train.distance.corr(raw_train.posted_rate):.3f}")

section("2. Data-quality issues")
w = raw_train.weight
print(f"missing weight: {w.isna().sum()} | negative weight: {(w < 0).sum()} "
      f"(|negative| has the same distribution -> sign error) | clipped at 47,500: {(w.abs() == 47500).sum()}")
print(f"missing market_index: train {raw_train.market_index.isna().sum()}, valid {raw_valid.market_index.isna().sum()}")
train, valid, report = data.clean_features(raw_train, raw_valid)
resid = data.robust_log_residuals(train)
out = resid.abs() >= config.OUTLIER_LOG_THRESHOLD
print(f"label outliers: {out.sum()} ({out.mean():.2%}); multipliers: high ~x{np.exp(resid[resid > 0.4].median()):.2f}, "
      f"low ~x{np.exp(resid[resid < -0.4].median()):.2f}; loads inside |log|<0.4 but >0.25: {((resid.abs() > 0.25) & ~out).sum()} (gap)")
unseen = (set(valid.pickup) | set(valid.delivery)) - (set(train.pickup) | set(train.delivery))
share = (valid.pickup.isin(unseen) | valid.delivery.isin(unseen)).mean()
print(f"cities in validation never seen in training: {sorted(unseen)} -> {share:.1%} of validation loads")
rt = lambda d: d.pickup + ">" + d.delivery  # noqa: E731
print(f"validation loads on lanes never seen in training: {(~rt(valid).isin(set(rt(train)))).mean():.1%}")

section("3. quote_signal: leak / inverted leak / noise")
print(regime.leakage_table(train).to_string(index=False))
fp = regime.daily_fingerprint(valid)
print(f"validation days by regime (label-free fingerprint): {regime.classify(fp).value_counts().to_dict()}  "
      f"max |corr| = {fp.abs().max():.2f}  -> quote_signal is noise for the loads to be priced")

section("4. Static structure: rate per mile by equipment x distance")
clean = train[~out].assign(rpm=lambda d: d.posted_rate / d.distance)
print(clean.pivot_table(index=pd.cut(clean.distance, [0, 150, 300, 600, 1200, 2400, 4000]),
                        columns="equipment", values="rpm", aggfunc="median", observed=True).round(2))
print("weight effect (rel. rate per mile by weight band):")
rel = clean.assign(wb=pd.cut(clean.weight, [0, 20e3, 30e3, 40e3, 50e3]))
print(rel.groupby("wb", observed=True).rpm.median().round(3).to_dict())

section("5. Market level (the date-dependent part)")
mi = features.daily_market_index(train, valid)
dow = mi.groupby(mi.index.dayofweek).mean().round(3)
print("market_index by weekday (Mon..Sun):", dow.tolist())
print("market_index Nov-Dec (validation) mean/range:", round(mi["2025-11":].mean(), 3), round(mi["2025-11":].min(), 3), round(mi["2025-11":].max(), 3),
      "| inside the training range", round(mi[:"2025-10"].min(), 3), "-", round(mi[:"2025-10"].max(), 3))
print("-> see reports/figures/market_level.png: after removing static structure, the daily level is\n"
      "   0.14*market_index + a quarter-end ramp (+3..8%, resets on the 1st) + ~0.6%/month trend.")
print("-> day-of-week effect in the *rate* is entirely the market_index weekday cycle (no separate dow term needed).")
