"""Figures used in the report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from . import config, regime  # noqa: E402

TEAL, ORANGE, RED, GREY, BLUE = "#064A56", "#E8833A", "#C0392B", "#8A9BA0", "#2E86AB"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": "#E3E8EA", "grid.linewidth": 0.8, "figure.dpi": 150,
})


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def validation_scheme(origins: list[str], path: Path) -> Path:
    """Timeline of the six practice rounds, plus the real exam at the bottom."""
    start, data_end = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-10-31")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    rows = [(f"Practice round {i + 1}", pd.Timestamp(o)) for i, o in enumerate(origins)]
    for i, (label, origin) in enumerate(rows):
        end = min(origin + pd.DateOffset(months=config.CV_HORIZON_MONTHS), data_end)
        ax.broken_barh([(mdates.date2num(start), (origin - start).days)], (i - 0.35, 0.7), color=TEAL)
        ax.broken_barh([(mdates.date2num(origin), (end - origin).days)], (i - 0.35, 0.7), color=ORANGE)
    y = len(rows) + 0.4
    ax.broken_barh([(mdates.date2num(start), (data_end - start).days)], (y - 0.35, 0.7), color=TEAL)
    ax.broken_barh([(mdates.date2num(data_end), 61)], (y - 0.35, 0.7), color=RED)
    ax.set_yticks(list(range(len(rows))) + [y])
    ax.set_yticklabels([r[0] for r in rows] + ["Real exam"])
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.set_xlim(mdates.date2num(start), mdates.date2num(pd.Timestamp("2025-12-31")))
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (TEAL, ORANGE, RED)]
    ax.legend(handles, ["learn from this (prices known)", "predict this, then check against real prices",
                        "predict this (prices hidden)"], ncol=3, fontsize=8, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Each practice round copies the real exam: learn from the past, predict the next two months")
    return _save(fig, path)


def model_structure(path: Path) -> Path:
    """The three parts of the model, drawn as boxes that add up to the price."""
    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 30)
    ax.axis("off")
    boxes = [
        (1, "1. The load", "distance, weight,\ntruck type, location", "boosted trees (no dates)", TEAL),
        (36, "2. The market that day", "market index, quarter-end\nrise, monthly trend", "small formula per truck type", ORANGE),
        (71, "3. The route", "does this route usually\ncost more or less?", "pulled towards average\nwhen it has few loads", BLUE),
    ]
    for x, title, what, how, colour in boxes:
        ax.add_patch(FancyBboxPatch((x, 3), 28, 24, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    facecolor="white", edgecolor=colour, linewidth=2))
        ax.text(x + 14, 23, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=colour)
        ax.text(x + 14, 16, what, ha="center", va="center", fontsize=8.5)
        ax.text(x + 14, 8, how, ha="center", va="center", fontsize=8.5, style="italic", color="#444444")
    for x, sym in ((32.5, "+"), (67.5, "+"), (102.5, "=")):
        ax.text(x, 15, sym, ha="center", va="center", fontsize=22, color=GREY)
    ax.add_patch(FancyBboxPatch((105, 8), 13, 14, boxstyle="round,pad=0.4,rounding_size=1.5",
                                facecolor=TEAL, edgecolor=TEAL))
    ax.text(111.5, 15, "predicted\nprice", ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
    return _save(fig, path)


def quote_signal_regimes(train: pd.DataFrame, valid: pd.DataFrame, path: Path) -> Path:
    fp_t, fp_v = regime.daily_fingerprint(train), regime.daily_fingerprint(valid)
    reg_t = regime.classify(fp_t)
    styles = {"leak": (RED, "training: copies the price"), "inverted": (ORANGE, "training: mirrors the price"),
              "noise": (GREY, "training: random")}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for r, (c, label) in styles.items():
        m = reg_t == r
        ax.scatter(fp_t.index[m], fp_t[m], s=12, color=c, label=label)
    ax.scatter(fp_v.index, fp_v, s=12, color=TEAL, label="Nov-Dec (to predict): random")
    ax.axvspan(valid["date"].min(), valid["date"].max(), color=TEAL, alpha=0.07)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("daily check of quote_signal\n(-0.8 and +0.8 = tracks price, 0 = random)")
    ax.set_title("quote_signal copies the price, mirrors it, or is random; in Nov-Dec it is random")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    return _save(fig, path)


def label_outliers(resid: pd.Series, path: Path, threshold: float) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.hist(resid.clip(-2.2, 2.2), bins=110, color=TEAL)
    ax.set_yscale("log")
    for s in (-threshold, threshold):
        ax.axvline(s, color=RED, ls="--", lw=1)
    ax.set_xlabel("how far a price is from what distance and truck type suggest (0 = as expected, log scale)")
    ax.set_ylabel("number of loads")
    ax.set_title("About 1.4% of prices are far off, with a clear gap before normal ones")
    return _save(fig, path)


def market_level(model, daily_mi: pd.Series, path: Path) -> Path:
    names = {0: "Dry Van", 1: "Flatbed", 2: "Reefer"}
    pct = lambda x: (np.exp(x) - 1) * 100  # noqa: E731
    fig, axes = plt.subplots(3, 1, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, (seg, mk) in zip(axes, sorted(model.markets_.items())):
        eff = model.daily_effect_.xs(seg, level="segment")
        horizon = pd.date_range(eff.index.min(), "2025-12-31")
        fitted = pd.Series(mk.predict(horizon, daily_mi.reindex(horizon).to_numpy()), index=horizon)
        ax.scatter(eff.index, pct(eff), s=8, color=GREY, label="observed (daily average)")
        ax.plot(fitted.index, pct(fitted), color=TEAL, lw=1.5, label="market formula")
        ax.axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color=ORANGE, alpha=0.1,
                   label="Nov-Dec (to predict)")
        for q in ("2025-04-01", "2025-07-01", "2025-10-01"):
            ax.axvline(pd.Timestamp(q), color=BLUE, ls=":", lw=1)
        ax.set_ylabel(f"{names[seg]}\nprice vs average (%)")
    axes[0].set_title("Prices rise toward every quarter-end and drop back on the 1st (dotted lines)")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    return _save(fig, path)


def cv_comparison(mape: pd.Series, path: Path) -> Path:
    """Average error of every model; mape is indexed by model name."""
    t = mape.sort_values(ascending=False)
    colours = [TEAL if n.startswith("Final") else (RED if "quote_signal" in n else GREY) for n in t.index]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.barh(t.index, t.values, color=colours)
    for i, v in enumerate(t.values):
        ax.text(v + 0.08, i, f"{v:.2f}%", va="center", fontsize=9)
    ax.set_xlabel("average error when predicting future months (lower is better)")
    ax.set_title("Each added idea lowers the error; the final model is the lowest")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, t.max() * 1.12)
    return _save(fig, path)


def fold_comparison(folds: dict[str, list[float]], origins: list[str], path: Path) -> Path:
    """Error in each of the six practice rounds for three models."""
    pick = lambda key: next(name for name in folds if key in name)  # noqa: E731
    series = [("Standard approach", pick("standard approach"), GREY),
              ("Boosted trees + quote_signal", pick("quote_signal"), RED),
              ("Final model", pick("Final"), TEAL)]
    labels = []
    for o in origins:
        o = pd.Timestamp(o)
        first, last = o + pd.Timedelta(days=1), min(o + pd.DateOffset(months=config.CV_HORIZON_MONTHS), pd.Timestamp("2025-10-31"))
        labels.append(first.strftime("%b") if first.month == last.month else f"{first.strftime('%b')}-{last.strftime('%b')}")
    x = np.arange(len(origins))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for k, (label, name, colour) in enumerate(series):
        ax.bar(x + (k - 1) * 0.27, folds[name], 0.27, color=colour, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Round {i + 1}\npredicting {lab}" for i, lab in enumerate(labels)], fontsize=8)
    ax.set_ylabel("average error (%)")
    ax.set_title("The final model has the lowest error in every one of the six rounds")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(max(folds[name]) for _, name, _ in series) * 1.18)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper right")
    return _save(fig, path)


def december_breakdown(dec: pd.DataFrame, model, daily_mi: pd.Series, path: Path) -> Path:
    """Split the December curve into its weekly cycle, quarter-end rise and trend."""
    dates = pd.DatetimeIndex(dec["date"])
    mi = daily_mi.reindex(dates).to_numpy()
    mk = model.markets_[int(dec["equipment_code"].iloc[0])]
    c = dict(zip(mk.names_, mk.coef_))
    dtq = np.array([(pd.Timestamp("2025-12-31") - d).days for d in dates], dtype=float)
    ramp = np.clip((config.RAMP_WINDOW_DAYS - dtq) / config.RAMP_WINDOW_DAYS, 0, 1)
    parts = {
        "market index (weekly cycle)": c["market_index"] * (mi - mi.mean()),
        "quarter-end rise": c["ramp"] * ramp + c["ramp_sq"] * ramp**2,
        "monthly trend": c["trend_per_month"] * (dates - dates[0]).days.to_numpy() / 30.4375,
    }
    total = sum(parts.values())
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for (k, v), col in zip(parts.items(), (BLUE, ORANGE, GREY)):
        ax.plot(dates, (np.exp(v - v[0]) - 1) * 100, label=k, color=col)
    ax.plot(dates, (np.exp(total - total[0]) - 1) * 100, color=TEAL, lw=2, label="all three together")
    ax.set_ylabel("% change since Dec 1")
    ax.set_title("What shapes the December curve (Dry Van)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=8, frameon=False)
    return _save(fig, path)
