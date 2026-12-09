"""Full pipeline: clean data, validate, fit, predict, score, draw figures.

    python run_pipeline.py            # full run, about 2 minutes
    python run_pipeline.py --fast     # skip the validation study
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time

import pandas as pd

from . import config, data, features, figures, regime, validation
from .model import FreightRateModel, NaiveGBM, RatePerMileBaseline

log = logging.getLogger("freight_rate")


def make_final_model() -> FreightRateModel:
    return FreightRateModel()


PLAIN = features.BASE_FEATURES                       # raw per-load distance, no index deviation
WITH_INDEX_DEV = PLAIN + ["mi_dev"]
EQUIPMENT_NAMES = {v: k for k, v in config.EQUIPMENT_CODES.items()}

# Models compared in validation. Each row after the baselines adds one idea.
CV_VARIANTS = {
    "Baseline: distance x average rate per mile": RatePerMileBaseline,
    "Boosted trees, no date information": lambda: FreightRateModel(use_market=False, route_shrinkage=None, features=PLAIN),
    "Boosted trees + market index + date (standard approach)": lambda: NaiveGBM(("market_index",), use_time=True),
    "Boosted trees + quote_signal": lambda: NaiveGBM(("quote_signal",)),
    "+ market formula (index, quarter-end rise, trend)": lambda: FreightRateModel(market_by=None, route_shrinkage=None, features=PLAIN),
    "+ separate formula per truck type": lambda: FreightRateModel(route_shrinkage=None, features=PLAIN),
    "+ route adjustment": lambda: FreightRateModel(features=WITH_INDEX_DEV),
    "Final model: + route-typical distance": make_final_model,
}


def build_december_frame(template: pd.DataFrame, train: pd.DataFrame, valid: pd.DataFrame, daily_mi: pd.Series) -> pd.DataFrame:
    """Build model features for the 31 December rows of the fixed lane.

    City coordinates come from the data. The market index of each December day is the
    median over that day's loads in validation.csv (a feature, not a price). mi_dev is
    0 because a single lane has no load-level offset."""
    both = pd.concat([train, valid])
    pick = both.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    deliv = both.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    df = template.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.join(pick, on="pickup").join(deliv, on="delivery")
    df["equipment_code"] = df["equipment"].map(config.EQUIPMENT_CODES)
    df["market_index"] = daily_mi.reindex(df["date"]).to_numpy()
    df["mi_dev"] = 0.0
    # typical distance of the lane = mean distance of its loads (features only)
    route_mean = both.assign(route=both.pickup + ">" + both.delivery).groupby("route")["route_distance_mean"].first()
    df["route_distance_mean"] = (df["pickup"] + ">" + df["delivery"]).map(route_mean)
    df["distance_dev"] = df["distance"] / df["route_distance_mean"] - 1
    needed = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "equipment_code", "market_index", "weight",
              "distance", "route_distance_mean", "distance_dev"]
    assert df[needed].notna().all().all(), "December features incomplete"
    return df


def run_scorer(predictions_csv, december_csv) -> str:
    cmd = [sys.executable, str(config.ROOT / "score.py"), "--predictions", str(predictions_csv),
           "--december-predictions", str(december_csv), "--output-dir", str(config.SCORER_DIR)]
    env = {**os.environ, "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR", str(config.ROOT / ".mplconfig"))}
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=config.ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"score.py failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast", action="store_true", help="skip the cross-validation study")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    t0 = time.time()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics: dict = {}
    metrics_path = config.REPORTS_DIR / "metrics.json"
    previous = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    # ---------------------------------------------------------------- data
    train_raw, valid_raw = data.load_raw()
    train, valid, cleaning = data.clean_features(train_raw, valid_raw)
    resid = data.robust_log_residuals(train)
    outlier = resid.abs() >= config.OUTLIER_LOG_THRESHOLD
    daily_mi = features.daily_market_index(train, valid)
    metrics["data"] = {"train_rows": len(train), "validation_rows": len(valid),
                       "train_period": [str(train.date.min().date()), str(train.date.max().date())],
                       "validation_period": [str(valid.date.min().date()), str(valid.date.max().date())],
                       "label_outliers": int(outlier.sum()),
                       "unseen_cities_in_validation": sorted((set(valid.pickup) | set(valid.delivery)) - (set(train.pickup) | set(train.delivery))),
                       **cleaning.counts}
    log.info("data: %s", metrics["data"])

    # ------------------------------------------------- quote_signal regimes
    leak = regime.leakage_table(train)
    val_regimes = regime.classify(regime.daily_fingerprint(valid)).value_counts().to_dict()
    metrics["quote_signal"] = {"regimes_in_train": leak.to_dict("records"), "regimes_in_validation_days": val_regimes}
    log.info("quote_signal regimes in validation: %s (excluded from the model)", val_regimes)

    # ------------------------------------------------------------ validate
    if not args.fast:
        rows, per_fold = {}, {}
        for name, make in CV_VARIANTS.items():
            cv = validation.rolling_origin_cv(train, outlier, daily_mi, make)
            s = validation.summarise(cv)
            rows[name] = {**s.loc["clean"].add_suffix("_clean").to_dict(), **s.loc["all"].add_suffix("_all").to_dict()}
            per_fold[name] = cv[cv.scope == "clean"]["MAPE_%"].round(3).tolist()
            log.info("CV | %-50s clean MAPE %.3f | folds %s", name, rows[name]["MAPE_%_clean"], per_fold[name])
            if name.startswith("Final"):
                final_last = cv[cv.origin == cv.origin.max()].set_index("scope")
                metrics["last_fold_final"] = {
                    "origin": str(cv.origin.max()),
                    **{col: round(float(final_last.loc["all", col]), 2) for col in ("MAPE_%", "MAE_$", "RMSE_$")},
                    "MAPE_%_clean": round(float(final_last.loc["clean", "MAPE_%"]), 2)}
        cv_table = pd.DataFrame(rows).T
        cv_table.to_csv(config.REPORTS_DIR / "cv_results.csv")
        metrics["cv"] = {"table": cv_table.round(3).to_dict("index"), "folds_clean_mape": per_fold,
                         "origins": config.CV_ORIGINS, "horizon_months": config.CV_HORIZON_MONTHS}
        metrics["unseen_city_check"] = validation.unseen_city_check(train, outlier, daily_mi, make_final_model)
        log.info("unseen-city check: %s", metrics["unseen_city_check"])


    else:  # --fast: reuse the validation results of the last full run
        for key in ("cv", "unseen_city_check", "last_fold_final"):
            if key in previous:
                metrics[key] = previous[key]

    # ------------------------------------------------------------ final fit
    final = make_final_model().fit(train[~outlier], daily_mi)
    metrics["final_model"] = {"market_level_coefficients": {EQUIPMENT_NAMES[k]: {n: float(c) for n, c in v.items()} for k, v in final.market_summary().items()},
                              "lane_effects_learned": int(len(final.route_effect_)),
                              "training_rows_used": int((~outlier).sum())}
    for name, coefs in metrics["final_model"]["market_level_coefficients"].items():
        log.info("market level | %-8s %s", name, {k: round(v, 4) for k, v in coefs.items()})

    # ----------------------------------------------- validation predictions
    template = pd.read_csv(config.VALIDATION_TEMPLATE_CSV)
    assert set(template.load_id) == set(valid.load_id) and len(template) == len(valid)
    pred = pd.Series(final.predict(valid, daily_mi), index=valid.load_id)
    out = template[["load_id"]].assign(predicted_rate=pred.reindex(template.load_id).round(2).to_numpy())
    assert out.predicted_rate.notna().all() and (out.predicted_rate > 0).all()
    out.to_csv(config.PREDICTIONS_CSV, index=False)
    metrics["validation_predictions"] = out.predicted_rate.describe().round(2).to_dict()
    log.info("wrote %s (%d rows)", config.PREDICTIONS_CSV.name, len(out))

    # ------------------------------------------------------ December chart
    dec_template = pd.read_csv(config.DECEMBER_CSV)
    dec = build_december_frame(dec_template, train, valid, daily_mi)
    dec["predicted_rate"] = final.predict(dec, daily_mi).round(2)
    dec_out = dec_template.copy()
    dec_out["predicted_rate"] = dec["predicted_rate"].to_numpy()
    dec_out.to_csv(config.DECEMBER_PREDICTIONS_CSV, index=False)
    metrics["december"] = {"min": float(dec.predicted_rate.min()), "max": float(dec.predicted_rate.max()),
                           "first_day": float(dec.predicted_rate.iloc[0]), "last_day": float(dec.predicted_rate.iloc[-1])}

    # ------------------------------------------------------------- figures
    figures.validation_scheme(config.CV_ORIGINS, config.FIGURES_DIR / "validation_scheme.png")
    figures.model_structure(config.FIGURES_DIR / "model_structure.png")
    figures.quote_signal_regimes(train, valid, config.FIGURES_DIR / "quote_signal_regimes.png")
    figures.label_outliers(resid, config.FIGURES_DIR / "label_outliers.png", config.OUTLIER_LOG_THRESHOLD)
    figures.market_level(final, daily_mi, config.FIGURES_DIR / "market_level.png")
    figures.december_breakdown(dec, final, daily_mi, config.FIGURES_DIR / "december_breakdown.png")
    if "cv" in metrics:
        cv_means = pd.DataFrame(metrics["cv"]["table"]).T["MAPE_%_clean"]
        figures.cv_comparison(cv_means, config.FIGURES_DIR / "cv_comparison.png")
        figures.fold_comparison(metrics["cv"]["folds_clean_mape"], config.CV_ORIGINS, config.FIGURES_DIR / "fold_comparison.png")

    # -------------------------------------------------------------- scorer
    log.info("score.py: %s", run_scorer(config.PREDICTIONS_CSV, config.DECEMBER_PREDICTIONS_CSV).replace("\n", " | "))

    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    log.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
