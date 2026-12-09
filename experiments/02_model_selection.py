"""Model-selection studies behind the design choices (all with rolling-origin CV).

The headline ladder (static GBM -> ... -> final) lives in the pipeline
(``python run_pipeline.py``). This script holds the secondary studies:

  A. lane-effect shrinkage k  (k small = trust a lane's own history more)
  B. quarter-ramp window
  C. boosted-model capacity
  D. monotonic constraints on distance / weight
  E. one market model vs one per equipment

Results are written to reports/model_selection.csv; the chosen setting for each
study is whatever minimises the clean out-of-time MAPE below.

Run:  python experiments/02_model_selection.py      (~15-20 min)
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from freight_rate import config, data, features, validation  # noqa: E402
from freight_rate.model import FreightRateModel  # noqa: E402

train, valid = data.load_raw()
train, valid, _ = data.clean_features(train, valid)
outlier = data.flag_label_outliers(train)
daily_mi = features.daily_market_index(train, valid)
rows = []


def run(study, label, make):
    cv = validation.rolling_origin_cv(train, outlier, daily_mi, make)
    s = validation.summarise(cv).loc["clean"]
    folds = cv[cv.scope == "clean"]["MAPE_%"].round(3).tolist()
    print(f"[{study}] {label:44s} MAPE {s['MAPE_%']:.3f}  RMSE {s['RMSE_$']:.1f}  folds {folds}", flush=True)
    rows.append({"study": study, "setting": label, **s.to_dict()})


for k in (0.25, 0.5, 1, 3, 6):
    run("A", f"lane shrinkage k={k}", lambda k=k: FreightRateModel(route_shrinkage=k))
run("A", "no lane effect", lambda: FreightRateModel(route_shrinkage=None))

default_window = config.RAMP_WINDOW_DAYS
for w in (30, 50, 60):
    config.RAMP_WINDOW_DAYS = w
    run("B", f"ramp window {w} days", lambda: FreightRateModel())
config.RAMP_WINDOW_DAYS = default_window

for label, upd in {"default (leaves 31, min leaf 30)": {}, "leaves 15": dict(max_leaf_nodes=15),
                   "leaves 63": dict(max_leaf_nodes=63)}.items():
    run("C", label, lambda u=upd: FreightRateModel(gbm_params={**config.GBM_PARAMS, **u}))

mono = [1 if f in ("route_distance_mean", "weight") else 0 for f in features.STATIC_FEATURES]
run("D", "monotonic distance & weight", lambda: FreightRateModel(gbm_params={**config.GBM_PARAMS, "monotonic_cst": mono}))

run("E", "shared market model", lambda: FreightRateModel(market_by=None))
run("E", "market model per equipment (default)", lambda: FreightRateModel())

out = config.REPORTS_DIR / "model_selection.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print("saved", out)
