# Freight Rate Prediction

Predicts the posted rate of 12,000 freight loads in Nov-Dec 2025 from 48,000 priced loads
in Jan-Oct 2025, and forecasts the rate of one fixed lane for each day of December.

## Results

Time-based validation: six rounds, each learning from the past and predicting the next two months.

| Metric | Normal loads (6-round average) | All loads (6-round average) | October only, all loads |
|---|---|---|---|
| MAE | $34.47 | $89.86 | $95.66 |
| RMSE | $49.79 | $633.06 | $646.86 |
| MAPE | 1.47% | 3.88% | 4.50% |

"All loads" includes the ~1.4% of rows with a clearly wrong price, which no model can predict.
For comparison, a single boosted model on all columns gets 2.74% MAPE on normal loads, and a
rate-per-mile baseline gets 8.29%. The October column learns from Jan-Sep only.
The final model is refit on all 48,000 priced loads before predicting the validation file.

## Files

| What | Where |
|---|---|
| Predictions | `validation_predictions.csv` |
| December chart | `scorer_results/candidate_december.png` (inputs: `december_chart_predictions.csv`) |
| Report | `reports/Freight_Rate_Report.pdf` |

## Run

Python 3.9 or newer. The four input CSVs are already in `data/`.

```bash
pip install -r requirements.txt
python run_pipeline.py        # about 2 minutes
python build_report.py        # writes reports/Freight_Rate_Report.pdf
python -m pytest -q tests
```

`python run_pipeline.py --fast` skips the validation study and reuses its last results.
The pipeline calls the supplied `score.py`, which checks both prediction files and draws the
December chart. Results are repeatable: seeds are fixed and the split is chronological.

The pipeline does the following:

1. Load the data and fix the problems listed below.
2. Flag mislabelled prices and leave them out of training.
3. Run the six-round validation for every model in the comparison.
4. Fit the final model on all priced loads.
5. Predict the 12,000 loads and the 31 December rows.
6. Draw the figures and run `score.py`.

## Approach

**Validation.** The loads to predict come after the training period, so the split is by time.
Each round trains on everything up to a cut-off (Apr 30 to Sep 30) and scores the following
two months. The last round covers only October, the final month with prices.

**quote_signal is not used.** It tracks the rate per mile on some days, mirrors it on others
and is random on the rest. The daily correlation with log distance identifies which, without
needing prices, and all 61 days of Nov-Dec are in the random group.

**Model.** `log(rate) = load part + market part + route part`

- Load part: gradient-boosted trees (scikit-learn) on distance, weight, truck type and
  coordinates. The trees never see the date.
- Market part: a 5-parameter linear formula per truck type using the daily market index, a
  quarter-end rise and a monthly trend. Prices climb over the last ~7 weeks of each quarter
  and drop back on the 1st. A formula can be extended to Nov-Dec; trees cannot.
- Route part: each route's average leftover error, shrunk towards zero when it has few loads.

The parts are fitted by taking turns (back-fitting) for three rounds.

The full formula for one load:

```
predicted rate = exp( F(load) + M(date, truck type) + R(route) )

M = a + b * market_index + c * t + d1 * r + d2 * r^2
R = sum of the route's past misses / (number of loads on the route + 1)

t = months since 2025-01-01
r = clip((50 - days left in the quarter) / 50, 0, 1)      # quarter-end ramp
```

`a, b, c, d1, d2` are learned per truck type. For Dry Van they are
-0.1896, 0.1449, 0.0060, -0.0189 and 0.0446 (all values are in the report, Table 1).

**Data problems**

| Problem | Train / validation | Fix |
|---|---|---|
| Negative weights | 292 / 145 | absolute value |
| Missing weight | 300 / 165 | median of the truck type |
| Missing market index | 374 / 249 | median of that day's loads |
| Mislabelled rates | 677 / not visible | excluded from training |
| Cities not seen in training | 8 cities, 12% of validation loads | coordinates used, not names |

## Validation results

Average error over the six rounds, normal loads only:

| Model | Error |
|---|---|
| Baseline: distance x average rate per mile | 8.29% |
| Boosted trees, no date information | 3.11% |
| Boosted trees + market index + date (standard approach) | 2.74% |
| Boosted trees + quote_signal | 2.51% |
| + market formula | 1.70% |
| + separate formula per truck type | 1.63% |
| + route adjustment | 1.56% |
| **Final model: + route-typical distance** | **1.47%** |

Hiding 8 random cities from training, loads touching them have 1.98% error against 1.44% for the rest.

## Layout

```
run_pipeline.py          entry point
build_report.py          builds the PDF report
src/freight_rate/        data cleaning, features, model, validation, figures, pipeline
experiments/             data exploration and tuning studies
tests/                   unit tests and checks on the output files
reports/                 metrics, figures and the PDF report
```

## Limitations

The Nov-Dec price level is an extrapolation. The quarter-end rise appears in three earlier
quarters with a consistent shape, so late December is the least certain part. About 12% of
validation loads involve routes unseen in training and lose the route adjustment.

## Dependencies

```
numpy>=1.26,<3
pandas>=2.0,<3
scikit-learn>=1.4,<2
matplotlib>=3.8,<4
reportlab>=4.0,<4.1   (report only)
pytest>=8,<9          (tests only)
```
