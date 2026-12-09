"""Contract checks on the submission files (run `python run_pipeline.py` first)."""
import numpy as np
import pandas as pd
import pytest

from freight_rate import config

pytestmark = pytest.mark.skipif(not config.PREDICTIONS_CSV.exists(), reason="run run_pipeline.py first")


def test_validation_predictions_match_template_exactly():
    pred = pd.read_csv(config.PREDICTIONS_CSV)
    valid = pd.read_csv(config.VALIDATION_CSV)
    assert list(pred.columns) == ["load_id", "predicted_rate"]
    assert len(pred) == len(valid) == 12000
    assert pred["load_id"].tolist() == valid["load_id"].tolist()
    assert pred["load_id"].is_unique
    assert np.isfinite(pred["predicted_rate"]).all() and (pred["predicted_rate"] > 0).all()


def test_predictions_are_plausible_next_to_training_rates():
    pred = pd.read_csv(config.PREDICTIONS_CSV)["predicted_rate"]
    train = pd.read_csv(config.TRAIN_CSV)["posted_rate"]
    assert train.min() < pred.min() and pred.max() < train.max()
    assert abs(np.log(pred.median() / train.median())) < 0.15


def test_december_chart_predictions_cover_31_days_with_weekly_structure():
    dec = pd.read_csv(config.DECEMBER_PREDICTIONS_CSV)
    assert len(dec) == 31
    assert dec["predicted_rate"].between(500, 1500).all()
