"""Checks the parts that would quietly produce wrong numbers if they broke.

    pip install pytest && pytest
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import bundle  # noqa: E402
import serve  # noqa: E402
from data import DATA_DIR, Cleaner, daily_market_index, load  # noqa: E402
from models import OUTLIER_THRESHOLD, log_rpm, outlier_mask  # noqa: E402

needs_data = pytest.mark.skipif(not (DATA_DIR / "train_test.csv").is_file(),
                                reason="CSV files are not in data/")
needs_model = pytest.mark.skipif(not bundle.ARTIFACT.is_file(),
                                 reason="run python src/export_model.py first")


def frame(**overrides) -> pd.DataFrame:
    row = {"date": pd.Timestamp("2025-06-02"), "pickup": "Lexington", "delivery": "Fort Wayne",
           "distance": 360.0, "equipment": "Dry Van", "weight": 32000.0, "market_index": 1.0,
           "pickup_lat": 36.99, "pickup_lon": -85.0, "delivery_lat": 41.32, "delivery_lon": -85.36}
    return pd.DataFrame([{**row, **overrides}])


@pytest.fixture(scope="session")
def model():
    return bundle.read()


# ---------------------------------------------------------------- cleaning

def fitted_cleaner() -> Cleaner:
    train = pd.concat([frame(equipment=e, weight=w)
                       for e in ("Dry Van", "Reefer", "Flatbed") for w in (20000.0, 40000.0)])
    return Cleaner().fit(train)


@pytest.mark.parametrize("given, expected", [(-32000.0, 32000.0), (32000.0, 32000.0)])
def test_negative_weight_is_a_sign_error(given, expected):
    out = fitted_cleaner().transform(frame(weight=given), pd.Series({pd.Timestamp("2025-06-02"): 1.0}))
    assert out["weight"].iloc[0] == expected


def test_missing_values_are_filled():
    market = pd.Series({pd.Timestamp("2025-06-02"): 1.23})
    out = fitted_cleaner().transform(frame(weight=np.nan, market_index=np.nan), market)
    assert out["weight"].iloc[0] == 30000.0          # median of the training weights
    assert out["market_index"].iloc[0] == 1.23       # that day's market level
    assert out["weight_missing"].iloc[0] == 1.0      # and the gap is flagged
    assert out.notna().all().all()


def test_cleaner_survives_a_save_and_load():
    original = fitted_cleaner()
    restored = Cleaner.restore(original.state())
    market = pd.Series({pd.Timestamp("2025-06-02"): 1.0})
    pd.testing.assert_frame_equal(original.transform(frame(), market),
                                  restored.transform(frame(), market))


# ---------------------------------------------------------------- the model

@needs_data
def test_outlier_filter_catches_the_corrupted_labels():
    train = load("train_test.csv").head(6000)
    clean = Cleaner().fit(train).transform(train, daily_market_index(train))
    flagged = outlier_mask(clean)
    assert 0.005 < flagged.mean() < 0.03, "expected roughly 1 in 70 labels to be corrupted"
    # Everything flagged really is far from its expected price, and nothing kept is.
    rpm = np.exp(log_rpm(clean))
    assert rpm[flagged].min() / rpm[~flagged].min() > 0 and flagged.sum() > 0
    typical = np.median(np.log(rpm[~flagged]))
    assert np.abs(np.log(rpm[flagged]) - typical).min() > OUTLIER_THRESHOLD


@needs_model
def test_saved_model_reproduces_the_submitted_december_rates(model):
    december = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")
    for _, row in december.head(5).iterrows():
        result = serve.predict(model, {"pickup": row.pickup, "delivery": row.delivery,
                                       "equipment": row.equipment, "date": row.date,
                                       "weight": row.weight, "distance": row.distance})
        assert result["rate"] == pytest.approx(row.predicted_rate, abs=0.01)


@needs_model
def test_a_longer_load_costs_more_but_less_per_mile(model):
    short = serve.predict(model, {"pickup": "Lexington", "delivery": "Fort Wayne",
                                  "equipment": "Dry Van", "date": "2025-12-15", "distance": 360})
    long = serve.predict(model, {"pickup": "Lexington", "delivery": "Fort Wayne",
                                 "equipment": "Dry Van", "date": "2025-12-15", "distance": 1800})
    assert long["rate"] > short["rate"]
    assert long["rpm"] < short["rpm"]


@needs_model
def test_the_explanation_adds_up_to_the_prediction(model):
    result = serve.predict(model, {"pickup": "Dallas", "delivery": "Boston", "equipment": "Reefer",
                                   "date": "2025-11-20", "weight": 25000, "distance": 1800})
    factors = np.prod([1 + e["percent"] / 100 for e in result["effects"]])
    assert result["typical_rpm"] * factors == pytest.approx(result["rpm"], rel=1e-9)
    assert result["rpm"] * result["distance"] == pytest.approx(result["rate"], rel=1e-9)


@needs_model
def test_missing_inputs_are_filled_in_and_reported(model):
    result = serve.predict(model, {"pickup": "Chicago", "delivery": "Dallas", "equipment": "Reefer",
                                   "date": "2025-11-05", "weight": "", "distance": ""})
    assert result["rate"] > 0
    assert any("Distance not given" in s for s in result["steps"])
    assert any("Weight missing" in s for s in result["steps"])
    assert any("Chicago not in the training data" in s for s in result["steps"])


@needs_model
@pytest.mark.parametrize("payload, message", [
    ({"pickup": "Nowhere", "delivery": "Dallas"}, "from the list"),
    ({"pickup": "Dallas", "delivery": "Dallas"}, "different cities"),
    ({"pickup": "Dallas", "delivery": "Boston", "equipment": "Hovercraft"}, "equipment"),
    ({"pickup": "Dallas", "delivery": "Boston", "equipment": "Reefer", "date": "2026-02-01"}, "2025"),
    ({"pickup": "Dallas", "delivery": "Boston", "equipment": "Reefer", "date": "2025-02-01",
      "distance": "ten"}, "must be a number"),
    ({"pickup": "Dallas", "delivery": "Boston", "equipment": "Reefer", "date": "2025-02-01",
      "distance": 99999}, "between"),
])
def test_bad_input_is_refused_with_a_readable_message(model, payload, message):
    with pytest.raises(ValueError, match=message):
        serve.predict(model, payload)


# ---------------------------------------------------------------- the submission

@pytest.mark.skipif(not (ROOT / "outputs" / "validation_predictions.csv").is_file(),
                    reason="run python src/predict.py first")
def test_submission_file_passes_the_assessment_scorer():
    sys.path.insert(0, str(ROOT))
    import score

    predictions = pd.read_csv(ROOT / "outputs" / "validation_predictions.csv")
    score.validate_predictions(predictions)  # raises SystemExit if anything is wrong
    score.validate_december(pd.read_csv(DATA_DIR / "december_chart_inputs.csv"))


def test_rate_limiter_lets_a_burst_through_then_stops_it():
    limiter = serve.RateLimiter(limit=3, window=60)
    assert [limiter.allow("1.2.3.4") for _ in range(4)] == [True, True, True, False]
    assert limiter.allow("5.6.7.8"), "a different visitor is unaffected"
