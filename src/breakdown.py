"""Splits one prediction into the steps the model takes, for the dashboard."""
import numpy as np

from features import DISTANCE_KNOTS, EQUIPMENT, TREND_COL, WEIGHT_KNOTS


def _groups(n_columns: int) -> dict[str, slice]:
    """Column ranges of features.linear_features, in the order they are built."""
    sizes = [("Distance", 2 + len(DISTANCE_KNOTS)), ("Weight", 1 + len(WEIGHT_KNOTS)),
             ("Equipment", len(EQUIPMENT)), ("Market index", 1), ("Price trend", 1),
             ("Quarter-end effect", 2), ("Day of week", 6), ("Weight", 1)]
    out, start = {}, 0
    for name, size in sizes:
        out.setdefault(name, []).extend(range(start, start + size))
        start += size
    out["Pickup and delivery location"] = list(range(start, n_columns))
    assert out["Price trend"] == [TREND_COL]
    return out


def reference_point(model, train) -> np.ndarray:
    """Average feature row of the training data: the 'typical load' effects are measured from."""
    return model.linear._x(train).mean(axis=0)


def explain(model, row, reference: np.ndarray) -> dict:
    """`row` is a one-row cleaned frame. The factors multiply out to the model's prediction."""
    ridge = model.linear.model_
    x = model.linear._x(row)[0]
    start = float(ridge.intercept_ + ridge.coef_ @ reference)
    effects = {name: float(ridge.coef_[idx] @ (x[idx] - reference[idx]))
               for name, idx in _groups(len(x)).items()}
    boost = float(model.booster_.predict(model._x(row))[0])
    log_rpm = start + sum(effects.values()) + boost
    distance = float(row["distance"].iloc[0])
    return {
        "typical_rpm": float(np.exp(start)),
        "effects": [{"name": n, "percent": float(np.expm1(v) * 100)} for n, v in effects.items()]
        + [{"name": "LightGBM correction", "percent": float(np.expm1(boost) * 100)}],
        "ridge_rate": float(np.exp(log_rpm - boost) * distance),
        "rpm": float(np.exp(log_rpm)),
        "rate": float(np.exp(log_rpm) * distance),
    }
