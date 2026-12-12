"""Feature engineering. The target is log(rate per mile); see README for the reasoning."""
import numpy as np
import pandas as pd

ORIGIN = pd.Timestamp("2025-01-01")
EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
DISTANCE_KNOTS = [150, 250, 350, 500, 700, 900, 1200, 1600, 2000, 2500]
WEIGHT_KNOTS = [15000, 20000, 25000, 30000, 35000, 40000, 45000]
# Column index of the trend term in linear_features:
# log distance, 1/distance, distance hinges, weight, weight hinges, equipment, market
TREND_COL = 2 + len(DISTANCE_KNOTS) + 1 + len(WEIGHT_KNOTS) + len(EQUIPMENT) + 1


def calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Time features that stay meaningful for unseen future months."""
    d = df["date"]
    quarter_end = (d.dt.month % 3 == 0).astype(float)
    return pd.DataFrame(
        {
            "trend": (d - ORIGIN).dt.days / 30.0,
            "quarter_end_month": quarter_end,
            "quarter_end_ramp": quarter_end * (d.dt.day - 1) / (d.dt.days_in_month - 1),
            "day_of_week": d.dt.dayofweek,
        },
        index=df.index,
    )


def linear_features(df: pd.DataFrame, cities: list[str]) -> np.ndarray:
    """Design matrix for the ridge model: hinge splines, calendar terms and city effects."""
    cal = calendar(df)
    dist = df["distance"].to_numpy(float)
    weight = df["weight"].to_numpy(float)
    cols = [np.log(dist), 100.0 / dist]
    cols += [np.maximum(dist - k, 0) / 1000 for k in DISTANCE_KNOTS]
    cols += [weight / 1e4]
    cols += [np.maximum(weight - k, 0) / 1e4 for k in WEIGHT_KNOTS]
    cols += [(df["equipment"] == e).to_numpy(float) for e in EQUIPMENT]
    cols += [df["market_daily"].to_numpy(float)]
    cols += [cal["trend"].to_numpy(float), cal["quarter_end_month"].to_numpy(float),
             cal["quarter_end_ramp"].to_numpy(float)]
    cols += [(cal["day_of_week"] == i).to_numpy(float) for i in range(6)]
    cols += [df["weight_missing"].to_numpy(float)]
    # Smooth function of location, so that cities absent from training still get a sensible effect.
    for side in ("pickup", "delivery"):
        lat = (df[f"{side}_lat"].to_numpy(float) - 35) / 10
        lon = (df[f"{side}_lon"].to_numpy(float) + 90) / 20
        cols += [lat, lon, lat**2, lon**2, lat * lon]
    # City effects, scaled down so the ridge penalty shrinks them harder than the main terms.
    for side in ("pickup", "delivery"):
        cols += [0.3 * (df[side] == c).to_numpy(float) for c in cities]
    return np.column_stack(cols)


def tree_features(df: pd.DataFrame, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    """Columns for LightGBM. `extra` is only used by the leakage experiment in validate.py."""
    cal = calendar(df)
    out = df[["distance", "weight", "market_daily", "market_index",
              "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", *extra]].copy()
    out["equipment"] = df["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)})
    out["day_of_week"] = cal["day_of_week"]
    out["quarter_end_ramp"] = cal["quarter_end_ramp"]
    return out
