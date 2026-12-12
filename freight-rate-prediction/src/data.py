"""Loading and cleaning. Every statistic used here comes from inputs only or from training rows only."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name, parse_dates=["date"])


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Median market_index of all loads quoted on a date. Uses inputs only, never the target."""
    pooled = pd.concat([f[["date", "market_index"]] for f in frames])
    return pooled.groupby("date")["market_index"].median()


class Cleaner:
    """Repairs input defects. `fit` must be called on training rows only."""

    def fit(self, train: pd.DataFrame) -> "Cleaner":
        self.weight_median_ = train["weight"].abs().groupby(train["equipment"]).median()
        places = [train[[s, f"{s}_lat", f"{s}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
                  for s in ("pickup", "delivery")]
        self.coords_ = pd.concat(places).drop_duplicates("city").set_index("city")
        return self

    def state(self) -> dict:
        """Everything `transform` needs, as plain JSON-safe values."""
        return {"weight_median": self.weight_median_.to_dict(),
                "coords": self.coords_.to_dict("index")}

    @classmethod
    def restore(cls, state: dict) -> "Cleaner":
        cleaner = cls()
        cleaner.weight_median_ = pd.Series(state["weight_median"])
        cleaner.coords_ = pd.DataFrame(state["coords"]).T
        return cleaner

    def transform(self, frame: pd.DataFrame, market_daily: pd.Series) -> pd.DataFrame:
        out = frame.copy()
        for side in ("pickup", "delivery"):  # the December file has city names only
            for axis in ("lat", "lon"):
                if f"{side}_{axis}" not in out:
                    out[f"{side}_{axis}"] = out[side].map(self.coords_[axis])
        out["weight_missing"] = out["weight"].isna().astype(float)
        out["weight"] = out["weight"].abs()  # negative values are sign-entry errors
        out["weight"] = out["weight"].fillna(out["equipment"].map(self.weight_median_))
        out["market_daily"] = out["date"].map(market_daily)
        if "market_index" in out:
            out["market_index"] = out["market_index"].fillna(out["market_daily"])
        else:  # the December chart file has no market_index column
            out["market_index"] = out["market_daily"]
        if out[["weight", "market_daily", "market_index"]].isna().any().any():
            raise ValueError("unfilled values remain after cleaning")
        return out
