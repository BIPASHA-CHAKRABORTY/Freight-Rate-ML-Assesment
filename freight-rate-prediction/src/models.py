"""Candidate models. All predict log(rate per mile) and return a dollar rate."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge

from features import ORIGIN, TREND_COL, linear_features, tree_features

LGB_PARAMS = dict(objective="huber", alpha=0.05, learning_rate=0.03, num_leaves=31,
                  min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  reg_lambda=1.0, random_state=42, deterministic=True, force_row_wise=True,
                  verbosity=-1)
OUTLIER_THRESHOLD = 0.20  # |log(actual / expected)|; see the gap in the residual distribution


def log_rpm(df: pd.DataFrame) -> np.ndarray:
    return np.log(df["posted_rate"].to_numpy(float) / df["distance"].to_numpy(float))


def outlier_mask(train: pd.DataFrame) -> np.ndarray:
    """Flag corrupted labels with a robust fit on the training rows only."""
    x = linear_features(train, [])
    mu, sd = x.mean(0), x.std(0) + 1e-9
    robust = HuberRegressor(alpha=1e-4, max_iter=2000).fit((x - mu) / sd, log_rpm(train))
    return np.abs(log_rpm(train) - robust.predict((x - mu) / sd)) > OUTLIER_THRESHOLD


class _Linear:
    """A fitted Ridge reduced to its coefficients, so a saved model loads anywhere."""

    def __init__(self, coef, intercept: float):
        self.coef_ = np.asarray(coef, dtype=float)
        self.intercept_ = float(intercept)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.coef_ + self.intercept_


class EquipmentMedian:
    """Naive baseline: median rate per mile for each equipment type and distance band."""
    BANDS = [0, 250, 500, 1000, 1500, 2000, np.inf]

    def fit(self, train):
        key = [train["equipment"], pd.cut(train["distance"], self.BANDS)]
        self.table_ = (train["posted_rate"] / train["distance"]).groupby(key, observed=True).median()
        return self

    def predict(self, df):
        keys = zip(df["equipment"], pd.cut(df["distance"], self.BANDS))
        return np.array([self.table_[k] for k in keys]) * df["distance"].to_numpy()


class LightGBM:
    def __init__(self, extra=(), rounds=2000, drop=()):
        self.extra, self.rounds, self.drop = tuple(extra), rounds, list(drop)

    def _x(self, df):
        return tree_features(df, self.extra).drop(columns=self.drop)

    def fit(self, train):
        self.model_ = lgb.train(LGB_PARAMS, lgb.Dataset(self._x(train), log_rpm(train)), self.rounds)
        return self

    def predict(self, df):
        return np.exp(self.model_.predict(self._x(df))) * df["distance"].to_numpy()


class Ridged:
    """Structured linear model: splines + calendar terms + shrunk city effects."""

    def __init__(self, alpha=0.3, trend="frozen"):
        self.alpha, self.trend = alpha, trend

    def _x(self, df):
        x = linear_features(df, self.cities_)
        if self.trend == "frozen":  # do not extrapolate the trend past the training window
            x[:, TREND_COL] = np.minimum(x[:, TREND_COL], self.trend_max_)
        return x

    def fit(self, train):
        self.cities_ = sorted(set(train["pickup"]) | set(train["delivery"]))
        self.trend_max_ = (train["date"].max() - ORIGIN).days / 30.0
        self.model_ = Ridge(alpha=self.alpha).fit(self._x(train), log_rpm(train))
        return self

    def state(self) -> dict:
        return {"alpha": self.alpha, "trend": self.trend, "cities": self.cities_,
                "trend_max": self.trend_max_, "intercept": float(self.model_.intercept_),
                "coef": np.asarray(self.model_.coef_, dtype=float).tolist()}

    @classmethod
    def restore(cls, state: dict) -> "Ridged":
        model = cls(state["alpha"], state["trend"])
        model.cities_ = list(state["cities"])
        model.trend_max_ = float(state["trend_max"])
        model.model_ = _Linear(state["coef"], state["intercept"])
        return model

    def log_predict(self, df):
        return self.model_.predict(self._x(df))

    def predict(self, df):
        return np.exp(self.log_predict(df)) * df["distance"].to_numpy()


class Hybrid:
    """Ridge for level, calendar and extrapolation; LightGBM on what the ridge leaves over."""

    def __init__(self, alpha=0.3, rounds=800, trend="frozen"):
        self.linear, self.rounds = Ridged(alpha, trend), rounds

    def fit(self, train):
        self.linear.fit(train)
        residual = log_rpm(train) - self.linear.log_predict(train)
        self.booster_ = lgb.train(LGB_PARAMS, lgb.Dataset(self._x(train), residual), self.rounds)
        return self

    def state(self) -> dict:
        return {"linear": self.linear.state(), "rounds": self.rounds,
                "booster": self.booster_.model_to_string()}

    @classmethod
    def restore(cls, state: dict) -> "Hybrid":
        model = cls(rounds=state["rounds"])
        model.linear = Ridged.restore(state["linear"])
        model.booster_ = lgb.Booster(model_str=state["booster"])
        return model

    @staticmethod
    def _x(df):
        x = tree_features(df).drop(columns=["quarter_end_ramp", "market_daily"])
        return x

    def predict(self, df):
        log_pred = self.linear.log_predict(df) + self.booster_.predict(self._x(df))
        return np.exp(log_pred) * df["distance"].to_numpy()


def final_model() -> Hybrid:
    """The configuration chosen on the May-Aug validation folds (see validate.py)."""
    return Hybrid(alpha=0.3, rounds=800, trend="frozen")
