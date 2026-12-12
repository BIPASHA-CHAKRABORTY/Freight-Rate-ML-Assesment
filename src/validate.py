"""Reproduces the validation results in the report.

    python src/validate.py                      # all stages (several minutes)
    python src/validate.py audit holdout        # selected stages

Stages: audit, selection, holdout, ablation, leakage, cities.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

import features
import models
from data import Cleaner, daily_market_index, load
from models import EquipmentMedian, Hybrid, LightGBM, Ridged, final_model, outlier_mask

OUT = Path(__file__).resolve().parents[1] / "reports" / "metrics.json"
train_all, scoring = load("train_test.csv"), load("validation.csv")
market = daily_market_index(train_all, scoring)

# (name, train before, test from, test until)
SELECTION = [("May-Jun", "2025-05-01", "2025-05-01", "2025-07-01"),
             ("Jul-Aug", "2025-07-01", "2025-07-01", "2025-09-01")]
HOLDOUT = ("Sep-Oct", "2025-09-01", "2025-09-01", "2025-11-01")


@lru_cache(maxsize=None)
def split(train_end, test_start, test_end):
    """Cleaned train/test frames plus label-outlier flags for both."""
    train = train_all[train_all.date < train_end]
    test = train_all[(train_all.date >= test_start) & (train_all.date < test_end)]
    cleaner = Cleaner().fit(train)
    train, test = cleaner.transform(train, market), cleaner.transform(test, market)
    train_flags = outlier_mask(train)
    # Used ONLY to report "clean rows" metrics; never used to fit a candidate model.
    test_flags = outlier_mask(pd.concat([train, test]))[len(train):]
    return train, test, train_flags, test_flags


def score(test, pred, flags):
    ae = np.abs(pred - test.posted_rate.to_numpy())
    ape = ae / test.posted_rate.to_numpy() * 100
    return {"mae_clean": ae[~flags].mean(), "mape_clean": ape[~flags].mean(),
            "mae_all": ae.mean(), "rmse_all": np.sqrt((ae**2).mean()),
            "median_ape_all": np.median(ape)}


def evaluate(window, factory, drop_outliers=True):
    train, test, train_flags, test_flags = split(*window[1:])
    fit_on = train[~train_flags] if drop_outliers else train
    return score(test, factory().fit(fit_on).predict(test), test_flags)


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def audit():
    out = {}
    for name, df in (("train", train_all), ("validation", scoring)):
        out[name] = {"rows": len(df), "weight_missing": int(df.weight.isna().sum()),
                     "weight_negative": int((df.weight < 0).sum()),
                     "market_index_missing": int(df.market_index.isna().sum())}
    clean = Cleaner().fit(train_all).transform(train_all, market)
    out["label_outliers"] = int(outlier_mask(clean).sum())
    seen = set(train_all.pickup) | set(train_all.delivery)
    new = sorted((set(scoring.pickup) | set(scoring.delivery)) - seen)
    out["new_cities"] = new
    out["rows_with_new_city"] = int((scoring.pickup.isin(new) | scoring.delivery.isin(new)).sum())
    return out


def selection():
    candidates = {
        "Median rate per mile (baseline)": EquipmentMedian,
        "LightGBM": LightGBM,
        "Ridge, linear trend": lambda: Ridged(trend="linear"),
        "Ridge, trend held flat": Ridged,
        "Ridge + LightGBM, linear trend": lambda: Hybrid(trend="linear"),
        "Ridge + LightGBM, trend held flat": final_model,
    }
    out = {}
    for name, factory in candidates.items():
        out[name] = average([evaluate(w, factory) for w in SELECTION])
        print(f"  {name:36s} MAE(clean) {out[name]['mae_clean']:.1f}", flush=True)
    return out


def holdout():
    candidates = {"Median rate per mile (baseline)": EquipmentMedian, "LightGBM": LightGBM,
                  "Ridge, trend held flat": Ridged, "Ridge + LightGBM, trend held flat": final_model}
    return {name: evaluate(HOLDOUT, factory) for name, factory in candidates.items()}


def ablation():
    """Remove one modelling decision at a time (mean of the two selection folds)."""
    original = features.linear_features

    def no_quarter(df, cities):
        x = original(df, cities)
        x[:, features.TREND_COL + 1: features.TREND_COL + 3] = 0
        return x

    def row_market(df, cities):
        return original(df.assign(market_daily=df["market_index"]), cities)

    def no_city(df, cities):
        return original(df, [])

    out = {"Full ridge model": average([evaluate(w, Ridged) for w in SELECTION])}
    for name, fn in (("without quarter-end terms", no_quarter),
                     ("row-level instead of daily market index", row_market),
                     ("without city effects", no_city)):
        models.linear_features = fn
        out[name] = average([evaluate(w, Ridged) for w in SELECTION])
        models.linear_features = original
    out["labels not cleaned (ridge + LightGBM)"] = average(
        [evaluate(w, final_model, drop_outliers=False) for w in SELECTION])
    out["labels cleaned (ridge + LightGBM)"] = average([evaluate(w, final_model) for w in SELECTION])
    return out


def leakage():
    """Why quote_signal is excluded."""
    df = Cleaner().fit(train_all).transform(train_all, market)
    df = df[~outlier_mask(df)].copy()
    df["month"] = df.date.dt.month
    rpm = df.posted_rate / df.distance
    out = {"monthly_corr": {str(k): float(g.quote_signal.corr(rpm[g.index]))
                            for k, g in df.groupby("month")}}
    # Nov-Dec have no labels: compare quote_signal with the rate our model expects instead.
    model = final_model().fit(df)
    future = Cleaner().fit(train_all).transform(scoring, market)
    expected = pd.Series(model.predict(future), index=future.index) / future.distance
    for m, g in future.groupby(future.date.dt.month):
        out["monthly_corr"][str(m)] = float(g.quote_signal.corr(expected[g.index]))
    # Same LightGBM, with and without the column, under two split strategies.
    order = np.random.default_rng(0).permutation(len(df))
    cut = int(len(df) * 0.8)
    random_split = (df.iloc[order[:cut]], df.iloc[order[cut:]])
    time_split = (df[df.date < "2025-09-01"], df[df.date >= "2025-09-01"])
    for label, extra in (("with quote_signal", ("quote_signal", "month")), ("without", ())):
        for split_name, (tr, te) in (("random", random_split), ("time", time_split)):
            pred = LightGBM(extra=extra).fit(tr).predict(te)
            out[f"{label} | {split_name} split"] = float(np.abs(pred - te.posted_rate).mean())
    return out


def cities():
    """Hide 8 cities from training and score loads that touch them (Jul-Aug), 4 random draws."""
    train, test, train_flags, test_flags = split(*SELECTION[1][1:])
    train, test = train[~train_flags], test[~test_flags]
    names = sorted(set(train.pickup))
    rng = np.random.default_rng(0)
    errors = {"hidden cities": [], "same loads, cities seen": []}
    seen_pred = pd.Series(final_model().fit(train).predict(test), index=test.index)
    for _ in range(4):
        hidden = set(rng.choice(names, 8, replace=False))
        fit_on = train[~(train.pickup.isin(hidden) | train.delivery.isin(hidden))]
        probe = test[test.pickup.isin(hidden) | test.delivery.isin(hidden)]
        pred = final_model().fit(fit_on).predict(probe)
        errors["hidden cities"].append(np.abs(pred - probe.posted_rate).mean())
        errors["same loads, cities seen"].append(np.abs(seen_pred[probe.index] - probe.posted_rate).mean())
    return {k: float(np.mean(v)) for k, v in errors.items()}


STAGES = {f.__name__: f for f in (audit, selection, holdout, ablation, leakage, cities)}

if __name__ == "__main__":
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for stage in sys.argv[1:] or STAGES:
        print(stage, flush=True)
        results[stage] = STAGES[stage]()
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(results, indent=2, default=float))
        print(json.dumps(results[stage], indent=2, default=float), flush=True)
