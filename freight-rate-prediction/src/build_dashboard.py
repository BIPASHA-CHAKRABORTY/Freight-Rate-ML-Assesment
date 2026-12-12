"""Collects the numbers the dashboard shows into frontend/data.js.

    python src/build_dashboard.py      # run after predict.py and validate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from data import DATA_DIR, Cleaner, daily_market_index, load
from features import TREND_COL, linear_features
from models import final_model, log_rpm
from validate import HOLDOUT, OUT, split

ROOT = Path(__file__).resolve().parents[1]


def residual(df, drop=slice(0, 0)):
    """log(actual / expected) from a robust fit, optionally with some columns switched off."""
    x = linear_features(df, [])
    x[:, drop] = 0
    mu, sd = x.mean(0), x.std(0) + 1e-9
    fit = HuberRegressor(alpha=1e-4, max_iter=2000).fit((x - mu) / sd, log_rpm(df))
    return log_rpm(df) - fit.predict((x - mu) / sd)


def main():
    train, scoring = load("train_test.csv"), load("validation.csv")
    market = daily_market_index(train, scoring)
    df = Cleaner().fit(train).transform(train, market)

    res = residual(df)
    counts, edges = np.histogram(res, bins=np.arange(-1.9, 1.901, 0.1))

    plain = residual(df, slice(TREND_COL, TREND_COL + 3))
    keep = np.abs(plain) < 0.2
    drift = df.assign(v=plain * 100)[keep].groupby("date").v.mean()

    fit_train, test, train_flags, test_flags = split(*HOLDOUT[1:])
    pred = final_model().fit(fit_train[~train_flags]).predict(test)
    daily = test.assign(actual=test.posted_rate / test.distance,
                        predicted=pred / test.distance)[~test_flags]
    daily = daily.groupby("date")[["actual", "predicted"]].mean()

    submission = pd.read_csv(ROOT / "outputs" / "validation_predictions.csv")
    december = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")
    day = lambda index: [d.strftime("%Y-%m-%d") for d in pd.to_datetime(index)]

    data = {
        "metrics": json.loads(OUT.read_text()),
        "counts": {"labelled": len(train), "to_score": len(scoring),
                   "used_to_train": int(len(train) - (np.abs(res) > 0.2).sum()),
                   "predicted": len(submission)},
        "histogram": {"centres": np.round((edges[:-1] + edges[1:]) / 2, 2).tolist(),
                      "counts": counts.tolist()},
        "drift": {"dates": day(drift.index), "values": drift.round(3).tolist()},
        "market": {"dates": day(market.index), "values": market.round(4).tolist()},
        "holdout": {"dates": day(daily.index), "actual": daily.actual.round(4).tolist(),
                    "predicted": daily.predicted.round(4).tolist()},
        "december": {"dates": december["date"].tolist(), "rates": december["predicted_rate"].tolist()},
    }
    target = ROOT / "frontend" / "data.js"
    target.write_text("window.DASHBOARD = " + json.dumps(data, default=float) + ";\n")
    print(f"wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
