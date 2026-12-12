"""Draws the report figures into reports/figures/. Run after validate.py."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import linear_features
from models import final_model, log_rpm
from validate import HOLDOUT, OUT, split, train_all, market
from data import Cleaner
from sklearn.linear_model import HuberRegressor

FIG = Path(__file__).resolve().parents[1] / "reports" / "figures"
MAIN, ACCENT, GREY = "#064A56", "#C2571A", "#8A9BA0"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E3EAEC", "axes.axisbelow": True,
                     "figure.dpi": 200, "savefig.bbox": "tight"})

df = Cleaner().fit(train_all).transform(train_all, market)


def robust_residual(columns_to_zero=slice(0, 0)):
    x = linear_features(df, [])
    x[:, columns_to_zero] = 0
    mu, sd = x.mean(0), x.std(0) + 1e-9
    fit = HuberRegressor(alpha=1e-4, max_iter=2000).fit((x - mu) / sd, log_rpm(df))
    return log_rpm(df) - fit.predict((x - mu) / sd)


# 1. Corrupted labels
res = robust_residual()
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.hist(res, bins=np.arange(-1.9, 1.9, 0.025), color=MAIN)
ax.set_yscale("log")
for v in (-0.2, 0.2):
    ax.axvline(v, color=ACCENT, ls="--", lw=1)
ax.set_xlabel("log(actual rate / expected rate)")
ax.set_ylabel("loads (log scale)")
fig.savefig(FIG / "label_outliers.png")

# 2. Drift left over once the trend and quarter-end terms are switched off
from features import TREND_COL
plain = robust_residual(slice(TREND_COL, TREND_COL + 3))
keep = np.abs(plain) < 0.2
daily = df.assign(r=plain * 100)[keep].groupby("date").r.mean()
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.plot(daily.index, daily, color=MAIN, lw=1.3)
for m in (3, 6, 9):
    ax.axvspan(np.datetime64(f"2025-{m:02d}-01"), np.datetime64(f"2025-{m+1:02d}-01"), color=ACCENT, alpha=0.10)
ax.set_ylabel("unexplained price level (%)")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
fig.savefig(FIG / "quarter_end_drift.png")

# 3. quote_signal
corr = json.loads(OUT.read_text())["leakage"]["monthly_corr"]
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
values = [corr[str(i)] for i in range(1, 13)]
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.bar(months, values, color=[MAIN] * 10 + [ACCENT] * 2)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("correlation with rate per mile")
ax.set_ylim(-1.15, 1.15)
for i, v in enumerate(values):
    ax.text(i, v + (0.05 if v >= 0 else -0.05), f"{v:+.2f}", ha="center",
            va="bottom" if v >= 0 else "top", fontsize=8)
fig.savefig(FIG / "quote_signal.png")

# 4. Holdout: daily actual vs predicted
train, test, train_flags, test_flags = split(*HOLDOUT[1:])
pred = final_model().fit(train[~train_flags]).predict(test)
t = test.assign(actual=test.posted_rate / test.distance, predicted=pred / test.distance)[~test_flags]
d = t.groupby("date")[["actual", "predicted"]].mean()
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.plot(d.index, d.actual, color=GREY, lw=2.2, label="actual")
ax.plot(d.index, d.predicted, color=MAIN, lw=1.3, label="predicted")
ax.set_ylabel("mean rate per mile ($)")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
ax.legend(frameon=False)
fig.savefig(FIG / "holdout.png")

bias = (np.log(t.predicted / t.actual) * 100).groupby(t.date.dt.month).mean()
print("holdout bias % by month", bias.round(2).to_dict())
results = json.loads(OUT.read_text())
results["holdout_bias_pct"] = bias.to_dict()
OUT.write_text(json.dumps(results, indent=2, default=float))
