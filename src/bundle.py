"""Saving and loading the trained model as one portable file.

The deployed app has no CSV files, so everything it needs to price a load is written
here: the fitted model, the cleaning statistics and the lookup tables. The format is
gzipped JSON rather than a pickle, so a saved model still loads after a library upgrade
and can be inspected by eye.
"""
import gzip
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from breakdown import reference_point
from data import Cleaner, daily_market_index, load
from models import Hybrid, final_model, outlier_mask

ARTIFACT = Path(__file__).resolve().parents[1] / "models" / "model.json.gz"
FORMAT_VERSION = 1


def build() -> dict:
    """Train on every labelled load and collect what the server needs."""
    train, scoring = load("train_test.csv"), load("validation.csv")
    market = daily_market_index(train, scoring)
    cleaner = Cleaner().fit(train)
    clean = cleaner.transform(train, market)
    kept = clean[~outlier_mask(clean)]
    model = final_model().fit(kept)

    both = pd.concat([train, scoring])
    places = pd.concat([both[[side, f"{side}_lat", f"{side}_lon"]]
                        .set_axis(["city", "lat", "lon"], axis=1)
                        for side in ("pickup", "delivery")]).drop_duplicates("city")
    lanes = both.groupby(["pickup", "delivery"])["distance"].median()

    return {
        "format": FORMAT_VERSION,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "trained_on": {"rows": int(len(kept)), "outliers_removed": int(len(clean) - len(kept)),
                       "first_date": str(train.date.min().date()),
                       "last_date": str(train.date.max().date()),
                       "python": platform.python_version()},
        "model": model.state(),
        "cleaner": cleaner.state(),
        "reference": reference_point(model, kept).tolist(),
        "market": {str(d.date()): float(v) for d, v in market.items()},
        "known_cities": sorted(set(train.pickup) | set(train.delivery)),
        "coords": places.set_index("city").to_dict("index"),
        "lanes": [[a, b, float(v)] for (a, b), v in lanes.items()],
    }


def save(payload: dict, path: Path = ARTIFACT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path


def read(path: Path = ARTIFACT) -> dict:
    """Load a saved model into the objects the server uses."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("format") != FORMAT_VERSION:
        raise ValueError(f"{path.name} was written by another version; run src/export_model.py")
    return {
        "model": Hybrid.restore(payload["model"]),
        "cleaner": Cleaner.restore(payload["cleaner"]),
        "reference": np.array(payload["reference"], dtype=float),
        "market": pd.Series({pd.Timestamp(d): v for d, v in payload["market"].items()}),
        "known_cities": payload["known_cities"],
        "coords": payload["coords"],
        "lanes": {(a, b): v for a, b, v in payload["lanes"]},
        "trained_at": payload["trained_at"],
        "trained_on": payload["trained_on"],
    }
