"""Train on all labelled data and write the two prediction files.

    python src/predict.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from data import DATA_DIR, Cleaner, daily_market_index, load
from models import final_model, outlier_mask

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    train, scoring = load("train_test.csv"), load("validation.csv")
    market = daily_market_index(train, scoring)
    cleaner = Cleaner().fit(train)
    train = cleaner.transform(train, market)
    flags = outlier_mask(train)
    model = final_model().fit(train[~flags])
    print(f"trained on {(~flags).sum():,} rows ({flags.sum()} corrupted labels removed)")

    # Final validation predictions, in the template's row order.
    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    features = cleaner.transform(scoring, market)
    predicted = pd.Series(model.predict(features).round(2), index=scoring["load_id"])
    template["predicted_rate"] = template["load_id"].map(predicted)
    assert template["predicted_rate"].notna().all() and (template["predicted_rate"] > 0).all()
    (ROOT / "outputs").mkdir(exist_ok=True)
    template.to_csv(ROOT / "outputs" / "validation_predictions.csv", index=False)

    # Fixed December lane. It has no market_index column, so the daily market level
    # is taken from the December loads in validation.csv (an input, not a label).
    december = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")
    frame = cleaner.transform(december.assign(date=pd.to_datetime(december["date"])), market)
    december["predicted_rate"] = model.predict(frame).round(2)
    december.to_csv(DATA_DIR / "december_chart_inputs.csv", index=False)
    print(f"wrote {len(template):,} predictions and {len(december)} December rows")


if __name__ == "__main__":
    main()
