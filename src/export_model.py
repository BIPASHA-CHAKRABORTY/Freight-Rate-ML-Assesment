"""Trains the final model and saves it to models/model.json.gz.

    python src/export_model.py

Run this whenever the model code or the data changes, and commit the result: the
deployed app loads this file instead of retraining, and never reads the CSV files.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from bundle import ARTIFACT, build, save


def main() -> None:
    print("training on all labelled loads...", flush=True)
    payload = build()
    path = save(payload)
    kept = payload["trained_on"]
    print(f"trained on {kept['rows']:,} loads ({kept['outliers_removed']} corrupted labels removed)")
    print(f"wrote {path.relative_to(Path(__file__).resolve().parents[1])} "
          f"({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
