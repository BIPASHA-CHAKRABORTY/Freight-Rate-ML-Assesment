# Freight Rate Prediction

Predicting the price of a truckload shipment, and an interactive dashboard that shows how the
prediction is made.

Submission for the Machine Learning Engineer assessment: 48,000 labelled loads from January to
October 2025 are used to price 12,000 loads from November and December 2025. Because every load
to be priced falls *after* every labelled load, this is a forecasting problem, and that shapes
every decision below.

**Live demo:** _add your Render URL here after deploying._
The free plan sleeps when idle, so the first request can take up to a minute.

![The dashboard explaining a single prediction](docs/dashboard.png)

---

## Results

Measured on months the model had never seen, in two stages: **May–August** was used to choose the
model, and **September–October** was kept back to confirm that choice once.

| Model | Sep–Oct error (MAE) | Sep–Oct error (MAPE) |
|---|---:|---:|
| Median rate per mile (baseline) | $82.78 | 3.82% |
| LightGBM on the raw features | $107.51 | 4.48% |
| Ridge regression | $45.63 | 1.96% |
| **Ridge + LightGBM residuals (submitted)** | **$46.47** | **1.95%** |

Errors are over loads whose recorded price is sound; about 1.4% of labels are corrupted and no
model can predict those. Including them, the submitted model averages $102.43.

Three findings mattered more than the choice of algorithm:

1. **About 1.4% of the target rates are corrupted** — far too high or far too low, with nothing in
   between. They are removed from training, which alone improves accuracy by roughly 14%.
2. **`quote_signal` cannot be used.** It tracks price almost perfectly in most labelled months, but
   the sign of that relationship flips from month to month, and in November and December the field
   carries no information at all. A date-based holdout would still have rewarded using it.
3. **Prices climb steeply towards the end of every quarter** and reset when the next one starts.
   December is a quarter-end month, so the model has to carry that pattern into a period it has
   never seen — which rules out a tree ensemble on its own.

The full reasoning, with figures, is in
[`reports/Freight Rate Prediction Report.pdf`](reports/).

---

## Quick start

Requires Python 3.10 or newer. On macOS, LightGBM also needs OpenMP: `brew install libomp`.

```bash
git clone <your-repository-url>
cd freight-rate-prediction

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/serve.py                                  # opens http://127.0.0.1:8000
```

macOS users can instead double-click **`Start dashboard.command`**, which creates the environment
and starts the app in one step.

With Docker, no Python setup is needed:

```bash
docker build -t freight-rate . && docker run -p 8000:8000 freight-rate
```

The app loads the trained model from `models/model.json.gz`, so it starts in about a second and
needs no data files. To view the charts without running anything, open `frontend/index.html`
directly; only the live predictor needs the server.

---

## The dashboard

| Page | What it shows |
|---|---|
| **Pipeline** | The seven stages from raw CSV to submitted predictions, each naming the file that does the work |
| **Data checks** | Every data-quality problem found, the corrupted labels, the `quote_signal` trap, the quarter-end pattern |
| **Validation** | How the data was split in time, and how six models compare on both evaluation periods |
| **December** | The required fixed-lane forecast, and downloads for the report and predictions |
| **Try a prediction** | Price any load and see the starting point, each factor that moves the price, and the result |

Every chart has a tooltip and a "Show as table" view, works in light and dark mode, and is drawn
with plain SVG — there are no JavaScript dependencies and no build step.

---

## Project layout

```
.
├── src/
│   ├── data.py              loading, cleaning, imputation
│   ├── features.py          feature engineering
│   ├── models.py            label-outlier filter, baselines, the final model
│   ├── validate.py          time-based validation, ablations, leakage and unseen-city tests
│   ├── predict.py           trains on everything and writes the submission
│   ├── figures.py           figures for the report
│   ├── bundle.py            saving and loading the model as portable JSON
│   ├── export_model.py      writes models/model.json.gz
│   ├── breakdown.py         splits one prediction into its contributing factors
│   ├── build_dashboard.py   collects the numbers the dashboard displays
│   └── serve.py             web server and prediction API
├── frontend/                dashboard: one HTML file, one stylesheet, one script
├── tests/                   pytest suite
├── data/                    input CSVs (not committed)
├── models/model.json.gz     trained model, committed so the deployment needs no data
├── outputs/                 validation_predictions.csv and the December chart
├── reports/                 written report, figures, metrics.json
├── Dockerfile · render.yaml deployment
└── score.py                 scorer supplied with the assessment
```

### Data

The assessment CSVs are not committed. Place them in `data/` to retrain or rerun the analysis:

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv      (committed, with the predictions filled in)
```

---

## Method

The target is **log(rate per mile)**, not the total rate: price behaves as a product of effects
(distance, equipment, market level, calendar), which becomes a sum once logged, and rate per mile
falls predictably as distance grows.

**Validation.** Rolling-origin splits by date, each predicting two months ahead so that the test
window matches the real forecasting horizon. Imputation values, the outlier filter and all model
coefficients are learned inside each training window only.

**Cleaning.** Negative weights are treated as sign errors; missing weights take the median for
their equipment type; a missing market index takes the median of other loads on the same date;
corrupted target rates are dropped from training.

**Model.** A ridge regression carries the structure — piecewise-linear distance and weight terms,
equipment, daily market index, trend, a quarter-end ramp, day of week, smooth latitude/longitude
terms and shrunk per-city effects — and a LightGBM model is fitted to its residuals. The trend is
held flat beyond the training window rather than extrapolated, which was more accurate in both
selection folds.

**Reproducing the submission:**

```bash
python src/predict.py          # outputs/validation_predictions.csv + December rates
python score.py --predictions outputs/validation_predictions.csv \
                --december-predictions data/december_chart_inputs.csv --output-dir outputs
python src/validate.py         # every validation table in the report (several minutes)
python src/figures.py          # report figures
python src/export_model.py     # refresh the saved model
python src/build_dashboard.py  # refresh the dashboard numbers
```

**Tests:**

```bash
pip install pytest && pytest
```

The suite checks the cleaning rules, that the outlier filter catches corrupted labels, that the
saved model reproduces the submitted December rates to the cent, that the explanation shown in the
dashboard multiplies out to the prediction, that bad API input is refused, and that the submission
file passes the assessment's own scorer. Tests that need the CSVs skip themselves when the files
are absent.

---

## Deploying to Render

The repository is ready to deploy as a single free web service.

1. Push this repository to GitHub, including `models/model.json.gz`.
2. In Render, choose **New → Blueprint** and select the repository. `render.yaml` sets up a Docker
   web service on the free plan with a health check at `/healthz`.
3. Deploy. The first build takes a few minutes; afterwards every push redeploys automatically.

There is nothing to configure: no database, no environment variables, no secrets. Render supplies
`PORT`, which `src/serve.py` reads. The container installs `libgomp1`, which LightGBM needs and the
slim Python image does not include, and runs as a non-root user.

Expect roughly 160 MB of memory, comfortably inside the 512 MB free plan. Free services sleep after
a period of inactivity, so the first request afterwards is slow.

---

## Engineering notes

* **The saved model is JSON, not a pickle.** `models/model.json.gz` (0.8 MB) holds the ridge
  coefficients, the LightGBM booster in its own text format and the lookup tables. It still loads
  after a library upgrade, can be read by eye, and carries no code — unlike a pickle, which is both
  version-fragile and unsafe to load from an untrusted source.
* **No web framework.** The server is Python's standard library, with a rate limit, a request-size
  cap, an allowlist for downloadable files and no tracebacks exposed to visitors. That is
  appropriate for a demonstration serving one reviewer at a time; real traffic would want a WSGI
  server behind a reverse proxy.
* **No front-end dependencies.** The charts are hand-drawn SVG, which keeps the deployment to one
  small image and leaves nothing to go stale.

## Limitations

* **One year of data.** Annual seasonality and holiday effects cannot be separated from the trend,
  so the December forecast assumes December resembles the other quarter-end months. This is the
  least certain assumption in the submission.
* **The holdout is not perfectly blind.** Exploratory analysis looked at all ten labelled months
  before the September–October check.
* **The model ran about 2% low in October**, because holding the trend flat misses part of a
  continuing rise. The same drift could affect November and December.
* **The LightGBM layer is not clearly earning its place.** It won on the selection folds, but ridge
  alone matched it on the holdout; the simpler model would be a defensible choice.

## License

The code is available under the MIT License. The assessment data is not included and is not
redistributed.
