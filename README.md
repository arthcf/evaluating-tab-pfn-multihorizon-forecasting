# TabPFN for meteorological wind speed and gust forecasting in the Brazilian semi-arid: a multi-horizon evaluation of a tabular foundation model against tuned baselines

Arthur Carvalho Fernandes¹, Paulo A. C. Rocha¹, Carla Freitas Andrade¹, Mona Lisa Moura de Oliveira², Francisco Olímpio Moura Carneiro³, Jesse Van Griensven⁴

¹ Federal University of Ceará, Brazil
² State University of Ceará (UECE), Brazil
³ University for International Integration of the Afro-Brazilian Lusophony (UNILAB), Brazil
⁴ University of Guelph, Canada

## Citation

> Carvalho Fernandes, A., Rocha, P. A. C., Andrade, C. F., Moura de Oliveira, M. L., Moura Carneiro, F. O., & Van Griensven, J. (2026). *TabPFN for meteorological wind speed and gust forecasting in the Brazilian semi-arid: a multi-horizon evaluation of a tabular foundation model against tuned baselines*. Manuscript under review.

A machine-readable citation is provided in [`CITATION.cff`](CITATION.cff).

## Abstract

We evaluate TabPFN — a transformer-based tabular foundation model applied zero-shot, without task-specific training — for hourly 10 m wind speed and wind gust forecasting at an INMET station in the Brazilian semi-arid, using two years of observations and four horizons (h = 1, 3, 6, 12). It is compared against four cross-validation-tuned benchmarks spanning three model families: Ridge, XGBoost, CatBoost and MLP. At h = 1 TabPFN outperforms every benchmark (R² = 0.835 for wind speed, R² = 0.876 for gust), but the advantage dissipates as the horizon grows and tuned gradient boosting wins at h = 12. The degradation tracks a widening train–test RMSE gap.

## Requirements

Python **3.12**. Exact versions used for the reported experiments:

| Package | Version | | Package | Version |
|---|---|---|---|---|
| numpy | 2.4.3 | | matplotlib | 3.10.8 |
| pandas | 2.3.3 | | seaborn | 0.13.2 |
| scipy | 1.17.1 | | plotly | 6.6.0 |
| scikit-learn | 1.6.1 | | shap | 0.51.0 |
| xgboost | 3.2.0 | | requests | 2.33.0 |
| catboost | 1.2.10 | | tabpfn-client | 0.11.6 |

These pins are load-bearing: the lag-window ablation behind Figure 5 reproduces
bit-for-bit under this environment, and does not under earlier library versions.

TabPFN is accessed through the Prior Labs API rather than run locally, so
`src/machine_learning/_train_article.py` and the TabPFN models of
`src/machine_learning/run_experiment.py` need an API key. Everything else runs offline.

## Installation

```bash
git clone https://github.com/arthcf/evaluating-tab-pfn-multihorizon-forecasting.git
cd evaluating-tab-pfn-multihorizon-forecasting

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Alternatively, with [uv](https://docs.astral.sh/uv/) and the committed lockfile:

```bash
uv sync
source .venv/bin/activate
```

Then set the TabPFN API key (free token at https://www.priorlabs.ai):

```bash
cp .env.example .env               # then fill in API_KEY_TABPFN
export API_KEY_TABPFN="your_key_here"
```

## Repository structure

```
├── README.md
├── LICENSE                          MIT
├── CITATION.cff
├── requirements.txt                 pinned environment (pip)
├── pyproject.toml / uv.lock         pinned environment (uv)
├── .env.example
├── data/
│   ├── README.md                    provenance, format and variable dictionary
│   ├── inmet-mossoro-2023-2024.csv  raw INMET hourly records
│   └── inmet-mossoro-2024-2025.csv
├── model_configs/
│   ├── models.json                  default hyperparameters
│   ├── models_tuned.json            selected hyperparameters (paper Table 4)
│   └── tuned/                       per-model GridSearchCV output, incl. top-5 candidates
├── src/
│   ├── extract/
│   │   └── _load_article_data.py    INMET CSV loader
│   └── machine_learning/
│       ├── preprocesser.py          feature engineering, splitting, metrics
│       ├── _feature_engineering.py  step 1 — feature justification (Figs 5, 6)
│       ├── _hyperparams_tuning.py   step 2 — GridSearchCV (Table 4)
│       ├── tuning_grids.py          search grids shared by both tuning scripts
│       ├── _train_article.py        step 3 — training and evaluation (Tables 1, 2)
│       └── _analysis_article.py     step 4 — publication figures (Figs 1, 2, 3, S1)
└── results/
    ├── figures/                     paper figures, PDF (vector) + PNG at 300 dpi
    └── metrics/                     metric tables behind Tables 1 and 2
```

Each script under `src/machine_learning/` is a plain Python file annotated with
`# %%` cell markers, so it can be executed top-to-bottom from the shell or run
cell-by-cell as a notebook in VS Code.

## How to reproduce the results

Run the four steps in order. Steps 1, 2 and 4 need no API key.

### 1. Feature justification — Figures 5 and 6

```bash
python src/machine_learning/_feature_engineering.py
```

Analyses Max/Min redundancy, amplitude and gradient correlations, target
autocorrelation, and sweeps the lag window over {0, 1, 3, 6} with a tuned
XGBoost at h = 1. Writes `fig_rmse_window_size` and `fig_dist_speed_vs_gusts`
to `results/figures/`.

### 2. Hyperparameter tuning — Table 4

```bash
python src/machine_learning/_hyperparams_tuning.py
```

`GridSearchCV` with a 3-fold `TimeSeriesSplit`, optimising RMSE. Writes
per-model JSON to `model_configs/tuned/` and consolidates `models_tuned.json`.
Idempotent — already-tuned models are skipped unless `FORCE_RERUN = True`.

Tuning is performed **only at h = 1 on wind speed**; the selected
hyperparameters are then reused for all horizons and both targets. This is
acknowledged as a limitation in the paper and, if anything, disfavours the
benchmarks rather than TabPFN.

### 3. Training and evaluation — Tables 1 and 2

```bash
python src/machine_learning/_train_article.py
```

Trains all five models at h = 1, 3, 6, 12 with a 50/50 chronological split.
Switch targets with `TARGET_COL` at the top of the file and run once per target:

```python
TARGET_COL = "Vel. Vento (m/s)"   # wind speed  -> Table 1
TARGET_COL = "Raj. Vento (m/s)"   # wind gust   -> Table 2
```

| Target | Metrics (committed) | Predictions (not committed) |
|---|---|---|
| Wind speed | `results/metrics/final_ws_metrics_comparison.csv` | `final_results_ws.csv` |
| Wind gust | `results/metrics/final_raj_metrics_comparison.csv` | `final_results_raj.csv` |

The per-timestamp prediction files are ~8 MB each and are regenerated by this
step, so they are not versioned. The metric tables that back Tables 1 and 2
are.

### 4. Publication figures — Figures 1, 2, 3 and S1

```bash
python src/machine_learning/_analysis_article.py
```

Reads the CSVs from step 3 and writes `fig_rmse_r2_by_horizon` (Fig 1),
`fig_scatter_ws` (Fig 2), `fig_dumbbell_train_test` (Fig 3) and
`fig_scatter_raj` (Fig S1) to `results/figures/`, as PDF and 300 dpi PNG.
Requires both targets from step 3 to be present.

### 5. Ten stations, revised protocol

Steps 1 to 4 reproduce the paper's Mossoró results. The multi-station experiment
covers the ten stations in `src/extract/stations.py`, with the same metrics, two reference forecasts (persistence and a month-by-hour climatology
computed on the training year) and a revised protocol:

| Item | Paper (`--protocol paper`) | Revised (default) |
|---|---|---|
| Target | value *h* rows ahead | value observed exactly *h* hours ahead |
| Split | 50/50 by row count | test origins from 16 Aug 2024 00 UTC; training targets end before it |
| Tuning | Mossoró only, scaler fitted before cross-validation | per station, scaler refitted in each fold |
| Hour of the day | sine only | sine and cosine |
| Error inside the training year | in-sample | validation on later data: 3-fold `TimeSeriesSplit` |

Tuning still uses the paper's grids, at h = 1 on wind speed. The lag window is
fixed at 3 for every station. The
validation is the same scheme the paper used for tuning, now also applied to TabPFN
and to every horizon: each fold is predicted by models fitted only on earlier data,
with the scaler refitted, and fitting rows whose target falls after the start of the
fold are left out. `--validation holdout` uses a single split instead, fitting on the
first 80% of the training year and predicting the last 20%.

**Validation and test are separate stages.** By default the runner uses the training
year only and reports the validation error, which is the one to use for any choice.
The test year is predicted only with `--final-test`, meant for the final round, once the
choices are closed. That run also reports `RMSE_gap`, the test RMSE minus the
validation RMSE.

Two features of this validation matter when reading its numbers. The benchmarks are tuned
on the same training year, which makes their validation error slightly optimistic; TabPFN
is not tuned. And the training year has each month only once, so the monthly climatology
mostly falls back to the mean by hour: compare against it only in the test year.

One quality rule applies to every station. Speed, gust and direction are treated as
missing in any hour with zero speed but non-zero direction, gust below speed, a value
outside 0–75 m/s or 0–360°, or the same value for 6 h or more. The first three checks
follow the WMO guidelines for automatic weather stations (Zahumenský, 2004); the last
adapts their persistence test to hourly data. The rule flags 22 h in Arcoverde and 6 h
each in Chapadinha and Bagé, and none in the other seven stations. It cannot tell a true
calm from a failed sensor, so it drops both. `--no-quality-control` turns it off.

```bash
python src/machine_learning/tune_stations.py --station all
python src/machine_learning/run_experiment.py --station all

# TabPFN runs in the Prior Labs cloud, so it is opt-in.
# --estimate-only prices the requests of the stage without spending quota.
# Validation takes three predictions per horizon and the final test, one.
python src/machine_learning/run_experiment.py --station A318 --models TabPFN-3.5 TabPFN-3 --estimate-only
python src/machine_learning/run_experiment.py --station A318 --models TabPFN-3.5 TabPFN-3

# Final round only: predicts the test year
python src/machine_learning/run_experiment.py --station all --final-test
python src/machine_learning/run_experiment.py --station all --models TabPFN-3.5 TabPFN-3 TabPFN-4 --final-test
```

Each TabPFN version is a model of its own, with its own predictions and metrics:

| Model | API name | Role | Settings |
|---|---|---|---|
| `TabPFN-3.5` | `v3.5_default` | main model | server defaults, 8 estimators |
| `TabPFN-3` | `v3_default` | comparison between versions | those sent by the paper's client |
| `TabPFN-4` | `v4_default` | final test only | server defaults |

All use seed 0. The settings are in `TABPFN_MODELS`, in `experiment.py`.

Results go to `results/stations/<station>/<ws|raj>/`: `metrics.csv`,
`run.json` (row counts and, per model, versions, hyperparameters and, for TabPFN,
the settings requested and the metadata returned by the server) and
`predictions_<model>.csv.gz`, one row per forecast. Predictions are not versioned.
`results/stations/metrics_all.csv` gathers the metrics of every station. The final
test writes `metrics_test.csv`, `run_test.json` and `predictions_test_<model>.csv.gz`
beside them, and `metrics_test_all.csv`.
API answers are stored as they arrive, so an interrupted TabPFN run resumes where
it stopped.

The sine alone gives the same value to different hours (00 and 12 UTC, for example),
so the revised protocol adds the cosine for every model. All other
features are the paper's. `--features paper`, in both scripts, keeps the sine only.

The sine of the day of the year has the same ambiguity: dates in opposite seasons can
share one value. `--features hour_day_cos` adds its cosine as well, so that the two
versions can be compared on the validation before one is adopted:

```bash
python src/machine_learning/tune_stations.py --station all --features hour_day_cos
python src/machine_learning/run_experiment.py --station all --features hour_day_cos
python src/machine_learning/compare_validation.py --base hour_cos --other hour_day_cos
```

Each feature set has its own folder of hyperparameters and results (`stations`,
`stations_hour_day_cos_features` and `stations_paper_features`).

`results/provisional_blocked_validation/` keeps the metrics of an earlier validation
scheme until the experiment is run again. They are not to be used.

The tests check the revised protocol, that the test year cannot change the training
data, and that `--protocol paper` still gives the published Mossoró benchmark metrics.
The part of that comparison that predicts the test year only runs with
`RUN_FINAL_TEST=1`:

```bash
python -m unittest discover tests
```

### Figure index

| Paper figure | File in `results/figures/` | Produced by |
|---|---|---|
| Figure 1 — error degradation with horizon | `fig_rmse_r2_by_horizon` | step 4 |
| Figure 2 — predicted vs observed, wind speed | `fig_scatter_ws` | step 4 |
| Figure 3 — train–test RMSE gap | `fig_dumbbell_train_test` | step 4 |
| Figure 4 — station location map | *not included* | not generated by this pipeline |
| Figure 5 — RMSE vs lag window size | `fig_rmse_window_size` | step 1 |
| Figure 6 — wind speed vs gust distributions | `fig_dist_speed_vs_gusts` | step 1 |
| Figure S1 — predicted vs observed, wind gust | `fig_scatter_raj` | step 4 |

Figure 4 is a static locator map, not an output of this code, and is therefore
not distributed in this repository.

### Method summary

| Item | Setting |
|---|---|
| Station | INMET automatic station, Mossoró/RN (−4.90°, −37.37°) |
| Period | 17 Aug 2023 – 16 Aug 2025, hourly |
| Split | Single chronological 50/50, no shuffling — train Aug/2023–Aug/2024, test Aug/2024–Aug/2025 |
| Horizons | h = 1, 3, 6, 12 (direct multi-horizon: one independent model per h) |
| Models | Ridge, XGBoost, CatBoost, MLP-50, TabPFN-3 |
| Tuning | `GridSearchCV` + `TimeSeriesSplit(n_splits=3)`, RMSE criterion, at h = 1 only |
| Scaling | `StandardScaler`, fit on the training partition only |
| Metrics | RMSE, MBE, R² |

Feature engineering (`preprocesser.py::build_feature_pipeline`), in order:

1. **Cyclic time encodings** — `hour_sin`, `day_sin`. The submitted version left out
   both cosines. The revised protocol adds `hour_cos`, because the sine alone does not
   tell some hours apart (section 5); `day_cos` is an option still to be compared.
   Wind direction has *both* sine and cosine (`wind_sin_10m`, `wind_cos_10m`).
2. **Physically motivated features** — hourly amplitudes (Max − Min) for
   temperature, humidity, dew point and pressure, replacing the eight source
   Max/Min columns, which correlate above 0.94; plus first differences of
   instantaneous pressure and temperature (barometric and thermal tendencies).
3. **Autoregressive lags** — the target at t−1, t−2, t−3. The window size was
   selected by the ablation in Figure 5.

Solar radiation and precipitation are dropped for excessive missingness. All
derived features use backward-looking operations only (`.diff()`, `.shift()`),
so computing them before the split introduces no leakage.

### Reproducibility notes

Please read these before attempting an exact numerical replication.

- **The client was updated after the paper.** The published numbers used
  `tabpfn-client==0.2.8`, which let the server choose the model. The repository
  now pins 0.11.6, which can name TabPFN-3 (`v3_default`), and the scripts fix its seed.
- **TabPFN was a remote, unseeded service in the paper.** `TabPFNRegressor()` was instantiated
  with default settings through `tabpfn-client`. Version 0.2.8 already accepted
  `random_state`, but it was left at its default (`None`), so those runs were not
  seeded. The model version was also chosen by the Prior Labs API at run time. The reported numbers come from runs executed in
  **May 2026** with `tabpfn-client==0.2.8`. This is the largest source of
  irreproducibility in the study, and it applies to its central object.
- **The four benchmarks are deterministic.** All carry `random_state = 42`,
  supplied through `model_configs/models_tuned.json`. Note that this file is
  itself an artefact generated by step 2; it is committed so that step 3 can be
  run without repeating the grid search.
- **No split randomness.** The train/test partition is purely chronological and
  cross-validation uses `TimeSeriesSplit`, so neither depends on a seed.
- **Row counts.** Exact sample sizes depend on where the leading NaNs fall after
  feature construction and vary slightly by horizon (≈17,517–17,528 usable rows,
  split evenly between train and test).

## Data

Hourly surface observations from the INMET automatic weather station at
Mossoró/RN, obtained from the Brazilian national open data portal:

**https://portal.inmet.gov.br/dadoshistoricos**

The two raw CSV exports are included in `data/` (2.4 MB total) so the pipeline
runs without any download step. See [`data/README.md`](data/README.md) for the
file format, the variable dictionary and the terms under which the records are
redistributed.

## License

Released under the MIT License — see [`LICENSE`](LICENSE).

The INMET observations in `data/` are public data distributed by INMET under
its own terms of use and are not covered by the MIT License.

## Contact

Arthur Carvalho Fernandes — <arthurcarvalho@alu.ufc.br>
Federal University of Ceará, Brazil
