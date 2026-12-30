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

We evaluate TabPFN — a transformer-based tabular foundation model applied zero-shot, without task-specific training — for hourly 10 m wind speed and wind gust forecasting at an INMET station in the Brazilian semi-arid, using two years of observations and four horizons (h = 1, 3, 6, 12). It is compared against four cross-validation-tuned benchmarks spanning three model families: Ridge, XGBoost, CatBoost and MLP. At h = 1 TabPFN outperforms every benchmark (R² = 0.835 for wind speed, R² = 0.876 for gust), but the advantage dissipates as the horizon grows and tuned gradient boosting wins at h = 12. The degradation tracks a widening train–test RMSE gap, which we interpret as the i.i.d. synthetic prior failing to encode temporal dependence.

## Requirements

Python **3.12**. Exact versions used for the reported experiments:

| Package | Version | | Package | Version |
|---|---|---|---|---|
| numpy | 2.4.3 | | matplotlib | 3.10.8 |
| pandas | 2.3.3 | | seaborn | 0.13.2 |
| scipy | 1.17.1 | | plotly | 6.6.0 |
| scikit-learn | 1.6.1 | | shap | 0.51.0 |
| xgboost | 3.2.0 | | requests | 2.33.0 |
| catboost | 1.2.10 | | tabpfn-client | 0.11.6 (paper: 0.2.8) |

These pins are load-bearing: the lag-window ablation behind Figure 5 reproduces
bit-for-bit at commit `8489202` under this environment, and does not under earlier library versions.

TabPFN is accessed through the Prior Labs API rather than run locally, so
`src/machine_learning/_train_article.py` needs an API key when called with
`--tabpfn`. Everything else runs offline.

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
│   └── stations/<code>.csv          raw INMET hourly records, one file per station
├── model_configs/
│   ├── models.json                  default hyperparameters
│   ├── models_tuned.json            selected hyperparameters (paper Table 4)
│   ├── tuned/                       per-model GridSearchCV output, incl. top-5 candidates
│   └── stations/<code>/<target>_h<h>/  the same two, per station, target and horizon (step 2)
├── src/
│   ├── extract/
│   │   └── _load_article_data.py    INMET CSV loader
│   └── machine_learning/
│       ├── preprocesser.py          feature engineering, splitting, metrics
│       ├── _feature_engineering.py  step 1 — feature justification (Figs 5, 6)
│       ├── _hyperparams_tuning.py   step 2 — GridSearchCV (Table 4)
│       ├── _train_article.py        step 3 — training and evaluation (Tables 1, 2)
│       ├── _tuning_summary.py       tuning and validation of the ten stations (after step 3)
│       └── _analysis_article.py     step 4 — publication figures (Figs 1, 2, 3, S1)
└── results/
    ├── figures/                     paper figures, PDF (vector) + PNG at 300 dpi
    ├── metrics/                     metric tables behind Tables 1 and 2
    ├── stations/<code>/             metrics per station, written by step 3
    └── tuning_validation/           tables and figures from _tuning_summary.py
```

Each script under `src/machine_learning/` is a plain Python file annotated with
`# %%` cell markers, so it can be executed top-to-bottom from the shell or run
cell-by-cell as a notebook in VS Code.

## How to reproduce the results

Run the four steps in order. Steps 1, 2 and 4 need no API key.

Steps 2 and 3 now run for any of ten INMET stations, with the changes listed in
[Changes after the submitted version](#changes-after-the-submitted-version). The code
that produced the published tables is commit `8489202`; its outputs in
`model_configs/tuned/`, `results/metrics/` and `results/figures/` are kept unchanged.
Step 4 still belongs to that version. Step 1 now compares the feature sets on the
validation folds of ten stations; the published comparison used the Mossoró test period.

### 1. Feature justification — Figures 5 and 6

```bash
python src/machine_learning/_feature_engineering.py
```

Describes the Mossoró series: Max/Min redundancy, amplitude and gradient
correlations, target autocorrelation. The correlations use only the training year,
and the Max/Min ones cover the ten stations. With `SAVE_ARTICLE = True`, it rewrites the
published `fig_dist_speed_vs_gusts` in `results/figures/`.

It then compares the lag windows {0, 1, 3, 6}, and the original against the derived
features, before any tuning: ten stations, both targets, h = 1, 3, 6, 12 and the four
benchmarks with the parameters in `models.json`. Only the training year is used, with
the `TimeSeriesSplit` of steps 2 and 3, and all sets are scored on the same hours.
The script prints how much each window's RMSE exceeds the best one, on average and by
target, horizon, model and station, and the window with the lowest mean increase.
Steps 2 and 3 use that window, six lags (`window_size=6`), and the derived features.
Six is also the largest window tested. Outputs go to `results/feature_engineering/`:

- `val_features_comparison.csv`, 1,600 validation RMSEs, saved one by one, so an
  interrupted run resumes from there;
- `fig_rmse_window_size_validation`, the mean increase by window, horizon and target.

### 2. Hyperparameter tuning — Table 4

```bash
python src/machine_learning/_hyperparams_tuning.py --station A309 --target ws --horizon 6
```

`GridSearchCV` with a 3-fold `TimeSeriesSplit`, optimising RMSE. Writes
per-model JSON and the consolidated `models_tuned.json` to
`model_configs/stations/<code>/<target>_h<h>/`. The defaults are Mossoró (A318),
wind speed and h = 1. Idempotent — already-tuned models are skipped unless
`FORCE_RERUN = True`, and the script stops if they came from other data, features or grid.

Run once per station, target and horizon: step 3 fits each model with the
hyperparameters tuned for its own target and horizon, and stops if any is missing.
The submitted version tuned only wind speed at h = 1 and reused the result for all
horizons and both targets.

### 3. Training and evaluation — Tables 1 and 2

```bash
# Validation inside the training year: the four benchmarks, then with TabPFN
python src/machine_learning/_train_article.py --station A309 --target ws
python src/machine_learning/_train_article.py --station A309 --target ws --tabpfn TabPFN-3.5

# Final round only: predicts the test year
python src/machine_learning/_train_article.py --station A309 --target ws --final-test
```

Run once per station and target (`ws`, wind speed; `raj`, gust), at h = 1, 3, 6, 12.
By default only the training year is used: each fold of the same 3-fold
`TimeSeriesSplit` is predicted by models fitted on earlier data. The test year is
predicted only with `--final-test`, which reports the training, validation and test
errors side by side, so it needs the validation of the benchmarks first.

Persistence (last observed value) and climatology (training mean by month and UTC
hour) are the references. Climatology is reported only in the final round: inside
the training year, the months being validated have not occurred yet.

| Stage | Metrics, in `results/stations/<code>/` | Predictions (not committed) |
|---|---|---|
| Validation | `val_<target>_metrics_comparison.csv` | `val_results_<target>.csv` |
| Final test | `final_<target>_metrics_comparison.csv` | `final_results_<target>.csv` |

Each TabPFN version has its own files, such as `val_ws_TabPFN-3.5_metrics_comparison.csv`.
Every API answer is saved in `tabpfn_predictions/` as it arrives, so an interrupted
run resumes from there and does not spend tokens twice.

#### Tuning and validation summary

```bash
python src/machine_learning/_tuning_summary.py
```

Reads the outputs of steps 2 and 3 for the ten stations and both targets, prints the
summary tables and writes to `results/tuning_validation/`:

- `rmse_validacao.csv` and `parametros_escolhidos.csv`, the validation metrics and the
  selected hyperparameters of every case;
- `fig_val_rmse_r2_by_horizon` (mean of the stations), `fig_val_rmse_by_station_ws` and
  `fig_val_rmse_by_station_raj`, the validation errors of the benchmarks;
- `fig_val_tuning_gain`, the RMSE reduction over the default parameters. It is optimistic,
  because it is measured on the folds that selected the parameters;
- `valores_alem_da_grade.csv`, a check of larger values where tuning chose the largest in
  the grid: `alpha` 300, 1000 and 3000 for Ridge (39 cases) and `depth` 8 for CatBoost
  (52 cases), on the same folds, with the other parameters fixed. Neither brings a
  consistent gain, so the grid was kept. The script reuses this file: delete it if the
  tuning is run again, and the check is redone in about 3 minutes.

All of it is validation inside the training year. The MLP appears as `MLP-50` in the
files, the name used by the other scripts, and as MLP in the figures, because the number
of layers and neurons is now tuned.

The committed results were produced with Python 3.12.3 and the library versions in
`requirements.txt`. That file does not pin indirect dependencies; `uv.lock` does, and
step 3 gives identical validation files with it.

### 4. Publication figures — Figures 1, 2, 3 and S1

```bash
python src/machine_learning/_analysis_article.py
```

Reads the CSVs from step 3 and writes `fig_rmse_r2_by_horizon` (Fig 1),
`fig_scatter_ws` (Fig 2), `fig_dumbbell_train_test` (Fig 3) and
`fig_scatter_raj` (Fig S1) to `results/figures/`, as PDF and 300 dpi PNG.
Requires both targets from step 3 to be present. It still reads the file names and
columns of the submitted version.

### Changes after the submitted version

| Item | Submitted | Now |
|---|---|---|
| Stations | Mossoró | ten INMET stations (`STATIONS` in `_load_article_data.py`) |
| Wind quality | no rule | suspect records become missing, same rule for all (`mask_suspect_wind`) |
| Target | *h* rows ahead | exactly *h* hours ahead |
| Split | 50/50 by row count | 16 Aug 2024 00 UTC for every station |
| Lag window | 3, compared on the Mossoró test period | 6, compared on the validation folds of ten stations |
| Derived features | compared on the Mossoró test period | compared on the validation folds of ten stations |
| Tuning | Mossoró, wind speed, h = 1 | per station, target and horizon, same grids |
| Scaling | all features; in tuning, fit once before the folds | sine and cosine columns left as they are; fit inside each fold |
| Hour of the day and day of the year | sine | sine and cosine |
| Error inside the training year | in-sample | in-sample and validation with `TimeSeriesSplit` |
| References | none | persistence and climatology |
| TabPFN | version chosen by the server | TabPFN-3.5 (main), TabPFN-3 and TabPFN-4, named in the request |

`python -m unittest discover tests` checks target alignment and leakage without
training any model.

### Figure index

| Paper figure | File in `results/figures/` | Produced by |
|---|---|---|
| Figure 1 — error degradation with horizon | `fig_rmse_r2_by_horizon` | step 4 |
| Figure 2 — predicted vs observed, wind speed | `fig_scatter_ws` | step 4 |
| Figure 3 — train–test RMSE gap | `fig_dumbbell_train_test` | step 4 |
| Figure 4 — station location map | *not included* | not generated by this pipeline |
| Figure 5 — RMSE vs lag window size | `fig_rmse_window_size` | step 1 at commit `8489202` |
| Figure 6 — wind speed vs gust distributions | `fig_dist_speed_vs_gusts` | step 1 |
| Figure S1 — predicted vs observed, wind gust | `fig_scatter_raj` | step 4 |

Figure 4 is a static locator map, not an output of this code, and is therefore
not distributed in this repository.

### Method summary (submitted version)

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

1. **Cyclic time encodings** — `hour_sin`, `hour_cos`, `day_sin`, `day_cos`. The
   submitted version left out the cosines; without them, different hours, and different
   days, share one value.
   Wind direction is encoded with *both* sine and cosine (`wind_sin_10m`,
   `wind_cos_10m`).
2. **Physically motivated features** — hourly amplitudes (Max − Min) for
   temperature, humidity, dew point and pressure, replacing the eight source
   Max/Min columns, which correlate above 0.92 in the training year of every station; plus first differences of
   instantaneous pressure and temperature (barometric and thermal tendencies).
3. **Autoregressive lags** — the target at t−1 to t−6, the window with the lowest
   mean increase in validation RMSE in step 1. The submitted version used t−1 to t−3,
   selected by the ablation in Figure 5.

Solar radiation and precipitation are dropped for excessive missingness. All
derived features use backward-looking operations only (`.diff()`, `.shift()`),
so computing them before the split introduces no leakage.

### Reproducibility notes

Please read these before attempting an exact numerical replication.

- **TabPFN was a remote, unseeded service in the paper.** `TabPFNRegressor()` was
  instantiated with default settings through `tabpfn-client`, whose `random_state`
  defaulted to `None`. Results therefore depend on the model version served by the
  Prior Labs API at run time. The current client defaults to seed 0, and the version
  is now named. The reported numbers come from runs executed in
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
