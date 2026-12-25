"""Tune the four benchmarks for each station under the revised protocol.

    python src/machine_learning/tune_stations.py --station A316 A330
    python src/machine_learning/tune_stations.py --station all

Uses the paper's grids and criterion (wind speed, h = 1, 3-fold TimeSeriesSplit,
RMSE) on the training year only, with the scaler refitted inside each fold. The
selected hyperparameters serve both targets and all horizons, as in the paper.
Finished models are skipped unless --force is given.
"""

import argparse
import json
import os
import sys
import time
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from extract.stations import STATIONS, load_station_data
from machine_learning.experiment import (
    FEATURE_SETS,
    TEST_START,
    TUNED_MODELS,
    build_estimator,
    build_samples,
    prepare_features,
    split_samples,
    tuned_params_path,
)

HORIZON = 1
TARGET = "ws"
CV_SPLITS = 3

# Fixed settings and search grids of the paper (_hyperparams_tuning.py)
BASE_PARAMS = {
    "XGBoost": {"objective": "reg:squarederror", "random_state": 42},
    "CatBoost": {"random_state": 42, "verbose": 0},
    "Ridge": {"random_state": 42},
    "MLP-50": {"max_iter": 500, "early_stopping": True, "random_state": 42, "learning_rate": "adaptive"},
}
GRIDS = {
    "XGBoost": {
        "n_estimators": [100, 300, 500],
        "max_depth": [3, 4, 6],
        "learning_rate": [0.001, 0.01, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1, 5],
    },
    "CatBoost": {
        "iterations": [100, 300, 500],
        "depth": [3, 4, 6],
        "learning_rate": [0.001, 0.01, 0.1],
        "l2_leaf_reg": [3, 5],
        "random_strength": [1, 5],
    },
    "Ridge": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0], "solver": ["auto", "svd", "cholesky"]},
    "MLP-50": {
        "hidden_layer_sizes": [(50,), (100,), (50, 50)],
        "activation": ["relu", "tanh"],
        "alpha": [0.0001, 0.001, 0.01],
        "learning_rate_init": [0.001, 0.01],
        "solver": ["adam", "lbfgs"],
    },
}
# One thread per fit: the grid search already runs the fits in parallel
SINGLE_THREAD = {"XGBoost": {"n_jobs": 1}, "CatBoost": {"thread_count": 1}}


def tune(model, train):
    base = {**BASE_PARAMS[model], **SINGLE_THREAD.get(model, {})}
    pipeline = make_pipeline(StandardScaler(), build_estimator(model, {model: base}))
    step = pipeline.steps[-1][0]
    search = GridSearchCV(
        pipeline,
        {f"{step}__{key}": values for key, values in GRIDS[model].items()},
        cv=TimeSeriesSplit(n_splits=CV_SPLITS),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        refit=False,
    )
    start = time.time()
    search.fit(train.X, train.y.to_numpy())
    return {
        "best_params": {key.split("__", 1)[1]: value for key, value in search.best_params_.items()},
        "rmse_cv": -search.best_score_,
        "rmse_cv_std": search.cv_results_["std_test_score"][search.best_index_],
        "n_candidates": len(search.cv_results_["params"]),
        "elapsed_seconds": round(time.time() - start, 1),
        "train_rows": len(train),
        "train_end_utc": str(train.target_time.max()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--station", nargs="+", required=True, choices=[*STATIONS, "all"])
    parser.add_argument("--models", nargs="+", default=TUNED_MODELS, choices=TUNED_MODELS)
    parser.add_argument("--features", default="paper", choices=FEATURE_SETS)
    parser.add_argument("--force", action="store_true", help="tune again even if results exist")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    os.environ["PYTHONWARNINGS"] = "ignore"  # inherited by the grid-search workers

    for station in STATIONS if "all" in args.station else args.station:
        params_path = tuned_params_path(station, features=args.features)
        results_path = os.path.join(os.path.dirname(params_path), "tuning.json")
        os.makedirs(os.path.dirname(params_path), exist_ok=True)
        results = {}
        if os.path.exists(results_path):
            with open(results_path) as f:
                results = json.load(f)

        raw, _ = load_station_data(station)
        train, _ = split_samples(build_samples(prepare_features(raw, TARGET, args.features), TARGET, HORIZON))
        assert train.target_time.max() < TEST_START

        for model in args.models:
            if model in results and not args.force:
                print(f"{station} {model}: already tuned")
                continue
            results[model] = tune(model, train)
            with open(results_path, "w") as f:
                json.dump(results, f, indent=2)
            print("{} {}: {rmse_cv:.4f} ({elapsed_seconds}s)".format(station, model, **results[model]), flush=True)

        if set(results) == set(TUNED_MODELS):
            params = {m: {**BASE_PARAMS[m], **results[m]["best_params"]} for m in TUNED_MODELS}
            with open(params_path, "w") as f:
                json.dump(params, f, indent=2)


if __name__ == "__main__":
    main()
