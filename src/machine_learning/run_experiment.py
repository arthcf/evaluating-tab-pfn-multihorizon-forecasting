"""Run the forecasting experiment for any station, target and set of models.

    python src/machine_learning/run_experiment.py --station A318
    python src/machine_learning/run_experiment.py --station all --models Persistence Climatology

Results go to ``results/stations/<station>/<target>/``. Each model has its own
prediction and run files, so models can be run separately without overwriting
each other. TabPFN calls the Prior Labs cloud API and only runs when asked for.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from extract.stations import STATIONS, load_station_data
from machine_learning.experiment import (
    HORIZONS,
    PROJECT_ROOT,
    REFERENCE_MODELS,
    TABPFN,
    TARGETS,
    TRAIN_RATIO,
    TUNED_MODELS,
    WINDOW_SIZE,
    load_tuned_params,
    metrics_from_predictions,
    predict_horizon,
    predictions_frame,
    prepare_features,
    split_horizon,
)

MODELS = [*REFERENCE_MODELS, *TUNED_MODELS, TABPFN]
PACKAGES = {"XGBoost": "xgboost", "CatBoost": "catboost", "Ridge": "scikit-learn", "MLP-50": "scikit-learn"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--station", nargs="+", required=True, choices=[*STATIONS, "all"])
    parser.add_argument("--target", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    parser.add_argument("--models", nargs="+", default=[*REFERENCE_MODELS, *TUNED_MODELS], choices=MODELS)
    parser.add_argument("--params-from", choices=list(STATIONS), help="reuse another station's hyperparameters")
    parser.add_argument("--no-masks", action="store_true", help="ignore data/stations/masks.csv")
    parser.add_argument("--tabpfn-model", help="model to request from the API; required with TabPFN")
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "results", "stations"))
    args = parser.parse_args(argv)
    if TABPFN in args.models and not args.tabpfn_model:
        parser.error("TabPFN needs --tabpfn-model, otherwise the server chooses the version")
    if "all" in args.station:
        args.station = list(STATIONS)
    return args


def git_commit():
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() or None


def run_model(station, target, model, splits_by_horizon, params, out_dir, run_info, tabpfn_model):
    """Run one model over all horizons, then write its predictions and run record."""
    frames, server_metadata = [], {}
    for horizon, splits in splits_by_horizon.items():
        predictions, metadata = predict_horizon(model, splits, target, params, tabpfn_model)
        frames.append(predictions_frame(station, target, model, horizon, splits, predictions))
        if metadata:
            server_metadata[horizon] = metadata
    df = pd.concat(frames, ignore_index=True)

    info = {**run_info, "model": model, "hyperparameters": (params or {}).get(model)}
    if model in PACKAGES:
        info["package"] = {PACKAGES[model]: version(PACKAGES[model])}
    if model == TABPFN:
        info["package"] = {"tabpfn-client": version("tabpfn-client")}
        info["tabpfn_model_requested"] = tabpfn_model
        info["tabpfn_server_metadata"] = server_metadata

    df.to_csv(os.path.join(out_dir, f"predictions_{model}.csv.gz"), index=False)
    with open(os.path.join(out_dir, f"run_{model}.json"), "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False, default=str)
    return df


def update_metrics(path, new):
    """Replace the rows of the models just run and keep the others."""
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[~old["Modelo"].isin(new["Modelo"])], new], ignore_index=True)
    order = {name: i for i, name in enumerate(MODELS)}
    new = new.sort_values(["Horizonte", "Modelo"], key=lambda c: c.map(order) if c.name == "Modelo" else c)
    new.to_csv(path, index=False)


def main(argv=None):
    args = parse_args(argv)

    needs_params = [m for m in args.models if m in TUNED_MODELS]
    # Resolve hyperparameters first, so a missing file fails before any work
    params = {s: load_tuned_params(args.params_from or s) if needs_params else None for s in args.station}

    if TABPFN in args.models:
        from tabpfn_client import set_access_token

        token = os.getenv("API_KEY_TABPFN")
        if not token:
            sys.exit("API_KEY_TABPFN is not set")
        set_access_token(token)

    commit = git_commit()
    for station in args.station:
        raw, n_masked = load_station_data(station, apply_masks=not args.no_masks)
        for target in args.target:
            data = prepare_features(raw, target)
            splits_by_horizon = {h: split_horizon(data, target, h) for h in HORIZONS}
            out_dir = os.path.join(args.output_dir, station, target)
            os.makedirs(out_dir, exist_ok=True)

            run_info = {
                "station": station,
                "target": target,
                "run_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "git_commit": commit,
                "params_from": (args.params_from or station) if needs_params else None,
                "train_ratio": TRAIN_RATIO,
                "window_size": WINDOW_SIZE,
                "masked_hours": n_masked,
                "raw_rows": len(raw),
                "horizons": {},
            }
            for h, splits in splits_by_horizon.items():
                late = {
                    split: int((time.to_numpy() - origin.to_numpy() != pd.Timedelta(hours=h)).sum())
                    for split, (_, _, origin, time) in splits.items()
                }
                run_info["horizons"][h] = {
                    "train_rows": len(splits["treino"][0]),
                    "test_rows": len(splits["teste"][0]),
                    "first_test_origin": str(splits["teste"][2].iloc[0]),
                    "misaligned_train_rows": late["treino"],
                    "misaligned_test_rows": late["teste"],
                }

            for model in args.models:
                df = run_model(
                    station, target, model, splits_by_horizon, params[station], out_dir, run_info, args.tabpfn_model
                )
                metrics = metrics_from_predictions(df)
                # Written after each model, so a later failure loses nothing already done
                update_metrics(os.path.join(out_dir, "metrics.csv"), metrics)
                rmse = " ".join(f"h{r.Horizonte}={r.RMSE_test:.3f}" for r in metrics.itertuples())
                print(f"{station} {target} {model}: RMSE_test {rmse}")


if __name__ == "__main__":
    main()
