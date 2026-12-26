"""Run the forecasting experiment for any station, target and set of models.

    python src/machine_learning/run_experiment.py --station A318
    python src/machine_learning/run_experiment.py --station all --models Persistence Climatology

By default only the training year is used and the error comes from validation, with
models fitted on earlier data only: the 3-fold ``TimeSeriesSplit`` of the paper, or
the last 20% of the year with ``--validation holdout``.
``--final-test`` predicts the test year instead. It is meant for the final round,
after every choice is closed, and writes to separate files (``metrics_test.csv``,
``run_test.json``, ``predictions_test_<model>.csv.gz``).

Results go to ``results/stations/<station>/<target>/``, or to
``results/paper_protocol/`` with ``--protocol paper`` (see experiment.py). Models can be
run separately: each has its own prediction file, and ``run.json`` and
``metrics.csv`` keep the entries of the others. ``metrics_all.csv``, in the
output folder, gathers every station.

TabPFN calls the Prior Labs cloud API and only runs when asked for. Each version is a
model of its own: TabPFN-3.5 (main), TabPFN-3 (comparison) and TabPFN-4 (final test
only). Check the cost first with ``--models TabPFN-3.5 --estimate-only``.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from extract.stations import STATIONS, load_station_data
from machine_learning.experiment import (
    CV_SPLITS,
    DEFAULT_FEATURES,
    FEATURE_SETS,
    HOLDOUT_SHARE,
    HORIZONS,
    PROJECT_ROOT,
    PROTOCOLS,
    REFERENCE_MODELS,
    TABPFN_MODELS,
    TARGETS,
    TUNED_MODELS,
    VALIDATION_SCHEMES,
    WINDOW_SIZE,
    build_samples,
    evaluate,
    load_tuned_params,
    metrics_from_predictions,
    predictions_frame,
    prepare_features,
    split_samples,
    stage_requests,
    stations_folder,
)

MODELS = [*REFERENCE_MODELS, *TUNED_MODELS, *TABPFN_MODELS]
PACKAGES = {"XGBoost": "xgboost", "CatBoost": "catboost", "Ridge": "scikit-learn", "MLP-50": "scikit-learn"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--station", nargs="+", required=True, choices=[*STATIONS, "all"])
    parser.add_argument("--target", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    parser.add_argument("--models", nargs="+", default=[*REFERENCE_MODELS, *TUNED_MODELS], choices=MODELS)
    parser.add_argument("--protocol", default="revised", choices=PROTOCOLS)
    parser.add_argument("--features", choices=FEATURE_SETS, help="default: hour_cos, or paper with --protocol paper")
    parser.add_argument("--validation", default="time_series", choices=VALIDATION_SCHEMES)
    parser.add_argument(
        "--final-test", action="store_true", help="predict the test year; only for the final round, never to choose"
    )
    parser.add_argument("--no-quality-control", action="store_true", help="keep the wind records flagged as suspect")
    parser.add_argument("--estimate-only", action="store_true", help="price the TabPFN requests of the stage and stop")
    parser.add_argument("--output-dir", help="default: a folder in results/ per protocol and feature set")
    args = parser.parse_args(argv)
    if args.estimate_only and not set(args.models) <= set(TABPFN_MODELS):
        parser.error("--estimate-only only applies to the TabPFN models")
    if "TabPFN-4" in args.models and not args.final_test:
        parser.error("TabPFN-4 is only part of the final test")
    if args.features is None:
        args.features = DEFAULT_FEATURES[args.protocol]
    if args.features != "paper" and args.protocol == "paper":
        parser.error("--protocol paper only has the paper's features")
    if args.output_dir is None:
        folder = stations_folder(args.features) if args.protocol == "revised" else "paper_protocol"
        args.output_dir = os.path.join(PROJECT_ROOT, "results", folder)
    if "all" in args.station:
        args.station = list(STATIONS)
    return args


def stage_suffix(args):
    return "_test" if args.final_test else ""


def git_commit():
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() or None


def run_model(station, target, model, partitions, params, out_dir, model_info, args):
    """Run one model over all horizons, write its predictions and describe the run."""
    frames, server_metadata = [], {}
    cache_dir = os.path.join(out_dir, "tabpfn_calls") if model in TABPFN_MODELS else None
    for horizon, (train, test) in partitions.items():
        parts, metadata = evaluate(
            model,
            train,
            test,
            target,
            args.protocol,
            args.validation,
            params,
            cache_dir,
        )
        frames.append(predictions_frame(station, target, model, horizon, parts))
        if metadata:
            server_metadata[horizon] = metadata
    df = pd.concat(frames, ignore_index=True)

    info = {**model_info, "hyperparameters": (params or {}).get(model)}
    if model in PACKAGES:
        info["package"] = {PACKAGES[model]: version(PACKAGES[model])}
    if model in TABPFN_MODELS:
        info["package"] = {"tabpfn-client": version("tabpfn-client")}
        info["hyperparameters"] = TABPFN_MODELS[model]
        info["server_metadata"] = server_metadata

    df.to_csv(os.path.join(out_dir, f"predictions{stage_suffix(args)}_{model}.csv.gz"), index=False)
    return df, info


def load_run_record(path, setup):
    """Read ``run.json``, refusing to mix results obtained on different data."""
    setup = json.loads(json.dumps(setup))
    if not os.path.exists(path):
        return {**setup, "models": {}}
    with open(path) as f:
        record = json.load(f)
    if {key: value for key, value in record.items() if key != "models"} != setup:
        sys.exit(f"{path} describes a different setup. Use another --output-dir or delete the old results.")
    return record


def write_all_metrics(output_dir, suffix=""):
    """Rebuild ``metrics_all.csv`` from the tables of every station and target."""
    name = f"metrics{suffix}.csv"
    paths = [os.path.join(output_dir, station, target, name) for station in STATIONS for target in TARGETS]
    tables = [pd.read_csv(path) for path in paths if os.path.exists(path)]
    pd.concat(tables, ignore_index=True).to_csv(os.path.join(output_dir, f"metrics{suffix}_all.csv"), index=False)


def estimate_tabpfn(model, partitions, protocol, validation):
    """Price one stage as ``(requests, tokens)``. Only row and column counts are sent."""
    from tabpfn_client import estimate_cost

    settings = TABPFN_MODELS[model]
    options = {
        "model_version": settings["model_path"].removesuffix("_default"),
        "n_estimators": settings.get("n_estimators"),
    }
    costs = [
        estimate_cost(np.empty(fit.X.shape), np.empty(query.X.shape), **options).estimated_cost
        for train, test in partitions.values()
        for _, _, fit, query in stage_requests(train, test, protocol, validation)
    ]
    return len(costs), sum(costs)


def update_metrics(path, new):
    """Replace the rows of the models just run and keep the others."""
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[~old["Modelo"].isin(new["Modelo"])], new], ignore_index=True)
    order = {name: i for i, name in enumerate(MODELS)}
    new = new.sort_values(["Horizonte", "Modelo"], key=lambda c: c.map(order) if c.name == "Modelo" else c)
    new.to_csv(path, index=False)


def add_gap(metrics, validation_path):
    """Add the error inside the training year and its gap to the test error."""
    if not os.path.exists(validation_path):
        return metrics
    key = ["Estacao", "Alvo", "Horizonte", "Modelo"]
    validation = pd.read_csv(validation_path)
    inside = "RMSE_val" if "RMSE_val" in validation else "RMSE_train"
    metrics = metrics.merge(validation[[*key, inside]], on=key, how="left")
    metrics["RMSE_gap"] = metrics["RMSE_test"] - metrics[inside]
    return metrics


def main(argv=None):
    args = parse_args(argv)

    needs_params = [m for m in args.models if m in TUNED_MODELS]
    # Resolve hyperparameters first, so a missing file fails before any work
    params = {s: load_tuned_params(s, args.protocol, args.features) if needs_params else None for s in args.station}

    if set(args.models) & set(TABPFN_MODELS):
        from tabpfn_client import get_api_usage, set_access_token

        token = os.getenv("API_KEY_TABPFN")
        if not token:
            sys.exit("API_KEY_TABPFN is not set")
        set_access_token(token)
        if args.estimate_only:
            print(get_api_usage())

    commit = git_commit()
    size = {"splits": CV_SPLITS} if args.validation == "time_series" else {"share": HOLDOUT_SHARE}
    validation = {"scheme": args.validation, **size}
    if args.protocol == "paper" or args.final_test:
        validation = None
    suffix = stage_suffix(args)
    estimated_tokens = dict.fromkeys(args.models, 0)
    for station in args.station:
        raw, n_masked = load_station_data(station, quality_control=not args.no_quality_control)
        for target in args.target:
            data = prepare_features(raw, target, args.features)
            partitions = {
                h: split_samples(build_samples(data, target, h, args.protocol), args.protocol) for h in HORIZONS
            }
            row_counts = {
                h: {
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "last_train_target": str(train.target_time.max()),
                    "first_test_origin": str(test.origin.min()),
                }
                for h, (train, test) in partitions.items()
            }
            if not args.final_test:
                partitions = {h: (train, None) for h, (train, _) in partitions.items()}

            if args.estimate_only:
                for model in args.models:
                    requests, tokens = estimate_tabpfn(model, partitions, args.protocol, args.validation)
                    estimated_tokens[model] += tokens
                    print(f"{station} {target} {model}: {requests} requests, {tokens:,} tokens")
                continue

            out_dir = os.path.join(args.output_dir, station, target)
            os.makedirs(out_dir, exist_ok=True)

            setup = {
                "station": station,
                "target": target,
                "protocol": args.protocol,
                "features": args.features,
                "validation": validation,
                "window_size": WINDOW_SIZE,
                "masked_hours": n_masked,
                "raw_rows": len(raw),
                "horizons": row_counts,
            }

            record_path = os.path.join(out_dir, f"run{suffix}.json")
            record = load_run_record(record_path, setup)
            for model in args.models:
                model_info = {
                    "run_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "git_commit": commit,
                }
                df, info = run_model(station, target, model, partitions, params[station], out_dir, model_info, args)
                record["models"][model] = info
                with open(record_path, "w") as f:
                    json.dump(record, f, indent=2, ensure_ascii=False, default=str)
                metrics = metrics_from_predictions(df)
                if args.final_test:
                    metrics = add_gap(metrics, os.path.join(out_dir, "metrics.csv"))
                # Written after each model, so a later failure loses nothing already done
                update_metrics(os.path.join(out_dir, f"metrics{suffix}.csv"), metrics)
                column = next(c for c in ("RMSE_test", "RMSE_val", "RMSE_train") if c in metrics)
                rmse = " ".join(f"h{h}={value:.3f}" for h, value in zip(metrics["Horizonte"], metrics[column]))
                print(f"{station} {target} {model}: {column} {rmse}")
            write_all_metrics(args.output_dir, suffix)

    if args.estimate_only:
        for model, tokens in estimated_tokens.items():
            print(f"Total {model}: {tokens:,} tokens")


if __name__ == "__main__":
    main()
