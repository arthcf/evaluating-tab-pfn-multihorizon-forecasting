"""Station-independent building blocks of the multi-station experiment.

The features, the split and the metrics are the ones used in the paper; this
module only removes the dependency on a single station and target.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from extract.stations import PAPER_STATION
from machine_learning.preprocesser import (
    build_feature_pipeline,
    compute_metrics,
    prepare_data_for_horizon,
    temporal_split,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

TARGETS = {"ws": "Vel. Vento (m/s)", "raj": "Raj. Vento (m/s)"}
HORIZONS = [1, 3, 6, 12]
TRAIN_RATIO = 0.5
WINDOW_SIZE = 3

REFERENCE_MODELS = ["Persistence", "Climatology"]
TUNED_MODELS = ["XGBoost", "CatBoost", "Ridge", "MLP-50"]
TABPFN = "TabPFN"


def tuned_params_path(station):
    """Path of the tuned hyperparameters of a station (the paper's file for A318)."""
    if station == PAPER_STATION:
        return os.path.join(PROJECT_ROOT, "model_configs", "models_tuned.json")
    return os.path.join(PROJECT_ROOT, "model_configs", "stations", station, "models_tuned.json")


def load_tuned_params(station):
    path = tuned_params_path(station)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No tuned hyperparameters for {station} ({path}). Run _hyperparams_tuning.py --station {station}, "
            f"or pass --params-from {PAPER_STATION} to reuse the paper's hyperparameters."
        )
    with open(path) as f:
        return json.load(f)


def prepare_features(raw, target):
    """Turn a raw station series into the paper's feature table for one target."""
    target_col = TARGETS[target]
    other_col = TARGETS["raj" if target == "ws" else "ws"]

    data = raw.copy()
    direction = np.deg2rad(data["Dir. Vento (m/s)"])
    data["wind_sin_10m"] = np.sin(direction)
    data["wind_cos_10m"] = np.cos(direction)
    data = data.drop(columns=[other_col, "Dir. Vento (m/s)", "Chuva (mm)", "Radiacao (KJ/m²)"])
    data = data.sort_values("Datetime").reset_index(drop=True)
    data = build_feature_pipeline(data, window_size=WINDOW_SIZE, lag_cols=[target_col])
    return data.dropna().reset_index(drop=True)


def split_horizon(data, target, horizon):
    """Split one horizon chronologically, keeping the time each target was observed.

    As in the paper, the target is the value ``horizon`` *rows* ahead. After a
    gap in the series that is not ``horizon`` hours ahead, so the actual target
    time is returned to make those rows identifiable.
    """
    X, y, origin, _ = prepare_data_for_horizon(data, TARGETS[target], horizon)
    target_time = data["Datetime"].shift(-horizon).iloc[: len(X)]
    X_train, X_test, y_train, y_test, origin_train, origin_test = temporal_split(X, y, origin, TRAIN_RATIO)
    n_train = len(X_train)
    return {
        "treino": (X_train, y_train, origin_train, target_time.iloc[:n_train]),
        "teste": (X_test, y_test, origin_test, target_time.iloc[n_train:]),
    }


def _climatology(y_train, train_time, time):
    """Mean of the training target by calendar month and hour (UTC)."""
    y_train = pd.Series(y_train.to_numpy())
    by_month_hour = y_train.groupby([train_time.dt.month.to_numpy(), train_time.dt.hour.to_numpy()]).mean()
    by_hour = y_train.groupby(train_time.dt.hour.to_numpy()).mean()
    keys = pd.MultiIndex.from_arrays([time.dt.month, time.dt.hour])
    fallback = by_hour.reindex(time.dt.hour).to_numpy()
    values = by_month_hour.reindex(keys).to_numpy()
    return np.where(np.isnan(values), fallback, values)


def build_estimator(name, params=None, tabpfn_model=None):
    if name == "XGBoost":
        from xgboost import XGBRegressor

        return XGBRegressor(**params[name])
    if name == "CatBoost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(**params[name], allow_writing_files=False)
    if name == "Ridge":
        from sklearn.linear_model import Ridge

        return Ridge(**params[name])
    if name == "MLP-50":
        from sklearn.neural_network import MLPRegressor

        return MLPRegressor(**params[name])
    if name == TABPFN:
        from tabpfn_client import TabPFNRegressor

        return TabPFNRegressor(model_path=tabpfn_model)
    raise ValueError(f"Unknown model {name!r}")


def predict_horizon(name, splits, target, params=None, tabpfn_model=None):
    """Fit one model on the training split and predict both splits.

    Returns:
        tuple: ``(predictions, metadata)``, ``predictions`` keyed by split.
        ``metadata`` is what the TabPFN server reported, empty for other models.
    """
    X_train, y_train, _, train_time = splits["treino"]
    metadata = {}
    predictions = {}

    if name == "Persistence":
        for split, (X, *_rest) in splits.items():
            predictions[split] = X[TARGETS[target]].to_numpy()
    elif name == "Climatology":
        for split, (*_rest, time) in splits.items():
            predictions[split] = _climatology(y_train, train_time, time)
    else:
        scaler = StandardScaler().fit(X_train)
        model = build_estimator(name, params, tabpfn_model)
        model.fit(scaler.transform(X_train), y_train.to_numpy())
        for split, (X, *_rest) in splits.items():
            predictions[split] = np.asarray(model.predict(scaler.transform(X)))
            if name == TABPFN:
                metadata[split] = getattr(model, "last_meta", {})
    return predictions, metadata


def predictions_frame(station, target, model, horizon, splits, predictions):
    """Long table with one row per forecast, the input of paired tests."""
    frames = []
    for split, (_, y, origin, target_time) in splits.items():
        frames.append(
            pd.DataFrame(
                {
                    "Estacao": station,
                    "Alvo": target,
                    "Modelo": model,
                    "Horizonte": horizon,
                    "Split": split,
                    "Origem": origin.to_numpy(),
                    "Tempo_alvo": target_time.to_numpy(),
                    "Real": y.to_numpy(),
                    "Predito": predictions[split],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def metrics_from_predictions(df):
    """One row per model and horizon, with the columns of the paper's metric tables."""
    rows = []
    for (station, target, model, horizon), group in df.groupby(
        ["Estacao", "Alvo", "Modelo", "Horizonte"], sort=False
    ):
        row = {"Estacao": station, "Alvo": target, "Horizonte": horizon, "Modelo": model}
        for split, suffix in [("treino", "train"), ("teste", "test")]:
            part = group[group["Split"] == split]
            metrics = compute_metrics(part["Real"], part["Predito"])
            row.update({f"{key}_{suffix}": metrics[key] for key in ("RMSE", "MBE", "R2")})
        rows.append(row)
    return pd.DataFrame(rows)
