"""Station-independent building blocks of the multi-station experiment.

Two protocols share the paper's features and metrics:

``revised`` (default)
    The target is observed exactly ``h`` hours after the origin, the test year
    starts at a fixed date for every station, hyperparameters are tuned per
    station, and generalisation within the training year is measured by blocked
    cross-validation.

``paper``
    The submitted protocol, kept to reproduce the published Mossoró numbers: the
    target is ``h`` rows ahead, the split is 50/50 by row count, and the training
    error is measured in-sample.
"""

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from machine_learning.preprocesser import build_feature_pipeline, compute_metrics

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

TARGETS = {"ws": "Vel. Vento (m/s)", "raj": "Raj. Vento (m/s)"}
HORIZONS = [1, 3, 6, 12]
WINDOW_SIZE = 3  # fixed for every station, as selected in the paper

PROTOCOLS = ["revised", "paper"]
TEST_START = pd.Timestamp("2024-08-16 00:00")  # UTC, revised protocol
PAPER_TRAIN_RATIO = 0.5
CV_BLOCK = pd.Timedelta(days=7)
CV_FOLDS = 4

REFERENCE_MODELS = ["Persistence", "Climatology"]
TUNED_MODELS = ["XGBoost", "CatBoost", "Ridge", "MLP-50"]
TABPFN = "TabPFN"

SPLIT_SUFFIX = {"treino": "train", "validacao": "val", "teste": "test"}


@dataclass(frozen=True)
class Samples:
    """Aligned features, targets, forecast origins and target times."""

    X: pd.DataFrame
    y: pd.Series
    origin: pd.Series
    target_time: pd.Series

    def __len__(self):
        return len(self.y)

    def take(self, mask):
        parts = (self.X, self.y, self.origin, self.target_time)
        return Samples(*(part[mask].reset_index(drop=True) for part in parts))


def tuned_params_path(station, protocol="revised"):
    if protocol == "paper":
        return os.path.join(PROJECT_ROOT, "model_configs", "models_tuned.json")
    return os.path.join(PROJECT_ROOT, "model_configs", "stations", station, "models_tuned.json")


def load_tuned_params(station, protocol="revised"):
    path = tuned_params_path(station, protocol)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No tuned hyperparameters for {station}. Run tune_stations.py --station {station}.")
    with open(path) as f:
        return json.load(f)


def prepare_features(raw, target):
    """Turn a raw station series into the paper's feature table for one target.

    The table keeps every hour of the series, including those with missing
    values, so that lags and targets can be taken by position.
    """
    target_col = TARGETS[target]
    other_col = TARGETS["raj" if target == "ws" else "ws"]

    data = raw.sort_values("Datetime").reset_index(drop=True)
    if not (data["Datetime"].diff().iloc[1:] == pd.Timedelta(hours=1)).all():
        raise ValueError("The series must have one row per hour, with missing observations left blank")
    direction = np.deg2rad(data["Dir. Vento (m/s)"])
    data["wind_sin_10m"] = np.sin(direction)
    data["wind_cos_10m"] = np.cos(direction)
    data = data.drop(columns=[other_col, "Dir. Vento (m/s)", "Chuva (mm)", "Radiacao (KJ/m²)"])
    return build_feature_pipeline(data, window_size=WINDOW_SIZE, lag_cols=[target_col])


def build_samples(data, target, horizon, protocol="revised"):
    """Pair each forecast origin with its target.

    ``paper`` drops incomplete rows before shifting, so after a gap the target is
    ``horizon`` rows, not hours, ahead. ``revised`` shifts the full hourly series
    and drops incomplete pairs afterwards.
    """
    if protocol == "paper":
        data = data.dropna()
    pairs = data.assign(
        _y=data[TARGETS[target]].shift(-horizon), _target_time=data["Datetime"].shift(-horizon)
    ).dropna()
    pairs = pairs.reset_index(drop=True)
    return Samples(
        X=pairs.drop(columns=["Datetime", "_y", "_target_time"]),
        y=pairs["_y"],
        origin=pairs["Datetime"],
        target_time=pairs["_target_time"],
    )


def split_samples(samples, protocol="revised"):
    """Return the ``(train, test)`` partitions.

    In ``revised``, training targets are all observed before ``TEST_START`` and
    test origins start there; the pairs that straddle the date are discarded.
    """
    if protocol == "paper":
        position = np.arange(len(samples))
        cut = int(len(samples) * PAPER_TRAIN_RATIO)
        return samples.take(position < cut), samples.take(position >= cut)
    return samples.take(samples.target_time < TEST_START), samples.take(samples.origin >= TEST_START)


def blocked_folds(train):
    """Yield ``(fit, held_out)`` masks for blocked cross-validation.

    The training year is cut into 7-day blocks dealt in turn to the folds, so
    every fold covers all seasons. A row leaves the fitting set when the period
    it uses, from its oldest lag to its target, overlaps that of a held-out row.
    """
    block = ((train.origin - train.origin.min().normalize()) // CV_BLOCK).to_numpy()
    start = (train.origin - pd.Timedelta(hours=WINDOW_SIZE)).to_numpy()
    end = train.target_time.to_numpy()
    for fold in range(CV_FOLDS):
        held_out = block % CV_FOLDS == fold
        overlap = np.zeros(len(train), dtype=bool)
        for b in np.unique(block[held_out]):
            rows = block == b
            overlap |= (start <= end[rows].max()) & (end >= start[rows].min())
        yield ~held_out & ~overlap, held_out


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


def fit_predict(name, train, query, target, params=None, tabpfn_model=None):
    """Fit one model on ``train`` and predict ``query``.

    Returns:
        tuple: ``(predictions, metadata)``. ``metadata`` is what the TabPFN
        server reported, empty for the other models.
    """
    if name == "Persistence":
        return query.X[TARGETS[target]].to_numpy(), {}
    if name == "Climatology":
        return _climatology(train.y, train.target_time, query.target_time), {}

    scaler = StandardScaler().fit(train.X)
    model = build_estimator(name, params, tabpfn_model)
    model.fit(scaler.transform(train.X), train.y.to_numpy())
    predictions = np.asarray(model.predict(scaler.transform(query.X)))
    return predictions, (getattr(model, "last_meta", {}) if name == TABPFN else {})


def evaluate(name, train, test, target, protocol="revised", params=None, tabpfn_model=None, validate=True):
    """Predict the test year and measure the error inside the training year.

    Returns:
        tuple: ``(parts, metadata)``. ``parts`` is a list of
        ``(split, samples, predictions)``.
    """

    def run(fit, query):
        return fit_predict(name, fit, query, target, params, tabpfn_model)

    parts, metadata = [], {}
    if protocol == "paper":
        predictions, metadata["treino"] = run(train, train)
        parts.append(("treino", train, predictions))
    elif validate:
        for fold, (fit, held_out) in enumerate(blocked_folds(train)):
            query = train.take(held_out)
            predictions, metadata[f"validacao_{fold}"] = run(train.take(fit), query)
            parts.append(("validacao", query, predictions))
    predictions, metadata["teste"] = run(train, test)
    parts.append(("teste", test, predictions))
    return parts, {key: value for key, value in metadata.items() if value}


def predictions_frame(station, target, model, horizon, parts):
    """Long table with one row per forecast, the input of paired tests."""
    frames = [
        pd.DataFrame(
            {
                "Estacao": station,
                "Alvo": target,
                "Modelo": model,
                "Horizonte": horizon,
                "Split": split,
                "Origem": samples.origin,
                "Tempo_alvo": samples.target_time,
                "Real": samples.y,
                "Predito": predictions,
            }
        )
        for split, samples, predictions in parts
    ]
    return pd.concat(frames, ignore_index=True).sort_values(["Split", "Origem"], ignore_index=True)


def metrics_from_predictions(df):
    """One row per model and horizon, with the columns of the paper's metric tables."""
    rows = []
    for (station, target, model, horizon), group in df.groupby(
        ["Estacao", "Alvo", "Modelo", "Horizonte"], sort=False
    ):
        row = {"Estacao": station, "Alvo": target, "Horizonte": horizon, "Modelo": model}
        for split, part in group.groupby("Split"):
            suffix = SPLIT_SUFFIX[split]
            metrics = compute_metrics(part["Real"], part["Predito"])
            row.update({f"{key}_{suffix}": metrics[key] for key in ("RMSE", "MBE", "R2")})
        if "RMSE_val" in row:
            row["RMSE_gap"] = row["RMSE_test"] - row["RMSE_val"]
        rows.append(row)
    return pd.DataFrame(rows)
