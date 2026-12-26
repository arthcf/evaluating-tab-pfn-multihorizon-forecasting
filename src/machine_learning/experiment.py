"""Station-independent building blocks of the multi-station experiment.

Two protocols share the paper's metrics:

``revised`` (default)
    The target is observed exactly ``h`` hours after the origin, the test year
    starts at a fixed date for every station, hyperparameters are tuned per
    station, and the validation error comes from the end of the training year, with
    models fitted on earlier data only. The hour is encoded by its sine and cosine.
    Use the validation to choose; the test year is meant for the final round only.

``paper``
    The submitted protocol, kept to reproduce the published Mossoró numbers: the
    target is ``h`` rows ahead, the split is 50/50 by row count, and the training
    error is measured in-sample. The hour is encoded by its sine only.
"""

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from machine_learning.preprocesser import build_feature_pipeline, compute_metrics

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

TARGETS = {"ws": "Vel. Vento (m/s)", "raj": "Raj. Vento (m/s)"}
HORIZONS = [1, 3, 6, 12]
WINDOW_SIZE = 3  # fixed for every station, as selected in the paper

# "paper" encodes the hour with its sine only, so pairs of different hours share
# one value; "hour_cos" adds the cosine, which tells them apart. "hour_day_cos" also
# adds the cosine of the day of the year, whose sine has the same ambiguity
FEATURE_SETS = ["hour_cos", "hour_day_cos", "paper"]
DEFAULT_FEATURES = {"revised": "hour_cos", "paper": "paper"}

PROTOCOLS = ["revised", "paper"]
TEST_START = pd.Timestamp("2024-08-16 00:00")  # UTC, revised protocol
PAPER_TRAIN_RATIO = 0.5

VALIDATION_SCHEMES = ["time_series", "holdout"]
CV_SPLITS = 3
HOLDOUT_SHARE = 0.2

REFERENCE_MODELS = ["Persistence", "Climatology"]
TUNED_MODELS = ["XGBoost", "CatBoost", "Ridge", "MLP-50"]

# What each TabPFN version sends to the API. The version is always named, because the
# API default moves to newer models. TabPFN-3 keeps the settings the paper's client
# (0.2.8) sent by default; the newer versions leave theirs to the server.
TABPFN_MODELS = {
    "TabPFN-3.5": {"model_path": "v3.5_default", "n_estimators": 8, "random_state": 0},
    "TabPFN-3": {
        "model_path": "v3_default",
        "n_estimators": 8,
        "softmax_temperature": 0.9,
        "average_before_softmax": False,
        "random_state": 0,
    },
    "TabPFN-4": {"model_path": "v4_default", "random_state": 0},
}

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


def stations_folder(features="hour_cos"):
    """Folder name that keeps the results of each feature set apart."""
    return "stations" if features == "hour_cos" else f"stations_{features}_features"


def tuned_params_path(station, protocol="revised", features="hour_cos"):
    if protocol == "paper":
        return os.path.join(PROJECT_ROOT, "model_configs", "models_tuned.json")
    return os.path.join(PROJECT_ROOT, "model_configs", stations_folder(features), station, "models_tuned.json")


def load_tuned_params(station, protocol="revised", features="hour_cos"):
    path = tuned_params_path(station, protocol, features)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No tuned hyperparameters in {path}. Run tune_stations.py --station {station} --features {features}."
        )
    with open(path) as f:
        return json.load(f)


def prepare_features(raw, target, features="hour_cos"):
    """Turn a raw station series into the feature table for one target.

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
    data = build_feature_pipeline(data, window_size=WINDOW_SIZE, lag_cols=[target_col])
    if features in ("hour_cos", "hour_day_cos"):
        data["hour_cos"] = np.cos(2 * np.pi * data["Datetime"].dt.hour / 24)
    if features == "hour_day_cos":
        data["day_cos"] = np.cos(2 * np.pi * data["Datetime"].dt.dayofyear / 365)
    return data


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


def validation_folds(train, scheme="time_series"):
    """Yield ``(fit, held_out)`` masks, always fitting on the past only.

    ``time_series`` is the paper's 3-fold ``TimeSeriesSplit``; ``holdout`` keeps the
    last 20% of the training year. As in ``split_samples``, fitting targets are all
    observed before the first held-out origin.
    """
    if scheme == "holdout":
        held_out_rows = [np.arange(int(len(train) * (1 - HOLDOUT_SHARE)), len(train))]
    else:
        held_out_rows = [rows for _, rows in TimeSeriesSplit(n_splits=CV_SPLITS).split(train.X)]
    for rows in held_out_rows:
        held_out = np.isin(np.arange(len(train)), rows)
        yield (train.target_time < train.origin.iloc[rows[0]]).to_numpy(), held_out


def _climatology(y_train, train_time, time):
    """Mean of the training target by calendar month and hour (UTC)."""
    y_train = pd.Series(y_train.to_numpy())
    by_month_hour = y_train.groupby([train_time.dt.month.to_numpy(), train_time.dt.hour.to_numpy()]).mean()
    by_hour = y_train.groupby(train_time.dt.hour.to_numpy()).mean()
    keys = pd.MultiIndex.from_arrays([time.dt.month, time.dt.hour])
    fallback = by_hour.reindex(time.dt.hour).to_numpy()
    values = by_month_hour.reindex(keys).to_numpy()
    return np.where(np.isnan(values), fallback, values)


def build_estimator(name, params=None):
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
    if name in TABPFN_MODELS:
        from tabpfn_client import TabPFNRegressor

        return TabPFNRegressor(**TABPFN_MODELS[name])
    raise ValueError(f"Unknown model {name!r}")


def _tabpfn_call(name, train_X, train_y, query_X, cache_dir):
    """Run one cloud prediction, or reuse the stored answer to the same request.

    Every answer is stored as soon as it arrives, so a run interrupted by the
    daily quota resumes without paying again for what is already done.
    """
    digest = hashlib.sha256(json.dumps(TABPFN_MODELS[name], sort_keys=True).encode())
    for array in (train_X, train_y, query_X):
        digest.update(np.ascontiguousarray(array).tobytes())
    path = os.path.join(cache_dir, f"{digest.hexdigest()[:24]}.json") if cache_dir else None
    if path and os.path.exists(path):
        with open(path) as f:
            stored = json.load(f)
        return np.asarray(stored["predictions"]), stored["metadata"]

    model = build_estimator(name)
    model.fit(train_X, train_y)
    predictions = np.asarray(model.predict(query_X), dtype=float)
    metadata = getattr(model, "_last_meta", {})
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump({"predictions": predictions.tolist(), "metadata": metadata}, f, default=str)
        os.replace(path + ".tmp", path)
    return predictions, metadata


def fit_predict(name, train, query, target, params=None, cache_dir=None):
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
    train_X, query_X, train_y = scaler.transform(train.X), scaler.transform(query.X), train.y.to_numpy()
    if name in TABPFN_MODELS:
        return _tabpfn_call(name, train_X, train_y, query_X, cache_dir)
    model = build_estimator(name, params)
    model.fit(train_X, train_y)
    return np.asarray(model.predict(query_X)), {}


def stage_requests(train, test, protocol="revised", validation="time_series"):
    """List the ``(key, split, fit, query)`` predictions of one stage.

    ``test`` is None for the validation, which only sees the training period:
    ``validation_folds`` in ``revised``, in-sample error in ``paper``.
    """
    if test is not None:
        return [("teste", "teste", train, test)]
    if protocol == "paper":
        return [("treino", "treino", train, train)]
    return [
        (f"validacao_{fold}", "validacao", train.take(fit), train.take(held_out))
        for fold, (fit, held_out) in enumerate(validation_folds(train, validation))
    ]


def evaluate(name, train, test, target, protocol="revised", validation="time_series", params=None, cache_dir=None):
    """Run one model over the predictions of one stage (see ``stage_requests``).

    Returns:
        tuple: ``(parts, metadata)``. ``parts`` is a list of
        ``(split, samples, predictions)``.
    """
    parts, metadata = [], {}
    for key, split, fit, query in stage_requests(train, test, protocol, validation):
        predictions, answer = fit_predict(name, fit, query, target, params, cache_dir)
        parts.append((split, query, predictions))
        if answer:
            metadata[key] = answer
    return parts, metadata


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
        rows.append(row)
    return pd.DataFrame(rows)
