"""Guards against leakage and misaligned targets. No model is trained.

python -m unittest discover tests
"""

import contextlib
import io
import os
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from extract._load_article_data import STATIONS, load_station_data  # noqa: E402
from machine_learning.preprocesser import (  # noqa: E402
    TEST_START,
    build_feature_pipeline,
    prepare_data_for_horizon,
    split_by_date,
)

TARGET_COL = "Vel. Vento (m/s)"
HORIZONS = [1, 3, 6, 12]


def load(station):
    with contextlib.redirect_stdout(io.StringIO()):
        df = load_station_data(station)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    return df.drop(columns=["Raj. Vento (m/s)", "Chuva (mm)", "Radiacao (KJ/m²)"])


def split(df, horizon):
    with contextlib.redirect_stdout(io.StringIO()):
        data = build_feature_pipeline(df, window_size=3, lag_cols=[TARGET_COL])
    X, y, dt, _ = prepare_data_for_horizon(data, TARGET_COL, horizon)
    return split_by_date(X, y, dt, horizon)


class Protocol(unittest.TestCase):
    def test_target_and_lags_are_at_the_exact_hours(self):
        for station in STATIONS:
            df = load(station)
            self.assertTrue((df["Datetime"].diff().dropna() == pd.Timedelta(hours=1)).all())
            observed = df.set_index("Datetime")[TARGET_COL]
            for h in HORIZONS:
                X_train, X_test, y_train, y_test, dt_train, dt_test = split(df, h)
                for X, y, dt in [(X_train, y_train, dt_train), (X_test, y_test, dt_test)]:
                    np.testing.assert_array_equal(y, observed.loc[dt + pd.Timedelta(hours=h)])
                    np.testing.assert_array_equal(X[f"{TARGET_COL}_lag3"], observed.loc[dt - pd.Timedelta(hours=3)])

    def test_training_and_validation_only_use_the_past(self):
        df = load("A898")  # falhas espalhadas pelos dois anos
        for h in HORIZONS:
            X_train, _, _, _, dt_train, dt_test = split(df, h)
            horizon = pd.Timedelta(hours=h)
            self.assertLess((dt_train + horizon).max(), TEST_START)
            self.assertGreaterEqual(dt_test.min(), TEST_START)
            for fit_idx, val_idx in TimeSeriesSplit(n_splits=3, gap=h).split(X_train):
                self.assertLess((dt_train.iloc[fit_idx] + horizon).max(), dt_train.iloc[val_idx].min())

    def test_the_test_year_cannot_change_the_training_data(self):
        df = load("A898")
        changed = df.copy()
        after = changed["Datetime"] >= TEST_START
        changed.loc[after, df.columns[1:]] = 1.0
        for h in HORIZONS:
            X, _, y, _, _, _ = split(df, h)
            X_other, _, y_other, _, _, _ = split(changed, h)
            pd.testing.assert_frame_equal(X, X_other)
            pd.testing.assert_series_equal(y, y_other)


if __name__ == "__main__":
    unittest.main()
