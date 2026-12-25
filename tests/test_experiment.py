import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from extract.stations import STATIONS, load_station_data  # noqa: E402
from machine_learning import run_experiment  # noqa: E402
from machine_learning.experiment import TARGETS, TUNED_MODELS, predict_horizon, prepare_features, split_horizon  # noqa: E402


def quiet(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


class StationData(unittest.TestCase):
    def test_all_stations_are_complete_hourly_series(self):
        columns = list(quiet(load_station_data, "A318")[0].columns)
        for code in STATIONS:
            with self.subTest(code):
                df, _ = quiet(load_station_data, code)
                self.assertEqual(list(df.columns), columns)
                self.assertEqual(len(df), 17568)
                self.assertTrue((df["Datetime"].diff().dropna() == pd.Timedelta(hours=1)).all())
                self.assertTrue(all(pd.api.types.is_numeric_dtype(df[c]) for c in columns[1:]))

    def test_mask_blanks_the_stuck_anemometer(self):
        raw, none_masked = load_station_data("A330", apply_masks=False)
        masked, n_masked = load_station_data("A330")
        self.assertEqual((none_masked, n_masked), (0, 122))
        added = masked["Vel. Vento (m/s)"].isna() & raw["Vel. Vento (m/s)"].notna()
        self.assertEqual(int(added.sum()), 122)
        self.assertTrue((raw.loc[added, "Vel. Vento (m/s)"] == 0).all())


class ReferenceForecasts(unittest.TestCase):
    def setUp(self):
        raw, _ = quiet(load_station_data, "A318")
        self.splits = split_horizon(quiet(prepare_features, raw, "ws"), "ws", 6)

    def test_persistence_repeats_the_value_at_the_origin(self):
        raw, _ = quiet(load_station_data, "A318")
        observed = raw.set_index("Datetime")[TARGETS["ws"]]
        predictions, _ = predict_horizon("Persistence", self.splits, "ws")
        origin = self.splits["teste"][2]
        np.testing.assert_array_equal(predictions["teste"], observed.loc[origin].to_numpy())

    def test_climatology_ignores_the_test_targets(self):
        before, _ = predict_horizon("Climatology", self.splits, "ws")
        X, y, origin, time = self.splits["teste"]
        after, _ = predict_horizon("Climatology", {**self.splits, "teste": (X, y + 100, origin, time)}, "ws")
        np.testing.assert_array_equal(before["teste"], after["teste"])
        self.assertFalse(np.isnan(before["teste"]).any())


class Runner(unittest.TestCase):
    def test_mossoro_reproduces_the_published_benchmarks(self):
        with tempfile.TemporaryDirectory() as out:
            quiet(run_experiment.main, ["--station", "A318", "--models", *TUNED_MODELS, "--output-dir", out])
            for target in TARGETS:
                key = ["Horizonte", "Modelo"]
                new = pd.read_csv(os.path.join(out, "A318", target, "metrics.csv")).set_index(key)
                paper = pd.read_csv(
                    os.path.join(ROOT, "results", "metrics", f"final_{target}_metrics_comparison.csv")
                ).set_index(key)
                paper = paper[paper.index.get_level_values("Modelo") != "TabPFN"]
                self.assertEqual(len(new), 16)
                np.testing.assert_allclose(new.loc[paper.index, paper.columns], paper, atol=1e-6)

    def test_tabpfn_is_opt_in_and_needs_a_named_model(self):
        self.assertNotIn("TabPFN", run_experiment.parse_args(["--station", "A318"]).models)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            run_experiment.parse_args(["--station", "A318", "--models", "TabPFN"])

    def test_tabpfn_run_records_model_and_keeps_other_results(self):
        class FakeRegressor:
            def __init__(self, model_path):
                self.model_path = model_path

            def fit(self, X, y):
                self.mean = y.mean()

            def predict(self, X):
                self.last_meta = {"served": self.model_path}
                return np.full(len(X), self.mean)

        fake = types.SimpleNamespace(TabPFNRegressor=FakeRegressor, set_access_token=lambda token: None)
        with (
            tempfile.TemporaryDirectory() as out,
            mock.patch.dict(sys.modules, tabpfn_client=fake),
            mock.patch.dict(os.environ, API_KEY_TABPFN="secret-token"),
            mock.patch.object(run_experiment, "version", return_value="0"),
        ):
            common = ["--station", "A318", "--target", "ws", "--output-dir", out]
            quiet(run_experiment.main, [*common, "--models", "Persistence"])
            quiet(run_experiment.main, [*common, "--models", "TabPFN", "--tabpfn-model", "some-model"])
            folder = os.path.join(out, "A318", "ws")
            with open(os.path.join(folder, "run_TabPFN.json")) as f:
                text = f.read()
            self.assertNotIn("secret-token", text)
            self.assertEqual(json.loads(text)["tabpfn_model_requested"], "some-model")
            self.assertEqual(json.loads(text)["tabpfn_server_metadata"]["1"]["teste"], {"served": "some-model"})
            metrics = pd.read_csv(os.path.join(folder, "metrics.csv"))
            self.assertEqual(set(metrics["Modelo"]), {"Persistence", "TabPFN"})


if __name__ == "__main__":
    unittest.main()
