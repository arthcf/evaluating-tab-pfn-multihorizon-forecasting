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

from extract.stations import STATIONS, WIND_COLUMNS, flag_suspect_wind, load_station_data  # noqa: E402
from machine_learning import run_experiment  # noqa: E402
from machine_learning.experiment import (  # noqa: E402
    CV_FOLDS,
    HORIZONS,
    TARGETS,
    TEST_START,
    TUNED_MODELS,
    WINDOW_SIZE,
    Samples,
    blocked_folds,
    build_samples,
    fit_predict,
    prepare_features,
    split_samples,
    tuned_params_path,
)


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

    def test_each_quality_check_flags_only_its_own_case(self):
        hours = 24
        speed = pd.Series(np.linspace(1, 3, hours))
        df = pd.DataFrame(dict(zip(WIND_COLUMNS, [speed, speed + 2, speed * 50])))
        self.assertFalse(flag_suspect_wind(df).any(axis=None))
        df.loc[2, WIND_COLUMNS[0]] = 0
        df.loc[4, WIND_COLUMNS[1]] = 0.5
        df.loc[6, WIND_COLUMNS[2]] = 400
        df.loc[10:15, WIND_COLUMNS[1]] = 5
        df.loc[17:21, WIND_COLUMNS[1]] = 6
        flags = flag_suspect_wind(df)
        found = {name: list(np.flatnonzero(flags[name])) for name in flags}
        self.assertEqual(
            found,
            {
                "zero_speed_with_direction": [2],
                "gust_below_speed": [4],
                "out_of_range": [6],
                "stuck_value": list(range(10, 16)),
            },
        )

    def test_flagged_hours_are_blank_and_the_paper_station_is_untouched(self):
        expected = {"A309": 22, "A206": 6, "A827": 6}
        for code in STATIONS:
            with self.subTest(code):
                raw, _ = quiet(load_station_data, code, quality_control=False)
                clean, n_flagged = quiet(load_station_data, code)
                self.assertEqual(n_flagged, expected.get(code, 0))
                flagged = flag_suspect_wind(raw).any(axis=1)
                self.assertTrue(clean.loc[flagged, WIND_COLUMNS].isna().all(axis=None))
                pd.testing.assert_frame_equal(clean[~flagged], raw[~flagged])


class RevisedProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Campos Novos has gaps scattered over both years
        cls.raw, _ = quiet(load_station_data, "A898")
        cls.observed = cls.raw.set_index("Datetime")[TARGETS["ws"]]
        cls.data = quiet(prepare_features, cls.raw, "ws")
        cls.samples = {h: build_samples(cls.data, "ws", h) for h in HORIZONS}

    def test_target_and_lags_are_at_the_exact_hours(self):
        for h, s in self.samples.items():
            self.assertTrue((s.target_time - s.origin == pd.Timedelta(hours=h)).all())
            np.testing.assert_array_equal(s.y, self.observed.loc[s.target_time])
            for lag in range(1, WINDOW_SIZE + 1):
                past = self.observed.loc[s.origin - pd.Timedelta(hours=lag)]
                np.testing.assert_array_equal(s.X[f"{TARGETS['ws']}_lag{lag}"], past)

    def test_training_never_reaches_the_test_period(self):
        for s in self.samples.values():
            train, test = split_samples(s)
            self.assertLess(train.target_time.max(), TEST_START)
            self.assertGreaterEqual(test.origin.min(), TEST_START)

    def test_blocked_folds_cover_training_once_without_overlap(self):
        train, _ = split_samples(self.samples[12])
        lag = pd.Timedelta(hours=WINDOW_SIZE)
        held_out_count = np.zeros(len(train), dtype=int)
        for fit, held_out in blocked_folds(train):
            held_out_count += held_out
            fitting, query = train.take(fit), train.take(held_out)
            used = set()
            for k in range(-WINDOW_SIZE, 13):
                used.update(fitting.origin + pd.Timedelta(hours=k))
            self.assertFalse(used & set(query.target_time))
            self.assertFalse(used & set(query.origin - lag))
            self.assertEqual(query.origin.dt.month.nunique(), 12)
        self.assertTrue((held_out_count == 1).all())
        self.assertEqual(CV_FOLDS, len(list(blocked_folds(train))))

    def test_persistence_repeats_the_value_at_the_origin(self):
        train, test = split_samples(self.samples[6])
        predictions, _ = fit_predict("Persistence", train, test, "ws")
        np.testing.assert_array_equal(predictions, self.observed.loc[test.origin])

    def test_climatology_ignores_the_test_targets(self):
        train, test = split_samples(self.samples[6])
        before, _ = fit_predict("Climatology", train, test, "ws")
        shifted = Samples(test.X, test.y + 100, test.origin, test.target_time)
        after, _ = fit_predict("Climatology", train, shifted, "ws")
        np.testing.assert_array_equal(before, after)
        self.assertFalse(np.isnan(before).any())


class Runner(unittest.TestCase):
    def test_mossoro_reproduces_the_published_benchmarks(self):
        with tempfile.TemporaryDirectory() as out:
            quiet(
                run_experiment.main,
                ["--station", "A318", "--protocol", "paper", "--models", *TUNED_MODELS, "--output-dir", out],
            )
            for target in TARGETS:
                key = ["Horizonte", "Modelo"]
                new = pd.read_csv(os.path.join(out, "A318", target, "metrics.csv")).set_index(key)
                paper = pd.read_csv(
                    os.path.join(ROOT, "results", "metrics", f"final_{target}_metrics_comparison.csv")
                ).set_index(key)
                paper = paper[paper.index.get_level_values("Modelo") != "TabPFN"]
                self.assertEqual(len(new), 16)
                np.testing.assert_allclose(new.loc[paper.index, paper.columns], paper, atol=1e-6)

    def test_tabpfn_is_opt_in(self):
        self.assertNotIn("TabPFN", run_experiment.parse_args(["--station", "A318"]).models)


class TabPFNRunner(unittest.TestCase):
    """Exercises the cloud path with a local stand-in for tabpfn_client."""

    def setUp(self):
        self.calls = calls = []
        self.fail_after = fail_after = [None]

        class FakeRegressor:
            def __init__(self, **settings):
                self.settings = settings

            def fit(self, X, y):
                self.mean = y.mean()

            def predict(self, X):
                if fail_after[0] is not None and len(calls) >= fail_after[0]:
                    raise RuntimeError("quota")
                calls.append(self.settings)
                self._last_meta = {"served": self.settings["model_path"]}
                return np.full(len(X), self.mean)

        self.quotes = quotes = []

        def estimate_cost(X_train, X_test, **options):
            quotes.append((len(X_train), len(X_test), options))
            return types.SimpleNamespace(estimated_cost=10)

        fake = types.SimpleNamespace(
            TabPFNRegressor=FakeRegressor,
            set_access_token=lambda token: None,
            get_api_usage=lambda: "",
            estimate_cost=estimate_cost,
        )
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = folder.name
        for patch in (
            mock.patch.dict(sys.modules, tabpfn_client=fake),
            mock.patch.dict(os.environ, API_KEY_TABPFN="secret-token"),
            mock.patch.object(run_experiment, "version", return_value="0"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def run_main(self, *extra):
        quiet(run_experiment.main, ["--station", "A318", "--target", "ws", "--output-dir", self.out, *extra])

    def test_run_pins_the_model_and_keeps_other_results(self):
        self.run_main("--models", "Persistence")
        self.run_main("--models", "TabPFN")
        self.assertEqual(len(self.calls), 20)
        self.assertTrue(all(c["model_path"] == "v3_default" and c["n_estimators"] == 8 for c in self.calls))
        folder = os.path.join(self.out, "A318", "ws")
        with open(os.path.join(folder, "run.json")) as f:
            text = f.read()
        self.assertNotIn("secret-token", text)
        record = json.loads(text)["models"]["TabPFN"]
        self.assertEqual(record["server_metadata"]["1"]["teste"], {"served": "v3_default"})
        metrics = pd.read_csv(os.path.join(folder, "metrics.csv"))
        self.assertEqual(set(metrics["Modelo"]), {"Persistence", "TabPFN"})
        self.assertEqual(set(json.loads(text)["models"]), {"Persistence", "TabPFN"})
        pd.testing.assert_frame_equal(pd.read_csv(os.path.join(self.out, "metrics_all.csv")), metrics)

    def test_results_of_different_setups_are_not_mixed(self):
        self.run_main("--models", "Persistence")
        with self.assertRaises(SystemExit):
            self.run_main("--models", "Persistence", "--protocol", "paper")

    def test_interrupted_run_resumes_without_repeating_requests(self):
        self.fail_after[0] = 7
        with self.assertRaises(RuntimeError):
            self.run_main("--models", "TabPFN")
        self.fail_after[0] = None
        self.run_main("--models", "TabPFN")
        self.assertEqual(len(self.calls), 20)

    def test_estimate_prices_the_same_requests_and_runs_none(self):
        self.run_main("--models", "TabPFN", "--estimate-only")
        self.assertEqual(len(self.quotes), 20)
        self.assertEqual({q[2]["model_version"] for q in self.quotes}, {"v3"})
        self.assertEqual(self.calls, [])
        self.assertEqual(os.listdir(self.out), [])


class FeatureSets(unittest.TestCase):
    def test_hour_cos_only_adds_one_column(self):
        raw, _ = quiet(load_station_data, "A318")
        base = quiet(prepare_features, raw, "ws", "paper")
        extended = quiet(prepare_features, raw, "ws")
        pd.testing.assert_frame_equal(extended.drop(columns="hour_cos"), base)
        self.assertLess(len(base["hour_sin"].round(9).unique()), 24)
        self.assertEqual(len(extended[["hour_sin", "hour_cos"]].round(9).drop_duplicates()), 24)
        self.assertNotEqual(tuned_params_path("A318"), tuned_params_path("A318", features="paper"))


if __name__ == "__main__":
    unittest.main()
