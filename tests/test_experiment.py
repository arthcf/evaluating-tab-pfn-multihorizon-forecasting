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
from sklearn.model_selection import TimeSeriesSplit

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from extract.stations import STATIONS, WIND_COLUMNS, flag_suspect_wind, load_station_data  # noqa: E402
from machine_learning import run_experiment  # noqa: E402
from machine_learning.compare_validation import change_in_validation_rmse  # noqa: E402
from machine_learning.experiment import (  # noqa: E402
    CV_SPLITS,
    FEATURE_SETS,
    HORIZONS,
    TABPFN_MODELS,
    TARGETS,
    TEST_START,
    TUNED_MODELS,
    WINDOW_SIZE,
    Samples,
    build_samples,
    fit_predict,
    prepare_features,
    split_samples,
    tuned_params_path,
    validation_folds,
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

    def test_validation_only_fits_on_the_past(self):
        for samples in self.samples.values():
            train, _ = split_samples(samples)
            for scheme, n_folds in {"time_series": CV_SPLITS, "holdout": 1}.items():
                folds = list(validation_folds(train, scheme))
                self.assertEqual(len(folds), n_folds)
                for fit, held_out in folds:
                    first = train.origin[held_out].min()
                    self.assertLess(train.target_time[fit].max(), first)
                    # Only the pairs that straddle the boundary are left out
                    self.assertTrue((train.target_time[~fit & (train.origin < first)] >= first).all())

    def test_validation_periods(self):
        train, _ = split_samples(self.samples[12])
        for (_, held_out), (_, rows) in zip(validation_folds(train), TimeSeriesSplit(CV_SPLITS).split(train.X)):
            np.testing.assert_array_equal(np.flatnonzero(held_out), rows)
        _, held_out = next(validation_folds(train, "holdout"))
        self.assertAlmostEqual(held_out.mean(), 0.2, places=3)
        self.assertEqual(np.flatnonzero(held_out)[-1], len(train) - 1)

    def test_the_test_year_cannot_change_the_training_data(self):
        after = self.raw["Datetime"] >= TEST_START
        columns = self.raw.columns[1:]
        changed = self.raw.astype(dict.fromkeys(columns, float))
        changed.loc[after, columns] = np.random.default_rng(0).uniform(0, 40, (int(after.sum()), len(columns)))
        data = quiet(prepare_features, changed, "ws")
        for h, original in self.samples.items():
            train, _ = split_samples(original)
            other, _ = split_samples(build_samples(data, "ws", h))
            pd.testing.assert_frame_equal(train.X, other.X)
            pd.testing.assert_series_equal(train.y, other.y)
            for (fit, held_out), (other_fit, other_held_out) in zip(validation_folds(train), validation_folds(other)):
                np.testing.assert_array_equal(fit, other_fit)
                np.testing.assert_array_equal(held_out, other_held_out)

    def test_persistence_repeats_the_value_at_the_origin(self):
        train, _ = split_samples(self.samples[6])
        predictions, _ = fit_predict("Persistence", train, train, "ws")
        np.testing.assert_array_equal(predictions, self.observed.loc[train.origin])

    def test_climatology_ignores_the_predicted_targets(self):
        train, _ = split_samples(self.samples[6])
        fit, held_out = next(validation_folds(train))
        train, query = train.take(fit), train.take(held_out)
        before, _ = fit_predict("Climatology", train, query, "ws")
        shifted = Samples(query.X, query.y + 100, query.origin, query.target_time)
        after, _ = fit_predict("Climatology", train, shifted, "ws")
        np.testing.assert_array_equal(before, after)
        self.assertFalse(np.isnan(before).any())


class Runner(unittest.TestCase):
    def compare_with_the_paper(self, split, *extra):
        name = "metrics_test.csv" if split == "test" else "metrics.csv"
        columns = [f"{metric}_{split}" for metric in ("RMSE", "MBE", "R2")]
        with tempfile.TemporaryDirectory() as out:
            quiet(
                run_experiment.main,
                ["--station", "A318", "--protocol", "paper", "--models", *TUNED_MODELS, "--output-dir", out, *extra],
            )
            for target in TARGETS:
                key = ["Horizonte", "Modelo"]
                new = pd.read_csv(os.path.join(out, "A318", target, name)).set_index(key)
                paper = pd.read_csv(
                    os.path.join(ROOT, "results", "metrics", f"final_{target}_metrics_comparison.csv")
                ).set_index(key)
                paper = paper[paper.index.get_level_values("Modelo") != "TabPFN"]
                self.assertEqual(len(new), 16)
                np.testing.assert_allclose(new.loc[paper.index, columns], paper[columns], atol=1e-6)

    def test_mossoro_reproduces_the_published_training_errors(self):
        self.compare_with_the_paper("train")

    @unittest.skipUnless(os.getenv("RUN_FINAL_TEST"), "predicts the test year; set RUN_FINAL_TEST=1")
    def test_mossoro_reproduces_the_published_test_errors(self):
        self.compare_with_the_paper("test", "--final-test")

    def test_the_test_year_is_opt_in(self):
        self.assertFalse(run_experiment.parse_args(["--station", "A318"]).final_test)

    def test_tabpfn_is_opt_in(self):
        self.assertFalse(set(run_experiment.parse_args(["--station", "A318"]).models) & set(TABPFN_MODELS))


class TabPFNRunner(unittest.TestCase):
    """Exercises the cloud path with a local stand-in for tabpfn_client and random observations."""

    def setUp(self):
        raw, _ = quiet(load_station_data, "A318")
        raw[raw.columns[1:]] = np.random.default_rng(0).uniform(1, 5, (len(raw), len(raw.columns) - 1))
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
            mock.patch.object(run_experiment, "load_station_data", return_value=(raw, 0)),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def run_main(self, *extra):
        quiet(run_experiment.main, ["--station", "A318", "--target", "ws", "--output-dir", self.out, *extra])

    def test_run_pins_the_model_and_keeps_other_results(self):
        self.run_main("--models", "Persistence")
        self.run_main("--models", "TabPFN-3.5")
        self.assertEqual(len(self.calls), 12)
        self.assertTrue(all(c["model_path"] == "v3.5_default" and c["n_estimators"] == 8 for c in self.calls))
        folder = os.path.join(self.out, "A318", "ws")
        with open(os.path.join(folder, "run.json")) as f:
            text = f.read()
        self.assertNotIn("secret-token", text)
        record = json.loads(text)["models"]["TabPFN-3.5"]
        self.assertEqual(record["server_metadata"]["1"]["validacao_0"], {"served": "v3.5_default"})
        metrics = pd.read_csv(os.path.join(folder, "metrics.csv"))
        self.assertEqual(set(metrics["Modelo"]), {"Persistence", "TabPFN-3.5"})
        self.assertEqual(set(json.loads(text)["models"]), {"Persistence", "TabPFN-3.5"})
        pd.testing.assert_frame_equal(pd.read_csv(os.path.join(self.out, "metrics_all.csv")), metrics)

    def test_default_run_never_predicts_the_test_year(self):
        self.run_main("--models", "Persistence", "TabPFN-3.5")
        folder = os.path.join(self.out, "A318", "ws")
        self.assertFalse([name for name in os.listdir(folder) if "test" in name])
        for model in ("Persistence", "TabPFN-3.5"):
            predictions = pd.read_csv(
                os.path.join(folder, f"predictions_{model}.csv.gz"), parse_dates=["Origem", "Tempo_alvo"]
            )
            self.assertEqual(set(predictions["Split"]), {"validacao"})
            self.assertLess(predictions["Tempo_alvo"].max(), TEST_START)
        self.assertFalse([c for c in pd.read_csv(os.path.join(folder, "metrics.csv")) if "test" in c or "gap" in c])

    def test_final_test_writes_apart_and_reports_the_gap(self):
        self.run_main("--models", "TabPFN-3.5")
        folder = os.path.join(self.out, "A318", "ws")
        with open(os.path.join(folder, "metrics.csv")) as f:
            validation = f.read()
        self.run_main("--models", "TabPFN-3.5", "--final-test")
        self.assertEqual(len(self.calls), 16)
        with open(os.path.join(folder, "metrics.csv")) as f:
            self.assertEqual(f.read(), validation)
        metrics = pd.read_csv(os.path.join(folder, "metrics_test.csv"))
        np.testing.assert_allclose(metrics["RMSE_gap"], metrics["RMSE_test"] - metrics["RMSE_val"])
        predictions = pd.read_csv(os.path.join(folder, "predictions_test_TabPFN-3.5.csv.gz"), parse_dates=["Origem"])
        self.assertEqual(set(predictions["Split"]), {"teste"})
        self.assertGreaterEqual(predictions["Origem"].min(), TEST_START)

    def test_results_of_different_setups_are_not_mixed(self):
        self.run_main("--models", "Persistence")
        with self.assertRaises(SystemExit):
            self.run_main("--models", "Persistence", "--protocol", "paper")

    def test_validation_schemes_are_not_mixed(self):
        self.run_main("--models", "Persistence")
        with self.assertRaises(SystemExit):
            self.run_main("--models", "Persistence", "--validation", "holdout")

    def test_interrupted_run_resumes_without_repeating_requests(self):
        self.fail_after[0] = 7
        with self.assertRaises(RuntimeError):
            self.run_main("--models", "TabPFN-3.5")
        self.fail_after[0] = None
        self.run_main("--models", "TabPFN-3.5")
        self.assertEqual(len(self.calls), 12)

    def test_estimate_prices_the_requested_stage_and_runs_none(self):
        self.run_main("--models", "TabPFN-3.5", "TabPFN-3", "--estimate-only")
        self.assertEqual([q[2]["model_version"] for q in self.quotes], ["v3.5"] * 12 + ["v3"] * 12)
        self.quotes.clear()
        self.run_main("--models", "TabPFN-4", "--final-test", "--estimate-only")
        self.assertEqual([q[2] for q in self.quotes], [{"model_version": "v4", "n_estimators": None}] * 4)
        self.assertEqual(self.calls, [])
        self.assertEqual(os.listdir(self.out), [])

    def test_versions_keep_their_own_settings_and_files(self):
        self.run_main("--models", "TabPFN-3.5")
        self.run_main("--models", "TabPFN-3")
        self.assertEqual(self.calls, [TABPFN_MODELS["TabPFN-3.5"]] * 12 + [TABPFN_MODELS["TabPFN-3"]] * 12)
        folder = os.path.join(self.out, "A318", "ws")
        for model in ("TabPFN-3.5", "TabPFN-3"):
            self.assertIn(f"predictions_{model}.csv.gz", os.listdir(folder))
        metrics = pd.read_csv(os.path.join(folder, "metrics.csv"))
        self.assertEqual(set(metrics["Modelo"]), {"TabPFN-3.5", "TabPFN-3"})

    def test_tabpfn_4_only_runs_in_the_final_test(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_main("--models", "TabPFN-4")


class FeatureSets(unittest.TestCase):
    def test_hour_cos_only_adds_one_column(self):
        raw, _ = quiet(load_station_data, "A318")
        base = quiet(prepare_features, raw, "ws", "paper")
        extended = quiet(prepare_features, raw, "ws")
        pd.testing.assert_frame_equal(extended.drop(columns="hour_cos"), base)
        self.assertLess(len(base["hour_sin"].round(9).unique()), 24)
        self.assertEqual(len(extended[["hour_sin", "hour_cos"]].round(9).drop_duplicates()), 24)

    def test_day_cos_tells_opposite_seasons_apart(self):
        raw, _ = quiet(load_station_data, "A318")
        hour = quiet(prepare_features, raw, "ws")
        both = quiet(prepare_features, raw, "ws", "hour_day_cos")
        pd.testing.assert_frame_equal(both.drop(columns="day_cos"), hour)
        days = raw["Datetime"].dt.dayofyear.nunique()
        self.assertLess(len(both["day_sin"].round(9).unique()), days)
        self.assertGreaterEqual(len(both[["day_sin", "day_cos"]].round(9).drop_duplicates()), 365)

    def test_each_set_has_its_own_folder(self):
        self.assertEqual(len({tuned_params_path("A318", features=f) for f in FEATURE_SETS}), len(FEATURE_SETS))

    def test_comparison_pairs_the_same_cases(self):
        def table(rmse):
            rows = [("A318", "ws", 1, model, value) for model, value in rmse.items()]
            return pd.DataFrame(rows, columns=["Estacao", "Alvo", "Horizonte", "Modelo", "RMSE_val"])

        change = change_in_validation_rmse(
            table({"Ridge": 2.0, "CatBoost": 1.0, "Climatology": 1.0}), table({"CatBoost": 0.9, "Climatology": 1.0})
        )
        self.assertEqual(list(change.index.get_level_values("Modelo")), ["CatBoost"])
        self.assertAlmostEqual(change.iloc[0], -10)


if __name__ == "__main__":
    unittest.main()
