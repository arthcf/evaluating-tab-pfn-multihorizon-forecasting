"""Compare two feature sets by their cross-validated RMSE. No model is run.

    python src/machine_learning/compare_validation.py --base hour_cos --other hour_day_cos
    python src/machine_learning/compare_validation.py --base paper --other hour_cos --exclude A309

Both sets must have been run by run_experiment.py. Negative values mean that
``--other`` has the lower error.
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from extract.stations import STATIONS
from machine_learning.experiment import FEATURE_SETS, PROJECT_ROOT, REFERENCE_MODELS, stations_folder


def change_in_validation_rmse(base, other):
    """Percentage change of ``RMSE_val`` for each case present in both tables."""
    key = ["Estacao", "Alvo", "Horizonte", "Modelo"]
    base, other = (table.set_index(key)["RMSE_val"] for table in (base, other))
    change = ((other / base - 1) * 100).dropna()
    # The reference forecasts use no features
    return change[~change.index.get_level_values("Modelo").isin(REFERENCE_MODELS)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, choices=FEATURE_SETS)
    parser.add_argument("--other", required=True, choices=FEATURE_SETS)
    parser.add_argument("--exclude", nargs="+", default=[], choices=list(STATIONS), help="stations left out")
    args = parser.parse_args(argv)

    tables = []
    for features in (args.base, args.other):
        path = os.path.join(PROJECT_ROOT, "results", stations_folder(features), "metrics_all.csv")
        if not os.path.exists(path):
            sys.exit(f"{path} not found. Run run_experiment.py --station all --features {features} first.")
        table = pd.read_csv(path)
        tables.append(table[~table["Estacao"].isin(args.exclude)])

    change = change_in_validation_rmse(*tables)
    n_stations = change.index.get_level_values("Estacao").nunique()
    groups = change.groupby(["Alvo", "Horizonte", "Modelo"])
    print(f"Mean change of the validation RMSE over {n_stations} stations, in %")
    print(groups.mean().unstack().round(1).to_string())
    print("\nStations where the error falls")
    print((change < 0).groupby(["Alvo", "Horizonte", "Modelo"]).sum().unstack().to_string())
    print(f"\nThe error falls in {(change < 0).sum()} of {len(change)} cases.")


if __name__ == "__main__":
    main()
