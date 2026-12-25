"""Station registry and generic loader for the INMET hourly series.

Every station uses the same file layout as the original Mossoró exports, so the
rest of the pipeline does not depend on the station.
"""

import os
from dataclasses import dataclass

import pandas as pd

from extract._load_article_data import load_mossoro_data

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
STATIONS_DIR = os.path.join(DATA_DIR, "stations")
MASKS_PATH = os.path.join(STATIONS_DIR, "masks.csv")

PAPER_STATION = "A318"


@dataclass(frozen=True)
class Station:
    code: str
    name: str
    state: str


STATIONS = {
    s.code: s
    for s in [
        Station("A318", "Mossoró", "RN"),
        Station("A316", "Caicó", "RN"),
        Station("A330", "Paulistana", "PI"),
        Station("A354", "Oeiras", "PI"),
        Station("A206", "Chapadinha", "MA"),
        Station("A355", "Coruripe", "AL"),
        Station("A410", "Ilhéus", "BA"),
        Station("F501", "Belo Horizonte - Cercadinho", "MG"),
        Station("A898", "Campos Novos", "SC"),
        Station("A827", "Bagé", "RS"),
    ]
}


def _read_inmet_csv(path):
    df = pd.read_csv(path, encoding="utf-8-sig", sep=";", decimal=",", dtype={"Hora (UTC)": str})
    stamp = df["Data"] + " " + df["Hora (UTC)"].str.zfill(4)
    df.insert(0, "Datetime", pd.to_datetime(stamp, format="%d/%m/%Y %H%M"))
    df = df.drop(columns=["Data", "Hora (UTC)"])
    return df.sort_values("Datetime").drop_duplicates("Datetime").reset_index(drop=True)


def _apply_masks(df, code):
    masks = pd.read_csv(MASKS_PATH, sep=";", parse_dates=["start_utc", "end_utc"])
    n_masked = 0
    for mask in masks[masks["station"] == code].itertuples():
        rows = df["Datetime"].between(mask.start_utc, mask.end_utc)
        df.loc[rows, mask.columns.split("|")] = float("nan")
        n_masked += int(rows.sum())
    return df, n_masked


def load_station_data(code, apply_masks=True):
    """Load the hourly series of one station.

    A318 is read from the two CSVs used in the paper, so that its published
    results stay reproducible. The other stations are read from
    ``data/stations/<code>.csv``.

    Args:
        code: INMET station code, a key of :data:`STATIONS`.
        apply_masks: blank the suspicious periods listed in
            ``data/stations/masks.csv``, before any lag or target is built.

    Returns:
        tuple: ``(df, n_masked)``. ``df`` has a datetime64 ``Datetime`` column
        followed by the 17 measured variables; ``n_masked`` counts masked hours.
    """
    if code not in STATIONS:
        raise ValueError(f"Unknown station {code!r}. Available: {', '.join(STATIONS)}")

    if code == PAPER_STATION:
        df = load_mossoro_data()
        if df.empty:
            raise FileNotFoundError(f"No Mossoró CSV found in {DATA_DIR}")
        df["Datetime"] = pd.to_datetime(df["Datetime"])
    else:
        df = _read_inmet_csv(os.path.join(STATIONS_DIR, f"{code}.csv"))

    return _apply_masks(df, code) if apply_masks else (df, 0)
