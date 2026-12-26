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

# Wind quality control
WIND_COLUMNS = ["Vel. Vento (m/s)", "Raj. Vento (m/s)", "Dir. Vento (m/s)"]
MAX_WIND = 75  # m/s
STUCK_HOURS = 6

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
        Station("A309", "Arcoverde", "PE"),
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


def _repeated(values, hours):
    """Flag values that stay identical for at least ``hours`` consecutive hours."""
    run = (values != values.shift()).cumsum()
    return values.notna() & (values.groupby(run).transform("size") >= hours)


def flag_suspect_wind(df):
    """Flag the hours whose wind record is suspect, with one rule for all stations.

    The first three checks follow the WMO guidelines for automatic stations
    (Zahumensky, 2004). The last one adapts their persistence test to hourly data.
    No station records zero direction with zero speed, so the first check cannot
    tell a true calm from a failure and drops both.

    Args:
        df: hourly series without missing timestamps.

    Returns:
        DataFrame: one boolean column per check, aligned with ``df``.
    """
    speed, gust, direction = (df[column] for column in WIND_COLUMNS)
    return pd.DataFrame(
        {
            "zero_speed_with_direction": (speed == 0) & direction.notna() & (direction != 0),
            "gust_below_speed": gust < speed,
            "out_of_range": (speed > MAX_WIND) | (gust > MAX_WIND) | (direction > 360) | (direction < 0),
            "stuck_value": _repeated(speed, STUCK_HOURS)
            | _repeated(gust, STUCK_HOURS)
            | (_repeated(direction, STUCK_HOURS) & (speed > 0.1)),
        }
    )


def load_station_data(code, quality_control=True):
    """Load the hourly series of one station.

    A318 is read from the two CSVs used in the paper, so that its published
    results stay reproducible. The other stations are read from
    ``data/stations/<code>.csv``.

    Args:
        code: INMET station code, a key of :data:`STATIONS`.
        quality_control: blank speed, gust and direction in the hours flagged by
            :func:`flag_suspect_wind`, before any lag or target is built.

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

    if not quality_control:
        return df, 0
    flagged = flag_suspect_wind(df).any(axis=1)
    df.loc[flagged, WIND_COLUMNS] = float("nan")
    return df, int(flagged.sum())
