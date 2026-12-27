# %%
import os

import pandas as pd

STATIONS = {
    "A318": "Mossoró/RN",
    "A316": "Caicó/RN",
    "A309": "Arcoverde/PE",
    "A354": "Oeiras/PI",
    "A206": "Chapadinha/MA",
    "A355": "Coruripe/AL",
    "A410": "Ilhéus/BA",
    "F501": "Belo Horizonte - Cercadinho/MG",
    "A898": "Campos Novos/SC",
    "A827": "Bagé/RS",
}


def mask_suspect_wind(df):
    """Blank speed, gust and direction in hours with a suspect wind record.

    Same rule for every station: zero speed with non-zero direction, gust below
    speed, values out of range (WMO guidelines, Zahumensky 2004), or the same
    value for 6 h or more (their persistence test, adapted to hourly data).
    """
    cols = ["Vel. Vento (m/s)", "Raj. Vento (m/s)", "Dir. Vento (m/s)"]
    vel, raj, direcao = (df[c] for c in cols)

    def travado(s):
        return s.notna() & (s.groupby((s != s.shift()).cumsum()).transform("size") >= 6)

    suspeito = (
        ((vel == 0) & (direcao > 0))
        | (raj < vel)
        | (vel > 75) | (raj > 75) | (direcao > 360) | (direcao < 0)
        | travado(vel) | travado(raj) | (travado(direcao) & (vel > 0.1))
    )
    df.loc[suspeito, cols] = float("nan")
    print(f"  - Horas com vento suspeito descartadas: {suspeito.sum()}")
    return df


def load_station_data(station) -> pd.DataFrame:
    """Load the INMET hourly records of one station.

    Every station is read from ``data/stations/<code>.csv``, in the INMET export
    conventions: ``;`` as the field delimiter, ``,`` as the decimal separator,
    dates as ``DD/MM/YYYY`` and hours as four-digit UTC strings (``HHMM``).

    ``Data`` and ``Hora (UTC)`` are collapsed into a single ``Datetime`` column
    placed first. Suspect wind records become missing values
    (:func:`mask_suspect_wind`).

    Args:
        station: INMET code, a key of ``STATIONS``.

    Returns:
        pd.DataFrame: hourly observations indexed by position, with ``Datetime``
        as the first column (ISO ``YYYY-MM-DDTHH:MM`` strings) followed by the
        17 measured variables.
    """
    # Sobe dois níveis a partir de '.../src/extract' para chegar na raiz do projeto
    diretorio_atual = os.path.dirname(os.path.abspath(__file__))
    raiz_do_projeto = os.path.join(diretorio_atual, "..", "..")
    arquivo = os.path.join(raiz_do_projeto, "data", "stations", f"{station}.csv")

    print(f"Carregando os dados da estação {station} ({STATIONS[station]})...")
    df = pd.read_csv(arquivo, encoding="utf-8", delimiter=";", decimal=",")

    # Junta Data e Hora em uma única coluna, a primeira
    hora = df.pop("Hora (UTC)").astype(str).str.zfill(4)
    datetime = pd.to_datetime(df.pop("Data") + " " + hora, format="%d/%m/%Y %H%M")
    df.insert(0, "Datetime", datetime.dt.strftime("%Y-%m-%dT%H:%M"))

    df = mask_suspect_wind(df)
    print(f"  - Shape final do DataFrame: ({df.shape[0]} linhas, {df.shape[1]} colunas)")
    return df


if __name__ == "__main__":
    print(load_station_data("A318").head())


# %%
