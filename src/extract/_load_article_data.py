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


def load_station_data(station="A318") -> pd.DataFrame:
    """Load and concatenate the INMET hourly records of one station.

    Mossoró (A318) reads the two raw CSV exports in ``data/`` (Aug 2023 – Aug 2024
    and Aug 2024 – Aug 2025); the other stations read ``data/stations/<code>.csv``,
    in the same format. All use the INMET export conventions: ``;`` as the
    field delimiter, ``,`` as the decimal separator, dates as ``DD/MM/YYYY`` and
    hours as four-digit UTC strings (``HHMM``).

    The files are concatenated, sorted chronologically and de-duplicated on
    the timestamp, then ``Data`` and ``Hora (UTC)`` are collapsed into a single
    ``Datetime`` column placed first. Suspect wind records become missing values
    (:func:`mask_suspect_wind`).

    Args:
        station: INMET code, a key of ``STATIONS``.

    Returns:
        pd.DataFrame: hourly observations indexed by position, with ``Datetime``
        as the first column (ISO ``YYYY-MM-DDTHH:MM`` strings) followed by the
        17 measured variables. Returns an empty DataFrame if no input file is
        found.
    """
    # 1. Descobre o caminho absoluto para a pasta onde o script está ('.../src/extract')
    diretorio_atual = os.path.dirname(os.path.abspath(__file__))

    # 2. Sobe dois níveis para chegar na raiz do projeto
    raiz_do_projeto = os.path.join(diretorio_atual, "..", "..")

    # 3. Define os nomes dos arquivos que queremos ler
    nomes_dos_arquivos = [
        "inmet-mossoro-2023-2024.csv",
        "inmet-mossoro-2024-2025.csv",
    ]
    if station != "A318":
        nomes_dos_arquivos = [os.path.join("stations", f"{station}.csv")]

    # 4. Cria o caminho completo e absoluto para cada arquivo
    arquivos = [
        os.path.join(raiz_do_projeto, "data", nome) for nome in nomes_dos_arquivos
    ]

    lista_de_dfs = []
    print(f"Iniciando o carregamento dos dados da estação {station} ({STATIONS[station]})...")

    for arquivo in arquivos:
        if not os.path.exists(arquivo):
            print(f"Aviso: O arquivo {arquivo} não foi encontrado. Pulando...")
            continue

        print(f"Processando o arquivo: {arquivo}")
        try:
            df = pd.read_csv(
                arquivo, encoding="utf-8", delimiter=";", decimal=","
            )
            print(
                f"  - Arquivo lido com sucesso. ({df.shape[0]} linhas, {df.shape[1]} colunas)"
            )

            # Lógica para processar Data e Hora
            df["Hora_str"] = (
                df["Hora (UTC)"].astype(int).astype(str).str.zfill(4)
            )
            df["__dt"] = pd.to_datetime(
                df["Data"] + " " + df["Hora_str"],
                format="%d/%m/%Y %H%M",
                dayfirst=True,
            )
            df = df.drop(columns="Hora_str")

            lista_de_dfs.append(df)

        except Exception as e:
            print(f"  - Erro ao ler ou processar o arquivo {arquivo}: {e}")

    if not lista_de_dfs:
        print(
            "Nenhum arquivo da estação foi processado. Retornando DataFrame vazio."
        )
        return pd.DataFrame()

    print("Concatenando os dados de todos os arquivos...")
    df_final = pd.concat(lista_de_dfs, ignore_index=True)

    print("Ordenando os dados por data e hora...")
    df_final = df_final.sort_values("__dt").drop_duplicates(subset=["__dt"]).reset_index(drop=True)
    df_final = df_final.drop(columns="__dt")

    def fix_datetime(df):
        df = df.copy()
        df["Hora (UTC)"] = (df["Hora (UTC)"] / 100).astype(int)
        df["Datetime"] = pd.to_datetime(
            df["Data"] + " " + df["Hora (UTC)"].astype(str) + ":00",
            format="%d/%m/%Y %H:%M",
        )
        df["Datetime"] = df["Datetime"].dt.strftime("%Y-%m-%dT%H:%M")
        df.drop(columns=["Data", "Hora (UTC)"], inplace=True)
        cols = ["Datetime"] + [col for col in df.columns if col != "Datetime"]
        return df[cols]

    final_df = mask_suspect_wind(fix_datetime(df_final))
    print("\nCarregamento concluído com sucesso.")
    print(
        f"  - Shape final do DataFrame: ({final_df.shape[0]} linhas, {df_final.shape[1]} colunas)"
    )

    return final_df


def load_mossoro_data() -> pd.DataFrame:
    """Load the Mossoró/RN station, as in the submitted paper."""
    return load_station_data("A318")


if __name__ == "__main__":
    df_mossoro_station = load_mossoro_data()
    if not df_mossoro_station.empty:
        print("\n--- Cabeçalho do DataFrame final de Mossoró ---")
        print(df_mossoro_station.head())


# %%
