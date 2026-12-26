import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

TEST_START = pd.Timestamp("2024-08-16")  # UTC, igual para todas as estações


class FeatureScaler(StandardScaler):
    """StandardScaler that leaves the sine and cosine columns as they are.

    They already lie in [-1, 1]. Fitted on a few months, ``day_sin`` barely varies
    and later months would reach about 20 standard deviations.
    """

    def fit(self, X, y=None):
        super().fit(X)
        cyclic = X.columns.str.contains("_sin|_cos")
        self.mean_[cyclic], self.scale_[cyclic] = 0, 1
        return self


def show(fig, name, save_html=False, plots_dir="plots"):
    """Display a Plotly figure and optionally write it to plots_dir/<name>.html."""
    fig.show()
    if save_html:
        os.makedirs(plots_dir, exist_ok=True)
        fig.write_html(os.path.join(plots_dir, f"{name}.html"))



def create_temporal_features(data):
    """Add cyclic time-of-day and time-of-year encodings.

    Only the sine component is kept for both encodings: as reported in the
    Methods, the cosine counterparts were dropped as redundant. Wind direction
    is encoded separately (sine *and* cosine) in the training scripts.

    Must run before :func:`create_derived_features` and the lag step, since it
    needs the raw ``Datetime`` column.

    Args:
        data: DataFrame with a datetime64 ``Datetime`` column.

    Returns:
        pd.DataFrame: copy with ``hour_sin`` and ``day_sin`` appended.
    """
    df = data.copy()

    print("Criando features temporais no dataframe original...")

    # Features temporais cíclicas
    df["hour_sin"] = np.sin(2 * np.pi * df["Datetime"].dt.hour / 24)
    # df["hour_cos"] = np.cos(2 * np.pi * df["Datetime"].dt.hour / 24)

    df["day_sin"] = np.sin(2 *np.pi * df["Datetime"].dt.dayofyear / 365)
    # df["day_cos"] = np.cos(2 * np.pi * df["Datetime"].dt.dayofyear / 365)

    print(f"Features criadas: {len(df.columns)} colunas totais")
    return df

def create_derived_features(df):
    """Add the physically motivated amplitude and gradient features.

    Builds four hourly amplitudes (Max - Min) for temperature, humidity, dew
    point and pressure — a proxy for atmospheric stability — and drops the eight
    source Max/Min columns, which correlate above 0.94 with each other. Then
    adds first differences (X_t - X_{t-1}) of instantaneous pressure and
    temperature, i.e. the barometric and thermal tendencies.

    Both operations are backward-looking, so they can safely run on the full
    series before the chronological split.

    Args:
        df: DataFrame carrying the raw INMET columns.

    Returns:
        pd.DataFrame: copy with the four ``*_amplitude`` and two ``*_gradient``
        columns added and the Max/Min columns removed.
    """
    data = df.copy()

    # Amplitudes — estabilidade atmosferica
    # Grande amplitude termica = atmosfera instavel = ventos mais variaveis
    data["temp_amplitude"] = data["Temp. Max. (C)"] - data["Temp. Min. (C)"]
    data["umi_amplitude"] = data["Umi. Max. (%)"] - data["Umi. Min. (%)"]
    data["orvalho_amplitude"] = data["Pto Orvalho Max. (C)"] - data["Pto Orvalho Min. (C)"]
    data["pressao_amplitude"] = data["Pressao Max. (hPa)"] - data["Pressao Min. (hPa)"]

    # Dropando as colunas originais de amplitude (max e min) para evitar redundancia
    excluded_cols = [
        "Temp. Max. (C)", "Temp. Min. (C)", 
        "Umi. Max. (%)", "Umi. Min. (%)", 
        "Pto Orvalho Max. (C)", "Pto Orvalho Min. (C)", 
        "Pressao Max. (hPa)", "Pressao Min. (hPa)"]
    data = data.drop(columns=excluded_cols)

    # Gradiente de pressao — tendencia barometrica
    # Queda de pressao = frente se aproximando = mudanca no regime de vento
    data["pressao_gradient"] = data["Pressao Ins. (hPa)"].diff()

    # Gradiente termico
    data["temp_gradient"] = data["Temp. Ins. (C)"].diff()

    return data

def create_lag_features(df, window_size=1, lag_cols=None):
    """Add autoregressive lags t-1 ... t-window_size.

    The paper lags only the target column, with ``window_size=3``; that value
    was selected by the ablation over {0, 1, 3, 6} shown in Figure 5.

    Args:
        df: engineered DataFrame.
        window_size: number of lags. 0 disables the step.
        lag_cols: columns to lag. Defaults to every column except ``Datetime``,
            ``hour_sin`` and ``day_sin``.

    Returns:
        pd.DataFrame: copy with ``<col>_lag<k>`` columns appended. Leading rows
        hold NaNs and are dropped downstream.
    """
    data = df.copy()
    if lag_cols is None:
        excluded = ["Datetime", "hour_sin", "day_sin"]
        lag_cols = [c for c in data.columns if c not in excluded]
    if window_size > 0:
        for lag in range(1, window_size + 1):
            for col in lag_cols:
                data[f"{col}_lag{lag}"] = data[col].shift(lag)
    return data


def build_feature_pipeline(df, window_size, lag_cols=None):
    """Run the full feature-engineering pipeline.

    The hour cosine is added here, not in :func:`create_temporal_features`, which
    ``_feature_engineering.py`` also uses to reproduce Figure 5 of the paper.

    Order matters: cyclic time encodings -> amplitudes and gradients -> lags.
    The lag step must come last so that the derived columns can themselves be
    lagged when requested.

    Args:
        df: raw DataFrame from :func:`load_station_data`.
        window_size: lag window passed to :func:`create_lag_features`.
        lag_cols: columns to lag; the paper passes ``[TARGET_COL]``.

    Returns:
        pd.DataFrame: engineered features, still containing the leading NaNs
        introduced by the diff and shift operations.
    """
    data = df.copy()

    # 1. Features temporais (precisam do Datetime)
    data = create_temporal_features(data)
    data["hour_cos"] = np.cos(2 * np.pi * data["Datetime"].dt.hour / 24)
    # data["day_cos"] = np.cos(2 * np.pi * data["Datetime"].dt.dayofyear / 365)

    # 2. Features derivadas (amplitudes e gradientes)
    data = create_derived_features(data)

    # 3. Lag features (devem ser os ultimos antes do dropna)
    data = create_lag_features(data, window_size, lag_cols)

    return data

def compute_metrics(y_true, y_pred):
    """Compute the evaluation metrics reported in the paper.

    Args:
        y_true: observed values.
        y_pred: predicted values.

    Returns:
        dict: ``RMSE`` (root mean squared error, m/s), ``MBE`` (mean bias error,
        m/s — negative means the model under-predicts), ``R2`` (coefficient of
        determination) and ``nRMSE`` (RMSE normalised by the observed range, in
        %). Only RMSE, MBE and R² are reported in Tables 1 and 2.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mbe = np.mean(y_pred - y_true)
    r2 = r2_score(y_true, y_pred)

    # nRMSE — RMSE normalizado pelo range dos dados observados
    # Permite comparacao entre estudos/locais
    y_range = y_true.max() - y_true.min()
    nrmse = (rmse / y_range) * 100 if y_range > 0 else np.nan  # em %

    return {
        "RMSE": rmse,
        "MBE": mbe,
        "R2": r2,
        "nRMSE": nrmse,
    }

def prepare_data_for_horizon(data, target_col, horizon):
    """Build the design matrix and target for one forecast horizon h.

    Implements the direct multi-horizon strategy: one independent model per
    horizon, with the target shifted by -h and the feature set held fixed.

    The shift counts rows, so ``data`` must still have one row per hour, missing
    values included: the target is then exactly h hours ahead. Incomplete rows are
    dropped here, after the shift.

    Args:
        data: engineered DataFrame (output of :func:`build_feature_pipeline`).
        target_col: name of the target column ("Vel. Vento (m/s)" or
            "Raj. Vento (m/s)").
        horizon: forecast horizon h in hours. The paper uses h = 1, 3, 6, 12.
            h=0 is a legacy instantaneous-regression mode, not used in the paper.

    Returns:
        tuple: ``(X, y, datetimes, feature_cols)``, already NaN-free for h>=1.
    """
    df = data.copy()

    if horizon == 0:
        # Regressão instantânea: prever vento a partir das outras variáveis no mesmo instante
        feature_cols = [c for c in df.columns if c not in ["Datetime", target_col]]
        y = df[target_col].copy()
        X = df[feature_cols].copy()
        datetimes = df["Datetime"].copy()
    else:
        # Forecasting: prever vento h horas à frente
        df["target"] = df[target_col].shift(-horizon)
        df_clean = df.dropna().reset_index(drop=True)
        feature_cols = [c for c in df_clean.columns if c not in ["Datetime", "target"]]
        y = df_clean["target"].copy()
        X = df_clean[feature_cols].copy()
        datetimes = df_clean["Datetime"].copy()

    return X, y, datetimes, feature_cols

def temporal_split(X, y, datetimes, train_ratio):
    """Split chronologically, without shuffling.

    The paper uses ``train_ratio=0.5``: the first year (Aug/2023 - Aug/2024) is
    the training partition and the second (Aug/2024 - Aug/2025) is the test
    partition. Order is preserved so no future information reaches the training
    set.

    Args:
        X: feature matrix.
        y: target vector.
        datetimes: timestamps aligned with X and y.
        train_ratio: fraction of the series assigned to training.

    Returns:
        tuple: ``(X_train, X_test, y_train, y_test, dt_train, dt_test)``.
    """
    n = len(X)
    split_idx = int(n * train_ratio)

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    dt_train, dt_test = datetimes.iloc[:split_idx], datetimes.iloc[split_idx:]

    return X_train, X_test, y_train, y_test, dt_train, dt_test


def split_by_date(X, y, datetimes, horizon):
    """Split at ``TEST_START``, the same date for every station.

    Training targets are all observed before that date and test origins start on
    it; the few rows whose target crosses the date are dropped.

    Args:
        X, y, datetimes: output of :func:`prepare_data_for_horizon`.
        horizon: forecast horizon h in hours.

    Returns:
        tuple: ``(X_train, X_test, y_train, y_test, dt_train, dt_test)``.
    """
    train = datetimes + pd.Timedelta(hours=horizon) < TEST_START
    test = datetimes >= TEST_START
    return X[train], X[test], y[train], y[test], datetimes[train], datetimes[test]
