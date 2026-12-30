# %%
# =====================================================
# RESUMO DO TUNING E DA VALIDAÇÃO DOS BASELINES
# Lê os resultados de _hyperparams_tuning.py e _train_article.py
# Salva tabelas e figuras em results/tuning_validation/
# =====================================================

import json
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
for _ in range(2):
    PROJECT_ROOT = os.path.dirname(PROJECT_ROOT)

sys.path.append(os.path.join(PROJECT_ROOT, "src"))
from extract._load_article_data import STATIONS, load_station_data
from machine_learning.preprocesser import (
    FeatureScaler,
    build_feature_pipeline,
    prepare_data_for_horizon,
    split_by_date,
)

# %%
# =====================================================
# CONFIGURAÇÃO
# =====================================================

TARGETS = {"ws": "Vel. Vento (m/s)", "raj": "Raj. Vento (m/s)"}
TITLES = {"ws": "Wind Speed", "raj": "Wind Gust"}
HORIZONS = [1, 3, 6, 12]
MODEL_LABELS = {"XGBoost": "XGBoost", "CatBoost": "CatBoost", "Ridge": "Ridge", "MLP-50": "MLP"}  # nome nas figuras
MARKERS = {"XGBoost": "o", "CatBoost": "s", "Ridge": "^", "MLP-50": "D"}
COLORS_MPL = {"XGBoost": "#1f77b4", "CatBoost": "#ff7f0e", "Ridge": "#2ca02c", "MLP-50": "#9467bd"}
MODELS = list(MODEL_LABELS)

# Valores acima do máximo da grade, testados só onde o tuning escolheu o máximo
BEYOND_GRID = {"Ridge": ("alpha", [300.0, 1000.0, 3000.0]), "CatBoost": ("depth", [8])}
ESTIMATORS = {
    "Ridge": lambda params: Ridge(random_state=42, **params),
    "CatBoost": lambda params: CatBoostRegressor(random_state=42, verbose=0, **params),
}

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results", "tuning_validation")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(OUTPUT_DIR, f"{name}.{ext}"), dpi=300, bbox_inches="tight")


# %%
# =====================================================
# 1: LEITURA DO TUNING E DA VALIDAÇÃO
# =====================================================

val_tables, param_rows = [], []
for station in STATIONS:
    for target in TARGETS:
        path = os.path.join(PROJECT_ROOT, "results", "stations", station, f"val_{target}_metrics_comparison.csv")
        val_tables.append(pd.read_csv(path).assign(Estacao=station, Alvo=target))

        for h in HORIZONS:
            tuned_dir = os.path.join(PROJECT_ROOT, "model_configs", "stations", station, f"{target}_h{h}")
            comparison = pd.read_csv(os.path.join(tuned_dir, "_default_vs_tuned.csv")).set_index("Modelo")
            for model in MODELS:
                with open(os.path.join(tuned_dir, f"{model}.json")) as f:
                    tuned = json.load(f)
                default, best = comparison.loc[model, ["RMSE_default", "RMSE_tunado"]]
                param_rows.append(
                    {
                        "Estacao": station,
                        "Alvo": target,
                        "Horizonte": h,
                        "Modelo": model,
                        "RMSE_padrao": default,
                        "RMSE_ajustado": best,
                        "Tempo_s": tuned["summary"]["elapsed_seconds"],
                        **tuned["best_params"],
                    }
                )

df_val = pd.concat(val_tables, ignore_index=True)
df_params = pd.DataFrame(param_rows)
df_params["Ganho_pct"] = (1 - df_params["RMSE_ajustado"] / df_params["RMSE_padrao"]) * 100
df_val.to_csv(os.path.join(OUTPUT_DIR, "rmse_validacao.csv"), index=False)
df_params.convert_dtypes().to_csv(os.path.join(OUTPUT_DIR, "parametros_escolhidos.csv"), index=False)

# %%
# =====================================================
# 2: TABELAS-RESUMO
# =====================================================

rmse = df_val.pivot(index=["Alvo", "Horizonte", "Estacao"], columns="Modelo", values="RMSE_val")
ranking = rmse[MODELS].rank(axis=1)

print("\nRMSE DE VALIDAÇÃO, MÉDIA DAS ESTAÇÕES (m/s)")
print(rmse.groupby(["Alvo", "Horizonte"]).mean().round(3).to_string())
print("\nPOSIÇÃO MÉDIA DOS MODELOS (1 = MELHOR)")
print(ranking.groupby(["Alvo", "Horizonte"]).mean().round(2).to_string())
print(f"Vezes em primeiro lugar: {rmse[MODELS].idxmin(axis=1).value_counts().to_dict()} de {len(rmse)}")
print("\nGANHO MÉDIO DO TUNING SOBRE OS PARÂMETROS PADRÃO (%)")
print(df_params.groupby(["Modelo", "Horizonte"])["Ganho_pct"].mean().unstack().round(1).to_string())

# %%
# =====================================================
# 3: VALORES ALÉM DA GRADE (RIDGE E CATBOOST)
# =====================================================
# Mesma validação do tuning, com os outros parâmetros fixos nos escolhidos.
# Só informa se vale ampliar a grade; não altera os parâmetros salvos.

beyond_path = os.path.join(OUTPUT_DIR, "valores_alem_da_grade.csv")
if not os.path.exists(beyond_path):  # apague o arquivo para refazer
    beyond_rows = []
    for station in STATIONS:
        df_station = load_station_data(station)
        wind_dir_rad = np.deg2rad(df_station["Dir. Vento (m/s)"])
        df_station["wind_sin_10m"] = np.sin(wind_dir_rad)
        df_station["wind_cos_10m"] = np.cos(wind_dir_rad)
        df_station["Datetime"] = pd.to_datetime(df_station["Datetime"])

        for target, target_col in TARGETS.items():
            other_target = [col for col in TARGETS.values() if col != target_col]
            data = df_station.drop(columns=[*other_target, "Dir. Vento (m/s)", "Chuva (mm)", "Radiacao (KJ/m²)"])
            data = build_feature_pipeline(data, window_size=6, lag_cols=[target_col])

            for h in HORIZONS:
                X, y, dt, _ = prepare_data_for_horizon(data, target_col, h)
                X_train, _, y_train, _, _, _ = split_by_date(X, y, dt, h)

                for model, (param, values) in BEYOND_GRID.items():
                    tuned_path = os.path.join(
                        PROJECT_ROOT, "model_configs", "stations", station, f"{target}_h{h}", f"{model}.json"
                    )
                    with open(tuned_path) as f:
                        tuned = json.load(f)
                    best_params = tuned["best_params"]
                    if best_params[param] != max(tuned["config"]["grid_searched"][param]):
                        continue

                    for value in [best_params[param], *values]:
                        estimator = ESTIMATORS[model]({**best_params, param: value})
                        scores = cross_val_score(
                            Pipeline([("scaler", FeatureScaler()), ("model", estimator)]),
                            X_train,
                            y_train.values,
                            cv=TimeSeriesSplit(n_splits=3, gap=h),
                            scoring="neg_root_mean_squared_error",
                        )
                        beyond_rows.append(
                            {
                                "Estacao": station,
                                "Alvo": target,
                                "Horizonte": h,
                                "Modelo": model,
                                "Parametro": param,
                                "Valor": value,
                                "Escolhido": value == best_params[param],
                                "RMSE_val": -scores.mean(),
                            }
                        )
        print(f"  {station}: valores além da grade testados")
    pd.DataFrame(beyond_rows).to_csv(beyond_path, index=False)

df_beyond = pd.read_csv(beyond_path)
keys = ["Modelo", "Estacao", "Alvo", "Horizonte"]
chosen = df_beyond[df_beyond["Escolhido"]].set_index(keys)["RMSE_val"]
larger = df_beyond[~df_beyond["Escolhido"]].set_index([*keys, "Valor"])["RMSE_val"]
change = (larger / chosen - 1) * 100

print("\nVARIAÇÃO DO RMSE COM VALORES ALÉM DA GRADE (%, negativo = melhor)")
print(
    change.groupby(["Modelo", "Valor"])
    .agg(["count", "mean", "median", "min", "max", ("melhoram", lambda x: (x < 0).sum())])
    .round(2)
    .to_string()
)

# %%
# =====================================================
# 4: RMSE E R² POR HORIZONTE, MÉDIA DAS ESTAÇÕES
# =====================================================

fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.5), sharex=True)
panels = [
    (axes[0, 0], "ws", "RMSE_val", "RMSE (m/s)", "(a) Wind Speed — RMSE"),
    (axes[0, 1], "raj", "RMSE_val", "RMSE (m/s)", "(b) Wind Gust — RMSE"),
    (axes[1, 0], "ws", "R2_val", "R²", "(c) Wind Speed — R²"),
    (axes[1, 1], "raj", "R2_val", "R²", "(d) Wind Gust — R²"),
]


def plot_models(ax, df, column):
    for model in MODELS:
        line = df[df["Modelo"] == model].groupby("Horizonte")[column].mean()
        ax.plot(
            line.index,
            line.values,
            marker=MARKERS[model],
            color=COLORS_MPL[model],
            linewidth=1.4,
            markersize=5,
            label=MODEL_LABELS[model],
        )
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.5)
    ax.tick_params(labelsize=8)
    ax.xaxis.set_major_locator(ticker.FixedLocator(HORIZONS))


for ax, target, column, ylabel, title in panels:
    plot_models(ax, df_val[df_val["Alvo"] == target], column)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
for ax in axes[1]:
    ax.set_xlabel("Forecast Horizon (h)", fontsize=9)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.tight_layout(rect=[0, 0.06, 1, 1])
save(fig, "fig_val_rmse_r2_by_horizon")
plt.show()

# %%
# =====================================================
# 5: RMSE POR ESTAÇÃO E HORIZONTE
# =====================================================

for target in TARGETS:
    fig, axes = plt.subplots(2, 5, figsize=(12, 5), sharex=True)
    for ax, (station, name) in zip(axes.flat, STATIONS.items()):
        plot_models(ax, df_val[(df_val["Alvo"] == target) & (df_val["Estacao"] == station)], "RMSE_val")
        ax.set_title(f"{station} {name.split(' - ')[0].split('/')[0]}", fontsize=9.5, fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE (m/s)", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Forecast Horizon (h)", fontsize=9)

    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(TITLES[target], fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save(fig, f"fig_val_rmse_by_station_{target}")
    plt.show()

# %%
# =====================================================
# 6: GANHO DO TUNING SOBRE OS PARÂMETROS PADRÃO
# =====================================================
# Ganho otimista: medido nos mesmos folds que escolheram os parâmetros

fig, axes = plt.subplots(1, 4, figsize=(10, 3.2), sharey=True)
for ax, model in zip(axes, MODELS):
    gains = [df_params[(df_params["Modelo"] == model) & (df_params["Horizonte"] == h)]["Ganho_pct"] for h in HORIZONS]
    ax.boxplot(gains, tick_labels=HORIZONS, widths=0.55, showfliers=False, medianprops={"color": "black"})
    for i, gain in enumerate(gains, 1):
        ax.scatter(i + np.linspace(-0.15, 0.15, len(gain)), gain, s=9, color=COLORS_MPL[model], alpha=0.7, zorder=3)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title(MODEL_LABELS[model], fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Forecast Horizon (h)", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.5)
    ax.tick_params(labelsize=8)
axes[0].set_ylabel("Validation RMSE reduction\nover default parameters (%)", fontsize=9)
fig.tight_layout()
save(fig, "fig_val_tuning_gain")
plt.show()
