# %%
# =====================================================
# JUSTIFICATIVA DAS FEATURES
# Análise de correlação e distribuição para o artigo
# =====================================================

import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import xgboost as xgb
from catboost import CatBoostRegressor
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
for _ in range(2):
    PROJECT_ROOT = os.path.dirname(PROJECT_ROOT)

sys.path.append(os.path.join(PROJECT_ROOT, "src"))
from extract._load_article_data import STATIONS, load_station_data
from machine_learning.preprocesser import (
    TEST_START,
    FeatureScaler,
    create_derived_features,
    create_lag_features,
    create_temporal_features,
    prepare_data_for_horizon,
    split_by_date,
)

import json

with open(os.path.join(PROJECT_ROOT, "model_configs", "models.json")) as f:
    DEFAULT_PARAMS = json.load(f)

TARGETS = {
    "ws": "Vel. Vento (m/s)",
    "raj": "Raj. Vento (m/s)",
}
SAVE_HTML = False
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots", "feature_engineering")

# Figuras 5 e 6 do artigo (matplotlib, 300 dpi)
ARTICLE_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
os.makedirs(ARTICLE_DIR, exist_ok=True)
SAVE_ARTICLE = False  # True regrava as figuras publicadas


def show(fig, name):
    fig.show()
    if SAVE_HTML:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        fig.write_html(os.path.join(PLOTS_DIR, f"{name}.html"))


# %%
# =====================================================
# 1: CARGA DOS DADOS
# =====================================================

def load_features(station):
    data = load_station_data(station)

    wind_dir_rad = np.deg2rad(data["Dir. Vento (m/s)"])
    data["wind_sin_10m"] = np.sin(wind_dir_rad)
    data["wind_cos_10m"] = np.cos(wind_dir_rad)

    drop_columns = ["Dir. Vento (m/s)", "Chuva (mm)", "Radiacao (KJ/m²)"]
    data = data.drop(columns=drop_columns)
    data["Datetime"] = pd.to_datetime(data["Datetime"])
    data = data.sort_values("Datetime").reset_index(drop=True)

    return create_temporal_features(data)


station_data = {station: load_features(station) for station in STATIONS}
data = station_data["A318"]

# Correlações e autocorrelação justificam features, então usam só o ano de treino
data_train = data[data["Datetime"] < TEST_START]

print(f"Colunas disponíveis: {list(data.columns)}")

# %%
# =====================================================
# 2: AMPLITUDE — REDUNDÂNCIA DE MAX/MIN
# =====================================================

AMPLITUDE_PAIRS = {
    "temp": ("Temp. Max. (C)", "Temp. Min. (C)"),
    "umi": ("Umi. Max. (%)", "Umi. Min. (%)"),
    "orvalho": ("Pto Orvalho Max. (C)", "Pto Orvalho Min. (C)"),
    "pressao": ("Pressao Max. (hPa)", "Pressao Min. (hPa)"),
}

print("=" * 60)
print("ANÁLISE DE REDUNDÂNCIA: MAX vs MIN")
print("=" * 60)

corr_max_min = pd.DataFrame(
    {
        station: {
            name: df.loc[df["Datetime"] < TEST_START, col_max].corr(df[col_min])
            for name, (col_max, col_min) in AMPLITUDE_PAIRS.items()
        }
        for station, df in station_data.items()
    }
).T
print(corr_max_min.round(4).to_string())
print(f"Mínimo por variável: {corr_max_min.min().round(4).to_dict()}")

# %%
# =====================================================
# 3: AMPLITUDE — CORRELAÇÃO COM TARGETS (vel + rajada)
# =====================================================

for target_label, target_col in TARGETS.items():
    print(f"\n{'='*60}")
    print(f"CORRELAÇÃO AMPLITUDE COM {target_col}")
    print(f"{'='*60}")

    corr_rows = []
    for name, (col_max, col_min) in AMPLITUDE_PAIRS.items():
        amplitude = data_train[col_max] - data_train[col_min]

        corr_max = data_train[col_max].corr(data_train[target_col])
        corr_min = data_train[col_min].corr(data_train[target_col])
        corr_amp = amplitude.corr(data_train[target_col])

        corr_rows.append({"variável": col_max, "corr_target": round(corr_max, 4)})
        corr_rows.append({"variável": col_min, "corr_target": round(corr_min, 4)})
        corr_rows.append({"variável": f"{name}_amplitude", "corr_target": round(corr_amp, 4)})
        corr_rows.append({"variável": "---", "corr_target": None})

    df_corr = pd.DataFrame(corr_rows)
    print(df_corr.to_string(index=False))

# %%
# =====================================================
# 4: DESCRIBE COMPARATIVO — ORIGINAIS vs AMPLITUDE
# =====================================================

print(f"\n{'='*60}")
print("ESTATÍSTICAS DESCRITIVAS: ORIGINAIS vs AMPLITUDE")
print(f"{'='*60}")

for name, (col_max, col_min) in AMPLITUDE_PAIRS.items():
    amplitude = data[col_max] - data[col_min]
    amplitude.name = f"{name}_amplitude"

    df_compare = pd.DataFrame({
        col_max: data[col_max],
        col_min: data[col_min],
        f"{name}_amplitude": amplitude,
    })

    print(f"\n--- {name.upper()} ---")
    print(df_compare.describe().round(4).to_string())

# %%
# =====================================================
# 5: DISTRIBUIÇÃO — MAX/MIN vs AMPLITUDE
# =====================================================

for name, (col_max, col_min) in AMPLITUDE_PAIRS.items():
    amplitude = data[col_max] - data[col_min]

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[col_max, col_min, f"{name}_amplitude"],
    )

    fig.add_trace(go.Histogram(x=data[col_max], nbinsx=50, name=col_max), row=1, col=1)
    fig.add_trace(go.Histogram(x=data[col_min], nbinsx=50, name=col_min), row=1, col=2)
    fig.add_trace(go.Histogram(x=amplitude, nbinsx=50, name="Amplitude"), row=1, col=3)

    fig.update_layout(
        title=f"Distribuição: {name.upper()} — Originais vs Amplitude",
        height=350, showlegend=False,
    )
    show(fig, f"dist_{name}_amplitude")

# %%
# =====================================================
# 6: GRADIENTES — CORRELAÇÃO COM TARGETS (vel + rajada)
# =====================================================

GRADIENT_COLS = {
    "Pressao Ins. (hPa)": "pressao_gradient",
    "Temp. Ins. (C)": "temp_gradient",
}

for target_label, target_col in TARGETS.items():
    print(f"\n{'='*60}")
    print(f"GRADIENTES (diff) — CORRELAÇÃO COM {target_col}")
    print(f"{'='*60}")

    grad_rows = []
    for col_original, grad_name in GRADIENT_COLS.items():
        gradient = data_train[col_original].diff()

        corr_original = data_train[col_original].corr(data_train[target_col])
        corr_gradient = gradient.corr(data_train[target_col])

        grad_rows.append({"variável": col_original, "corr_target": round(corr_original, 4)})
        grad_rows.append({"variável": grad_name, "corr_target": round(corr_gradient, 4)})
        grad_rows.append({"variável": "---", "corr_target": None})

    df_grad = pd.DataFrame(grad_rows)
    print(df_grad.to_string(index=False))

# %%
# =====================================================
# 7: COMPARAÇÃO — VELOCIDADE vs RAJADA DO VENTO
# =====================================================

print(f"\n{'='*60}")
print("COMPARAÇÃO: Vel. Vento vs Raj. Vento")
print(f"{'='*60}")

vel_col, raj_col = TARGETS["ws"], TARGETS["raj"]

df_vento = pd.DataFrame({
    vel_col: data[vel_col],
    raj_col: data[raj_col],
})

print("\n--- Estatísticas Descritivas ---")
print(df_vento.describe().round(4).to_string())

print(f"\n  Correlação entre vel e rajada: {data_train[vel_col].corr(data_train[raj_col]):.4f}")
print(f"  Razão média rajada/vel: {data[raj_col].mean() / data[vel_col].mean():.2f}")

fig_vento = make_subplots(
    rows=1, cols=2,
    subplot_titles=[vel_col, raj_col],
)
fig_vento.add_trace(
    go.Histogram(x=data[vel_col], nbinsx=50, name=vel_col),
    row=1, col=1,
)
fig_vento.add_trace(
    go.Histogram(x=data[raj_col], nbinsx=50, name=raj_col),
    row=1, col=2,
)
fig_vento.update_layout(
    title="Distribuição: Velocidade vs Rajada do Vento",
    height=350, showlegend=False,
)
show(fig_vento, "dist_vel_vs_rajada")

# %%
# =====================================================
# 8: HEATMAP — CORRELAÇÃO DE TODAS AS FEATURES COM TARGET
# =====================================================

df_features = data_train.copy()
for name, (col_max, col_min) in AMPLITUDE_PAIRS.items():
    df_features[f"{name}_amplitude"] = df_features[col_max] - df_features[col_min]
for col_original, grad_name in GRADIENT_COLS.items():
    df_features[grad_name] = df_features[col_original].diff()

df_features = df_features.dropna()

numeric_cols = [c for c in df_features.columns if c not in ["Datetime"]]
corr_matrix = df_features[numeric_cols].corr()

fig_heat = px.imshow(
    corr_matrix,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1, zmax=1,
    title="Matriz de Correlação — Todas as Features",
)
fig_heat.update_layout(height=700, width=800)
show(fig_heat, "heatmap_correlacao")

# %%
# =====================================================
# 9: VALIDAÇÃO DAS FEATURES — 10 ESTAÇÕES, 4 BASELINES, SÓ O ANO DE TREINO
# =====================================================
# Mede as janelas de lags e as features originais (Max/Min, sem lags) contra as
# derivadas (amplitude+gradiente), com os parâmetros de models.json, antes do tuning.

HORIZONS = [1, 3, 6, 12]
WINDOW_SIZES = [0, 1, 3, 6]
CV_SPLITS = 3  # mesma validação do tuning e do treino
FORCE_RERUN = False  # True para ignorar resultados existentes

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "feature_engineering")
RESULTS_PATH = os.path.join(RESULTS_DIR, "val_features_comparison.csv")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODELS = {
    "XGBoost": xgb.XGBRegressor(**DEFAULT_PARAMS["xgboost"]),
    "CatBoost": CatBoostRegressor(**DEFAULT_PARAMS["catboost"]),
    "Ridge": Ridge(**DEFAULT_PARAMS["ridge"]),
    "MLP-50": MLPRegressor(**DEFAULT_PARAMS["mlp_50"]),
}
KEYS = ["Estacao", "Alvo", "Horizonte", "Features", "Janela", "Modelo"]


def feature_sets(df, target_col):
    """Uma tabela com todas as colunas, para que as configurações usem as mesmas horas."""
    lags = [f"{target_col}_lag{k}" for k in range(1, max(WINDOW_SIZES) + 1)]
    full = create_lag_features(create_derived_features(df), len(lags), [target_col])
    derived = [c for c in full.columns if c not in ["Datetime", *lags]]
    configs = {("derivadas", ws): derived + lags[:ws] for ws in WINDOW_SIZES}
    configs["originais", 0] = [c for c in df.columns if c != "Datetime"]
    return full.join(df[df.columns.difference(full.columns)]), configs


if FORCE_RERUN and os.path.exists(RESULTS_PATH):
    os.remove(RESULTS_PATH)
done = set()
if os.path.exists(RESULTS_PATH):
    done = set(pd.read_csv(RESULTS_PATH)[KEYS].itertuples(index=False, name=None))
    print(f"{len(done)} resultados já salvos em {RESULTS_PATH}")

for station, df_station in station_data.items():
    for target_label, target_col in TARGETS.items():
        other_target = TARGETS["raj" if target_label == "ws" else "ws"]
        full, configs = feature_sets(df_station.drop(columns=[other_target]), target_col)
        for h in HORIZONS:
            X, y, dt, _ = prepare_data_for_horizon(full, target_col, h)
            X_train, _, y_train, _, _, _ = split_by_date(X, y, dt, h)  # descarta o teste
            for (features, ws), cols in configs.items():
                for name, model in MODELS.items():
                    key = (station, target_label, h, features, ws, name)
                    if key in done:
                        continue
                    scores = cross_val_score(
                        Pipeline([("scaler", FeatureScaler()), ("model", model)]),
                        X_train[cols],
                        y_train.values,
                        cv=TimeSeriesSplit(n_splits=CV_SPLITS, gap=h),
                        scoring="neg_root_mean_squared_error",
                        error_score="raise",
                    )
                    # Salva a cada resultado: se cair, a próxima rodada continua daqui
                    row = pd.DataFrame([[*key, -scores.mean()]], columns=[*KEYS, "RMSE_val"])
                    row.to_csv(RESULTS_PATH, mode="a", header=not os.path.exists(RESULTS_PATH), index=False)
            print(f"  {station} | {target_label} | h={h}: ok")

df_val = pd.read_csv(RESULTS_PATH)
print(f"\nResultados: {len(df_val)} em {RESULTS_PATH}")

# Diferença das derivadas em relação às originais, as duas sem lags
df_feat = df_val[df_val["Janela"] == 0].pivot(
    index=["Estacao", "Alvo", "Horizonte", "Modelo"], columns="Features", values="RMSE_val"
)
diff_pct = (df_feat["derivadas"] / df_feat["originais"] - 1) * 100
print("\nDERIVADAS vs ORIGINAIS: diferença média do RMSE em % (negativo = derivadas melhores)")
print(diff_pct.unstack("Modelo").groupby(["Alvo", "Horizonte"]).mean().round(2).to_string())
print(f"Média geral: {diff_pct.mean():+.2f}% | Derivadas melhores em {(diff_pct < 0).sum()} de {len(diff_pct)}")

# %%
# =====================================================
# 10: AUTOCORRELAÇÃO DO TARGET
# =====================================================

TARGET_COL = TARGETS["ws"]

print(f"\n{'='*60}")
print(f"AUTOCORRELAÇÃO: {TARGET_COL}")
print(f"{'='*60}")

max_lag = 12
autocorr_values = []
for k in range(1, max_lag + 1):
    ac = data_train[TARGET_COL].autocorr(lag=k)
    autocorr_values.append({"lag (h)": k, "autocorrelação": round(ac, 4)})
    print(f"  lag={k:2d}h: {ac:.4f}")

df_autocorr = pd.DataFrame(autocorr_values)

fig_ac = px.bar(
    df_autocorr,
    x="lag (h)",
    y="autocorrelação",
    text="autocorrelação",
    title=f"Autocorrelação — {TARGET_COL}",
)
fig_ac.update_traces(texttemplate="%{text:.4f}", textposition="outside")
fig_ac.update_layout(height=400)
show(fig_ac, "autocorrelacao_target")

# %%
# =====================================================
# 11: ESCOLHA DA JANELA DE LAGS (VALIDAÇÃO)
# =====================================================
df_ws = df_val[df_val["Features"] == "derivadas"].pivot(
    index=["Alvo", "Horizonte", "Modelo", "Estacao"], columns="Janela", values="RMSE_val"
)
# Quanto cada janela fica acima da melhor, em %, dentro de cada combinação
increase = df_ws.div(df_ws.min(axis=1), axis=0).sub(1).mul(100)
mean_increase = increase.mean()

print("\nAUMENTO MÉDIO DO RMSE EM RELAÇÃO À MELHOR JANELA (%)")
for level in ["Alvo", "Horizonte", "Modelo", "Estacao"]:
    print(increase.groupby(level).mean().round(2).to_string(), "\n")
print(f"Geral: {mean_increase.round(2).to_dict()} | {len(increase)} combinações")
print(f"JANELA COM MENOR AUMENTO MÉDIO: {mean_increase.idxmin()} lags")

# %%
# =====================================================
# 12: WINDOW SIZE — FIGURA (WIND SPEED + WIND GUSTS)
# =====================================================

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, target_label, title in zip(axes, TARGETS, ["Wind Speed", "Wind Gusts"]):
    for h, line in increase.loc[target_label].groupby("Horizonte").mean().iterrows():
        ax.plot(line.index, line.values, marker="o", linewidth=2, label=f"h = {h}")
    ax.set_xlabel("Window Size (lags)", fontsize=12)
    ax.set_ylabel("Mean RMSE increase over the best window (%)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(WINDOW_SIZES)
    ax.grid(True, alpha=0.3)
axes[0].legend()

fig.suptitle("Validation RMSE by Window Lag Size — 10 stations, 4 models", fontsize=15, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig_rmse_window_size_validation.pdf"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(RESULTS_DIR, "fig_rmse_window_size_validation.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
# =====================================================
# 13: DISTRIBUIÇÃO — WIND SPEED vs WIND GUSTS (MATPLOTLIB)
# =====================================================

from matplotlib.gridspec import GridSpec

vel_col, raj_col = TARGETS["ws"], TARGETS["raj"]

stats = pd.DataFrame({
    "Wind Speed": data[vel_col].describe(),
    "Wind Gusts": data[raj_col].describe(),
}).loc[["mean", "std", "50%", "max"]].rename(index={"50%": "median"})
stats = stats.round(2)

fig = plt.figure(figsize=(14, 5))
gs = GridSpec(1, 3, width_ratios=[2, 1, 2], wspace=0.3)

ax1 = fig.add_subplot(gs[0])
ax1.hist(data[vel_col], bins=50, density=True, color="#1f77b4", edgecolor="white", alpha=0.85)
ax1.set_xlabel("Wind Speed (m/s)", fontsize=12)
ax1.set_ylabel("Density", fontsize=12)
ax1.set_title("Wind Speed", fontsize=14)
ax1.grid(True, alpha=0.3)

ax_table = fig.add_subplot(gs[1])
ax_table.axis("off")

cell_text = []
for idx in stats.index:
    cell_text.append([f"{stats.loc[idx, 'Wind Speed']:.2f}", f"{stats.loc[idx, 'Wind Gusts']:.2f}"])

table = ax_table.table(
    cellText=cell_text,
    rowLabels=[s.capitalize() for s in stats.index],
    colLabels=["Wind Speed", "Wind Gusts"],
    cellLoc="center",
    loc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if row == 0:
        cell.set_facecolor("#e8e8e8")
        cell.set_text_props(fontweight="bold")
    elif col == -1:
        cell.set_facecolor("#f5f5f5")
        cell.set_text_props(fontweight="bold")

ax2 = fig.add_subplot(gs[2])
ax2.hist(data[raj_col], bins=50, density=True, color="#ff7f0e", edgecolor="white", alpha=0.85)
ax2.set_xlabel("Wind Gusts (m/s)", fontsize=12)
ax2.set_ylabel("Density", fontsize=12)
ax2.set_title("Wind Gusts", fontsize=14)
ax2.grid(True, alpha=0.3)

fig.suptitle("Wind Speed vs Wind Gusts — Distribution and Descriptive Statistics", fontsize=15, y=1.02)
fig.tight_layout()
if SAVE_ARTICLE:
    fig.savefig(os.path.join(ARTICLE_DIR, "fig_dist_speed_vs_gusts.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(ARTICLE_DIR, "fig_dist_speed_vs_gusts.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
