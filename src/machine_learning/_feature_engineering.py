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
from plotly.subplots import make_subplots
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
for _ in range(2):
    PROJECT_ROOT = os.path.dirname(PROJECT_ROOT)

sys.path.append(os.path.join(PROJECT_ROOT, "src"))
from extract._load_article_data import load_station_data
from machine_learning.preprocesser import (
    create_temporal_features,
    prepare_data_for_horizon,
    temporal_split,
)

import json

with open(os.path.join(PROJECT_ROOT, "model_configs", "models.json")) as f:
    XGB_PARAMS = json.load(f)["xgboost"]

TARGETS = {
    "ws": "Vel. Vento (m/s)",
    "raj": "Raj. Vento (m/s)",
}
TRAIN_RATIO = 0.5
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

df_mossoro = load_station_data("A318")

wind_dir_rad = np.deg2rad(df_mossoro["Dir. Vento (m/s)"])
df_mossoro["wind_sin_10m"] = np.sin(wind_dir_rad)
df_mossoro["wind_cos_10m"] = np.cos(wind_dir_rad)

data = df_mossoro.copy()
drop_columns = ["Dir. Vento (m/s)", "Chuva (mm)", "Radiacao (KJ/m²)"]
data = data.drop(columns=drop_columns)
data["Datetime"] = pd.to_datetime(data["Datetime"])
data = data.sort_values("Datetime").reset_index(drop=True)

data = create_temporal_features(data)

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

for name, (col_max, col_min) in AMPLITUDE_PAIRS.items():
    corr = data[col_max].corr(data[col_min])
    print(f"  corr({col_max}, {col_min}) = {corr:.4f}")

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
        amplitude = data[col_max] - data[col_min]

        corr_max = data[col_max].corr(data[target_col])
        corr_min = data[col_min].corr(data[target_col])
        corr_amp = amplitude.corr(data[target_col])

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
        gradient = data[col_original].diff()

        corr_original = data[col_original].corr(data[target_col])
        corr_gradient = gradient.corr(data[target_col])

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

print(f"\n  Correlação entre vel e rajada: {data[vel_col].corr(data[raj_col]):.4f}")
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

df_features = data.copy()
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
# 9: COMPARAÇÃO: FEATURES ORIGINAIS vs DERIVADAS — XGBOOST BASELINE
# =====================================================

print(f"\n{'='*60}")
print("COMPARAÇÃO: FEATURES ORIGINAIS vs DERIVADAS: XGBoost default — h=1")
print(f"{'='*60}")

from machine_learning.preprocesser import create_derived_features

HORIZON = 1
TARGET_COL = TARGETS["ws"]

def run_xgboost(df, label):
    X, y, dt, feat_cols = prepare_data_for_horizon(df, TARGET_COL, HORIZON)
    X_train, X_test, y_train, y_test, _, _ = temporal_split(X, y, dt, TRAIN_RATIO)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(X_train_s, y_train.values)

    y_pred = model.predict(X_test_s)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"  {label}: RMSE = {rmse:.4f} | Features: {len(feat_cols)}")
    return rmse

# Cenário 1: só variáveis originais (sem amplitude, sem gradiente)
df_original = data.drop(columns=[TARGETS["raj"]]).copy()
df_original = df_original.dropna()
rmse_original = run_xgboost(df_original, "Originais (Max+Min separados)")

# Cenário 2: com amplitude + gradiente (substituindo Max/Min)
df_derived = data.drop(columns=[TARGETS["raj"]]).copy()
df_derived = create_derived_features(df_derived)
df_derived = df_derived.dropna()
rmse_derived = run_xgboost(df_derived, "Derivadas (amplitude+gradiente)")

print(f"\n  Diferença: {rmse_original - rmse_derived:+.4f} m/s")
if rmse_derived <= rmse_original:
    print("  → Features derivadas mantêm ou melhoram o desempenho com menos colunas")
else:
    print("  → Features originais tiveram desempenho levemente melhor")

# %%
# =====================================================
# 10: AUTOCORRELAÇÃO DO TARGET
# =====================================================

print(f"\n{'='*60}")
print(f"AUTOCORRELAÇÃO: {TARGET_COL}")
print(f"{'='*60}")

max_lag = 12
autocorr_values = []
for k in range(1, max_lag + 1):
    ac = data[TARGET_COL].autocorr(lag=k)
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
# 11: COMPARAÇÃO DE WINDOW SIZE — XGBOOST BASELINE (h=1)
# =====================================================

from machine_learning.preprocesser import create_lag_features

print(f"\n{'='*60}")
print(f"COMPARAÇÃO DE WINDOW SIZE: XGBoost default — h={HORIZON}")
print(f"{'='*60}")

WINDOW_SIZES = [0, 1, 3, 6]

ws_results = []
for ws in WINDOW_SIZES:
    df_ws = data.drop(columns=[TARGETS["raj"]]).copy()
    df_ws = create_derived_features(df_ws)
    if ws > 0:
        df_ws = create_lag_features(df_ws, window_size=ws, lag_cols=[TARGET_COL])
    df_ws = df_ws.dropna()

    rmse = run_xgboost(df_ws, f"window_size={ws}")
    ws_results.append({"window_size": ws, "RMSE": round(rmse, 4)})

df_ws_results = pd.DataFrame(ws_results)
print(f"\n{df_ws_results.to_string(index=False)}")

fig_ws = px.line(
    df_ws_results,
    x="window_size",
    y="RMSE",
    markers=True,
    text="RMSE",
    title=f"RMSE por Window Size — XGBoost baseline (h={HORIZON})",
    labels={"window_size": "Window Size (lags)", "RMSE": "RMSE (m/s)"},
)
fig_ws.update_traces(texttemplate="%{text:.4f}", textposition="top center")
fig_ws.update_layout(height=400)
show(fig_ws, "rmse_por_window_size")

# %%
# =====================================================
# 12: WINDOW SIZE — SUBPLOT MATPLOTLIB (WIND SPEED + WIND GUSTS)
# =====================================================

import matplotlib.pyplot as plt

WINDOW_SIZES_PLOT = [0, 1, 3, 6]

def run_xgboost_for_target(df_base, target_col, other_target_col, horizon, window_sizes):
    results = []
    for ws in window_sizes:
        df_ws = df_base.drop(columns=[other_target_col]).copy()
        df_ws = create_derived_features(df_ws)
        if ws > 0:
            df_ws = create_lag_features(df_ws, window_size=ws, lag_cols=[target_col])
        df_ws = df_ws.dropna()

        X, y, dt, feat_cols = prepare_data_for_horizon(df_ws, target_col, horizon)
        X_train, X_test, y_train, y_test, _, _ = temporal_split(X, y, dt, TRAIN_RATIO)

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_train_s, y_train.values)

        y_pred = model.predict(X_test_s)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        results.append({"window_size": ws, "RMSE": round(rmse, 4)})
        print(f"  {target_col} | ws={ws}: RMSE = {rmse:.4f}")
    return pd.DataFrame(results)

df_ws_speed = run_xgboost_for_target(
    data, TARGETS["ws"], TARGETS["raj"], HORIZON, WINDOW_SIZES_PLOT
)
df_ws_gusts = run_xgboost_for_target(
    data, TARGETS["raj"], TARGETS["ws"], HORIZON, WINDOW_SIZES_PLOT
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(df_ws_speed["window_size"], df_ws_speed["RMSE"], marker="o", color="#1f77b4", linewidth=2)
for _, row in df_ws_speed.iterrows():
    ax1.annotate(f"{row['RMSE']:.4f}", (row["window_size"], row["RMSE"]),
                 textcoords="offset points", xytext=(0, 10), ha="center", fontsize=10)
ax1.set_xlabel("Window Size (lags)", fontsize=12)
ax1.set_ylabel("RMSE (m/s)", fontsize=12)
ax1.set_title("Wind Speed", fontsize=14)
ax1.set_xticks(WINDOW_SIZES_PLOT)
ax1.grid(True, alpha=0.3)

ax2.plot(df_ws_gusts["window_size"], df_ws_gusts["RMSE"], marker="o", color="#ff7f0e", linewidth=2)
for _, row in df_ws_gusts.iterrows():
    ax2.annotate(f"{row['RMSE']:.4f}", (row["window_size"], row["RMSE"]),
                 textcoords="offset points", xytext=(0, 10), ha="center", fontsize=10)
ax2.set_xlabel("Window Size (lags)", fontsize=12)
ax2.set_ylabel("RMSE (m/s)", fontsize=12)
ax2.set_title("Wind Gusts", fontsize=14)
ax2.set_xticks(WINDOW_SIZES_PLOT)
ax2.grid(True, alpha=0.3)

fig.suptitle("RMSE Variation by Window Lag Size — XGBoost (h=1)", fontsize=15, y=1.02)
fig.tight_layout()
if SAVE_ARTICLE:
    fig.savefig(os.path.join(ARTICLE_DIR, "fig_rmse_window_size.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(ARTICLE_DIR, "fig_rmse_window_size.png"), dpi=300, bbox_inches="tight")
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
