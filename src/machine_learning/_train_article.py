# %%
# =====================================================
# ARTIGO: COMPARAÇÃO MULTI-MODELO PARA PREVISÃO DE
# VELOCIDADE E RAJADA DO VENTO EM 10 ESTAÇÕES DO INMET
# =====================================================
# Modelos: XGBoost, TabPFN, CatBoost, Ridge, MLP-50
# Horizontes: h=1, 3, 6, 12
# Hiperparâmetros: tunados em _hyperparams_tuning.py
# Uso: python _train_article.py --station A309 --target raj --tabpfn TabPFN-3.5
# Por padrão, roda só a validação, dentro do ano de treino.
# O período de teste só é previsto com --final-test.
# =====================================================

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import xgboost as xgb
from catboost import CatBoostRegressor
from plotly.subplots import make_subplots
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from tabpfn_client import TabPFNRegressor, set_access_token

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
for _ in range(2):  # sobe 2 níveis: machine_learning -> src -> raiz
    PROJECT_ROOT = os.path.dirname(PROJECT_ROOT)

sys.path.append(os.path.join(PROJECT_ROOT, "src"))
from extract._load_article_data import STATIONS, load_station_data
from machine_learning.preprocesser import (
    build_feature_pipeline,
    compute_metrics,
    prepare_data_for_horizon,
    split_by_date,
)

# %%
# =====================================================
# CONFIGURAÇÃO
# =====================================================

# Nome de cada versão na API; os demais parâmetros são os padrões do cliente
TABPFN_MODELS = {
    "TabPFN-3.5": "v3.5_default",
    "TabPFN-3": "v3_default",
    "TabPFN-4": "v4_default",
}

parser = argparse.ArgumentParser()
parser.add_argument("--station", default="A318", choices=list(STATIONS))
parser.add_argument("--target", default="ws", choices=["ws", "raj"])
parser.add_argument("--tabpfn", nargs="+", default=[], choices=list(TABPFN_MODELS))
parser.add_argument("--final-test", action="store_true")
args = parser.parse_known_args()[0]  # ignora os argumentos do modo notebook

if args.tabpfn:
    set_access_token(os.getenv("API_KEY_TABPFN"))

CV_SPLITS = 3  # mesma validação do tuning
TARGET_COL = "Vel. Vento (m/s)" if args.target == "ws" else "Raj. Vento (m/s)"
SAVE_HTML = False  # True para salvar figuras em plots/
SHOW_FIGURES = args.final_test and args.station == "A318"
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots", args.station, args.target)

# Nomes de saida derivados da etapa e do alvo, para que uma rodada nao
# sobrescreva os resultados de outra.
METRICS_DIR = os.path.join(PROJECT_ROOT, "results", "stations", args.station)
os.makedirs(METRICS_DIR, exist_ok=True)
RUN_NAME = args.target + ("_tabpfn" if args.tabpfn else "")
VAL_PREDICTIONS_PATH = os.path.join(METRICS_DIR, f"val_results_{RUN_NAME}.csv")
VAL_METRICS_PATH = os.path.join(METRICS_DIR, f"val_{RUN_NAME}_metrics_comparison.csv")
PREDICTIONS_PATH = os.path.join(METRICS_DIR, f"final_results_{RUN_NAME}.csv")
METRICS_PATH = os.path.join(METRICS_DIR, f"final_{RUN_NAME}_metrics_comparison.csv")


def show(fig, name):
    """Exibe a figura (só no teste final de Mossoró) e, se SAVE_HTML=True, salva em plots/<name>.html"""
    if SHOW_FIGURES:
        fig.show()
    if SAVE_HTML:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        fig.write_html(os.path.join(PLOTS_DIR, f"{name}.html"))


with open(os.path.join(PROJECT_ROOT, "model_configs", "stations", args.station, "models_tuned.json")) as f:
    model_configs = json.load(f)

XGB_PARAMS = model_configs["XGBoost"]
CATBOOST_PARAMS = model_configs["CatBoost"]
RIDGE_PARAMS = model_configs["Ridge"]
MLP_PARAMS = model_configs["MLP-50"]

# %%
# =====================================================
# 1: CARGA E PRÉ-PROCESSAMENTO
# =====================================================

df_station = load_station_data(args.station)

# Transformação Seno/Cosseno da direção do vento
wind_dir_rad = np.deg2rad(df_station["Dir. Vento (m/s)"])
df_station["wind_sin_10m"] = np.sin(wind_dir_rad)
df_station["wind_cos_10m"] = np.cos(wind_dir_rad)

data = df_station.copy()
if TARGET_COL == "Vel. Vento (m/s)":
    drop_columns = [
        "Raj. Vento (m/s)",
        "Dir. Vento (m/s)",
        "Chuva (mm)",
        "Radiacao (KJ/m²)",
    ]
else:
    drop_columns = [
        "Vel. Vento (m/s)",
        "Dir. Vento (m/s)",
        "Chuva (mm)",
        "Radiacao (KJ/m²)",
    ]
data = data.drop(columns=drop_columns)
data["Datetime"] = pd.to_datetime(data["Datetime"])
data = data.sort_values("Datetime").reset_index(drop=True)

data = build_feature_pipeline(data, window_size=3, lag_cols=[TARGET_COL])

# As linhas incompletas só saem em prepare_data_for_horizon, depois do shift do alvo
print(f"Total de horas: {len(data)} | Completas: {len(data.dropna())}")
print(f"Período: {data['Datetime'].min()} até {data['Datetime'].max()}")
print(f"Colunas: {list(data.columns)}")

# Verificar gaps
time_diff = data.dropna()["Datetime"].diff()
gaps = time_diff[time_diff > pd.Timedelta("1 hour")]
if len(gaps) > 0:
    print(f"\n{len(gaps)} gaps encontrados nos dados:")
    # for idx, gap in gaps.head(5).items():
    #     gap_start = data.loc[idx - 1, "Datetime"]
    #     gap_end = data.loc[idx, "Datetime"]
    #     print(f"  Gap: {gap_start} -> {gap_end} ({gap})")
else:
    print("Dados contínuos sem gaps")


# %%
# =====================================================
# 2: FUNÇÕES AUXILIARES
# =====================================================

def get_models():
    """Retorna dicionário de modelos frescos (nova instância a cada chamada)."""
    return {
        "XGBoost": xgb.XGBRegressor(**XGB_PARAMS),
        "CatBoost": CatBoostRegressor(**CATBOOST_PARAMS),
        "Ridge": Ridge(**RIDGE_PARAMS),
        "MLP-50": MLPRegressor(**MLP_PARAMS),
        **{name: TabPFNRegressor(model_path=TABPFN_MODELS[name]) for name in args.tabpfn},
    }


# %%
# =====================================================
# 3: ANÁLISE DE FEATURES (pré-treino, h=1)
# =====================================================

print("=== ANÁLISE DE FEATURES ===\n")

X_h0, y_h0, dt_h0, feat_cols_h0 = prepare_data_for_horizon(
    data, TARGET_COL, horizon=1
)
X_h0, _, y_h0, _, _, _ = split_by_date(X_h0, y_h0, dt_h0, horizon=1)  # só o treino

# --- Mutual Information ---
print("Calculando Mutual Information...")
mi_scores = mutual_info_regression(X_h0, y_h0, random_state=42)
mi_df = pd.DataFrame(
    {
        "feature": feat_cols_h0,
        "MI": mi_scores,
    }
).sort_values("MI", ascending=False)

print(mi_df.to_string(index=False))

fig_mi = px.bar(
    mi_df,
    x="feature",
    y="MI",
    text="MI",
    title="Mutual Information com Vel. Vento (m/s)",
)
fig_mi.update_traces(texttemplate="%{text:.4f}", textposition="outside")
fig_mi.update_layout(height=450)
show(fig_mi, "mutual_information")

# %%
# =====================================================
# 4: VALIDAÇÃO NO ANO DE TREINO (TimeSeriesSplit)
# =====================================================
# horizons = list(range(1, MAX_HORIZON + 1))  # [0, 1, 2, ..., MAX_HORIZON]
horizons = [1, 3, 6, 12]  # Horizontes específicos para análise detalhada

if not args.final_test:
    val_predictions, val_rows = [], []
    for h in horizons:
        X, y, dt, _ = prepare_data_for_horizon(data, TARGET_COL, h)
        X_train, _, y_train, _, dt_train, _ = split_by_date(X, y, dt, h)

        # gap=h: nenhum alvo do ajuste cai dentro da parte avaliada
        folds = []
        for fit_idx, val_idx in TimeSeriesSplit(n_splits=CV_SPLITS, gap=h).split(X_train):
            scaler = StandardScaler()
            X_fit_scaled = scaler.fit_transform(X_train.iloc[fit_idx])
            X_val_scaled = scaler.transform(X_train.iloc[val_idx])
            fold = pd.DataFrame(
                {
                    "Datetime": dt_train.iloc[val_idx],
                    "Horizonte": h,
                    "Split": "validacao",
                    "Real": y_train.iloc[val_idx],
                }
            )
            for name, model in get_models().items():
                model.fit(X_fit_scaled, y_train.iloc[fit_idx].values)
                fold[name] = model.predict(X_val_scaled)
            folds.append(fold)

        df_h = pd.concat(folds)
        val_predictions.append(df_h)
        for name in get_models():
            m_val = compute_metrics(df_h["Real"], df_h[name])
            val_rows.append(
                {
                    "Horizonte": h,
                    "Modelo": name,
                    "RMSE_val": m_val["RMSE"],
                    "MBE_val": m_val["MBE"],
                    "R2_val": m_val["R2"],
                }
            )
            print(f"  h={h} {name}: RMSE_val={m_val['RMSE']:.3f}")

    pd.concat(val_predictions).to_csv(VAL_PREDICTIONS_PATH, index=False)
    pd.DataFrame(val_rows).to_csv(VAL_METRICS_PATH, index=False)
    print(f"Validacao salva em: {VAL_METRICS_PATH}")
    sys.exit()  # o período de teste, daqui em diante, só roda com --final-test

# %%
# =====================================================
# 4.1: LOOP PRINCIPAL — TREINO POR HORIZONTE (TESTE FINAL)
# =====================================================
df_val = pd.read_csv(VAL_METRICS_PATH)  # para aqui se a validação ainda não rodou

all_results = (
    {}
)  # all_results[h][model_name] = {y_pred_test, metrics_test}

print(f"Iniciando treino para {len(horizons)} horizontes: {horizons}\n")

for h in horizons:
    print(f"\n{'='*60}")
    print(f"  HORIZONTE h={h} {'(instantâneo)' if h == 0 else f'(+{h}h)'}")
    print(f"{'='*60}")

    # 1. Preparar dados
    X, y, dt, feat_cols = prepare_data_for_horizon(data, TARGET_COL, h)
    print(f"Amostras: {len(X)} | Features: {len(feat_cols)}")

    # 2. Split em 16/08/2024
    X_train, X_test, y_train, y_test, dt_train, dt_test = split_by_date(
        X, y, dt, h
    )
    print(f"Treino: {len(X_train)} | Teste: {len(X_test)}")
    print(f"Treino: {dt_train.iloc[0]} -> {dt_train.iloc[-1]}")
    print(f"Teste:  {dt_test.iloc[0]} -> {dt_test.iloc[-1]}")

    # 3. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    y_train_vec = y_train.values
    y_test_vec = y_test.values

    horizon_results = {}

    # 4. Treinar modelos
    models = get_models()
    for name, model in models.items():
        print(f"\n  Treinando {name}...")
        model.fit(X_train_scaled, y_train_vec)

        y_pred_test = model.predict(X_test_scaled)

        m_test = compute_metrics(y_test_vec, y_pred_test)

        horizon_results[name] = {
            "y_pred_test": y_pred_test,
            "metrics_test": m_test,
            "model": model,
        }

        print(
            f"  {name}: RMSE_test={m_test['RMSE']:.3f} | R2_test={m_test['R2']:.3f}"
        )

    # Guardar metadados do horizonte
    all_results[h] = {
        "models": horizon_results,
        "y_train": y_train_vec,
        "y_test": y_test_vec,
        "dt_train": dt_train,
        "dt_test": dt_test,
        "feature_cols": feat_cols,
        "X_train": X_train,
        "X_test": X_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
    }

print(f"\n{'='*60}")
print("TREINO COMPLETO PARA TODOS OS HORIZONTES")
print(f"{'='*60}")

# %%
# =====================================================
# 4.2: DATAFRAME CONSOLIDADO DE PREDIÇÕES
# =====================================================

pred_rows = []
for h in all_results:
    h_data = all_results[h]
    model_names_h = list(h_data["models"].keys())

    for split, y_key, dt_key, pred_key in [
        ("teste", "y_test", "dt_test", "y_pred_test"),
    ]:
        n = len(h_data[y_key])
        for idx in range(n):
            row = {
                "Datetime": h_data[dt_key].iloc[idx],
                "Horizonte": h,
                "Split": split,
                "Real": h_data[y_key][idx],
            }
            for name in model_names_h:
                row[name] = h_data["models"][name][pred_key][idx]
            pred_rows.append(row)

df_predictions = pd.DataFrame(pred_rows)
df_predictions = df_predictions.sort_values(
    ["Horizonte", "Datetime"]
).reset_index(drop=True)

print(f"\nDataFrame de predições: {df_predictions.shape}")
print(df_predictions.head(10).to_string(index=False))
df_predictions.to_csv(PREDICTIONS_PATH, index=False)
print(f"Predicoes salvas em: {PREDICTIONS_PATH}")

# %%
# =====================================================
# 5: TABELA CONSOLIDADA DE MÉTRICAS
# =====================================================

rows = []
for h in horizons:
    for name, res in all_results[h]["models"].items():
        rows.append(
            {
                "Horizonte": h,
                "Modelo": name,
                "RMSE_test": res["metrics_test"]["RMSE"],
                "MBE_test": res["metrics_test"]["MBE"],
                "R2_test": res["metrics_test"]["R2"],
            }
        )

df_metrics = pd.DataFrame(rows)
# Gap = teste - validação (versões do TabPFN sem validação ficam vazias)
df_metrics = df_metrics.merge(df_val, on=["Horizonte", "Modelo"], how="left")
df_metrics["RMSE_gap"] = df_metrics["RMSE_test"] - df_metrics["RMSE_val"]
rmse_val = df_metrics.set_index(["Horizonte", "Modelo"])["RMSE_val"]
print("\n=== TABELA DE MÉTRICAS ===")
print(df_metrics.to_string(index=False))
df_metrics.to_csv(METRICS_PATH, index=False)
print(f"Metricas salvas em: {METRICS_PATH}")

# %%
# =====================================================
# 6: DEGRADAÇÃO DO RMSE POR HORIZONTE
# =====================================================

fig_deg = px.line(
    df_metrics,
    x="Horizonte",
    y="RMSE_test",
    color="Modelo",
    markers=True,
    title="Degradação do RMSE por Horizonte de Previsão - Período de Teste",
    labels={"RMSE_test": "RMSE (m/s)", "Horizonte": "Horizonte (h)"},
)
fig_deg.update_layout(height=500)
show(fig_deg, "rmse_por_horizonte")

# R² por horizonte
fig_r2 = px.line(
    df_metrics,
    x="Horizonte",
    y="R2_test",
    color="Modelo",
    markers=True,
    title="R² por Horizonte de Previsão - Período de Teste",
    labels={"R2_test": "R²", "Horizonte": "Horizonte (h)"},
)
fig_r2.update_layout(height=500)
show(fig_r2, "r2_por_horizonte")


# %%
# =====================================================
# 7: SCATTER PRED vs ACTUAL (horizonte selecionado)
# =====================================================

H_DETAIL = 12  # Horizonte para análises detalhadas (altere conforme necessário)

h_data = all_results[H_DETAIL]
model_names = list(h_data["models"].keys())
n_models = len(model_names)

fig_scatter = make_subplots(
    rows=1,
    cols=n_models,
    subplot_titles=[
        f"{name}: RMSE {h_data['models'][name]['metrics_test']['RMSE']:.3f}"
        for name in model_names
    ],
)

for i, name in enumerate(model_names, 1):
    res = h_data["models"][name]
    y_test = h_data["y_test"]
    y_pred = res["y_pred_test"]

    lims = [
        min(y_test.min(), y_pred.min()),
        max(y_test.max(), y_pred.max()),
    ]

    # Regressão linear dos pontos preditos
    coefs = np.polyfit(y_test, y_pred, 1)
    reg_y = np.poly1d(coefs)(lims)
    r2 = r2_score(y_test, y_pred)

    fig_scatter.add_trace(
        go.Scattergl(
            x=y_test,
            y=y_pred,
            mode="markers",
            marker=dict(size=3, opacity=0.3),
            name=name,
        ),
        row=1,
        col=i,
    )
    # Linha x=y (identidade) — suave
    fig_scatter.add_trace(
        go.Scatter(
            x=lims,
            y=lims,
            mode="lines",
            line=dict(color="silver", dash="dash", width=1.5),
            name="X=Y",
            showlegend=(i == 1),
        ),
        row=1,
        col=i,
    )
    # Reta de regressão linear
    fig_scatter.add_trace(
        go.Scatter(
            x=lims,
            y=reg_y,
            mode="lines",
            line=dict(color="crimson", width=1),
            name="Regressão",
            showlegend=(i == 1),
        ),
        row=1,
        col=i,
    )
    # Anotação: equação + R²
    fig_scatter.add_annotation(
        x=lims[0] + 0.05 * (lims[1] - lims[0]),
        y=lims[1] - 0.05 * (lims[1] - lims[0]),
        text=f"y = {coefs[0]:.2f}x + {coefs[1]:.2f}<br>R² = {r2:.4f}",
        showarrow=False,
        font=dict(size=10),
        align="left",
        xref=f"x{i}" if i > 1 else "x",
        yref=f"y{i}" if i > 1 else "y",
    )
    fig_scatter.update_xaxes(title_text="Real (m/s)", row=1, col=i)
    fig_scatter.update_yaxes(title_text="Predito (m/s)", row=1, col=i)

fig_scatter.update_layout(
    height=500,
    width=400 * n_models,
    title_text=f"Predito vs Real — Teste (h={H_DETAIL})",
)
show(fig_scatter, f"scatter_pred_vs_real_h{H_DETAIL}")


# %%
# =====================================================
# 8: SÉRIE TEMPORAL REAL vs PREDITO
# =====================================================

h_data = all_results[H_DETAIL]
dt_test = h_data["dt_test"]
y_test = h_data["y_test"]

# Plotar últimos 500 pontos para visualização
n_show = 500

fig_ts = go.Figure()

fig_ts.add_trace(
    go.Scattergl(
        x=dt_test.values[-n_show:],
        y=y_test[-n_show:],
        mode="lines",
        name="Real",
        line=dict(color="black", width=1),
    )
)

colors = {
    "XGBoost": "blue",
    "CatBoost": "orange",
    "Ridge": "green",
    "MLP-50": "purple",
    "TabPFN": "crimson",
}

for name, res in h_data["models"].items():
    fig_ts.add_trace(
        go.Scattergl(
            x=dt_test.values[-n_show:],
            y=res["y_pred_test"][-n_show:],
            mode="lines",
            name=name,
            line=dict(color=colors.get(name, "gray"), width=1, dash="dash"),
            opacity=0.8,
        )
    )

fig_ts.update_layout(
    title=f"Série Temporal: Real vs Predito — Teste (h={H_DETAIL}, últimos {n_show} pontos)",
    xaxis_title="Data/Hora",
    yaxis_title="Vel. Vento (m/s)",
    height=500,
)
show(fig_ts, f"serie_temporal_h{H_DETAIL}")


# %%
# =====================================================
# 9: ANÁLISE DE RESÍDUOS
# =====================================================

h_data = all_results[H_DETAIL]
y_test = h_data["y_test"]
dt_test = h_data["dt_test"]

ml_models = list(h_data["models"].keys())
n_ml = len(ml_models)

fig_resid = make_subplots(
    rows=2 * n_ml,
    cols=1,
    shared_xaxes=False,
    subplot_titles=[
        title
        for name in ml_models
        for title in [
            f"Resíduos ao longo do tempo ({name})",
            f"Distribuição dos resíduos ({name})",
        ]
    ],
    row_heights=[val for _ in range(n_ml) for val in [0.6 / n_ml, 0.4 / n_ml]],
    vertical_spacing=0.06,
)

for i, name in enumerate(ml_models):
    res = h_data["models"][name]
    residuals = y_test - res["y_pred_test"]
    row_base = i * 2

    fig_resid.add_trace(
        go.Scattergl(
            x=dt_test,
            y=residuals,
            mode="markers",
            marker=dict(size=2, opacity=0.3, color=colors.get(name, "teal")),
            name=f"Resíduo ({name})",
        ),
        row=row_base + 1,
        col=1,
    )
    fig_resid.add_hline(
        y=0, line_dash="dash", line_color="red", row=row_base + 1, col=1
    )

    fig_resid.add_trace(
        go.Histogram(x=residuals, nbinsx=60, name=f"Dist ({name})"),
        row=row_base + 2,
        col=1,
    )

fig_resid.update_layout(
    height=600 * n_ml,
    showlegend=False,
    title_text=f"Análise de Resíduos — Teste (h={H_DETAIL})",
)
show(fig_resid, f"analise_residuos_h{H_DETAIL}")


# %%
# =====================================================
# 10: DISTRIBUIÇÃO DOS DADOS (TREINO vs TESTE)
# =====================================================

h_data = all_results[1]

fig_dist = go.Figure()

fig_dist.add_trace(
    go.Histogram(
        x=h_data["y_train"],
        name=f"Treino (Média: {h_data['y_train'].mean():.2f} m/s)",
        opacity=0.5,
        nbinsx=50,
    )
)
fig_dist.add_trace(
    go.Histogram(
        x=h_data["y_test"],
        name=f"Teste (Média: {h_data['y_test'].mean():.2f} m/s)",
        opacity=0.5,
        nbinsx=50,
    )
)

fig_dist.update_layout(
    barmode="overlay",
    title="Distribuição da Velocidade do Vento: Treino vs Teste",
    xaxis_title="Velocidade do Vento (m/s)",
    yaxis_title="Frequência",
    height=450,
)
show(fig_dist, f"distribuicao_treino_teste")


# %%
# =====================================================
# 11: FEATURE IMPORTANCE (XGBoost)
# =====================================================

if (
    "XGBoost" in all_results[H_DETAIL]["models"]
    and "model" in all_results[H_DETAIL]["models"]["XGBoost"]
):
    xgb_model = all_results[H_DETAIL]["models"]["XGBoost"]["model"]
    feat_cols = all_results[H_DETAIL]["feature_cols"]

    imp_df = pd.DataFrame(
        {
            "feature": feat_cols,
            "importance": xgb_model.feature_importances_,
        }
    ).sort_values("importance", ascending=True)

    print("=== Feature Importance (XGBoost) ===")
    print(
        imp_df.sort_values("importance", ascending=False).to_string(
            index=False
        )
    )

    fig_imp = px.bar(
        imp_df,
        x="importance",
        y="feature",
        orientation="h",
        text="importance",
        title=f"XGBoost Feature Importance (h={H_DETAIL})",
    )
    fig_imp.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig_imp.update_layout(height=400)
    show(fig_imp, f"feature_importance_xgboost_h{H_DETAIL}")


# %%
# =====================================================
# 12: SHAP (XGBoost)
# =====================================================

import shap

if (
    "XGBoost" in all_results[H_DETAIL]["models"]
    and "model" in all_results[H_DETAIL]["models"]["XGBoost"]
):
    xgb_model = all_results[H_DETAIL]["models"]["XGBoost"]["model"]
    X_test_h = all_results[H_DETAIL]["X_test"]

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer(all_results[H_DETAIL]["X_test_scaled"])

    # Usar nomes das features para o plot
    shap_values.feature_names = list(X_test_h.columns)

    shap.summary_plot(
        shap_values,
        all_results[H_DETAIL]["X_test_scaled"],
        feature_names=list(X_test_h.columns),
        show=SHOW_FIGURES,
    )


# %%
# =====================================================
# 13: BIAS-VARIANCE (FLEXIBILIDADE vs RMSE)
# =====================================================

# Ordenar modelos por RMSE_val (proxy de flexibilidade): maior RMSE = menos flexível
h_bv = H_DETAIL
h_models = all_results[h_bv]["models"]
model_order = sorted(
    h_models.keys(),
    key=lambda name: rmse_val[h_bv, name],
    reverse=True,
)

rmse_val_vals = [rmse_val[h_bv, m] for m in model_order]
rmse_test_vals = [h_models[m]["metrics_test"]["RMSE"] for m in model_order]

fig_bv = go.Figure()

fig_bv.add_trace(
    go.Scatter(
        x=model_order,
        y=rmse_val_vals,
        mode="lines+markers",
        name="Validação",
        marker=dict(size=8, symbol="square"),
        line=dict(width=1),
    )
)

fig_bv.add_trace(
    go.Scatter(
        x=model_order,
        y=rmse_test_vals,
        mode="lines+markers",
        name="Teste",
        marker=dict(size=8, symbol="square"),
        line=dict(width=1, color="firebrick"),
    )
)

fig_bv.update_layout(
    title=f"Flexibilidade vs RMSE — Bias-Variance Tradeoff (h={h_bv})",
    xaxis_title="Flexibility Model",
    yaxis_title="RMSE (m/s)",
    height=500,
)
show(fig_bv, f"bias_variance_h{h_bv}")


# %%
# =====================================================
# 14: BIAS-VARIANCE TODOS OS HORIZONTES
# =====================================================
import plotly.colors as pc

# Ordenação fixa dos modelos (pela flexibilidade empírica em h=0)
h0_models = all_results[1]["models"]
model_order_all = sorted(
    h0_models.keys(),
    key=lambda name: rmse_val[1, name],
    reverse=True,
)

# Paleta sequencial: escuro (h=0) → claro (h=MAX_HORIZON)
n_horizons = len(horizons)
bv_colors = pc.sample_colorscale(
    "Teal_r", [i / (n_horizons - 1) for i in range(n_horizons)]
)

fig_bv_all = go.Figure()

for idx, h in enumerate(horizons):
    h_models_h = all_results[h]["models"]
    rmse_val_h = [rmse_val[h, m] for m in model_order_all]
    rmse_test = [
        h_models_h[m]["metrics_test"]["RMSE"] for m in model_order_all
    ]
    color = bv_colors[idx]

    fig_bv_all.add_trace(
        go.Scatter(
            x=model_order_all,
            y=rmse_val_h,
            mode="lines+markers",
            name=f"h={h} Validação",
            marker=dict(size=8, symbol="square"),
            line=dict(width=1, dash="dash", color=color),
            legendgroup=f"h{h}",
        )
    )
    fig_bv_all.add_trace(
        go.Scatter(
            x=model_order_all,
            y=rmse_test,
            mode="lines+markers",
            name=f"h={h} Teste",
            marker=dict(size=8, symbol="square"),
            line=dict(width=1, color=color),
            legendgroup=f"h{h}",
        )
    )

fig_bv_all.update_layout(
    title="Flexibilidade vs RMSE — Bias-Variance Tradeoff (todos os horizontes)",
    xaxis_title="Flexibility Model",
    yaxis_title="RMSE (m/s)",
    height=550,
)
show(fig_bv_all, "bias_variance_todos_horizontes")


# %%
