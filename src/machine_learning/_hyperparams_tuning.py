# %%
# =====================================================
# OTIMIZAÇÃO DE HIPERPARÂMETROS
# GridSearchCV + TimeSeriesSplit por modelo × horizonte
# Uma rodada por estação, alvo e horizonte
# Uso: python _hyperparams_tuning.py --station A309 --target raj --horizon 6
# Salva resultados em model_configs/stations/<estação>/<alvo>_h<horizonte>/
# =====================================================

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=UserWarning)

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

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument("--station", default="A318", choices=list(STATIONS))
parser.add_argument("--target", default="ws", choices=["ws", "raj"])
parser.add_argument("--horizon", type=int, default=1, choices=[1, 3, 6, 12])
args = parser.parse_args([] if "ipykernel" in sys.modules else None)  # no notebook, usa os padrões

STATION = args.station
HORIZON = args.horizon
TARGET_COL = "Vel. Vento (m/s)" if args.target == "ws" else "Raj. Vento (m/s)"
RUN_NAME = f"{args.target}_h{HORIZON}"
CV_SPLITS = 3
SCORING = "neg_root_mean_squared_error"
FORCE_RERUN = False  # True para ignorar resultados existentes

TUNED_DIR = os.path.join(PROJECT_ROOT, "model_configs", "stations", STATION, RUN_NAME)

MODELS = {
    "XGBoost": {
        "estimator": lambda: xgb.XGBRegressor(
            objective="reg:squarederror", random_state=42
        ),
        "grid": {
            "n_estimators": [100, 300, 500],
            "max_depth": [3, 4, 6],
            "learning_rate": [0.001, 0.01, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "min_child_weight": [1, 5],
        },
    },
    "CatBoost": {
        "estimator": lambda: CatBoostRegressor(random_state=42, verbose=0),
        "grid": {
            "iterations": [100, 300, 500],
            "depth": [3, 4, 6],
            "learning_rate": [0.001, 0.01, 0.1],
            "l2_leaf_reg": [3, 5],
            "random_strength": [1, 5],
        },
    },
    "Ridge": {
        "estimator": lambda: Ridge(random_state=42),
        "grid": {
            "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
            "solver": ["auto", "svd", "cholesky"],
        },
    },
    "MLP-50": {
        "estimator": lambda: MLPRegressor(
            max_iter=500, early_stopping=True, random_state=42
        ),
        "grid": {
            "hidden_layer_sizes": [(50,), (100,), (50, 50)],
            "activation": ["relu", "tanh"],
            "alpha": [0.0001, 0.001, 0.01],
            "learning_rate_init": [0.001, 0.01],
            "solver": ["adam", "lbfgs"],
        },
    },
}


def result_path(model_name):
    return os.path.join(TUNED_DIR, f"{model_name}.json")


def grid_size(grid):
    n = 1
    for v in grid.values():
        n *= len(v)
    return n


# %%
# =====================================================
# CARGA E PRÉ-PROCESSAMENTO
# =====================================================

df_station = load_station_data(STATION)

wind_dir_rad = np.deg2rad(df_station["Dir. Vento (m/s)"])
df_station["wind_sin_10m"] = np.sin(wind_dir_rad)
df_station["wind_cos_10m"] = np.cos(wind_dir_rad)

data = df_station.copy()
if TARGET_COL == "Vel. Vento (m/s)":
    drop_columns = [
        "Raj. Vento (m/s)", "Dir. Vento (m/s)",
        "Chuva (mm)", "Radiacao (KJ/m²)",
    ]
else:
    drop_columns = [
        "Vel. Vento (m/s)", "Dir. Vento (m/s)",
        "Chuva (mm)", "Radiacao (KJ/m²)",
    ]
data = data.drop(columns=drop_columns)
data["Datetime"] = pd.to_datetime(data["Datetime"])
data = data.sort_values("Datetime").reset_index(drop=True)

data = build_feature_pipeline(data, window_size=6, lag_cols=[TARGET_COL])

print(f"Amostras: {len(data)} | Período: {data['Datetime'].min()} → {data['Datetime'].max()}")
print(f"Features: {[c for c in data.columns if c != 'Datetime']}\n")

# %%
# =====================================================
# OTIMIZAÇÃO: um alvo e um horizonte por rodada
# =====================================================

os.makedirs(TUNED_DIR, exist_ok=True)
tscv = TimeSeriesSplit(n_splits=CV_SPLITS, gap=HORIZON)
summary = []

X, y, dt, feat_cols = prepare_data_for_horizon(data, TARGET_COL, HORIZON)
X_train, _, y_train, _, dt_train, _ = split_by_date(X, y, dt, HORIZON)

y_train_vec = y_train.values


def with_scaler(model):
    """Ajusta a escala dentro de cada fold, só com a parte de ajuste."""
    return Pipeline([("scaler", FeatureScaler()), ("model", model)])


print(f"{STATION} | {TARGET_COL} | HORIZONTE h={HORIZON} | Treino: {len(X_train)} amostras | Features: {len(feat_cols)}")
print(f"{'='*60}")

for model_name, cfg in MODELS.items():
    out_path = result_path(model_name)
    config = {
        "horizon": HORIZON,
        "scoring": SCORING,
        "train_end": str(dt_train.max()),
        "train_samples": len(X_train),
        "n_features": len(feat_cols),
        "feature_cols": feat_cols,
        "grid_searched": cfg["grid"],
    }

    if not FORCE_RERUN and os.path.exists(out_path):
        print(f"  {model_name}: já otimizado → {out_path} (use FORCE_RERUN=True para refazer)")
        with open(out_path) as f:
            existing = json.load(f)
        if existing["config"] != json.loads(json.dumps(config)):
            sys.exit(f"{out_path} foi feito com outros dados, features ou grade. Apague-o ou use FORCE_RERUN=True.")
        summary.append(existing["summary"])
        continue

    n_candidates = grid_size(cfg["grid"])
    print(f"\n  {model_name}: {n_candidates} combinações × {CV_SPLITS} folds...")

    estimator = with_scaler(cfg["estimator"]())
    grid = GridSearchCV(
        estimator,
        {f"model__{k}": v for k, v in cfg["grid"].items()},
        cv=tscv,
        scoring=SCORING,
        n_jobs=-1,
        verbose=0,
        return_train_score=True,
    )

    t0 = time.time()
    grid.fit(X_train, y_train_vec)
    elapsed = time.time() - t0

    cv_results = pd.DataFrame(grid.cv_results_)
    cv_results = cv_results.sort_values("rank_test_score")

    # Tira o prefixo do Pipeline: os nomes salvos são os que _train_article.py lê
    cv_results["params"] = [{k.removeprefix("model__"): v for k, v in p.items()} for p in cv_results["params"]]
    best_params = {k.removeprefix("model__"): v for k, v in grid.best_params_.items()}

    best_rmse = -grid.best_score_
    best_std = cv_results.iloc[0]["std_test_score"]

    print(f"  Best RMSE(CV): {best_rmse:.4f} ± {best_std:.4f} ({elapsed:.1f}s)")
    print(f"  Best params: {best_params}")

    top5 = cv_results.head(5)[
        ["rank_test_score", "mean_test_score", "std_test_score",
         "mean_train_score", "std_train_score", "params"]
    ].to_dict(orient="records")
    for row in top5:
        row["mean_test_score"] = float(row["mean_test_score"])
        row["std_test_score"] = float(row["std_test_score"])
        row["mean_train_score"] = float(row["mean_train_score"])
        row["std_train_score"] = float(row["std_train_score"])
        row["rank_test_score"] = int(row["rank_test_score"])
        for k, v in row["params"].items():
            if isinstance(v, (np.integer,)):
                row["params"][k] = int(v)
            elif isinstance(v, (np.floating,)):
                row["params"][k] = float(v)
            elif isinstance(v, (np.ndarray, list, tuple)):
                row["params"][k] = [int(x) if isinstance(x, (np.integer,)) else x for x in v]

    best_params_clean = {}
    for k, v in best_params.items():
        if isinstance(v, (np.integer,)):
            best_params_clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            best_params_clean[k] = float(v)
        elif isinstance(v, (np.ndarray, list, tuple)):
            best_params_clean[k] = [int(x) if isinstance(x, (np.integer,)) else x for x in v]
        else:
            best_params_clean[k] = v

    result = {
        "model": model_name,
        "best_params": best_params_clean,
        "summary": {
            "model": model_name,
            "best_rmse_cv": round(best_rmse, 4),
            "std_rmse_cv": round(float(best_std), 4),
            "n_candidates": n_candidates,
            "cv_folds": CV_SPLITS,
            "elapsed_seconds": round(elapsed, 1),
        },
        "top5_candidates": top5,
        "config": config,
    }

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  Salvo → {out_path}")

    summary.append(result["summary"])


# %%
# =====================================================
# RESUMO CONSOLIDADO
# =====================================================

df_summary = pd.DataFrame(summary)
print(f"\n{'='*60}")
print("RESUMO DA OTIMIZAÇÃO")
print(f"{'='*60}")
print(df_summary.to_string(index=False))

summary_path = os.path.join(TUNED_DIR, "_summary.csv")
df_summary.to_csv(summary_path, index=False)
print(f"\nResumo salvo → {summary_path}")

# %%
# =====================================================
# GERAR models_tuned.json CONSOLIDADO
# =====================================================
# Descomente para gerar:

BASE_PARAMS = {
    "XGBoost": {"objective": "reg:squarederror", "random_state": 42},
    "CatBoost": {"random_state": 42, "verbose": 0},
    "Ridge": {"random_state": 42},
    "MLP-50": {"max_iter": 500, "early_stopping": True, "random_state": 42, "learning_rate": "adaptive"},
}

tuned_configs = {}
for model_name in MODELS:
    path = result_path(model_name)
    if os.path.exists(path):
        with open(path) as f:
            r = json.load(f)
        params = {**BASE_PARAMS.get(model_name, {}), **r["best_params"]}
        tuned_configs[model_name] = params

out = os.path.join(TUNED_DIR, "models_tuned.json")
with open(out, "w") as f:
    json.dump(tuned_configs, f, indent=2)
print(f"Configs consolidadas → {out}")

# %%
# =====================================================
# COMPARAÇÃO: DEFAULT vs TUNADO
# =====================================================

import plotly.graph_objects as go
from plotly.subplots import make_subplots

PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots", "tuning", STATION, RUN_NAME)
SAVE_HTML = True
SHOW_FIGURES = False  # True para abrir cada figura no navegador


def show(fig, name):
    if SHOW_FIGURES:
        fig.show()
    if SAVE_HTML:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        fig.write_html(os.path.join(PLOTS_DIR, f"{name}.html"))


with open(os.path.join(PROJECT_ROOT, "model_configs", "models.json")) as f:
    default_configs = json.load(f)

DEFAULT_MODELS = {
    "XGBoost": xgb.XGBRegressor(**default_configs["xgboost"]),
    "CatBoost": CatBoostRegressor(**default_configs["catboost"]),
    "Ridge": Ridge(**default_configs["ridge"]),
    "MLP-50": MLPRegressor(**default_configs["mlp_50"]),
}

print(f"\n{'='*60}")
print(f"COMPARAÇÃO: DEFAULT vs TUNADO (CV no treino, {RUN_NAME})")
print(f"{'='*60}")

from sklearn.model_selection import cross_val_score

comparison_rows = []
for model_name in MODELS:
    tuned_path = result_path(model_name)
    if not os.path.exists(tuned_path):
        continue

    with open(tuned_path) as f:
        tuned_params = json.load(f)["best_params"]

    # Default
    default_model = DEFAULT_MODELS[model_name]
    default_scores = cross_val_score(
        with_scaler(default_model), X_train, y_train_vec,
        cv=tscv, scoring=SCORING,
    )
    default_rmse = -default_scores.mean()
    default_std = default_scores.std()

    # Tunado
    tuned_model = MODELS[model_name]["estimator"]()
    tuned_model.set_params(**tuned_params)
    tuned_scores = cross_val_score(
        with_scaler(tuned_model), X_train, y_train_vec,
        cv=tscv, scoring=SCORING,
    )
    tuned_rmse = -tuned_scores.mean()
    tuned_std = tuned_scores.std()

    diff = default_rmse - tuned_rmse
    print(f"  {model_name}: default={default_rmse:.4f}±{default_std:.4f} | tunado={tuned_rmse:.4f}±{tuned_std:.4f} | Δ={diff:+.4f}")

    comparison_rows.append({
        "Modelo": model_name,
        "RMSE_default": round(default_rmse, 4),
        "std_default": round(default_std, 4),
        "RMSE_tunado": round(tuned_rmse, 4),
        "std_tunado": round(tuned_std, 4),
        "melhoria": round(diff, 4),
    })

df_comparison = pd.DataFrame(comparison_rows)
print(f"\n{df_comparison.to_string(index=False)}")

comparison_path = os.path.join(TUNED_DIR, "_default_vs_tuned.csv")
df_comparison.to_csv(comparison_path, index=False)
print(f"Salvo → {comparison_path}")

# Plot
fig_comp = go.Figure()
fig_comp.add_trace(go.Bar(
    x=df_comparison["Modelo"],
    y=df_comparison["RMSE_default"],
    name="Default",
    text=df_comparison["RMSE_default"],
    textposition="outside",
    error_y=dict(type="data", array=df_comparison["std_default"]),
))
fig_comp.add_trace(go.Bar(
    x=df_comparison["Modelo"],
    y=df_comparison["RMSE_tunado"],
    name="Tunado",
    text=df_comparison["RMSE_tunado"],
    textposition="outside",
    error_y=dict(type="data", array=df_comparison["std_tunado"]),
))
fig_comp.update_layout(
    barmode="group",
    title=f"RMSE(CV): Default vs Tunado — {STATION}, {RUN_NAME}",
    yaxis_title="RMSE (m/s)",
    height=450,
)
show(fig_comp, "default_vs_tunado")

# %%
# =====================================================
# TOP 5 CANDIDATOS POR MODELO
# =====================================================

print(f"\n{'='*60}")
print("TOP 5 CANDIDATOS POR MODELO")
print(f"{'='*60}")

n_models = len(MODELS)
fig_top5 = make_subplots(
    rows=1, cols=n_models,
    subplot_titles=list(MODELS.keys()),
)

for i, model_name in enumerate(MODELS, 1):
    tuned_path = result_path(model_name)
    if not os.path.exists(tuned_path):
        continue

    with open(tuned_path) as f:
        top5 = json.load(f)["top5_candidates"]

    ranks = [f"#{r['rank_test_score']}" for r in top5]
    rmses = [-r["mean_test_score"] for r in top5]
    stds = [r["std_test_score"] for r in top5]

    print(f"\n  {model_name}:")
    for r, rmse, std in zip(ranks, rmses, stds):
        print(f"    {r}: RMSE = {rmse:.4f} ± {std:.4f}")

    fig_top5.add_trace(go.Bar(
        x=ranks,
        y=rmses,
        text=[f"{r:.4f}" for r in rmses],
        textposition="outside",
        error_y=dict(type="data", array=stds),
        name=model_name,
        showlegend=False,
    ), row=1, col=i)
    fig_top5.update_yaxes(title_text="RMSE (m/s)" if i == 1 else "", row=1, col=i)

fig_top5.update_layout(
    title=f"Top 5 Candidatos por Modelo — GridSearchCV ({STATION}, {RUN_NAME})",
    height=450,
    width=350 * n_models,
)
show(fig_top5, "top5_candidatos")

# %%
