# %%
# =====================================================
# ANÁLISE DE RESULTADOS — LEITURA DOS CSVs DE PREDIÇÕES
# =====================================================

import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as sp_stats
from scipy.stats import gaussian_kde
from sklearn.metrics import mean_squared_error, r2_score

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
for _ in range(2):
    PROJECT_ROOT = os.path.dirname(PROJECT_ROOT)

sys.path.append(os.path.join(PROJECT_ROOT, "src"))
from machine_learning.preprocesser import show

# %%
# =====================================================
# CONFIGURAÇÃO
# =====================================================

TARGET_COL = "Vel. Vento (m/s)"  # ["Vel. Vento (m/s)", "Raj. Vento (m/s)"]

MODEL_COLS = ["XGBoost", "CatBoost", "Ridge", "MLP-50", "TabPFN"]
COLORS = {
    "XGBoost": "blue",
    "CatBoost": "orange",
    "Ridge": "green",
    "MLP-50": "purple",
    "TabPFN": "crimson",
}

if TARGET_COL == "Vel. Vento (m/s)":
    predictions_file = "final_results_ws.csv"
    metrics_file = "final_ws_metrics_comparison.csv"
    PLOTS_SUBDIR = "ws"
else:
    predictions_file = "final_results_raj.csv"
    metrics_file = "final_raj_metrics_comparison.csv"
    PLOTS_SUBDIR = "raj"

PREDICTIONS_PATH = os.path.join(PROJECT_ROOT, predictions_file)
METRICS_PATH = os.path.join(PROJECT_ROOT, "results", "metrics", metrics_file)

PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots", PLOTS_SUBDIR)

save_html = False
h_detail = 1

# %%
# =====================================================
# 1: CARGA DOS CSVs
# =====================================================

df = pd.read_csv(PREDICTIONS_PATH, parse_dates=["Datetime"])
df_metrics = pd.read_csv(METRICS_PATH)

horizons = sorted(df["Horizonte"].unique())
model_cols = [c for c in MODEL_COLS if c in df.columns]

print(f"Predições: {df.shape}")
print(f"Horizontes: {horizons}")
print(f"Modelos: {model_cols}")
print(df.head())
print(f"\nMétricas: {df_metrics.shape}")
print(df_metrics.head())

# %%
# =====================================================
# 2: DEGRADAÇÃO DO RMSE POR HORIZONTE
# =====================================================

fig_deg = px.line(
    df_metrics, x="Horizonte", y="RMSE_test", color="Modelo",
    markers=True,
    title="Degradação do RMSE por Horizonte de Previsão - Período de Teste",
    labels={"RMSE_test": "RMSE (m/s)", "Horizonte": "Horizonte (h)"},
)
fig_deg.update_layout(height=500)
show(fig_deg, "rmse_por_horizonte", save_html, PLOTS_DIR)

fig_r2 = px.line(
    df_metrics, x="Horizonte", y="R2_test", color="Modelo",
    markers=True,
    title="R² por Horizonte de Previsão - Período de Teste",
    labels={"R2_test": "R²", "Horizonte": "Horizonte (h)"},
)
fig_r2.update_layout(height=500)
show(fig_r2, "r2_por_horizonte", save_html, PLOTS_DIR)

# %%
# =====================================================
# 3: SCATTER PRED vs ACTUAL (horizonte selecionado)
# =====================================================

df_test_h = df[(df["Horizonte"] == h_detail) & (df["Split"] == "teste")]
n_models = len(model_cols)

metrics_h = df_metrics[df_metrics["Horizonte"] == h_detail]

fig_scatter = make_subplots(
    rows=1, cols=n_models,
    subplot_titles=[
        f"{name}: RMSE {metrics_h[metrics_h['Modelo'] == name]['RMSE_test'].values[0]:.3f}"
        for name in model_cols
    ],
)

for i, name in enumerate(model_cols, 1):
    y_test = df_test_h["Real"].values
    y_pred = df_test_h[name].values

    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]

    coefs = np.polyfit(y_test, y_pred, 1)
    reg_y = np.poly1d(coefs)(lims)
    r2 = r2_score(y_test, y_pred)

    fig_scatter.add_trace(
        go.Scattergl(
            x=y_test, y=y_pred, mode="markers",
            marker=dict(size=3, opacity=0.3), name=name,
        ), row=1, col=i,
    )
    fig_scatter.add_trace(
        go.Scatter(
            x=lims, y=lims, mode="lines",
            line=dict(color="silver", dash="dash", width=1.5),
            name="X=Y", showlegend=(i == 1),
        ), row=1, col=i,
    )
    fig_scatter.add_trace(
        go.Scatter(
            x=lims, y=reg_y, mode="lines",
            line=dict(color="crimson", width=1),
            name="Regressão", showlegend=(i == 1),
        ), row=1, col=i,
    )
    fig_scatter.add_annotation(
        x=lims[0] + 0.05 * (lims[1] - lims[0]),
        y=lims[1] - 0.05 * (lims[1] - lims[0]),
        text=f"y = {coefs[0]:.2f}x + {coefs[1]:.2f}<br>R² = {r2:.4f}",
        showarrow=False, font=dict(size=10), align="left",
        xref=f"x{i}" if i > 1 else "x",
        yref=f"y{i}" if i > 1 else "y",
    )
    fig_scatter.update_xaxes(title_text="Real (m/s)", row=1, col=i)
    fig_scatter.update_yaxes(title_text="Predito (m/s)", row=1, col=i)

fig_scatter.update_layout(
    height=500, width=400 * n_models,
    title_text=f"Predito vs Real — Teste (h={h_detail})",
)
show(fig_scatter, f"scatter_pred_vs_real_h{h_detail}", save_html, PLOTS_DIR)

# %%
# =====================================================
# 4: SÉRIE TEMPORAL REAL vs PREDITO
# =====================================================

df_ts = df_test_h.sort_values("Datetime")
n_show = 500

fig_ts = go.Figure()
fig_ts.add_trace(go.Scattergl(
    x=df_ts["Datetime"].values[-n_show:],
    y=df_ts["Real"].values[-n_show:],
    mode="lines", name="Real",
    line=dict(color="black", width=1),
))

for name in model_cols:
    fig_ts.add_trace(go.Scattergl(
        x=df_ts["Datetime"].values[-n_show:],
        y=df_ts[name].values[-n_show:],
        mode="lines", name=name,
        line=dict(color=COLORS.get(name, "gray"), width=1, dash="dash"),
        opacity=0.8,
    ))

fig_ts.update_layout(
    title=f"Série Temporal: Real vs Predito — Teste (h={h_detail}, últimos {n_show} pontos)",
    xaxis_title="Data/Hora", yaxis_title="Vel. Vento (m/s)", height=500,
)
show(fig_ts, f"serie_temporal_h{h_detail}", save_html, PLOTS_DIR)

# %%
# =====================================================
# 5: ANÁLISE DE RESÍDUOS
# =====================================================

n_ml = len(model_cols)

fig_resid = make_subplots(
    rows=2 * n_ml, cols=1, shared_xaxes=False,
    subplot_titles=[
        title for name in model_cols
        for title in [f"Resíduos ao longo do tempo ({name})", f"Distribuição dos resíduos ({name})"]
    ],
    row_heights=[val for _ in range(n_ml) for val in [0.6 / n_ml, 0.4 / n_ml]],
    vertical_spacing=0.06,
)

for i, name in enumerate(model_cols):
    residuals = df_test_h["Real"].values - df_test_h[name].values
    row_base = i * 2

    fig_resid.add_trace(
        go.Scattergl(
            x=df_test_h["Datetime"], y=residuals,
            mode="markers",
            marker=dict(size=2, opacity=0.3, color=COLORS.get(name, "teal")),
            name=f"Resíduo ({name})",
        ), row=row_base + 1, col=1,
    )
    fig_resid.add_hline(y=0, line_dash="dash", line_color="red", row=row_base + 1, col=1)

    fig_resid.add_trace(
        go.Histogram(x=residuals, nbinsx=60, name=f"Dist ({name})"),
        row=row_base + 2, col=1,
    )

fig_resid.update_layout(
    height=600 * n_ml, showlegend=False,
    title_text=f"Análise de Resíduos — Teste (h={h_detail})",
)
show(fig_resid, f"analise_residuos_h{h_detail}", save_html, PLOTS_DIR)

# %%
# =====================================================
# 6: DISTRIBUIÇÃO DOS DADOS (TREINO vs TESTE)
# =====================================================

df_h1 = df[df["Horizonte"] == horizons[0]]
y_train = df_h1[df_h1["Split"] == "treino"]["Real"]
y_test_dist = df_h1[df_h1["Split"] == "teste"]["Real"]

fig_dist = go.Figure()
fig_dist.add_trace(go.Histogram(
    x=y_train, name=f"Treino (Média: {y_train.mean():.2f} m/s)",
    opacity=0.5, nbinsx=50,
))
fig_dist.add_trace(go.Histogram(
    x=y_test_dist, name=f"Teste (Média: {y_test_dist.mean():.2f} m/s)",
    opacity=0.5, nbinsx=50,
))
fig_dist.update_layout(
    barmode="overlay",
    title=f"Distribuição de {TARGET_COL}: Treino vs Teste",
    xaxis_title=TARGET_COL, yaxis_title="Frequência",
    height=450,
)
show(fig_dist, "distribuicao_treino_teste", save_html, PLOTS_DIR)

# %%
# =====================================================
# 7: KDE DOS ERROS ABSOLUTOS POR MODELO
# =====================================================

fig_kde = go.Figure()

for name in model_cols:
    abs_errors = np.abs(df_test_h["Real"].values - df_test_h[name].values)
    median_err = np.median(abs_errors)

    kde = gaussian_kde(abs_errors, bw_method="scott")
    x_range = np.linspace(0, np.percentile(abs_errors, 99), 300)
    kde_vals = kde(x_range)

    fig_kde.add_trace(go.Scatter(
        x=x_range, y=kde_vals, mode="lines",
        name=f"{name} (med={median_err:.3f})",
        line=dict(color=COLORS.get(name, "teal"), width=2),
        fill="tozeroy", opacity=0.4,
    ))

fig_kde.update_layout(
    title=f"Distribuição dos Erros Absolutos — Teste (h={h_detail})",
    xaxis_title="Erro Absoluto (m/s)", yaxis_title="Densidade",
    height=500,
)
show(fig_kde, f"kde_erros_absolutos_h{h_detail}", save_html, PLOTS_DIR)

# %%
# =====================================================
# 7.1: KDE DOS ERROS (COM SINAL) POR MODELO
# =====================================================

fig_kde_signed = go.Figure()

for name in model_cols:
    errors = df_test_h[name].values - df_test_h["Real"].values
    median_err = np.median(errors)

    kde = gaussian_kde(errors, bw_method="scott")
    x_range = np.linspace(np.percentile(errors, 1), np.percentile(errors, 99), 300)
    kde_vals = kde(x_range)

    fig_kde_signed.add_trace(go.Scatter(
        x=x_range, y=kde_vals, mode="lines",
        name=f"{name} (med={median_err:+.3f})",
        line=dict(color=COLORS.get(name, "teal"), width=2),
        fill="tozeroy", opacity=0.4,
    ))

fig_kde_signed.add_vline(x=0, line_dash="dash", line_color="black", line_width=1)
fig_kde_signed.update_layout(
    title=f"Distribuição dos Erros (Predito − Real) — Teste (h={h_detail})",
    xaxis_title="Erro (m/s)  ← subestima | superestima →", yaxis_title="Densidade",
    height=500,
)
show(fig_kde_signed, f"kde_erros_sinal_h{h_detail}", save_html, PLOTS_DIR)

# %%
# =====================================================
# 8: QQ-PLOT DOS RESÍDUOS
# =====================================================

fig_qq = make_subplots(
    rows=1, cols=len(model_cols),
    subplot_titles=model_cols,
)

for i, name in enumerate(model_cols, 1):
    residuals = df_test_h["Real"].values - df_test_h[name].values
    qq = sp_stats.probplot(residuals, dist="norm")
    theoretical, observed = qq[0]

    fig_qq.add_trace(
        go.Scattergl(
            x=theoretical, y=observed, mode="markers",
            marker=dict(size=3, opacity=0.4, color=COLORS.get(name, "teal")),
            name=name, showlegend=False,
        ), row=1, col=i,
    )
    lims = [min(theoretical.min(), observed.min()), max(theoretical.max(), observed.max())]
    fig_qq.add_trace(
        go.Scatter(
            x=lims, y=lims, mode="lines",
            line=dict(color="red", dash="dash", width=1),
            showlegend=False,
        ), row=1, col=i,
    )
    fig_qq.update_xaxes(title_text="Quantis Teóricos", row=1, col=i)
    fig_qq.update_yaxes(title_text="Quantis Observados", row=1, col=i)

fig_qq.update_layout(
    height=450, width=350 * len(model_cols),
    title_text=f"QQ-Plot dos Resíduos — Teste (h={h_detail})",
)
show(fig_qq, f"qq_plot_residuos_h{h_detail}", save_html, PLOTS_DIR)

# %%
# =====================================================
# FIGURAS PARA O ARTIGO (matplotlib)
# =====================================================

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

ARTICLE_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
os.makedirs(ARTICLE_DIR, exist_ok=True)

save_article = True

METRICS_DIR = os.path.join(PROJECT_ROOT, "results", "metrics")
ws_metrics = pd.read_csv(os.path.join(METRICS_DIR, "final_ws_metrics_comparison.csv"))
raj_metrics = pd.read_csv(os.path.join(METRICS_DIR, "final_raj_metrics_comparison.csv"))

MODEL_ORDER = ["XGBoost", "CatBoost", "Ridge", "MLP-50", "TabPFN"]
MARKERS = {"XGBoost": "o", "CatBoost": "s", "Ridge": "^", "MLP-50": "D", "TabPFN": "*"}
COLORS_MPL = {
    "XGBoost": "#1f77b4",
    "CatBoost": "#ff7f0e",
    "Ridge": "#2ca02c",
    "MLP-50": "#9467bd",
    "TabPFN": "#d62728",
}

# %%
# --- PLOT 1: RMSE & R² degradation by forecast horizon (2×2) ---

fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.5), sharex=True)

panels = [
    (axes[0, 0], ws_metrics,  "RMSE_test", "RMSE (m/s)",  "(a) Wind Speed — RMSE"),
    (axes[0, 1], raj_metrics, "RMSE_test", "RMSE (m/s)",  "(b) Wind Gust — RMSE"),
    (axes[1, 0], ws_metrics,  "R2_test",   "R²",          "(c) Wind Speed — R²"),
    (axes[1, 1], raj_metrics, "R2_test",   "R²",          "(d) Wind Gust — R²"),
]

for ax, df_m, col, ylabel, title in panels:
    for model in MODEL_ORDER:
        subset = df_m[df_m["Modelo"] == model].sort_values("Horizonte")
        ms = 7 if model == "TabPFN" else 5
        ax.plot(
            subset["Horizonte"], subset[col],
            marker=MARKERS[model], color=COLORS_MPL[model],
            linewidth=1.4, markersize=ms, label=model,
        )
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.5)
    ax.tick_params(labelsize=8)
    ax.xaxis.set_major_locator(ticker.FixedLocator([1, 3, 6, 12]))

axes[1, 0].set_xlabel("Forecast Horizon (h)", fontsize=9)
axes[1, 1].set_xlabel("Forecast Horizon (h)", fontsize=9)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, frameon=False)

fig.tight_layout(rect=[0, 0.06, 1, 1])

if save_article:
    fig.savefig(os.path.join(ARTICLE_DIR, "fig_rmse_r2_by_horizon.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(ARTICLE_DIR, "fig_rmse_r2_by_horizon.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
# --- PLOT 2: Scatter predicted vs actual — 2×5 grid (h=1 top, h=12 bottom) ---

ws_preds = pd.read_csv(os.path.join(PROJECT_ROOT, "final_results_ws.csv"))
raj_preds = pd.read_csv(os.path.join(PROJECT_ROOT, "final_results_raj.csv"))

SCATTER_HORIZONS = [1, 12]


def plot_scatter_grid(df_preds, df_metrics_src, target_label, fig_name):
    fig, axes = plt.subplots(
        len(SCATTER_HORIZONS), len(MODEL_ORDER),
        figsize=(12, 5.2), sharex=False, sharey=False,
    )

    for row, h in enumerate(SCATTER_HORIZONS):
        subset_h = df_preds[
            (df_preds["Horizonte"] == h) & (df_preds["Split"] == "teste")
        ]
        y_real = subset_h["Real"].values

        for col, model in enumerate(MODEL_ORDER):
            ax = axes[row, col]
            y_pred = subset_h[model].values

            vmin = min(y_real.min(), y_pred.min())
            vmax = max(y_real.max(), y_pred.max())
            margin = 0.03 * (vmax - vmin)
            lims = [vmin - margin, vmax + margin]

            coefs = np.polyfit(y_real, y_pred, 1)
            reg_line = np.poly1d(coefs)(lims)
            r2 = r2_score(y_real, y_pred)
            rmse = np.sqrt(mean_squared_error(y_real, y_pred))

            ax.scatter(
                y_real, y_pred, s=1, alpha=0.15,
                color=COLORS_MPL[model], rasterized=True,
            )
            ax.plot(lims, lims, "--", color="gray", linewidth=0.8)
            ax.plot(lims, reg_line, "-", color="black", linewidth=0.9)

            ax.text(
                0.05, 0.95,
                f"y = {coefs[0]:.2f}x + {coefs[1]:.2f}\n"
                f"R² = {r2:.3f}\n"
                f"RMSE = {rmse:.3f}",
                transform=ax.transAxes, fontsize=6.5,
                va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.7),
            )

            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelsize=7)

            if row == 0:
                ax.set_title(model, fontsize=9, fontweight="bold")
            if col == 0:
                ax.set_ylabel(
                    f"h = {h}\nPredicted ({target_label})",
                    fontsize=8,
                )
            else:
                ax.set_ylabel("")
            if row == len(SCATTER_HORIZONS) - 1:
                ax.set_xlabel(f"Observed ({target_label})", fontsize=8)
            else:
                ax.set_xlabel("")

    fig.tight_layout(w_pad=1.0, h_pad=1.5)

    if save_article:
        fig.savefig(
            os.path.join(ARTICLE_DIR, f"{fig_name}.pdf"),
            dpi=300, bbox_inches="tight",
        )
        fig.savefig(
            os.path.join(ARTICLE_DIR, f"{fig_name}.png"),
            dpi=300, bbox_inches="tight",
        )
    plt.show()


plot_scatter_grid(ws_preds, ws_metrics, "m/s", "fig_scatter_ws")
plot_scatter_grid(raj_preds, raj_metrics, "m/s", "fig_scatter_raj")

# %%
# --- PLOT 3: Dumbbell — train vs test RMSE (2×2: WS/rajada × h=1/h=12) ---

DUMBBELL_HORIZONS = [1, 12]
C_TRAIN = "#2c3e50"
C_TEST = "#e67e22"

model_order_dumbbell = (
    ws_metrics[ws_metrics["Horizonte"] == 1]
    .sort_values("RMSE_test", ascending=True)["Modelo"]
    .tolist()
)

fig, axes = plt.subplots(2, 2, figsize=(8, 5))

dumbbell_panels = [
    (0, 0, ws_metrics,  "(a) Wind Speed — h = 1",  1),
    (0, 1, ws_metrics,  "(b) Wind Speed — h = 12", 12),
    (1, 0, raj_metrics, "(c) Wind Gust — h = 1",   1),
    (1, 1, raj_metrics, "(d) Wind Gust — h = 12",  12),
]

for row, col_idx, df_m, title, h in dumbbell_panels:
    ax = axes[row, col_idx]
    sub = df_m[df_m["Horizonte"] == h].set_index("Modelo")

    y_positions = list(range(len(model_order_dumbbell)))

    for i, model in enumerate(model_order_dumbbell):
        rmse_train = sub.loc[model, "RMSE_train"]
        rmse_test = sub.loc[model, "RMSE_test"]
        ax.hlines(i, rmse_train, rmse_test, color="#888888", linewidth=1.5, zorder=1)
        ax.scatter(rmse_train, i, color=C_TRAIN, s=40, zorder=2, edgecolors="white", linewidths=0.4)
        ax.scatter(rmse_test, i, color=C_TEST, s=40, zorder=2, edgecolors="white", linewidths=0.4)

        gap = rmse_test - rmse_train
        x_ann = max(rmse_train, rmse_test) + 0.008
        ax.text(x_ann, i, f"{gap:+.3f}", fontsize=6.5, va="center", color="#555555")

    ax.set_yticks(y_positions)
    ax.set_yticklabels(model_order_dumbbell, fontsize=8)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel("RMSE (m/s)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", linestyle="--", alpha=0.3, linewidth=0.5)
    ax.invert_yaxis()

    if row == 0:
        xlim_ws = ax.get_xlim() if col_idx == 0 else xlim_ws
    else:
        xlim_raj = ax.get_xlim() if col_idx == 0 else xlim_raj

for col_idx in range(2):
    xmin_ws = min(axes[0, 0].get_xlim()[0], axes[0, 1].get_xlim()[0])
    xmax_ws = max(axes[0, 0].get_xlim()[1], axes[0, 1].get_xlim()[1])
    axes[0, col_idx].set_xlim(xmin_ws, xmax_ws)

    xmin_raj = min(axes[1, 0].get_xlim()[0], axes[1, 1].get_xlim()[0])
    xmax_raj = max(axes[1, 0].get_xlim()[1], axes[1, 1].get_xlim()[1])
    axes[1, col_idx].set_xlim(xmin_raj, xmax_raj)

from matplotlib.lines import Line2D
legend_handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TRAIN, markersize=7, label="Train"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEST, markersize=7, label="Test"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=2, fontsize=8, frameon=False)

fig.tight_layout(rect=[0, 0.05, 1, 1])

if save_article:
    fig.savefig(os.path.join(ARTICLE_DIR, "fig_dumbbell_train_test.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(ARTICLE_DIR, "fig_dumbbell_train_test.png"), dpi=300, bbox_inches="tight")
plt.show()

# %%
