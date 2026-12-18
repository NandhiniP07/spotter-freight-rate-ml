"""Generate publication-quality EDA, diagnostic, and model comparison charts for the report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_prep import FreightPreprocessor
from models import HybridTemporalGBDTModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "artifacts" / "figures"
EVAL_JSON = PROJECT_ROOT / "artifacts" / "eval" / "cv_results.json"


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#9DAFB3",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def make_fig1_eda(train: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    rpm = train["posted_rate"] / train["distance"]
    clean_mask = (rpm >= 1.2) & (rpm <= 3.8)

    # Panel A: RPM vs Distance by equipment (sampled clean points + binned mean)
    ax = axes[0]
    colors = {"Dry Van": "#064A56", "Flatbed": "#D97706", "Reefer": "#2563EB"}
    clean = train.loc[clean_mask].copy()
    clean["rpm"] = rpm[clean_mask]
    bins = np.linspace(70, 3300, 22)
    for eq, col in colors.items():
        sub = clean[clean["equipment"] == eq]
        sub_b = sub.groupby(pd.cut(sub["distance"], bins=bins), observed=False)["rpm"].mean()
        mids = [iv.mid for iv in sub_b.index]
        ax.plot(mids, sub_b.values, marker="o", markersize=3.5, linewidth=2.2, color=col, label=eq)
    ax.set_title("A. Rate per Mile vs. Distance by Equipment (Clean Loads)", loc="left")
    ax.set_xlabel("Distance (miles)")
    ax.set_ylabel("Posted Rate / Mile ($/mi)")
    ax.grid(axis="y", color="#E5ECEE", linewidth=0.8)
    ax.legend(frameon=False)

    # Panel B: RPM distribution showing 1.41% outlier tails
    ax = axes[1]
    clipped = rpm.clip(0.3, 6.0)
    ax.hist(clipped[clean_mask], bins=45, range=(0.3, 6.0), color="#064A56", alpha=0.85, label="Clean loads (98.59%)")
    ax.hist(clipped[~clean_mask], bins=45, range=(0.3, 6.0), color="#DC2626", alpha=0.85, label="Outliers <1.2 or >3.8 $/mi (1.41%)")
    ax.axvline(1.2, color="#DC2626", linestyle="--", linewidth=1.1)
    ax.axvline(3.8, color="#DC2626", linestyle="--", linewidth=1.1)
    ax.set_title("B. Rate-per-Mile Distribution & Outlier Regime", loc="left")
    ax.set_xlabel("Posted Rate / Mile ($/mi, clipped at 6.0 for display)")
    ax.set_ylabel("Load Count")
    ax.grid(axis="y", color="#E5ECEE", linewidth=0.8)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_eda_pricing_and_outliers.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_quote_signal(train: pd.DataFrame, val: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    train = train.copy()
    val = val.copy()
    train["month"] = pd.to_datetime(train["date"]).dt.month
    val["month"] = pd.to_datetime(val["date"]).dt.month
    train["rpm"] = train["posted_rate"] / train["distance"]
    clean = train[(train["rpm"] >= 1.2) & (train["rpm"] <= 3.8)]

    # Panel A: Monthly correlation corr(distance, quote_signal) across Jan-Dec and corr(rpm, quote_signal) in Jan-Oct
    ax = axes[0]
    m_tr = sorted(clean["month"].unique())
    corr_rpm_qs = [clean.loc[clean["month"] == m, "rpm"].corr(clean.loc[clean["month"] == m, "quote_signal"]) for m in m_tr]
    corr_dist_qs_all = (
        [train.loc[train["month"] == m, "distance"].corr(train.loc[train["month"] == m, "quote_signal"]) for m in range(1, 11)]
        + [val.loc[val["month"] == m, "distance"].corr(val.loc[val["month"] == m, "quote_signal"]) for m in [11, 12]]
    )
    months = list(range(1, 13))
    bar_colors = ["#064A56" if c > 0.5 else ("#DC2626" if c < -0.5 else "#6B7280") for c in corr_rpm_qs]
    ax.bar(m_tr, corr_rpm_qs, color=bar_colors, alpha=0.85, width=0.55, label="corr(RPM, quote_signal) [Train]")
    ax.plot(months, corr_dist_qs_all, color="#D97706", marker="s", markersize=5, linewidth=2.0, label="corr(Distance, quote_signal) [Train+Val]")
    ax.axhline(0, color="#4B5563", linewidth=0.8)
    ax.axvspan(10.5, 12.6, color="#F3F4F6", alpha=0.9, zorder=0)
    ax.text(11.5, 0.72, "Validation\n(Noise Regime)", ha="center", fontsize=8.5, color="#374151", fontweight="bold")
    ax.set_xticks(months)
    ax.set_xticklabels([f"M{m}" for m in months])
    ax.set_ylim(-1.15, 1.15)
    ax.set_title("A. quote_signal Regime Shifts & Validation Collapse", loc="left")
    ax.set_ylabel("Pearson Correlation")
    ax.grid(axis="y", color="#E5ECEE", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    # Panel B: Ablation bar chart (verified from evaluate.py output)
    ax = axes[1]
    labels = ["Random CV\n(With quote_signal)", "Month-8 Noise Regime\n(With quote_signal)", "Month-8 Noise Regime\n(Without quote_signal)"]
    vals = [32.08, 132.31, 46.22]
    bcols = ["#9CA3AF", "#DC2626", "#064A56"]
    bars = ax.bar(labels, vals, color=bcols, width=0.52)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 3.0, f"${v:.2f}", ha="center", fontweight="bold", fontsize=10)
    ax.set_ylim(0, 155)
    ax.set_title("B. Ablation: Impact of Dropping quote_signal", loc="left")
    ax.set_ylabel("Clean Validation RMSE ($)")
    ax.grid(axis="y", color="#E5ECEE", linewidth=0.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_quote_signal_trap.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_temporal(train: pd.DataFrame) -> None:
    prep = FreightPreprocessor().fit(train)
    work = prep.transform(train)
    clean = work[prep.clean_target_mask(work)].copy()

    # Fit spatial-only LightGBM component to isolate pure temporal pricing residual
    m = HybridTemporalGBDTModel(backend="lgbm", spatial_only_trees=True).fit(train)
    sp_pred = m.spatial_model_.predict(clean[m.spatial_cols_])
    clean["temporal_component"] = clean["log_rpm"] - sp_pred
    clean["temporal_fit"] = m.temporal_pipe_.predict(clean[m.temporal_cols_])

    daily = clean.groupby("dt")[["temporal_component", "temporal_fit", "market_index_imp"]].mean()
    # Subtract market_index contribution to highlight trend + quarter-end surge
    sc = m.temporal_pipe_.named_steps["sc"]
    reg = m.temporal_pipe_.named_steps["reg"]
    mi_coef = (reg.coef_ / sc.scale_)[0]
    mi_centered = daily["market_index_imp"] - daily["market_index_imp"].mean()
    daily["after_mi_pct"] = (daily["temporal_component"] - mi_coef * mi_centered) * 100.0
    daily["fit_after_mi_pct"] = (daily["temporal_fit"] - mi_coef * mi_centered) * 100.0

    fig, ax = plt.subplots(figsize=(11.0, 4.0), dpi=180)
    ax.plot(daily.index, daily["after_mi_pct"], color="#64748B", alpha=0.55, linewidth=1.2, label="Observed daily residual (after removing spatial/load & market_index)")
    ax.plot(daily.index, daily["fit_after_mi_pct"], color="#064A56", linewidth=2.3, label="Temporal Ridge fit (linear trend + quarter-end surge)")

    ax.set_ylim(-4.3, 7.5)
    for q_dt, q_lbl in [("2025-03-31", "Q1 End"), ("2025-06-30", "Q2 End"), ("2025-09-30", "Q3 End")]:
        ts = pd.Timestamp(q_dt)
        ax.axvline(ts, color="#D97706", linestyle="--", linewidth=1.1, alpha=0.8)
        ax.text(ts, 4.3, f" {q_lbl}", color="#B45309", fontsize=9, fontweight="bold")

    ax.set_title("Quarter-End Capacity Surges & Secular Rate Drift (Jan-Oct 2025)", loc="left")
    ax.set_ylabel("Relative Rate Adjustment (%)")
    ax.grid(axis="y", color="#E5ECEE", linewidth=0.8)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_temporal_decomposition.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_model_comparison() -> None:
    with open(EVAL_JSON, "r", encoding="utf-8") as f:
        res = json.load(f)

    # Select representative models cleanly ordered from worst to best
    selected = [
        "3. Random Forest",
        "4. HistGradientBoosting",
        "5. LightGBM (Pure)",
        "1. Ridge (Linear Basis)",
        "6. XGBoost (Pure)",
        "2. Ridge + Splines",
        "7. Hybrid HGBR + Temporal Ridge",
        "8. Hybrid XGBoost + Temporal Ridge",
        "9. Hybrid LightGBM + Temporal Ridge",
        "11. Ensemble (Hybrid LGBM+XGB+HGBR)",
    ]
    labels = [s.split(". ", 1)[1] for s in selected]
    rmses = [res[s]["clean_avg"]["rmse"] for s in selected]
    maes = [res[s]["clean_avg"]["mae"] for s in selected]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180, sharey=True)
    y = np.arange(len(labels))
    cols = ["#064A56" if "Hybrid LightGBM" in lbl or "Ensemble" in lbl else ("#0E7490" if "Hybrid" in lbl or "Splines" in lbl else "#94A3B8") for lbl in labels]

    axes[0].barh(y, rmses, color=cols, height=0.62)
    for yi, v in zip(y, rmses):
        axes[0].text(v + 0.8, yi, f"${v:.2f}", va="center", fontsize=8.5, fontweight="bold" if v < 56.5 else "normal")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 108)
    axes[0].set_title("A. 3-Fold Time-Series CV: Clean RMSE ($)", loc="left")
    axes[0].set_xlabel("RMSE ($)")
    axes[0].grid(axis="x", color="#E5ECEE", linewidth=0.8)

    axes[1].barh(y, maes, color=cols, height=0.62)
    for yi, v in zip(y, maes):
        axes[1].text(v + 0.6, yi, f"${v:.2f}", va="center", fontsize=8.5, fontweight="bold" if v < 38.0 else "normal")
    axes[1].set_xlim(0, 74)
    axes[1].set_title("B. 3-Fold Time-Series CV: Clean MAE ($)", loc="left")
    axes[1].set_xlabel("MAE ($)")
    axes[1].grid(axis="x", color="#E5ECEE", linewidth=0.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA_DIR / "train_test.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    make_fig1_eda(train)
    make_fig2_quote_signal(train, val)
    make_fig3_temporal(train)
    make_fig4_model_comparison()
    print("Generated all 4 report figures in", FIG_DIR)


if __name__ == "__main__":
    main()
