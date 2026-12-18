"""Time-aware expanding-window evaluation, unseen-city check, and quote_signal ablation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from data_prep import FreightPreprocessor
from models import (
    BaseFreightModel,
    HybridTemporalGBDTModel,
    RidgeLogRPMModel,
    TreeLogRPMModel,
    WeightedEnsembleModel,
)


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "eval"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_model_cv(model_factory, df: pd.DataFrame, folds: list[tuple[str, pd.Series, pd.Series]]) -> dict[str, dict[str, float]]:
    clean_metrics, full_metrics = [], []
    for fname, tr_mask, va_mask in folds:
        tr_df = df.loc[tr_mask].copy()
        va_df = df.loc[va_mask].copy()

        model = model_factory()
        model.fit(tr_df)
        preds = np.clip(model.predict(va_df), 1.0, None)

        y_true = va_df["posted_rate"].to_numpy(dtype=float)
        rpm = y_true / va_df["distance"].to_numpy(dtype=float)
        clean_mask = (rpm >= 1.2) & (rpm <= 3.8)

        m_clean = compute_metrics(y_true[clean_mask], preds[clean_mask])
        m_full = compute_metrics(y_true, preds)
        m_clean["fold"] = fname
        m_full["fold"] = fname
        clean_metrics.append(m_clean)
        full_metrics.append(m_full)

    avg_clean = {k: float(np.mean([m[k] for m in clean_metrics])) for k in ["rmse", "mae", "mape_pct", "r2"]}
    avg_full = {k: float(np.mean([m[k] for m in full_metrics])) for k in ["rmse", "mae", "mape_pct", "r2"]}
    return {"clean_avg": avg_clean, "full_avg": avg_full, "clean_folds": clean_metrics, "full_folds": full_metrics}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "train_test.csv")
    dt = pd.to_datetime(df["date"])
    month = dt.dt.month

    folds = [
        ("May-Jun", month <= 4, (month >= 5) & (month <= 6)),
        ("Jul-Aug", month <= 6, (month >= 7) & (month <= 8)),
        ("Sep-Oct", month <= 8, (month >= 9) & (month <= 10)),
    ]

    candidates: list[tuple[str, callable]] = [
        ("1. Ridge (Linear Basis)", lambda: RidgeLogRPMModel(name="Ridge (Linear Basis)", alpha=5.0, use_splines=False)),
        ("2. Ridge + Splines", lambda: RidgeLogRPMModel(name="Ridge + Splines", alpha=5.0, use_splines=True)),
        ("3. Random Forest", lambda: TreeLogRPMModel(name="Random Forest", backend="rf")),
        ("4. HistGradientBoosting", lambda: TreeLogRPMModel(name="HistGradientBoosting", backend="hgbr")),
        ("5. LightGBM (Pure)", lambda: TreeLogRPMModel(name="LightGBM (Pure)", backend="lgbm")),
        ("6. XGBoost (Pure)", lambda: TreeLogRPMModel(name="XGBoost (Pure)", backend="xgb")),
        ("7. Hybrid HGBR + Temporal Ridge", lambda: HybridTemporalGBDTModel(name="Hybrid HGBR + Temporal Ridge", backend="hgbr", spatial_only_trees=True)),
        ("8. Hybrid XGBoost + Temporal Ridge", lambda: HybridTemporalGBDTModel(name="Hybrid XGBoost + Temporal Ridge", backend="xgb", spatial_only_trees=True)),
        ("9. Hybrid LightGBM + Temporal Ridge", lambda: HybridTemporalGBDTModel(name="Hybrid LightGBM + Temporal Ridge", backend="lgbm", spatial_only_trees=True)),
        ("10. Hybrid LightGBM (cal+trees)", lambda: HybridTemporalGBDTModel(name="Hybrid LightGBM (cal+trees)", backend="lgbm", spatial_only_trees=False)),
        (
            "11. Ensemble (Hybrid LGBM+XGB+HGBR)",
            lambda: WeightedEnsembleModel(
                name="Ensemble (Hybrid LGBM+XGB+HGBR)",
                models=[
                    HybridTemporalGBDTModel(backend="lgbm", spatial_only_trees=True),
                    HybridTemporalGBDTModel(backend="xgb", spatial_only_trees=True),
                    HybridTemporalGBDTModel(backend="hgbr", spatial_only_trees=True),
                ],
                weights=[0.45, 0.35, 0.20],
            ),
        ),
    ]

    results = {}
    print("=== 3-FOLD EXPANDING-WINDOW TIME-SERIES CV (May-Jun, Jul-Aug, Sep-Oct) ===")
    print(f"{'Model':36s} | {'Clean RMSE':>10s} | {'Clean MAE':>9s} | {'Clean MAPE':>10s} | {'Clean R2':>8s} | {'Full MAE':>8s} | {'Full RMSE':>9s} | {'Sep-Oct Clean RMSE':>18s}")
    print("-" * 126)

    for label, factory in candidates:
        res = evaluate_model_cv(factory, df, folds)
        results[label] = res
        ca = res["clean_avg"]
        fa = res["full_avg"]
        f3_rmse = res["clean_folds"][2]["rmse"]
        print(
            f"{label:36s} | ${ca['rmse']:9.2f} | ${ca['mae']:8.2f} | {ca['mape_pct']:9.2f}% | {ca['r2']:8.5f} | ${fa['mae']:7.2f} | ${fa['rmse']:8.2f} | ${f3_rmse:17.2f}"
        )

    # Unseen-Cities Generalization Check on Sep-Oct fold
    print("\n=== UNSEEN-CITIES GENERALIZATION CHECK (8 held-out cities, Sep-Oct) ===")
    rng = np.random.default_rng(42)
    all_cities = sorted(df["pickup"].unique())
    held_out_cities = set(rng.choice(all_cities, size=8, replace=False))
    tr_base = df[month <= 8]
    va_base = df[(month >= 9) & (month <= 10)]

    tr_seen = tr_base[~tr_base["pickup"].isin(held_out_cities) & ~tr_base["delivery"].isin(held_out_cities)]
    va_unseen = va_base[va_base["pickup"].isin(held_out_cities) | va_base["delivery"].isin(held_out_cities)]
    va_seen = va_base[~va_base["pickup"].isin(held_out_cities) & ~va_base["delivery"].isin(held_out_cities)]

    m_check = HybridTemporalGBDTModel(backend="lgbm", spatial_only_trees=True).fit(tr_seen)
    for subset_name, sub in [("Seen Cities (Sep-Oct)", va_seen), ("8 Unseen Cities (Sep-Oct)", va_unseen)]:
        preds = m_check.predict(sub)
        y = sub["posted_rate"].to_numpy()
        rpm = y / sub["distance"].to_numpy()
        cm = (rpm >= 1.2) & (rpm <= 3.8)
        mc = compute_metrics(y[cm], preds[cm])
        print(f"  {subset_name:28s}: n={len(sub):4d}, Clean RMSE=${mc['rmse']:.2f}, Clean MAE=${mc['mae']:.2f}, Clean MAPE={mc['mape_pct']:.2f}%, R2={mc['r2']:.5f}")

    # Quote Signal Ablation (Random CV vs Month-8 Noise Regime)
    print("\n=== QUOTE_SIGNAL ABLATION (Why quote_signal causes severe leakage/overfitting) ===")
    from lightgbm import LGBMRegressor
    from data_prep import SPATIAL_LOAD_COLS, TEMPORAL_EXTRAP_COLS
    prep = FreightPreprocessor().fit(df[month != 8])
    tr_qs = prep.transform(df[month != 8])
    tr_qs = tr_qs[prep.clean_target_mask(tr_qs)]
    va_m8 = prep.transform(df[month == 8])

    cols_no_qs = [c for c in list(dict.fromkeys(SPATIAL_LOAD_COLS + TEMPORAL_EXTRAP_COLS))]
    cols_with_qs = cols_no_qs + ["quote_signal"]

    for desc, cols in [("Without quote_signal", cols_no_qs), ("With quote_signal", cols_with_qs)]:
        # Random 5-fold on Jan-Oct (excluding m8) vs Month 8 holdout
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        tr_idx, te_idx = next(kf.split(tr_qs))
        est = LGBMRegressor(n_estimators=400, learning_rate=0.04, num_leaves=63, random_state=42, n_jobs=-1, verbose=-1)
        est.fit(tr_qs.iloc[tr_idx][cols], tr_qs.iloc[tr_idx]["log_rpm"])
        p_rand = np.exp(est.predict(tr_qs.iloc[te_idx][cols])) * tr_qs.iloc[te_idx]["distance"].to_numpy()
        y_rand = tr_qs.iloc[te_idx]["posted_rate"].to_numpy()
        rmse_rand = root_mean_squared_error(y_rand, p_rand)

        est_full = LGBMRegressor(n_estimators=400, learning_rate=0.04, num_leaves=63, random_state=42, n_jobs=-1, verbose=-1)
        est_full.fit(tr_qs[cols], tr_qs["log_rpm"])
        p_m8 = np.exp(est_full.predict(va_m8[cols])) * va_m8["distance"].to_numpy()
        y_m8 = va_m8["posted_rate"].to_numpy()
        cm8 = (y_m8 / va_m8["distance"].to_numpy() >= 1.2) & (y_m8 / va_m8["distance"].to_numpy() <= 3.8)
        rmse_m8 = root_mean_squared_error(y_m8[cm8], p_m8[cm8])
        print(f"  {desc:22s} | Random-Split Clean RMSE=${rmse_rand:6.2f} | Month-8 (Noise Regime) Clean RMSE=${rmse_m8:6.2f}")

    with open(OUTPUT_DIR / "cv_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
