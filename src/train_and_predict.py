"""Train the final Hybrid LightGBM + Temporal Ridge model and generate all required submission predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models import HybridTemporalGBDTModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train final freight rate model and generate predictions.")
    parser.add_argument("--train-path", type=Path, default=DATA_DIR / "train_test.csv")
    parser.add_argument("--val-path", type=Path, default=DATA_DIR / "validation.csv")
    parser.add_argument("--template-path", type=Path, default=DATA_DIR / "validation_predictions_template.csv")
    parser.add_argument("--december-path", type=Path, default=DATA_DIR / "december_chart_inputs.csv")
    parser.add_argument("--out-val-preds", type=Path, default=PROJECT_ROOT / "validation_predictions.csv")
    parser.add_argument("--out-dec-preds", type=Path, default=DATA_DIR / "december_chart_inputs.csv")
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_path)
    val_df = pd.read_csv(args.val_path)
    template_df = pd.read_csv(args.template_path)
    dec_df = pd.read_csv(args.december_path)

    model = HybridTemporalGBDTModel(
        name="Hybrid LightGBM + Temporal Ridge",
        backend="lgbm",
        n_alternating_iters=3,
        ridge_alpha=2.0,
        clean_outliers=True,
        spatial_only_trees=True,
    )
    model.fit(train_df)

    # Predict 12,000 validation shipments aligned to template load_id order
    val_preds = np.clip(model.predict(val_df), 1.0, None)
    pred_map = pd.Series(val_preds, index=val_df["load_id"].astype(str))

    out_val = template_df[["load_id"]].copy()
    out_val["predicted_rate"] = np.round(out_val["load_id"].astype(str).map(pred_map).to_numpy(dtype=float), 2)
    if out_val["predicted_rate"].isna().any():
        raise RuntimeError("Missing load_id alignment while filling validation predictions.")
    out_val.to_csv(args.out_val_preds, index=False)

    # Predict 31 daily December 2025 fixed-route loads
    dec_input = dec_df.drop(columns=["predicted_rate"], errors="ignore")
    dec_preds = np.clip(model.predict(dec_input), 1.0, None)
    out_dec = dec_df.copy()
    out_dec["predicted_rate"] = np.round(dec_preds, 2)
    out_dec.to_csv(args.out_dec_preds, index=False)

    # Log model diagnostics for reporting
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    reg = model.temporal_pipe_.named_steps["reg"]
    scaler = model.temporal_pipe_.named_steps["sc"]
    unscaled_coef = reg.coef_ / scaler.scale_
    temporal_coefs = {col: float(coef) for col, coef in zip(model.temporal_cols_, unscaled_coef)}

    importances = {
        col: int(imp)
        for col, imp in sorted(
            zip(model.spatial_cols_, model.spatial_model_.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    val_rpm = out_val["predicted_rate"].to_numpy() / val_df.set_index("load_id").loc[out_val["load_id"], "distance"].to_numpy()
    summary = {
        "n_train_total": int(len(train_df)),
        "n_train_clean": int(model.prep_.clean_target_mask(train_df).sum()),
        "n_val": int(len(out_val)),
        "val_pred_min": float(out_val["predicted_rate"].min()),
        "val_pred_median": float(out_val["predicted_rate"].median()),
        "val_pred_mean": float(out_val["predicted_rate"].mean()),
        "val_pred_max": float(out_val["predicted_rate"].max()),
        "val_rpm_min": float(val_rpm.min()),
        "val_rpm_median": float(np.median(val_rpm)),
        "val_rpm_max": float(val_rpm.max()),
        "dec_min": float(out_dec["predicted_rate"].min()),
        "dec_max": float(out_dec["predicted_rate"].max()),
        "dec_mean": float(out_dec["predicted_rate"].mean()),
        "temporal_coefs_unscaled": temporal_coefs,
        "temporal_intercept": float(reg.intercept_ - np.sum(reg.coef_ * scaler.mean_ / scaler.scale_)),
        "spatial_feature_importances": importances,
    }
    with open(ARTIFACT_DIR / "final_model_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved {len(out_val):,} predictions to {args.out_val_preds}")
    print(f"Saved {len(out_dec):,} December predictions to {args.out_dec_preds}")
    print("Validation predicted_rate summary:", {k: round(summary[k], 2) for k in ["val_pred_min", "val_pred_median", "val_pred_mean", "val_pred_max"]})
    print("Validation predicted RPM range:", round(summary["val_rpm_min"], 3), "to", round(summary["val_rpm_max"], 3))
    print("December predicted_rate summary:", {k: round(summary[k], 2) for k in ["dec_min", "dec_mean", "dec_max"]})
    print("Temporal Ridge coefficients (unscaled log-RPM):", {k: round(v, 5) for k, v in temporal_coefs.items()})


if __name__ == "__main__":
    main()
