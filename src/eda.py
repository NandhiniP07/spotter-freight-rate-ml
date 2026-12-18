"""Exploratory Data Analysis for Spotter Freight Rate ML Assessment."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "eda"


def haversine_miles(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    r = 3958.7613
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA_DIR / "train_test.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    dec = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")
    tmpl = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")

    print("=== SHAPES & COLUMNS ===")
    for name, df in [("train_test", train), ("validation", val), ("december", dec), ("template", tmpl)]:
        print(f"{name}: shape={df.shape}, cols={list(df.columns)}")

    print("\n=== DTYPES (train_test) ===")
    print(train.dtypes)

    print("\n=== MISSING VALUES ===")
    print("train_test nulls:\n", train.isna().sum()[train.isna().sum() > 0])
    print("validation nulls:\n", val.isna().sum()[val.isna().sum() > 0])
    print("december nulls:\n", dec.isna().sum())

    print("\n=== DUPLICATES ===")
    print("train exact duplicates:", train.duplicated().sum())
    print("train load_id duplicates:", train["load_id"].duplicated().sum())
    feat_cols = [c for c in val.columns if c != "load_id"]
    print("train duplicate feature rows:", train.duplicated(subset=feat_cols).sum())
    print("val exact duplicates:", val.duplicated().sum())
    print("val load_id duplicates:", val["load_id"].duplicated().sum())
    print("val duplicate feature rows:", val.duplicated(subset=feat_cols).sum())

    print("\n=== DATE RANGES ===")
    train_dt = pd.to_datetime(train["date"], errors="coerce")
    val_dt = pd.to_datetime(val["date"], errors="coerce")
    print("train invalid dates:", train_dt.isna().sum(), "min:", train_dt.min(), "max:", train_dt.max(), "n_days:", train_dt.nunique())
    print("val invalid dates:", val_dt.isna().sum(), "min:", val_dt.min(), "max:", val_dt.max(), "n_days:", val_dt.nunique())
    print("train rows by month:\n", train_dt.dt.to_period("M").value_counts().sort_index())
    print("val rows by month:\n", val_dt.dt.to_period("M").value_counts().sort_index())

    print("\n=== CATEGORICAL VALUES ===")
    for col in ["pickup", "delivery", "equipment"]:
        tr_vals = train[col].dropna().astype(str)
        va_vals = val[col].dropna().astype(str)
        print(f"\nColumn '{col}': train nunique={tr_vals.nunique()}, val nunique={va_vals.nunique()}")
        print("  whitespace issues train:", (tr_vals != tr_vals.str.strip()).sum())
        print("  whitespace issues val:", (va_vals != va_vals.str.strip()).sum())
        unseen = set(va_vals) - set(tr_vals)
        print("  unseen in val:", unseen)
        if col == "equipment":
            print("  train value_counts:\n", train[col].value_counts(dropna=False))
            print("  val value_counts:\n", val[col].value_counts(dropna=False))

    print("\n=== NUMERIC SUMMARY (train_test) ===")
    num_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    pcts = [0.001, 0.005, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.995, 0.999]
    print(train[num_cols].describe(percentiles=pcts).T[["count", "mean", "std", "min", "0.1%", "1%", "50%", "99%", "99.9%", "max"]])

    print("\n=== NUMERIC SUMMARY (validation) ===")
    val_num_cols = val.select_dtypes(include=[np.number]).columns.tolist()
    print(val[val_num_cols].describe(percentiles=pcts).T[["count", "mean", "std", "min", "0.1%", "1%", "50%", "99%", "99.9%", "max"]])

    print("\n=== ANOMALY & QUALITY CHECKS (train_test) ===")
    print("distance <= 0:", (train["distance"] <= 0).sum())
    print("distance < 20:", (train["distance"] < 20).sum())
    print("distance > 3500:", (train["distance"] > 3500).sum())
    print("weight <= 0:", (train["weight"] <= 0).sum())
    print("weight < 1000:", (train["weight"] < 1000).sum())
    print("weight > 50000:", (train["weight"] > 50000).sum())
    print("weight > 80000:", (train["weight"] > 80000).sum())
    print("posted_rate <= 0:", (train["posted_rate"] <= 0).sum())
    print("posted_rate < 100:", (train["posted_rate"] < 100).sum())
    print("posted_rate > 15000:", (train["posted_rate"] > 15000).sum())
    print("market_index <= 0:", (train["market_index"] <= 0).sum())
    print("market_index > 2.5:", (train["market_index"] > 2.5).sum())
    print("quote_signal <= 0:", (train["quote_signal"] <= 0).sum())
    print("quote_signal > 10:", (train["quote_signal"] > 10).sum())

    print("\n=== ANOMALY CHECKS (validation) ===")
    print("distance <= 0:", (val["distance"] <= 0).sum())
    print("weight <= 0:", (val["weight"] <= 0).sum())
    print("weight > 50000:", (val["weight"] > 50000).sum())
    print("market_index <= 0:", (val["market_index"] <= 0).sum())
    print("quote_signal <= 0:", (val["quote_signal"] <= 0).sum())

    # Coordinate consistency per city
    for df_name, df in [("train_test", train), ("validation", val)]:
        p_coords = df.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique()
        d_coords = df.groupby("delivery")[["delivery_lat", "delivery_lon"]].nunique()
        print(f"\n{df_name} cities with >1 lat/lon (pickup):", (p_coords > 1).any(axis=1).sum())
        print(f"{df_name} cities with >1 lat/lon (delivery):", (d_coords > 1).any(axis=1).sum())

    # Haversine vs distance check
    train["haversine_mi"] = haversine_miles(
        train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
    )
    train["dist_ratio"] = train["distance"] / np.maximum(train["haversine_mi"], 1e-6)
    print("\n=== DISTANCE VS HAVERSINE (train_test) ===")
    print(train["dist_ratio"].describe(percentiles=[0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]))
    print("dist_ratio < 0.8 or > 2.5:", ((train["dist_ratio"] < 0.8) | (train["dist_ratio"] > 2.5)).sum())

    val["haversine_mi"] = haversine_miles(
        val["pickup_lat"], val["pickup_lon"], val["delivery_lat"], val["delivery_lon"]
    )
    val["dist_ratio"] = val["distance"] / np.maximum(val["haversine_mi"], 1e-6)
    print("\n=== DISTANCE VS HAVERSINE (validation) ===")
    print(val["dist_ratio"].describe(percentiles=[0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]))

    # Rate per mile & quote_signal relationship
    valid_pos = (train["distance"] > 0) & (train["posted_rate"] > 0)
    rpm = train.loc[valid_pos, "posted_rate"] / train.loc[valid_pos, "distance"]
    print("\n=== RATE PER MILE (posted_rate / distance, valid_pos) ===")
    print(rpm.describe(percentiles=[0.001, 0.005, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.995, 0.999]))

    corr_cols = ["distance", "weight", "market_index", "quote_signal", "posted_rate"]
    print("\n=== CORRELATIONS (train_test) ===")
    print(train[corr_cols].corr().round(4))

    # Quote signal vs rate_per_mile
    sub = train.loc[valid_pos & train["quote_signal"].notna()].copy()
    sub["rpm"] = sub["posted_rate"] / sub["distance"]
    sub["rpm_vs_quote"] = sub["rpm"] - sub["quote_signal"]
    print("\n=== RPM - QUOTE_SIGNAL ===")
    print(sub["rpm_vs_quote"].describe(percentiles=[0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]))
    print("corr(rpm, quote_signal):", sub["rpm"].corr(sub["quote_signal"]))
    print("corr(posted_rate, quote_signal * distance):", sub["posted_rate"].corr(sub["quote_signal"] * sub["distance"]))

    # Lexington to Fort Wayne checks
    print("\n=== LEXINGTON -> FORT WAYNE IN TRAIN & VAL ===")
    lex_fw_tr = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    lex_fw_va = val[(val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")]
    print(f"Lexington->Fort Wayne count: train={len(lex_fw_tr)}, val={len(lex_fw_va)}")
    if len(lex_fw_tr) > 0:
        print(lex_fw_tr[["load_id", "distance", "equipment", "weight", "date", "market_index", "quote_signal", "posted_rate"]].head(10))
    print("Lexington pickup coords:", train.loc[train["pickup"] == "Lexington", ["pickup_lat", "pickup_lon"]].drop_duplicates().to_dict("records"))
    print("Fort Wayne delivery coords:", train.loc[train["delivery"] == "Fort Wayne", ["delivery_lat", "delivery_lon"]].drop_duplicates().to_dict("records"))

    # Monthly trend of posted_rate, rpm, market_index, quote_signal
    train["month"] = train_dt.dt.to_period("M").astype(str)
    train["rpm"] = train["posted_rate"] / train["distance"].replace(0, np.nan)
    print("\n=== MONTHLY STATS (train_test) ===")
    print(train.groupby("month")[["posted_rate", "rpm", "market_index", "quote_signal", "distance", "weight"]].agg(["count", "mean", "median"]).round(3))

    val["month"] = val_dt.dt.to_period("M").astype(str)
    print("\n=== MONTHLY STATS (validation) ===")
    print(val.groupby("month")[["market_index", "quote_signal", "distance", "weight"]].agg(["count", "mean", "median"]).round(3))


if __name__ == "__main__":
    main()
