"""Leak-free data cleaning, imputation, and feature engineering for freight rate prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


MI_DATE_COLS = [
    "sin_yr_1",
    "cos_yr_1",
    "sin_yr_2",
    "cos_yr_2",
    "sin_wk_1",
    "cos_wk_1",
    "sin_wk_2",
    "cos_wk_2",
]

SPATIAL_LOAD_COLS = [
    "distance",
    "log_distance",
    "inv_distance",
    "sqrt_distance",
    "weight_clean",
    "weight_missing",
    "weight_was_negative",
    "weight_per_mile",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "dlat",
    "dlon",
    "abs_dlat",
    "abs_dlon",
    "mid_lat",
    "mid_lon",
    "haversine_miles",
    "circuity_ratio",
    "bearing_sin",
    "bearing_cos",
    "eq_flatbed",
    "eq_reefer",
    "market_index_imp",
    "market_index_missing",
    "qe_exp7",
    "qe_exp14",
    "qe_exp21",
    "days_to_q_end",
    "sin_wk_1",
    "cos_wk_1",
]

TEMPORAL_EXTRAP_COLS = [
    "market_index_imp",
    "t_norm",
    "qe_exp7",
    "qe_exp14",
    "qe_exp21",
    "sin_wk_1",
    "cos_wk_1",
]


def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute great-circle distance in miles between coordinate pairs."""
    r = 3958.7613
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_sin_cos(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute sine and cosine of initial compass bearing from pickup to delivery."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlambda = np.radians(lon2 - lon1)
    y = np.sin(dlambda) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlambda)
    theta = np.arctan2(y, x)
    return np.sin(theta), np.cos(theta)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add leak-free calendar, Fourier, and quarter-end features from date."""
    out = df.copy()
    dt = pd.to_datetime(out["date"])
    out["dt"] = dt

    doy = dt.dt.dayofyear.to_numpy(dtype=float)
    dow = dt.dt.dayofweek.to_numpy(dtype=float)
    # Continuous normalized time starting 2025-01-01 (handles multi-year or late-year cleanly)
    out["t_norm"] = (dt - pd.Timestamp("2025-01-01")).dt.days.to_numpy(dtype=float) / 365.25

    q_end = dt.dt.to_period("Q").dt.end_time.dt.normalize()
    out["days_to_q_end"] = (q_end - dt).dt.days.to_numpy(dtype=float)
    out["qe_exp7"] = np.exp(-out["days_to_q_end"] / 7.0)
    out["qe_exp14"] = np.exp(-out["days_to_q_end"] / 14.0)
    out["qe_exp21"] = np.exp(-out["days_to_q_end"] / 21.0)

    out["sin_yr_1"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["cos_yr_1"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["sin_yr_2"] = np.sin(4.0 * np.pi * doy / 365.25)
    out["cos_yr_2"] = np.cos(4.0 * np.pi * doy / 365.25)
    out["sin_wk_1"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["cos_wk_1"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["sin_wk_2"] = np.sin(4.0 * np.pi * dow / 7.0)
    out["cos_wk_2"] = np.cos(4.0 * np.pi * dow / 7.0)
    return out


@dataclass
class FreightPreprocessor:
    """Fits cleaning/imputation parameters strictly on training data and transforms any split."""

    rpm_low: float = 1.2
    rpm_high: float = 3.8
    weight_median_: float = 31000.0
    mi_model_: Ridge | None = None
    city_coords_: dict[str, tuple[float, float]] | None = None

    def fit(self, train_df: pd.DataFrame) -> "FreightPreprocessor":
        work = add_calendar_features(train_df)

        # Build city -> (lat, lon) reference dictionary from training data
        coords: dict[str, tuple[float, float]] = {}
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(work.columns):
            p_map = work.groupby("pickup")[["pickup_lat", "pickup_lon"]].median()
            for city, row in p_map.iterrows():
                coords[str(city)] = (float(row["pickup_lat"]), float(row["pickup_lon"]))
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(work.columns):
            d_map = work.groupby("delivery")[["delivery_lat", "delivery_lon"]].median()
            for city, row in d_map.iterrows():
                coords.setdefault(str(city), (float(row["delivery_lat"]), float(row["delivery_lon"])))
        self.city_coords_ = coords

        # Learn valid weight median after fixing negative sign-flips
        w_abs = work["weight"].abs()
        self.weight_median_ = float(w_abs.median())

        # Learn date -> market_index Fourier model on non-missing training rows
        mi_valid = work.dropna(subset=["market_index"])
        self.mi_model_ = Ridge(alpha=0.1)
        self.mi_model_.fit(mi_valid[MI_DATE_COLS], mi_valid["market_index"])
        return self

    def clean_target_mask(self, df: pd.DataFrame) -> pd.Series:
        """Identify non-corrupted training rows based on realistic rate-per-mile bounds."""
        rpm = df["posted_rate"] / df["distance"]
        return (rpm >= self.rpm_low) & (rpm <= self.rpm_high)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mi_model_ is None or self.city_coords_ is None:
            raise RuntimeError("FreightPreprocessor must be fitted before transform().")

        out = add_calendar_features(df)

        # Fill missing coordinates (e.g., december_chart_inputs.csv) from training city lookup
        for prefix, city_col in [("pickup", "pickup"), ("delivery", "delivery")]:
            lat_col, lon_col = f"{prefix}_lat", f"{prefix}_lon"
            if lat_col not in out.columns:
                out[lat_col] = out[city_col].map(lambda c: self.city_coords_[str(c)][0])
            if lon_col not in out.columns:
                out[lon_col] = out[city_col].map(lambda c: self.city_coords_[str(c)][1])

        # Clean negative sign-flipped weights and impute missing weights with training median
        out["weight_missing"] = out["weight"].isna().astype(float)
        out["weight_was_negative"] = (out["weight"] < 0).fillna(False).astype(float)
        out["weight_clean"] = out["weight"].abs().fillna(self.weight_median_)

        # Impute or predict market_index via training-fitted Fourier date model
        mi_pred = pd.Series(self.mi_model_.predict(out[MI_DATE_COLS]), index=out.index)
        if "market_index" in out.columns:
            out["market_index_missing"] = out["market_index"].isna().astype(float)
            out["market_index_imp"] = out["market_index"].fillna(mi_pred)
        else:
            out["market_index_missing"] = 1.0
            out["market_index_imp"] = mi_pred

        # Distance & weight transforms
        dist = out["distance"].to_numpy(dtype=float)
        out["log_distance"] = np.log(np.maximum(dist, 1.0))
        out["inv_distance"] = 1.0 / np.maximum(dist, 1.0)
        out["sqrt_distance"] = np.sqrt(np.maximum(dist, 1.0))
        out["weight_per_mile"] = out["weight_clean"] / np.maximum(dist, 1.0)

        # Spatial features (generalize cleanly to unseen cities!)
        plat = out["pickup_lat"].to_numpy(dtype=float)
        plon = out["pickup_lon"].to_numpy(dtype=float)
        dlat_arr = out["delivery_lat"].to_numpy(dtype=float)
        dlon_arr = out["delivery_lon"].to_numpy(dtype=float)

        out["dlat"] = dlat_arr - plat
        out["dlon"] = dlon_arr - plon
        out["abs_dlat"] = np.abs(out["dlat"])
        out["abs_dlon"] = np.abs(out["dlon"])
        out["mid_lat"] = 0.5 * (plat + dlat_arr)
        out["mid_lon"] = 0.5 * (plon + dlon_arr)

        hav = haversine_miles(plat, plon, dlat_arr, dlon_arr)
        out["haversine_miles"] = hav
        out["circuity_ratio"] = dist / np.maximum(hav, 1.0)
        bsin, bcos = bearing_sin_cos(plat, plon, dlat_arr, dlon_arr)
        out["bearing_sin"] = bsin
        out["bearing_cos"] = bcos

        # Equipment indicators (Dry Van is reference category)
        eq = out["equipment"].astype(str).str.strip()
        out["eq_flatbed"] = (eq == "Flatbed").astype(float)
        out["eq_reefer"] = (eq == "Reefer").astype(float)

        # Target helper columns if posted_rate exists
        if "posted_rate" in out.columns:
            out["rpm"] = out["posted_rate"] / dist
            out["log_rpm"] = np.log(np.maximum(out["rpm"], 1e-6))

        return out
