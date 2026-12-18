"""Model definitions for Spotter Freight Rate regression."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBRegressor

from data_prep import FreightPreprocessor, SPATIAL_LOAD_COLS, TEMPORAL_EXTRAP_COLS


ALL_TABULAR_COLS = list(dict.fromkeys(SPATIAL_LOAD_COLS + TEMPORAL_EXTRAP_COLS))


class BaseFreightModel:
    """Common interface for freight rate models predicting dollar posted_rate."""

    name: str = "Base"

    def fit(self, train_df: pd.DataFrame) -> "BaseFreightModel":
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


@dataclass
class RidgeLogRPMModel(BaseFreightModel):
    name: str = "Ridge (Linear Basis)"
    alpha: float = 5.0
    use_splines: bool = False
    clean_outliers: bool = True
    prep_: FreightPreprocessor = field(init=False)
    pipe_: Pipeline = field(init=False)
    cols_: list[str] = field(init=False)

    def fit(self, train_df: pd.DataFrame) -> "RidgeLogRPMModel":
        self.prep_ = FreightPreprocessor().fit(train_df)
        work = self.prep_.transform(train_df)
        if self.clean_outliers:
            work = work[self.prep_.clean_target_mask(work)].copy()

        self.cols_ = ALL_TABULAR_COLS
        if self.use_splines:
            spline_cols = ["log_distance", "weight_clean", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
            other_cols = [c for c in self.cols_ if c not in spline_cols]
            ct = ColumnTransformer([
                ("spl", SplineTransformer(n_knots=6, degree=3, include_bias=False), spline_cols),
                ("num", StandardScaler(), other_cols),
            ])
            self.pipe_ = Pipeline([("ct", ct), ("reg", Ridge(alpha=self.alpha))])
        else:
            self.pipe_ = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=self.alpha))])

        self.pipe_.fit(work[self.cols_], work["log_rpm"])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        work = self.prep_.transform(df)
        log_rpm = self.pipe_.predict(work[self.cols_])
        return np.exp(log_rpm) * work["distance"].to_numpy(dtype=float)


@dataclass
class TreeLogRPMModel(BaseFreightModel):
    name: str = "Tree"
    backend: str = "lgbm"
    clean_outliers: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    prep_: FreightPreprocessor = field(init=False)
    model_: Any = field(init=False)
    cols_: list[str] = field(init=False)

    def _build_estimator(self) -> Any:
        if self.backend == "rf":
            defaults = dict(n_estimators=200, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=42)
            defaults.update(self.params)
            return RandomForestRegressor(**defaults)
        if self.backend == "hgbr":
            defaults = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=1.0, random_state=42)
            defaults.update(self.params)
            return HistGradientBoostingRegressor(**defaults)
        if self.backend == "lgbm":
            defaults = dict(n_estimators=600, learning_rate=0.04, num_leaves=63, min_child_samples=25, subsample=0.85, colsample_bytree=0.85, reg_alpha=0.5, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1)
            defaults.update(self.params)
            return LGBMRegressor(**defaults)
        if self.backend == "xgb":
            defaults = dict(n_estimators=600, learning_rate=0.04, max_depth=6, min_child_weight=10, subsample=0.85, colsample_bytree=0.85, reg_alpha=0.5, reg_lambda=2.0, random_state=42, n_jobs=-1, tree_method="hist")
            defaults.update(self.params)
            return XGBRegressor(**defaults)
        raise ValueError(f"Unknown backend: {self.backend}")

    def fit(self, train_df: pd.DataFrame) -> "TreeLogRPMModel":
        self.prep_ = FreightPreprocessor().fit(train_df)
        work = self.prep_.transform(train_df)
        if self.clean_outliers:
            work = work[self.prep_.clean_target_mask(work)].copy()
        self.cols_ = ALL_TABULAR_COLS
        self.model_ = self._build_estimator()
        self.model_.fit(work[self.cols_], work["log_rpm"])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        work = self.prep_.transform(df)
        log_rpm = self.model_.predict(work[self.cols_])
        return np.exp(log_rpm) * work["distance"].to_numpy(dtype=float)


@dataclass
class HybridTemporalGBDTModel(BaseFreightModel):
    """Alternating Residual Model: GBDT for non-linear spatial/load pricing + Ridge for extrapolating temporal trends."""

    name: str = "Hybrid GBDT + Temporal Ridge"
    backend: str = "lgbm"
    n_alternating_iters: int = 3
    ridge_alpha: float = 2.0
    clean_outliers: bool = True
    spatial_only_trees: bool = True
    gbdt_params: dict[str, Any] = field(default_factory=dict)
    prep_: FreightPreprocessor = field(init=False)
    spatial_model_: Any = field(init=False)
    temporal_pipe_: Pipeline = field(init=False)
    spatial_cols_: list[str] = field(init=False)
    temporal_cols_: list[str] = field(init=False)

    def _build_gbdt(self) -> Any:
        if self.backend == "lgbm":
            defaults = dict(
                n_estimators=650,
                learning_rate=0.035,
                num_leaves=63,
                min_child_samples=25,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            defaults.update(self.gbdt_params)
            return LGBMRegressor(**defaults)
        if self.backend == "xgb":
            defaults = dict(
                n_estimators=650,
                learning_rate=0.035,
                max_depth=6,
                min_child_weight=10,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=42,
                n_jobs=-1,
                tree_method="hist",
            )
            defaults.update(self.gbdt_params)
            return XGBRegressor(**defaults)
        if self.backend == "hgbr":
            defaults = dict(
                max_iter=450,
                learning_rate=0.045,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=1.5,
                random_state=42,
            )
            defaults.update(self.gbdt_params)
            return HistGradientBoostingRegressor(**defaults)
        raise ValueError(f"Unknown backend: {self.backend}")

    def fit(self, train_df: pd.DataFrame) -> "HybridTemporalGBDTModel":
        self.prep_ = FreightPreprocessor().fit(train_df)
        work = self.prep_.transform(train_df)
        if self.clean_outliers:
            work = work[self.prep_.clean_target_mask(work)].copy()

        # Spatial/load trees do NOT receive t_norm so they never freeze at Oct 31
        if self.spatial_only_trees:
            drop_from_trees = {"market_index_imp", "market_index_missing", "qe_exp7", "qe_exp14", "qe_exp21", "days_to_q_end", "sin_wk_1", "cos_wk_1"}
            self.spatial_cols_ = [c for c in SPATIAL_LOAD_COLS if c not in drop_from_trees]
        else:
            self.spatial_cols_ = [c for c in SPATIAL_LOAD_COLS if c != "market_index_imp"]
        self.temporal_cols_ = TEMPORAL_EXTRAP_COLS

        y = work["log_rpm"].to_numpy(dtype=float)
        X_sp = work[self.spatial_cols_]
        X_tm = work[self.temporal_cols_]

        # Initialize temporal prediction at 0 and alternate coordinate updates
        temp_pred = np.zeros_like(y)
        for _ in range(self.n_alternating_iters):
            self.spatial_model_ = self._build_gbdt()
            self.spatial_model_.fit(X_sp, y - temp_pred)
            sp_pred = self.spatial_model_.predict(X_sp)

            self.temporal_pipe_ = Pipeline([
                ("sc", StandardScaler()),
                ("reg", Ridge(alpha=self.ridge_alpha)),
            ])
            self.temporal_pipe_.fit(X_tm, y - sp_pred)
            temp_pred = self.temporal_pipe_.predict(X_tm)

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        work = self.prep_.transform(df)
        log_rpm = (
            self.spatial_model_.predict(work[self.spatial_cols_])
            + self.temporal_pipe_.predict(work[self.temporal_cols_])
        )
        return np.exp(log_rpm) * work["distance"].to_numpy(dtype=float)


@dataclass
class WeightedEnsembleModel(BaseFreightModel):
    name: str = "Weighted Ensemble"
    models: list[BaseFreightModel] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)

    def fit(self, train_df: pd.DataFrame) -> "WeightedEnsembleModel":
        for m in self.models:
            m.fit(train_df)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        w = np.array(self.weights, dtype=float)
        w = w / w.sum()
        preds = np.column_stack([m.predict(df) for m in self.models])
        return preds @ w
