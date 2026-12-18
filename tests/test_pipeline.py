"""Unit tests for data cleaning, feature engineering, and leakage prevention."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_prep import FreightPreprocessor, SPATIAL_LOAD_COLS, TEMPORAL_EXTRAP_COLS  # noqa: E402


class TestFreightPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.train = pd.DataFrame({
            "load_id": ["TR-1", "TR-2", "TR-3", "TR-4"],
            "pickup": ["Lexington", "Dallas", "Lexington", "Miami"],
            "delivery": ["Fort Wayne", "Atlanta", "Atlanta", "Fort Wayne"],
            "pickup_lat": [36.99, 31.83, 36.99, 25.76],
            "pickup_lon": [-85.00, -94.38, -85.00, -80.19],
            "delivery_lat": [41.32, 34.85, 34.85, 41.32],
            "delivery_lon": [-85.36, -86.29, -86.29, -85.36],
            "distance": [360.0, 780.0, 380.0, 1100.0],
            "equipment": ["Dry Van", "Reefer", "Flatbed", "Dry Van"],
            "weight": [30000.0, -25000.0, np.nan, 40000.0],
            "date": ["2025-01-10", "2025-02-15", "2025-03-31", "2025-06-29"],
            "market_index": [0.95, 1.05, np.nan, 1.25],
            "quote_signal": [2.10, 2.30, 1.90, 2.00],
            "posted_rate": [790.0, 1800.0, 920.0, 2250.0],
        })

    def test_negative_and_missing_weight_recovery(self) -> None:
        prep = FreightPreprocessor().fit(self.train)
        out = prep.transform(self.train)
        self.assertEqual(out.loc[1, "weight_clean"], 25000.0)
        self.assertEqual(out.loc[1, "weight_was_negative"], 1.0)
        self.assertEqual(out.loc[2, "weight_missing"], 1.0)
        self.assertFalse(out["weight_clean"].isna().any())

    def test_december_missing_columns_supported(self) -> None:
        prep = FreightPreprocessor().fit(self.train)
        dec = pd.DataFrame({
            "pickup": ["Lexington"],
            "delivery": ["Fort Wayne"],
            "distance": [360.0],
            "equipment": ["Dry Van"],
            "weight": [32000.0],
            "date": ["2025-12-31"],
        })
        out = prep.transform(dec)
        self.assertAlmostEqual(out.loc[0, "pickup_lat"], 36.99)
        self.assertAlmostEqual(out.loc[0, "delivery_lon"], -85.36)
        self.assertFalse(out["market_index_imp"].isna().any())
        self.assertAlmostEqual(out.loc[0, "days_to_q_end"], 0.0)

    def test_quote_signal_excluded_from_model_features(self) -> None:
        self.assertNotIn("quote_signal", SPATIAL_LOAD_COLS)
        self.assertNotIn("quote_signal", TEMPORAL_EXTRAP_COLS)


if __name__ == "__main__":
    unittest.main()
