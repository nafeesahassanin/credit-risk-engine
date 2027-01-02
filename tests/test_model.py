"""Run from the project folder: python -m unittest discover tests -v"""
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import altman_zscore
import scoring_model as sm
import stress_simulator as st
from normalization_test import METHODS
from sensitivity import weight_sensitivity


def sample():
    base = dict(year=2025, z_score=2.0, net_profit_margin=0.05,
                return_on_assets=0.04, current_ratio=1.2, fcf_margin=0.05,
                asset_turnover=0.6, debt_to_equity=3.0, shareholders_equity=10.0)
    low = dict(base, ticker="LOW", z_score=1.0, net_profit_margin=0.0,
               return_on_assets=0.0, current_ratio=1.0, fcf_margin=0.0,
               asset_turnover=0.4, debt_to_equity=6.0)
    high = dict(base, ticker="HIGH", z_score=4.0, net_profit_margin=0.15,
                return_on_assets=0.12, current_ratio=2.0, fcf_margin=0.15,
                asset_turnover=0.9, debt_to_equity=1.0)
    return pd.DataFrame([low, dict(base, ticker="MID"), high])


def score(df):
    return sm.calculate_composite_scores(df).set_index("ticker")


class ScoringTests(unittest.TestCase):
    def test_every_metric_has_correct_direction(self):
        before = score(sample()).loc["MID", "composite_score"]
        better = {"z_score": 3.0, "net_profit_margin": 0.10,
                  "return_on_assets": 0.08, "current_ratio": 1.6,
                  "fcf_margin": 0.10, "asset_turnover": 0.75,
                  "debt_to_equity": 2.0}
        for metric, value in better.items():
            df = sample()
            df.loc[df.ticker == "MID", metric] = value
            with self.subTest(metric=metric):
                self.assertGreater(score(df).loc["MID", "composite_score"], before)

    def test_negative_equity_gets_worst_leverage_score(self):
        df = sample()
        df.loc[df.ticker == "HIGH", ["shareholders_equity", "debt_to_equity"]] = [-5.0, -9.0]
        # HIGH has the best turnover (60 points) and must get 0 for leverage
        self.assertAlmostEqual(score(df).loc["HIGH", "efficiency_score"], 60.0)

    def test_input_is_not_modified(self):
        df = sample()
        original = df.copy()
        sm.calculate_composite_scores(df)
        pd.testing.assert_frame_equal(df, original)

    def test_missing_value_stays_missing(self):
        for values in ([1.0, np.nan, 3.0], [2.0, np.nan, 2.0]):
            self.assertTrue(np.isnan(sm.normalize_score(pd.Series(values))[1]))

    def test_all_methods_stay_in_range_and_direction(self):
        values = pd.Series([1.0, 2.0, 3.0, 4.0, 50.0])
        for name, method in METHODS.items():
            with self.subTest(method=name):
                up, down = method(values), method(values, higher_is_better=False)
                self.assertTrue(up.between(0, 100).all())
                self.assertTrue(up.is_monotonic_increasing)
                self.assertTrue(down.is_monotonic_decreasing)

    def test_higher_composite_means_lower_distress(self):
        result = score(sample()).sort_values("composite_score")
        self.assertTrue(result.distress_probability.is_monotonic_decreasing)


class ZScoreTests(unittest.TestCase):
    def test_formula_on_hand_worked_example(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.db")
            conn = sqlite3.connect(path)
            pd.DataFrame([dict(ticker="T", year=2025, ebit=10, revenue=100)]
                         ).to_sql("income_statement", conn, index=False)
            pd.DataFrame([dict(ticker="T", year=2025, total_assets=100.0,
                               working_capital=20.0, retained_earnings=30.0,
                               total_liabilities=50.0)]
                         ).to_sql("balance_sheet", conn, index=False)
            pd.DataFrame([dict(ticker="T", year=2025, market_cap=100.0)]
                         ).to_sql("market_data", conn, index=False)
            conn.close()
            with mock.patch.object(altman_zscore, "DB_PATH", path):
                z = altman_zscore.calculate_z_scores().z_score[0]
        # 1.2*.2 + 1.4*.3 + 3.3*.1 + 0.6*2 + 1.0*1
        self.assertAlmostEqual(z, 3.19)


class StressTests(unittest.TestCase):
    company = dict(revenue=100.0, ebit=10.0, total_assets=100.0,
                   working_capital=20.0, retained_earnings=30.0,
                   total_liabilities=50.0, market_cap=100.0)

    def run_with(self, **shocks):
        scenario = {f"{n}_shock": {"mean": shocks.get(n, 0.0), "std": 0.0}
                    for n in ("revenue", "cost", "asset", "equity")}
        return st.simulated_stressed_zscore(self.company, scenario, 5)

    def test_no_shock_returns_baseline(self):
        np.testing.assert_allclose(self.run_with(), 3.19)

    def test_each_bad_shock_lowers_z(self):
        for shock in (dict(revenue=-0.2), dict(cost=0.1),
                      dict(asset=-0.1), dict(equity=-0.3)):
            with self.subTest(**shock):
                self.assertTrue((self.run_with(**shock) < 3.19).all())


class SensitivityTests(unittest.TestCase):
    def test_dominant_company_always_ranks_first(self):
        scores = pd.DataFrame({k: [90, 10] for k in
                               ("altman", "profitability", "liquidity", "efficiency")},
                              index=["A", "B"])
        self.assertEqual(weight_sensitivity(scores).loc["A", "worst_rank"], 1)


if __name__ == "__main__":
    unittest.main()
