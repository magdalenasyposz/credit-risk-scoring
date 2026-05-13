"""Unit tests for feature engineering pipeline."""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.features import (
    AgeBinner,
    DelinquencyAggregator,
    FeatureEngineer,
    LogTransformer,
    MedianImputer,
    RatioFeatureAdder,
    Winsorizer,
)


def _make_sample(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "revolving_utilization": rng.uniform(0, 1, n),
            "age": rng.integers(18, 80, n),
            "past_due_30_59": rng.integers(0, 5, n),
            "debt_ratio": rng.exponential(1.0, n),
            "monthly_income": rng.normal(5000, 2000, n).clip(500),
            "open_credit_lines": rng.integers(0, 20, n),
            "past_due_90": rng.integers(0, 3, n),
            "real_estate_loans": rng.integers(0, 5, n),
            "past_due_60_89": rng.integers(0, 3, n),
            "dependents": rng.integers(0, 5, n).astype(float),
        }
    )


class TestMedianImputer:
    def test_fills_missing(self):
        df = _make_sample()
        df.loc[0:9, "monthly_income"] = np.nan
        imputer = MedianImputer()
        out = imputer.fit_transform(df)
        assert out["monthly_income"].isna().sum() == 0

    def test_no_data_leakage(self):
        train = _make_sample(100)
        test = _make_sample(20, seed=99)
        test.loc[:, "monthly_income"] = np.nan
        imputer = MedianImputer()
        imputer.fit(train)
        out = imputer.transform(test)
        expected_fill = train["monthly_income"].median()
        assert np.isclose(out["monthly_income"].iloc[0], expected_fill)


class TestWinsorizer:
    def test_clips_outliers(self):
        df = _make_sample()
        df.loc[0, "debt_ratio"] = 1_000_000
        w = Winsorizer(upper=0.99)
        out = w.fit_transform(df)
        assert out["debt_ratio"].max() < 1_000_000

    def test_fit_on_train_only(self):
        train = _make_sample(200)
        test = pd.DataFrame({"debt_ratio": [1e9]})
        w = Winsorizer(upper=0.99)
        w.fit(train)
        out = w.transform(test)
        assert out["debt_ratio"].iloc[0] <= train["debt_ratio"].quantile(0.99) + 1e-6


class TestDelinquencyAggregator:
    def test_adds_total_column(self):
        df = _make_sample()
        out = DelinquencyAggregator().fit_transform(df)
        assert "delinquency_total" in out.columns
        expected = df["past_due_30_59"] + df["past_due_60_89"] + df["past_due_90"]
        pd.testing.assert_series_equal(
            out["delinquency_total"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_adds_ever_delinquent_flag(self):
        df = _make_sample()
        df["past_due_90"] = 0
        out = DelinquencyAggregator().fit_transform(df)
        assert out["ever_seriously_delinquent"].sum() == 0


class TestRatioFeatureAdder:
    def test_new_columns_present(self):
        df = DelinquencyAggregator().fit_transform(_make_sample())
        out = RatioFeatureAdder().fit_transform(df)
        for col in ["income_per_capita", "debt_to_income", "utilization_x_delinquency"]:
            assert col in out.columns

    def test_no_inf_values(self):
        df = DelinquencyAggregator().fit_transform(_make_sample())
        out = RatioFeatureAdder().fit_transform(df)
        numeric = out.select_dtypes(include="number")
        assert not np.isinf(numeric.values).any()


class TestLogTransformer:
    def test_log_columns_created(self):
        df = RatioFeatureAdder().fit_transform(
            DelinquencyAggregator().fit_transform(_make_sample())
        )
        out = LogTransformer().fit_transform(df)
        assert "log_monthly_income" in out.columns


class TestAgeBinner:
    def test_bins_cover_range(self):
        df = _make_sample()
        out = AgeBinner().fit_transform(df)
        assert out["age_bin"].notna().all()
        assert set(out["age_bin"].dropna().unique()).issubset({0.0, 1.0, 2.0, 3.0})


class TestFeatureEngineer:
    def test_no_nans_after_pipeline(self):
        df = _make_sample()
        df.loc[0:4, "monthly_income"] = np.nan
        df.loc[5:7, "dependents"] = np.nan
        fe = FeatureEngineer()
        out = fe.fit_transform(df)
        assert out.isna().sum().sum() == 0

    def test_train_test_consistency(self):
        train = _make_sample(200)
        test = _make_sample(50, seed=77)
        fe = FeatureEngineer()
        out_train = fe.fit_transform(train)
        out_test = fe.transform(test)
        assert list(out_train.columns) == list(out_test.columns)
