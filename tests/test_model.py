"""Unit tests for model training and evaluation utilities."""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.evaluate import gini, ks_statistic, precision_at_top_decile
from credit_risk.features import FeatureEngineer
from credit_risk.model import CreditRiskModel, _scale_pos_weight


def _make_dataset(n: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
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
    log_odds = (
        -2.0
        + 2.5 * np.log1p(X["past_due_90"])
        + 1.5 * X["revolving_utilization"]
        + rng.normal(0, 0.5, n)
    )
    y = pd.Series((1 / (1 + np.exp(-log_odds)) > 0.5).astype(int))
    return X, y


class TestScalePosWeight:
    def test_imbalanced(self):
        y = pd.Series([0] * 93 + [1] * 7)
        spw = _scale_pos_weight(y)
        assert abs(spw - 93 / 7) < 1e-6

    def test_balanced(self):
        y = pd.Series([0, 1] * 50)
        assert _scale_pos_weight(y) == 1.0


class TestCreditRiskModel:
    def test_fit_predict(self):
        X, y = _make_dataset()
        fe = FeatureEngineer()
        X_eng = fe.fit_transform(X)
        model = CreditRiskModel(n_trials=0, calibrate=False)
        model.fit(X_eng, y, tune=False)
        preds = model.predict_proba(X_eng)
        assert preds.shape == (len(y),)
        assert preds.min() >= 0.0
        assert preds.max() <= 1.0

    def test_predict_binary(self):
        X, y = _make_dataset()
        fe = FeatureEngineer()
        X_eng = fe.fit_transform(X)
        model = CreditRiskModel(n_trials=0, calibrate=False)
        model.fit(X_eng, y, tune=False)
        binary = model.predict(X_eng, threshold=0.5)
        assert set(binary).issubset({0, 1})

    def test_save_load(self, tmp_path):
        X, y = _make_dataset()
        fe = FeatureEngineer()
        X_eng = fe.fit_transform(X)
        model = CreditRiskModel(n_trials=0, calibrate=False)
        model.fit(X_eng, y, tune=False)
        path = tmp_path / "model.joblib"
        model.save(path)
        loaded = CreditRiskModel.load(path)
        np.testing.assert_array_almost_equal(
            model.predict_proba(X_eng),
            loaded.predict_proba(X_eng),
        )


class TestMetrics:
    def test_gini_perfect(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.8, 0.9])
        assert abs(gini(y, s) - 1.0) < 1e-9

    def test_gini_random(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 1000)
        s = rng.uniform(0, 1, 1000)
        assert abs(gini(y, s)) < 0.1

    def test_ks_perfect_separation(self):
        y = np.array([0] * 50 + [1] * 50)
        s = np.array([0.1] * 50 + [0.9] * 50)
        assert ks_statistic(y, s) > 0.9

    def test_precision_top_decile_range(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 1000)
        s = rng.uniform(0, 1, 1000)
        p = precision_at_top_decile(y, s)
        assert 0 <= p <= 1
