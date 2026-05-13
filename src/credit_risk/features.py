from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer


class DelinquencyAggregator(BaseEstimator, TransformerMixin):
    """Collapse the three past-due count columns into aggregate features."""

    def fit(self, X: pd.DataFrame, y=None) -> "DelinquencyAggregator":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["delinquency_total"] = (
            X["past_due_30_59"] + X["past_due_60_89"] + X["past_due_90"]
        )
        X["ever_seriously_delinquent"] = (X["past_due_90"] > 0).astype(int)
        return X


class RatioFeatureAdder(BaseEstimator, TransformerMixin):
    """Add domain-specific ratio and interaction features."""

    def fit(self, X: pd.DataFrame, y=None) -> "RatioFeatureAdder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        income = X["monthly_income"].fillna(X["monthly_income"].median())
        deps = X["dependents"].fillna(0)

        X["income_per_capita"] = income / (deps + 1)
        X["debt_to_income"] = X["debt_ratio"] * np.log1p(income)
        X["utilization_x_delinquency"] = (
            X["revolving_utilization"] * np.log1p(X["delinquency_total"])
        )
        return X


class LogTransformer(BaseEstimator, TransformerMixin):
    """Apply log1p to right-skewed numeric columns."""

    SKEWED = ["monthly_income", "income_per_capita", "debt_to_income"]

    def fit(self, X: pd.DataFrame, y=None) -> "LogTransformer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.SKEWED:
            if col in X.columns:
                X[f"log_{col}"] = np.log1p(X[col].clip(lower=0))
        return X


class AgeBinner(BaseEstimator, TransformerMixin):
    """Ordinal age buckets that capture non-linear age effect."""

    BINS = [0, 25, 40, 60, 200]
    LABELS = [0, 1, 2, 3]

    def fit(self, X: pd.DataFrame, y=None) -> "AgeBinner":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["age_bin"] = pd.cut(
            X["age"], bins=self.BINS, labels=self.LABELS
        ).astype(float)
        return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip numeric features at a given upper percentile to reduce outlier impact."""

    def __init__(self, upper: float = 0.99):
        self.upper = upper
        self._caps: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y=None) -> "Winsorizer":
        numeric = X.select_dtypes(include="number").columns
        self._caps = X[numeric].quantile(self.upper).to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, cap in self._caps.items():
            if col in X.columns:
                X[col] = X[col].clip(upper=cap)
        return X


class MedianImputer(BaseEstimator, TransformerMixin):
    """Impute missing values with column medians (fit on train only)."""

    def __init__(self):
        self._medians: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y=None) -> "MedianImputer":
        self._medians = X.median().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.fillna(self._medians)


def build_feature_pipeline(winsorize_upper: float = 0.99) -> Pipeline:
    """Return the full feature engineering pipeline (fit on train, apply to all)."""
    return Pipeline(
        steps=[
            ("impute", MedianImputer()),
            ("winsorize", Winsorizer(upper=winsorize_upper)),
            ("delinquency", DelinquencyAggregator()),
            ("ratios", RatioFeatureAdder()),
            ("log_transform", LogTransformer()),
            ("age_bins", AgeBinner()),
        ]
    )


class FeatureEngineer:
    """Convenience wrapper: fit on train, transform both splits."""

    def __init__(self, winsorize_upper: float = 0.99):
        self.pipeline = build_feature_pipeline(winsorize_upper)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.pipeline.fit_transform(X)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.pipeline.transform(X)
