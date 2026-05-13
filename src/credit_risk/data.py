from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# Canonical feature names used throughout the pipeline
FEATURE_COLS = [
    "revolving_utilization",
    "age",
    "past_due_30_59",
    "debt_ratio",
    "monthly_income",
    "open_credit_lines",
    "past_due_90",
    "real_estate_loans",
    "past_due_60_89",
    "dependents",
]
TARGET_COL = "default"

# Mapping from Give Me Some Credit (Kaggle) column names → canonical names
KAGGLE_RENAME = {
    "SeriousDlqin2yrs": "default",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "past_due_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "past_due_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "past_due_60_89",
    "NumberOfDependents": "dependents",
}


class CreditDataLoader:
    """Load, validate, and split the credit risk dataset."""

    def __init__(self, data_path: str | Path, random_state: int = 42):
        self.data_path = Path(data_path)
        self.random_state = random_state

    def load(self) -> pd.DataFrame:
        logger.info("Loading data from %s", self.data_path)
        df = pd.read_csv(self.data_path, index_col=0)
        df = self._normalize_columns(df)
        self._validate(df)
        logger.info("Loaded %d rows, %d features", len(df), len(FEATURE_COLS))
        return df

    def split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        X = df[FEATURE_COLS]
        y = df[TARGET_COL]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        logger.info(
            "Train: %d rows (%.1f%% positive) | Test: %d rows (%.1f%% positive)",
            len(y_train),
            100 * y_train.mean(),
            len(y_test),
            100 * y_test.mean(),
        )
        return X_train, X_test, y_train, y_test

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        overlap = set(df.columns) & set(KAGGLE_RENAME)
        if overlap:
            df = df.rename(columns=KAGGLE_RENAME)
        missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        return df[[TARGET_COL] + FEATURE_COLS].copy()

    def _validate(self, df: pd.DataFrame) -> None:
        assert df[TARGET_COL].isin([0, 1]).all(), "Target must be binary 0/1"
        assert (df["age"] >= 0).all(), "Age must be non-negative"
        default_rate = df[TARGET_COL].mean()
        if not (0.01 <= default_rate <= 0.5):
            logger.warning("Unusual default rate: %.2f%%", 100 * default_rate)
