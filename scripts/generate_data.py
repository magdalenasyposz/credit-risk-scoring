"""
Generate a synthetic credit risk dataset that mirrors the
'Give Me Some Credit' (Kaggle) feature set and distribution.

Produces: data/raw/training.csv  (~150 000 rows, ~7% default rate)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

OUT_PATH = Path("data/raw/training.csv")
N_SAMPLES = 150_000
RANDOM_STATE = 42


def generate(n: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ── Demographics ──────────────────────────────────────────────────
    age = rng.normal(52, 14, n).clip(18, 100).astype(int)

    # Monthly income: right-skewed lognormal, ~$5 400 median
    monthly_income = np.exp(rng.normal(8.5, 0.8, n)).clip(500, 50_000)

    # Dependents: Poisson, mostly 0-3
    dependents = rng.poisson(0.75, n).clip(0, 20).astype(float)

    # ── Credit utilisation ────────────────────────────────────────────
    # Beta → many near 0 (low utilisation) or 1 (maxed out)
    revolving_util = rng.beta(0.6, 1.2, n).clip(0, 1)

    # ── Debt metrics ──────────────────────────────────────────────────
    debt_ratio = np.exp(rng.normal(0.2, 1.4, n)).clip(0, 20)

    # ── Trade-line counts ─────────────────────────────────────────────
    open_credit_lines = rng.poisson(8.5, n).clip(0, 58).astype(int)
    real_estate_loans = rng.poisson(1.0, n).clip(0, 54).astype(int)

    # ── Delinquency (mostly 0, with heavy right tail) ─────────────────
    past_due_30_59 = rng.negative_binomial(1, 0.85, n).clip(0, 98).astype(int)
    past_due_60_89 = rng.negative_binomial(1, 0.93, n).clip(0, 98).astype(int)
    past_due_90 = rng.negative_binomial(1, 0.91, n).clip(0, 98).astype(int)

    # ── Target via logistic model ─────────────────────────────────────
    log_income = np.log1p(monthly_income / 1_000)
    log_odds = (
        -3.6
        + 2.8 * np.log1p(past_due_90)
        + 2.0 * np.log1p(past_due_30_59)
        + 1.7 * np.log1p(past_due_60_89)
        + 1.8 * revolving_util
        + 0.5 * np.log1p(debt_ratio)
        - 0.03 * (age - 50)
        - 0.35 * log_income
        + rng.normal(0, 0.7, n)   # irreducible noise — controls Bayes AUC
    )
    prob = 1 / (1 + np.exp(-log_odds))
    default = rng.binomial(1, prob, n)

    # ── Missing values (match real dataset patterns) ──────────────────
    monthly_income = monthly_income.astype(float)
    monthly_income[rng.random(n) < 0.198] = np.nan
    dependents = dependents.astype(float)
    dependents[rng.random(n) < 0.026] = np.nan

    df = pd.DataFrame(
        {
            "default": default,
            "revolving_utilization": revolving_util.round(4),
            "age": age,
            "past_due_30_59": past_due_30_59,
            "debt_ratio": debt_ratio.round(4),
            "monthly_income": monthly_income.round(0),
            "open_credit_lines": open_credit_lines,
            "past_due_90": past_due_90,
            "real_estate_loans": real_estate_loans,
            "past_due_60_89": past_due_60_89,
            "dependents": dependents,
        }
    )
    return df


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    default_rate = df["default"].mean()
    logger.info("Generated %d rows | default rate: %.2f%%", len(df), 100 * default_rate)
    df.to_csv(OUT_PATH, index_label="id")
    logger.info("Saved → %s", OUT_PATH)


if __name__ == "__main__":
    main()
