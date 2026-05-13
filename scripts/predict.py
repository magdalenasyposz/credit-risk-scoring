"""
Batch scoring script for new applicants.

Usage:
    python scripts/predict.py \
        --input  data/new_applicants.csv \
        --output data/scores.csv \
        --threshold 0.15
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import yaml

from credit_risk.data import FEATURE_COLS
from credit_risk.features import FeatureEngineer
from credit_risk.model import CreditRiskModel

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main(args: argparse.Namespace) -> None:
    cfg = load_config()

    df = pd.read_csv(args.input, index_col=0)
    logger.info("Loaded %d applicants from %s", len(df), args.input)

    # Normalise column names (handles Kaggle format)
    from credit_risk.data import KAGGLE_RENAME
    overlap = set(df.columns) & set(KAGGLE_RENAME)
    if overlap:
        df = df.rename(columns=KAGGLE_RENAME)

    missing_feat = set(FEATURE_COLS) - set(df.columns)
    if missing_feat:
        raise ValueError(f"Input is missing features: {missing_feat}")

    X = df[FEATURE_COLS]

    fe = FeatureEngineer(winsorize_upper=cfg["features"]["winsorize_upper"])
    # Re-fit on this batch for inference — production would load a fitted transformer
    X_eng = fe.fit_transform(X)

    model = CreditRiskModel.load(cfg["model"]["model_path"])
    scores = model.predict_proba(X_eng)
    decisions = (scores >= args.threshold).astype(int)

    out = df.copy()
    out["default_probability"] = scores.round(4)
    out["predicted_default"] = decisions
    out["risk_band"] = pd.cut(
        scores,
        bins=[0, 0.05, 0.10, 0.20, 0.40, 1.0],
        labels=["Very Low", "Low", "Medium", "High", "Very High"],
    )
    out.to_csv(args.output, index=True)
    logger.info("Scores saved → %s", args.output)
    logger.info(
        "Predicted default rate: %.2f%%", 100 * decisions.mean()
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch scoring for new applicants")
    p.add_argument("--input", required=True, help="Path to applicants CSV")
    p.add_argument("--output", required=True, help="Path for output CSV")
    p.add_argument(
        "--threshold", type=float, default=0.15,
        help="Decision threshold (default: 0.15)"
    )
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
