"""
End-to-end training script.

Usage:
    python scripts/train.py                     # with Optuna tuning
    python scripts/train.py --no-tune           # use config defaults
    python scripts/train.py --trials 20         # quick tuning run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.data import CreditDataLoader
from credit_risk.evaluate import ModelEvaluator
from credit_risk.explain import SHAPExplainer
from credit_risk.features import FeatureEngineer
from credit_risk.model import CreditRiskModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main(args: argparse.Namespace) -> None:
    cfg = load_config()
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    model_cfg = cfg["model"]
    tune_cfg = cfg["tuning"]
    report_cfg = cfg["reporting"]

    # ── Data ──────────────────────────────────────────────────────────
    loader = CreditDataLoader(
        data_path=data_cfg["raw_path"],
        random_state=data_cfg["random_state"],
    )
    df = loader.load()
    X_train, X_test, y_train, y_test = loader.split(df, test_size=data_cfg["test_size"])

    # ── Features ──────────────────────────────────────────────────────
    fe = FeatureEngineer(winsorize_upper=feat_cfg["winsorize_upper"])
    X_train_eng = fe.fit_transform(X_train)
    X_test_eng = fe.transform(X_test)

    # ── Model ─────────────────────────────────────────────────────────
    model = CreditRiskModel(
        random_state=model_cfg["random_state"],
        cv_folds=data_cfg.get("cv_folds", 5),
        calibrate=model_cfg["calibrate"],
        n_trials=args.trials if not args.no_tune else 0,
        timeout=tune_cfg["timeout_seconds"],
    )
    model.fit(
        X_train_eng,
        y_train,
        tune=not args.no_tune,
        xgb_params=cfg.get("xgb_defaults"),
    )
    model.save(model_cfg["model_path"])

    # ── Evaluation ────────────────────────────────────────────────────
    y_score = model.predict_proba(X_test_eng)
    evaluator = ModelEvaluator(figures_dir=report_cfg["figures_dir"])
    metrics = evaluator.evaluate(y_test, y_score)
    evaluator.plot_all(y_test, y_score)

    # ── SHAP explainability ───────────────────────────────────────────
    raw_model = (
        model._model.estimator
        if hasattr(model._model, "estimator")
        else model._model
    )
    explainer = SHAPExplainer(raw_model, figures_dir=report_cfg["figures_dir"])
    explainer.fit(X_train_eng, sample_size=report_cfg["shap_sample_size"])
    explainer.plot_summary(max_display=report_cfg["top_n_features"])
    explainer.plot_bar(max_display=report_cfg["top_n_features"])

    for feat in ["revolving_utilization", "past_due_90", "delinquency_total"]:
        if feat in X_train_eng.columns:
            explainer.plot_dependence(feat)

    importance_table = explainer.feature_importance_table(top_n=report_cfg["top_n_features"])
    importance_table.to_csv("reports/feature_importance.csv", index=False)

    logger.info("Training complete.")
    logger.info("AUC-ROC: %.4f | Gini: %.4f | KS: %.4f",
                metrics["auc_roc"], metrics["gini"], metrics["ks_statistic"])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train credit risk model")
    p.add_argument("--no-tune", action="store_true", help="Skip Optuna tuning")
    p.add_argument("--trials", type=int, default=50, help="Number of Optuna trials")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
