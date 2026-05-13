from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)


def _scale_pos_weight(y: pd.Series) -> float:
    neg, pos = (y == 0).sum(), (y == 1).sum()
    return neg / pos


class CreditRiskModel:
    """XGBoost credit risk classifier with Optuna tuning and calibration."""

    def __init__(
        self,
        random_state: int = 42,
        cv_folds: int = 5,
        calibrate: bool = True,
        n_trials: int = 50,
        timeout: int = 600,
    ):
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.calibrate = calibrate
        self.n_trials = n_trials
        self.timeout = timeout
        self._model: XGBClassifier | CalibratedClassifierCV | None = None
        self.best_params_: dict[str, Any] = {}
        self.cv_auc_: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        tune: bool = True,
        xgb_params: dict | None = None,
    ) -> "CreditRiskModel":
        spw = _scale_pos_weight(y)
        logger.info("scale_pos_weight = %.2f", spw)

        if tune:
            logger.info("Starting Optuna hyperparameter search (%d trials)", self.n_trials)
            self.best_params_ = self._tune(X, y, spw)
        else:
            self.best_params_ = xgb_params or {}

        base_model = self._build_xgb(self.best_params_, spw)

        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        scores = cross_val_score(base_model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        self.cv_auc_ = scores.mean()
        logger.info(
            "CV AUC-ROC: %.4f ± %.4f", scores.mean(), scores.std()
        )

        base_model.fit(X, y)

        if self.calibrate:
            self._model = CalibratedClassifierCV(
                base_model, method="isotonic", cv="prefit"
            )
            self._model.fit(X, y)
        else:
            self._model = base_model

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self._model is not None, "Call fit() first"
        return self._model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, path)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "CreditRiskModel":
        instance = cls()
        instance._model = joblib.load(path)
        return instance

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_xgb(self, params: dict, spw: float) -> XGBClassifier:
        defaults = dict(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method="hist",
            eval_metric="auc",
            scale_pos_weight=spw,
            random_state=self.random_state,
            n_jobs=-1,
        )
        defaults.update(params)
        return XGBClassifier(**defaults)

    def _tune(self, X: pd.DataFrame, y: pd.Series, spw: float) -> dict:
        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 800),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
                "gamma": trial.suggest_float("gamma", 0, 2.0),
            }
            model = self._build_xgb(params, spw)
            scores = cross_val_score(
                model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1
            )
            return scores.mean()

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout)
        logger.info("Best CV AUC from tuning: %.4f", study.best_value)
        return study.best_params
