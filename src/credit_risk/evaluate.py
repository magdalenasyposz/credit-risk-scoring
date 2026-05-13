from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", palette="muted")


def gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return 2 * roc_auc_score(y_true, y_score) - 1


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos_scores = y_score[y_true == 1]
    neg_scores = y_score[y_true == 0]
    ks, _ = stats.ks_2samp(pos_scores, neg_scores)
    return ks


def precision_at_top_decile(y_true: np.ndarray, y_score: np.ndarray) -> float:
    cutoff = np.quantile(y_score, 0.90)
    top_decile_mask = y_score >= cutoff
    return y_true[top_decile_mask].mean()


class ModelEvaluator:
    """Compute metrics and generate all evaluation plots."""

    def __init__(self, figures_dir: str | Path = "reports/figures"):
        self.figures_dir = Path(figures_dir)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        y_true: pd.Series | np.ndarray,
        y_score: np.ndarray,
    ) -> dict[str, float]:
        y_true = np.asarray(y_true)
        metrics = {
            "auc_roc": roc_auc_score(y_true, y_score),
            "auc_pr": average_precision_score(y_true, y_score),
            "gini": gini(y_true, y_score),
            "ks_statistic": ks_statistic(y_true, y_score),
            "precision_top_decile": precision_at_top_decile(y_true, y_score),
        }
        self._log_metrics(metrics)
        return metrics

    def plot_all(
        self,
        y_true: pd.Series | np.ndarray,
        y_score: np.ndarray,
        label: str = "XGBoost",
    ) -> None:
        y_true = np.asarray(y_true)
        self._plot_roc(y_true, y_score, label)
        self._plot_pr(y_true, y_score, label)
        self._plot_score_distribution(y_true, y_score)
        self._plot_ks(y_true, y_score)
        self._plot_cumulative_lift(y_true, y_score)

    # ------------------------------------------------------------------

    def _log_metrics(self, metrics: dict) -> None:
        logger.info("=" * 40)
        logger.info("Model Evaluation Results")
        logger.info("=" * 40)
        for name, val in metrics.items():
            logger.info("  %-28s %.4f", name, val)

    def _plot_roc(self, y_true, y_score, label):
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {auc:.4f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(self.figures_dir / "roc_curve.png", dpi=150)
        plt.close(fig)
        logger.info("Saved roc_curve.png")

    def _plot_pr(self, y_true, y_score, label):
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(recall, precision, lw=2, label=f"{label} (AP = {ap:.4f})")
        ax.axhline(y_true.mean(), color="k", linestyle="--", lw=1, label="Baseline")
        ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.figures_dir / "pr_curve.png", dpi=150)
        plt.close(fig)

    def _plot_score_distribution(self, y_true, y_score):
        fig, ax = plt.subplots(figsize=(7, 4))
        for label, mask, color in [
            ("Non-default (0)", y_true == 0, "#2196F3"),
            ("Default (1)", y_true == 1, "#F44336"),
        ]:
            sns.kdeplot(y_score[mask], ax=ax, label=label, color=color, fill=True, alpha=0.4)
        ax.set(xlabel="Predicted Default Probability", title="Score Distribution by Class")
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.figures_dir / "score_distribution.png", dpi=150)
        plt.close(fig)

    def _plot_ks(self, y_true, y_score):
        df = pd.DataFrame({"score": y_score, "target": y_true}).sort_values("score")
        n = len(df)
        df["cum_bad"] = df["target"].cumsum() / df["target"].sum()
        df["cum_good"] = (1 - df["target"]).cumsum() / (1 - df["target"]).sum()
        ks = (df["cum_bad"] - df["cum_good"]).abs().max()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(df["score"], df["cum_bad"], label="Cumulative Bad", color="#F44336")
        ax.plot(df["score"], df["cum_good"], label="Cumulative Good", color="#2196F3")
        ax.set(xlabel="Score Threshold", ylabel="Cumulative %", title=f"KS Plot (KS = {ks:.3f})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.figures_dir / "ks_plot.png", dpi=150)
        plt.close(fig)

    def _plot_cumulative_lift(self, y_true, y_score):
        order = np.argsort(y_score)[::-1]
        cumsum_defaults = np.cumsum(y_true[order])
        x = np.arange(1, len(y_true) + 1) / len(y_true) * 100
        lift = cumsum_defaults / (y_true.mean() * np.arange(1, len(y_true) + 1))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(x, lift, lw=2)
        ax.axhline(1, color="k", linestyle="--", lw=1, label="Random")
        ax.set(
            xlabel="% of Population Scored",
            ylabel="Lift",
            title="Cumulative Lift Curve",
            xlim=(0, 100),
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.figures_dir / "lift_curve.png", dpi=150)
        plt.close(fig)
