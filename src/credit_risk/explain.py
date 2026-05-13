from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """SHAP TreeExplainer wrapper for global and local explainability."""

    def __init__(self, model, figures_dir: str | Path = "reports/figures"):
        self.figures_dir = Path(figures_dir)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self._explainer = shap.TreeExplainer(model)
        self._shap_values: Optional[np.ndarray] = None
        self._X_sample: Optional[pd.DataFrame] = None

    def fit(self, X: pd.DataFrame, sample_size: int = 2000) -> "SHAPExplainer":
        """Compute SHAP values on a representative sample."""
        if len(X) > sample_size:
            X_sample = X.sample(sample_size, random_state=42)
        else:
            X_sample = X.copy()
        logger.info("Computing SHAP values on %d rows…", len(X_sample))
        self._shap_values = self._explainer.shap_values(X_sample)
        self._X_sample = X_sample
        logger.info("SHAP values computed.")
        return self

    # ------------------------------------------------------------------
    # Global plots
    # ------------------------------------------------------------------

    def plot_summary(self, max_display: int = 15) -> None:
        self._check_fitted()
        fig, ax = plt.subplots(figsize=(8, 6))
        shap.summary_plot(
            self._shap_values,
            self._X_sample,
            max_display=max_display,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(self.figures_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved shap_summary.png")

    def plot_bar(self, max_display: int = 15) -> None:
        self._check_fitted()
        shap.summary_plot(
            self._shap_values,
            self._X_sample,
            plot_type="bar",
            max_display=max_display,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(self.figures_dir / "shap_bar.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved shap_bar.png")

    def plot_dependence(self, feature: str, interaction: str = "auto") -> None:
        self._check_fitted()
        shap.dependence_plot(
            feature,
            self._shap_values,
            self._X_sample,
            interaction_index=interaction,
            show=False,
        )
        plt.tight_layout()
        safe_name = feature.replace(" ", "_")
        plt.savefig(
            self.figures_dir / f"shap_dependence_{safe_name}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    # ------------------------------------------------------------------
    # Local explainability
    # ------------------------------------------------------------------

    def explain_single(
        self, X_instance: pd.DataFrame, index: int = 0
    ) -> None:
        """Waterfall plot for a single applicant."""
        shap_values = self._explainer.shap_values(X_instance)
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[index],
                base_values=self._explainer.expected_value,
                data=X_instance.iloc[index],
                feature_names=X_instance.columns.tolist(),
            ),
            show=False,
        )
        plt.tight_layout()
        plt.savefig(
            self.figures_dir / f"shap_waterfall_row{index}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    # ------------------------------------------------------------------
    # Business report
    # ------------------------------------------------------------------

    def feature_importance_table(self, top_n: int = 15) -> pd.DataFrame:
        """Return a DataFrame of mean |SHAP| per feature — business-ready."""
        self._check_fitted()
        mean_abs = np.abs(self._shap_values).mean(axis=0)
        table = (
            pd.DataFrame(
                {"feature": self._X_sample.columns, "mean_abs_shap": mean_abs}
            )
            .sort_values("mean_abs_shap", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
        table["rank"] = table.index + 1
        table["contribution_%"] = (
            100 * table["mean_abs_shap"] / table["mean_abs_shap"].sum()
        ).round(1)
        return table[["rank", "feature", "mean_abs_shap", "contribution_%"]]

    def risk_driver_summary(
        self, X_instance: pd.DataFrame, index: int = 0
    ) -> pd.DataFrame:
        """Human-readable risk driver table for a single applicant."""
        shap_vals = self._explainer.shap_values(X_instance)[index]
        df = pd.DataFrame(
            {
                "feature": X_instance.columns,
                "value": X_instance.iloc[index].values,
                "shap_value": shap_vals,
            }
        ).sort_values("shap_value", ascending=False)
        df["direction"] = df["shap_value"].apply(
            lambda v: "increases risk" if v > 0 else "decreases risk"
        )
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if self._shap_values is None:
            raise RuntimeError("Call fit() before plotting.")
