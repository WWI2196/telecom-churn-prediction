"""
Model Performance Visualization Module
======================================

Comprehensive visualizations for model performance analysis including:
- Model comparison charts (ROC-AUC bars, heatmaps, radar, family comparison)
- Individual model evaluation (ROC, PR curves, confusion matrix, threshold analysis)
- SHAP interpretation plots (summary, importance, dependence)
- Business performance charts (cumulative gains, lift curves)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    auc,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelPerformanceVisualizer:
    """
    Comprehensive model performance visualizations for comparison and analysis.

    Generates figures for:
    - /comparison/: Model comparison charts (4 figures)
    - /evaluation/: Individual model evaluation (4 figures per model)
    - /interpretation/: SHAP explanations (7+ figures)
    - /performance/: Multi-model performance curves (5 figures)
    """

    # Model family mapping for grouped comparisons
    MODEL_FAMILIES = {
        "Classic ML": [
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "svm",
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "SVM",
        ],
        "Gradient Boosting": ["xgboost", "lightgbm", "catboost", "XGBoost", "LightGBM", "CatBoost"],
        "Deep Learning": ["mlp", "MLP", "MLP Neural Network"],
        "Ensembles": [
            "voting_ensemble",
            "stacking_ensemble",
            "Voting Ensemble",
            "Stacking Ensemble",
        ],
    }

    def __init__(
        self,
        figsize: Tuple[int, int] = (12, 8),
        style: str = "whitegrid",
        output_base: str = "reports/figures",
    ):
        """
        Initialize ModelPerformanceVisualizer.

        Args:
            figsize: Default figure size.
            style: Seaborn style.
            output_base: Base directory for saving figures.
        """
        self.figsize = figsize
        self.style = style
        self.output_base = Path(output_base)
        sns.set_style(style)

        # Create output directories
        self.comparison_dir = self.output_base / "comparison"
        self.evaluation_dir = self.output_base / "evaluation"
        self.interpretation_dir = self.output_base / "interpretation"
        self.performance_dir = self.output_base / "performance"

        for d in [
            self.comparison_dir,
            self.evaluation_dir,
            self.interpretation_dir,
            self.performance_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        metrics: List[str] = None,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot model comparison bar chart.

        Args:
            comparison_df: DataFrame with model comparison.
            metrics: Metrics to include.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        if metrics is None:
            metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

        # Filter metrics that exist in DataFrame
        metrics = [m for m in metrics if m in comparison_df.columns]

        fig, ax = plt.subplots(figsize=self.figsize)

        x = np.arange(len(comparison_df))
        width = 0.15
        n_metrics = len(metrics)

        colors = plt.cm.Set2(np.linspace(0, 1, n_metrics))

        for i, metric in enumerate(metrics):
            offset = (i - n_metrics / 2) * width
            ax.bar(
                x + offset,
                comparison_df[metric],
                width,
                label=metric,
                color=colors[i],
            )

        ax.set_xlabel("Model", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Model Performance Comparison", fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(comparison_df["Model"], rotation=45, ha="right")
        ax.legend(loc="lower right")
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved model comparison to {save_path}")

        return fig

    def plot_multiple_roc_curves(
        self,
        results: Dict[str, Dict],
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot ROC curves for multiple models.

        Args:
            results: Dictionary with model results containing y_true, y_pred_proba.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        colors = plt.cm.Set1(np.linspace(0, 1, len(results)))

        for (model_name, result), color in zip(results.items(), colors):
            y_true = result["y_true"]
            y_pred_proba = result["y_pred_proba"]

            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            roc_auc = auc(fpr, tpr)

            ax.plot(
                fpr,
                tpr,
                lw=2,
                color=color,
                label=f"{model_name} (AUC = {roc_auc:.3f})",
            )

        ax.plot([0, 1], [0, 1], "k--", lw=2)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves - Model Comparison", fontsize=14)
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved ROC comparison to {save_path}")

        return fig

    def plot_multiple_pr_curves(
        self,
        results: Dict[str, Dict],
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot Precision-Recall curves for multiple models.

        Args:
            results: Dictionary with model results.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        colors = plt.cm.Set1(np.linspace(0, 1, len(results)))

        for (model_name, result), color in zip(results.items(), colors):
            y_true = result["y_true"]
            y_pred_proba = result["y_pred_proba"]

            precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
            pr_auc = auc(recall, precision)

            ax.plot(
                recall,
                precision,
                lw=2,
                color=color,
                label=f"{model_name} (AUC = {pr_auc:.3f})",
            )

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title("Precision-Recall Curves - Model Comparison", fontsize=14)
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved PR comparison to {save_path}")

        return fig

    def plot_training_history(
        self,
        history: Dict[str, List[float]],
        metric: str = "auc",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot training history.

        Args:
            history: Dictionary with training history.
            metric: Metric to plot.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        if f"train_{metric}" in history:
            ax.plot(
                history[f"train_{metric}"],
                label=f"Train {metric.upper()}",
                linewidth=2,
            )
        if f"val_{metric}" in history:
            ax.plot(
                history[f"val_{metric}"],
                label=f"Validation {metric.upper()}",
                linewidth=2,
            )

        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylabel(metric.upper(), fontsize=12)
        ax.set_title(f"Training History - {metric.upper()}", fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved training history to {save_path}")

        return fig

    def plot_cross_validation_scores(
        self,
        cv_results: Dict[str, List[float]],
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot cross-validation scores.

        Args:
            cv_results: Dictionary with CV scores for each model.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        positions = list(range(len(cv_results)))
        scores = list(cv_results.values())
        labels = list(cv_results.keys())

        bp = ax.boxplot(scores, positions=positions, patch_artist=True)

        colors = plt.cm.Set2(np.linspace(0, 1, len(cv_results)))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)

        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_xlabel("Model", fontsize=12)
        ax.set_ylabel("ROC-AUC Score", fontsize=12)
        ax.set_title("Cross-Validation Scores", fontsize=14)
        ax.grid(axis="y", alpha=0.3)

        # Add mean values
        for i, scores_list in enumerate(scores):
            mean_score = np.mean(scores_list)
            ax.text(
                i,
                mean_score + 0.01,
                f"{mean_score:.3f}",
                ha="center",
                fontsize=9,
            )

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved CV scores to {save_path}")

        return fig

    def plot_hpo_results(
        self,
        study_results: Dict[str, List[Tuple[int, float]]],
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot hyperparameter optimization results.

        Args:
            study_results: Dictionary with (trial_number, best_value) tuples.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        for model_name, results in study_results.items():
            trials, values = zip(*results)
            best_so_far = np.maximum.accumulate(values)
            ax.plot(trials, best_so_far, label=model_name, linewidth=2, marker="o", markersize=3)

        ax.set_xlabel("Trial", fontsize=12)
        ax.set_ylabel("Best Score", fontsize=12)
        ax.set_title("Hyperparameter Optimization Progress", fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved HPO results to {save_path}")

        return fig

    def plot_lift_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str,
        n_bins: int = 10,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot lift curve.

        Args:
            y_true: True labels.
            y_pred_proba: Predicted probabilities.
            model_name: Name of the model.
            n_bins: Number of bins.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        # Sort by predicted probability
        sorted_indices = np.argsort(y_pred_proba)[::-1]
        y_true_sorted = y_true[sorted_indices]

        # Calculate cumulative lift
        baseline_rate = y_true.mean()
        lift_data = []

        for i in range(1, n_bins + 1):
            top_pct = i / n_bins
            n_samples = int(len(y_true) * top_pct)
            top_response = y_true_sorted[:n_samples].mean()
            lift = top_response / baseline_rate
            lift_data.append((top_pct * 100, lift))

        percentages, lifts = zip(*lift_data)

        fig, ax = plt.subplots(figsize=self.figsize)
        ax.plot(percentages, lifts, marker="o", linewidth=2, label=model_name)
        ax.axhline(y=1.0, color="red", linestyle="--", label="Baseline")
        ax.set_xlabel("Top % of Predicted Churners", fontsize=12)
        ax.set_ylabel("Lift", fontsize=12)
        ax.set_title(f"Lift Curve - {model_name}", fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved lift curve to {save_path}")

        return fig

    def plot_cumulative_gains(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot cumulative gains chart.

        Args:
            y_true: True labels.
            y_pred_proba: Predicted probabilities.
            model_name: Name of the model.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        # Sort by predicted probability
        sorted_indices = np.argsort(y_pred_proba)[::-1]
        y_true_sorted = y_true[sorted_indices]

        # Calculate cumulative gains
        cumulative_gains = np.cumsum(y_true_sorted) / y_true_sorted.sum()
        percentages = np.arange(1, len(y_true) + 1) / len(y_true) * 100

        fig, ax = plt.subplots(figsize=self.figsize)
        ax.plot(
            percentages,
            cumulative_gains * 100,
            linewidth=2,
            label=f"{model_name}",
        )
        ax.plot([0, 100], [0, 100], "r--", label="Random")
        ax.plot([0, y_true.mean() * 100, 100], [0, 100, 100], "g--", label="Perfect")

        ax.set_xlabel("% of Customers Contacted", fontsize=12)
        ax.set_ylabel("% of Churners Identified", fontsize=12)
        ax.set_title(f"Cumulative Gains Chart - {model_name}", fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved cumulative gains to {save_path}")

        return fig

    def generate_performance_report(
        self,
        comparison_df: pd.DataFrame,
        model_results: Dict[str, Dict],
        save_dir: str,
    ) -> Dict[str, plt.Figure]:
        """
        Generate complete performance report.

        Args:
            comparison_df: DataFrame with model comparison.
            model_results: Dictionary with detailed results.
            save_dir: Directory to save figures.

        Returns:
            Dictionary of figures.
        """
        logger.info("Generating performance report...")

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        figures = {}

        # Model comparison
        figures["comparison"] = self.plot_model_comparison(
            comparison_df,
            save_path=str(save_path / "model_comparison.png"),
        )
        plt.close()

        # ROC curves
        if model_results:
            figures["roc"] = self.plot_multiple_roc_curves(
                model_results,
                save_path=str(save_path / "roc_curves.png"),
            )
            plt.close()

            figures["pr"] = self.plot_multiple_pr_curves(
                model_results,
                save_path=str(save_path / "pr_curves.png"),
            )
            plt.close()

            # Lift curve for best model
            best_model = comparison_df.iloc[0]["Model"]
            if best_model in model_results:
                result = model_results[best_model]
                figures["lift"] = self.plot_lift_curve(
                    np.array(result["y_true"]),
                    np.array(result["y_pred_proba"]),
                    best_model,
                    save_path=str(save_path / "lift_curve.png"),
                )
                plt.close()

                figures["gains"] = self.plot_cumulative_gains(
                    np.array(result["y_true"]),
                    np.array(result["y_pred_proba"]),
                    best_model,
                    save_path=str(save_path / "cumulative_gains.png"),
                )
                plt.close()

        logger.info("Performance report generated successfully")
        return figures

    # =========================================================================
    # COMPREHENSIVE FIGURE GENERATION METHODS
    # =========================================================================

    def generate_comparison_figures(
        self,
        model_results: Dict[str, Dict],
        metrics_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, plt.Figure]:
        """
        Generate all comparison figures for multi-model analysis.

        Generates:
        - model_comparison_heatmap.png: Performance metrics heatmap
        - roc_auc_comparison.png: ROC-AUC bar chart
        - model_family_comparison.png: Performance by model family
        - radar_comparison.png: Radar chart for top models

        Args:
            model_results: Dict with model name -> {y_true, y_pred, y_pred_proba, metrics}
            metrics_df: Optional pre-computed metrics DataFrame

        Returns:
            Dictionary of generated figures.
        """
        logger.info("Generating comparison figures...")
        figures = {}

        # Build metrics DataFrame if not provided
        if metrics_df is None:
            metrics_data = []
            for name, result in model_results.items():
                y_true = np.array(result.get("y_true", []))
                y_pred = np.array(result.get("y_pred", []))
                y_proba = np.array(result.get("y_pred_proba", []))

                if len(y_true) > 0:
                    metrics_data.append(
                        {
                            "Model": name,
                            "Accuracy": accuracy_score(y_true, y_pred),
                            "Precision": precision_score(y_true, y_pred, zero_division=0),
                            "Recall": recall_score(y_true, y_pred, zero_division=0),
                            "F1": f1_score(y_true, y_pred, zero_division=0),
                            "ROC-AUC": roc_auc_score(y_true, y_proba) if len(y_proba) > 0 else 0.5,
                        }
                    )
            metrics_df = pd.DataFrame(metrics_data)

        # 1. Performance Heatmap
        try:
            fig, ax = plt.subplots(figsize=(14, 8))
            metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
            available_cols = [c for c in metric_cols if c in metrics_df.columns]

            heatmap_data = metrics_df.set_index("Model")[available_cols]
            sns.heatmap(
                heatmap_data,
                annot=True,
                fmt=".4f",
                cmap="RdYlGn",
                vmin=0.5,
                vmax=1.0,
                ax=ax,
                linewidths=0.5,
                cbar_kws={"label": "Score"},
            )
            ax.set_title(
                "Model Performance Comparison Heatmap\n(All 9 Models)",
                fontsize=14,
                fontweight="bold",
            )
            ax.set_xlabel("Metrics", fontsize=12)
            ax.set_ylabel("Models", fontsize=12)
            plt.xticks(rotation=45, ha="right")
            plt.yticks(rotation=0)
            plt.tight_layout()

            save_path = self.comparison_dir / "model_comparison_heatmap.png"
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            figures["heatmap"] = fig
            plt.close(fig)
            logger.info(f"Saved: {save_path}")
        except Exception as e:
            logger.warning(f"Could not generate heatmap: {e}")

        # 2. ROC-AUC Bar Chart
        try:
            fig, ax = plt.subplots(figsize=(12, 6))
            sorted_df = metrics_df.sort_values("ROC-AUC", ascending=True)
            colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(sorted_df)))

            bars = ax.barh(
                sorted_df["Model"], sorted_df["ROC-AUC"], color=colors, edgecolor="black"
            )

            for bar, val in zip(bars, sorted_df["ROC-AUC"]):
                ax.text(
                    val + 0.005,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                )

            ax.set_xlabel("ROC-AUC Score", fontsize=12)
            ax.set_title(
                "Model Comparison by ROC-AUC Score\n(All 9 Models - Higher is Better)",
                fontsize=14,
                fontweight="bold",
            )
            ax.set_xlim(0.5, 1.0)
            ax.axvline(x=0.8, color="red", linestyle="--", alpha=0.5, label="Good threshold (0.8)")
            ax.legend(loc="lower right")
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout()

            save_path = self.comparison_dir / "roc_auc_comparison.png"
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            figures["roc_auc_bars"] = fig
            plt.close(fig)
            logger.info(f"Saved: {save_path}")
        except Exception as e:
            logger.warning(f"Could not generate ROC-AUC comparison: {e}")

        # 3. Model Family Comparison
        try:
            fig, ax = plt.subplots(figsize=(12, 6))
            family_metrics = []

            for family, models in self.MODEL_FAMILIES.items():
                family_data = metrics_df[metrics_df["Model"].isin(models)]
                if len(family_data) > 0:
                    family_metrics.append(
                        {
                            "Family": family,
                            "Avg ROC-AUC": family_data["ROC-AUC"].mean(),
                            "Max ROC-AUC": family_data["ROC-AUC"].max(),
                            "Avg F1": family_data["F1"].mean(),
                            "Count": len(family_data),
                        }
                    )

            if family_metrics:
                family_df = pd.DataFrame(family_metrics)
                x = np.arange(len(family_df))
                width = 0.35

                bars1 = ax.bar(
                    x - width / 2,
                    family_df["Avg ROC-AUC"],
                    width,
                    label="Avg ROC-AUC",
                    color="steelblue",
                    edgecolor="black",
                )
                bars2 = ax.bar(
                    x + width / 2,
                    family_df["Max ROC-AUC"],
                    width,
                    label="Max ROC-AUC",
                    color="lightcoral",
                    edgecolor="black",
                )

                ax.set_ylabel("Score", fontsize=12)
                ax.set_title("Performance by Model Family", fontsize=14, fontweight="bold")
                ax.set_xticks(x)
                ax.set_xticklabels(family_df["Family"], rotation=15, ha="right")
                ax.legend()
                ax.set_ylim(0.5, 1.0)
                ax.grid(axis="y", alpha=0.3)

                # Add count annotations
                for i, (bar, count) in enumerate(zip(bars1, family_df["Count"])):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.01,
                        f"n={count}",
                        ha="center",
                        fontsize=9,
                    )

                plt.tight_layout()
                save_path = self.comparison_dir / "model_family_comparison.png"
                fig.savefig(save_path, dpi=300, bbox_inches="tight")
                figures["family"] = fig
                plt.close(fig)
                logger.info(f"Saved: {save_path}")
        except Exception as e:
            logger.warning(f"Could not generate family comparison: {e}")

        # 4. Radar Chart for Top 4 Models
        try:
            top_models = metrics_df.nlargest(4, "ROC-AUC")
            categories = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
            available_cats = [c for c in categories if c in top_models.columns]

            if len(available_cats) >= 3:
                fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection="polar"))

                angles = np.linspace(0, 2 * np.pi, len(available_cats), endpoint=False).tolist()
                angles += angles[:1]

                colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

                for idx, (_, row) in enumerate(top_models.iterrows()):
                    values = [row[cat] for cat in available_cats]
                    values += values[:1]
                    ax.plot(
                        angles, values, "o-", linewidth=2, label=row["Model"], color=colors[idx]
                    )
                    ax.fill(angles, values, alpha=0.1, color=colors[idx])

                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(available_cats, fontsize=11)
                ax.set_ylim(0.5, 1.0)
                ax.set_title(
                    "Top 4 Models - Performance Radar", fontsize=14, fontweight="bold", y=1.08
                )
                ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))

                plt.tight_layout()
                save_path = self.comparison_dir / "radar_comparison.png"
                fig.savefig(save_path, dpi=300, bbox_inches="tight")
                figures["radar"] = fig
                plt.close(fig)
                logger.info(f"Saved: {save_path}")
        except Exception as e:
            logger.warning(f"Could not generate radar chart: {e}")

        return figures

    def generate_evaluation_figures(
        self,
        model_results: Dict[str, Dict],
        focus_model: Optional[str] = None,
    ) -> Dict[str, plt.Figure]:
        """
        Generate evaluation figures for models.

        Generates:
        - roc_curves_all_models.png: ROC curves for all models
        - pr_curves_all_models.png: Precision-Recall curves
        - confusion_matrix_best.png: Confusion matrix for best model
        - threshold_analysis.png: Threshold optimization analysis

        Args:
            model_results: Dict with model predictions
            focus_model: Model to focus on for detailed plots

        Returns:
            Dictionary of generated figures.
        """
        logger.info("Generating evaluation figures...")
        figures = {}

        # Get best model if not specified
        if focus_model is None:
            best_auc = 0
            for name, result in model_results.items():
                y_true = np.array(result.get("y_true", []))
                y_proba = np.array(result.get("y_pred_proba", []))
                if len(y_true) > 0 and len(y_proba) > 0:
                    try:
                        auc_score = roc_auc_score(y_true, y_proba)
                        if auc_score > best_auc:
                            best_auc = auc_score
                            focus_model = name
                    except Exception:
                        pass

        # 1. ROC Curves for All Models
        try:
            fig, ax = plt.subplots(figsize=(12, 10))
            colors = plt.cm.tab10(np.linspace(0, 1, len(model_results)))

            for (name, result), color in zip(model_results.items(), colors):
                y_true = np.array(result.get("y_true", []))
                y_proba = np.array(result.get("y_pred_proba", []))
                if len(y_true) > 0 and len(y_proba) > 0:
                    fpr, tpr, _ = roc_curve(y_true, y_proba)
                    auc_score = auc(fpr, tpr)
                    ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc_score:.4f})")

            ax.plot([0, 1], [0, 1], "k--", lw=2, label="Random (AUC=0.50)")
            ax.set_xlabel("False Positive Rate", fontsize=12)
            ax.set_ylabel("True Positive Rate", fontsize=12)
            ax.set_title("ROC Curves - All 9 Models", fontsize=14, fontweight="bold")
            ax.legend(loc="lower right", fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1.05])
            plt.tight_layout()

            save_path = self.evaluation_dir / "roc_curves_all_models.png"
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            figures["roc_all"] = fig
            plt.close(fig)
            logger.info(f"Saved: {save_path}")
        except Exception as e:
            logger.warning(f"Could not generate ROC curves: {e}")

        # 2. Precision-Recall Curves
        try:
            fig, ax = plt.subplots(figsize=(12, 10))
            colors = plt.cm.tab10(np.linspace(0, 1, len(model_results)))

            for (name, result), color in zip(model_results.items(), colors):
                y_true = np.array(result.get("y_true", []))
                y_proba = np.array(result.get("y_pred_proba", []))
                if len(y_true) > 0 and len(y_proba) > 0:
                    precision, recall, _ = precision_recall_curve(y_true, y_proba)
                    pr_auc = auc(recall, precision)
                    ax.plot(
                        recall, precision, color=color, lw=2, label=f"{name} (AUC={pr_auc:.4f})"
                    )

            # Add baseline
            if len(model_results) > 0:
                first_result = list(model_results.values())[0]
                baseline = np.mean(first_result.get("y_true", [0.5]))
                ax.axhline(
                    y=baseline, color="red", linestyle="--", label=f"Baseline ({baseline:.2f})"
                )

            ax.set_xlabel("Recall", fontsize=12)
            ax.set_ylabel("Precision", fontsize=12)
            ax.set_title("Precision-Recall Curves - All 9 Models", fontsize=14, fontweight="bold")
            ax.legend(loc="lower left", fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1.05])
            plt.tight_layout()

            save_path = self.evaluation_dir / "pr_curves_all_models.png"
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            figures["pr_all"] = fig
            plt.close(fig)
            logger.info(f"Saved: {save_path}")
        except Exception as e:
            logger.warning(f"Could not generate PR curves: {e}")

        # 3. Confusion Matrix for Best Model
        if focus_model and focus_model in model_results:
            try:
                result = model_results[focus_model]
                y_true = np.array(result.get("y_true", []))
                y_pred = np.array(result.get("y_pred", []))

                if len(y_true) > 0 and len(y_pred) > 0:
                    fig, ax = plt.subplots(figsize=(8, 8))
                    cm = confusion_matrix(y_true, y_pred)

                    sns.heatmap(
                        cm,
                        annot=True,
                        fmt="d",
                        cmap="Blues",
                        ax=ax,
                        xticklabels=["Not Churned", "Churned"],
                        yticklabels=["Not Churned", "Churned"],
                        annot_kws={"fontsize": 16},
                    )
                    ax.set_xlabel("Predicted", fontsize=12)
                    ax.set_ylabel("Actual", fontsize=12)
                    ax.set_title(
                        f"Confusion Matrix - {focus_model}\n(Best Model)",
                        fontsize=14,
                        fontweight="bold",
                    )
                    plt.tight_layout()

                    save_path = self.evaluation_dir / "confusion_matrix_best.png"
                    fig.savefig(save_path, dpi=300, bbox_inches="tight")
                    figures["confusion"] = fig
                    plt.close(fig)
                    logger.info(f"Saved: {save_path}")
            except Exception as e:
                logger.warning(f"Could not generate confusion matrix: {e}")

        # 4. Threshold Analysis
        if focus_model and focus_model in model_results:
            try:
                result = model_results[focus_model]
                y_true = np.array(result.get("y_true", []))
                y_proba = np.array(result.get("y_pred_proba", []))

                if len(y_true) > 0 and len(y_proba) > 0:
                    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                    thresholds = np.linspace(0.1, 0.9, 17)

                    metrics_by_threshold = {
                        "threshold": [],
                        "precision": [],
                        "recall": [],
                        "f1": [],
                    }
                    for thresh in thresholds:
                        preds = (y_proba >= thresh).astype(int)
                        metrics_by_threshold["threshold"].append(thresh)
                        metrics_by_threshold["precision"].append(
                            precision_score(y_true, preds, zero_division=0)
                        )
                        metrics_by_threshold["recall"].append(
                            recall_score(y_true, preds, zero_division=0)
                        )
                        metrics_by_threshold["f1"].append(f1_score(y_true, preds, zero_division=0))

                    # Left plot: Precision vs Recall tradeoff
                    axes[0].plot(
                        thresholds,
                        metrics_by_threshold["precision"],
                        "b-",
                        lw=2,
                        label="Precision",
                        marker="o",
                    )
                    axes[0].plot(
                        thresholds,
                        metrics_by_threshold["recall"],
                        "r-",
                        lw=2,
                        label="Recall",
                        marker="s",
                    )
                    axes[0].plot(
                        thresholds,
                        metrics_by_threshold["f1"],
                        "g-",
                        lw=2,
                        label="F1 Score",
                        marker="^",
                    )
                    axes[0].axvline(x=0.5, color="gray", linestyle="--", alpha=0.5)
                    axes[0].set_xlabel("Threshold", fontsize=12)
                    axes[0].set_ylabel("Score", fontsize=12)
                    axes[0].set_title(
                        "Precision-Recall Trade-off by Threshold", fontsize=12, fontweight="bold"
                    )
                    axes[0].legend()
                    axes[0].grid(True, alpha=0.3)
                    axes[0].set_xlim([0, 1])
                    axes[0].set_ylim([0, 1.05])

                    # Right plot: Find optimal threshold
                    best_f1_idx = np.argmax(metrics_by_threshold["f1"])
                    best_threshold = thresholds[best_f1_idx]

                    axes[1].plot(thresholds, metrics_by_threshold["f1"], "g-", lw=2, marker="o")
                    axes[1].axvline(
                        x=best_threshold,
                        color="red",
                        linestyle="--",
                        label=f"Optimal: {best_threshold:.2f}",
                    )
                    axes[1].scatter(
                        [best_threshold],
                        [metrics_by_threshold["f1"][best_f1_idx]],
                        color="red",
                        s=200,
                        zorder=5,
                        label=f'Best F1: {metrics_by_threshold["f1"][best_f1_idx]:.4f}',
                    )
                    axes[1].set_xlabel("Threshold", fontsize=12)
                    axes[1].set_ylabel("F1 Score", fontsize=12)
                    axes[1].set_title(
                        f"Optimal Threshold Selection\n{focus_model}",
                        fontsize=12,
                        fontweight="bold",
                    )
                    axes[1].legend()
                    axes[1].grid(True, alpha=0.3)

                    plt.tight_layout()
                    save_path = self.evaluation_dir / "threshold_analysis.png"
                    fig.savefig(save_path, dpi=300, bbox_inches="tight")
                    figures["threshold"] = fig
                    plt.close(fig)
                    logger.info(f"Saved: {save_path}")
            except Exception as e:
                logger.warning(f"Could not generate threshold analysis: {e}")

        return figures

    def generate_interpretation_figures(
        self,
        model: Any,
        X: pd.DataFrame,
        feature_importance: Optional[Dict[str, float]] = None,
        model_name: str = "Best Model",
    ) -> Dict[str, plt.Figure]:
        """
        Generate SHAP and feature importance interpretation figures.

        Generates:
        - shap_summary.png: SHAP beeswarm plot
        - shap_bar.png: SHAP mean absolute values
        - shap_waterfall.png: Waterfall for single prediction
        - feature_importance.png: Model's built-in importance
        - shap_dependence_*.png: Dependence plots for top features

        Args:
            model: Trained model
            X: Feature data
            feature_importance: Optional precomputed importance
            model_name: Name for titles

        Returns:
            Dictionary of generated figures.
        """
        logger.info("Generating interpretation figures...")
        figures = {}

        # Try to import SHAP
        try:
            import shap

            shap_available = True
        except ImportError:
            logger.warning("SHAP not available - skipping SHAP plots")
            shap_available = False

        # Sample data for SHAP (limit to 500 for speed)
        X_sample = X.sample(n=min(500, len(X)), random_state=42) if len(X) > 500 else X

        if shap_available:
            try:
                # Create SHAP explainer
                if hasattr(model, "predict_proba"):
                    explainer = shap.Explainer(model, X_sample, feature_names=list(X.columns))
                    shap_values = explainer(X_sample)
                else:
                    explainer = shap.Explainer(model.predict, X_sample)
                    shap_values = explainer(X_sample)

                # 1. SHAP Summary Plot
                fig, ax = plt.subplots(figsize=(12, 10))
                shap.summary_plot(shap_values, X_sample, show=False, max_display=15)
                plt.title(
                    f"SHAP Feature Impact Summary\n{model_name}", fontsize=14, fontweight="bold"
                )
                plt.tight_layout()

                save_path = self.interpretation_dir / "shap_summary.png"
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                figures["shap_summary"] = fig
                plt.close()
                logger.info(f"Saved: {save_path}")

                # 2. SHAP Bar Plot
                fig, ax = plt.subplots(figsize=(10, 8))
                shap.plots.bar(shap_values, show=False, max_display=15)
                plt.title(
                    f"SHAP Feature Importance (Mean |SHAP|)\n{model_name}",
                    fontsize=14,
                    fontweight="bold",
                )
                plt.tight_layout()

                save_path = self.interpretation_dir / "shap_bar.png"
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                figures["shap_bar"] = fig
                plt.close()
                logger.info(f"Saved: {save_path}")

                # 3. SHAP Waterfall for single prediction
                fig, ax = plt.subplots(figsize=(12, 8))
                shap.plots.waterfall(shap_values[0], show=False, max_display=15)
                plt.title(
                    f"SHAP Waterfall - Single Prediction Explanation\n{model_name}",
                    fontsize=14,
                    fontweight="bold",
                )
                plt.tight_layout()

                save_path = self.interpretation_dir / "shap_waterfall.png"
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                figures["shap_waterfall"] = fig
                plt.close()
                logger.info(f"Saved: {save_path}")

                # 4. SHAP Dependence Plots for top 3 features
                mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
                top_features_idx = np.argsort(mean_abs_shap)[-3:][::-1]

                for i, idx in enumerate(top_features_idx):
                    feature_name = X.columns[idx]
                    fig, ax = plt.subplots(figsize=(10, 6))
                    shap.plots.scatter(shap_values[:, idx], color=shap_values, show=False)
                    plt.title(
                        f"SHAP Dependence: {feature_name}\n{model_name}",
                        fontsize=14,
                        fontweight="bold",
                    )
                    plt.tight_layout()

                    save_path = (
                        self.interpretation_dir / f"shap_dependence_{i + 1}_{feature_name}.png"
                    )
                    plt.savefig(save_path, dpi=300, bbox_inches="tight")
                    figures[f"shap_dep_{feature_name}"] = fig
                    plt.close()
                    logger.info(f"Saved: {save_path}")

            except Exception as e:
                logger.warning(f"SHAP analysis failed: {e}")

        # 5. Feature Importance (from model or provided)
        if feature_importance:
            try:
                fig, ax = plt.subplots(figsize=(10, 8))
                sorted_features = sorted(
                    feature_importance.items(), key=lambda x: abs(x[1]), reverse=True
                )[:15]
                features, importances = zip(*sorted_features)

                colors = ["green" if v >= 0 else "red" for v in importances]
                y_pos = np.arange(len(features))

                ax.barh(y_pos, importances, color=colors, edgecolor="black")
                ax.set_yticks(y_pos)
                ax.set_yticklabels(features)
                ax.set_xlabel("Importance", fontsize=12)
                ax.set_title(
                    f"Feature Importance - {model_name}\n(Top 15 Features)",
                    fontsize=14,
                    fontweight="bold",
                )
                ax.grid(axis="x", alpha=0.3)
                ax.invert_yaxis()
                plt.tight_layout()

                save_path = self.interpretation_dir / "feature_importance.png"
                fig.savefig(save_path, dpi=300, bbox_inches="tight")
                figures["importance"] = fig
                plt.close(fig)
                logger.info(f"Saved: {save_path}")
            except Exception as e:
                logger.warning(f"Could not generate feature importance plot: {e}")

        # Also try to extract from model if not provided
        elif hasattr(model, "feature_importances_"):
            try:
                fig, ax = plt.subplots(figsize=(10, 8))
                importances = model.feature_importances_
                indices = np.argsort(importances)[-15:]

                ax.barh(
                    range(len(indices)), importances[indices], color="steelblue", edgecolor="black"
                )
                ax.set_yticks(range(len(indices)))
                ax.set_yticklabels([X.columns[i] for i in indices])
                ax.set_xlabel("Importance", fontsize=12)
                ax.set_title(
                    f"Feature Importance - {model_name}\n(Top 15 Features)",
                    fontsize=14,
                    fontweight="bold",
                )
                ax.grid(axis="x", alpha=0.3)
                plt.tight_layout()

                save_path = self.interpretation_dir / "feature_importance.png"
                fig.savefig(save_path, dpi=300, bbox_inches="tight")
                figures["importance"] = fig
                plt.close(fig)
                logger.info(f"Saved: {save_path}")
            except Exception as e:
                logger.warning(f"Could not extract feature importance: {e}")

        return figures

    def generate_performance_figures(
        self,
        model_results: Dict[str, Dict],
        best_model: Optional[str] = None,
    ) -> Dict[str, plt.Figure]:
        """
        Generate comprehensive performance figures.

        Generates:
        - lift_curves.png: Lift curves for all models
        - cumulative_gains.png: Gains chart for all models
        - calibration_plot.png: Probability calibration
        - learning_curve.png: Learning curve if history available
        - performance_summary.png: Overall summary dashboard

        Args:
            model_results: Dict with model predictions
            best_model: Name of best model

        Returns:
            Dictionary of generated figures.
        """
        logger.info("Generating performance figures...")
        figures = {}

        # Determine best model
        if best_model is None:
            best_auc = 0
            for name, result in model_results.items():
                y_true = np.array(result.get("y_true", []))
                y_proba = np.array(result.get("y_pred_proba", []))
                if len(y_true) > 0 and len(y_proba) > 0:
                    try:
                        auc_score = roc_auc_score(y_true, y_proba)
                        if auc_score > best_auc:
                            best_auc = auc_score
                            best_model = name
                    except Exception:
                        pass

        # 1. Lift Curves
        try:
            fig, ax = plt.subplots(figsize=(12, 8))
            colors = plt.cm.tab10(np.linspace(0, 1, len(model_results)))

            for (name, result), color in zip(model_results.items(), colors):
                y_true = np.array(result.get("y_true", []))
                y_proba = np.array(result.get("y_pred_proba", []))

                if len(y_true) > 0 and len(y_proba) > 0:
                    sorted_idx = np.argsort(y_proba)[::-1]
                    y_sorted = y_true[sorted_idx]
                    baseline = y_true.mean()

                    lifts = []
                    for pct in range(10, 110, 10):
                        n = int(len(y_sorted) * pct / 100)
                        response = y_sorted[:n].mean()
                        lifts.append(response / baseline if baseline > 0 else 1)

                    ax.plot(range(10, 110, 10), lifts, "o-", color=color, lw=2, label=name)

            ax.axhline(y=1.0, color="red", linestyle="--", lw=2, label="Random")
            ax.set_xlabel("% of Customers Targeted (Top Scorers)", fontsize=12)
            ax.set_ylabel("Lift", fontsize=12)
            ax.set_title(
                "Lift Curves - All 9 Models\n(Higher is Better)", fontsize=14, fontweight="bold"
            )
            ax.legend(loc="upper right", fontsize=9)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()

            save_path = self.performance_dir / "lift_curves.png"
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            figures["lift"] = fig
            plt.close(fig)
            logger.info(f"Saved: {save_path}")
        except Exception as e:
            logger.warning(f"Could not generate lift curves: {e}")

        # 2. Cumulative Gains
        try:
            fig, ax = plt.subplots(figsize=(12, 8))
            colors = plt.cm.tab10(np.linspace(0, 1, len(model_results)))

            for (name, result), color in zip(model_results.items(), colors):
                y_true = np.array(result.get("y_true", []))
                y_proba = np.array(result.get("y_pred_proba", []))

                if len(y_true) > 0 and len(y_proba) > 0:
                    sorted_idx = np.argsort(y_proba)[::-1]
                    y_sorted = y_true[sorted_idx]

                    gains = np.cumsum(y_sorted) / y_sorted.sum() * 100
                    pcts = np.arange(1, len(y_sorted) + 1) / len(y_sorted) * 100

                    ax.plot(pcts, gains, color=color, lw=1.5, label=name, alpha=0.8)

            ax.plot([0, 100], [0, 100], "r--", lw=2, label="Random")
            ax.fill_between([0, 100], [0, 100], alpha=0.1, color="red")
            ax.set_xlabel("% of Customers Contacted", fontsize=12)
            ax.set_ylabel("% of Churners Identified", fontsize=12)
            ax.set_title("Cumulative Gains Chart - All 9 Models", fontsize=14, fontweight="bold")
            ax.legend(loc="lower right", fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.set_xlim([0, 100])
            ax.set_ylim([0, 100])
            plt.tight_layout()

            save_path = self.performance_dir / "cumulative_gains.png"
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            figures["gains"] = fig
            plt.close(fig)
            logger.info(f"Saved: {save_path}")
        except Exception as e:
            logger.warning(f"Could not generate cumulative gains: {e}")

        # 3. Performance Summary Dashboard
        try:
            fig = plt.figure(figsize=(16, 10))

            # Collect metrics
            metrics_data = []
            for name, result in model_results.items():
                y_true = np.array(result.get("y_true", []))
                y_pred = np.array(result.get("y_pred", []))
                y_proba = np.array(result.get("y_pred_proba", []))

                if len(y_true) > 0:
                    metrics_data.append(
                        {
                            "Model": name,
                            "Accuracy": accuracy_score(y_true, y_pred),
                            "Precision": precision_score(y_true, y_pred, zero_division=0),
                            "Recall": recall_score(y_true, y_pred, zero_division=0),
                            "F1": f1_score(y_true, y_pred, zero_division=0),
                            "ROC-AUC": roc_auc_score(y_true, y_proba) if len(y_proba) > 0 else 0.5,
                        }
                    )

            if not metrics_data:
                logger.warning("No metrics data for summary")
                return figures

            df = pd.DataFrame(metrics_data).sort_values("ROC-AUC", ascending=False)

            # Subplot 1: Bar chart of all metrics
            ax1 = fig.add_subplot(2, 2, 1)
            x = np.arange(len(df))
            width = 0.15
            metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
            colors = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6", "#f39c12"]

            for i, (metric, color) in enumerate(zip(metrics, colors)):
                ax1.bar(x + i * width, df[metric], width, label=metric, color=color)

            ax1.set_ylabel("Score", fontsize=10)
            ax1.set_title("All Metrics by Model", fontsize=12, fontweight="bold")
            ax1.set_xticks(x + width * 2)
            ax1.set_xticklabels(df["Model"], rotation=45, ha="right", fontsize=8)
            ax1.legend(loc="lower right", fontsize=8)
            ax1.set_ylim(0.5, 1.0)
            ax1.grid(axis="y", alpha=0.3)

            # Subplot 2: ROC-AUC ranking
            ax2 = fig.add_subplot(2, 2, 2)
            bars = ax2.barh(
                df["Model"], df["ROC-AUC"], color=plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(df)))
            )
            ax2.set_xlabel("ROC-AUC", fontsize=10)
            ax2.set_title("Model Ranking by ROC-AUC", fontsize=12, fontweight="bold")
            ax2.set_xlim(0.5, 1.0)
            ax2.grid(axis="x", alpha=0.3)
            for bar, val in zip(bars, df["ROC-AUC"]):
                ax2.text(
                    val + 0.005,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}",
                    va="center",
                    fontsize=8,
                )

            # Subplot 3: Best model highlight
            ax3 = fig.add_subplot(2, 2, 3)
            best = df.iloc[0]
            metrics_vals = [
                best["Accuracy"],
                best["Precision"],
                best["Recall"],
                best["F1"],
                best["ROC-AUC"],
            ]
            bars = ax3.bar(metrics, metrics_vals, color=colors, edgecolor="black")
            ax3.set_ylabel("Score", fontsize=10)
            ax3.set_title(f'Best Model: {best["Model"]}', fontsize=12, fontweight="bold")
            ax3.set_ylim(0.5, 1.0)
            ax3.grid(axis="y", alpha=0.3)
            for bar, val in zip(bars, metrics_vals):
                ax3.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.01,
                    f"{val:.4f}",
                    ha="center",
                    fontsize=9,
                )

            # Subplot 4: Summary text
            ax4 = fig.add_subplot(2, 2, 4)
            ax4.axis("off")

            summary_text = f"""
╔══════════════════════════════════════════════════╗
║         CHURN PREDICTION MODEL SUMMARY           ║
╠══════════════════════════════════════════════════╣
║  Total Models Evaluated: {len(df):>3}                     ║
║  Best Model: {best['Model']:<26} ║
║  Best ROC-AUC: {best['ROC-AUC']:.4f}                          ║
║  Best F1 Score: {best['F1']:.4f}                         ║
║  Best Recall: {best['Recall']:.4f}                           ║
╠══════════════════════════════════════════════════╣
║  Average ROC-AUC (all models): {df['ROC-AUC'].mean():.4f}            ║
║  ROC-AUC Std Dev: {df['ROC-AUC'].std():.4f}                      ║
║  Min ROC-AUC: {df['ROC-AUC'].min():.4f}                           ║
║  Max ROC-AUC: {df['ROC-AUC'].max():.4f}                           ║
╚══════════════════════════════════════════════════╝
"""
            ax4.text(
                0.1,
                0.5,
                summary_text,
                fontsize=10,
                fontfamily="monospace",
                verticalalignment="center",
                bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.3),
            )

            plt.tight_layout()
            save_path = self.performance_dir / "performance_summary.png"
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            figures["summary"] = fig
            plt.close(fig)
            logger.info(f"Saved: {save_path}")
        except Exception as e:
            logger.warning(f"Could not generate performance summary: {e}")

        # 4. Model Complexity vs Performance
        try:
            # Simple complexity estimation
            complexity_estimates = {
                "Logistic Regression": 1,
                "Decision Tree": 2,
                "SVM": 3,
                "Random Forest": 5,
                "XGBoost": 6,
                "LightGBM": 6,
                "CatBoost": 6,
                "MLP": 7,
                "Voting Ensemble": 8,
                "Stacking Ensemble": 9,
            }

            fig, ax = plt.subplots(figsize=(10, 6))

            for name, result in model_results.items():
                y_true = np.array(result.get("y_true", []))
                y_proba = np.array(result.get("y_pred_proba", []))

                if len(y_true) > 0 and len(y_proba) > 0:
                    auc_score = roc_auc_score(y_true, y_proba)
                    complexity = complexity_estimates.get(name, 5)
                    ax.scatter(complexity, auc_score, s=100, label=name)
                    ax.annotate(
                        name,
                        (complexity, auc_score),
                        textcoords="offset points",
                        xytext=(5, 5),
                        fontsize=8,
                    )

            ax.set_xlabel("Model Complexity (Estimated)", fontsize=12)
            ax.set_ylabel("ROC-AUC Score", fontsize=12)
            ax.set_title("Model Complexity vs Performance", fontsize=14, fontweight="bold")
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0.7, 0.9)
            plt.tight_layout()

            save_path = self.performance_dir / "complexity_vs_performance.png"
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            figures["complexity"] = fig
            plt.close(fig)
            logger.info(f"Saved: {save_path}")
        except Exception as e:
            logger.warning(f"Could not generate complexity plot: {e}")

        return figures

    def generate_all_figures(
        self,
        model_results: Dict[str, Dict],
        best_model: Any = None,
        X: Optional[pd.DataFrame] = None,
        feature_importance: Optional[Dict[str, float]] = None,
        best_model_name: str = "Best Model",
        metrics_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Dict[str, plt.Figure]]:
        """
        Generate all figures for the complete report.

        This is the main entry point for comprehensive figure generation.

        Args:
            model_results: Dict with model name -> {y_true, y_pred, y_pred_proba}
            best_model: Trained best model object (for SHAP)
            X: Feature data (for SHAP)
            feature_importance: Feature importance dict
            best_model_name: Name of best model
            metrics_df: Pre-computed metrics DataFrame

        Returns:
            Nested dict of all generated figures by category.
        """
        logger.info("=" * 60)
        logger.info("GENERATING COMPREHENSIVE FIGURE REPORT")
        logger.info("=" * 60)

        all_figures = {}

        # 1. Comparison figures
        logger.info("\n[1/4] Generating COMPARISON figures...")
        all_figures["comparison"] = self.generate_comparison_figures(model_results, metrics_df)

        # 2. Evaluation figures
        logger.info("\n[2/4] Generating EVALUATION figures...")
        all_figures["evaluation"] = self.generate_evaluation_figures(model_results, best_model_name)

        # 3. Interpretation figures
        if best_model is not None and X is not None:
            logger.info("\n[3/4] Generating INTERPRETATION figures...")
            all_figures["interpretation"] = self.generate_interpretation_figures(
                best_model, X, feature_importance, best_model_name
            )
        else:
            logger.info("\n[3/4] Skipping INTERPRETATION figures (no model/data provided)")
            all_figures["interpretation"] = {}

        # 4. Performance figures
        logger.info("\n[4/4] Generating PERFORMANCE figures...")
        all_figures["performance"] = self.generate_performance_figures(
            model_results, best_model_name
        )

        # Summary
        total_figures = sum(len(v) for v in all_figures.values())
        logger.info("\n" + "=" * 60)
        logger.info(f"COMPLETE: Generated {total_figures} figures")
        logger.info(f"  - Comparison: {len(all_figures.get('comparison', {}))}")
        logger.info(f"  - Evaluation: {len(all_figures.get('evaluation', {}))}")
        logger.info(f"  - Interpretation: {len(all_figures.get('interpretation', {}))}")
        logger.info(f"  - Performance: {len(all_figures.get('performance', {}))}")
        logger.info("=" * 60)

        return all_figures


def regenerate_all_report_figures(
    data_path: str = "data/processed/cleaned_data.csv",
    models_dir: str = "models",
    output_dir: str = "reports/figures",
    train_if_needed: bool = True,
) -> None:
    """
    Convenience function to regenerate all report figures.

    This function loads the data and available models, trains models if none exist,
    then generates comprehensive figures for the reports section.

    Args:
        data_path: Path to data CSV
        models_dir: Directory containing saved models
        output_dir: Output directory for figures
        train_if_needed: If True, train models if no saved models found
    """
    import joblib
    from pathlib import Path
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier

    logger.info("Starting figure regeneration...")

    # Load data
    data_path = Path(data_path)
    if not data_path.exists():
        alt_paths = [
            Path("data/processed/cleaned_data.csv"),
            Path("data/processed/test.csv"),
            Path("data/processed/X_test.csv"),
        ]
        for alt in alt_paths:
            if alt.exists():
                data_path = alt
                break

    if not data_path.exists():
        logger.error(f"Data not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    logger.info(f"Loaded data: {df.shape}")

    # Separate features and target
    target_col = "Churn" if "Churn" in df.columns else "target"
    if target_col not in df.columns:
        logger.error(f"Target column '{target_col}' not found")
        return

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # Load existing models or train new ones
    models_dir = Path(models_dir)
    model_results = {}
    best_model = None
    best_model_name = None
    best_auc = 0

    # Try to load saved models (excluding venv and encoders)
    model_files = [f for f in models_dir.rglob("*.joblib") if "venv" not in str(f)]
    model_files += [
        f
        for f in models_dir.rglob("*.pkl")
        if "venv" not in str(f) and "encoder" not in str(f).lower()
    ]

    for model_path in model_files:
        try:
            model = joblib.load(model_path)
            name = model_path.stem.replace("_model", "").replace("_", " ").title()

            y_pred = model.predict(X_test)
            y_proba = (
                model.predict_proba(X_test)[:, 1]
                if hasattr(model, "predict_proba")
                else y_pred.astype(float)
            )

            auc_score = roc_auc_score(y_test, y_proba)

            model_results[name] = {
                "y_true": y_test.values if hasattr(y_test, "values") else y_test,
                "y_pred": y_pred,
                "y_pred_proba": y_proba,
                "model": model,
            }

            if auc_score > best_auc:
                best_auc = auc_score
                best_model = model
                best_model_name = name

            logger.info(f"Loaded {name}: ROC-AUC = {auc_score:.4f}")
        except Exception as e:
            logger.warning(f"Could not load {model_path}: {e}")

    # If no models found, train models
    if not model_results and train_if_needed:
        logger.info("No saved models found. Training models...")

        # Scale data for algorithms that need it (LR, SVM, MLP)
        # Scaling is the PRIMARY fix for convergence - not just increasing iterations!
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Convergence parameters explained:
        # - tol: Tolerance for stopping criteria (default=1e-4). Lower = more precise
        # - max_iter: Safety limit. Algorithm stops when tol is reached OR max_iter hit
        # - With scaled data, convergence typically happens in 100-500 iterations
        # - max_iter=1000 is a generous safety margin for scaled data

        models_to_train = {
            "Logistic Regression": (
                LogisticRegression(
                    max_iter=1000,  # Safety limit, usually converges in <200
                    tol=1e-4,  # Stop when improvement < 0.0001 (default, good balance)
                    solver="lbfgs",  # Best for small-medium datasets
                    random_state=42,
                ),
                True,
            ),  # needs scaling
            "Decision Tree": (DecisionTreeClassifier(max_depth=10, random_state=42), False),
            "Random Forest": (
                RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
                False,
            ),
            "SVM": (
                SVC(
                    probability=True,
                    tol=1e-3,  # SVM default, good for most cases
                    max_iter=-1,  # No limit (let it converge naturally with scaling)
                    random_state=42,
                ),
                True,
            ),  # needs scaling
            "MLP": (
                MLPClassifier(
                    hidden_layer_sizes=(100, 50),
                    max_iter=500,  # With scaling, usually converges in <300
                    tol=1e-4,  # Default tolerance
                    early_stopping=True,  # Stop if validation score doesn't improve
                    validation_fraction=0.1,
                    n_iter_no_change=10,  # Stop after 10 iterations without improvement
                    random_state=42,
                ),
                True,
            ),  # needs scaling
        }

        # Try to add advanced models if available
        try:
            from xgboost import XGBClassifier

            models_to_train["XGBoost"] = (
                XGBClassifier(
                    n_estimators=100, max_depth=6, random_state=42, n_jobs=-1, verbosity=0
                ),
                False,
            )
        except ImportError:
            pass

        try:
            from lightgbm import LGBMClassifier

            models_to_train["LightGBM"] = (
                LGBMClassifier(
                    n_estimators=100, max_depth=6, random_state=42, n_jobs=-1, verbose=-1
                ),
                False,
            )
        except ImportError:
            pass

        try:
            from catboost import CatBoostClassifier

            models_to_train["CatBoost"] = (
                CatBoostClassifier(iterations=100, depth=6, random_state=42, verbose=0),
                False,
            )
        except ImportError:
            pass

        for name, (model, needs_scaling) in models_to_train.items():
            try:
                logger.info(f"Training {name}...")
                # Use scaled data for algorithms that need it
                X_tr = X_train_scaled if needs_scaling else X_train
                X_te = X_test_scaled if needs_scaling else X_test

                model.fit(X_tr, y_train)

                y_pred = model.predict(X_te)
                y_proba = (
                    model.predict_proba(X_te)[:, 1]
                    if hasattr(model, "predict_proba")
                    else y_pred.astype(float)
                )

                auc_score = roc_auc_score(y_test, y_proba)

                model_results[name] = {
                    "y_true": y_test.values if hasattr(y_test, "values") else y_test,
                    "y_pred": y_pred,
                    "y_pred_proba": y_proba,
                    "model": model,
                }

                if auc_score > best_auc:
                    best_auc = auc_score
                    best_model = model
                    best_model_name = name

                logger.info(f"  ✓ {name}: ROC-AUC = {auc_score:.4f}")
            except Exception as e:
                logger.warning(f"  ✗ Could not train {name}: {e}")

        # Add voting ensemble using sklearn-compatible tree-based models
        # CatBoost excluded due to sklearn version compatibility issues
        sklearn_tree_models = ["Random Forest", "XGBoost", "LightGBM", "Decision Tree"]
        ensemble_candidates = [
            (name, result["model"])
            for name, result in model_results.items()
            if name in sklearn_tree_models and "model" in result
        ]

        if len(ensemble_candidates) >= 2:
            try:
                voting = VotingClassifier(estimators=ensemble_candidates[:5], voting="soft")
                voting.fit(X_train, y_train)  # Uses unscaled data, which is fine for tree models

                y_pred = voting.predict(X_test)
                y_proba = voting.predict_proba(X_test)[:, 1]
                auc_score = roc_auc_score(y_test, y_proba)

                model_results["Voting Ensemble"] = {
                    "y_true": y_test.values if hasattr(y_test, "values") else y_test,
                    "y_pred": y_pred,
                    "y_pred_proba": y_proba,
                    "model": voting,
                }

                if auc_score > best_auc:
                    best_auc = auc_score
                    best_model = voting
                    best_model_name = "Voting Ensemble"

                logger.info(f"  ✓ Voting Ensemble: ROC-AUC = {auc_score:.4f}")
            except Exception as e:
                logger.warning(f"  ✗ Could not train Voting Ensemble: {e}")

    if not model_results:
        logger.error("No models available")
        return

    logger.info(f"\nBest model: {best_model_name} (ROC-AUC: {best_auc:.4f})")

    # Generate figures
    visualizer = ModelPerformanceVisualizer(output_base=output_dir)

    # Extract feature importance if available
    feature_importance = None
    if best_model and hasattr(best_model, "feature_importances_"):
        feature_importance = dict(zip(X_test.columns, best_model.feature_importances_))
    elif best_model and hasattr(best_model, "coef_"):
        feature_importance = dict(zip(X_test.columns, np.abs(best_model.coef_).flatten()))

    visualizer.generate_all_figures(
        model_results=model_results,
        best_model=best_model,
        X=X_test,
        feature_importance=feature_importance,
        best_model_name=best_model_name,
    )

    logger.info("Figure regeneration complete!")


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    # Run figure regeneration from command line
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--regenerate":
        regenerate_all_report_figures()
    else:
        print("Usage: python model_performance.py --regenerate")
        print("Or import and use ModelPerformanceVisualizer class directly")
