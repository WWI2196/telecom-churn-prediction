"""
Model Evaluation Module
=======================

Comprehensive model evaluation and visualization.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Any, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    auc,
)
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation and visualization.

    Provides methods for calculating metrics, plotting curves,
    and generating evaluation reports.
    """

    def __init__(self, figsize: Tuple[int, int] = (10, 8)):
        """
        Initialize ModelEvaluator.

        Args:
            figsize: Default figure size for plots.
        """
        self.figsize = figsize
        self.metrics_history: Dict[str, Dict] = {}

    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, float]:
        """
        Calculate comprehensive classification metrics.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_pred_proba: Predicted probabilities.

        Returns:
            Dictionary of metrics.
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
            "pr_auc": average_precision_score(y_true, y_pred_proba),
        }

        return metrics

    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str,
        save_path: Optional[str] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """
        Plot ROC curve.

        Args:
            y_true: True labels.
            y_pred_proba: Predicted probabilities.
            model_name: Name of the model.
            save_path: Path to save the figure.
            ax: Matplotlib axes to plot on.

        Returns:
            Matplotlib figure.
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()

        ax.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=2)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curve", fontsize=14)
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.tight_layout()
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved ROC curve to {save_path}")

        return fig

    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str,
        save_path: Optional[str] = None,
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """
        Plot Precision-Recall curve.

        Args:
            y_true: True labels.
            y_pred_proba: Predicted probabilities.
            model_name: Name of the model.
            save_path: Path to save the figure.
            ax: Matplotlib axes to plot on.

        Returns:
            Matplotlib figure.
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        pr_auc = auc(recall, precision)

        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()

        ax.plot(recall, precision, lw=2, label=f"{model_name} (AUC = {pr_auc:.3f})")
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title("Precision-Recall Curve", fontsize=14)
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.tight_layout()
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved PR curve to {save_path}")

        return fig

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        save_path: Optional[str] = None,
        normalize: bool = False,
    ) -> plt.Figure:
        """
        Plot confusion matrix.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            model_name: Name of the model.
            save_path: Path to save the figure.
            normalize: Whether to normalize the matrix.

        Returns:
            Matplotlib figure.
        """
        cm = confusion_matrix(y_true, y_pred)

        if normalize:
            cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
            fmt = ".2f"
        else:
            fmt = "d"

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=["No Churn", "Churn"],
            yticklabels=["No Churn", "Churn"],
            ax=ax,
        )
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title(f"Confusion Matrix - {model_name}", fontsize=14)

        # Add accuracy
        accuracy = (cm[0, 0] + cm[1, 1]) / cm.sum()
        ax.text(
            0.5,
            -0.1,
            f"Accuracy: {accuracy:.3f}",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
        )

        if save_path:
            plt.tight_layout()
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved confusion matrix to {save_path}")

        return fig

    def plot_threshold_analysis(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str,
        save_path: Optional[str] = None,
    ) -> Tuple[plt.Figure, float]:
        """
        Analyze different classification thresholds.

        Args:
            y_true: True labels.
            y_pred_proba: Predicted probabilities.
            model_name: Name of the model.
            save_path: Path to save the figure.

        Returns:
            Tuple of (figure, optimal_threshold).
        """
        thresholds = np.arange(0.1, 1.0, 0.05)
        metrics_list = []

        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            metrics_list.append(
                {
                    "threshold": threshold,
                    "precision": precision_score(y_true, y_pred, zero_division=0),
                    "recall": recall_score(y_true, y_pred, zero_division=0),
                    "f1_score": f1_score(y_true, y_pred, zero_division=0),
                }
            )

        metrics_df = pd.DataFrame(metrics_list)

        fig, ax = plt.subplots(figsize=self.figsize)
        ax.plot(
            metrics_df["threshold"],
            metrics_df["precision"],
            label="Precision",
            marker="o",
        )
        ax.plot(
            metrics_df["threshold"],
            metrics_df["recall"],
            label="Recall",
            marker="s",
        )
        ax.plot(
            metrics_df["threshold"],
            metrics_df["f1_score"],
            label="F1-Score",
            marker="^",
        )

        ax.set_xlabel("Classification Threshold", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title(f"Threshold Analysis - {model_name}", fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Find optimal threshold (max F1)
        optimal_idx = metrics_df["f1_score"].idxmax()
        optimal_threshold = metrics_df.loc[optimal_idx, "threshold"]
        ax.axvline(x=optimal_threshold, color="red", linestyle="--", alpha=0.7)
        ax.text(
            optimal_threshold + 0.02,
            0.5,
            f"Optimal: {optimal_threshold:.2f}",
            color="red",
        )

        if save_path:
            plt.tight_layout()
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved threshold analysis to {save_path}")

        return fig, optimal_threshold

    def plot_feature_importance(
        self,
        feature_importance: Dict[str, float],
        model_name: str,
        top_n: int = 20,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot feature importance.

        Args:
            feature_importance: Dictionary of feature names and importances.
            model_name: Name of the model.
            top_n: Number of top features to show.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[
            :top_n
        ]

        features = [item[0] for item in sorted_features]
        importances = [item[1] for item in sorted_features]

        fig, ax = plt.subplots(figsize=(10, 8))
        bars = ax.barh(range(len(features)), importances, color="steelblue")
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.set_xlabel("Feature Importance", fontsize=12)
        ax.set_title(f"Top {top_n} Feature Importance - {model_name}", fontsize=14)

        # Add value labels
        for bar, importance in zip(bars, importances):
            ax.text(
                importance + 0.001,
                bar.get_y() + bar.get_height() / 2,
                f"{importance:.4f}",
                va="center",
                fontsize=9,
            )

        if save_path:
            plt.tight_layout()
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved feature importance to {save_path}")

        return fig

    def generate_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str,
        feature_importance: Optional[Dict[str, float]] = None,
        save_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_pred_proba: Predicted probabilities.
            model_name: Name of the model.
            feature_importance: Feature importance dictionary.
            save_dir: Directory to save figures.

        Returns:
            Dictionary with evaluation results.
        """
        logger.info(f"Generating evaluation report for {model_name}...")

        # Calculate metrics
        metrics = self.calculate_metrics(y_true, y_pred, y_pred_proba)

        report = {
            "model_name": model_name,
            "metrics": metrics,
            "classification_report": classification_report(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }

        # Generate plots if save_dir provided
        if save_dir:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)

            self.plot_roc_curve(
                y_true,
                y_pred_proba,
                model_name,
                save_path=str(save_path / f"roc_curve_{model_name}.png"),
            )
            plt.close()

            self.plot_precision_recall_curve(
                y_true,
                y_pred_proba,
                model_name,
                save_path=str(save_path / f"pr_curve_{model_name}.png"),
            )
            plt.close()

            self.plot_confusion_matrix(
                y_true,
                y_pred,
                model_name,
                save_path=str(save_path / f"confusion_matrix_{model_name}.png"),
            )
            plt.close()

            fig, optimal_threshold = self.plot_threshold_analysis(
                y_true,
                y_pred_proba,
                model_name,
                save_path=str(save_path / f"threshold_analysis_{model_name}.png"),
            )
            plt.close()
            report["optimal_threshold"] = optimal_threshold

            if feature_importance:
                self.plot_feature_importance(
                    feature_importance,
                    model_name,
                    save_path=str(save_path / f"feature_importance_{model_name}.png"),
                )
                plt.close()

        # Store in history
        self.metrics_history[model_name] = report

        logger.info(f"Report generated for {model_name}")
        return report

    def compare_models(
        self,
        models_results: Dict[str, Dict],
        save_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Compare multiple models.

        Args:
            models_results: Dictionary of model results.
            save_path: Path to save comparison figure.

        Returns:
            DataFrame with model comparison.
        """
        comparison_data = []

        for model_name, result in models_results.items():
            metrics = result.get("metrics", result)
            comparison_data.append(
                {
                    "Model": model_name,
                    "Accuracy": metrics.get("accuracy", 0),
                    "Precision": metrics.get("precision", 0),
                    "Recall": metrics.get("recall", 0),
                    "F1": metrics.get("f1_score", metrics.get("f1", 0)),
                    "ROC-AUC": metrics.get("roc_auc", 0),
                    "PR-AUC": metrics.get("pr_auc", 0),
                }
            )

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values("ROC-AUC", ascending=False)

        if save_path:
            comparison_df.to_csv(save_path, index=False)
            logger.info(f"Saved model comparison to {save_path}")

        return comparison_df


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    # Uncomment to test with actual data
    # evaluator = ModelEvaluator()
    # report = evaluator.generate_report(
    #     y_test, y_pred, y_pred_proba, "XGBoost",
    #     save_dir="reports/figures"
    # )
