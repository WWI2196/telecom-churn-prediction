"""
Model Interpretation Module
===========================

Model interpretation using SHAP values.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
import shap
import matplotlib.pyplot as plt
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelInterpreter:
    """
    Model interpretation using SHAP values.
    
    Provides global and local explanations for model predictions.
    """

    def __init__(
        self,
        model: Any,
        X_train: pd.DataFrame,
        feature_names: Optional[List[str]] = None,
    ):
        """
        Initialize ModelInterpreter.

        Args:
            model: Trained model.
            X_train: Training features for background data.
            feature_names: List of feature names.
        """
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names or list(X_train.columns)
        self.explainer: Optional[shap.Explainer] = None
        self.shap_values: Optional[np.ndarray] = None

    def create_explainer(self, model_type: str = "tree") -> shap.Explainer:
        """
        Create SHAP explainer for the model.

        Args:
            model_type: Type of explainer ('tree', 'linear', 'kernel').

        Returns:
            SHAP explainer.
        """
        logger.info(f"Creating {model_type} SHAP explainer...")

        if model_type == "tree":
            self.explainer = shap.TreeExplainer(self.model)
        elif model_type == "linear":
            self.explainer = shap.LinearExplainer(self.model, self.X_train)
        elif model_type == "kernel":
            # Use a sample for kernel explainer (computationally expensive)
            background = shap.sample(self.X_train, 100)
            self.explainer = shap.KernelExplainer(
                self.model.predict_proba, background
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        logger.info("SHAP explainer created successfully")
        return self.explainer

    def calculate_shap_values(
        self,
        X: Optional[pd.DataFrame] = None,
        sample_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Calculate SHAP values.

        Args:
            X: Features to explain. If None, uses X_train.
            sample_size: Sample size for faster computation.

        Returns:
            SHAP values array.
        """
        if self.explainer is None:
            raise ValueError("Explainer not created. Call create_explainer first.")

        if X is None:
            X = self.X_train

        if sample_size and len(X) > sample_size:
            sample_idx = np.random.choice(len(X), sample_size, replace=False)
            X = X.iloc[sample_idx]

        logger.info(f"Calculating SHAP values for {len(X)} samples...")

        self.shap_values = self.explainer.shap_values(X)

        # For binary classification, use positive class
        if isinstance(self.shap_values, list):
            self.shap_values = self.shap_values[1]

        logger.info("SHAP values calculated successfully")
        return self.shap_values

    def plot_summary(
        self,
        X: Optional[pd.DataFrame] = None,
        max_display: int = 20,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Plot SHAP summary plot.

        Args:
            X: Features. If None, uses X_train.
            max_display: Maximum number of features to display.
            save_path: Path to save the figure.
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call calculate_shap_values first.")

        if X is None:
            X = self.X_train

        # Ensure same number of samples
        if len(X) != len(self.shap_values):
            X = X.iloc[: len(self.shap_values)]

        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            self.shap_values,
            X,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
        )
        plt.title("SHAP Summary Plot", fontsize=14)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved SHAP summary plot to {save_path}")

        plt.close()

    def plot_feature_importance(
        self,
        max_display: int = 20,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Plot SHAP feature importance (bar plot).

        Args:
            max_display: Maximum number of features to display.
            save_path: Path to save the figure.
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call calculate_shap_values first.")

        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            self.shap_values,
            feature_names=self.feature_names,
            plot_type="bar",
            max_display=max_display,
            show=False,
        )
        plt.title("SHAP Feature Importance", fontsize=14)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved SHAP feature importance to {save_path}")

        plt.close()

    def plot_dependence(
        self,
        feature_name: str,
        interaction_feature: Optional[str] = None,
        X: Optional[pd.DataFrame] = None,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Plot SHAP dependence plot.

        Args:
            feature_name: Feature to plot.
            interaction_feature: Feature for interaction coloring.
            X: Features. If None, uses X_train.
            save_path: Path to save the figure.
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call calculate_shap_values first.")

        if X is None:
            X = self.X_train

        if len(X) != len(self.shap_values):
            X = X.iloc[: len(self.shap_values)]

        plt.figure(figsize=(10, 6))
        shap.dependence_plot(
            feature_name,
            self.shap_values,
            X,
            feature_names=self.feature_names,
            interaction_index=interaction_feature,
            show=False,
        )
        plt.title(f"SHAP Dependence Plot: {feature_name}", fontsize=14)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved SHAP dependence plot to {save_path}")

        plt.close()

    def explain_prediction(
        self,
        instance: pd.Series,
        save_path: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Explain a single prediction.

        Args:
            instance: Single instance to explain.
            save_path: Path to save the figure.

        Returns:
            Dictionary of feature contributions.
        """
        if self.explainer is None:
            raise ValueError("Explainer not created. Call create_explainer first.")

        # Reshape for prediction
        instance_df = instance.to_frame().T

        # Calculate SHAP values for instance
        instance_shap = self.explainer.shap_values(instance_df)
        if isinstance(instance_shap, list):
            instance_shap = instance_shap[1]

        # Create force plot
        if save_path:
            plt.figure(figsize=(16, 4))
            expected_value = (
                self.explainer.expected_value[1]
                if isinstance(self.explainer.expected_value, list)
                else self.explainer.expected_value
            )
            shap.force_plot(
                expected_value,
                instance_shap[0],
                instance,
                feature_names=self.feature_names,
                matplotlib=True,
                show=False,
            )
            plt.title("Individual Prediction Explanation", fontsize=14)
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved individual explanation to {save_path}")
            plt.close()

        # Return feature contributions
        contributions = dict(zip(self.feature_names, instance_shap[0]))
        return contributions

    def get_top_features(self, n: int = 10) -> pd.DataFrame:
        """
        Get top features by mean absolute SHAP value.

        Args:
            n: Number of top features.

        Returns:
            DataFrame with feature importance.
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call calculate_shap_values first.")

        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        feature_importance = pd.DataFrame(
            {"feature": self.feature_names, "importance": mean_abs_shap}
        ).sort_values("importance", ascending=False)

        return feature_importance.head(n)

    def save_shap_values(self, path: str) -> None:
        """
        Save SHAP values to file.

        Args:
            path: Path to save the values.
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call calculate_shap_values first.")

        shap_df = pd.DataFrame(self.shap_values, columns=self.feature_names)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        shap_df.to_csv(path, index=False)
        logger.info(f"Saved SHAP values to {path}")

    def generate_interpretation_report(
        self,
        X: pd.DataFrame,
        save_dir: str,
        sample_size: int = 1000,
    ) -> Dict[str, Any]:
        """
        Generate comprehensive interpretation report.

        Args:
            X: Features to interpret.
            save_dir: Directory to save figures.
            sample_size: Sample size for SHAP calculation.

        Returns:
            Dictionary with interpretation results.
        """
        logger.info("Generating interpretation report...")

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Calculate SHAP values
        self.calculate_shap_values(X, sample_size=sample_size)

        # Generate plots
        self.plot_summary(X, save_path=str(save_path / "shap_summary.png"))
        self.plot_feature_importance(save_path=str(save_path / "shap_importance.png"))

        # Get top features
        top_features = self.get_top_features(10)

        # Save SHAP values
        self.save_shap_values(str(save_path / "shap_values.csv"))

        # Generate dependence plots for top 5 features
        for feature in top_features["feature"].head(5):
            self.plot_dependence(
                feature, save_path=str(save_path / f"shap_dependence_{feature}.png")
            )

        report = {
            "top_features": top_features.to_dict("records"),
            "mean_abs_shap": dict(
                zip(self.feature_names, np.abs(self.shap_values).mean(axis=0))
            ),
        }

        logger.info("Interpretation report generated successfully")
        return report


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Uncomment to test with actual data
    # interpreter = ModelInterpreter(model, X_train, list(X_train.columns))
    # interpreter.create_explainer("tree")
    # interpreter.generate_interpretation_report(X_val, "reports/figures")
