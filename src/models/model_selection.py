"""
Model Selection Module
======================

Select and save the best performing model.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple
import joblib
import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class ModelSelector:
    """
    Select the best model based on comprehensive evaluation.
    
    Provides methods to compare models and select the champion.
    """

    def __init__(self):
        """Initialize ModelSelector."""
        self.model_results: Dict[str, Dict] = {}
        self.best_model: Optional[Any] = None
        self.best_model_name: Optional[str] = None
        self.best_score: float = 0.0

    def add_model_results(
        self,
        model_name: str,
        model: Any,
        results: Dict[str, Any],
    ) -> None:
        """
        Add model results for comparison.

        Args:
            model_name: Name of the model.
            model: Trained model object.
            results: Dictionary of evaluation results.
        """
        self.model_results[model_name] = {
            "model": model,
            "results": results,
        }
        logger.info(f"Added results for {model_name}")

    def select_best_model(
        self,
        metric: str = "roc_auc",
    ) -> Tuple[str, Any, float]:
        """
        Select the best model based on a metric.

        Args:
            metric: Metric to use for selection.

        Returns:
            Tuple of (model_name, model, best_score).
        """
        if not self.model_results:
            raise ValueError("No models added. Use add_model_results first.")

        scores = {}
        for name, data in self.model_results.items():
            results = data["results"]
            # Handle different result structures
            if "metrics" in results:
                score = results["metrics"].get(metric, 0)
            else:
                score = results.get(metric, 0)
            scores[name] = score

        self.best_model_name = max(scores, key=scores.get)
        self.best_model = self.model_results[self.best_model_name]["model"]
        self.best_score = scores[self.best_model_name]

        logger.info(f"Best model: {self.best_model_name}")
        logger.info(f"Best {metric}: {self.best_score:.4f}")

        return self.best_model_name, self.best_model, self.best_score

    def create_comparison_table(self) -> pd.DataFrame:
        """
        Create a comparison table of all models.

        Returns:
            DataFrame with model comparison.
        """
        comparison_data = []

        for model_name, data in self.model_results.items():
            results = data["results"]
            metrics = results.get("metrics", results)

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

        return comparison_df

    def save_best_model(
        self,
        save_dir: str,
        include_metadata: bool = True,
    ) -> str:
        """
        Save the best model to disk.

        Args:
            save_dir: Directory to save the model.
            include_metadata: Whether to save metadata.

        Returns:
            Path to the saved model.
        """
        if self.best_model is None:
            raise ValueError("No best model selected. Call select_best_model first.")

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Determine model type and save accordingly
        model_type = type(self.best_model).__name__
        
        if "CatBoost" in model_type:
            model_file = save_path / "best_model.cbm"
            self.best_model.save_model(str(model_file))
        else:
            model_file = save_path / "best_model.pkl"
            joblib.dump(self.best_model, model_file)

        logger.info(f"Saved best model to {model_file}")

        # Save metadata
        if include_metadata:
            metadata = {
                "model_name": self.best_model_name,
                "model_type": model_type,
                "best_score": self.best_score,
                "timestamp": datetime.now().isoformat(),
            }

            # Add model results
            results = self.model_results[self.best_model_name]["results"]
            if "metrics" in results:
                metadata["metrics"] = results["metrics"]
            else:
                metadata["metrics"] = {
                    k: v for k, v in results.items()
                    if isinstance(v, (int, float))
                }

            metadata_file = save_path / "best_model_metadata.json"
            with open(metadata_file, "w") as f:
                json.dump(metadata, f, indent=2, default=str)

            logger.info(f"Saved model metadata to {metadata_file}")

        return str(model_file)

    def save_comparison_report(
        self,
        save_path: str,
    ) -> None:
        """
        Save the comparison report.

        Args:
            save_path: Path to save the report.
        """
        comparison_df = self.create_comparison_table()
        comparison_df.to_csv(save_path, index=False)
        logger.info(f"Saved comparison report to {save_path}")

    def load_best_model(
        self,
        model_path: str,
        model_type: str = "auto",
    ) -> Any:
        """
        Load a saved model.

        Args:
            model_path: Path to the model file.
            model_type: Type of model ('catboost' or 'auto').

        Returns:
            Loaded model.
        """
        path = Path(model_path)

        if model_type == "auto":
            model_type = "catboost" if path.suffix == ".cbm" else "sklearn"

        if model_type == "catboost":
            from catboost import CatBoostClassifier
            model = CatBoostClassifier()
            model.load_model(str(path))
        else:
            model = joblib.load(path)

        logger.info(f"Loaded model from {model_path}")
        return model

    def get_model_summary(self) -> Dict[str, Any]:
        """
        Get summary of all models.

        Returns:
            Dictionary with model summary.
        """
        summary = {
            "total_models": len(self.model_results),
            "models": list(self.model_results.keys()),
            "best_model": self.best_model_name,
            "best_score": self.best_score,
            "comparison": self.create_comparison_table().to_dict("records"),
        }
        return summary


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Uncomment to test
    # selector = ModelSelector()
    # selector.add_model_results("XGBoost", xgb_model, xgb_results)
    # selector.add_model_results("LightGBM", lgb_model, lgb_results)
    # selector.select_best_model()
    # selector.save_best_model("models/best_model")
