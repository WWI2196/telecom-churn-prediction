"""
Baseline Models Module
======================

Implements baseline machine learning models for churn prediction.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, Any
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import joblib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class BaselineModels:
    """
    Train and evaluate baseline models for churn prediction.
    
    Includes Logistic Regression, Decision Tree, and Random Forest.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize BaselineModels.

        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict] = {}

    def train_logistic_regression(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        **kwargs,
    ) -> LogisticRegression:
        """
        Train Logistic Regression model.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            **kwargs: Additional parameters for LogisticRegression.

        Returns:
            Trained LogisticRegression model.
        """
        logger.info("Training Logistic Regression...")

        # Default parameters
        params = {
            "random_state": self.random_state,
            "max_iter": 1000,
            "class_weight": "balanced",
        }
        params.update(kwargs)

        # Train model
        model = LogisticRegression(**params)
        model.fit(X_train, y_train)

        # Evaluate on validation set
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        # Store results
        self.models["logistic_regression"] = model
        self.results["logistic_regression"] = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
        }

        logger.info(f"Logistic Regression - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        return model

    def train_decision_tree(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        **kwargs,
    ) -> DecisionTreeClassifier:
        """
        Train Decision Tree model.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            **kwargs: Additional parameters for DecisionTreeClassifier.

        Returns:
            Trained DecisionTreeClassifier model.
        """
        logger.info("Training Decision Tree...")

        # Default parameters (with pruning to prevent overfitting)
        params = {
            "random_state": self.random_state,
            "max_depth": 10,
            "min_samples_split": 20,
            "min_samples_leaf": 10,
            "class_weight": "balanced",
        }
        params.update(kwargs)

        # Train model
        model = DecisionTreeClassifier(**params)
        model.fit(X_train, y_train)

        # Evaluate on validation set
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        # Store results
        self.models["decision_tree"] = model
        self.results["decision_tree"] = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
            "feature_importance": dict(
                zip(X_train.columns, model.feature_importances_)
            ),
        }

        logger.info(f"Decision Tree - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        return model

    def train_random_forest(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        **kwargs,
    ) -> RandomForestClassifier:
        """
        Train Random Forest model.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            **kwargs: Additional parameters for RandomForestClassifier.

        Returns:
            Trained RandomForestClassifier model.
        """
        logger.info("Training Random Forest...")

        # Default parameters
        params = {
            "n_estimators": 100,
            "random_state": self.random_state,
            "max_depth": 10,
            "min_samples_split": 10,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "n_jobs": -1,
        }
        params.update(kwargs)

        # Train model
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        # Evaluate on validation set
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        # Store results
        self.models["random_forest"] = model
        self.results["random_forest"] = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
            "feature_importance": dict(
                zip(X_train.columns, model.feature_importances_)
            ),
        }

        logger.info(f"Random Forest - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        return model

    def train_all(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Dict[str, Any]:
        """
        Train all baseline models.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.

        Returns:
            Dictionary of trained models.
        """
        logger.info("Training all baseline models...")

        self.train_logistic_regression(X_train, y_train, X_val, y_val)
        self.train_decision_tree(X_train, y_train, X_val, y_val)
        self.train_random_forest(X_train, y_train, X_val, y_val)

        logger.info("All baseline models trained successfully")
        return self.models

    def _calculate_metrics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, float]:
        """
        Calculate classification metrics.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_pred_proba: Predicted probabilities.

        Returns:
            Dictionary of metrics.
        """
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
        }

    def compare_models(self) -> pd.DataFrame:
        """
        Compare performance of all trained models.

        Returns:
            DataFrame with model comparison.
        """
        comparison_data = []

        for model_name, result in self.results.items():
            metrics = result["metrics"]
            comparison_data.append(
                {
                    "Model": model_name,
                    "Accuracy": metrics["accuracy"],
                    "Precision": metrics["precision"],
                    "Recall": metrics["recall"],
                    "F1": metrics["f1"],
                    "ROC-AUC": metrics["roc_auc"],
                }
            )

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values("ROC-AUC", ascending=False)

        logger.info("\nBaseline Models Comparison:")
        logger.info(comparison_df.to_string(index=False))

        return comparison_df

    def get_best_model(self, metric: str = "roc_auc") -> Tuple[str, Any]:
        """
        Get the best performing model.

        Args:
            metric: Metric to use for comparison.

        Returns:
            Tuple of (model_name, model).
        """
        best_name = max(
            self.results.keys(),
            key=lambda x: self.results[x]["metrics"][metric],
        )
        best_model = self.models[best_name]
        best_score = self.results[best_name]["metrics"][metric]

        logger.info(f"Best baseline model: {best_name} with {metric}={best_score:.4f}")
        return best_name, best_model

    def save_models(self, save_dir: str) -> None:
        """
        Save all trained models.

        Args:
            save_dir: Directory to save models.
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        for model_name, model in self.models.items():
            model_path = save_path / f"{model_name}.pkl"
            joblib.dump(model, model_path)
            logger.info(f"Saved {model_name} to {model_path}")

    def load_model(self, model_path: str) -> Any:
        """
        Load a saved model.

        Args:
            model_path: Path to the saved model.

        Returns:
            Loaded model.
        """
        model = joblib.load(model_path)
        logger.info(f"Loaded model from {model_path}")
        return model


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Uncomment to test with actual data
    # baseline = BaselineModels()
    # baseline.train_all(X_train, y_train, X_val, y_val)
    # comparison = baseline.compare_models()
