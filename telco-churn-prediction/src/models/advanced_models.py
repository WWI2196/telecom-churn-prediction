"""
Advanced Models Module
======================

Implements advanced gradient boosting models for churn prediction.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, Any, List
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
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


class AdvancedModels:
    """
    Train and evaluate advanced gradient boosting models.
    
    Includes XGBoost, LightGBM, and CatBoost implementations.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize AdvancedModels.

        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict] = {}

    def train_xgboost(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        early_stopping_rounds: int = 50,
        **kwargs,
    ) -> xgb.XGBClassifier:
        """
        Train XGBoost model.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            early_stopping_rounds: Early stopping patience.
            **kwargs: Additional parameters for XGBClassifier.

        Returns:
            Trained XGBClassifier model.
        """
        logger.info("Training XGBoost...")

        # Calculate scale_pos_weight for class imbalance
        scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

        # Default parameters
        params = {
            "random_state": self.random_state,
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "auc",
            "use_label_encoder": False,
            "n_jobs": -1,
        }
        params.update(kwargs)

        # Train model
        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        # Evaluate on validation set
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        # Store results
        self.models["xgboost"] = model
        self.results["xgboost"] = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
            "feature_importance": dict(
                zip(X_train.columns, model.feature_importances_)
            ),
        }

        logger.info(f"XGBoost - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        return model

    def train_lightgbm(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        **kwargs,
    ) -> lgb.LGBMClassifier:
        """
        Train LightGBM model.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            **kwargs: Additional parameters for LGBMClassifier.

        Returns:
            Trained LGBMClassifier model.
        """
        logger.info("Training LightGBM...")

        # Default parameters
        params = {
            "random_state": self.random_state,
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "class_weight": "balanced",
            "verbose": -1,
            "n_jobs": -1,
        }
        params.update(kwargs)

        # Train model
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
        )

        # Evaluate on validation set
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        # Store results
        self.models["lightgbm"] = model
        self.results["lightgbm"] = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
            "feature_importance": dict(
                zip(X_train.columns, model.feature_importances_)
            ),
        }

        logger.info(f"LightGBM - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        return model

    def train_catboost(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        cat_features: Optional[List[str]] = None,
        **kwargs,
    ) -> CatBoostClassifier:
        """
        Train CatBoost model.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            cat_features: List of categorical feature names.
            **kwargs: Additional parameters for CatBoostClassifier.

        Returns:
            Trained CatBoostClassifier model.
        """
        logger.info("Training CatBoost...")

        # Default parameters
        params = {
            "random_state": self.random_state,
            "iterations": 100,
            "depth": 6,
            "learning_rate": 0.1,
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "auto_class_weights": "Balanced",
            "verbose": False,
        }
        params.update(kwargs)

        # Train model
        model = CatBoostClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            cat_features=cat_features,
            early_stopping_rounds=50,
        )

        # Evaluate on validation set
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        # Store results
        self.models["catboost"] = model
        self.results["catboost"] = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
            "feature_importance": dict(
                zip(X_train.columns, model.feature_importances_)
            ),
        }

        logger.info(f"CatBoost - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        return model

    def train_all(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        cat_features: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Train all advanced models.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            cat_features: List of categorical feature names for CatBoost.

        Returns:
            Dictionary of trained models.
        """
        logger.info("Training all advanced models...")

        self.train_xgboost(X_train, y_train, X_val, y_val)
        self.train_lightgbm(X_train, y_train, X_val, y_val)
        self.train_catboost(X_train, y_train, X_val, y_val, cat_features)

        logger.info("All advanced models trained successfully")
        return self.models

    def create_ensemble(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Create weighted ensemble of all models.

        Args:
            X_val: Validation features.
            y_val: Validation target.
            weights: Dictionary of model weights. If None, equal weights are used.

        Returns:
            Dictionary with ensemble predictions and metrics.
        """
        logger.info("Creating ensemble model...")

        if not self.models:
            raise ValueError("No models trained. Train models first.")

        # Default equal weights
        if weights is None:
            weights = {name: 1.0 / len(self.models) for name in self.models.keys()}

        # Normalize weights
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}

        # Get weighted predictions
        ensemble_proba = np.zeros(len(X_val))
        for model_name, model in self.models.items():
            proba = model.predict_proba(X_val)[:, 1]
            ensemble_proba += weights.get(model_name, 0) * proba

        ensemble_pred = (ensemble_proba > 0.5).astype(int)

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, ensemble_pred, ensemble_proba)

        self.results["ensemble"] = {
            "metrics": metrics,
            "predictions": ensemble_pred,
            "probabilities": ensemble_proba,
            "weights": weights,
            "classification_report": classification_report(y_val, ensemble_pred),
            "confusion_matrix": confusion_matrix(y_val, ensemble_pred),
        }

        logger.info(f"Ensemble - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        return self.results["ensemble"]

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

        logger.info("\nAdvanced Models Comparison:")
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
        # Exclude ensemble for individual model comparison
        individual_results = {
            k: v for k, v in self.results.items() if k != "ensemble"
        }

        best_name = max(
            individual_results.keys(),
            key=lambda x: individual_results[x]["metrics"][metric],
        )
        best_model = self.models[best_name]
        best_score = self.results[best_name]["metrics"][metric]

        logger.info(f"Best model: {best_name} with {metric}={best_score:.4f}")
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
            if model_name == "catboost":
                model_path = save_path / f"{model_name}.cbm"
                model.save_model(str(model_path))
            else:
                model_path = save_path / f"{model_name}.pkl"
                joblib.dump(model, model_path)
            logger.info(f"Saved {model_name} to {model_path}")

    def load_model(self, model_path: str, model_type: str = "auto") -> Any:
        """
        Load a saved model.

        Args:
            model_path: Path to the saved model.
            model_type: Type of model ('xgboost', 'lightgbm', 'catboost', or 'auto').

        Returns:
            Loaded model.
        """
        path = Path(model_path)

        if model_type == "auto":
            if path.suffix == ".cbm":
                model_type = "catboost"
            else:
                model_type = "other"

        if model_type == "catboost":
            model = CatBoostClassifier()
            model.load_model(str(path))
        else:
            model = joblib.load(model_path)

        logger.info(f"Loaded model from {model_path}")
        return model


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Uncomment to test with actual data
    # advanced = AdvancedModels()
    # advanced.train_all(X_train, y_train, X_val, y_val)
    # comparison = advanced.compare_models()
