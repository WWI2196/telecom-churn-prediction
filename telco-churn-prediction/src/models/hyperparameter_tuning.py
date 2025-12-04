"""
Hyperparameter Tuning Module
============================

Implements hyperparameter optimization using Optuna.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Any, Callable
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Suppress Optuna logs
optuna.logging.set_verbosity(optuna.logging.WARNING)


class HyperparameterOptimizer:
    """
    Hyperparameter optimization using Optuna with Bayesian optimization.
    
    Supports XGBoost, LightGBM, and CatBoost models.
    """

    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        n_trials: int = 50,
        cv_folds: int = 5,
        random_state: int = 42,
        scoring: str = "roc_auc",
    ):
        """
        Initialize the HyperparameterOptimizer.

        Args:
            X_train: Training features.
            y_train: Training target.
            n_trials: Number of Optuna trials.
            cv_folds: Number of cross-validation folds.
            random_state: Random seed for reproducibility.
            scoring: Scoring metric for optimization.
        """
        self.X_train = X_train
        self.y_train = y_train
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.scoring = scoring
        self.best_params: Dict[str, Dict] = {}
        self.best_scores: Dict[str, float] = {}
        self.studies: Dict[str, optuna.Study] = {}

    def _objective_xgboost(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function for XGBoost.

        Args:
            trial: Optuna trial object.

        Returns:
            Cross-validation score.
        """
        # Calculate scale_pos_weight
        scale_pos_weight = len(self.y_train[self.y_train == 0]) / len(
            self.y_train[self.y_train == 1]
        )

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0, 0.5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 1),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 1),
            "scale_pos_weight": scale_pos_weight,
            "random_state": self.random_state,
            "eval_metric": "auc",
            "use_label_encoder": False,
            "n_jobs": -1,
        }

        model = xgb.XGBClassifier(**params)

        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        scores = cross_val_score(
            model, self.X_train, self.y_train, cv=cv, scoring=self.scoring, n_jobs=-1
        )

        return scores.mean()

    def _objective_lightgbm(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function for LightGBM.

        Args:
            trial: Optuna trial object.

        Returns:
            Cross-validation score.
        """
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 300),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 1),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 1),
            "class_weight": "balanced",
            "random_state": self.random_state,
            "verbose": -1,
            "n_jobs": -1,
        }

        model = lgb.LGBMClassifier(**params)

        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        scores = cross_val_score(
            model, self.X_train, self.y_train, cv=cv, scoring=self.scoring, n_jobs=-1
        )

        return scores.mean()

    def _objective_catboost(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function for CatBoost.

        Args:
            trial: Optuna trial object.

        Returns:
            Cross-validation score.
        """
        params = {
            "iterations": trial.suggest_int("iterations", 50, 300),
            "depth": trial.suggest_int("depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10),
            "border_count": trial.suggest_int("border_count", 32, 255),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
            "random_strength": trial.suggest_float("random_strength", 0, 1),
            "auto_class_weights": "Balanced",
            "random_state": self.random_state,
            "verbose": False,
        }

        model = CatBoostClassifier(**params)

        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        scores = cross_val_score(
            model, self.X_train, self.y_train, cv=cv, scoring=self.scoring, n_jobs=-1
        )

        return scores.mean()

    def optimize(
        self,
        model_type: str,
        timeout: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run hyperparameter optimization for a specific model.

        Args:
            model_type: Type of model ('xgboost', 'lightgbm', or 'catboost').
            timeout: Maximum optimization time in seconds.

        Returns:
            Dictionary of best parameters.
        """
        logger.info(f"Starting hyperparameter optimization for {model_type}...")

        # Select objective function
        objectives = {
            "xgboost": self._objective_xgboost,
            "lightgbm": self._objective_lightgbm,
            "catboost": self._objective_catboost,
        }

        if model_type not in objectives:
            raise ValueError(f"Unknown model type: {model_type}")

        objective = objectives[model_type]

        # Create study
        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=self.random_state),
            study_name=f"{model_type}_optimization",
        )

        # Run optimization
        study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=timeout,
            show_progress_bar=True,
        )

        # Store results
        self.studies[model_type] = study
        self.best_params[model_type] = study.best_params
        self.best_scores[model_type] = study.best_value

        logger.info(f"Best {model_type} parameters: {study.best_params}")
        logger.info(f"Best {model_type} CV score: {study.best_value:.4f}")

        return study.best_params

    def optimize_all(
        self,
        timeout_per_model: Optional[int] = None,
    ) -> Dict[str, Dict]:
        """
        Optimize all model types.

        Args:
            timeout_per_model: Maximum time per model in seconds.

        Returns:
            Dictionary of best parameters for all models.
        """
        logger.info("Starting optimization for all models...")

        for model_type in ["xgboost", "lightgbm", "catboost"]:
            self.optimize(model_type, timeout=timeout_per_model)

        return self.best_params

    def get_optimized_model(
        self,
        model_type: str,
    ) -> Any:
        """
        Get a model instance with optimized parameters.

        Args:
            model_type: Type of model.

        Returns:
            Model instance with best parameters.
        """
        if model_type not in self.best_params:
            raise ValueError(f"No optimized parameters found for {model_type}")

        params = self.best_params[model_type].copy()

        if model_type == "xgboost":
            params["random_state"] = self.random_state
            params["eval_metric"] = "auc"
            params["use_label_encoder"] = False
            params["n_jobs"] = -1
            params["scale_pos_weight"] = len(self.y_train[self.y_train == 0]) / len(
                self.y_train[self.y_train == 1]
            )
            return xgb.XGBClassifier(**params)

        elif model_type == "lightgbm":
            params["random_state"] = self.random_state
            params["class_weight"] = "balanced"
            params["verbose"] = -1
            params["n_jobs"] = -1
            return lgb.LGBMClassifier(**params)

        elif model_type == "catboost":
            params["random_state"] = self.random_state
            params["auto_class_weights"] = "Balanced"
            params["verbose"] = False
            return CatBoostClassifier(**params)

        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def plot_optimization_history(
        self,
        model_type: str,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Plot optimization history.

        Args:
            model_type: Type of model.
            save_path: Path to save the plot.
        """
        import optuna.visualization as vis

        if model_type not in self.studies:
            raise ValueError(f"No study found for {model_type}")

        study = self.studies[model_type]

        # Optimization history
        fig = vis.plot_optimization_history(study)
        if save_path:
            fig.write_html(f"{save_path}/optuna_history_{model_type}.html")
            logger.info(f"Saved optimization history to {save_path}")

        return fig

    def plot_param_importances(
        self,
        model_type: str,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Plot parameter importances.

        Args:
            model_type: Type of model.
            save_path: Path to save the plot.
        """
        import optuna.visualization as vis

        if model_type not in self.studies:
            raise ValueError(f"No study found for {model_type}")

        study = self.studies[model_type]

        # Parameter importance
        fig = vis.plot_param_importances(study)
        if save_path:
            fig.write_html(f"{save_path}/optuna_importance_{model_type}.html")
            logger.info(f"Saved parameter importance to {save_path}")

        return fig

    def get_summary(self) -> pd.DataFrame:
        """
        Get summary of optimization results.

        Returns:
            DataFrame with optimization summary.
        """
        summary_data = []

        for model_type in self.best_params.keys():
            summary_data.append(
                {
                    "Model": model_type,
                    "Best CV Score": self.best_scores[model_type],
                    "N Trials": len(self.studies[model_type].trials),
                    "Best Params": str(self.best_params[model_type]),
                }
            )

        return pd.DataFrame(summary_data).sort_values("Best CV Score", ascending=False)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Uncomment to test with actual data
    # optimizer = HyperparameterOptimizer(X_train, y_train, n_trials=20)
    # optimizer.optimize_all()
    # print(optimizer.get_summary())
