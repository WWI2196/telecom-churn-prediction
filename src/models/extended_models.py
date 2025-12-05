"""
Extended Models Module
======================

Implements additional machine learning models for churn prediction:
- Support Vector Machine (SVM)
- Multi-Layer Perceptron (MLP/Neural Network)
- Stacking Ensemble
- Survival Analysis (Cox Proportional Hazards)
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, Any, List
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)
import logging
import warnings

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class SVMModel:
    """
    Support Vector Machine classifier for churn prediction.

    SVM works well when:
    - Data dimensionality is high
    - Clear margin exists between churn / non-churn classes
    - Dataset size is moderate (can be slow on large datasets)
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize SVM model.

        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.pipeline = None
        self.results = {}

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        **kwargs,
    ) -> Pipeline:
        """
        Train SVM model with RBF kernel.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            **kwargs: Additional parameters for SVC.

        Returns:
            Trained SVM pipeline.
        """
        logger.info("Training Support Vector Machine...")

        # Default parameters - RBF kernel with probability estimates
        params = {
            "kernel": "rbf",
            "C": 1.0,
            "gamma": "scale",
            "probability": True,  # Enable probability estimates
            "class_weight": "balanced",
            "random_state": self.random_state,
            "cache_size": 1000,
        }
        params.update(kwargs)

        # Create pipeline with scaling (SVM requires scaled features)
        self.pipeline = Pipeline([("scaler", StandardScaler()), ("svm", SVC(**params))])

        # Train model
        self.pipeline.fit(X_train, y_train)
        self.model = self.pipeline.named_steps["svm"]

        # Evaluate on validation set
        y_pred = self.pipeline.predict(X_val)
        y_pred_proba = self.pipeline.predict_proba(X_val)[:, 1]

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        # Store results
        self.results = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
            "support_vectors": self.model.n_support_,
        }

        logger.info(f"SVM - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        logger.info(f"Support vectors per class: {self.model.n_support_}")
        return self.pipeline

    def _calculate_metrics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, float]:
        """Calculate classification metrics."""
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
            "pr_auc": average_precision_score(y_true, y_pred_proba),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn labels."""
        return self.pipeline.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn probabilities."""
        return self.pipeline.predict_proba(X)


class MLPModel:
    """
    Multi-Layer Perceptron (Neural Network) for churn prediction.

    MLP works well when:
    - Dataset is large (50,000+ samples)
    - Complex non-linear patterns exist
    - Automatic feature interaction learning is needed
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize MLP model.

        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.model = None
        self.pipeline = None
        self.results = {}

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        hidden_layers: Tuple[int, ...] = (128, 64, 32),
        **kwargs,
    ) -> Pipeline:
        """
        Train MLP model.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            hidden_layers: Tuple defining hidden layer sizes.
            **kwargs: Additional parameters for MLPClassifier.

        Returns:
            Trained MLP pipeline.
        """
        logger.info("Training Multi-Layer Perceptron (Neural Network)...")
        logger.info(f"Architecture: {X_train.shape[1]} -> {hidden_layers} -> 1")

        # Default parameters
        params = {
            "hidden_layer_sizes": hidden_layers,
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.0001,  # L2 regularization
            "batch_size": 32,
            "learning_rate": "adaptive",
            "learning_rate_init": 0.001,
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 20,
            "random_state": self.random_state,
            "verbose": False,
        }
        params.update(kwargs)

        # Create pipeline with scaling (Neural networks require scaled features)
        self.pipeline = Pipeline([("scaler", StandardScaler()), ("mlp", MLPClassifier(**params))])

        # Train model
        self.pipeline.fit(X_train, y_train)
        self.model = self.pipeline.named_steps["mlp"]

        # Evaluate on validation set
        y_pred = self.pipeline.predict(X_val)
        y_pred_proba = self.pipeline.predict_proba(X_val)[:, 1]

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        # Store results
        self.results = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
            "n_iter": self.model.n_iter_,
            "loss_curve": self.model.loss_curve_ if hasattr(self.model, "loss_curve_") else None,
        }

        logger.info(f"MLP - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        logger.info(f"Training converged in {self.model.n_iter_} iterations")
        return self.pipeline

    def _calculate_metrics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, float]:
        """Calculate classification metrics."""
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
            "pr_auc": average_precision_score(y_true, y_pred_proba),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn labels."""
        return self.pipeline.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn probabilities."""
        return self.pipeline.predict_proba(X)


class StackingEnsemble:
    """
    Stacking Ensemble combining multiple models.

    Stacking combines predictions from multiple base models using a meta-learner.
    This often yields better generalization than any single model.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize Stacking Ensemble.

        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.model = None
        self.pipeline = None
        self.results = {}
        self.base_models = []

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        base_estimators: Optional[List[Tuple[str, Any]]] = None,
        **kwargs,
    ) -> Pipeline:
        """
        Train Stacking Ensemble.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            base_estimators: List of (name, estimator) tuples for base models.
            **kwargs: Additional parameters for StackingClassifier.

        Returns:
            Trained Stacking pipeline.
        """
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.tree import DecisionTreeClassifier

        logger.info("Training Stacking Ensemble...")

        # Default base estimators if not provided
        if base_estimators is None:
            base_estimators = [
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=8,
                        random_state=self.random_state,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
                (
                    "gb",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        max_depth=5,
                        random_state=self.random_state,
                        learning_rate=0.1,
                    ),
                ),
                (
                    "dt",
                    DecisionTreeClassifier(
                        max_depth=10, random_state=self.random_state, class_weight="balanced"
                    ),
                ),
                (
                    "svm",
                    Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "svc",
                                SVC(
                                    probability=True,
                                    kernel="rbf",
                                    random_state=self.random_state,
                                    class_weight="balanced",
                                ),
                            ),
                        ]
                    ),
                ),
            ]

        self.base_models = base_estimators
        logger.info(f"Base models: {[name for name, _ in base_estimators]}")

        # Meta-learner (final estimator)
        meta_learner = LogisticRegression(
            random_state=self.random_state, max_iter=1000, class_weight="balanced"
        )

        # Create stacking classifier
        self.model = StackingClassifier(
            estimators=base_estimators,
            final_estimator=meta_learner,
            cv=5,
            stack_method="predict_proba",
            passthrough=False,
            n_jobs=-1,
        )

        # Train model
        logger.info("Training base models and meta-learner (this may take a while)...")
        self.model.fit(X_train, y_train)

        # Evaluate on validation set
        y_pred = self.model.predict(X_val)
        y_pred_proba = self.model.predict_proba(X_val)[:, 1]

        # Calculate metrics
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        # Store results
        self.results = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
            "base_models": [name for name, _ in base_estimators],
        }

        logger.info(f"Stacking Ensemble - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        return self.model

    def _calculate_metrics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, float]:
        """Calculate classification metrics."""
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
            "pr_auc": average_precision_score(y_true, y_pred_proba),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn labels."""
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn probabilities."""
        return self.model.predict_proba(X)


class VotingEnsemble:
    """
    Voting Ensemble combining multiple models via soft voting.

    Simpler than stacking but still effective for combining model predictions.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize Voting Ensemble.

        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.model = None
        self.results = {}

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        estimators: Optional[List[Tuple[str, Any]]] = None,
        **kwargs,
    ) -> VotingClassifier:
        """
        Train Voting Ensemble.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            estimators: List of (name, estimator) tuples.
            **kwargs: Additional parameters.

        Returns:
            Trained VotingClassifier.
        """
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

        logger.info("Training Voting Ensemble...")

        if estimators is None:
            estimators = [
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=10,
                        random_state=self.random_state,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
                (
                    "gb",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        max_depth=5,
                        random_state=self.random_state,
                        learning_rate=0.1,
                    ),
                ),
                (
                    "lr",
                    Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "lr",
                                LogisticRegression(random_state=self.random_state, max_iter=1000),
                            ),
                        ]
                    ),
                ),
            ]

        logger.info(f"Ensemble members: {[name for name, _ in estimators]}")

        self.model = VotingClassifier(
            estimators=estimators,
            voting="soft",  # Use probability averaging
            n_jobs=-1,
        )

        # Train model
        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_val)
        y_pred_proba = self.model.predict_proba(X_val)[:, 1]

        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)

        self.results = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
        }

        logger.info(f"Voting Ensemble - AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f}")
        return self.model

    def _calculate_metrics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, float]:
        """Calculate classification metrics."""
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
            "pr_auc": average_precision_score(y_true, y_pred_proba),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn labels."""
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn probabilities."""
        return self.model.predict_proba(X)


class SurvivalChurnModel:
    """
    Survival Analysis model for time-to-churn prediction.

    Uses Cox Proportional Hazards model to model:
    - Probability of churn over time
    - Hazard ratios for risk factors
    - Expected customer lifetime

    This approach is more realistic when you have tenure/time data
    and want to predict WHEN churn is likely, not just IF.

    Requires: lifelines library
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize Survival model.

        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.model = None
        self.results = {}
        self.feature_names = None

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        duration_col: str = "tenure",
        **kwargs,
    ) -> Any:
        """
        Train Cox Proportional Hazards model.

        Args:
            X_train: Training features (must include duration column).
            y_train: Training target (churn event: 1=churned, 0=censored).
            X_val: Validation features.
            y_val: Validation target.
            duration_col: Column name for time/duration (e.g., 'tenure').
            **kwargs: Additional parameters for CoxPHFitter.

        Returns:
            Trained CoxPHFitter model.
        """
        try:
            from lifelines import CoxPHFitter
            from lifelines.utils import concordance_index
        except ImportError:
            logger.error("lifelines not installed. Run: pip install lifelines")
            raise ImportError("Please install lifelines: pip install lifelines")

        logger.info("Training Survival Analysis (Cox Proportional Hazards)...")

        # Prepare data for survival analysis
        # Need duration (time) and event (churn) columns
        train_df = X_train.copy()
        train_df["event"] = y_train.values

        # Ensure duration column exists
        if duration_col not in train_df.columns:
            logger.warning(f"{duration_col} not in features, using index as proxy duration")
            train_df[duration_col] = np.arange(1, len(train_df) + 1)

        # Store feature names (excluding duration and event)
        self.feature_names = [c for c in train_df.columns if c not in [duration_col, "event"]]

        # Fit Cox model
        self.model = CoxPHFitter(
            penalizer=0.1,  # L2 regularization
            l1_ratio=0.0,
        )

        try:
            self.model.fit(
                train_df,
                duration_col=duration_col,
                event_col="event",
                show_progress=False,
            )
        except Exception as e:
            logger.warning(f"Cox model fitting failed: {e}. Trying with subset of features...")
            # Try with fewer features if convergence issues
            numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
            subset_cols = [c for c in numeric_cols if c not in ["event"]][:20]  # Top 20 features
            subset_cols.extend([duration_col, "event"])
            train_subset = train_df[subset_cols]
            self.model.fit(
                train_subset,
                duration_col=duration_col,
                event_col="event",
                show_progress=False,
            )
            self.feature_names = [c for c in subset_cols if c not in [duration_col, "event"]]

        # Prepare validation data
        val_df = X_val.copy()
        val_df["event"] = y_val.values
        if duration_col not in val_df.columns:
            val_df[duration_col] = np.arange(1, len(val_df) + 1)

        # Calculate concordance index (survival metric)
        c_index = concordance_index(
            val_df[duration_col],
            -self.model.predict_partial_hazard(
                val_df
            ),  # Negative because higher hazard = earlier event
            val_df["event"],
        )

        # Get risk scores for classification-like evaluation
        risk_scores = self.model.predict_partial_hazard(val_df).values.ravel()

        # Normalize risk scores to 0-1 for AUC calculation
        risk_proba = (risk_scores - risk_scores.min()) / (
            risk_scores.max() - risk_scores.min() + 1e-10
        )

        # Calculate classification metrics using median risk as threshold
        threshold = np.median(risk_proba)
        y_pred = (risk_proba > threshold).astype(int)

        metrics = {
            "concordance_index": c_index,
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1": f1_score(y_val, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_val, risk_proba),
        }

        # Get hazard ratios (interpretability)
        hazard_ratios = np.exp(self.model.params_)

        self.results = {
            "metrics": metrics,
            "predictions": y_pred,
            "probabilities": risk_proba,
            "risk_scores": risk_scores,
            "hazard_ratios": hazard_ratios.to_dict(),
            "summary": self.model.summary,
        }

        logger.info(f"Survival Model - C-Index: {c_index:.4f}, AUC: {metrics['roc_auc']:.4f}")

        # Log top risk factors
        logger.info("\nTop 5 Churn Risk Factors (Hazard Ratios > 1 = higher risk):")
        top_hr = hazard_ratios.sort_values(ascending=False).head(5)
        for feature, hr in top_hr.items():
            logger.info(f"  {feature}: HR={hr:.3f}")

        return self.model

    def predict_survival_function(
        self, X: pd.DataFrame, times: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Predict survival probability over time.

        Args:
            X: Features for prediction.
            times: Time points to predict survival probability.

        Returns:
            DataFrame with survival probabilities at each time point.
        """
        if times is None:
            times = [1, 3, 6, 12, 24, 36, 48, 60]  # Months

        survival_funcs = self.model.predict_survival_function(X, times=times)
        return survival_funcs

    def predict_median_survival(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict median survival time (expected customer lifetime).

        Args:
            X: Features for prediction.

        Returns:
            Array of median survival times.
        """
        return self.model.predict_median(X).values

    def predict_hazard(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict partial hazard (risk score).

        Args:
            X: Features for prediction.

        Returns:
            Array of hazard/risk scores.
        """
        return self.model.predict_partial_hazard(X).values.ravel()

    def predict_proba(self, X: pd.DataFrame, time_horizon: int = 12) -> np.ndarray:
        """
        Predict probability of churn within time horizon.

        Args:
            X: Features for prediction.
            time_horizon: Time horizon for prediction (e.g., 12 months).

        Returns:
            Array of churn probabilities.
        """
        survival_probs = self.model.predict_survival_function(X, times=[time_horizon])
        churn_probs = 1 - survival_probs.values.ravel()
        return np.column_stack([1 - churn_probs, churn_probs])

    def predict(
        self, X: pd.DataFrame, threshold: float = 0.5, time_horizon: int = 12
    ) -> np.ndarray:
        """
        Predict churn labels based on survival probability.

        Args:
            X: Features for prediction.
            threshold: Probability threshold for classification.
            time_horizon: Time horizon for prediction.

        Returns:
            Array of predicted labels.
        """
        churn_probs = self.predict_proba(X, time_horizon)[:, 1]
        return (churn_probs > threshold).astype(int)


class ExtendedModels:
    """
    Container class for all extended models.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize ExtendedModels.

        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict] = {}

    def train_all(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        include_survival: bool = True,
        include_stacking: bool = True,
    ) -> Dict[str, Any]:
        """
        Train all extended models.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features.
            y_val: Validation target.
            include_survival: Whether to include survival analysis.
            include_stacking: Whether to include stacking ensemble.

        Returns:
            Dictionary of trained models.
        """
        logger.info("Training Extended Models...")

        # SVM
        svm_model = SVMModel(random_state=self.random_state)
        svm_model.train(X_train, y_train, X_val, y_val)
        self.models["svm"] = svm_model.pipeline
        self.results["svm"] = svm_model.results

        # MLP
        mlp_model = MLPModel(random_state=self.random_state)
        mlp_model.train(X_train, y_train, X_val, y_val)
        self.models["mlp"] = mlp_model.pipeline
        self.results["mlp"] = mlp_model.results

        # Voting Ensemble
        voting = VotingEnsemble(random_state=self.random_state)
        voting.train(X_train, y_train, X_val, y_val)
        self.models["voting_ensemble"] = voting.model
        self.results["voting_ensemble"] = voting.results

        # Stacking Ensemble (optional - slower)
        if include_stacking:
            stacking = StackingEnsemble(random_state=self.random_state)
            stacking.train(X_train, y_train, X_val, y_val)
            self.models["stacking_ensemble"] = stacking.model
            self.results["stacking_ensemble"] = stacking.results

        # Survival Analysis (optional)
        if include_survival and "tenure" in X_train.columns:
            try:
                survival = SurvivalChurnModel(random_state=self.random_state)
                survival.train(X_train, y_train, X_val, y_val, duration_col="tenure")
                self.models["survival_cox"] = survival.model
                self.results["survival_cox"] = survival.results
            except Exception as e:
                logger.warning(f"Survival model training failed: {e}")

        logger.info("Extended models training complete")
        return self.models

    def compare_models(self) -> pd.DataFrame:
        """
        Compare performance of all extended models.

        Returns:
            DataFrame with model comparison.
        """
        comparison_data = []

        for model_name, result in self.results.items():
            metrics = result["metrics"]
            comparison_data.append(
                {
                    "Model": model_name,
                    "Accuracy": metrics.get("accuracy", 0),
                    "Precision": metrics.get("precision", 0),
                    "Recall": metrics.get("recall", 0),
                    "F1": metrics.get("f1", 0),
                    "ROC-AUC": metrics.get("roc_auc", 0),
                    "PR-AUC": metrics.get("pr_auc", 0),
                }
            )

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values("ROC-AUC", ascending=False)

        logger.info("\nExtended Models Comparison:")
        logger.info(comparison_df.to_string(index=False))

        return comparison_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Example usage
    logger.info("Extended Models module loaded successfully")
    logger.info("Available models: SVM, MLP, Stacking Ensemble, Voting Ensemble, Survival Analysis")
