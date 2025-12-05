"""
Unit Tests for Models
=====================
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.data_splitter import DataSplitter
from src.models.model_evaluation import ModelEvaluator


class TestDataSplitter:
    """Test suite for DataSplitter class."""

    @pytest.fixture
    def config(self):
        """Sample configuration."""
        return {
            "model": {
                "test_size": 0.2,
                "val_size": 0.2,
                "random_state": 42,
            }
        }

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)
        n_samples = 100

        X = pd.DataFrame({
            "feature1": np.random.randn(n_samples),
            "feature2": np.random.randn(n_samples),
            "feature3": np.random.randn(n_samples),
        })
        y = pd.Series(np.random.randint(0, 2, n_samples))

        return X, y

    def test_stratified_split(self, config, sample_data):
        """Test stratified split."""
        X, y = sample_data
        splitter = DataSplitter(config)
        splits = splitter.stratified_split(X, y)

        assert "X_train" in splits
        assert "X_val" in splits
        assert "X_test" in splits
        assert "y_train" in splits
        assert "y_val" in splits
        assert "y_test" in splits

        # Check sizes
        total = len(X)
        assert len(splits["X_train"]) + len(splits["X_val"]) + len(splits["X_test"]) == total

    def test_simple_split(self, config, sample_data):
        """Test simple split."""
        X, y = sample_data
        splitter = DataSplitter(config)
        splits = splitter.simple_split(X, y)

        assert "X_train" in splits
        assert "X_test" in splits


class TestModelEvaluator:
    """Test suite for ModelEvaluator class."""

    @pytest.fixture
    def sample_predictions(self):
        """Create sample predictions for testing."""
        np.random.seed(42)
        n_samples = 100

        y_true = np.random.randint(0, 2, n_samples)
        y_pred = np.random.randint(0, 2, n_samples)
        y_pred_proba = np.random.rand(n_samples)

        return y_true, y_pred, y_pred_proba

    def test_calculate_metrics(self, sample_predictions):
        """Test metrics calculation."""
        y_true, y_pred, y_pred_proba = sample_predictions
        evaluator = ModelEvaluator()
        metrics = evaluator.calculate_metrics(y_true, y_pred, y_pred_proba)

        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        assert "roc_auc" in metrics

        # Check value ranges
        for metric, value in metrics.items():
            assert 0 <= value <= 1
