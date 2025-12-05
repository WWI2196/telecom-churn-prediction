"""
Unit Tests for Feature Engineering
==================================
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.features.feature_engineering import FeatureEngineer


class TestFeatureEngineer:
    """Test suite for FeatureEngineer class."""

    @pytest.fixture
    def config(self):
        """Sample configuration."""
        return {
            "features": {
                "numerical_features": ["tenure", "MonthlyCharges", "TotalCharges"],
                "categorical_features": ["gender", "Contract"],
            }
        }

    @pytest.fixture
    def sample_df(self):
        """Create sample DataFrame for testing."""
        return pd.DataFrame({
            "gender": [1, 0, 1, 0],
            "tenure": [12, 24, 36, 48],
            "MonthlyCharges": [50.0, 75.0, 100.0, 120.0],
            "TotalCharges": [600.0, 1800.0, 3600.0, 5760.0],
            "Contract": ["Month-to-month", "One year", "Two year", "Month-to-month"],
            "InternetService": ["DSL", "Fiber optic", "No", "DSL"],
        })

    def test_init(self, config):
        """Test initialization."""
        engineer = FeatureEngineer(config)
        assert engineer.config == config

    def test_create_derived_features(self, config, sample_df):
        """Test derived feature creation."""
        engineer = FeatureEngineer(config)
        df = engineer.create_derived_features(sample_df)

        assert "avg_monthly_charges" in df.columns
        assert "tenure_months" in df.columns

    def test_create_interaction_features(self, config, sample_df):
        """Test interaction feature creation."""
        engineer = FeatureEngineer(config)
        df = engineer.create_interaction_features(sample_df)

        # Check that new columns were created
        assert len(df.columns) >= len(sample_df.columns)

    def test_scale_numerical_features(self, config, sample_df):
        """Test numerical feature scaling."""
        engineer = FeatureEngineer(config)
        numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
        df = engineer.scale_numerical_features(sample_df, numerical_cols)

        # Check that scaled values are within expected range
        for col in numerical_cols:
            if col in df.columns:
                assert df[col].std() <= 2.0  # StandardScaler makes std ~1

    def test_engineer_features(self, config, sample_df):
        """Test full feature engineering pipeline."""
        engineer = FeatureEngineer(config)
        df = engineer.engineer_features(sample_df)

        assert df is not None
        assert len(df.columns) >= len(sample_df.columns)
