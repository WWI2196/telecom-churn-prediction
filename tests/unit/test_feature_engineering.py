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

    def test_init(self):
        """Test initialization."""
        engineer = FeatureEngineer()
        assert engineer.scaling_method == "standard"
        
        engineer_minmax = FeatureEngineer(scaling_method="minmax")
        assert engineer_minmax.scaling_method == "minmax"

    def test_create_derived_features(self, sample_df):
        """Test derived feature creation."""
        engineer = FeatureEngineer()
        df = engineer.create_derived_features(sample_df)

        assert "avg_monthly_charges" in df.columns
        assert "tenure_group" in df.columns

    def test_scale_numerical_features(self, sample_df):
        """Test numerical feature scaling."""
        engineer = FeatureEngineer()
        numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
        df = engineer.scale_numerical_features(sample_df, numerical_cols)

        # Check that scaled values are within expected range
        for col in numerical_cols:
            if col in df.columns:
                assert df[col].std() <= 2.0  # StandardScaler makes std ~1
