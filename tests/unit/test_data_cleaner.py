"""
Unit Tests for Data Cleaner
===========================
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.data_cleaner import DataCleaner


class TestDataCleaner:
    """Test suite for DataCleaner class."""

    @pytest.fixture
    def config(self):
        """Sample configuration."""
        return {
            "data": {
                "target_column": "Churn",
            }
        }

    @pytest.fixture
    def sample_df(self):
        """Create sample DataFrame for testing."""
        return pd.DataFrame({
            "customerID": ["1", "2", "3", "4"],
            "gender": ["Male", "Female", "Male", "Female"],
            "SeniorCitizen": [0, 1, 0, 1],
            "Partner": ["Yes", "No", "Yes", "No"],
            "Dependents": ["No", "No", "Yes", "Yes"],
            "tenure": [12, 24, 36, 48],
            "PhoneService": ["Yes", "No", "Yes", "Yes"],
            "MonthlyCharges": [50.0, 75.0, 100.0, 120.0],
            "TotalCharges": ["600", " ", "3600", "5760"],
            "Churn": ["No", "Yes", "No", "Yes"],
        })

    def test_init(self, config):
        """Test initialization."""
        cleaner = DataCleaner(config)
        assert cleaner.config == config

    def test_handle_missing_values(self, config, sample_df):
        """Test handling missing values."""
        cleaner = DataCleaner(config)
        df = cleaner.handle_missing_values(sample_df)

        # Check TotalCharges conversion
        assert df["TotalCharges"].isna().sum() == 1  # " " converted to NaN

    def test_convert_data_types(self, config, sample_df):
        """Test data type conversion."""
        cleaner = DataCleaner(config)
        df = cleaner.handle_missing_values(sample_df)
        df = cleaner.convert_data_types(df)

        assert df["tenure"].dtype in [np.float64, np.int64]
        assert df["MonthlyCharges"].dtype == np.float64

    def test_encode_target_variable(self, config, sample_df):
        """Test target encoding."""
        cleaner = DataCleaner(config)
        df = cleaner.encode_target_variable(sample_df)

        assert df["Churn"].dtype in [np.int64, np.int32]
        assert set(df["Churn"].unique()).issubset({0, 1})

    def test_encode_binary_features(self, config, sample_df):
        """Test binary feature encoding."""
        cleaner = DataCleaner(config)
        df = cleaner.encode_binary_features(sample_df)

        assert df["gender"].dtype in [np.int64, np.int32]
        assert df["Partner"].dtype in [np.int64, np.int32]

    def test_clean_data(self, config, sample_df):
        """Test full cleaning pipeline."""
        cleaner = DataCleaner(config)
        df_cleaned = cleaner.clean_data(sample_df)

        assert df_cleaned is not None
        assert "Churn" in df_cleaned.columns
        assert df_cleaned["Churn"].dtype in [np.int64, np.int32]
