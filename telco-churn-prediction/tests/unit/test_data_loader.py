"""
Unit Tests for Data Loader
==========================
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.data_loader import DataLoader


class TestDataLoader:
    """Test suite for DataLoader class."""

    @pytest.fixture
    def sample_data(self, tmp_path):
        """Create sample data for testing."""
        data = {
            "customerID": ["1", "2", "3"],
            "gender": ["Male", "Female", "Male"],
            "tenure": [12, 24, 36],
            "MonthlyCharges": [50.0, 75.0, 100.0],
            "TotalCharges": ["600", "1800", "3600"],
            "Churn": ["No", "Yes", "No"],
        }
        df = pd.DataFrame(data)
        csv_path = tmp_path / "test_data.csv"
        df.to_csv(csv_path, index=False)
        return str(csv_path)

    def test_load_data(self, sample_data):
        """Test data loading."""
        loader = DataLoader(sample_data)
        df = loader.load_data()

        assert df is not None
        assert len(df) == 3
        assert "customerID" in df.columns

    def test_validate_data_structure(self, sample_data):
        """Test data structure validation."""
        loader = DataLoader(sample_data)
        df = loader.load_data()
        is_valid, message = loader.validate_data_structure()

        assert isinstance(is_valid, bool)
        assert isinstance(message, str)

    def test_get_data_info(self, sample_data):
        """Test getting data info."""
        loader = DataLoader(sample_data)
        loader.load_data()
        info = loader.get_data_info()

        assert "shape" in info
        assert "columns" in info
        assert info["shape"] == (3, 6)

    def test_check_data_quality(self, sample_data):
        """Test data quality check."""
        loader = DataLoader(sample_data)
        loader.load_data()
        quality = loader.check_data_quality()

        assert "missing_values" in quality
        assert "duplicate_rows" in quality
        assert "dtypes" in quality

    def test_file_not_found(self):
        """Test handling of non-existent file."""
        loader = DataLoader("non_existent_file.csv")
        
        with pytest.raises(FileNotFoundError):
            loader.load_data()
