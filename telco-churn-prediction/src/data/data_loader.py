"""
Data Loader Module
==================

Handles loading and initial validation of the Telco Customer Churn dataset.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Load and validate the Telco Customer Churn dataset.
    
    This class provides methods to load the raw dataset from CSV,
    validate its structure, and perform initial quality checks.
    """

    # Expected columns in the Telco dataset
    EXPECTED_COLUMNS = [
        "customerID",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    ]

    def __init__(self, data_path: str):
        """
        Initialize the DataLoader.

        Args:
            data_path: Path to the raw CSV data file.
        """
        self.data_path = Path(data_path)
        self.df: Optional[pd.DataFrame] = None

    def load_data(self) -> pd.DataFrame:
        """
        Load the dataset from CSV file.

        Returns:
            Loaded DataFrame.

        Raises:
            FileNotFoundError: If the data file doesn't exist.
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        logger.info(f"Loading data from {self.data_path}")
        
        self.df = pd.read_csv(self.data_path)
        
        logger.info(f"Successfully loaded dataset with shape: {self.df.shape}")
        logger.info(f"Columns: {list(self.df.columns)}")
        
        return self.df

    def validate_data_structure(self, df: Optional[pd.DataFrame] = None) -> bool:
        """
        Validate the basic structure of the dataset.

        Args:
            df: DataFrame to validate. If None, uses self.df.

        Returns:
            True if validation passes, False otherwise.
        """
        if df is None:
            df = self.df

        if df is None:
            logger.error("No DataFrame to validate. Load data first.")
            return False

        # Check for expected columns
        missing_cols = set(self.EXPECTED_COLUMNS) - set(df.columns)
        extra_cols = set(df.columns) - set(self.EXPECTED_COLUMNS)

        if missing_cols:
            logger.warning(f"Missing expected columns: {missing_cols}")
            return False

        if extra_cols:
            logger.info(f"Extra columns found: {extra_cols}")

        logger.info("Data structure validation passed")
        return True

    def get_data_info(self, df: Optional[pd.DataFrame] = None) -> dict:
        """
        Get comprehensive information about the dataset.

        Args:
            df: DataFrame to analyze. If None, uses self.df.

        Returns:
            Dictionary containing dataset information.
        """
        if df is None:
            df = self.df

        if df is None:
            raise ValueError("No DataFrame available. Load data first.")

        info = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
            "duplicates": df.duplicated().sum(),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
        }

        # Target variable info
        if "Churn" in df.columns:
            info["churn_distribution"] = df["Churn"].value_counts().to_dict()
            info["churn_rate"] = (
                df["Churn"].value_counts(normalize=True) * 100
            ).to_dict()

        return info

    def check_data_quality(self, df: Optional[pd.DataFrame] = None) -> dict:
        """
        Perform data quality checks.

        Args:
            df: DataFrame to check. If None, uses self.df.

        Returns:
            Dictionary containing quality check results.
        """
        if df is None:
            df = self.df

        if df is None:
            raise ValueError("No DataFrame available. Load data first.")

        quality_report = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_values": {},
            "potential_issues": [],
        }

        # Check for missing values
        missing = df.isnull().sum()
        quality_report["missing_values"] = missing[missing > 0].to_dict()

        # Check for empty strings in object columns
        for col in df.select_dtypes(include=["object"]).columns:
            empty_count = (df[col].astype(str).str.strip() == "").sum()
            if empty_count > 0:
                quality_report["potential_issues"].append(
                    f"Column '{col}' has {empty_count} empty strings"
                )

        # Check TotalCharges specifically (common issue)
        if "TotalCharges" in df.columns:
            # Try to convert to numeric to find non-numeric values
            try:
                pd.to_numeric(df["TotalCharges"])
            except (ValueError, TypeError):
                non_numeric = df[
                    pd.to_numeric(df["TotalCharges"], errors="coerce").isnull()
                ]
                if len(non_numeric) > 0:
                    quality_report["potential_issues"].append(
                        f"TotalCharges has {len(non_numeric)} non-numeric values"
                    )

        # Check for duplicates
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            quality_report["potential_issues"].append(
                f"Dataset contains {duplicate_count} duplicate rows"
            )

        # Check customerID uniqueness
        if "customerID" in df.columns:
            unique_ids = df["customerID"].nunique()
            if unique_ids != len(df):
                quality_report["potential_issues"].append(
                    f"customerID is not unique: {unique_ids} unique IDs for {len(df)} rows"
                )

        return quality_report

    def get_feature_summary(self, df: Optional[pd.DataFrame] = None) -> Tuple[List[str], List[str]]:
        """
        Get summary of numerical and categorical features.

        Args:
            df: DataFrame to analyze. If None, uses self.df.

        Returns:
            Tuple of (numerical_features, categorical_features).
        """
        if df is None:
            df = self.df

        if df is None:
            raise ValueError("No DataFrame available. Load data first.")

        # Exclude ID and target columns
        exclude_cols = ["customerID", "Churn"]
        
        numerical_features = df.select_dtypes(
            include=["int64", "float64"]
        ).columns.tolist()
        numerical_features = [c for c in numerical_features if c not in exclude_cols]
        
        categorical_features = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
        categorical_features = [c for c in categorical_features if c not in exclude_cols]

        return numerical_features, categorical_features


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Uncomment to test with actual data
    # loader = DataLoader("data/raw/Telco-Customer-Churn.csv")
    # df = loader.load_data()
    # print(loader.get_data_info())
    # print(loader.check_data_quality())
