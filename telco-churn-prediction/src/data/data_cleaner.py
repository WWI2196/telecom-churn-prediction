"""
Data Cleaner Module
===================

Handles data cleaning and preprocessing for the Telco Customer Churn dataset.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import LabelEncoder
import logging
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)


class DataCleaner:
    """
    Clean and preprocess the Telco Customer Churn dataset.
    
    This class handles missing values, data type conversions,
    and encoding of categorical variables.
    """

    def __init__(self):
        """Initialize the DataCleaner."""
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.binary_mappings: Dict[str, Dict] = {}
        self.feature_columns: Optional[List[str]] = None

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.

        The Telco dataset has a specific issue where TotalCharges
        contains empty strings for new customers (tenure=0).

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with missing values handled.
        """
        df = df.copy()

        # Handle TotalCharges - contains empty strings
        # Convert to numeric, coercing errors to NaN
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

        # Count missing values before imputation
        missing_count = df["TotalCharges"].isnull().sum()
        if missing_count > 0:
            logger.info(f"Found {missing_count} missing values in TotalCharges")

            # For new customers (tenure=0), set TotalCharges to MonthlyCharges * tenure
            # or simply to 0 since they haven't paid yet
            mask = df["TotalCharges"].isnull()
            
            # Option 1: Set to MonthlyCharges (first month payment)
            df.loc[mask, "TotalCharges"] = df.loc[mask, "MonthlyCharges"]
            
            # Alternative: Use median imputation
            # median_charges = df["TotalCharges"].median()
            # df["TotalCharges"].fillna(median_charges, inplace=True)

        logger.info("Missing values handled successfully")
        return df

    def convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert columns to appropriate data types.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with corrected data types.
        """
        df = df.copy()

        # Ensure numerical columns are numeric
        numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
        for col in numerical_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Convert SeniorCitizen to string for consistent categorical handling
        if "SeniorCitizen" in df.columns:
            df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

        logger.info("Data types converted successfully")
        return df

    def encode_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode the target variable (Churn) to binary.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with encoded target variable.
        """
        df = df.copy()

        if "Churn" in df.columns:
            df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
            logger.info("Target variable encoded: Yes=1, No=0")

        return df

    def encode_binary_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode binary categorical features.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with encoded binary features.
        """
        df = df.copy()

        # Binary features (Yes/No or Male/Female)
        binary_features = [
            "gender",
            "Partner",
            "Dependents",
            "PhoneService",
            "PaperlessBilling",
            "SeniorCitizen",
        ]

        for col in binary_features:
            if col in df.columns:
                unique_values = df[col].dropna().unique()
                
                if len(unique_values) == 2:
                    if col == "gender":
                        mapping = {"Female": 0, "Male": 1}
                    else:
                        mapping = {"No": 0, "Yes": 1}
                    
                    df[col] = df[col].map(mapping)
                    self.binary_mappings[col] = mapping
                    logger.info(f"Encoded binary feature: {col}")

        return df

    def encode_categorical_features(
        self, 
        df: pd.DataFrame, 
        method: str = "onehot"
    ) -> pd.DataFrame:
        """
        Encode multi-category features.

        Args:
            df: Input DataFrame.
            method: Encoding method ('onehot' or 'label').

        Returns:
            DataFrame with encoded features.
        """
        df = df.copy()

        # Multi-category features
        multi_cat_features = [
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaymentMethod",
        ]

        # Filter to only existing columns
        multi_cat_features = [col for col in multi_cat_features if col in df.columns]

        if method == "onehot":
            # One-hot encoding
            df = pd.get_dummies(df, columns=multi_cat_features, drop_first=True)
            logger.info(f"One-hot encoded {len(multi_cat_features)} features")
            
        elif method == "label":
            # Label encoding
            for col in multi_cat_features:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            logger.info(f"Label encoded {len(multi_cat_features)} features")

        return df

    def remove_unnecessary_columns(
        self, 
        df: pd.DataFrame, 
        columns_to_remove: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Remove unnecessary columns from the dataset.

        Args:
            df: Input DataFrame.
            columns_to_remove: List of columns to remove.

        Returns:
            DataFrame with specified columns removed.
        """
        df = df.copy()

        if columns_to_remove is None:
            columns_to_remove = ["customerID"]

        for col in columns_to_remove:
            if col in df.columns:
                df = df.drop(columns=[col])
                logger.info(f"Removed column: {col}")

        return df

    def clean_data(
        self,
        df: pd.DataFrame,
        encode_method: str = "onehot",
        remove_id: bool = True,
    ) -> pd.DataFrame:
        """
        Complete data cleaning pipeline.

        Args:
            df: Raw input DataFrame.
            encode_method: Encoding method for categorical features.
            remove_id: Whether to remove customerID column.

        Returns:
            Cleaned DataFrame ready for modeling.
        """
        logger.info("Starting data cleaning pipeline...")
        
        # Step 1: Handle missing values
        df = self.handle_missing_values(df)
        
        # Step 2: Convert data types
        df = self.convert_data_types(df)
        
        # Step 3: Encode target variable
        df = self.encode_target_variable(df)
        
        # Step 4: Encode binary features
        df = self.encode_binary_features(df)
        
        # Step 5: Encode multi-category features
        df = self.encode_categorical_features(df, method=encode_method)
        
        # Step 6: Remove unnecessary columns
        if remove_id:
            df = self.remove_unnecessary_columns(df)

        # Store feature columns (excluding target)
        self.feature_columns = [col for col in df.columns if col != "Churn"]
        
        logger.info(f"Data cleaning completed. Final shape: {df.shape}")
        logger.info(f"Features: {len(self.feature_columns)}")
        
        return df

    def transform_new_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using the same preprocessing steps.
        Used for inference on new data.

        Args:
            df: New data to transform.

        Returns:
            Transformed DataFrame.
        """
        df = df.copy()
        
        # Apply same transformations
        df = self.handle_missing_values(df)
        df = self.convert_data_types(df)
        
        # Apply stored binary mappings
        for col, mapping in self.binary_mappings.items():
            if col in df.columns:
                df[col] = df[col].map(mapping)
        
        # Apply stored label encoders if using label encoding
        for col, le in self.label_encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col].astype(str))
        
        return df

    def save_encoders(self, path: str) -> None:
        """
        Save encoders for later use.

        Args:
            path: Path to save the encoders.
        """
        encoders = {
            "label_encoders": self.label_encoders,
            "binary_mappings": self.binary_mappings,
            "feature_columns": self.feature_columns,
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(encoders, path)
        logger.info(f"Encoders saved to {path}")

    def load_encoders(self, path: str) -> None:
        """
        Load encoders from file.

        Args:
            path: Path to load the encoders from.
        """
        encoders = joblib.load(path)
        self.label_encoders = encoders.get("label_encoders", {})
        self.binary_mappings = encoders.get("binary_mappings", {})
        self.feature_columns = encoders.get("feature_columns")
        logger.info(f"Encoders loaded from {path}")


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Uncomment to test with actual data
    # from data_loader import DataLoader
    # loader = DataLoader("data/raw/Telco-Customer-Churn.csv")
    # df = loader.load_data()
    # 
    # cleaner = DataCleaner()
    # df_clean = cleaner.clean_data(df)
    # print(df_clean.head())
