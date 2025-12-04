"""
Feature Engineering Module
==========================

Handles feature engineering for the Telco Customer Churn dataset.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import logging
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Create and engineer features for churn prediction.
    
    This class handles feature creation, scaling, and transformation
    to prepare data for machine learning models.
    """

    def __init__(self, scaling_method: str = "standard"):
        """
        Initialize the FeatureEngineer.

        Args:
            scaling_method: Scaling method ('standard' or 'minmax').
        """
        self.scaling_method = scaling_method
        self.scaler: Optional[StandardScaler | MinMaxScaler] = None
        self.numerical_features: List[str] = []
        self.feature_names: List[str] = []

    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived features from existing columns.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with new derived features.
        """
        df = df.copy()

        # Tenure-based features
        if "tenure" in df.columns:
            # Tenure groups
            df["tenure_group"] = pd.cut(
                df["tenure"],
                bins=[0, 12, 24, 48, 72, np.inf],
                labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr", "6+yr"],
            )
            logger.info("Created tenure_group feature")

        # Charge-based features
        if all(col in df.columns for col in ["tenure", "MonthlyCharges"]):
            # Avoid division by zero
            df["avg_monthly_charges"] = df["TotalCharges"] / df["tenure"].replace(0, 1)
            logger.info("Created avg_monthly_charges feature")

        if all(col in df.columns for col in ["tenure", "MonthlyCharges", "TotalCharges"]):
            # Tenure to charge ratio
            df["tenure_to_charge_ratio"] = df["tenure"] / (df["MonthlyCharges"] + 1)
            
            # Total to monthly ratio
            df["total_to_monthly_ratio"] = df["TotalCharges"] / (
                df["MonthlyCharges"] * df["tenure"].replace(0, 1)
            )
            logger.info("Created charge ratio features")

        # Service-based features (only if these columns exist as numeric)
        service_cols_numeric = []
        potential_service_cols = [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]
        
        for col in potential_service_cols:
            if col in df.columns and df[col].dtype in ["int64", "float64"]:
                service_cols_numeric.append(col)
        
        if service_cols_numeric:
            df["total_services"] = df[service_cols_numeric].sum(axis=1)
            logger.info(f"Created total_services feature from {len(service_cols_numeric)} columns")

        # High value customer flag
        if "MonthlyCharges" in df.columns:
            df["is_high_value"] = (
                df["MonthlyCharges"] > df["MonthlyCharges"].quantile(0.75)
            ).astype(int)
            logger.info("Created is_high_value feature")

        return df

    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between existing columns.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with interaction features.
        """
        df = df.copy()

        # Contract and tenure interaction
        if all(col in df.columns for col in ["Contract_One year", "Contract_Two year", "tenure"]):
            # Long-term contract with high tenure
            df["contract_tenure_interaction"] = (
                (df.get("Contract_One year", 0) + df.get("Contract_Two year", 0) * 2) 
                * df["tenure"]
            )
            logger.info("Created contract_tenure_interaction feature")

        # Senior citizen and services interaction
        if all(col in df.columns for col in ["SeniorCitizen", "total_services"]):
            df["senior_services"] = df["SeniorCitizen"] * df["total_services"]
            logger.info("Created senior_services feature")

        return df

    def scale_numerical_features(
        self,
        df: pd.DataFrame,
        numerical_cols: Optional[List[str]] = None,
        fit: bool = True,
    ) -> pd.DataFrame:
        """
        Scale numerical features.

        Args:
            df: Input DataFrame.
            numerical_cols: List of numerical columns to scale.
            fit: Whether to fit the scaler (True for training, False for inference).

        Returns:
            DataFrame with scaled numerical features.
        """
        df = df.copy()

        if numerical_cols is None:
            numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
            # Remove target if present
            numerical_cols = [col for col in numerical_cols if col != "Churn"]

        self.numerical_features = numerical_cols

        if not numerical_cols:
            logger.warning("No numerical columns to scale")
            return df

        # Initialize scaler if needed
        if self.scaler is None or fit:
            if self.scaling_method == "standard":
                self.scaler = StandardScaler()
            else:
                self.scaler = MinMaxScaler()

        if fit:
            df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
            logger.info(f"Fitted and transformed {len(numerical_cols)} numerical features")
        else:
            df[numerical_cols] = self.scaler.transform(df[numerical_cols])
            logger.info(f"Transformed {len(numerical_cols)} numerical features")

        return df

    def handle_categorical_tenure_group(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        One-hot encode the tenure_group if present.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with encoded tenure_group.
        """
        df = df.copy()

        if "tenure_group" in df.columns:
            df = pd.get_dummies(df, columns=["tenure_group"], prefix="tenure_group")
            logger.info("One-hot encoded tenure_group")

        return df

    def engineer_features(
        self,
        df: pd.DataFrame,
        create_derived: bool = True,
        create_interactions: bool = True,
        scale: bool = True,
        fit: bool = True,
    ) -> pd.DataFrame:
        """
        Complete feature engineering pipeline.

        Args:
            df: Input DataFrame.
            create_derived: Whether to create derived features.
            create_interactions: Whether to create interaction features.
            scale: Whether to scale numerical features.
            fit: Whether to fit transformers (True for training).

        Returns:
            Feature-engineered DataFrame.
        """
        logger.info("Starting feature engineering pipeline...")

        # Create derived features
        if create_derived:
            df = self.create_derived_features(df)

        # Handle categorical tenure_group
        df = self.handle_categorical_tenure_group(df)

        # Create interaction features
        if create_interactions:
            df = self.create_interaction_features(df)

        # Scale numerical features
        if scale:
            df = self.scale_numerical_features(df, fit=fit)

        # Store feature names
        self.feature_names = [col for col in df.columns if col != "Churn"]

        logger.info(f"Feature engineering completed. Total features: {len(self.feature_names)}")

        return df

    def get_feature_names(self) -> List[str]:
        """
        Get list of feature names after engineering.

        Returns:
            List of feature names.
        """
        return self.feature_names

    def save_transformers(self, path: str) -> None:
        """
        Save transformers for later use.

        Args:
            path: Path to save the transformers.
        """
        transformers = {
            "scaler": self.scaler,
            "numerical_features": self.numerical_features,
            "feature_names": self.feature_names,
            "scaling_method": self.scaling_method,
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(transformers, path)
        logger.info(f"Transformers saved to {path}")

    def load_transformers(self, path: str) -> None:
        """
        Load transformers from file.

        Args:
            path: Path to load the transformers from.
        """
        transformers = joblib.load(path)
        self.scaler = transformers.get("scaler")
        self.numerical_features = transformers.get("numerical_features", [])
        self.feature_names = transformers.get("feature_names", [])
        self.scaling_method = transformers.get("scaling_method", "standard")
        logger.info(f"Transformers loaded from {path}")


class FeaturePipeline:
    """
    Scikit-learn compatible feature engineering pipeline.
    
    Creates a ColumnTransformer pipeline for consistent preprocessing.
    """

    def __init__(
        self,
        numerical_features: List[str],
        categorical_features: List[str],
        scaling_method: str = "standard",
    ):
        """
        Initialize the FeaturePipeline.

        Args:
            numerical_features: List of numerical feature names.
            categorical_features: List of categorical feature names.
            scaling_method: Scaling method for numerical features.
        """
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.scaling_method = scaling_method
        self.pipeline: Optional[ColumnTransformer] = None

    def create_pipeline(self) -> ColumnTransformer:
        """
        Create the feature preprocessing pipeline.

        Returns:
            ColumnTransformer pipeline.
        """
        from sklearn.preprocessing import OneHotEncoder

        # Numerical transformer
        if self.scaling_method == "standard":
            num_transformer = StandardScaler()
        else:
            num_transformer = MinMaxScaler()

        # Categorical transformer
        cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

        # Create column transformer
        self.pipeline = ColumnTransformer(
            transformers=[
                ("num", num_transformer, self.numerical_features),
                ("cat", cat_transformer, self.categorical_features),
            ],
            remainder="passthrough",
        )

        return self.pipeline

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Fit the pipeline and transform the data.

        Args:
            df: Input DataFrame.

        Returns:
            Transformed feature array.
        """
        if self.pipeline is None:
            self.create_pipeline()

        return self.pipeline.fit_transform(df)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform data using fitted pipeline.

        Args:
            df: Input DataFrame.

        Returns:
            Transformed feature array.
        """
        if self.pipeline is None:
            raise ValueError("Pipeline not fitted. Call fit_transform first.")

        return self.pipeline.transform(df)

    def save_pipeline(self, path: str) -> None:
        """
        Save the pipeline to disk.

        Args:
            path: Path to save the pipeline.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)
        logger.info(f"Pipeline saved to {path}")

    def load_pipeline(self, path: str) -> None:
        """
        Load the pipeline from disk.

        Args:
            path: Path to load the pipeline from.
        """
        self.pipeline = joblib.load(path)
        logger.info(f"Pipeline loaded from {path}")


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Uncomment to test with actual data
    # from src.data.data_loader import DataLoader
    # from src.data.data_cleaner import DataCleaner
    # 
    # loader = DataLoader("data/raw/Telco-Customer-Churn.csv")
    # df = loader.load_data()
    # 
    # cleaner = DataCleaner()
    # df_clean = cleaner.clean_data(df)
    # 
    # engineer = FeatureEngineer()
    # df_engineered = engineer.engineer_features(df_clean)
    # print(df_engineered.head())
