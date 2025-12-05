"""
Data Splitter Module
====================

Handles train/validation/test splitting with stratification.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple
from sklearn.model_selection import train_test_split, StratifiedKFold
import logging

logger = logging.getLogger(__name__)


class DataSplitter:
    """
    Advanced data splitting strategies for churn prediction.

    Supports stratified splitting to maintain class distribution
    across train, validation, and test sets.
    """

    def __init__(
        self,
        test_size: float = 0.2,
        val_size: float = 0.2,
        random_state: int = 42,
    ):
        """
        Initialize the DataSplitter.

        Args:
            test_size: Proportion of data for test set.
            val_size: Proportion of data for validation set.
            random_state: Random seed for reproducibility.
        """
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state

    def stratified_split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Perform stratified train/validation/test split.

        The split maintains the class distribution in all sets.

        Args:
            X: Feature DataFrame.
            y: Target Series.

        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test).
        """
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        # Calculate validation size relative to remaining data
        val_size_adjusted = self.val_size / (1 - self.test_size)

        # Second split: separate validation from training
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp,
            y_temp,
            test_size=val_size_adjusted,
            random_state=self.random_state,
            stratify=y_temp,
        )

        # Log split information
        logger.info("Stratified split completed:")
        logger.info(
            f"  Training set: {X_train.shape[0]} samples ({X_train.shape[0] / len(X) * 100:.1f}%)"
        )
        logger.info(
            f"  Validation set: {X_val.shape[0]} samples ({X_val.shape[0] / len(X) * 100:.1f}%)"
        )
        logger.info(
            f"  Test set: {X_test.shape[0]} samples ({X_test.shape[0] / len(X) * 100:.1f}%)"
        )

        # Log class distribution
        logger.info(f"  Training churn rate: {y_train.mean():.3f}")
        logger.info(f"  Validation churn rate: {y_val.mean():.3f}")
        logger.info(f"  Test churn rate: {y_test.mean():.3f}")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def simple_split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Perform simple train/test split with stratification.

        Args:
            X: Feature DataFrame.
            y: Target Series.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test).
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        logger.info("Simple stratified split completed:")
        logger.info(f"  Training set: {X_train.shape[0]} samples")
        logger.info(f"  Test set: {X_test.shape[0]} samples")

        return X_train, X_test, y_train, y_test

    def get_cv_splits(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 5,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate stratified cross-validation splits.

        Args:
            X: Feature DataFrame.
            y: Target Series.
            n_splits: Number of CV folds.

        Returns:
            List of (train_indices, val_indices) tuples.
        """
        skf = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        splits = list(skf.split(X, y))
        logger.info(f"Generated {n_splits} stratified CV splits")

        return splits

    def prepare_data(
        self,
        df: pd.DataFrame,
        target_column: str = "Churn",
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target from a DataFrame.

        Args:
            df: Input DataFrame containing features and target.
            target_column: Name of the target column.

        Returns:
            Tuple of (X, y).
        """
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in DataFrame")

        X = df.drop(columns=[target_column])
        y = df[target_column]

        logger.info(f"Prepared features: {X.shape[1]} columns")
        logger.info(f"Target distribution: {y.value_counts().to_dict()}")

        return X, y


def split_and_save(
    df: pd.DataFrame,
    output_dir: str,
    target_column: str = "Churn",
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> None:
    """
    Split data and save to files.

    Args:
        df: Input DataFrame.
        output_dir: Directory to save the split data.
        target_column: Name of the target column.
        test_size: Proportion for test set.
        val_size: Proportion for validation set.
        random_state: Random seed.
    """
    from pathlib import Path

    splitter = DataSplitter(
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )

    X, y = splitter.prepare_data(df, target_column)
    X_train, X_val, X_test, y_train, y_val, y_test = splitter.stratified_split(X, y)

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save splits
    X_train.to_csv(output_path / "X_train.csv", index=False)
    X_val.to_csv(output_path / "X_val.csv", index=False)
    X_test.to_csv(output_path / "X_test.csv", index=False)
    y_train.to_csv(output_path / "y_train.csv", index=False)
    y_val.to_csv(output_path / "y_val.csv", index=False)
    y_test.to_csv(output_path / "y_test.csv", index=False)

    logger.info(f"Split data saved to {output_dir}")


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
    # splitter = DataSplitter()
    # X, y = splitter.prepare_data(df_clean)
    # X_train, X_val, X_test, y_train, y_val, y_test = splitter.stratified_split(X, y)
