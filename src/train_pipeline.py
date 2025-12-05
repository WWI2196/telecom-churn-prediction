"""
Main Training Pipeline
======================

End-to-end training pipeline for customer churn prediction.
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd

from src.utils.logger import setup_logger
from src.utils.config import load_config, get_project_root
from src.data.data_loader import DataLoader
from src.data.data_cleaner import DataCleaner
from src.features.feature_engineering import FeatureEngineer
from src.models.data_splitter import DataSplitter
from src.models.baseline_models import BaselineModels
from src.models.advanced_models import AdvancedModels
from src.models.hyperparameter_tuning import HyperparameterOptimizer
from src.models.model_evaluation import ModelEvaluator
from src.models.model_interpretation import ModelInterpreter
from src.models.model_selection import ModelSelector
from src.visualization.eda_plots import EDAVisualizer
from src.visualization.model_performance import ModelPerformanceVisualizer


def load_and_clean_data(config: dict, logger: logging.Logger) -> pd.DataFrame:
    """
    Load and clean the dataset.

    Args:
        config: Configuration dictionary.
        logger: Logger instance.

    Returns:
        Cleaned DataFrame.
    """
    logger.info("=" * 50)
    logger.info("Step 1: Loading and Cleaning Data")
    logger.info("=" * 50)

    # Build paths from config
    raw_data_path = Path(config["paths"]["data"]["raw"]) / config["data"]["raw_file"]

    # Load data
    data_loader = DataLoader(str(raw_data_path))
    df = data_loader.load_data()

    # Log data info
    logger.info(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    quality = data_loader.check_data_quality()
    missing_count = sum(quality["missing_values"].values()) if quality["missing_values"] else 0
    logger.info(f"Missing values: {missing_count}")
    logger.info(f"Duplicate rows: {quality.get('duplicate_rows', 0)}")

    # Clean data
    data_cleaner = DataCleaner()
    df_cleaned = data_cleaner.clean_data(df)
    logger.info(f"Cleaned data shape: {df_cleaned.shape}")

    # Save cleaned data
    cleaned_data_path = Path(config["paths"]["data"]["processed"]) / "cleaned_data.csv"
    cleaned_data_path.parent.mkdir(parents=True, exist_ok=True)
    df_cleaned.to_csv(cleaned_data_path, index=False)
    logger.info(f"Saved cleaned data to {cleaned_data_path}")

    # Save encoders
    encoders_path = Path(config["paths"]["data"]["processed"]) / "encoders.pkl"
    data_cleaner.save_encoders(str(encoders_path))

    return df_cleaned


def perform_eda(
    df: pd.DataFrame,
    config: dict,
    logger: logging.Logger,
) -> None:
    """
    Perform exploratory data analysis.

    Args:
        df: DataFrame.
        config: Configuration dictionary.
        logger: Logger instance.
    """
    logger.info("=" * 50)
    logger.info("Step 2: Exploratory Data Analysis")
    logger.info("=" * 50)

    # Define column types
    numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_cols = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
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
    ]

    target_col = config["data"]["target_column"]

    # Generate EDA report
    eda_visualizer = EDAVisualizer()
    figures_dir = Path(config["reports"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    eda_visualizer.generate_eda_report(
        df,
        numerical_cols=[c for c in numerical_cols if c in df.columns],
        categorical_cols=[c for c in categorical_cols if c in df.columns],
        target_col=target_col,
        save_dir=str(figures_dir / "eda"),
    )

    logger.info(f"EDA figures saved to {figures_dir / 'eda'}")


def engineer_features(
    df: pd.DataFrame,
    config: dict,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Perform feature engineering.

    Args:
        df: DataFrame.
        config: Configuration dictionary.
        logger: Logger instance.

    Returns:
        DataFrame with engineered features.
    """
    logger.info("=" * 50)
    logger.info("Step 3: Feature Engineering")
    logger.info("=" * 50)

    feature_engineer = FeatureEngineer(config)
    target_col = config["data"]["target_column"]

    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Engineer features
    X_engineered = feature_engineer.engineer_features(X)

    logger.info(f"Original features: {X.shape[1]}")
    logger.info(f"Engineered features: {X_engineered.shape[1]}")

    # Combine back
    df_engineered = pd.concat(
        [X_engineered.reset_index(drop=True), y.reset_index(drop=True)], axis=1
    )

    return df_engineered


def split_data(
    df: pd.DataFrame,
    config: dict,
    logger: logging.Logger,
) -> tuple:
    """
    Split data into train/validation/test sets.

    Args:
        df: DataFrame.
        config: Configuration dictionary.
        logger: Logger instance.

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test).
    """
    logger.info("=" * 50)
    logger.info("Step 4: Splitting Data")
    logger.info("=" * 50)

    target_col = config["data"]["target_column"]
    X = df.drop(columns=[target_col])
    y = df[target_col]

    splitting_config = config.get("splitting", {})
    data_splitter = DataSplitter(
        test_size=splitting_config.get("test_size", 0.2),
        val_size=splitting_config.get("validation_size", 0.2),
        random_state=splitting_config.get("random_state", 42),
    )
    X_train, X_val, X_test, y_train, y_val, y_test = data_splitter.stratified_split(X, y)

    logger.info(f"Training set: {len(X_train)} samples")
    logger.info(f"Validation set: {len(X_val)} samples")
    logger.info(f"Test set: {len(X_test)} samples")

    # Check class balance
    logger.info(f"Train churn rate: {y_train.mean():.4f}")
    logger.info(f"Val churn rate: {y_val.mean():.4f}")
    logger.info(f"Test churn rate: {y_test.mean():.4f}")

    return X_train, X_val, X_test, y_train, y_val, y_test


def train_baseline_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: dict,
    logger: logging.Logger,
) -> dict:
    """
    Train baseline models.

    Args:
        X_train: Training features.
        y_train: Training target.
        X_val: Validation features.
        y_val: Validation target.
        config: Configuration dictionary.
        logger: Logger instance.

    Returns:
        Dictionary with model results.
    """
    logger.info("=" * 50)
    logger.info("Step 5: Training Baseline Models")
    logger.info("=" * 50)

    random_state = config.get("models", {}).get("random_state", 42)
    baseline = BaselineModels(random_state=random_state)
    baseline.train_all(X_train, y_train, X_val, y_val)

    comparison = baseline.compare_models()
    logger.info("\nBaseline Model Comparison:")
    logger.info(comparison.to_string())

    # Combine models with their results
    combined_results = {}
    for model_name, result in baseline.results.items():
        combined_results[model_name] = {"model": baseline.models[model_name], **result}

    return combined_results


def train_advanced_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: dict,
    logger: logging.Logger,
    use_hpo: bool = False,
) -> dict:
    """
    Train advanced models.

    Args:
        X_train: Training features.
        y_train: Training target.
        X_val: Validation features.
        y_val: Validation target.
        config: Configuration dictionary.
        logger: Logger instance.
        use_hpo: Whether to use hyperparameter optimization.

    Returns:
        Dictionary with model results.
    """
    logger.info("=" * 50)
    logger.info("Step 6: Training Advanced Models")
    logger.info("=" * 50)

    if use_hpo:
        logger.info("Running hyperparameter optimization...")
        optimizer = HyperparameterOptimizer(
            X_train,
            y_train,
            n_trials=config["optimization"]["n_trials"],
            cv_folds=config["optimization"]["cv_folds"],
            random_state=config["models"]["random_state"],
        )
        optimizer.optimize_all()
        logger.info("Hyperparameter optimization complete.")
    else:
        pass

    advanced = AdvancedModels(random_state=config["models"]["random_state"])
    advanced.train_all(X_train, y_train, X_val, y_val)

    comparison = advanced.compare_models()
    logger.info("\nAdvanced Model Comparison:")
    logger.info(comparison.to_string())

    # Combine models with their results
    combined_results = {}
    for model_name, result in advanced.results.items():
        combined_results[model_name] = {"model": advanced.models[model_name], **result}

    return combined_results


def evaluate_and_select_best_model(
    all_results: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: dict,
    logger: logging.Logger,
) -> tuple:
    """
    Evaluate models and select the best one.

    Args:
        all_results: Dictionary with all model results.
        X_test: Test features.
        y_test: Test target.
        config: Configuration dictionary.
        logger: Logger instance.

    Returns:
        Tuple of (best_model, best_model_name, final_metrics).
    """
    logger.info("=" * 50)
    logger.info("Step 7: Model Selection and Final Evaluation")
    logger.info("=" * 50)

    # Create model selector
    selector = ModelSelector()

    for model_name, result in all_results.items():
        selector.add_model_results(model_name, result["model"], result)

    # Select best model based on ROC-AUC
    best_model_name, best_model, best_score = selector.select_best_model(metric="roc_auc")
    logger.info(f"Best model: {best_model_name} (ROC-AUC: {best_score:.4f})")

    # Final evaluation on test set
    evaluator = ModelEvaluator()
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    y_pred = best_model.predict(X_test)

    final_metrics = evaluator.calculate_metrics(y_test.values, y_pred, y_pred_proba)

    logger.info("\nFinal Test Set Metrics:")
    for metric, value in final_metrics.items():
        logger.info(f"  {metric}: {value:.4f}")

    # Generate evaluation report
    figures_dir = Path(config["paths"]["reports"]["figures"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    report = evaluator.generate_report(
        y_test.values,
        y_pred,
        y_pred_proba,
        best_model_name,
        save_dir=str(figures_dir / "evaluation"),
    )

    # Save comparison table
    metrics_dir = Path(config["paths"]["reports"]["metrics"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    comparison_df = selector.create_comparison_table()
    comparison_df.to_csv(
        metrics_dir / "model_comparison.csv",
        index=False,
    )

    return best_model, best_model_name, final_metrics


def interpret_model(
    model,
    model_name: str,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    config: dict,
    logger: logging.Logger,
) -> None:
    """
    Interpret the model using SHAP.

    Args:
        model: Trained model.
        model_name: Name of the model.
        X_train: Training features.
        X_val: Validation features.
        config: Configuration dictionary.
        logger: Logger instance.
    """
    logger.info("=" * 50)
    logger.info("Step 8: Model Interpretation")
    logger.info("=" * 50)

    try:
        interpreter = ModelInterpreter(model, X_train, list(X_train.columns))
        interpreter.create_explainer("tree")

        figures_dir = Path(config["paths"]["reports"]["figures"])
        report = interpreter.generate_interpretation_report(
            X_val,
            save_dir=str(figures_dir / "interpretation"),
            sample_size=min(1000, len(X_val)),
        )

        logger.info("Top 10 Important Features:")
        top_features = interpreter.get_top_features(10)
        for _, row in top_features.iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")

    except Exception as e:
        logger.warning(f"Model interpretation failed: {e}")


def save_model(
    model,
    model_name: str,
    metrics: dict,
    config: dict,
    logger: logging.Logger,
) -> str:
    """
    Save the final model.

    Args:
        model: Trained model.
        model_name: Name of the model.
        metrics: Model metrics.
        config: Configuration dictionary.
        logger: Logger instance.

    Returns:
        Path to saved model.
    """
    logger.info("=" * 50)
    logger.info("Step 9: Saving Model")
    logger.info("=" * 50)

    selector = ModelSelector()
    selector.add_model_results(model_name, model, {"metrics": metrics})
    selector.best_model = model
    selector.best_model_name = model_name
    selector.best_score = metrics["roc_auc"]

    model_dir = Path(config["paths"]["models"]["best_model"])
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = selector.save_best_model(str(model_dir))

    logger.info(f"Model saved to {model_path}")

    return model_path


def generate_performance_report(
    all_results: dict,
    y_test: pd.Series,
    config: dict,
    logger: logging.Logger,
) -> None:
    """
    Generate performance visualization report.

    Args:
        all_results: Dictionary with all model results.
        y_test: Test target.
        config: Configuration dictionary.
        logger: Logger instance.
    """
    logger.info("=" * 50)
    logger.info("Step 10: Generating Performance Report")
    logger.info("=" * 50)

    # Prepare data for visualization
    comparison_data = []
    model_results_for_viz = {}

    for model_name, result in all_results.items():
        metrics = result.get("metrics", result)
        comparison_data.append(
            {
                "Model": model_name,
                "Accuracy": metrics.get("accuracy", 0),
                "Precision": metrics.get("precision", 0),
                "Recall": metrics.get("recall", 0),
                "F1": metrics.get("f1_score", metrics.get("f1", 0)),
                "ROC-AUC": metrics.get("roc_auc", 0),
                "PR-AUC": metrics.get("pr_auc", 0),
            }
        )

        if "y_true" in result and "y_pred_proba" in result:
            model_results_for_viz[model_name] = {
                "y_true": result["y_true"],
                "y_pred_proba": result["y_pred_proba"],
            }

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values("ROC-AUC", ascending=False)

    # Generate visualizations
    visualizer = ModelPerformanceVisualizer()
    figures_dir = Path(config["paths"]["reports"]["figures"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    visualizer.generate_performance_report(
        comparison_df,
        model_results_for_viz,
        save_dir=str(figures_dir / "performance"),
    )

    logger.info(f"Performance report saved to {figures_dir / 'performance'}")


def main(
    skip_eda: bool = False,
    skip_baseline: bool = False,
    use_hpo: bool = True,
    config_path: str = None,
):
    """
    Main training pipeline.

    Args:
        skip_eda: Whether to skip EDA.
        skip_baseline: Whether to skip baseline models.
        use_hpo: Whether to use hyperparameter optimization.
        config_path: Path to configuration file.
    """
    # Setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Load configuration
    if config_path is None:
        config_path = get_project_root() / "config" / "config.yaml"
    config = load_config(str(config_path))

    # Setup logger
    log_dir = Path(config.get("logging", {}).get("log_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="training_pipeline",
        log_dir=str(log_dir),
    )

    logger.info("=" * 60)
    logger.info("CUSTOMER CHURN PREDICTION - TRAINING PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Start time: {timestamp}")

    try:
        # Step 1: Load and clean data
        df = load_and_clean_data(config, logger)

        # Step 2: EDA
        if not skip_eda:
            perform_eda(df, config, logger)

        # Step 3: Feature engineering
        df_engineered = engineer_features(df, config, logger)

        # Step 4: Split data
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(df_engineered, config, logger)

        # Collect all results
        all_results = {}

        # Step 5: Train baseline models
        if not skip_baseline:
            baseline_results = train_baseline_models(X_train, y_train, X_val, y_val, config, logger)
            all_results.update(baseline_results)

        # Step 6: Train advanced models
        advanced_results = train_advanced_models(
            X_train, y_train, X_val, y_val, config, logger, use_hpo=use_hpo
        )
        all_results.update(advanced_results)

        # Add test predictions to results
        for model_name, result in all_results.items():
            model = result["model"]
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            result["y_true"] = y_test.values.tolist()
            result["y_pred_proba"] = y_pred_proba.tolist()

        # Step 7: Evaluate and select best model
        best_model, best_model_name, final_metrics = evaluate_and_select_best_model(
            all_results, X_test, y_test, config, logger
        )

        # Step 8: Model interpretation
        interpret_model(best_model, best_model_name, X_train, X_val, config, logger)

        # Step 9: Save model
        model_path = save_model(best_model, best_model_name, final_metrics, config, logger)

        # Step 10: Generate performance report
        generate_performance_report(all_results, y_test, config, logger)

        logger.info("=" * 60)
        logger.info("TRAINING PIPELINE COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Best model: {best_model_name}")
        logger.info(f"Test ROC-AUC: {final_metrics['roc_auc']:.4f}")
        logger.info(f"Model saved to: {model_path}")

        return best_model, final_metrics

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Churn Prediction Training Pipeline")
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip exploratory data analysis",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip baseline model training",
    )
    parser.add_argument(
        "--no-hpo",
        action="store_true",
        help="Disable hyperparameter optimization",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file",
    )

    args = parser.parse_args()

    main(
        skip_eda=args.skip_eda,
        skip_baseline=args.skip_baseline,
        use_hpo=not args.no_hpo,
        config_path=args.config,
    )
