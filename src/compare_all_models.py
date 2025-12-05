"""
Comprehensive Model Comparison Script
======================================

Trains and compares all model families for churn prediction:
1. Classic ML (Logistic Regression, Decision Tree, Random Forest, SVM)
2. Ensemble/Boosting (XGBoost, LightGBM, CatBoost)
3. Deep Learning (MLP/Neural Network)
4. Meta-Ensembles (Stacking, Voting)
5. Survival Analysis (Cox Proportional Hazards)

Usage:
    python src/compare_all_models.py [--skip-survival] [--skip-stacking]
"""

import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from utils import load_config, setup_logger, get_project_root
from data import DataLoader, DataCleaner
from features import FeatureEngineer
from models import (
    DataSplitter,
    BaselineModels,
    AdvancedModels,
    ExtendedModels,
    ModelSelector,
)


def load_and_prepare_data(config: dict, logger: logging.Logger):
    """Load, clean, and prepare data for modeling."""
    logger.info("=" * 60)
    logger.info("LOADING AND PREPARING DATA")
    logger.info("=" * 60)

    # Load raw data
    data_path = Path(config["paths"]["data"]["raw"]) / config["data"]["raw_file"]
    loader = DataLoader(str(data_path))
    df = loader.load_data()
    logger.info(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")

    # Clean data
    cleaner = DataCleaner()
    df = cleaner.clean_data(df)
    logger.info(f"Cleaned data: {df.shape}")

    # Feature engineering
    engineer = FeatureEngineer()
    target_col = config["data"]["target_column"]
    id_col = config["data"]["id_column"]
    
    X = df.drop(columns=[target_col, id_col], errors="ignore")
    y = df[target_col].map({"Yes": 1, "No": 0}) if df[target_col].dtype == "object" else df[target_col]
    
    X = engineer.engineer_features(X, fit=True)
    logger.info(f"Engineered features: {X.shape[1]} features")

    # Split data
    splitter = DataSplitter(
        test_size=config["splitting"]["test_size"],
        val_size=config["splitting"]["validation_size"],
        random_state=config["splitting"]["random_state"],
    )
    X_train, X_val, X_test, y_train, y_val, y_test = splitter.stratified_split(X, y)
    
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_baseline_models(X_train, y_train, X_val, y_val, config, logger):
    """Train classic ML baseline models."""
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING BASELINE MODELS (Classic ML)")
    logger.info("=" * 60)

    baseline = BaselineModels(random_state=config["models"]["random_state"])
    baseline.train_all(X_train, y_train, X_val, y_val)
    
    comparison = baseline.compare_models()
    
    return baseline.models, baseline.results


def train_advanced_models(X_train, y_train, X_val, y_val, config, logger):
    """Train gradient boosting models."""
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING ADVANCED MODELS (Gradient Boosting)")
    logger.info("=" * 60)

    advanced = AdvancedModels(random_state=config["models"]["random_state"])
    advanced.train_all(X_train, y_train, X_val, y_val)
    
    comparison = advanced.compare_models()
    
    return advanced.models, advanced.results


def train_extended_models(X_train, y_train, X_val, y_val, config, logger, 
                          include_survival=True, include_stacking=True):
    """Train extended models (SVM, MLP, Ensembles, Survival)."""
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING EXTENDED MODELS (SVM, MLP, Ensembles, Survival)")
    logger.info("=" * 60)

    extended = ExtendedModels(random_state=config["models"]["random_state"])
    extended.train_all(
        X_train, y_train, X_val, y_val,
        include_survival=include_survival,
        include_stacking=include_stacking,
    )
    
    comparison = extended.compare_models()
    
    return extended.models, extended.results


def save_all_models(all_models, test_results, config, logger):
    """Save all trained models to their respective directories."""
    import joblib
    import json
    from datetime import datetime
    
    # Define which models go where
    baseline_models = ["logistic_regression", "decision_tree", "random_forest", "svm"]
    advanced_models = ["xgboost", "lightgbm", "catboost"]
    # Extended models (mlp, ensembles) are not saved separately - only best model is kept
    
    baseline_dir = Path(config["paths"]["models"]["baseline"])
    advanced_dir = Path(config["paths"]["models"]["advanced"])
    
    baseline_dir.mkdir(parents=True, exist_ok=True)
    advanced_dir.mkdir(parents=True, exist_ok=True)
    
    # Create results lookup
    results_lookup = {row['Model']: row for _, row in test_results.iterrows()}
    
    saved_count = 0
    
    for model_name, model in all_models.items():
        try:
            # Determine save directory
            if model_name in baseline_models:
                save_dir = baseline_dir
            elif model_name in advanced_models:
                save_dir = advanced_dir
            else:
                continue  # Skip extended models (ensembles, mlp, survival)
            
            # Get metrics for this model
            metrics = results_lookup.get(model_name, {})
            
            # Save model
            model_type = type(model).__name__
            if "CatBoost" in model_type:
                model_file = save_dir / f"{model_name}.cbm"
                model.save_model(str(model_file))
            else:
                model_file = save_dir / f"{model_name}.pkl"
                joblib.dump(model, model_file)
            
            # Save metadata
            metadata = {
                "model_name": model_name,
                "model_type": model_type,
                "timestamp": datetime.now().isoformat(),
                "metrics": {
                    "accuracy": float(metrics.get('Accuracy', 0)),
                    "precision": float(metrics.get('Precision', 0)),
                    "recall": float(metrics.get('Recall', 0)),
                    "f1_score": float(metrics.get('F1', 0)),
                    "roc_auc": float(metrics.get('ROC-AUC', 0)),
                    "pr_auc": float(metrics.get('PR-AUC', 0)),
                }
            }
            
            metadata_file = save_dir / f"{model_name}_metadata.json"
            with open(metadata_file, "w") as f:
                json.dump(metadata, f, indent=2)
            
            saved_count += 1
            logger.info(f"   ✓ Saved {model_name} to {save_dir.name}/")
            
        except Exception as e:
            logger.warning(f"   ✗ Could not save {model_name}: {e}")
    
    return saved_count


def evaluate_on_test_set(all_models, all_results, X_test, y_test, logger):
    """Evaluate all models on held-out test set."""
    logger.info("\n" + "=" * 60)
    logger.info("FINAL EVALUATION ON TEST SET")
    logger.info("=" * 60)

    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, 
        f1_score, roc_auc_score, average_precision_score
    )

    test_results = []

    for model_name, model in all_models.items():
        try:
            # Handle survival model differently
            if model_name == "survival_cox":
                from src.models.extended_models import SurvivalChurnModel
                # Create wrapper for prediction
                survival_wrapper = SurvivalChurnModel()
                survival_wrapper.model = model
                y_pred_proba = survival_wrapper.predict_proba(X_test, time_horizon=12)[:, 1]
                y_pred = (y_pred_proba > 0.5).astype(int)
            else:
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]

            metrics = {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_pred_proba),
                "PR-AUC": average_precision_score(y_test, y_pred_proba),
            }
            test_results.append(metrics)
            
        except Exception as e:
            logger.warning(f"Could not evaluate {model_name}: {e}")

    results_df = pd.DataFrame(test_results)
    results_df = results_df.sort_values("ROC-AUC", ascending=False)
    
    logger.info("\n" + "=" * 60)
    logger.info("TEST SET RESULTS (All Models)")
    logger.info("=" * 60)
    logger.info("\n" + results_df.to_string(index=False))

    return results_df


def create_comparison_visualizations(results_df, save_dir, logger):
    """Create comparison visualizations."""
    logger.info("\n" + "=" * 60)
    logger.info("CREATING VISUALIZATIONS")
    logger.info("=" * 60)

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # Set style
    plt.style.use("seaborn-v0_8-whitegrid")
    
    # 1. ROC-AUC Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(results_df)))
    
    bars = ax.barh(results_df["Model"], results_df["ROC-AUC"], color=colors)
    ax.set_xlabel("ROC-AUC Score", fontsize=12)
    ax.set_title("Model Comparison: ROC-AUC Score (Test Set)", fontsize=14)
    ax.set_xlim(0.5, 1.0)
    
    # Add value labels
    for bar, val in zip(bars, results_df["ROC-AUC"]):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2, 
                f"{val:.4f}", va="center", fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path / "model_comparison_roc_auc.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Multi-metric Comparison Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    
    metrics_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    heatmap_data = results_df.set_index("Model")[metrics_cols]
    
    sns.heatmap(
        heatmap_data, annot=True, fmt=".3f", cmap="RdYlGn",
        vmin=0.4, vmax=1.0, ax=ax, cbar_kws={"label": "Score"}
    )
    ax.set_title("Model Performance Heatmap", fontsize=14)
    
    plt.tight_layout()
    plt.savefig(save_path / "model_comparison_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Radar/Spider Chart
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    categories = metrics_cols
    num_vars = len(categories)
    angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
    angles += angles[:1]  # Complete the loop

    # Select top 5 models for clarity
    top_models = results_df.head(5)
    colors = plt.cm.Set2(np.linspace(0, 1, len(top_models)))

    for idx, (_, row) in enumerate(top_models.iterrows()):
        values = row[metrics_cols].values.tolist()
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=row["Model"], color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Top 5 Models: Multi-Metric Comparison", fontsize=14, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    plt.savefig(save_path / "model_comparison_radar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Model Family Comparison (grouped)
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Categorize models
    model_families = {
        "Classic ML": ["logistic_regression", "decision_tree", "random_forest", "svm"],
        "Boosting": ["xgboost", "lightgbm", "catboost"],
        "Deep Learning": ["mlp"],
        "Ensembles": ["voting_ensemble", "stacking_ensemble"],
        "Survival": ["survival_cox"],
    }
    
    family_scores = []
    for family, models in model_families.items():
        family_df = results_df[results_df["Model"].isin(models)]
        if len(family_df) > 0:
            family_scores.append({
                "Family": family,
                "Best ROC-AUC": family_df["ROC-AUC"].max(),
                "Avg ROC-AUC": family_df["ROC-AUC"].mean(),
            })
    
    family_df = pd.DataFrame(family_scores).sort_values("Best ROC-AUC", ascending=False)
    
    x = np.arange(len(family_df))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, family_df["Best ROC-AUC"], width, label="Best Model", color="steelblue")
    bars2 = ax.bar(x + width/2, family_df["Avg ROC-AUC"], width, label="Average", color="lightsteelblue")
    
    ax.set_ylabel("ROC-AUC Score")
    ax.set_title("Model Family Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(family_df["Family"], rotation=15)
    ax.legend()
    ax.set_ylim(0.7, 0.9)
    
    plt.tight_layout()
    plt.savefig(save_path / "model_family_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved visualizations to {save_path}")


def main():
    """Run comprehensive model comparison."""
    parser = argparse.ArgumentParser(description="Compare all churn prediction models")
    parser.add_argument("--skip-survival", action="store_true", help="Skip survival analysis")
    parser.add_argument("--skip-stacking", action="store_true", help="Skip stacking ensemble (faster)")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    args = parser.parse_args()

    # Setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Load config
    if args.config:
        config_path = Path(args.config)
    else:
        config_path = get_project_root() / "config" / "config.yaml"
    config = load_config(str(config_path))

    # Setup logger
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    logger = setup_logger(name="model_comparison", log_dir=str(log_dir))

    logger.info("=" * 70)
    logger.info("COMPREHENSIVE CHURN PREDICTION MODEL COMPARISON")
    logger.info("=" * 70)
    logger.info(f"Start time: {timestamp}")
    logger.info(f"Include survival analysis: {not args.skip_survival}")
    logger.info(f"Include stacking ensemble: {not args.skip_stacking}")

    try:
        # Load and prepare data
        X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare_data(config, logger)

        # Collect all models and results
        all_models = {}
        all_results = {}

        # 1. Baseline Models (Classic ML)
        baseline_models, baseline_results = train_baseline_models(
            X_train, y_train, X_val, y_val, config, logger
        )
        all_models.update(baseline_models)
        all_results.update(baseline_results)

        # 2. Advanced Models (Boosting)
        advanced_models, advanced_results = train_advanced_models(
            X_train, y_train, X_val, y_val, config, logger
        )
        all_models.update(advanced_models)
        all_results.update(advanced_results)

        # 3. Extended Models (SVM, MLP, Ensembles, Survival)
        extended_models, extended_results = train_extended_models(
            X_train, y_train, X_val, y_val, config, logger,
            include_survival=not args.skip_survival,
            include_stacking=not args.skip_stacking,
        )
        all_models.update(extended_models)
        all_results.update(extended_results)

        # Final evaluation on test set
        test_results = evaluate_on_test_set(all_models, all_results, X_test, y_test, logger)

        # Collect detailed results for visualization
        model_results = {}
        for model_name, model in all_models.items():
            try:
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                model_results[model_name] = {
                    'y_true': y_test.values if hasattr(y_test, 'values') else y_test,
                    'y_pred_proba': y_pred_proba
                }
            except Exception:
                pass

        # Save results
        results_dir = Path("reports/metrics")
        results_dir.mkdir(parents=True, exist_ok=True)
        test_results.to_csv(results_dir / "all_models_comparison.csv", index=False)
        logger.info(f"\nResults saved to {results_dir / 'all_models_comparison.csv'}")

        # Create visualizations - comparison figures
        figures_dir = Path("reports/figures/comparison")
        create_comparison_visualizations(test_results, figures_dir, logger)

        # Generate all report figures using integrated visualization module
        logger.info("\n" + "=" * 60)
        logger.info("GENERATING ALL REPORT FIGURES")
        logger.info("=" * 60)
        
        try:
            from visualization.model_performance import ModelPerformanceVisualizer
            visualizer = ModelPerformanceVisualizer(output_base="reports/figures")
            
            # Build model results dict for the visualizer
            model_results_dict = {}
            for name, result in all_results.items():
                model_results_dict[name] = {
                    'y_true': result['y_true'],
                    'y_pred': result['y_pred'],
                    'y_pred_proba': result['y_pred_proba'],
                }
            
            # Get best model for interpretation
            best_model_name = test_results.iloc[0]['Model']
            best_model_obj = all_results.get(best_model_name, {}).get('model', None)
            
            # Generate all figures
            visualizer.generate_all_figures(
                model_results=model_results_dict,
                best_model=best_model_obj,
                X=X_test,
                best_model_name=best_model_name,
                metrics_df=test_results,
            )
            
            logger.info("✓ All report figures generated successfully")
        except Exception as e:
            logger.warning(f"Could not generate all figures: {e}")
            import traceback
            traceback.print_exc()

        # Summary
        logger.info("\n" + "=" * 70)
        logger.info("SUMMARY")
        logger.info("=" * 70)
        
        best_model = test_results.iloc[0]
        logger.info(f"\n🏆 BEST MODEL: {best_model['Model']}")
        logger.info(f"   ROC-AUC: {best_model['ROC-AUC']:.4f}")
        logger.info(f"   F1-Score: {best_model['F1']:.4f}")
        logger.info(f"   Recall: {best_model['Recall']:.4f}")

        logger.info("\n📊 TOP 5 MODELS:")
        for idx, row in test_results.head(5).iterrows():
            logger.info(f"   {row['Model']}: ROC-AUC={row['ROC-AUC']:.4f}, F1={row['F1']:.4f}")

        # =====================================================================
        # SAVE ALL MODELS TO THEIR DIRECTORIES
        # =====================================================================
        logger.info("\n" + "=" * 70)
        logger.info("SAVING ALL MODELS")
        logger.info("=" * 70)
        
        try:
            saved_count = save_all_models(all_models, test_results, config, logger)
            logger.info(f"✓ Saved {saved_count} models to baseline/ and advanced/ directories")
        except Exception as e:
            logger.warning(f"Could not save all models: {e}")

        # =====================================================================
        # SAVE BEST MODEL AUTOMATICALLY
        # =====================================================================
        logger.info("\n" + "=" * 70)
        logger.info("SAVING BEST MODEL")
        logger.info("=" * 70)
        
        try:
            best_model_name = test_results.iloc[0]['Model']
            # Models are stored in all_models dict, not all_results
            best_model_obj = all_models.get(best_model_name, None)
            best_metrics = test_results.iloc[0].to_dict()
            
            if best_model_obj is not None:
                # Create model selector and save
                selector = ModelSelector()
                selector.add_model_results(
                    best_model_name, 
                    best_model_obj, 
                    {
                        "metrics": {
                            "accuracy": best_metrics.get('Accuracy', 0),
                            "precision": best_metrics.get('Precision', 0),
                            "recall": best_metrics.get('Recall', 0),
                            "f1_score": best_metrics.get('F1', 0),
                            "roc_auc": best_metrics.get('ROC-AUC', 0),
                            "pr_auc": best_metrics.get('PR-AUC', 0),
                        }
                    }
                )
                selector.best_model = best_model_obj
                selector.best_model_name = best_model_name
                selector.best_score = best_metrics.get('ROC-AUC', 0)
                
                # Save to best_model directory
                best_model_dir = Path(config["paths"]["models"]["best_model"])
                best_model_dir.mkdir(parents=True, exist_ok=True)
                
                # Remove old best model files
                for old_file in best_model_dir.glob("best_model.*"):
                    old_file.unlink()
                    logger.info(f"   Removed old file: {old_file.name}")
                
                model_path = selector.save_best_model(str(best_model_dir))
                logger.info(f"✓ Best model saved: {best_model_name}")
                logger.info(f"   Path: {model_path}")
                logger.info(f"   ROC-AUC: {best_metrics.get('ROC-AUC', 0):.4f}")
            else:
                logger.warning(f"Could not find model object for {best_model_name}")
        except Exception as e:
            logger.warning(f"Could not save best model: {e}")
            import traceback
            traceback.print_exc()

        logger.info("\n" + "=" * 70)
        logger.info("MODEL COMPARISON COMPLETE")
        logger.info("=" * 70)

        return test_results

    except Exception as e:
        logger.error(f"Model comparison failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
