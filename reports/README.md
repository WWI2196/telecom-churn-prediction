# 📊 Reports Directory

This directory contains all generated reports, visualizations, and metrics from the churn prediction pipeline.

## Latest Results Summary

> **Best Model: Logistic Regression** — ROC-AUC: **84.17%**

| Model | ROC-AUC | Accuracy |
|-------|:-------:|:--------:|
| Logistic Regression | 0.8417 | 0.7395 |
| MLP Neural Network | 0.8411 | 0.7722 |
| Random Forest | 0.8407 | 0.7658 |
| CatBoost | 0.8403 | 0.7388 |
| LightGBM | 0.8357 | 0.7630 |
| Voting Ensemble | 0.8332 | 0.7587 |
| XGBoost | 0.8209 | 0.7672 |
| SVM | 0.7962 | 0.7417 |
| Decision Tree | 0.7573 | 0.7040 |

*Last updated: December 2024*

## Directory Structure

```
reports/
├── figures/                    # All visualizations
│   ├── comparison/            # Model comparison charts
│   ├── evaluation/            # Individual model evaluation
│   ├── interpretation/        # SHAP & explainability plots
│   └── performance/           # Performance metric visualizations
│
└── metrics/                   # Numerical results (CSV/JSON)
    ├── all_models_comparison.csv
    └── model_comparison.csv
```

## 📈 Figures Overview

### `/figures/comparison/` - Model Comparison Visualizations
Charts comparing all 9 trained models side-by-side to identify the best performer.

### `/figures/evaluation/` - Model Evaluation Plots  
Detailed performance analysis for individual models (currently Logistic Regression as best model).

### `/figures/interpretation/` - Model Interpretability
SHAP-based explanations showing which features drive predictions.

### `/figures/performance/` - Aggregate Performance Charts
Multi-model performance curves and business-focused metrics.

## 📋 Metrics Overview

### `all_models_comparison.csv`
Complete comparison table of all 9 models with metrics:
- ROC-AUC, Accuracy, Precision, Recall, F1-Score
- Training time, model parameters

### `model_comparison.csv`
Summary comparison of top-performing models for quick reference.

---

## How to Regenerate Reports

```bash
# Full pipeline (generates all reports)
python src/train_pipeline.py

# Model comparison only
python src/compare_all_models.py

# Regenerate figures only
python -c "from src.visualization.model_performance import regenerate_all_report_figures; regenerate_all_report_figures()"
```

## Report Usage

| Report Type | Best For |
|-------------|----------|
| Comparison charts | Stakeholder presentations, model selection |
| Evaluation plots | Technical deep-dives, debugging |
| SHAP plots | Explaining predictions to business users |
| Performance curves | Model validation, threshold tuning |
| Metrics CSV | Automated monitoring, CI/CD validation |
