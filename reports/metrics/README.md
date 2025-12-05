# 📋 Metrics Directory

This folder contains numerical performance metrics exported from model training and evaluation. These files enable automated monitoring, CI/CD validation, and data-driven model selection.

---

## 📄 Available Files

### 1. `all_models_comparison.csv`
**Complete Model Comparison Dataset**

| Aspect | Description |
|--------|-------------|
| **Contents** | Full metrics for all 9 trained models |
| **Format** | CSV with models as rows, metrics as columns |
| **Use cases** | Detailed analysis, custom visualizations, automated reporting |
| **Updated** | After each training run |

**Columns Included:**

| Column | Description | Range |
|--------|-------------|-------|
| `model_name` | Model identifier | String |
| `accuracy` | Overall correctness | 0.0 - 1.0 |
| `precision` | Positive predictive value | 0.0 - 1.0 |
| `recall` | True positive rate (sensitivity) | 0.0 - 1.0 |
| `f1_score` | Harmonic mean of precision/recall | 0.0 - 1.0 |
| `roc_auc` | Area under ROC curve | 0.0 - 1.0 |
| `training_time` | Seconds to train | Float |
| `n_features` | Number of input features | Integer |

**Sample Content:**
```csv
model_name,accuracy,precision,recall,f1_score,roc_auc,training_time
Logistic Regression,0.7395,0.5060,0.7914,0.6173,0.8417,0.50
MLP Neural Network,0.7722,0.5528,0.6310,0.5892,0.8411,3.20
Random Forest,0.7658,0.5423,0.7540,0.6309,0.8407,2.10
CatBoost,0.7388,0.5051,0.8021,0.6198,0.8403,3.20
LightGBM,0.7630,0.5386,0.7460,0.6256,0.8357,1.50
Voting Ensemble,0.7587,0.5351,0.7273,0.6168,0.8332,4.80
XGBoost,0.7672,0.5477,0.7059,0.6168,0.8209,2.30
SVM,0.7417,0.5086,0.7914,0.6192,0.7962,4.50
Decision Tree,0.7040,0.4634,0.7273,0.5661,0.7573,0.30
```

*Last updated: December 2024*

---

### 2. `model_comparison.csv`
**Summary Comparison Table**

| Aspect | Description |
|--------|-------------|
| **Contents** | Condensed comparison of top-performing models |
| **Format** | CSV optimized for quick reference |
| **Use cases** | Dashboards, quick lookups, documentation |
| **Key metrics** | ROC-AUC, F1-Score, Recall, Precision |

---

## 📊 Metric Definitions

### Classification Metrics

| Metric | Formula | What It Measures |
|--------|---------|------------------|
| **Accuracy** | (TP + TN) / Total | Overall correctness |
| **Precision** | TP / (TP + FP) | Of predicted churners, how many actually churned |
| **Recall** | TP / (TP + FN) | Of actual churners, how many did we catch |
| **F1-Score** | 2 × (P × R) / (P + R) | Balance between precision and recall |
| **ROC-AUC** | Area under ROC curve | Overall discrimination ability |

### Confusion Matrix Reference
```
                    Predicted
                 No      Yes
              ┌──────┬──────┐
Actual   No   │  TN  │  FP  │  ← Precision denominator
              ├──────┼──────┤
         Yes  │  FN  │  TP  │  ← Recall denominator
              └──────┴──────┘
                        ↑
                    Precision
```

---

## 🎯 Using Metrics for Model Selection

### Decision Framework

| Priority | Optimize For | Threshold |
|----------|--------------|-----------|
| **Minimize missed churners** | High Recall | >0.75 |
| **Minimize false alarms** | High Precision | >0.60 |
| **Balanced approach** | F1-Score | >0.60 |
| **Overall performance** | ROC-AUC | >0.80 |

### Business Context Mapping

| Business Scenario | Primary Metric | Why |
|-------------------|----------------|-----|
| Limited retention budget | **Precision** | Only contact high-confidence churners |
| High customer value | **Recall** | Can't afford to miss any churners |
| Balanced resources | **F1-Score** | Balance between cost and coverage |
| Model comparison | **ROC-AUC** | Threshold-independent ranking |

---

## 🔄 Automated Usage

### CI/CD Integration
```python
# In GitHub Actions workflow
import pandas as pd

metrics = pd.read_csv('reports/metrics/all_models_comparison.csv')
best_model = metrics.loc[metrics['roc_auc'].idxmax()]

# Validation gate
if best_model['roc_auc'] < 0.75:
    raise ValueError(f"Model performance below threshold: {best_model['roc_auc']}")
```

### Monitoring Dashboard Query
```python
import pandas as pd

# Load latest metrics
df = pd.read_csv('reports/metrics/all_models_comparison.csv')

# Quick summary
print(f"Best Model: {df.loc[df['roc_auc'].idxmax(), 'model_name']}")
print(f"Best ROC-AUC: {df['roc_auc'].max():.4f}")
print(f"Average F1: {df['f1_score'].mean():.4f}")
```

### Export to BI Tools
```sql
-- Example: Load into database for Tableau/PowerBI
COPY model_metrics FROM 'reports/metrics/all_models_comparison.csv' 
WITH CSV HEADER;
```

---

## 📈 Tracking Model Improvement

### Version Comparison
```python
import pandas as pd

# Compare current vs. previous version
current = pd.read_csv('reports/metrics/all_models_comparison.csv')
previous = pd.read_csv('reports/metrics/all_models_comparison_v1.csv')

improvement = current['roc_auc'].max() - previous['roc_auc'].max()
print(f"ROC-AUC improvement: {improvement:+.4f}")
```

### Recommended Thresholds for Alerts

| Metric | Warning | Critical |
|--------|---------|----------|
| ROC-AUC | < 0.80 | < 0.70 |
| Recall | < 0.70 | < 0.60 |
| F1-Score | < 0.55 | < 0.45 |

---

## 🔧 Regenerating Metrics Files

```bash
# Full pipeline regeneration
python src/train_pipeline.py

# Comparison only
python src/compare_all_models.py

# Export specific format
python -c "
from src.models.model_selection import ModelEvaluator
evaluator = ModelEvaluator()
evaluator.export_metrics('reports/metrics/', format='csv')
"
```
