# 🏆 Best Model Directory

This directory contains the production-ready model selected for deployment. Currently, **Logistic Regression** is the best-performing model with the highest ROC-AUC score.

---

## 📊 Current Best Model: Logistic Regression

| Metric | Score |
|--------|:-----:|
| **ROC-AUC** | 0.8453 🥇 |
| **Accuracy** | 0.7395 |
| **Precision** | 0.5060 |
| **Recall** | 0.7914 |
| **F1-Score** | 0.6173 |
| **PR-AUC** | 0.6442 |

*Last updated: December 2025*

---

## 📁 Files

| File | Description |
|------|-------------|
| `best_model.pkl` | Serialized production model (Scikit-learn Pickle format) |
| `best_model_metadata.json` | Training metadata, hyperparameters, and performance metrics |

---

## 🔧 Usage

### Loading the Production Model
```python
import joblib
import json

# Load model
model = joblib.load('models/best_model/best_model.pkl')

# Load metadata
with open('models/best_model/best_model_metadata.json') as f:
    metadata = json.load(f)

print(f"Model: {metadata['model_name']}")
print(f"Trained: {metadata['timestamp']}")
print(f"ROC-AUC: {metadata['metrics']['roc_auc']}")
```

### Making Predictions
```python
import pandas as pd

# Load preprocessed data
customer_data = pd.read_csv('data/processed/new_customers.csv')

# Predict churn probability
churn_probability = model.predict_proba(customer_data)[:, 1]

# Binary prediction (default threshold 0.5)
churn_prediction = model.predict(customer_data)

# Custom threshold for business needs
threshold = 0.4  # More aggressive - catch more churners
churn_prediction_aggressive = (churn_probability >= threshold).astype(int)
```

---

## 📋 Model Selection History

| Version | Model | ROC-AUC | Selected Date | Reason |
|---------|-------|:-------:|---------------|--------|
| v1.0 | CatBoost | 0.8437 | Initial | Best boosting model |
| **v2.0** | **Logistic Regression** | **0.8453** | Current | Highest ROC-AUC, interpretable |

---

## 🎯 Why This Model?

### Selection Criteria
1. **Highest ROC-AUC (0.8453)**: Best overall discrimination
2. **High Recall (0.7914)**: Catches 79% of actual churners
3. **Interpretable**: Coefficient-based explanations
4. **Fast Inference**: Sub-millisecond predictions
5. **Stable**: Consistent performance across validation sets

### Trade-offs Accepted
- Lower precision (0.5060) means more false positives
- But for retention campaigns, catching churners is priority

---

## 🔄 Updating the Best Model

When a better model is found:

```bash
# Automated selection during training
python src/train_pipeline.py --update-best

# Manual update
python -c "
from src.models.model_selection import update_best_model
update_best_model('new_model.pkl', metrics={'roc_auc': 0.86})
"
```

### CI/CD Validation Gate
```yaml
# In GitHub Actions
- name: Validate model performance
  run: |
    python -c "
    import json
    with open('models/best_model/best_model_metadata.json') as f:
        m = json.load(f)
    assert m['metrics']['roc_auc'] >= 0.75, 'Model below threshold'
    "
```

---

## 📈 Model Monitoring

The production model is monitored for:

| Metric | Alert Threshold | Current Status |
|--------|-----------------|----------------|
| ROC-AUC | < 0.75 | ✅ Healthy (0.8453) |
| Recall | < 0.60 | ✅ Healthy (0.7914) |
| Prediction Volume | < 10/hour | ✅ Monitoring |
| Data Drift | KS > 0.3 | ✅ No drift |

See `src/monitoring/` for drift detection and performance tracking.
