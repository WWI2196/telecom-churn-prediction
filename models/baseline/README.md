# Baseline Models Directory

This directory stores trained baseline/classic ML models used in the churn prediction pipeline.

---

## 🤖 Models in This Category

| Model | File Extension | Best Use Case | Performance (ROC-AUC) |
|-------|----------------|---------------|:---------------------:|
| **Logistic Regression** | `.pkl` | Interpretable baseline, linear relationships | **0.8453** 🥇 |
| **Random Forest** | `.pkl` | Robust ensemble, feature importance | 0.8432 🥈 |
| **SVM** | `.pkl` | Complex boundaries, smaller datasets | 0.8308 |
| **Decision Tree** | `.pkl` | Quick explanations, rule extraction | 0.7845 |

*Last updated: December 2025*

---

## 📁 Expected Files

```
baseline/
├── logistic_regression.pkl           # Trained LR model
├── logistic_regression_metadata.json # Hyperparameters, metrics
├── decision_tree.pkl
├── decision_tree_metadata.json
├── random_forest.pkl
├── random_forest_metadata.json
├── svm.pkl
├── svm_metadata.json
└── README.md
```

---

## 📊 Model Details

### Logistic Regression 🥇
| Aspect | Details |
|--------|---------|
| **Best For** | Highly interpretable predictions, regulatory compliance |
| **Strengths** | Fastest training, coefficient interpretation, probability calibration |
| **Weaknesses** | Assumes linear relationships |
| **Key Parameters** | `C=1.0`, `solver='lbfgs'`, `max_iter=5000` (with data scaling) |

### Random Forest 🥈
| Aspect | Details |
|--------|---------|
| **Best For** | Robust predictions, feature importance |
| **Strengths** | Handles missing values, reduces overfitting |
| **Weaknesses** | Slower than single trees, less interpretable |
| **Key Parameters** | `n_estimators=100`, `max_depth=10` |

### Decision Tree
| Aspect | Details |
|--------|---------|
| **Best For** | Rule extraction, quick prototyping |
| **Strengths** | Human-readable rules, handles non-linear patterns |
| **Weaknesses** | Prone to overfitting, unstable |
| **Key Parameters** | `max_depth=10`, `min_samples_split=20` |

### SVM (Support Vector Machine)
| Aspect | Details |
|--------|---------|
| **Best For** | Complex decision boundaries |
| **Strengths** | Works well in high dimensions, kernel flexibility |
| **Weaknesses** | Slow on large datasets, memory intensive |
| **Key Parameters** | `kernel='rbf'`, `C=1.0`, `gamma='scale'` |

---

## 🔧 Usage Examples

### Loading a Baseline Model
```python
import joblib
import pandas as pd

# Load the trained model
model = joblib.load('models/baseline/logistic_regression.pkl')

# Load metadata
import json
with open('models/baseline/logistic_regression_metadata.json') as f:
    metadata = json.load(f)

print(f"Model trained on: {metadata['training_date']}")
print(f"ROC-AUC: {metadata['metrics']['roc_auc']}")

# Make predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]
```

### Feature Importance (Logistic Regression)
```python
import pandas as pd

# Get coefficients
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'coefficient': model.coef_[0]
}).sort_values('coefficient', ascending=False)

print("Top 5 churn indicators:")
print(feature_importance.head())
```

---

## 📈 When to Choose Baseline Models

| Scenario | Recommended Model |
|----------|-------------------|
| Need to explain predictions to regulators | Logistic Regression |
| Quick prototype for stakeholders | Decision Tree |
| Production with moderate complexity | Random Forest |
| High-dimensional data with clear margins | SVM |

---

## 🔄 Retraining

```bash
# Retrain all baseline models
python src/train_pipeline.py --models baseline

# Retrain specific model
python src/models/baseline_models.py --model logistic_regression
```
