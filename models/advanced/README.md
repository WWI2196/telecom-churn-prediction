# Advanced Models Directory

This directory stores trained gradient boosting and deep learning models for churn prediction.

---

## 🚀 Models in This Category

| Model | File Extension | Best Use Case | Performance (ROC-AUC) |
|-------|----------------|---------------|:---------------------:|
| **CatBoost** | `.cbm` | Categorical features, production | **0.8437** 🥇 |
| **XGBoost** | `.pkl` | High accuracy, feature importance | 0.8345 |
| **LightGBM** | `.pkl` | Fast training, large datasets | 0.8326 |

*Note: MLP, Voting/Stacking Ensembles are trained during comparison but only saved to best_model/ if they win.*

*Last updated: December 2025*

---

## 📁 Expected Files

```
advanced/
├── xgboost.json                  # XGBoost model
├── xgboost_metadata.json
├── lightgbm.pkl                  # LightGBM model
├── lightgbm_metadata.json
├── catboost.cbm                  # CatBoost native format
├── catboost_metadata.json
├── mlp_neural_network.pkl        # Scikit-learn MLP
├── mlp_metadata.json
├── voting_ensemble.pkl           # Voting classifier
├── voting_ensemble_metadata.json
├── stacking_ensemble.pkl         # Stacking classifier
├── stacking_ensemble_metadata.json
└── README.md
```

---

## 📊 Model Details

### CatBoost 🥉 (Categorical Boosting)
| Aspect | Details |
|--------|---------|
| **Best For** | Datasets with many categorical features |
| **Strengths** | Native categorical handling, no encoding needed, robust |
| **Weaknesses** | Slower training than LightGBM |
| **Key Parameters** | `iterations=100`, `depth=6`, `learning_rate=0.1` |

### XGBoost (Extreme Gradient Boosting)
| Aspect | Details |
|--------|---------|
| **Best For** | Structured/tabular data, Kaggle-style competitions |
| **Strengths** | Regularization, handles missing values, parallel training |
| **Weaknesses** | Sensitive to hyperparameters, requires tuning |
| **Key Parameters** | `max_depth=6`, `learning_rate=0.1`, `n_estimators=100` |

### LightGBM
| Aspect | Details |
|--------|---------|
| **Best For** | Large datasets (>100K rows), fast iteration |
| **Strengths** | Fastest boosting, low memory, leaf-wise growth |
| **Weaknesses** | Can overfit on small data |
| **Key Parameters** | `num_leaves=31`, `learning_rate=0.05`, `n_estimators=100` |

### MLP Neural Network
| Aspect | Details |
|--------|---------|
| **Best For** | Data with many categorical features (like Telco data) |
| **Strengths** | Native categorical handling, robust to overfitting |
| **Weaknesses** | Slower than LightGBM |
| **Key Parameters** | `depth=6`, `learning_rate=0.1`, `iterations=500` |

### MLP Neural Network
| Aspect | Details |
|--------|---------|
| **Best For** | Complex non-linear patterns |
| **Strengths** | Can model any function, flexible architecture |
| **Weaknesses** | Requires more data, harder to interpret |
| **Architecture** | `(128, 64, 32)` hidden layers, ReLU activation |

### Voting Ensemble 🥈
| Aspect | Details |
|--------|---------|
| **Best For** | Maximum robustness, production systems |
| **Strengths** | Combines multiple models, reduces variance |
| **Weaknesses** | Slower inference, complex deployment |
| **Base Models** | LR, RF, XGBoost, CatBoost (soft voting) |

---

## 🔧 Usage Examples

### Loading XGBoost
```python
import xgboost as xgb

# Native XGBoost format
booster = xgb.Booster()
booster.load_model('models/advanced/xgboost.json')

# Or sklearn wrapper
model = xgb.XGBClassifier()
model.load_model('models/advanced/xgboost.json')

# Predictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
```

### Loading LightGBM
```python
import lightgbm as lgb
import joblib

# Load scikit-learn wrapper
model = joblib.load('models/advanced/lightgbm.pkl')

# Or native format
booster = lgb.Booster(model_file='models/advanced/lightgbm.txt')
```

### Loading CatBoost
```python
from catboost import CatBoostClassifier

model = CatBoostClassifier()
model.load_model('models/advanced/catboost.cbm')

# CatBoost handles categorical features automatically
predictions = model.predict(X_test)
```

### Loading Ensemble Models
```python
import joblib

# Voting ensemble
voting_model = joblib.load('models/advanced/voting_ensemble.pkl')
predictions = voting_model.predict(X_test)

# Get probability from ensemble
probas = voting_model.predict_proba(X_test)[:, 1]
```

---

## 📈 Performance Comparison

| Model | ROC-AUC | Precision | Recall | F1-Score | Training Time |
|-------|:-------:|:---------:|:------:|:--------:|:-------------:|
| CatBoost | 0.8437 | 0.5051 | 0.8021 | 0.6198 | ~8s |
| XGBoost | 0.8345 | 0.5477 | 0.7059 | 0.6168 | ~4s |
| LightGBM | 0.8326 | 0.5386 | 0.7460 | 0.6256 | ~3s |
| MLP | 0.8276 | 0.6104 | 0.5027 | 0.5513 | ~12s |
| Voting | **0.8446** | **0.6246** | 0.5829 | 0.6030 | ~15s |

---

## 🎯 Model Selection Guide

| If You Need... | Choose |
|----------------|--------|
| Best overall accuracy | Voting Ensemble |
| Best categorical handling | CatBoost |
| Fastest training | LightGBM |
| Feature importance | XGBoost |
| Complex pattern detection | MLP |

---

## 🔄 Retraining

```bash
# Retrain all advanced models
python src/train_pipeline.py --models advanced

# Retrain with hyperparameter optimization
python src/train_pipeline.py --models advanced --hpo

# Retrain specific model
python src/models/advanced_models.py --model catboost
```
