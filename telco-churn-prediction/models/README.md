#  Models Directory

This directory contains all trained models for the Telco Customer Churn Prediction pipeline.

---

##  Directory Structure

```
models/
├── baseline/           # Classic ML models (LR, DT, RF, SVM)
├── advanced/           # Boosting & DL models (XGBoost, LightGBM, CatBoost, MLP, Ensembles)
├── best_model/         # Production-ready model for deployment
└── README.md
```

---

## Model Performance Summary (All 9 Models)

| Rank | Model | Category | ROC-AUC | F1-Score | Status |
|:----:|-------|----------|:-------:|:--------:|--------|
| 1 | **Logistic Regression** | Baseline | **0.8417** | 0.6173 | Production |
| 2 | MLP Neural Network | Advanced | 0.8411 | 0.5892 | Available |
| 3 | Random Forest | Baseline | 0.8407 | 0.6309 | Available |
| 4 | CatBoost | Advanced | 0.8403 | 0.6198 | Available |
| 5 | LightGBM | Advanced | 0.8357 | 0.6256 | Available |
| 6 | Voting Ensemble | Advanced | 0.8332 | 0.6168 | Available |
| 7 | XGBoost | Advanced | 0.8209 | 0.6168 | Available |
| 8 | SVM | Baseline | 0.7962 | 0.6192 | Available |
| 9 | Decision Tree | Baseline | 0.7573 | 0.5661 | Baseline only |

*Last updated: December 2024*

---

##  Folder Details

### `/baseline/` - Classic ML Models
Traditional machine learning algorithms known for interpretability.
- **Logistic Regression**  - Best overall performer!
- **Decision Tree** - Explainable rules
- **Random Forest**  - Robust ensemble
- **SVM** - Complex boundaries

### `/advanced/` - Boosting & Deep Learning
State-of-the-art algorithms for maximum accuracy.
- **XGBoost** - Industry standard
- **LightGBM** - Fastest training
- **CatBoost**  - Best for categorical data
- **MLP Neural Network** - Deep learning
- **Voting Ensemble** - Combined strength
- **Stacking Ensemble** - Meta-learning

### `/best_model/` - Production Model
The selected model for deployment (currently Logistic Regression).
- Optimized for inference
- Includes metadata and metrics
- Used by API and dashboard

---

##  Quick Usage

### Load Production Model
```python
from sklearn.linear_model import LogisticRegression
import joblib

model = joblib.load('models/best_model/logistic_regression.pkl')
prediction = model.predict(customer_data)
```

### Load Any Model by Name
```python
import joblib

# Baseline models
lr_model = joblib.load('models/baseline/logistic_regression.pkl')

# Advanced models
import xgboost as xgb
xgb_model = xgb.XGBClassifier()
xgb_model.load_model('models/advanced/xgboost.json')
```

---

##  Model Selection Guide

| Your Priority | Recommended Model | Why |
|---------------|-------------------|-----|
| Highest accuracy | Logistic Regression | 0.8417 ROC-AUC |
| Interpretability | Logistic Regression | Coefficient explanations |
| Categorical features | CatBoost | Native handling |
| Fast inference | Logistic Regression | <1ms per prediction |
| Robustness | Voting Ensemble | Multiple model consensus |

---

##  Key Insights

### Surprising Finding 
**Logistic Regression beat all boosting models!**

This happened because:
1. Engineered features (like `contract_tenure_interaction`) linearized relationships
2. High feature quality from careful preprocessing
3. Regularization prevented overfitting
4. Simpler model generalized better on 7,043 samples

### Model Complexity vs. Performance
```
Performance (ROC-AUC)
    │
0.85┤ ●LR      ●Voting ●CatBoost
    │              ●RF
0.83┤     ●XGB ●LightGBM ●SVM
    │                    ●MLP
0.80┤
    │
0.78┤              ●DT
    │
    └──────────────────────────── Complexity
       Low         Medium      High
```

---

##  Retraining All Models

```bash
# Full training pipeline
python src/train_pipeline.py

# With hyperparameter optimization
python src/train_pipeline.py --hpo

# Compare all models
python src/compare_all_models.py
```

---

##  Model Versioning

Models are versioned by training date:
- Metadata files contain `training_date`
- Old models archived in `models/archive/`
- Best model automatically updated when performance improves
