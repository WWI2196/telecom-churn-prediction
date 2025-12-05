# Models Directory

This directory contains all trained models for the Telco Customer Churn Prediction pipeline.

---

## Table of Contents

- [Directory Structure](#directory-structure)
- [Model Performance Summary](#model-performance-summary)
- [Model Comparison Charts](#model-comparison-charts)
- [Model Categories](#model-categories)
- [Usage Guide](#usage-guide)
- [Model Selection Guide](#model-selection-guide)

---

## Directory Structure

```
models/
├── baseline/           # Classic ML models (LR, DT, RF, SVM)
├── advanced/           # Boosting and DL models (XGBoost, LightGBM, CatBoost, MLP)
├── best_model/         # Production-ready model for deployment
└── README.md
```

---

## Model Performance Summary

### All 9 Models Ranked by ROC-AUC

| Rank | Model | Category | ROC-AUC | F1-Score | Status |
|:----:|-------|----------|:-------:|:--------:|--------|
| 1 | Logistic Regression | Baseline | 0.8417 | 0.6173 | Production |
| 2 | MLP Neural Network | Advanced | 0.8411 | 0.5892 | Available |
| 3 | Random Forest | Baseline | 0.8407 | 0.6309 | Available |
| 4 | CatBoost | Advanced | 0.8403 | 0.6198 | Available |
| 5 | LightGBM | Advanced | 0.8357 | 0.6256 | Available |
| 6 | Voting Ensemble | Advanced | 0.8332 | 0.6168 | Available |
| 7 | XGBoost | Advanced | 0.8209 | 0.6168 | Available |
| 8 | SVM | Baseline | 0.7962 | 0.6192 | Available |
| 9 | Decision Tree | Baseline | 0.7573 | 0.5661 | Baseline only |

---

## Model Comparison Charts

### ROC-AUC Comparison

```mermaid
xychart-beta
    title "Model ROC-AUC Scores"
    x-axis ["LR", "MLP", "RF", "CatBoost", "LGBM", "Voting", "XGB", "SVM", "DT"]
    y-axis "ROC-AUC" 0.70 --> 0.90
    bar [0.8417, 0.8411, 0.8407, 0.8403, 0.8357, 0.8332, 0.8209, 0.7962, 0.7573]
```

### F1-Score Comparison

```mermaid
xychart-beta
    title "Model F1-Scores"
    x-axis ["LR", "MLP", "RF", "CatBoost", "LGBM", "Voting", "XGB", "SVM", "DT"]
    y-axis "F1-Score" 0.50 --> 0.70
    bar [0.6173, 0.5892, 0.6309, 0.6198, 0.6256, 0.6168, 0.6168, 0.6192, 0.5661]
```

### Recall Comparison (Identifying Churners)

```mermaid
xychart-beta
    title "Model Recall Scores"
    x-axis ["LR", "MLP", "RF", "CatBoost", "LGBM", "Voting", "XGB", "SVM", "DT"]
    y-axis "Recall" 0.60 --> 0.85
    bar [0.7914, 0.6310, 0.7540, 0.8021, 0.7460, 0.7273, 0.7059, 0.7914, 0.7273]
```

### Precision vs Recall Trade-off

```mermaid
xychart-beta
    title "Precision vs Recall"
    x-axis ["LR", "MLP", "RF", "CatBoost", "LGBM", "Voting", "XGB", "SVM", "DT"]
    y-axis "Score" 0.40 --> 0.85
    bar [0.5060, 0.5528, 0.5423, 0.5051, 0.5386, 0.5351, 0.5477, 0.5086, 0.4634]
    line [0.7914, 0.6310, 0.7540, 0.8021, 0.7460, 0.7273, 0.7059, 0.7914, 0.7273]
```

---

## Model Categories

### Model Taxonomy

```mermaid
graph TB
    subgraph "Baseline Models"
        A[Logistic Regression<br/>Linear, Interpretable<br/>ROC-AUC: 0.8417]
        B[Decision Tree<br/>Rule-based<br/>ROC-AUC: 0.7573]
        C[Random Forest<br/>Ensemble of Trees<br/>ROC-AUC: 0.8407]
        D[SVM<br/>Margin-based<br/>ROC-AUC: 0.7962]
    end

    subgraph "Advanced Models"
        E[XGBoost<br/>Gradient Boosting<br/>ROC-AUC: 0.8209]
        F[LightGBM<br/>Fast Boosting<br/>ROC-AUC: 0.8357]
        G[CatBoost<br/>Categorical-native<br/>ROC-AUC: 0.8403]
        H[MLP<br/>Neural Network<br/>ROC-AUC: 0.8411]
        I[Voting Ensemble<br/>Combined<br/>ROC-AUC: 0.8332]
    end
```

### Baseline Models (/baseline/)

Classic machine learning algorithms known for interpretability.

```mermaid
flowchart LR
    subgraph "Baseline Models"
        A[Logistic Regression] --> A1[Best Overall<br/>ROC-AUC: 0.8417]
        B[Decision Tree] --> B1[Most Interpretable<br/>ROC-AUC: 0.7573]
        C[Random Forest] --> C1[Robust Ensemble<br/>ROC-AUC: 0.8407]
        D[SVM] --> D1[Complex Boundaries<br/>ROC-AUC: 0.7962]
    end
```

### Advanced Models (/advanced/)

State-of-the-art algorithms for maximum accuracy.

```mermaid
flowchart LR
    subgraph "Gradient Boosting"
        A[XGBoost] --> A1[Industry Standard]
        B[LightGBM] --> B1[Fastest Training]
        C[CatBoost] --> C1[Best for Categories]
    end
    
    subgraph "Deep Learning"
        D[MLP] --> D1[Complex Patterns]
    end
    
    subgraph "Ensembles"
        E[Voting] --> E1[Combined Strength]
    end
```

### Production Model (/best_model/)

The selected model for deployment (currently Logistic Regression).

```mermaid
flowchart TB
    A[Best Model Selection] --> B{Criteria}
    
    B --> C[Highest ROC-AUC]
    B --> D[Interpretability]
    B --> E[Inference Speed]
    B --> F[Stability]
    
    C --> G[Logistic Regression<br/>0.8417]
    D --> G
    E --> G
    F --> G
    
    G --> H[Production Deployment]
```

---

## Usage Guide

### Load Production Model

```python
import joblib

# Load the production model
model = joblib.load('models/best_model/logistic_regression.pkl')

# Load the scaler (required for prediction)
scaler = joblib.load('models/best_model/scaler.pkl')

# Prepare customer data
customer_data = preprocess(raw_customer_data)
scaled_data = scaler.transform(customer_data)

# Make prediction
prediction = model.predict(scaled_data)
probability = model.predict_proba(scaled_data)[:, 1]
```

### Load Any Model by Name

```python
import joblib
import xgboost as xgb

# Baseline models (sklearn)
lr_model = joblib.load('models/baseline/logistic_regression.pkl')
rf_model = joblib.load('models/baseline/random_forest.pkl')

# XGBoost model
xgb_model = xgb.XGBClassifier()
xgb_model.load_model('models/advanced/xgboost.json')

# LightGBM model
import lightgbm as lgb
lgb_model = lgb.Booster(model_file='models/advanced/lightgbm.txt')
```

### Model Loading Flow

```mermaid
flowchart TB
    A[Load Model File] --> B{Model Type}
    
    B -->|sklearn| C[joblib.load]
    B -->|XGBoost| D[xgb.load_model]
    B -->|LightGBM| E[lgb.Booster]
    B -->|CatBoost| F[cb.load_model]
    
    C --> G[Load Scaler]
    D --> G
    E --> G
    F --> G
    
    G --> H[Ready for Prediction]
```

---

## Model Selection Guide

### Decision Flowchart

```mermaid
flowchart TB
    A[Select Model] --> B{Priority?}
    
    B -->|Accuracy| C[Logistic Regression<br/>ROC-AUC: 0.8417]
    B -->|Interpretability| D[Logistic Regression<br/>Coefficient Analysis]
    B -->|Speed| E[Logistic Regression<br/>Less than 1ms inference]
    B -->|Categorical Data| F[CatBoost<br/>Native Handling]
    B -->|Robustness| G[Voting Ensemble<br/>Multiple Models]
    B -->|Recall| H[CatBoost<br/>Recall: 0.8021]
```

### Selection Matrix

| Your Priority | Recommended Model | Why |
|---------------|-------------------|-----|
| Highest accuracy | Logistic Regression | 0.8417 ROC-AUC, best overall |
| Interpretability | Logistic Regression | Coefficient explanations |
| Categorical features | CatBoost | Native handling without encoding |
| Fast inference | Logistic Regression | Less than 1ms per prediction |
| Robustness | Voting Ensemble | Multiple model consensus |
| Maximum recall | CatBoost | 0.8021 recall (catches most churners) |

### Trade-offs Visualization

```mermaid
quadrantChart
    title Model Trade-offs
    x-axis Low Interpretability --> High Interpretability
    y-axis Low Accuracy --> High Accuracy
    quadrant-1 Best Choice
    quadrant-2 Complex but Accurate
    quadrant-3 Avoid
    quadrant-4 Simple but Less Accurate
    Logistic Regression: [0.9, 0.85]
    Random Forest: [0.4, 0.84]
    XGBoost: [0.3, 0.82]
    Decision Tree: [0.95, 0.76]
    SVM: [0.5, 0.80]
    MLP: [0.2, 0.84]
```

---

## Model File Formats

| Model | Format | Size | Load Time |
|-------|--------|------|-----------|
| Logistic Regression | .pkl | ~50KB | ~10ms |
| Decision Tree | .pkl | ~100KB | ~15ms |
| Random Forest | .pkl | ~50MB | ~200ms |
| SVM | .pkl | ~20MB | ~100ms |
| XGBoost | .json | ~5MB | ~50ms |
| LightGBM | .txt | ~2MB | ~30ms |
| CatBoost | .cbm | ~10MB | ~80ms |
| MLP | .pkl | ~5MB | ~40ms |

---

## Feature Importance

### Top Features by Model

```mermaid
xychart-beta
    title "Top 5 Feature Importance (Logistic Regression Coefficients)"
    x-axis ["Contract-Tenure", "Tenure-Charge", "Fiber Optic", "Monthly", "E-Check"]
    y-axis "Importance" 0 --> 0.70
    bar [0.61, 0.24, 0.23, 0.21, 0.15]
```

### Feature Categories

```mermaid
mindmap
  root((Features))
    Contract
      Contract Type
      Tenure
      Contract-Tenure Interaction
    Financial
      Monthly Charges
      Total Charges
      Tenure-Charge Ratio
    Services
      Internet Service
      Phone Service
      Premium Add-ons
    Demographics
      Senior Citizen
      Partner
      Dependents
    Payment
      Payment Method
      Paperless Billing
```

---

## Performance Monitoring

### Metrics to Track

```mermaid
graph LR
    subgraph "Model Metrics"
        A[ROC-AUC]
        B[Precision]
        C[Recall]
        D[F1-Score]
    end
    
    subgraph "Operational Metrics"
        E[Inference Latency]
        F[Throughput]
        G[Memory Usage]
    end
    
    subgraph "Data Metrics"
        H[Feature Drift]
        I[Prediction Distribution]
        J[Data Quality]
    end
```

### When to Retrain

| Trigger | Threshold | Action |
|---------|-----------|--------|
| ROC-AUC drops | < 0.75 | Retrain immediately |
| Feature drift | PSI > 0.2 | Investigate and retrain |
| Weekly schedule | Every Sunday | Evaluate performance |
| Business request | Manual trigger | Full retraining |
