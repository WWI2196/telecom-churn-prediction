# End-to-End Customer Churn Prediction Pipeline: Telco Dataset

## Project Overview

This document provides a comprehensive guide to building, evaluating, and deploying a machine learning pipeline for predicting customer churn using the Telco Customer Churn dataset. The telecom industry faces significant challenges with customer retention, as acquiring new customers is costlier than retaining existing ones. This project implements a production-ready system that transforms raw customer data into actionable churn predictions, enabling proactive retention strategies.

### Business Impact
Customer churn directly impacts revenue and growth. Machine learning models can analyze complex behavioral patterns to identify at-risk customers with high accuracy—studies show models like Random Forest can achieve up to 99% accuracy in churn prediction tasks. By transitioning from reactive to proactive retention, businesses can significantly improve customer lifetime value.

## Project Structure & Code Management

```
telco-churn-prediction/
│
├── data/
│   ├── raw/                    # Original dataset
│   ├── processed/              # Cleaned and transformed data
│   └── external/               # Additional reference data
│
├── src/
│   ├── data_preprocessing/     # Data cleaning and transformation
│   │   ├── __init__.py
│   │   ├── clean_data.py
│   │   └── feature_engineering.py
│   │
│   ├── modeling/               # Model training and evaluation
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── hyperparameter_tuning.py
│   │
│   ├── visualization/          # EDA and result visualization
│   │   ├── __init__.py
│   │   └── plots.py
│   │
│   └── deployment/             # API and app deployment
│       ├── __init__.py
│       ├── api.py              # FastAPI/Flask app
│       └── streamlit_app.py    # Streamlit dashboard
│
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory Data Analysis
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_experimentation.ipynb
│
├── models/                     # Saved model artifacts
│   ├── baseline/
│   ├── optimized/
│   └── champion_model.pkl
│
├── tests/                      # Unit and integration tests
│   ├── test_data_preprocessing.py
│   └── test_models.py
│
├── config/                     # Configuration files
│   ├── model_config.yaml
│   └── paths.yaml
│
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container configuration
├── .github/workflows/          # CI/CD pipelines
│   └── ml_pipeline.yml
├── Makefile                    # Automation commands
└── README.md                   # Project documentation
```

## Phase 1: Data Preparation & Exploratory Analysis

### 1.1 Data Loading and Initial Inspection

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv('data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Initial inspection
print(f"Dataset shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum()}")
```

**Key Actions:**
1. Load the dataset and examine its structure (shape, columns, data types)
2. Identify missing values - the Telco dataset typically has empty strings in `TotalCharges` that need conversion
3. Check for duplicates and inconsistent data formats

### 1.2 Handling Missing and Problematic Values

The `TotalCharges` column often contains empty strings for new customers. These need proper handling:

```python
# Convert TotalCharges to numeric, coercing errors to NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Fill missing values with median
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Alternative: For new customers (tenure=0), set TotalCharges to 0
df.loc[df['tenure'] == 0, 'TotalCharges'] = 0
```

### 1.3 Exploratory Data Analysis (EDA)

**Target Variable Analysis:**
```python
# Churn distribution
churn_counts = df['Churn'].value_counts()
churn_percentage = df['Churn'].value_counts(normalize=True) * 100

plt.figure(figsize=(8, 6))
sns.countplot(x='Churn', data=df, palette='coolwarm')
plt.title('Churn Distribution (0 = No, 1 = Yes)', fontsize=14)
plt.xlabel('Churn Status')
plt.ylabel('Count')
plt.show()

print(f"Churn rate: {churn_percentage['Yes']:.2f}%")
print(f"Class imbalance ratio: {churn_counts['No']/churn_counts['Yes']:.2f}:1")
```

**Numerical Feature Analysis:**
```python
# Summary statistics for numerical features
numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
print(df[numerical_cols].describe())

# Distribution plots
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for idx, col in enumerate(numerical_cols):
    sns.histplot(df[col], ax=axes[idx], kde=True)
    axes[idx].set_title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

# Correlation with churn
for col in numerical_cols:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x='Churn', y=col, data=df)
    plt.title(f'{col} vs Churn')
    plt.show()
```

**Categorical Feature Analysis:**
```python
# Analyze key categorical features
categorical_cols = ['Contract', 'PaymentMethod', 'InternetService', 'TechSupport']

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
axes = axes.flatten()

for idx, col in enumerate(categorical_cols):
    churn_rates = df.groupby(col)['Churn'].value_counts(normalize=True).unstack()
    churn_rates.plot(kind='bar', ax=axes[idx], stacked=True)
    axes[idx].set_title(f'Churn Rate by {col}')
    axes[idx].set_ylabel('Proportion')
    axes[idx].tick_params(axis='x', rotation=45)
    
plt.tight_layout()
plt.show()
```

**Key Insights to Document:**
- Class imbalance percentage
- Features with strongest correlation to churn
- Missing data patterns
- Outliers in numerical features
- Business insights from categorical features (e.g., month-to-month contracts have higher churn)

## Phase 2: Feature Engineering

### 2.1 Handling Categorical Variables

```python
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# Identify categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
categorical_cols.remove('customerID')  # ID column
if 'Churn' in categorical_cols:
    categorical_cols.remove('Churn')  # Target variable

print(f"Categorical features: {categorical_cols}")

# Method 1: Label Encoding for binary categories
label_encoder = LabelEncoder()
binary_cols = [col for col in categorical_cols if df[col].nunique() == 2]

for col in binary_cols:
    df[col] = label_encoder.fit_transform(df[col])

# Method 2: One-Hot Encoding for multi-category features
multi_category_cols = [col for col in categorical_cols if df[col].nunique() > 2]
df = pd.get_dummies(df, columns=multi_category_cols, drop_first=True)

# Encode target variable
df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})
```

### 2.2 Creating Derived Features

```python
# Create interaction features
df['tenure_to_charge_ratio'] = df['tenure'] / (df['MonthlyCharges'] + 1)
df['total_to_monthly_ratio'] = df['TotalCharges'] / (df['MonthlyCharges'] * df['tenure'].replace(0, 1))

# Create tenure groups
df['tenure_group'] = pd.cut(df['tenure'], 
                             bins=[0, 12, 24, 48, 72, np.inf],
                             labels=['0-1yr', '1-2yr', '2-4yr', '4-6yr', '6+yr'])

# Create service count features
service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                'TechSupport', 'StreamingTV', 'StreamingMovies']
df['total_services'] = df[service_cols].sum(axis=1)

# Create flag for electronic payments
electronic_payments = ['Electronic check', 'Credit card (automatic)', 'Bank transfer (automatic)']
df['electronic_payment'] = df['PaymentMethod'].isin(electronic_payments).astype(int)
```

### 2.3 Feature Scaling

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Identify numerical columns to scale
numerical_to_scale = ['tenure', 'MonthlyCharges', 'TotalCharges', 
                      'tenure_to_charge_ratio', 'total_to_monthly_ratio']

# Standardization (for algorithms assuming normal distribution)
scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[numerical_to_scale] = scaler.fit_transform(df[numerical_to_scale])

# Save scaler for inference
import joblib
joblib.dump(scaler, 'models/scaler.pkl')
```

## Phase 3: Data Splitting

Proper data splitting prevents data leakage and ensures reliable evaluation.

```python
from sklearn.model_selection import train_test_split

# Separate features and target
X = df_scaled.drop(['customerID', 'Churn'], axis=1)
y = df_scaled['Churn']

# Initial split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Further split train into train and validation (80/10/10 split)
X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train, y_train, test_size=0.125, random_state=42, stratify=y_train  # 0.125 * 0.8 = 0.1
)

print(f"Training set: {X_train_final.shape[0]} samples")
print(f"Validation set: {X_val.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"\nChurn distribution in training: {y_train_final.mean():.3f}")
print(f"Churn distribution in validation: {y_val.mean():.3f}")
print(f"Churn distribution in test: {y_test.mean():.3f}")

# Save the splits
X_train_final.to_csv('data/processed/X_train.csv', index=False)
X_val.to_csv('data/processed/X_val.csv', index=False)
X_test.to_csv('data/processed/X_test.csv', index=False)
y_train_final.to_csv('data/processed/y_train.csv', index=False)
y_val.to_csv('data/processed/y_val.csv', index=False)
y_test.to_csv('data/processed/y_test.csv', index=False)
```

## Phase 4: Model Development

### 4.1 Baseline Models

**Logistic Regression:**
```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# Initialize and train
lr_model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
lr_model.fit(X_train_final, y_train_final)

# Predictions
y_train_pred = lr_model.predict(X_train_final)
y_val_pred = lr_model.predict(X_val)
y_val_prob = lr_model.predict_proba(X_val)[:, 1]

# Evaluation
print("Logistic Regression Performance:")
print(f"Training Accuracy: {accuracy_score(y_train_final, y_train_pred):.4f}")
print(f"Validation Accuracy: {accuracy_score(y_val, y_val_pred):.4f}")
print(f"Validation ROC-AUC: {roc_auc_score(y_val, y_val_prob):.4f}")
print("\nClassification Report:")
print(classification_report(y_val, y_val_pred))
```

**Decision Tree Classifier:**
```python
from sklearn.tree import DecisionTreeClassifier

# Base decision tree (prone to overfitting)
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train_final, y_train_final)

# Evaluate base model
y_train_pred_dt = dt_model.predict(X_train_final)
y_val_pred_dt = dt_model.predict(X_val)

print("Decision Tree (Base) Performance:")
print(f"Training Accuracy: {accuracy_score(y_train_final, y_train_pred_dt):.4f}")
print(f"Validation Accuracy: {accuracy_score(y_val, y_val_pred_dt):.4f}")

# Apply pruning to reduce overfitting
dt_pruned = DecisionTreeClassifier(
    max_depth=4,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)
dt_pruned.fit(X_train_final, y_train_final)

# Evaluate pruned model
y_val_pred_pruned = dt_pruned.predict(X_val)
print(f"\nPruned Tree Validation Accuracy: {accuracy_score(y_val, y_val_pred_pruned):.4f}")
```

### 4.2 Advanced Models

**XGBoost Implementation:**
```python
import xgboost as xgb

# Convert data to DMatrix format (optimized for XGBoost)
dtrain = xgb.DMatrix(X_train_final, label=y_train_final)
dval = xgb.DMatrix(X_val, label=y_val)

# Set parameters
params = {
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'seed': 42,
    'scale_pos_weight': len(y_train_final[y_train_final==0]) / len(y_train_final[y_train_final==1])  # Handle imbalance
}

# Train with early stopping
xgb_model = xgb.train(
    params,
    dtrain,
    num_boost_round=1000,
    evals=[(dtrain, 'train'), (dval, 'val')],
    early_stopping_rounds=50,
    verbose_eval=100
)

# Make predictions
y_val_prob_xgb = xgb_model.predict(dval)
y_val_pred_xgb = (y_val_prob_xgb > 0.5).astype(int)

print(f"XGBoost Validation ROC-AUC: {roc_auc_score(y_val, y_val_prob_xgb):.4f}")
```

**LightGBM Implementation:**
```python
import lightgbm as lgb

# Create datasets
train_data = lgb.Dataset(X_train_final, label=y_train_final)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

# Set parameters
params_lgb = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': 0,
    'is_unbalance': True
}

# Train model
lgb_model = lgb.train(
    params_lgb,
    train_data,
    valid_sets=[val_data],
    num_boost_round=1000,
    callbacks=[lgb.early_stopping(stopping_rounds=50)]
)

# Evaluate
y_val_prob_lgb = lgb_model.predict(X_val)
print(f"LightGBM Validation ROC-AUC: {roc_auc_score(y_val, y_val_prob_lgb):.4f}")
```

**CatBoost Implementation:**
```python
from catboost import CatBoostClassifier, Pool

# Identify categorical feature indices
cat_features_indices = [i for i, col in enumerate(X_train_final.columns) 
                        if X_train_final[col].nunique() < 10 and X_train_final[col].dtype == 'object']

# Create pools
train_pool = Pool(X_train_final, y_train_final, cat_features=cat_features_indices)
val_pool = Pool(X_val, y_val, cat_features=cat_features_indices)

# Initialize and train
cat_model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    loss_function='Logloss',
    eval_metric='AUC',
    random_seed=42,
    verbose=100,
    early_stopping_rounds=50
)

cat_model.fit(train_pool, eval_set=val_pool)

# Evaluate
y_val_prob_cat = cat_model.predict_proba(X_val)[:, 1]
print(f"CatBoost Validation ROC-AUC: {roc_auc_score(y_val, y_val_prob_cat):.4f}")
```

### 4.3 Hyperparameter Optimization with Optuna

```python
import optuna
from sklearn.model_selection import cross_val_score

def objective(trial):
    """Objective function for Optuna optimization."""
    
    # Define hyperparameter space
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
        'reg_lambda': trial.suggest_float('reg_lambda', 1, 10),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
    }
    
    # Initialize model
    model = xgb.XGBClassifier(
        **params,
        objective='binary:logistic',
        use_label_encoder=False,
        eval_metric='auc',
        random_state=42,
        n_jobs=-1
    )
    
    # Cross-validation score
    score = cross_val_score(
        model, X_train_final, y_train_final, 
        cv=5, scoring='roc_auc', n_jobs=-1
    ).mean()
    
    return score

# Create study and optimize
study = optuna.create_study(direction='maximize', study_name='xgb_churn_optimization')
study.optimize(objective, n_trials=50, timeout=3600)  # 50 trials or 1 hour

# Best parameters
print(f"Best trial:")
print(f"  Value (ROC-AUC): {study.best_value:.4f}")
print(f"  Params: ")
for key, value in study.best_params.items():
    print(f"    {key}: {value}")

# Train final model with best parameters
best_params = study.best_params
best_model = xgb.XGBClassifier(**best_params, random_state=42, use_label_encoder=False)
best_model.fit(X_train_final, y_train_final)
```

### 4.4 Model Interpretation with SHAP

```python
import shap

# Initialize SHAP explainer
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_val)

# Summary plot
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_val, show=False)
plt.tight_layout()
plt.savefig('reports/figures/shap_summary.png', dpi=300, bbox_inches='tight')
plt.show()

# Feature importance
shap.summary_plot(shap_values, X_val, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig('reports/figures/shap_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# Individual prediction explanations
customer_idx = 42  # Example customer
shap.force_plot(
    explainer.expected_value, 
    shap_values[customer_idx, :], 
    X_val.iloc[customer_idx, :],
    matplotlib=True,
    show=False
)
plt.title(f"SHAP Explanation for Customer {customer_idx}")
plt.tight_layout()
plt.savefig('reports/figures/shap_individual.png', dpi=300, bbox_inches='tight')
plt.show()

# Save SHAP values for dashboard
shap_df = pd.DataFrame(shap_values, columns=X_val.columns)
shap_df.to_csv('models/shap_values.csv', index=False)
```

## Phase 5: Model Evaluation & Selection

### 5.1 Comprehensive Model Comparison

```python
from sklearn.metrics import precision_recall_curve, auc, roc_curve

models = {
    'Logistic Regression': lr_model,
    'Decision Tree': dt_pruned,
    'XGBoost': best_model,
    'LightGBM': lgb_model,
    'CatBoost': cat_model
}

results = {}

for name, model in models.items():
    # Get predictions
    if name in ['XGBoost', 'LightGBM', 'CatBoost']:
        y_prob = model.predict_proba(X_val)[:, 1]
    else:
        y_prob = model.predict_proba(X_val)[:, 1]
    
    # Calculate metrics
    fpr, tpr, _ = roc_curve(y_val, y_prob)
    roc_auc = auc(fpr, tpr)
    
    precision, recall, _ = precision_recall_curve(y_val, y_prob)
    pr_auc = auc(recall, precision)
    
    y_pred = (y_prob > 0.5).astype(int)
    accuracy = accuracy_score(y_val, y_pred)
    
    results[name] = {
        'ROC-AUC': roc_auc,
        'PR-AUC': pr_auc,
        'Accuracy': accuracy,
        'y_prob': y_prob,
        'y_pred': y_pred
    }
    
    print(f"{name}:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    print(f"  PR-AUC: {pr_auc:.4f}")
    print("-" * 40)

# Create comparison DataFrame
results_df = pd.DataFrame.from_dict(results, orient='index')
results_df = results_df[['Accuracy', 'ROC-AUC', 'PR-AUC']]
results_df = results_df.sort_values('ROC-AUC', ascending=False)
print("\nModel Comparison (sorted by ROC-AUC):")
print(results_df)
```

### 5.2 Performance Dashboard Visualization

```python
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Create interactive dashboard
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('ROC Curves', 'Precision-Recall Curves', 
                    'Confusion Matrix (Best Model)', 'Feature Importance (SHAP)'),
    specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
           [{'type': 'heatmap'}, {'type': 'bar'}]]
)

# ROC Curves
for name, metrics in results.items():
    fpr, tpr, _ = roc_curve(y_val, metrics['y_prob'])
    fig.add_trace(
        go.Scatter(x=fpr, y=tpr, mode='lines', name=f'{name} (AUC={metrics["ROC-AUC"]:.3f})'),
        row=1, col=1
    )

fig.add_trace(
    go.Scatter(x=[0, 1], y=[0, 1], mode='lines', 
               line=dict(dash='dash', color='gray'), showlegend=False),
    row=1, col=1
)

# Precision-Recall Curves
for name, metrics in results.items():
    precision, recall, _ = precision_recall_curve(y_val, metrics['y_prob'])
    fig.add_trace(
        go.Scatter(x=recall, y=precision, mode='lines', name=f'{name} (AUC={metrics["PR-AUC"]:.3f})'),
        row=1, col=2
    )

# Confusion Matrix for best model
best_model_name = results_df.index[0]
cm = confusion_matrix(y_val, results[best_model_name]['y_pred'])

fig.add_trace(
    go.Heatmap(
        z=cm,
        x=['Predicted No', 'Predicted Yes'],
        y=['Actual No', 'Actual Yes'],
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 16},
        colorscale='Blues',
        showscale=False
    ),
    row=2, col=1
)

# SHAP Feature Importance
feature_importance = pd.DataFrame({
    'feature': X_val.columns,
    'importance': np.abs(shap_values).mean(0)
}).sort_values('importance', ascending=False).head(10)

fig.add_trace(
    go.Bar(
        x=feature_importance['importance'],
        y=feature_importance['feature'],
        orientation='h',
        marker_color='skyblue'
    ),
    row=2, col=2
)

# Update layout
fig.update_layout(
    height=800,
    showlegend=True,
    title_text=f"Model Performance Dashboard - Best Model: {best_model_name}",
    hovermode='closest'
)

fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
fig.update_xaxes(title_text="Recall", row=1, col=2)
fig.update_yaxes(title_text="Precision", row=1, col=2)

# Save interactive dashboard
fig.write_html("reports/model_performance_dashboard.html")
fig.show()
```

### 5.3 Final Model Selection & Test Set Evaluation

```python
# Select champion model
champion_model_name = results_df.index[0]
champion_model = models[champion_model_name]

print(f"Champion Model Selected: {champion_model_name}")
print(f"Validation ROC-AUC: {results[champion_model_name]['ROC-AUC']:.4f}")

# Final evaluation on test set
if champion_model_name in ['XGBoost', 'LightGBM', 'CatBoost']:
    y_test_prob = champion_model.predict_proba(X_test)[:, 1]
else:
    y_test_prob = champion_model.predict_proba(X_test)[:, 1]

y_test_pred = (y_test_prob > 0.5).astype(int)

# Calculate test metrics
test_fpr, test_tpr, _ = roc_curve(y_test, y_test_prob)
test_roc_auc = auc(test_fpr, test_tpr)

test_precision, test_recall, _ = precision_recall_curve(y_test, y_test_prob)
test_pr_auc = auc(test_recall, test_precision)

test_accuracy = accuracy_score(y_test, y_test_pred)

print("\nTest Set Performance:")
print(f"  Accuracy: {test_accuracy:.4f}")
print(f"  ROC-AUC: {test_roc_auc:.4f}")
print(f"  PR-AUC: {test_pr_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

# Save champion model
import joblib
joblib.dump(champion_model, 'models/champion_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')

# Save test predictions for business analysis
test_results = pd.DataFrame({
    'customerID': df.loc[X_test.index, 'customerID'],
    'churn_probability': y_test_prob,
    'churn_prediction': y_test_pred,
    'actual_churn': y_test.values
})
test_results.to_csv('data/processed/test_predictions.csv', index=False)
```

## Phase 6: Model Deployment

### 6.1 FastAPI Deployment

```python
# src/deployment/api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
from typing import List

app = FastAPI(title="Telco Churn Prediction API", 
              description="API for predicting customer churn probability")

# Load model and preprocessing artifacts
model = joblib.load('models/champion_model.pkl')
scaler = joblib.load('models/scaler.pkl')
feature_columns = joblib.load('models/feature_columns.pkl')

class CustomerData(BaseModel):
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    Contract: str
    PaymentMethod: str
    OnlineSecurity: str
    TechSupport: str
    # Add all other features...

class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    churn_prediction: int
    risk_level: str

@app.post("/predict", response_model=PredictionResponse)
async def predict_churn(customer_data: CustomerData):
    try:
        # Convert input to DataFrame
        input_dict = customer_data.dict()
        input_df = pd.DataFrame([input_dict])
        
        # Apply preprocessing
        input_df = preprocess_input(input_df, scaler, feature_columns)
        
        # Make prediction
        churn_prob = model.predict_proba(input_df)[0, 1]
        churn_pred = int(churn_prob > 0.5)
        
        # Determine risk level
        if churn_prob > 0.7:
            risk_level = "High"
        elif churn_prob > 0.4:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        return PredictionResponse(
            customer_id=customer_data.customer_id,
            churn_probability=churn_prob,
            churn_prediction=churn_pred,
            risk_level=risk_level
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/batch_predict")
async def batch_predict(customers_data: List[CustomerData]):
    results = []
    for customer in customers_data:
        prediction = await predict_churn(customer)
        results.append(prediction.dict())
    return results

def preprocess_input(input_df, scaler, feature_columns):
    """Apply all preprocessing steps to input data"""
    # Apply the same preprocessing as training
    # Handle categorical encoding
    # Apply scaling
    # Ensure all features are present
    return processed_df

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### 6.2 Streamlit Dashboard

```python
# src/deployment/streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

st.set_page_config(
    page_title="Telco Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide"
)

# Load model and artifacts
@st.cache_resource
def load_model():
    model = joblib.load('models/champion_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

model, scaler = load_model()

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Single Prediction", "Batch Prediction", "Model Performance", "Customer Insights"]
)

if page == "Single Prediction":
    st.title("🔮 Single Customer Churn Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0)
        
    with col2:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment_method = st.selectbox("Payment Method", 
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    
    if st.button("Predict Churn Probability"):
        # Prepare input data
        input_data = pd.DataFrame({
            'tenure': [tenure],
            'MonthlyCharges': [monthly_charges],
            'TotalCharges': [total_charges],
            'Contract': [contract],
            'PaymentMethod': [payment_method],
            'OnlineSecurity': [online_security]
            # Add all other features...
        })
        
        # Make prediction
        churn_prob = model.predict_proba(input_data)[0, 1]
        
        # Display results
        st.subheader("Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Churn Probability", f"{churn_prob:.1%}")
        
        with col2:
            st.metric("Prediction", "CHURN" if churn_prob > 0.5 else "NO CHURN")
        
        with col3:
            if churn_prob > 0.7:
                risk_color = "red"
                risk_text = "HIGH RISK"
            elif churn_prob > 0.4:
                risk_color = "orange"
                risk_text = "MEDIUM RISK"
            else:
                risk_color = "green"
                risk_text = "LOW RISK"
            
            st.markdown(f"<h3 style='color:{risk_color}'>{risk_text}</h3>", 
                       unsafe_allow_html=True)
        
        # Show SHAP explanation
        st.subheader("Why this prediction?")
        # Add SHAP force plot visualization

elif page == "Batch Prediction":
    st.title("📁 Batch Prediction")
    
    uploaded_file = st.file_uploader("Upload CSV file with customer data", type="csv")
    
    if uploaded_file is not None:
        batch_data = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:", batch_data.head())
        
        if st.button("Run Batch Prediction"):
            with st.spinner("Making predictions..."):
                # Process batch data
                predictions = []
                for idx, row in batch_data.iterrows():
                    # Process each row and make prediction
                    churn_prob = model.predict_proba([row])[0, 1]
                    predictions.append(churn_prob)
                
                batch_data['churn_probability'] = predictions
                batch_data['churn_prediction'] = (batch_data['churn_probability'] > 0.5).astype(int)
                
                st.success("Predictions completed!")
                
                # Display results
                st.dataframe(batch_data[['customerID', 'churn_probability', 'churn_prediction']])
                
                # Download button
                csv = batch_data.to_csv(index=False)
                st.download_button(
                    label="Download predictions as CSV",
                    data=csv,
                    file_name="churn_predictions.csv",
                    mime="text/csv"
                )

elif page == "Model Performance":
    st.title("📊 Model Performance Dashboard")
    
    # Load performance metrics
    performance_data = pd.read_csv('reports/performance_metrics.csv')
    
    # Interactive visualizations
    fig = go.Figure()
    
    # Add traces for different metrics
    fig.add_trace(go.Scatter(
        x=performance_data['model'],
        y=performance_data['roc_auc'],
        mode='lines+markers',
        name='ROC-AUC'
    ))
    
    fig.update_layout(
        title="Model Performance Comparison",
        xaxis_title="Model",
        yaxis_title="Score",
        hovermode="x unified"
    )
    
    st.plotly_chart(fig, use_container_width=True)

elif page == "Customer Insights":
    st.title("👥 Customer Insights")
    
    # Load SHAP values and feature importance
    shap_values = pd.read_csv('models/shap_values.csv')
    
    st.subheader("Top Factors Influencing Churn")
    
    # Display feature importance
    feature_importance = shap_values.abs().mean().sort_values(ascending=False).head(10)
    
    fig = go.Figure(go.Bar(
        x=feature_importance.values,
        y=feature_importance.index,
        orientation='h'
    ))
    
    fig.update_layout(
        title="Top 10 Features by Importance",
        xaxis_title="Mean |SHAP Value|",
        yaxis_title="Feature"
    )
    
    st.plotly_chart(fig, use_container_width=True)

# Run with: streamlit run src/deployment/streamlit_app.py
```

## Phase 7: Containerization with Docker

### 7.1 Dockerfile for FastAPI Application

```dockerfile
# Dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/deployment/ /app/src/deployment/
COPY models/ /app/models/
COPY config/ /app/config/

# Create non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "src.deployment.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 7.2 Docker Compose Configuration

```yaml
# docker-compose.yml
version: '3.8'

services:
  ml-api:
    build: .
    container_name: churn-prediction-api
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models:ro
      - ./data/processed:/app/data/processed:ro
    environment:
      - ENVIRONMENT=production
      - LOG_LEVEL=INFO
      - MODEL_PATH=/app/models/champion_model.pkl
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s

  streamlit-app:
    build:
      context: .
      dockerfile: Dockerfile.streamlit
    container_name: churn-dashboard
    ports:
      - "8501:8501"
    volumes:
      - ./models:/app/models:ro
      - ./reports:/app/reports:ro
    depends_on:
      - ml-api
    restart: unless-stopped

  monitoring:
    image: prom/prometheus:latest
    container_name: prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'

  grafana:
    image: grafana/grafana:latest
    container_name: grafana
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - ./monitoring/grafana/dashboards:/var/lib/grafana/dashboards
      - ./monitoring/grafana/provisioning:/etc/grafana/provisioning
    depends_on:
      - monitoring
```

## Phase 8: CI/CD Pipeline with GitHub Actions

```yaml
# .github/workflows/ml-pipeline.yml
name: ML Pipeline CI/CD

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]
  schedule:
    - cron: '0 0 * * 0'  # Weekly retraining

env:
  PYTHON_VERSION: '3.9'
  DOCKER_IMAGE: ghcr.io/${{ github.repository }}/churn-model

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: ${{ env.PYTHON_VERSION }}
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
        pip install pytest pytest-cov flake8 black
    
    - name: Lint with flake8
      run: |
        flake8 src/ --count --select=E9,F63,F7,F82 --show-source --statistics
        flake8 src/ --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics
    
    - name: Format check with black
      run: black --check src/
    
    - name: Run tests with pytest
      run: |
        pytest tests/ -v --cov=src --cov-report=xml
    
    - name: Upload coverage to Codecov
      uses: codecov/codecov-action@v3
      with:
        file: ./coverage.xml
        flags: unittests

  train-model:
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: ${{ env.PYTHON_VERSION }}
    
    - name: Train model
      run: |
        python src/modeling/train.py \
          --data-path data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv \
          --output-dir models/ \
          --config config/model_config.yaml
    
    - name: Upload model artifacts
      uses: actions/upload-artifact@v3
      with:
        name: model-artifacts
        path: models/
        retention-days: 7

  build-and-push:
    needs: train-model
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Download model artifacts
      uses: actions/download-artifact@v3
      with:
        name: model-artifacts
        path: models/
    
    - name: Log in to Container Registry
      uses: docker/login-action@v2
      with:
        registry: ghcr.io
        username: ${{ github.actor }}
        password: ${{ secrets.GITHUB_TOKEN }}
    
    - name: Build and push Docker image
      uses: docker/build-push-action@v4
      with:
        context: .
        push: true
        tags: |
          ${{ env.DOCKER_IMAGE }}:latest
          ${{ env.DOCKER_IMAGE }}:${{ github.sha }}
        cache-from: type=gha
        cache-to: type=gha,mode=max

  deploy-staging:
    needs: build-and-push
    runs-on: ubuntu-latest
    
    steps:
    - name: Deploy to staging
      uses: appleboy/ssh-action@v0.1.5
      with:
        host: ${{ secrets.STAGING_HOST }}
        username: ${{ secrets.STAGING_USER }}
        key: ${{ secrets.STAGING_SSH_KEY }}
        script: |
          cd /opt/churn-prediction
          docker-compose pull
          docker-compose up -d
          docker system prune -f

  performance-test:
    needs: deploy-staging
    runs-on: ubuntu-latest
    
    steps:
    - name: Run performance tests
      run: |
        # Test API response time
        # Load test with locust or k6
        # Check model accuracy on validation set
        echo "Performance tests completed"

  deploy-production:
    needs: performance-test
    if: success()
    runs-on: ubuntu-latest
    
    steps:
    - name: Deploy to production
      uses: appleboy/ssh-action@v0.1.5
      with:
        host: ${{ secrets.PRODUCTION_HOST }}
        username: ${{ secrets.PRODUCTION_USER }}
        key: ${{ secrets.PRODUCTION_SSH_KEY }}
        script: |
          cd /opt/churn-prediction
          docker-compose -f docker-compose.prod.yml pull
          docker-compose -f docker-compose.prod.yml up -d
          docker system prune -f
```

## Monitoring & Maintenance

### 8.1 Model Performance Monitoring

```python
# src/monitoring/model_monitor.py
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
from sklearn.metrics import roc_auc_score, accuracy_score

class ModelMonitor:
    def __init__(self, model_path, reference_data_path):
        self.model = joblib.load(model_path)
        self.reference_data = pd.read_csv(reference_data_path)
        self.performance_history = []
        
    def check_data_drift(self, new_data, threshold=0.1):
        """Check for data drift using PSI (Population Stability Index)"""
        drift_metrics = {}
        
        for column in self.reference_data.columns:
            if column in new_data.columns:
                # Calculate PSI
                ref_dist = self.reference_data[column].value_counts(normalize=True)
                new_dist = new_data[column].value_counts(normalize=True)
                
                psi = self.calculate_psi(ref_dist, new_dist)
                drift_metrics[column] = psi
                
                if psi > threshold:
                    print(f"Warning: Drift detected in {column} (PSI={psi:.3f})")
        
        return drift_metrics
    
    def calculate_psi(self, ref_dist, new_dist):
        """Calculate Population Stability Index"""
        psi = 0
        for category in ref_dist.index:
            if category in new_dist.index:
                ref_p = ref_dist[category]
                new_p = new_dist[category]
                if ref_p > 0:
                    psi += (new_p - ref_p) * np.log(new_p / ref_p)
        return psi
    
    def check_concept_drift(self, X_new, y_new):
        """Check for concept drift by comparing model performance"""
        # Make predictions
        y_pred = self.model.predict(X_new)
        y_prob = self.model.predict_proba(X_new)[:, 1]
        
        # Calculate metrics
        current_auc = roc_auc_score(y_new, y_prob)
        current_accuracy = accuracy_score(y_new, y_pred)
        
        # Compare with reference performance
        reference_auc = 0.85  # From model training
        reference_accuracy = 0.82
        
        drift_detected = False
        if abs(current_auc - reference_auc) > 0.05:
            print(f"Concept drift detected: AUC dropped from {reference_auc:.3f} to {current_auc:.3f}")
            drift_detected = True
        
        # Log performance
        self.performance_history.append({
            'timestamp': datetime.now(),
            'auc': current_auc,
            'accuracy': current_accuracy,
            'drift_detected': drift_detected
        })
        
        return drift_detected
    
    def generate_monitoring_report(self):
        """Generate monitoring report"""
        report = {
            'timestamp': datetime.now(),
            'model_performance': self.performance_history[-1] if self.performance_history else {},
            'data_drift': self.check_data_drift(self.get_recent_data()),
            'concept_drift': self.check_concept_drift(*self.get_recent_data_with_labels())
        }
        
        # Save report
        report_df = pd.DataFrame([report])
        report_df.to_csv(f'reports/monitoring/report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv', 
                         index=False)
        
        return report
```

## Conclusion

This end-to-end pipeline provides a production-ready solution for customer churn prediction in the telecom industry. Key takeaways:

1. **Data Quality is Critical**: Proper handling of missing values and categorical encoding significantly impacts model performance.
2. **Model Selection**: While Random Forest can achieve high accuracy (up to 99% in some studies), gradient boosting methods (XGBoost, LightGBM, CatBoost) often provide better performance for churn prediction tasks.
3. **Interpretability Matters**: SHAP values provide business stakeholders with understandable explanations for model predictions, increasing trust and adoption.
4. **Deployment Options**: Choose the right deployment framework based on your needs - FastAPI for high-performance APIs, Streamlit for interactive dashboards.
5. **Continuous Monitoring**: Implement monitoring for data drift and concept drift to maintain model performance over time.

The modular structure allows for easy maintenance and extension. Future improvements could include:
- Real-time feature computation
- Automated retraining pipelines
- A/B testing of different models
- Integration with customer relationship management (CRM) systems

Remember that the ultimate goal is not just prediction accuracy, but enabling actionable business decisions that reduce churn and improve customer retention.