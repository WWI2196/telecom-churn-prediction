# Telco Customer Churn Prediction - End-to-End ML Pipeline Documentation

## Table of Contents
1. [Project Overview](#project-overview)
2. [Prerequisites](#prerequisites)
3. [Project Structure](#project-structure)
4. [Step-by-Step Implementation Guide](#step-by-step-implementation-guide)
5. [Model Development Pipeline](#model-development-pipeline)
6. [Deployment & Production](#deployment--production)
7. [CI/CD Pipeline](#cicd-pipeline)
8. [Best Practices & Recommendations](#best-practices--recommendations)

---

## Project Overview

This comprehensive guide provides detailed instructions for building an end-to-end machine learning pipeline for predicting customer churn using the IBM Telco Customer Churn dataset. The project implements industry best practices for ML model development, deployment, and monitoring.

### Business Context
Customer churn prediction is crucial for telecom companies as acquiring new customers costs 5-25 times more than retaining existing ones. A well-performing churn model can help businesses:
- Identify at-risk customers before they leave
- Implement targeted retention strategies
- Reduce customer acquisition costs
- Increase customer lifetime value

### Dataset Information
- **Source**: IBM Sample Dataset
- **Size**: 7,043 customers
- **Features**: 33 attributes including demographics, services, account information
- **Target**: Binary churn indicator (Yes/No)
- **Churn Rate**: Approximately 26.5%

**Key Features Include**:
- Customer demographics (gender, age, dependents)
- Service information (tenure, phone service, internet type)
- Account details (contract type, payment method)
- Financial data (monthly charges, total charges)

---

## Prerequisites

### Technical Requirements
- Python 3.8+
- Git
- Docker
- 8GB+ RAM recommended
- 10GB+ free disk space

### Python Libraries
```bash
# Core ML libraries
pip install pandas numpy scikit-learn

# Advanced ML models
pip install xgboost lightgbm catboost

# Hyperparameter optimization
pip install optuna

# Model interpretation
pip install shap

# Visualization
pip install matplotlib seaborn plotly

# Web framework
pip install fastapi streamlit

# API and deployment
pip install uvicorn gunicorn

# Data validation
pip install pandera great-expectations

# Monitoring
pip install mlflow wandb

# Containerization
pip install docker
```

### Development Environment Setup
```bash
# Create virtual environment
python -m venv churn_prediction_env
source churn_prediction_env/bin/activate  # Linux/Mac
# churn_prediction_env\Scripts\activate  # Windows

# Create project directory
mkdir telco-churn-prediction
cd telco-churn-prediction
```

---

## Project Structure

```
telco-churn-prediction/
│
├── data/
│   ├── raw/                    # Original dataset
│   ├── processed/              # Cleaned and engineered data
│   └── external/               # External data sources
│
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py      # Data loading utilities
│   │   ├── data_cleaner.py     # Data cleaning functions
│   │   └── data_validator.py   # Data validation checks
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── feature_engineering.py
│   │   └── feature_selection.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline_models.py
│   │   ├── advanced_models.py
│   │   ├── model_evaluation.py
│   │   └── hyperparameter_tuning.py
│   │
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── eda_plots.py
│   │   └── model_performance.py
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logger.py
│       ├── config.py
│       └── helpers.py
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
│
├── models/
│   ├── baseline/
│   ├── advanced/
│   └── best_model/
│
├── reports/
│   ├── figures/
│   └── metrics/
│
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   └── test_models.py
│
├── deployment/
│   ├── fastapi_app/
│   │   ├── main.py
│   │   ├── schemas.py
│   │   └── requirements.txt
│   │
│   ├── streamlit_app/
│   │   ├── app.py
│   │   └── requirements.txt
│   │
│   └── docker/
│       ├── Dockerfile.fastapi
│       ├── Dockerfile.streamlit
│       └── docker-compose.yml
│
├── config/
│   ├── config.yaml
│   └── model_config.yaml
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── cd.yml
│
├── requirements.txt
├── setup.py
├── Makefile
├── README.md
└── .gitignore
```

---

## Step-by-Step Implementation Guide

### Step 1: Data Collection and Initial Setup

#### 1.1 Download the Dataset
```python
# data/data_loader.py
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class DataLoader:
    """Load and validate the Telco Customer Churn dataset"""
    
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        
    def load_data(self) -> pd.DataFrame:
        """Load the dataset from CSV file"""
        try:
            df = pd.read_csv(self.data_path)
            logger.info(f"Successfully loaded dataset with shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
            
    def validate_data_structure(self, df: pd.DataFrame) -> bool:
        """Validate the basic structure of the dataset"""
        expected_columns = [
            'customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents',
            'tenure', 'PhoneService', 'MultipleLines', 'InternetService',
            'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
            'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling',
            'PaymentMethod', 'MonthlyCharges', 'TotalCharges', 'Churn'
        ]
        
        # Check if all expected columns are present
        missing_cols = set(expected_columns) - set(df.columns)
        if missing_cols:
            logger.warning(f"Missing columns: {missing_cols}")
            return False
            
        # Check data types
        numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
        for col in numeric_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                logger.warning(f"Column {col} is not numeric")
                
        logger.info("Data structure validation passed")
        return True
```

#### 1.2 Initial Data Exploration
```python
# notebooks/01_data_exploration.ipynb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.data.data_loader import DataLoader

# Load data
loader = DataLoader("data/raw/Telco-Customer-Churn.csv")
df = loader.load_data()

# Basic statistics
print("Dataset Shape:", df.shape)
print("\nColumn Names and Data Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicated Rows:", df.duplicated().sum())

# Churn distribution
churn_counts = df['Churn'].value_counts()
churn_rate = df['Churn'].value_counts(normalize=True)
print(f"\nChurn Distribution:\n{churn_counts}")
print(f"\nChurn Rate:\n{churn_rate}")

# Visualize churn distribution
plt.figure(figsize=(8, 6))
sns.countplot(data=df, x='Churn')
plt.title('Customer Churn Distribution')
plt.savefig('reports/figures/churn_distribution.png')
```

### Step 2: Data Cleaning and Preprocessing

#### 2.1 Data Cleaning Module
```python
# src/data/data_cleaner.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import logging

logger = logging.getLogger(__name__)

class DataCleaner:
    """Clean and preprocess the Telco dataset"""
    
    def __init__(self):
        self.label_encoders = {}
        
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset"""
        # TotalCharges contains empty strings that need to be converted to NaN
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        
        # Fill missing TotalCharges with MonthlyCharges * tenure
        mask = df['TotalCharges'].isnull()
        df.loc[mask, 'TotalCharges'] = (
            df.loc[mask, 'MonthlyCharges'] * df.loc[mask, 'tenure']
        )
        
        logger.info("Missing values handled successfully")
        return df
    
    def handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect and handle outliers"""
        numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            logger.info(f"Found {len(outliers)} outliers in {col}")
            
        return df
    
    def encode_categorical_variables(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical variables"""
        categorical_cols = df.select_dtypes(include=['object']).columns
        categorical_cols = categorical_cols.drop('Churn')  # Don't encode target
        
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.label_encoders[col] = le
            
        logger.info("Categorical variables encoded")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Complete data cleaning pipeline"""
        df = self.handle_missing_values(df)
        df = self.handle_outliers(df)
        df = self.encode_categorical_variables(df)
        
        # Remove customerID as it's not useful for prediction
        if 'customerID' in df.columns:
            df = df.drop('customerID', axis=1)
            
        logger.info("Data cleaning completed successfully")
        return df
```

### Step 3: Exploratory Data Analysis (EDA)

#### 3.1 Comprehensive EDA Module
```python
# src/visualization/eda_plots.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
import logging

logger = logging.getLogger(__name__)

class EDAVisualizer:
    """Generate comprehensive EDA visualizations"""
    
    def __init__(self, style='seaborn'):
        plt.style.use(style)
        sns.set_palette("husl")
        
    def plot_churn_by_categorical(self, df: pd.DataFrame, cat_col: str, save_path: str):
        """Plot churn rate by categorical variable"""
        plt.figure(figsize=(10, 6))
        
        # Calculate churn rates
        churn_rates = df.groupby(cat_col)['Churn'].agg(['count', 'sum'])
        churn_rates['churn_rate'] = churn_rates['sum'] / churn_rates['count'] * 100
        
        # Create plot
        ax = churn_rates['churn_rate'].plot(kind='bar')
        plt.title(f'Churn Rate by {cat_col}')
        plt.xlabel(cat_col)
        plt.ylabel('Churn Rate (%)')
        plt.xticks(rotation=45)
        
        # Add value labels
        for i, v in enumerate(churn_rates['churn_rate']):
            ax.text(i, v + 0.5, f'{v:.1f}%', ha='center')
            
        plt.tight_layout()
        plt.savefig(f"{save_path}/churn_by_{cat_col}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_churn_by_numerical(self, df: pd.DataFrame, num_col: str, save_path: str):
        """Plot churn distribution by numerical variable"""
        plt.figure(figsize=(12, 6))
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Distribution plot
        sns.histplot(data=df, x=num_col, hue='Churn', kde=True, ax=ax1)
        ax1.set_title(f'{num_col} Distribution by Churn')
        
        # Box plot
        sns.boxplot(data=df, x='Churn', y=num_col, ax=ax2)
        ax2.set_title(f'{num_col} by Churn Status')
        
        plt.tight_layout()
        plt.savefig(f"{save_path}/churn_by_{num_col}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def correlation_heatmap(self, df: pd.DataFrame, save_path: str):
        """Generate correlation heatmap"""
        plt.figure(figsize=(14, 12))
        
        # Calculate correlation matrix
        corr_matrix = df.corr()
        
        # Create heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig(f"{save_path}/correlation_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def statistical_tests(self, df: pd.DataFrame, target_col: str = 'Churn'):
        """Perform statistical tests for feature significance"""
        results = {}
        
        # Chi-square test for categorical variables
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        categorical_cols = categorical_cols.drop(target_col) if target_col in categorical_cols else categorical_cols
        
        for col in categorical_cols:
            contingency_table = pd.crosstab(df[col], df[target_col])
            chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
            results[f'{col}_chi2'] = {'chi2': chi2, 'p_value': p_value}
            
        # T-test for numerical variables
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        numerical_cols = numerical_cols.drop(target_col) if target_col in numerical_cols else numerical_cols
        
        for col in numerical_cols:
            churned = df[df[target_col] == 'Yes'][col]
            not_churned = df[df[target_col] == 'No'][col]
            t_stat, p_value = stats.ttest_ind(churned, not_churned)
            results[f'{col}_ttest'] = {'t_statistic': t_stat, 'p_value': p_value}
            
        return results
```

#### 3.2 Execute EDA
```python
# Execute comprehensive EDA
visualizer = EDAVisualizer()

# Plot churn by key categorical variables
categorical_vars = ['Contract', 'PaymentMethod', 'InternetService']
for var in categorical_vars:
    visualizer.plot_churn_by_categorical(df, var, 'reports/figures/')

# Plot churn by numerical variables
numerical_vars = ['tenure', 'MonthlyCharges', 'TotalCharges']
for var in numerical_vars:
    visualizer.plot_churn_by_numerical(df, var, 'reports/figures/')

# Generate correlation heatmap
visualizer.correlation_heatmap(df, 'reports/figures/')

# Perform statistical tests
stat_results = visualizer.statistical_tests(df)
print("Statistical Test Results:", stat_results)
```

### Step 4: Feature Engineering

#### 4.1 Advanced Feature Engineering
```python
# src/features/feature_engineering.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import logging

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Create and engineer features for churn prediction"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create new derived features"""
        # Average monthly charges
        df['avg_monthly_charges'] = df['TotalCharges'] / df['tenure']
        
        # Charge per service
        total_services = (
            df['PhoneService'] + df['MultipleLines'] + df['InternetService'] +
            df['OnlineSecurity'] + df['OnlineBackup'] + df['DeviceProtection'] +
            df['TechSupport'] + df['StreamingTV'] + df['StreamingMovies']
        )
        df['charge_per_service'] = df['MonthlyCharges'] / (total_services + 1)
        
        # Tenure categories
        df['tenure_category'] = pd.cut(df['tenure'], 
                                      bins=[0, 12, 24, 36, 48, 72],
                                      labels=['0-12', '13-24', '25-36', '37-48', '49-72'])
        
        # High value customer flag
        df['is_high_value'] = (df['MonthlyCharges'] > df['MonthlyCharges'].quantile(0.75)).astype(int)
        
        # Service bundle flag
        df['has_bundle'] = ((df['PhoneService'] == 1) & (df['InternetService'] == 1)).astype(int)
        
        logger.info("Derived features created successfully")
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features"""
        # Contract and tenure interaction
        df['contract_tenure'] = df['Contract'] * df['tenure']
        
        # Payment method and monthly charges interaction
        df['payment_charges'] = df['PaymentMethod'] * df['MonthlyCharges']
        
        # Senior citizen and services interaction
        df['senior_services'] = df['SeniorCitizen'] * (
            df['OnlineSecurity'] + df['OnlineBackup'] + df['DeviceProtection'] +
            df['TechSupport'] + df['StreamingTV'] + df['StreamingMovies']
        )
        
        logger.info("Interaction features created successfully")
        return df
    
    def scale_numerical_features(self, df: pd.DataFrame, 
                                numerical_cols: list) -> pd.DataFrame:
        """Scale numerical features"""
        df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
        logger.info("Numerical features scaled successfully")
        return df
    
    def handle_class_imbalance(self, X: pd.DataFrame, y: pd.Series, 
                              technique: str = 'smote'):
        """Handle class imbalance using various techniques"""
        from imblearn.over_sampling import SMOTE, RandomOverSampler
        from imblearn.under_sampling import RandomUnderSampler
        from imblearn.combine import SMOTETomek
        
        if technique == 'smote':
            sampler = SMOTE(random_state=42)
        elif technique == 'oversample':
            sampler = RandomOverSampler(random_state=42)
        elif technique == 'undersample':
            sampler = RandomUnderSampler(random_state=42)
        elif technique == 'combined':
            sampler = SMOTETomek(random_state=42)
        else:
            raise ValueError(f"Unknown technique: {technique}")
            
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        logger.info(f"Class imbalance handled using {technique}")
        logger.info(f"Original distribution: {y.value_counts()}")
        logger.info(f"Resampled distribution: {pd.Series(y_resampled).value_counts()}")
        
        return X_resampled, y_resampled
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Complete feature engineering pipeline"""
        df = self.create_derived_features(df)
        df = self.create_interaction_features(df)
        
        # Identify numerical columns for scaling
        numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 
                         'avg_monthly_charges', 'charge_per_service']
        
        # Scale numerical features
        existing_num_cols = [col for col in numerical_cols if col in df.columns]
        if existing_num_cols:
            df = self.scale_numerical_features(df, existing_num_cols)
            
        logger.info("Feature engineering completed successfully")
        return df
```

### Step 5: Train/Validation Split

#### 5.1 Advanced Data Splitting Strategy
```python
# src/models/train_test_split.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.model_selection import TimeSeriesSplit, GroupKFold
import logging

logger = logging.getLogger(__name__)

class DataSplitter:
    """Advanced data splitting strategies"""
    
    def __init__(self, test_size: float = 0.2, val_size: float = 0.2, 
                 random_state: int = 42):
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        
    def stratified_split(self, X: pd.DataFrame, y: pd.Series):
        """Stratified train-validation-test split"""
        # First split: train + temp
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=self.test_size + self.val_size, 
            stratify=y, random_state=self.random_state
        )
        
        # Second split: validation + test
        val_ratio = self.val_size / (self.test_size + self.val_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=val_ratio, 
            stratify=y_temp, random_state=self.random_state
        )
        
        logger.info(f"Stratified split completed:")
        logger.info(f"Train: {X_train.shape[0]} samples")
        logger.info(f"Validation: {X_val.shape[0]} samples")
        logger.info(f"Test: {X_test.shape[0]} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def time_based_split(self, df: pd.DataFrame, date_col: str, 
                        target_col: str, days_threshold: int = 30):
        """Time-based split for temporal data"""
        # Sort by date
        df_sorted = df.sort_values(date_col)
        
        # Calculate split points
        total_days = (df_sorted[date_col].max() - df_sorted[date_col].min()).days
        train_days = int(total_days * (1 - self.test_size - self.val_size))
        val_days = int(total_days * self.val_size)
        
        # Create splits
        train_cutoff = df_sorted[date_col].min() + pd.Timedelta(days=train_days)
        val_cutoff = train_cutoff + pd.Timedelta(days=val_days)
        
        train_df = df_sorted[df_sorted[date_col] <= train_cutoff]
        val_df = df_sorted[
            (df_sorted[date_col] > train_cutoff) & 
            (df_sorted[date_col] <= val_cutoff)
        ]
        test_df = df_sorted[df_sorted[date_col] > val_cutoff]
        
        logger.info("Time-based split completed")
        return train_df, val_df, test_df
    
    def cross_validation_splits(self, X: pd.DataFrame, y: pd.Series, 
                               n_splits: int = 5, cv_type: str = 'stratified'):
        """Generate cross-validation splits"""
        if cv_type == 'stratified':
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, 
                               random_state=self.random_state)
        elif cv_type == 'time_series':
            cv = TimeSeriesSplit(n_splits=n_splits)
        else:
            raise ValueError(f"Unknown CV type: {cv_type}")
            
        splits = list(cv.split(X, y))
        logger.info(f"Generated {n_splits} {cv_type} CV splits")
        
        return splits
```

### Step 6: Baseline Models

#### 6.1 Baseline Model Implementation
```python
# src/models/baseline_models.py
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import roc_auc_score, precision_recall_curve, roc_curve
import joblib
import logging

logger = logging.getLogger(__name__)

class BaselineModels:
    """Train and evaluate baseline models"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        
    def train_logistic_regression(self, X_train, y_train, X_val, y_val):
        """Train Logistic Regression model"""
        logger.info("Training Logistic Regression...")
        
        # Hyperparameter tuning for Logistic Regression
        lr_model = LogisticRegression(
            random_state=self.random_state,
            max_iter=1000,
            class_weight='balanced'
        )
        
        # Train model
        lr_model.fit(X_train, y_train)
        
        # Evaluate on validation set
        y_pred = lr_model.predict(X_val)
        y_pred_proba = lr_model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        auc_score = roc_auc_score(y_val, y_pred_proba)
        
        self.models['logistic_regression'] = lr_model
        self.results['logistic_regression'] = {
            'auc_score': auc_score,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred)
        }
        
        logger.info(f"Logistic Regression AUC: {auc_score:.4f}")
        return lr_model
    
    def train_decision_tree(self, X_train, y_train, X_val, y_val):
        """Train Decision Tree model"""
        logger.info("Training Decision Tree...")
        
        dt_model = DecisionTreeClassifier(
            random_state=self.random_state,
            class_weight='balanced',
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10
        )
        
        dt_model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = dt_model.predict(X_val)
        y_pred_proba = dt_model.predict_proba(X_val)[:, 1]
        
        auc_score = roc_auc_score(y_val, y_pred_proba)
        
        self.models['decision_tree'] = dt_model
        self.results['decision_tree'] = {
            'auc_score': auc_score,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred)
        }
        
        logger.info(f"Decision Tree AUC: {auc_score:.4f}")
        return dt_model
    
    def train_random_forest(self, X_train, y_train, X_val, y_val):
        """Train Random Forest model"""
        logger.info("Training Random Forest...")
        
        rf_model = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
            class_weight='balanced',
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5
        )
        
        rf_model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = rf_model.predict(X_val)
        y_pred_proba = rf_model.predict_proba(X_val)[:, 1]
        
        auc_score = roc_auc_score(y_val, y_pred_proba)
        
        self.models['random_forest'] = rf_model
        self.results['random_forest'] = {
            'auc_score': auc_score,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'feature_importance': dict(zip(X_train.columns, rf_model.feature_importances_))
        }
        
        logger.info(f"Random Forest AUC: {auc_score:.4f}")
        return rf_model
    
    def compare_baseline_models(self):
        """Compare performance of all baseline models"""
        comparison_df = pd.DataFrame({
            'Model': list(self.results.keys()),
            'AUC_Score': [results['auc_score'] for results in self.results.values()]
        })
        
        comparison_df = comparison_df.sort_values('AUC_Score', ascending=False)
        logger.info("Baseline models comparison:")
        logger.info(comparison_df)
        
        return comparison_df
    
    def save_models(self, save_path: str):
        """Save trained models"""
        for model_name, model in self.models.items():
            model_path = f"{save_path}/{model_name}.pkl"
            joblib.dump(model, model_path)
            logger.info(f"Saved {model_name} model to {model_path}")
```

### Step 7: Advanced Models

#### 7.1 Advanced Model Implementation
```python
# src/models/advanced_models.py
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from sklearn.metrics import roc_auc_score, classification_report
import joblib
import logging

logger = logging.getLogger(__name__)

class AdvancedModels:
    """Train and evaluate advanced models"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        
    def train_xgboost(self, X_train, y_train, X_val, y_val):
        """Train XGBoost model"""
        logger.info("Training XGBoost...")
        
        # Calculate scale_pos_weight for class imbalance
        scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
        
        xgb_model = xgb.XGBClassifier(
            random_state=self.random_state,
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            eval_metric='auc'
        )
        
        # Train with early stopping
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=10,
            verbose=False
        )
        
        # Evaluate
        y_pred_proba = xgb_model.predict_proba(X_val)[:, 1]
        auc_score = roc_auc_score(y_val, y_pred_proba)
        
        self.models['xgboost'] = xgb_model
        self.results['xgboost'] = {
            'auc_score': auc_score,
            'probabilities': y_pred_proba,
            'feature_importance': dict(zip(X_train.columns, xgb_model.feature_importances_))
        }
        
        logger.info(f"XGBoost AUC: {auc_score:.4f}")
        return xgb_model
    
    def train_lightgbm(self, X_train, y_train, X_val, y_val):
        """Train LightGBM model"""
        logger.info("Training LightGBM...")
        
        # Prepare categorical features
        categorical_features = []
        for col in X_train.columns:
            if X_train[col].dtype == 'object' or X_train[col].dtype == 'category':
                categorical_features.append(col)
        
        lgb_model = lgb.LGBMClassifier(
            random_state=self.random_state,
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            class_weight='balanced',
            categorical_feature=categorical_features
        )
        
        lgb_model.fit(X_train, y_train)
        
        # Evaluate
        y_pred_proba = lgb_model.predict_proba(X_val)[:, 1]
        auc_score = roc_auc_score(y_val, y_pred_proba)
        
        self.models['lightgbm'] = lgb_model
        self.results['lightgbm'] = {
            'auc_score': auc_score,
            'probabilities': y_pred_proba,
            'feature_importance': dict(zip(X_train.columns, lgb_model.feature_importances_))
        }
        
        logger.info(f"LightGBM AUC: {auc_score:.4f}")
        return lgb_model
    
    def train_catboost(self, X_train, y_train, X_val, y_val):
        """Train CatBoost model"""
        logger.info("Training CatBoost...")
        
        # Identify categorical features
        categorical_features = []
        for col in X_train.columns:
            if X_train[col].dtype == 'object' or X_train[col].dtype == 'category':
                categorical_features.append(col)
        
        cb_model = cb.CatBoostClassifier(
            random_state=self.random_state,
            iterations=100,
            depth=6,
            learning_rate=0.1,
            class_weights=[1, 2],  # Handle class imbalance
            cat_features=categorical_features,
            verbose=False
        )
        
        cb_model.fit(X_train, y_train)
        
        # Evaluate
        y_pred_proba = cb_model.predict_proba(X_val)[:, 1]
        auc_score = roc_auc_score(y_val, y_pred_proba)
        
        self.models['catboost'] = cb_model
        self.results['catboost'] = {
            'auc_score': auc_score,
            'probabilities': y_pred_proba,
            'feature_importance': dict(zip(X_train.columns, cb_model.feature_importances_))
        }
        
        logger.info(f"CatBoost AUC: {auc_score:.4f}")
        return cb_model
    
    def train_ensemble(self, X_train, y_train, X_val, y_val):
        """Train ensemble model combining all advanced models"""
        logger.info("Training Ensemble model...")
        
        # Train individual models
        self.train_xgboost(X_train, y_train, X_val, y_val)
        self.train_lightgbm(X_train, y_train, X_val, y_val)
        self.train_catboost(X_train, y_train, X_val, y_val)
        
        # Get validation predictions for ensemble training
        xgb_pred = self.models['xgboost'].predict_proba(X_val)[:, 1]
        lgb_pred = self.models['lightgbm'].predict_proba(X_val)[:, 1]
        cb_pred = self.models['catboost'].predict_proba(X_val)[:, 1]
        
        # Simple averaging ensemble
        ensemble_pred = (xgb_pred + lgb_pred + cb_pred) / 3
        auc_score = roc_auc_score(y_val, ensemble_pred)
        
        self.results['ensemble'] = {
            'auc_score': auc_score,
            'probabilities': ensemble_pred,
            'individual_predictions': {
                'xgboost': xgb_pred,
                'lightgbm': lgb_pred,
                'catboost': cb_pred
            }
        }
        
        logger.info(f"Ensemble AUC: {auc_score:.4f}")
        return ensemble_pred
    
    def compare_advanced_models(self):
        """Compare performance of all advanced models"""
        comparison_df = pd.DataFrame({
            'Model': list(self.results.keys()),
            'AUC_Score': [results['auc_score'] for results in self.results.values()]
        })
        
        comparison_df = comparison_df.sort_values('AUC_Score', ascending=False)
        logger.info("Advanced models comparison:")
        logger.info(comparison_df)
        
        return comparison_df
    
    def get_best_model(self):
        """Get the best performing model"""
        best_model_name = max(self.results.keys(), 
                             key=lambda x: self.results[x]['auc_score'])
        best_model = self.models.get(best_model_name)
        best_score = self.results[best_model_name]['auc_score']
        
        logger.info(f"Best model: {best_model_name} with AUC: {best_score:.4f}")
        
        return best_model_name, best_model, best_score
```

### Step 8: Hyperparameter Optimization

#### 8.1 Optuna-based Hyperparameter Tuning
```python
# src/models/hyperparameter_tuning.py
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import logging

logger = logging.getLogger(__name__)

class HyperparameterOptimizer:
    """Hyperparameter optimization using Optuna"""
    
    def __init__(self, X_train, y_train, n_trials: int = 100):
        self.X_train = X_train
        self.y_train = y_train
        self.n_trials = n_trials
        self.best_params = {}
        self.best_score = 0
        
    def objective_xgboost(self, trial):
        """Optuna objective function for XGBoost"""
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0, 0.5),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 1),
            'scale_pos_weight': len(self.y_train[self.y_train == 0]) / len(self.y_train[self.y_train == 1])
        }
        
        model = xgb.XGBClassifier(
            random_state=42,
            eval_metric='auc',
            **params
        )
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, self.X_train, self.y_train, 
                                cv=cv, scoring='roc_auc', n_jobs=-1)
        
        return scores.mean()
    
    def objective_lightgbm(self, trial):
        """Optuna objective function for LightGBM"""
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 300),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 1),
            'class_weight': 'balanced'
        }
        
        model = lgb.LGBMClassifier(
            random_state=42,
            **params
        )
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, self.X_train, self.y_train, 
                                cv=cv, scoring='roc_auc', n_jobs=-1)
        
        return scores.mean()
    
    def objective_catboost(self, trial):
        """Optuna objective function for CatBoost"""
        params = {
            'iterations': trial.suggest_int('iterations', 50, 300),
            'depth': trial.suggest_int('depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
            'border_count': trial.suggest_int('border_count', 32, 255),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
            'random_strength': trial.suggest_float('random_strength', 0, 1),
            'class_weights': [1, 2]  # Handle class imbalance
        }
        
        model = cb.CatBoostClassifier(
            random_state=42,
            verbose=False,
            **params
        )
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, self.X_train, self.y_train, 
                                cv=cv, scoring='roc_auc', n_jobs=-1)
        
        return scores.mean()
    
    def optimize_model(self, model_type: str = 'xgboost'):
        """Run hyperparameter optimization for specified model"""
        logger.info(f"Starting hyperparameter optimization for {model_type}")
        
        # Choose objective function
        if model_type == 'xgboost':
            objective_func = self.objective_xgboost
        elif model_type == 'lightgbm':
            objective_func = self.objective_lightgbm
        elif model_type == 'catboost':
            objective_func = self.objective_catboost
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Create study
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=42)
        )
        
        # Run optimization
        study.optimize(objective_func, n_trials=self.n_trials, n_jobs=-1)
        
        self.best_params[model_type] = study.best_params
        self.best_score = study.best_value
        
        logger.info(f"Best parameters for {model_type}: {study.best_params}")
        logger.info(f"Best CV score: {study.best_value:.4f}")
        
        return study.best_params, study.best_value
    
    def plot_optimization_history(self, study, model_type: str):
        """Plot optimization history"""
        import optuna.visualization as vis
        
        # Optimization history
        fig = vis.plot_optimization_history(study)
        fig.write_html(f"reports/figures/optuna_history_{model_type}.html")
        
        # Parameter importance
        fig = vis.plot_param_importances(study)
        fig.write_html(f"reports/figures/optuna_importance_{model_type}.html")
        
        # Parallel coordinate plot
        fig = vis.plot_parallel_coordinate(study)
        fig.write_html(f"reports/figures/optuna_parallel_{model_type}.html")
```

### Step 9: Model Interpretation with SHAP

#### 9.1 SHAP Analysis Implementation
```python
# src/models/model_interpretation.py
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logger = logging.getLogger(__name__)

class ModelInterpreter:
    """Model interpretation using SHAP values"""
    
    def __init__(self, model, X_train, feature_names):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
        
    def create_explainer(self, model_type: str = 'tree'):
        """Create SHAP explainer for the model"""
        logger.info(f"Creating SHAP explainer for {model_type} model")
        
        if model_type in ['tree', 'xgboost', 'lightgbm', 'catboost']:
            self.explainer = shap.TreeExplainer(self.model)
        elif model_type == 'linear':
            self.explainer = shap.LinearExplainer(self.model, self.X_train)
        else:
            self.explainer = shap.KernelExplainer(self.model.predict, self.X_train)
            
        logger.info("SHAP explainer created successfully")
        
    def calculate_shap_values(self, X_sample=None, sample_size: int = 1000):
        """Calculate SHAP values for sample data"""
        if X_sample is None:
            # Sample data for efficiency
            if len(self.X_train) > sample_size:
                sample_idx = np.random.choice(len(self.X_train), sample_size, replace=False)
                X_sample = self.X_train.iloc[sample_idx]
            else:
                X_sample = self.X_train
        
        logger.info(f"Calculating SHAP values for {len(X_sample)} samples")
        
        self.shap_values = self.explainer.shap_values(X_sample)
        
        if isinstance(self.shap_values, list):
            # For binary classification, use positive class
            self.shap_values = self.shap_values[1]
            
        logger.info("SHAP values calculated successfully")
        return self.shap_values
    
    def plot_summary(self, save_path: str = None):
        """Plot SHAP summary plot"""
        plt.figure(figsize=(12, 8))
        
        shap.summary_plot(
            self.shap_values,
            self.X_train,
            feature_names=self.feature_names,
            show=False
        )
        
        plt.title('SHAP Summary Plot')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"SHAP summary plot saved to {save_path}")
        
        plt.close()
    
    def plot_feature_importance(self, max_features: int = 20, save_path: str = None):
        """Plot SHAP feature importance"""
        plt.figure(figsize=(10, 8))
        
        shap.summary_plot(
            self.shap_values,
            self.X_train,
            feature_names=self.feature_names,
            plot_type="bar",
            max_display=max_features,
            show=False
        )
        
        plt.title('SHAP Feature Importance')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"SHAP feature importance plot saved to {save_path}")
        
        plt.close()
    
    def plot_dependence(self, feature_name: str, save_path: str = None):
        """Plot SHAP dependence plot for specific feature"""
        feature_idx = self.feature_names.index(feature_name)
        
        plt.figure(figsize=(10, 6))
        
        shap.dependence_plot(
            feature_idx,
            self.shap_values,
            self.X_train,
            feature_names=self.feature_names,
            show=False
        )
        
        plt.title(f'SHAP Dependence Plot: {feature_name}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"SHAP dependence plot saved to {save_path}")
        
        plt.close()
    
    def analyze_feature_interactions(self, feature1: str, feature2: str, 
                                   save_path: str = None):
        """Analyze interactions between two features"""
        feature1_idx = self.feature_names.index(feature1)
        feature2_idx = self.feature_names.index(feature2)
        
        plt.figure(figsize=(10, 6))
        
        shap.dependence_plot(
            feature1_idx,
            self.shap_values,
            self.X_train,
            feature_names=self.feature_names,
            interaction_index=feature2_idx,
            show=False
        )
        
        plt.title(f'Feature Interaction: {feature1} vs {feature2}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature interaction plot saved to {save_path}")
        
        plt.close()
    
    def get_top_features(self, n_features: int = 10) -> pd.DataFrame:
        """Get top features by SHAP importance"""
        feature_importance = np.abs(self.shap_values).mean(axis=0)
        
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': feature_importance
        }).sort_values('Importance', ascending=False)
        
        return importance_df.head(n_features)
    
    def analyze_individual_predictions(self, X_instance: pd.Series, 
                                     save_path: str = None):
        """Analyze individual prediction"""
        instance_shap = self.explainer.shap_values(X_instance.values.reshape(1, -1))
        
        if isinstance(instance_shap, list):
            instance_shap = instance_shap[1]
        
        plt.figure(figsize=(10, 8))
        
        shap.force_plot(
            self.explainer.expected_value[1] if isinstance(self.explainer.expected_value, list) else self.explainer.expected_value,
            instance_shap[0],
            X_instance,
            feature_names=self.feature_names,
            matplotlib=True,
            show=False
        )
        
        plt.title('Individual Prediction Explanation')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Individual prediction plot saved to {save_path}")
        
        plt.close()
```

### Step 10: Model Performance Dashboard

#### 10.1 Comprehensive Performance Metrics
```python
# src/models/model_evaluation.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_curve, precision_recall_curve, 
                           confusion_matrix, classification_report)
from sklearn.metrics import auc, f1_score, precision_score, recall_score
import logging

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation and visualization"""
    
    def __init__(self):
        self.metrics = {}
        
    def calculate_classification_metrics(self, y_true, y_pred, y_pred_proba):
        """Calculate comprehensive classification metrics"""
        metrics = {
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'auc_score': roc_auc_score(y_true, y_pred_proba)
        }
        
        # Add classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        metrics['classification_report'] = report
        
        return metrics
    
    def plot_roc_curve(self, y_true, y_pred_proba, model_name: str, 
                      save_path: str = None):
        """Plot ROC curve"""
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(f"{save_path}/roc_curve_{model_name}.png", 
                      dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved for {model_name}")
        
        plt.close()
        return fpr, tpr, roc_auc
    
    def plot_precision_recall_curve(self, y_true, y_pred_proba, model_name: str,
                                   save_path: str = None):
        """Plot Precision-Recall curve"""
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AUC = {pr_auc:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(f"{save_path}/pr_curve_{model_name}.png", 
                      dpi=300, bbox_inches='tight')
            logger.info(f"PR curve saved for {model_name}")
        
        plt.close()
        return precision, recall, pr_auc
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name: str,
                             save_path: str = None):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['No Churn', 'Churn'],
                   yticklabels=['No Churn', 'Churn'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Add accuracy information
        accuracy = (cm[0, 0] + cm[1, 1]) / cm.sum()
        plt.text(0.5, -0.1, f'Accuracy: {accuracy:.3f}', 
                ha='center', va='center', transform=plt.gca().transAxes)
        
        if save_path:
            plt.savefig(f"{save_path}/confusion_matrix_{model_name}.png", 
                      dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved for {model_name}")
        
        plt.close()
        return cm
    
    def plot_feature_importance(self, feature_importance: dict, model_name: str,
                               top_n: int = 20, save_path: str = None):
        """Plot feature importance"""
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), 
                               key=lambda x: x[1], reverse=True)[:top_n]
        
        features = [item[0] for item in sorted_features]
        importances = [item[1] for item in sorted_features]
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(features)), importances)
        plt.yticks(range(len(features)), features)
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Feature Importance - {model_name}')
        plt.gca().invert_yaxis()
        
        if save_path:
            plt.savefig(f"{save_path}/feature_importance_{model_name}.png", 
                      dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved for {model_name}")
        
        plt.close()
    
    def plot_threshold_analysis(self, y_true, y_pred_proba, model_name: str,
                               save_path: str = None):
        """Analyze different classification thresholds"""
        thresholds = np.arange(0.1, 1.0, 0.05)
        metrics = []
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            precision = precision_score(y_true, y_pred)
            recall = recall_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)
            
            metrics.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            })
        
        metrics_df = pd.DataFrame(metrics)
        
        plt.figure(figsize=(10, 6))
        plt.plot(metrics_df['threshold'], metrics_df['precision'], 
                label='Precision', marker='o')
        plt.plot(metrics_df['threshold'], metrics_df['recall'], 
                label='Recall', marker='s')
        plt.plot(metrics_df['threshold'], metrics_df['f1_score'], 
                label='F1-Score', marker='^')
        
        plt.xlabel('Classification Threshold')
        plt.ylabel('Score')
        plt.title(f'Threshold Analysis - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(f"{save_path}/threshold_analysis_{model_name}.png", 
                      dpi=300, bbox_inches='tight')
            logger.info(f"Threshold analysis saved for {model_name}")
        
        plt.close()
        
        # Find optimal threshold
        optimal_idx = metrics_df['f1_score'].idxmax()
        optimal_threshold = metrics_df.loc[optimal_idx, 'threshold']
        
        return metrics_df, optimal_threshold
    
    def generate_model_report(self, y_true, y_pred, y_pred_proba, 
                            model_name: str, feature_importance: dict = None,
                            save_path: str = None):
        """Generate comprehensive model evaluation report"""
        report = {}
        
        # Calculate metrics
        metrics = self.calculate_classification_metrics(y_true, y_pred, y_pred_proba)
        report['metrics'] = metrics
        
        # Generate plots
        self.plot_roc_curve(y_true, y_pred_proba, model_name, save_path)
        self.plot_precision_recall_curve(y_true, y_pred_proba, model_name, save_path)
        self.plot_confusion_matrix(y_true, y_pred, model_name, save_path)
        
        if feature_importance:
            self.plot_feature_importance(feature_importance, model_name, 
                                       save_path=save_path)
        
        # Threshold analysis
        threshold_df, optimal_threshold = self.plot_threshold_analysis(
            y_true, y_pred_proba, model_name, save_path
        )
        report['optimal_threshold'] = optimal_threshold
        
        logger.info(f"Model evaluation report generated for {model_name}")
        
        return report
```

### Step 11: Model Selection and Finalization

#### 11.1 Model Selection Process
```python
# src/models/model_selection.py
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import joblib
import logging

logger = logging.getLogger(__name__)

class ModelSelector:
    """Select the best model based on comprehensive evaluation"""
    
    def __init__(self):
        self.model_results = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        
    def add_model_results(self, model_name: str, model, results: dict):
        """Add model results for comparison"""
        self.model_results[model_name] = {
            'model': model,
            'results': results
        }
        
    def select_best_model(self, criteria: str = 'auc_score'):
        """Select best model based on specified criteria"""
        if criteria == 'auc_score':
            best_model = max(self.model_results.keys(), 
                           key=lambda x: self.model_results[x]['results']['auc_score'])
        elif criteria == 'f1_score':
            best_model = max(self.model_results.keys(), 
                           key=lambda x: self.model_results[x]['results']['metrics']['f1_score'])
        else:
            raise ValueError(f"Unknown criteria: {criteria}")
        
        self.best_model_name = best_model
        self.best_model = self.model_results[best_model]['model']
        self.best_score = self.model_results[best_model]['results']['auc_score']
        
        logger.info(f"Best model selected: {best_model} with {criteria}: {self.best_score:.4f}")
        
        return best_model, self.best_model, self.best_score
    
    def create_model_comparison_table(self) -> pd.DataFrame:
        """Create comparison table of all models"""
        comparison_data = []
        
        for model_name, model_data in self.model_results.items():
            results = model_data['results']
            metrics = results.get('metrics', {})
            
            comparison_data.append({
                'Model': model_name,
                'AUC_Score': results.get('auc_score', 0),
                'Precision': metrics.get('precision', 0),
                'Recall': metrics.get('recall', 0),
                'F1_Score': metrics.get('f1_score', 0),
                'Optimal_Threshold': results.get('optimal_threshold', 0.5)
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('AUC_Score', ascending=False)
        
        return comparison_df
    
    def save_best_model(self, save_path: str):
        """Save the best model"""
        if self.best_model is None:
            raise ValueError("No best model selected")
            
        model_path = f"{save_path}/best_model.pkl"
        joblib.dump(self.best_model, model_path)
        
        # Save model metadata
        metadata = {
            'model_name': self.best_model_name,
            'auc_score': self.best_score,
            'model_type': type(self.best_model).__name__
        }
        
        metadata_path = f"{save_path}/best_model_metadata.json"
        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Best model saved to {model_path}")
        logger.info(f"Model metadata saved to {metadata_path}")
```

---

## Model Development Pipeline

### Complete Training Pipeline
```python
# Complete pipeline script
# src/train_pipeline.py
import pandas as pd
import numpy as np
import logging
from pathlib import Path

# Import all modules
from src.data.data_loader import DataLoader
from src.data.data_cleaner import DataCleaner
from src.features.feature_engineering import FeatureEngineer
from src.models.train_test_split import DataSplitter
from src.models.baseline_models import BaselineModels
from src.models.advanced_models import AdvancedModels
from src.models.hyperparameter_tuning import HyperparameterOptimizer
from src.models.model_interpretation import ModelInterpreter
from src.models.model_evaluation import ModelEvaluator
from src.models.model_selection import ModelSelector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/training.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def main():
    """Main training pipeline"""
    
    # 1. Load data
    logger.info("Starting training pipeline...")
    loader = DataLoader("data/raw/Telco-Customer-Churn.csv")
    df = loader.load_data()
    loader.validate_data_structure(df)
    
    # 2. Clean data
    cleaner = DataCleaner()
    df_clean = cleaner.clean_data(df)
    
    # 3. Feature engineering
    engineer = FeatureEngineer()
    df_engineered = engineer.engineer_features(df_clean)
    
    # 4. Prepare features and target
    X = df_engineered.drop('Churn', axis=1)
    y = df_engineered['Churn'].map({'No': 0, 'Yes': 1})
    
    # 5. Split data
    splitter = DataSplitter()
    X_train, X_val, X_test, y_train, y_val, y_test = splitter.stratified_split(X, y)
    
    # 6. Train baseline models
    baseline = BaselineModels()
    baseline.train_logistic_regression(X_train, y_train, X_val, y_val)
    baseline.train_decision_tree(X_train, y_train, X_val, y_val)
    baseline.train_random_forest(X_train, y_train, X_val, y_val)
    
    # 7. Train advanced models
    advanced = AdvancedModels()
    advanced.train_xgboost(X_train, y_train, X_val, y_val)
    advanced.train_lightgbm(X_train, y_train, X_val, y_val)
    advanced.train_catboost(X_train, y_train, X_val, y_val)
    
    # 8. Hyperparameter optimization for best models
    logger.info("Starting hyperparameter optimization...")
    
    # Optimize XGBoost
    xgb_optimizer = HyperparameterOptimizer(X_train, y_train, n_trials=50)
    xgb_best_params, xgb_best_score = xgb_optimizer.optimize_model('xgboost')
    
    # Train optimized XGBoost
    import xgboost as xgb
    optimized_xgb = xgb.XGBClassifier(random_state=42, **xgb_best_params)
    optimized_xgb.fit(X_train, y_train)
    
    # 9. Evaluate all models
    evaluator = ModelEvaluator()
    selector = ModelSelector()
    
    # Collect results from all models
    models_to_evaluate = {
        'Logistic Regression': baseline.models['logistic_regression'],
        'Decision Tree': baseline.models['decision_tree'],
        'Random Forest': baseline.models['random_forest'],
        'XGBoost': advanced.models['xgboost'],
        'LightGBM': advanced.models['lightgbm'],
        'CatBoost': advanced.models['catboost'],
        'Optimized XGBoost': optimized_xgb
    }
    
    for model_name, model in models_to_evaluate.items():
        # Predict on validation set
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        
        # Evaluate
        results = evaluator.generate_model_report(
            y_val, y_pred, y_pred_proba, model_name, 
            save_path='reports/figures'
        )
        
        # Add to selector
        selector.add_model_results(model_name, model, results)
    
    # 10. Select best model
    best_model_name, best_model, best_score = selector.select_best_model()
    
    # 11. Final evaluation on test set
    logger.info("Final evaluation on test set...")
    y_test_pred = best_model.predict(X_test)
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    final_results = evaluator.generate_model_report(
        y_test, y_test_pred, y_test_pred_proba, 
        f"{best_model_name}_final", save_path='reports/figures'
    )
    
    # 12. Model interpretation
    logger.info("Generating model interpretation...")
    interpreter = ModelInterpreter(best_model, X_train, X_train.columns.tolist())
    interpreter.create_explainer('tree')
    interpreter.calculate_shap_values()
    
    interpreter.plot_summary('reports/figures/shap_summary.png')
    interpreter.plot_feature_importance(save_path='reports/figures/shap_importance.png')
    
    # 13. Save best model
    selector.save_best_model('models/best_model/')
    
    # 14. Create comparison table
    comparison_df = selector.create_model_comparison_table()
    comparison_df.to_csv('reports/model_comparison.csv', index=False)
    
    logger.info("Training pipeline completed successfully!")
    logger.info(f"Best model: {best_model_name} with AUC: {best_score:.4f}")

if __name__ == "__main__":
    main()
```

---

## Deployment & Production

### Step 12: FastAPI Application

#### 12.1 FastAPI App Structure
```python
# deployment/fastapi_app/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import logging
from typing import Dict, Any
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="API for predicting customer churn probability",
    version="1.0.0"
)

# Load model and preprocessing objects
MODEL_PATH = os.getenv("MODEL_PATH", "models/best_model/best_model.pkl")
PREPROCESSOR_PATH = os.getenv("PREPROCESSOR_PATH", "models/preprocessor.pkl")

try:
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    logger.info("Model and preprocessor loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {str(e)}")
    raise

# Define input schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: str

class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: str
    confidence: str
    model_version: str = "1.0.0"

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

# Prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict_churn(customer_data: CustomerData):
    try:
        # Convert input data to DataFrame
        input_df = pd.DataFrame([customer_data.dict()])
        
        # Preprocess the data
        processed_data = preprocessor.transform(input_df)
        
        # Make prediction
        churn_probability = model.predict_proba(processed_data)[:, 1][0]
        churn_prediction = "Yes" if churn_probability >= 0.5 else "No"
        
        # Determine confidence level
        if churn_probability >= 0.8 or churn_probability <= 0.2:
            confidence = "High"
        elif churn_probability >= 0.6 or churn_probability <= 0.4:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        logger.info(f"Prediction made: {churn_prediction} with probability {churn_probability:.3f}")
        
        return PredictionResponse(
            churn_probability=float(churn_probability),
            churn_prediction=churn_prediction,
            confidence=confidence
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# Batch prediction endpoint
@app.post("/predict/batch")
async def predict_batch(customers: list[CustomerData]):
    try:
        results = []
        
        for customer in customers:
            result = await predict_churn(customer)
            results.append(result)
        
        return {"predictions": results, "count": len(results)}
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

# Model information endpoint
@app.get("/model/info")
async def model_info():
    return {
        "model_type": type(model).__name__,
        "features": len(model.feature_importances_) if hasattr(model, 'feature_importances_') else "Unknown",
        "version": "1.0.0",
        "last_updated": "2025-01-01"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

#### 12.2 FastAPI Requirements
```python
# deployment/fastapi_app/requirements.txt
fastapi==0.104.1
uvicorn==0.24.0
pandas==1.5.3
numpy==1.24.3
scikit-learn==1.3.0
xgboost==1.7.6
pydantic==2.5.0
python-multipart==0.0.6
```

### Step 13: Streamlit Application

#### 13.1 Streamlit App Implementation
```python
# deployment/streamlit_app/app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-card {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    .metric-card {
        text-align: center;
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #ffffff;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Load model (fallback to API)
@st.cache_resource
def load_model():
    try:
        model = joblib.load('models/best_model/best_model.pkl')
        return model, 'local'
    except:
        return None, 'api'

# Header
st.markdown('<h1 class="main-header">📊 Telco Customer Churn Predictor</h1>', 
           unsafe_allow_html=True)

# Load model
model, model_type = load_model()

# Create sidebar for input
with st.sidebar:
    st.header("📝 Customer Information")
    
    # Customer demographics
    st.subheader("Demographics")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    
    # Services
    st.subheader("Services")
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    
    # Additional services
    st.subheader("Additional Services")
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    
    # Account information
    st.subheader("Account Information")
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", 
        "Credit card (automatic)"
    ])
    
    # Charges
    st.subheader("Charges")
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=600.0)

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📈 Prediction Results")
    
    # Create prediction button
    if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
        # Prepare input data
        input_data = {
            "gender": gender,
            "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": str(total_charges)
        }
        
        # Make prediction
        with st.spinner("Making prediction..."):
            if model_type == 'local' and model:
                # Local prediction
                input_df = pd.DataFrame([input_data])
                churn_probability = model.predict_proba(input_df)[:, 1][0]
                churn_prediction = "Yes" if churn_probability >= 0.5 else "No"
            else:
                # API prediction
                try:
                    response = requests.post("http://localhost:8000/predict", 
                                           json=input_data)
                    result = response.json()
                    churn_probability = result['churn_probability']
                    churn_prediction = result['churn_prediction']
                except:
                    st.error("Unable to make prediction. Please check API connection.")
                    st.stop()
        
        # Display results
        st.markdown("### 🎯 Prediction Results")
        
        # Create columns for metrics
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        
        with metric_col1:
            st.markdown(
                f'<div class="metric-card"><h3>Churn Probability</h3>'
                f'<h2 style="color: {"red" if churn_probability > 0.5 else "green"}">'
                f'{churn_probability:.1%}</h2></div>',
                unsafe_allow_html=True
            )
        
        with metric_col2:
            color = "red" if churn_prediction == "Yes" else "green"
            st.markdown(
                f'<div class="metric-card"><h3>Prediction</h3>'
                f'<h2 style="color: {color}">{churn_prediction}</h2></div>',
                unsafe_allow_html=True
            )
        
        with metric_col3:
            confidence = "High" if churn_probability >= 0.8 or churn_probability <= 0.2 else "Medium"
            st.markdown(
                f'<div class="metric-card"><h3>Confidence</h3>'
                f'<h2>{confidence}</h2></div>',
                unsafe_allow_html=True
            )
        
        # Additional insights
        st.markdown("### 💡 Insights")
        
        if churn_prediction == "Yes":
            st.warning("⚠️ This customer is likely to churn!")
            st.info("Consider implementing retention strategies such as:")
            st.write("• Offer discounts or promotions")
            st.write("• Provide better customer support")
            st.write("• Review service packages")
        else:
            st.success("✅ This customer is likely to stay!")
            st.info("Continue providing excellent service to maintain satisfaction.")
        
        # Feature importance (if available)
        if model_type == 'local' and hasattr(model, 'feature_importances_'):
            st.markdown("### 📊 Top Contributing Factors")
            
            # Get feature importances
            feature_importance = pd.DataFrame({
                'feature': model.feature_names_in_,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False).head(5)
            
            st.dataframe(feature_importance, hide_index=True)

with col2:
    st.header("📋 Customer Summary")
    
    # Display customer summary
    summary_data = {
        "Tenure": f"{tenure} months",
        "Monthly Charges": f"${monthly_charges:.2f}",
        "Total Charges": f"${total_charges:.2f}",
        "Contract Type": contract,
        "Internet Service": internet_service,
        "Additional Services": sum([
            online_security == "Yes",
            online_backup == "Yes", 
            device_protection == "Yes",
            tech_support == "Yes",
            streaming_tv == "Yes",
            streaming_movies == "Yes"
        ])
    }
    
    for key, value in summary_data.items():
        st.write(f"**{key}:** {value}")

# Footer
st.markdown("---")
st.markdown(
    "Made with ❤️ using Streamlit | "
    "For questions, contact: support@telco-churn.com"
)
```

### Step 14: Docker Containerization

#### 14.1 Dockerfile for FastAPI
```dockerfile
# deployment/docker/Dockerfile.fastapi
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY deployment/fastapi_app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY deployment/fastapi_app/ .
COPY models/ ./models/

# Expose port
EXPOSE 8000

# Run application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### 14.2 Dockerfile for Streamlit
```dockerfile
# deployment/docker/Dockerfile.streamlit
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY deployment/streamlit_app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY deployment/streamlit_app/ .
COPY models/ ./models/

# Expose port
EXPOSE 8501

# Run application
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

#### 14.3 Docker Compose Configuration
```yaml
# deployment/docker/docker-compose.yml
version: '3.8'

services:
  fastapi:
    build:
      context: ../..
      dockerfile: deployment/docker/Dockerfile.fastapi
    ports:
      - "8000:8000"
    environment:
      - MODEL_PATH=models/best_model/best_model.pkl
      - PREPROCESSOR_PATH=models/preprocessor.pkl
    volumes:
      - ../../models:/app/models
    networks:
      - churn-network
    restart: unless-stopped

  streamlit:
    build:
      context: ../..
      dockerfile: deployment/docker/Dockerfile.streamlit
    ports:
      - "8501:8501"
    environment:
      - MODEL_PATH=models/best_model/best_model.pkl
      - PREPROCESSOR_PATH=models/preprocessor.pkl
    volumes:
      - ../../models:/app/models
    depends_on:
      - fastapi
    networks:
      - churn-network
    restart: unless-stopped

  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
    depends_on:
      - fastapi
      - streamlit
    networks:
      - churn-network
    restart: unless-stopped

networks:
  churn-network:
    driver: bridge
```

---

## CI/CD Pipeline

### Step 15: GitHub Actions Workflow

#### 15.1 CI Pipeline
```yaml
# .github/workflows/ci.yml
name: Continuous Integration

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    
    strategy:
      matrix:
        python-version: [3.8, 3.9, 3.10]
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python ${{ matrix.python-version }}
      uses: actions/setup-python@v4
      with:
        python-version: ${{ matrix.python-version }}
    
    - name: Cache pip packages
      uses: actions/cache@v3
      with:
        path: ~/.cache/pip
        key: ${{ runner.os }}-pip-${{ hashFiles('**/requirements.txt') }}
        restore-keys: |
          ${{ runner.os }}-pip-
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
        pip install pytest pytest-cov flake8 black isort
    
    - name: Lint with flake8
      run: |
        flake8 src/ --count --select=E9,F63,F7,F82 --show-source --statistics
        flake8 src/ --count --exit-zero --max-complexity=10 --max-line-length=88 --statistics
    
    - name: Format check with black
      run: |
        black --check src/
    
    - name: Import sort check with isort
      run: |
        isort --check-only src/
    
    - name: Run tests with pytest
      run: |
        pytest tests/ --cov=src/ --cov-report=xml --cov-report=html
    
    - name: Upload coverage reports
      uses: codecov/codecov-action@v3
      with:
        file: ./coverage.xml
        flags: unittests
        name: codecov-umbrella
    
    - name: Run model training test
      run: |
        python src/train_pipeline.py --test-mode

  build:
    needs: test
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Build Docker images
      run: |
        docker build -f deployment/docker/Dockerfile.fastapi -t telco-churn-fastapi .
        docker build -f deployment/docker/Dockerfile.streamlit -t telco-churn-streamlit .
    
    - name: Test Docker containers
      run: |
        docker run -d --name fastapi-test -p 8000:8000 telco-churn-fastapi
        sleep 10
        curl -f http://localhost:8000/health || exit 1
        docker stop fastapi-test
        docker rm fastapi-test
```

#### 15.2 CD Pipeline
```yaml
# .github/workflows/cd.yml
name: Continuous Deployment

on:
  push:
    branches: [ main ]
    tags: [ 'v*' ]

jobs:
  deploy:
    runs-on: ubuntu-latest
    if: github.event_name == 'push' && contains(github.ref, 'refs/tags/')
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Configure AWS credentials
      uses: aws-actions/configure-aws-credentials@v2
      with:
        aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
        aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
        aws-region: us-east-1
    
    - name: Login to Amazon ECR
      id: login-ecr
      uses: aws-actions/amazon-ecr-login@v1
    
    - name: Build, tag, and push images to Amazon ECR
      env:
        ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
        ECR_REPOSITORY_FASTAPI: telco-churn-fastapi
        ECR_REPOSITORY_STREAMLIT: telco-churn-streamlit
        IMAGE_TAG: ${{ github.ref_name }}
      run: |
        # Build images
        docker build -f deployment/docker/Dockerfile.fastapi -t $ECR_REGISTRY/$ECR_REPOSITORY_FASTAPI:$IMAGE_TAG .
        docker build -f deployment/docker/Dockerfile.streamlit -t $ECR_REGISTRY/$ECR_REPOSITORY_STREAMLIT:$IMAGE_TAG .
        
        # Tag as latest
        docker tag $ECR_REGISTRY/$ECR_REPOSITORY_FASTAPI:$IMAGE_TAG $ECR_REGISTRY/$ECR_REPOSITORY_FASTAPI:latest
        docker tag $ECR_REGISTRY/$ECR_REPOSITORY_STREAMLIT:$IMAGE_TAG $ECR_REGISTRY/$ECR_REPOSITORY_STREAMLIT:latest
        
        # Push images
        docker push $ECR_REGISTRY/$ECR_REPOSITORY_FASTAPI:$IMAGE_TAG
        docker push $ECR_REGISTRY/$ECR_REPOSITORY_FASTAPI:latest
        docker push $ECR_REGISTRY/$ECR_REPOSITORY_STREAMLIT:$IMAGE_TAG
        docker push $ECR_REGISTRY/$ECR_REPOSITORY_STREAMLIT:latest
    
    - name: Deploy to ECS
      run: |
        aws ecs update-service --cluster telco-churn-cluster --service fastapi-service --force-new-deployment
        aws ecs update-service --cluster telco-churn-cluster --service streamlit-service --force-new-deployment
    
    - name: Create GitHub Release
      uses: actions/create-release@v1
      env:
        GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
      with:
        tag_name: ${{ github.ref_name }}
        release_name: Release ${{ github.ref_name }}
        body: |
          Automated release of Telco Churn Prediction Model
          - Model version: ${{ github.ref_name }}
          - Docker images pushed to ECR
          - ECS services updated
        draft: false
        prerelease: false
```

---

## Best Practices & Recommendations

### Code Management Best Practices

#### 1. Git Workflow
```bash
# Initialize git repository
git init
git add .
git commit -m "Initial commit: Telco Churn Prediction project structure"

# Create branches for features
git checkout -b feature/data-engineering
git checkout -b feature/model-training
git checkout -b feature/deployment

# Use conventional commits
git commit -m "feat: add data validation pipeline"
git commit -m "fix: handle missing values in TotalCharges"
git commit -m "docs: update README with setup instructions"
```

#### 2. Environment Management
```bash
# Create environment file
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Freeze requirements
pip freeze > requirements.txt
```

#### 3. Testing Strategy
```python
# tests/test_models.py
import pytest
from src.models.baseline_models import BaselineModels
from sklearn.datasets import make_classification

def test_model_training():
    """Test model training functionality"""
    # Create synthetic data
    X, y = make_classification(n_samples=100, n_features=10, n_classes=2)
    
    # Test model training
    baseline = BaselineModels()
    model = baseline.train_logistic_regression(X, y, X, y)
    
    assert model is not None
    assert hasattr(model, 'predict')

def test_model_prediction_shape():
    """Test prediction output shape"""
    X, y = make_classification(n_samples=100, n_features=10, n_classes=2)
    
    baseline = BaselineModels()
    model = baseline.train_logistic_regression(X, y, X, y)
    predictions = model.predict(X)
    
    assert predictions.shape == y.shape
```

### Monitoring and Maintenance

#### 1. Model Monitoring
```python
# src/monitoring/model_monitoring.py
import pandas as pd
import numpy as np
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class ModelMonitor:
    """Monitor model performance in production"""
    
    def __init__(self, model_name: str, threshold: float = 0.05):
        self.model_name = model_name
        self.threshold = threshold
        self.performance_history = []
        
    def log_prediction(self, prediction_data: dict):
        """Log prediction for monitoring"""
        log_entry = {
            'timestamp': datetime.now(),
            'model_name': self.model_name,
            'prediction_id': prediction_data.get('prediction_id'),
            'features': prediction_data.get('features'),
            'prediction': prediction_data.get('prediction'),
            'probability': prediction_data.get('probability')
        }
        
        self.performance_history.append(log_entry)
        
    def calculate_drift(self, current_data: pd.DataFrame, 
                       reference_data: pd.DataFrame) -> dict:
        """Calculate data drift between current and reference data"""
        drift_metrics = {}
        
        for column in current_data.columns:
            if current_data[column].dtype in ['int64', 'float64']:
                # Calculate statistical drift
                current_mean = current_data[column].mean()
                reference_mean = reference_data[column].mean()
                
                drift_percentage = abs(current_mean - reference_mean) / reference_mean
                
                drift_metrics[column] = {
                    'drift_percentage': drift_percentage,
                    'current_mean': current_mean,
                    'reference_mean': reference_mean,
                    'alert': drift_percentage > self.threshold
                }
        
        return drift_metrics
    
    def generate_monitoring_report(self) -> dict:
        """Generate comprehensive monitoring report"""
        if not self.performance_history:
            return {"error": "No prediction history available"}
        
        df = pd.DataFrame(self.performance_history)
        
        report = {
            'total_predictions': len(df),
            'date_range': {
                'start': df['timestamp'].min(),
                'end': df['timestamp'].max()
            },
            'prediction_distribution': df['prediction'].value_counts().to_dict(),
            'avg_confidence': df['probability'].mean(),
            'alerts': self._check_alerts(df)
        }
        
        return report
    
    def _check_alerts(self, df: pd.DataFrame) -> list:
        """Check for various alert conditions"""
        alerts = []
        
        # Check for low confidence predictions
        low_confidence = df[df['probability'].between(0.4, 0.6)]
        if len(low_confidence) > len(df) * 0.2:  # More than 20% low confidence
            alerts.append({
                'type': 'low_confidence',
                'message': f'High percentage of low-confidence predictions: {len(low_confidence)/len(df)*100:.1f}%',
                'severity': 'warning'
            })
        
        # Check for prediction distribution shift
        recent_predictions = df.tail(100)  # Last 100 predictions
        if len(recent_predictions) > 0:
            churn_rate = recent_predictions['prediction'].mean()
            if churn_rate > 0.5 or churn_rate < 0.1:  # Unusual churn rate
                alerts.append({
                    'type': 'distribution_shift',
                    'message': f'Unusual churn rate detected: {churn_rate*100:.1f}%',
                    'severity': 'critical'
                })
        
        return alerts
```

### Performance Optimization

#### 1. Model Optimization
```python
# src/optimization/model_optimization.py
import numpy as np
from sklearn.model_selection import cross_val_score
import optuna
import logging

logger = logging.getLogger(__name__)

class ModelOptimizer:
    """Optimize model for production performance"""
    
    def optimize_for_speed(self, model_class, X_train, y_train):
        """Optimize model for inference speed"""
        def objective(trial):
            # Define hyperparameters for speed optimization
            if 'n_estimators' in model_class().get_params():
                n_estimators = trial.suggest_int('n_estimators', 10, 100)
            else:
                n_estimators = None
            
            if 'max_depth' in model_class().get_params():
                max_depth = trial.suggest_int('max_depth', 3, 10)
            else:
                max_depth = None
            
            # Create model with speed-optimized parameters
            params = {
                'n_estimators': n_estimators,
                'max_depth': max_depth,
                'n_jobs': 1  # Single thread for consistent timing
            }
            
            # Remove None values
            params = {k: v for k, v in params.items() if v is not None}
            
            model = model_class(**params, random_state=42)
            
            # Measure training time and score
            import time
            start_time = time.time()
            model.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            # Measure inference time
            start_time = time.time()
            _ = model.predict(X_train[:100])  # Small sample for timing
            inference_time = time.time() - start_time
            
            # Calculate score (trade-off between performance and speed)
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='roc_auc')
            avg_score = cv_scores.mean()
            
            # Combined objective (maximize score, minimize inference time)
            objective_value = avg_score - 0.1 * inference_time
            
            return objective_value
        
        # Run optimization
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=50)
        
        logger.info(f"Speed optimization completed. Best params: {study.best_params}")
        
        return study.best_params
    
    def quantize_model(self, model, X_sample):
        """Quantize model for reduced memory usage"""
        try:
            # For tree-based models, we can optimize by:
            # 1. Reducing precision of feature importances
            # 2. Optimizing tree structures
            
            if hasattr(model, 'feature_importances_'):
                # Reduce precision of feature importances
                original_importances = model.feature_importances_
                quantized_importances = np.round(original_importances, 4)
                model.feature_importances_ = quantized_importances
            
            logger.info("Model quantization completed")
            return model
            
        except Exception as e:
            logger.error(f"Model quantization failed: {str(e)}")
            return model
```

### Documentation Standards

#### 1. Code Documentation
```python
def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
    """
    Complete feature engineering pipeline for Telco churn data.
    
    This method applies a series of feature engineering transformations
    including derived features, interaction features, and scaling.
    
    Args:
        df (pd.DataFrame): Input dataframe with cleaned data
        
    Returns:
        pd.DataFrame: Dataframe with engineered features
        
    Raises:
        ValueError: If required columns are missing
        
    Example:
        >>> engineer = FeatureEngineer()
        >>> df_engineered = engineer.engineer_features(df_clean)
        >>> print(df_engineered.shape)
        
    Note:
        - Numerical features are automatically scaled
        - New features are created based on domain knowledge
        - Original features are preserved
        
    See Also:
        create_derived_features: Creates domain-specific features
        create_interaction_features: Creates feature interactions
        scale_numerical_features: Applies standard scaling
    """
```

#### 2. API Documentation
```markdown
# Telco Churn Prediction API Documentation

## Base URL
`https://api.telco-churn.com/v1`

## Authentication
All endpoints require an API key passed in the header:
```
X-API-Key: your-api-key
```

## Endpoints

### POST /predict
Predict churn probability for a single customer.

**Request Body:**
```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  ...
}
```

**Response:**
```json
{
  "churn_probability": 0.75,
  "churn_prediction": "Yes",
  "confidence": "High",
  "model_version": "1.0.0"
}
```

**Status Codes:**
- 200: Success
- 400: Bad Request
- 500: Internal Server Error
```

---

## Conclusion

This comprehensive documentation provides a complete guide for building an end-to-end machine learning pipeline for Telco Customer Churn prediction. The project demonstrates industry best practices including:

1. **Robust Data Processing**: Comprehensive data cleaning and validation
2. **Advanced Feature Engineering**: Domain-specific feature creation
3. **Multiple Model Comparison**: Baseline to advanced models
4. **Hyperparameter Optimization**: Automated tuning with Optuna
5. **Model Interpretation**: SHAP analysis for transparency
6. **Production Deployment**: FastAPI and Streamlit applications
7. **Containerization**: Docker for consistent deployment
8. **CI/CD Pipeline**: Automated testing and deployment

### Key Takeaways

1. **Always start with EDA**: Understanding your data is crucial
2. **Feature engineering matters**: Domain knowledge improves model performance
3. **Compare multiple models**: Different algorithms work better for different datasets
4. **Optimize for production**: Consider inference speed and resource usage
5. **Monitor continuously**: Model performance can degrade over time
6. **Document everything**: Good documentation saves time in the long run

### Next Steps

1. **Implement A/B testing** for model comparison in production
2. **Set up automated retraining** pipelines
3. **Add real-time monitoring** dashboards
4. **Implement explainable AI** features for business users
5. **Scale to handle** larger datasets and higher traffic

### Resources and References

- [IBM Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [Optuna Documentation](https://optuna.readthedocs.io/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Docker Documentation](https://docs.docker.com/)
- [GitHub Actions Documentation](https://docs.github.com/en/actions)

Remember to always refer to the latest documentation and best practices as the field of machine learning is constantly evolving.