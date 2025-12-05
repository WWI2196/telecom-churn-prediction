# Feature Selection and Engineering Guide

## Telco Customer Churn Prediction

---

## Table of Contents

- [Executive Summary](#executive-summary)
- [Original Dataset Overview](#original-dataset-overview)
- [Feature Selection Methodology](#feature-selection-methodology)
- [Feature Categories](#feature-categories)
- [Feature Engineering Process](#feature-engineering-process)
- [Encoding Strategies](#encoding-strategies)
- [Final Feature Set](#final-feature-set)
- [Feature Importance Analysis](#feature-importance-analysis)

---

## Executive Summary

This document provides a comprehensive explanation of the feature selection and engineering process used in the Telco Customer Churn Prediction model.

### Key Statistics

| Metric | Value |
|--------|-------|
| Original columns | 21 |
| Columns dropped | 1 (customerID) |
| Binary encoded features | 6 |
| One-hot encoded features | 9 to 21 columns |
| Derived/engineered features | 10 |
| Final feature count | 40 |

### Feature Transformation Pipeline

```mermaid
flowchart LR
    A[Raw Data<br/>21 columns] --> B[Drop ID<br/>20 columns]
    B --> C[Encode Features<br/>27 columns]
    C --> D[Engineer Features<br/>40 columns]
    D --> E[Scale<br/>40 features]
    E --> F[Model Input]
```

---

## Original Dataset Overview

The IBM Telco Customer Churn dataset contains information about a telecommunications company's customers and whether they churned.

### Dataset Schema

| Column | Type | Values | Description |
|--------|------|--------|-------------|
| customerID | String | 7043 unique | Unique identifier (DROPPED) |
| gender | Categorical | 2 | Male, Female |
| SeniorCitizen | Integer | 2 | 0 (No), 1 (Yes) |
| Partner | Categorical | 2 | Yes, No |
| Dependents | Categorical | 2 | Yes, No |
| tenure | Integer | 0-72 | Months with company |
| PhoneService | Categorical | 2 | Yes, No |
| MultipleLines | Categorical | 3 | Yes, No, No phone service |
| InternetService | Categorical | 3 | DSL, Fiber optic, No |
| OnlineSecurity | Categorical | 3 | Yes, No, No internet service |
| OnlineBackup | Categorical | 3 | Yes, No, No internet service |
| DeviceProtection | Categorical | 3 | Yes, No, No internet service |
| TechSupport | Categorical | 3 | Yes, No, No internet service |
| StreamingTV | Categorical | 3 | Yes, No, No internet service |
| StreamingMovies | Categorical | 3 | Yes, No, No internet service |
| Contract | Categorical | 3 | Month-to-month, One year, Two year |
| PaperlessBilling | Categorical | 2 | Yes, No |
| PaymentMethod | Categorical | 4 | Electronic check, Mailed check, etc. |
| MonthlyCharges | Float | Continuous | Monthly billing amount |
| TotalCharges | Float | Continuous | Total amount charged |
| Churn | Categorical | 2 | Yes, No (TARGET) |

### Feature Type Distribution

```mermaid
pie title "Original Feature Types"
    "Categorical (2 values)" : 6
    "Categorical (3 values)" : 8
    "Categorical (4 values)" : 1
    "Numeric" : 4
    "Target" : 1
    "ID (dropped)" : 1
```

---

## Feature Selection Methodology

Our feature selection process follows a structured approach combining multiple techniques.

### Selection Process Flow

```mermaid
flowchart TB
    subgraph "Phase 1: Domain Analysis"
        A1[Industry Research] --> A2[Known Churn Drivers]
        A2 --> A3[Contract, Tenure, Price]
    end

    subgraph "Phase 2: Statistical Analysis"
        B1[Correlation Analysis] --> B2[Chi-Square Tests]
        B2 --> B3[Variance Analysis]
    end

    subgraph "Phase 3: Model-Based Selection"
        C1[SHAP Values] --> C2[Feature Importance]
        C2 --> C3[RFE Validation]
    end

    subgraph "Phase 4: Business Validation"
        D1[Actionable Features] --> D2[No Data Leakage]
        D2 --> D3[Available at Prediction]
    end

    A3 --> E[Feature Candidates]
    B3 --> E
    C3 --> E
    D3 --> E
    E --> F[Final Feature Set]
```

### Selection Criteria

| Criterion | Method | Threshold |
|-----------|--------|-----------|
| Statistical significance | Chi-square, t-test | p < 0.05 |
| Correlation with target | Point-biserial | abs(r) > 0.05 |
| Feature importance | SHAP values | > 0.01 |
| Business relevance | Domain expertise | Actionable |

---

## Feature Categories

### Category Overview

```mermaid
mindmap
  root((Features))
    Demographics
      gender
      SeniorCitizen
      Partner
      Dependents
    Tenure
      tenure
      tenure_group
    Phone Services
      PhoneService
      MultipleLines
    Internet Services
      InternetService
      OnlineSecurity
      OnlineBackup
      DeviceProtection
      TechSupport
      StreamingTV
      StreamingMovies
    Contract
      Contract
      PaperlessBilling
      PaymentMethod
    Financial
      MonthlyCharges
      TotalCharges
```

### Category 1: Demographic Features

| Feature | Encoding | Churn Correlation | Decision |
|---------|----------|-------------------|----------|
| gender | Binary (Male=1) | Weak (p=0.5) | KEEP - baseline |
| SeniorCitizen | Already binary | Moderate (p<0.001) | KEEP - 42% churn rate |
| Partner | Binary (Yes=1) | Moderate (p<0.001) | KEEP - stability indicator |
| Dependents | Binary (Yes=1) | Moderate (p<0.001) | KEEP - stability indicator |

### Category 2: Service Tenure

```mermaid
xychart-beta
    title "Churn Rate by Tenure Group"
    x-axis ["0-1yr", "1-2yr", "2-4yr", "4-6yr", "6+yr"]
    y-axis "Churn Rate %" 0 --> 50
    bar [47, 35, 23, 13, 7]
```

| Feature | Encoding | Churn Correlation | Decision |
|---------|----------|-------------------|----------|
| tenure | Numeric | Strong (r=-0.35) | KEEP + ENGINEER |
| tenure_group | One-hot (5 bins) | Derived | KEEP - non-linear patterns |

### Category 3: Phone Services

| Feature | Encoding | Churn Correlation | Decision |
|---------|----------|-------------------|----------|
| PhoneService | Binary (Yes=1) | Weak | KEEP - baseline |
| MultipleLines | One-hot (3) | Weak | KEEP - may interact |

### Category 4: Internet Services

```mermaid
xychart-beta
    title "Churn Rate by Internet Service Type"
    x-axis ["No Internet", "DSL", "Fiber Optic"]
    y-axis "Churn Rate %" 0 --> 45
    bar [7, 19, 42]
```

| Feature | Encoding | Churn Rate Without | Churn Rate With | Decision |
|---------|----------|-------------------|-----------------|----------|
| InternetService | One-hot (3) | N/A | Fiber: 42%, DSL: 19% | KEEP |
| OnlineSecurity | One-hot (3) | 42% | 15% | KEEP |
| OnlineBackup | One-hot (3) | 40% | 22% | KEEP |
| DeviceProtection | One-hot (3) | 39% | 23% | KEEP |
| TechSupport | One-hot (3) | 42% | 15% | KEEP |
| StreamingTV | One-hot (3) | ~26% | ~26% | KEEP |
| StreamingMovies | One-hot (3) | ~26% | ~26% | KEEP |

### Category 5: Contract and Billing

```mermaid
xychart-beta
    title "Churn Rate by Contract Type"
    x-axis ["Month-to-Month", "One Year", "Two Year"]
    y-axis "Churn Rate %" 0 --> 50
    bar [43, 11, 3]
```

| Feature | Encoding | Churn Impact | Decision |
|---------|----------|--------------|----------|
| Contract | One-hot (3) | STRONGEST predictor | KEEP + ENGINEER |
| PaperlessBilling | Binary (Yes=1) | 34% vs 16% churn | KEEP |
| PaymentMethod | One-hot (4) | E-check: 45% churn | KEEP |

### Category 6: Financial Features

```mermaid
xychart-beta
    title "Churn Rate by Monthly Charges"
    x-axis ["<$35", "$35-70", ">$70"]
    y-axis "Churn Rate %" 0 --> 40
    bar [15, 25, 35]
```

| Feature | Encoding | Correlation | Decision |
|---------|----------|-------------|----------|
| MonthlyCharges | Numeric | r=0.19 | KEEP + ENGINEER |
| TotalCharges | Numeric | r=-0.20 | KEEP + ENGINEER |

---

## Feature Engineering Process

### Derived Features Overview

```mermaid
flowchart TB
    subgraph "Input Features"
        A[tenure]
        B[MonthlyCharges]
        C[TotalCharges]
        D[Contract]
    end

    subgraph "Derived Features"
        E[avg_monthly_charges<br/>TotalCharges / tenure]
        F[tenure_to_charge_ratio<br/>tenure / MonthlyCharges]
        G[total_to_monthly_ratio<br/>TotalCharges / MonthlyCharges]
        H[is_high_value<br/>Monthly > median]
        I[contract_tenure_interaction<br/>contract_score * tenure]
    end

    A --> E
    B --> E
    C --> E
    
    A --> F
    B --> F
    
    C --> G
    B --> G
    
    B --> H
    
    A --> I
    D --> I
```

### Engineered Features Detail

| Feature | Formula | Rationale |
|---------|---------|-----------|
| avg_monthly_charges | TotalCharges / max(tenure, 1) | Historical spending pattern |
| tenure_to_charge_ratio | tenure / max(MonthlyCharges, 1) | Value perception |
| total_to_monthly_ratio | TotalCharges / max(MonthlyCharges, 1) | Customer lifetime |
| is_high_value | MonthlyCharges > median | Binary high-value flag |
| tenure_group_* | Binned tenure (5 bins) | Non-linear tenure effects |
| contract_tenure_interaction | contract_score * log(tenure+1) | Commitment strength |

### Feature Engineering Code

```python
# Location: src/features/feature_engineering.py

class FeatureEngineer:
    def create_derived_features(self, df):
        df['avg_monthly_charges'] = df['TotalCharges'] / df['tenure'].clip(lower=1)
        df['tenure_to_charge_ratio'] = df['tenure'] / df['MonthlyCharges'].clip(lower=1)
        df['total_to_monthly_ratio'] = df['TotalCharges'] / df['MonthlyCharges'].clip(lower=1)
        df['is_high_value'] = (df['MonthlyCharges'] > df['MonthlyCharges'].median()).astype(int)
        return df
    
    def create_interaction_features(self, df):
        contract_map = {'Month-to-month': 1, 'One year': 2, 'Two year': 3}
        contract_score = df['Contract'].map(contract_map)
        df['contract_tenure_interaction'] = contract_score * np.log1p(df['tenure'])
        return df
```

---

## Encoding Strategies

### Encoding Decision Tree

```mermaid
flowchart TB
    A[Feature] --> B{Type?}
    
    B -->|Binary Category| C[Binary Encode<br/>Yes=1, No=0]
    B -->|Multi Category| D{Ordinal?}
    B -->|Numeric| E[Keep as-is<br/>Scale later]
    
    D -->|Yes| F[Ordinal Encode<br/>0, 1, 2, ...]
    D -->|No| G[One-Hot Encode<br/>Drop first]
```

### Encoding Summary

| Strategy | Features | Result |
|----------|----------|--------|
| Binary | gender, Partner, Dependents, PhoneService, PaperlessBilling, SeniorCitizen | 6 columns |
| One-Hot | MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaymentMethod | 21 columns |
| Numeric | tenure, MonthlyCharges, TotalCharges | 3 columns |
| Engineered | avg_monthly, tenure_ratio, total_ratio, is_high_value, 5 tenure groups, contract_interaction | 10 columns |

---

## Final Feature Set

### Complete Feature List

```mermaid
flowchart TB
    subgraph "Binary Encoded (6)"
        B1[gender]
        B2[SeniorCitizen]
        B3[Partner]
        B4[Dependents]
        B5[PhoneService]
        B6[PaperlessBilling]
    end

    subgraph "One-Hot Encoded (21)"
        O1[MultipleLines_*]
        O2[InternetService_*]
        O3[OnlineSecurity_*]
        O4[OnlineBackup_*]
        O5[DeviceProtection_*]
        O6[TechSupport_*]
        O7[StreamingTV_*]
        O8[StreamingMovies_*]
        O9[Contract_*]
        O10[PaymentMethod_*]
    end

    subgraph "Numeric (3)"
        N1[tenure]
        N2[MonthlyCharges]
        N3[TotalCharges]
    end

    subgraph "Engineered (10)"
        E1[avg_monthly_charges]
        E2[tenure_to_charge_ratio]
        E3[total_to_monthly_ratio]
        E4[is_high_value]
        E5[tenure_group_*]
        E6[contract_tenure_interaction]
    end
```

### Feature Count Summary

```mermaid
pie title "Final Feature Distribution (40 total)"
    "Binary Encoded" : 6
    "One-Hot Encoded" : 21
    "Numeric" : 3
    "Engineered" : 10
```

---

## Feature Importance Analysis

### Top 10 Features by SHAP Value

```mermaid
xychart-beta
    title "SHAP Feature Importance"
    x-axis ["Contract-Tenure", "Tenure-Charge", "Fiber", "Monthly", "E-Check", "tenure", "Two Year", "TechSupport", "Security", "Paperless"]
    y-axis "SHAP Value" 0 --> 0.70
    bar [0.61, 0.24, 0.23, 0.21, 0.15, 0.14, 0.12, 0.10, 0.09, 0.08]
```

### Feature Importance Rankings

| Rank | Feature | SHAP Value | Category |
|:----:|---------|:----------:|----------|
| 1 | contract_tenure_interaction | 0.61 | Engineered |
| 2 | tenure_to_charge_ratio | 0.24 | Engineered |
| 3 | InternetService_Fiber optic | 0.23 | One-Hot |
| 4 | MonthlyCharges | 0.21 | Numeric |
| 5 | PaymentMethod_Electronic check | 0.15 | One-Hot |
| 6 | tenure | 0.14 | Numeric |
| 7 | Contract_Two year | 0.12 | One-Hot |
| 8 | TechSupport_Yes | 0.10 | One-Hot |
| 9 | OnlineSecurity_Yes | 0.09 | One-Hot |
| 10 | PaperlessBilling | 0.08 | Binary |

### Key Insights

```mermaid
flowchart LR
    subgraph "Top Insights"
        A[Engineered features<br/>rank highest]
        B[Contract + Tenure<br/>interaction critical]
        C[Fiber optic<br/>high churn risk]
        D[E-check payment<br/>warning signal]
    end
```

1. **Engineered features dominate**: The top 2 features are both engineered, validating the feature engineering process
2. **Contract-tenure interaction is key**: This single feature captures the combined effect of commitment level and relationship length
3. **Service type matters**: Fiber optic internet correlates with higher churn, likely due to higher expectations
4. **Payment behavior is predictive**: Electronic check users have the highest churn rate

---

## Code References

### Feature Engineering Pipeline

```
src/features/
├── feature_engineering.py    # FeatureEngineer class
│   ├── create_derived_features()
│   ├── create_interaction_features()
│   └── engineer_features()
└── __init__.py

deployment/fastapi_app/
├── main.py                   # Preprocessing in API
│   ├── preprocess_customer()
│   ├── Binary encoding
│   ├── One-hot encoding
│   └── Feature ordering
```

### Reproducing Feature Engineering

```python
from src.features.feature_engineering import FeatureEngineer

# Initialize engineer
engineer = FeatureEngineer()

# Apply to dataframe
df_engineered = engineer.engineer_features(df_raw)

# Expected output: 40 features
print(f"Feature count: {df_engineered.shape[1]}")
```
