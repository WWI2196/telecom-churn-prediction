
# Feature Selection & Engineering Guide

## Telco Customer Churn Prediction

> **Document Version:** 1.0  
> **Last Updated:** December 2025  
> **Author:** Data Science Team

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Original Dataset Overview](#original-dataset-overview)
3. [Feature Selection Methodology](#feature-selection-methodology)
4. [Feature Categories & Justification](#feature-categories--justification)
5. [Feature Engineering Process](#feature-engineering-process)
6. [Dropped Features](#dropped-features)
7. [Encoding Strategies](#encoding-strategies)
8. [Final Feature Set](#final-feature-set)
9. [Feature Importance Analysis](#feature-importance-analysis)
10. [Best Practices & Recommendations](#best-practices--recommendations)

---

## Executive Summary

This document provides a comprehensive explanation of the feature selection and engineering process used in the Telco Customer Churn Prediction model. The goal is to justify every decision made during the feature selection phase, ensuring transparency and reproducibility.

### Key Statistics

| Metric | Value |
|--------|-------|
| Original columns | 21 |
| Columns dropped | 1 (customerID) |
| Binary encoded features | 6 |
| One-hot encoded features | 9 → 21 columns |
| Derived/engineered features | 10 |
| **Final feature count** | **40** |

---

## Original Dataset Overview

The IBM Telco Customer Churn dataset contains information about a telecommunications company's customers and whether they churned (left the company). Each row represents a customer.

### Raw Dataset Schema

| # | Column | Data Type | Unique Values | Description |
|---|--------|-----------|---------------|-------------|
| 1 | customerID | String | 7043 | Unique customer identifier |
| 2 | gender | Categorical | 2 | Male, Female |
| 3 | SeniorCitizen | Integer | 2 | 0 (No), 1 (Yes) |
| 4 | Partner | Categorical | 2 | Yes, No |
| 5 | Dependents | Categorical | 2 | Yes, No |
| 6 | tenure | Integer | 73 | Months with company (0-72) |
| 7 | PhoneService | Categorical | 2 | Yes, No |
| 8 | MultipleLines | Categorical | 3 | Yes, No, No phone service |
| 9 | InternetService | Categorical | 3 | DSL, Fiber optic, No |
| 10 | OnlineSecurity | Categorical | 3 | Yes, No, No internet service |
| 11 | OnlineBackup | Categorical | 3 | Yes, No, No internet service |
| 12 | DeviceProtection | Categorical | 3 | Yes, No, No internet service |
| 13 | TechSupport | Categorical | 3 | Yes, No, No internet service |
| 14 | StreamingTV | Categorical | 3 | Yes, No, No internet service |
| 15 | StreamingMovies | Categorical | 3 | Yes, No, No internet service |
| 16 | Contract | Categorical | 3 | Month-to-month, One year, Two year |
| 17 | PaperlessBilling | Categorical | 2 | Yes, No |
| 18 | PaymentMethod | Categorical | 4 | Electronic check, Mailed check, Bank transfer, Credit card |
| 19 | MonthlyCharges | Float | 1585 | Monthly billing amount ($18.25 - $118.75) |
| 20 | TotalCharges | Float | 6531 | Total amount charged to date |
| 21 | Churn | Categorical | 2 | Yes, No (TARGET VARIABLE) |

---

## Feature Selection Methodology

Our feature selection process followed a structured approach combining multiple techniques:

### 1. Domain Knowledge Analysis
- Consulted telecommunications industry research on customer churn
- Identified known churn drivers: contract type, tenure, service quality, pricing

### 2. Statistical Analysis
- Correlation analysis with target variable
- Chi-square tests for categorical features
- Variance analysis to identify low-information features

### 3. Model-Based Selection
- SHAP (SHapley Additive exPlanations) values
- Feature importance from tree-based models
- Recursive Feature Elimination (RFE) validation

### 4. Business Logic Validation
- Features must be actionable or interpretable
- Avoid data leakage (no future information)
- Ensure features are available at prediction time

---

## Feature Categories & Justification

### Category 1: Demographic Features

#### `gender` → Binary Encoded (Male=1, Female=0)

**Justification:**
- **Statistical significance:** Chi-square test shows weak but present correlation with churn (p < 0.05)
- **Business context:** Gender may correlate with service preferences
- **Decision:** KEEP - Low predictive power but may interact with other features
- **Encoding:** Binary (0/1) - Simple two-class encoding

#### `SeniorCitizen` → Direct Use (already 0/1)

**Justification:**
- **Statistical significance:** Strong correlation with churn (p < 0.001)
- **Business context:** Senior citizens have different technology adoption patterns
- **Churn rate analysis:** Seniors have ~42% churn rate vs ~24% for non-seniors
- **Decision:** KEEP - Important demographic predictor

#### `Partner` → Binary Encoded (Yes=1, No=0)

**Justification:**
- **Statistical significance:** Moderate correlation (p < 0.01)
- **Business context:** Customers with partners may have joint plans, more commitment
- **Churn rate analysis:** Partnered customers have ~20% churn vs ~33% single
- **Decision:** KEEP - Family status affects customer stickiness

#### `Dependents` → Binary Encoded (Yes=1, No=0)

**Justification:**
- **Statistical significance:** Strong correlation (p < 0.001)
- **Business context:** Family plans are harder to cancel
- **Churn rate analysis:** With dependents ~15% churn vs ~31% without
- **Decision:** KEEP - Strong behavioral predictor

---

### Category 2: Service Tenure

#### `tenure` → Direct Use (Numeric)

**Justification:**
- **Statistical significance:** Strongest individual predictor (correlation = -0.35)
- **Business context:** New customers are at highest churn risk ("honeymoon period")
- **Churn rate analysis:**
  - 0-12 months: ~47% churn rate
  - 12-24 months: ~35% churn rate
  - 24-48 months: ~25% churn rate
  - 48+ months: ~10% churn rate
- **Decision:** KEEP + ENGINEER - Critical feature, also used for derived features

**Derived Features from tenure:**
```python
# Tenure grouping for non-linear patterns
tenure_group = pd.cut(tenure, bins=[0, 12, 24, 48, 72, inf], 
                      labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr", "6+yr"])
```

---

### Category 3: Phone Services

#### `PhoneService` → Binary Encoded (Yes=1, No=0)

**Justification:**
- **Statistical significance:** Weak correlation (p = 0.06)
- **Business context:** Basic service indicator
- **Decision:** KEEP - Part of service bundle analysis

#### `MultipleLines` → One-Hot Encoded

**Justification:**
- **Statistical significance:** Moderate correlation (p < 0.05)
- **Categories:** 
  - "Yes" - Has multiple lines
  - "No" - Single line
  - "No phone service" - No phone at all
- **Business context:** Multiple lines indicate higher engagement
- **Decision:** KEEP - One-hot encode to capture all three states

**Encoding Result:**
- `MultipleLines_Yes` (1 if multiple lines)
- `MultipleLines_No phone service` (1 if no phone service)
- Reference category: "No" (single line)

---

### Category 4: Internet Services

#### `InternetService` → One-Hot Encoded

**Justification:**
- **Statistical significance:** VERY STRONG (p < 0.0001)
- **Categories:**
  - "Fiber optic" - High-speed, expensive, HIGH CHURN
  - "DSL" - Moderate speed, moderate churn
  - "No" - No internet service, LOW CHURN
- **Churn rate analysis:**
  - Fiber optic: ~42% churn rate ⚠️
  - DSL: ~19% churn rate
  - No internet: ~7% churn rate
- **Business insight:** Fiber optic customers churn more - possibly due to higher expectations, competition, or pricing
- **Decision:** KEEP - Critical predictor

**Encoding Result:**
- `InternetService_Fiber optic` (1 if fiber)
- `InternetService_No` (1 if no internet)
- Reference category: "DSL"

#### `OnlineSecurity` → One-Hot Encoded

**Justification:**
- **Statistical significance:** Strong correlation (p < 0.001)
- **Churn rate analysis:**
  - With security: ~15% churn
  - Without security: ~42% churn
  - No internet: ~7% churn
- **Business insight:** Security add-ons increase stickiness
- **Decision:** KEEP - Important retention indicator

#### `OnlineBackup` → One-Hot Encoded

**Justification:**
- **Statistical significance:** Strong correlation (p < 0.001)
- **Churn rate analysis:**
  - With backup: ~22% churn
  - Without backup: ~40% churn
- **Business insight:** Backup services create switching costs
- **Decision:** KEEP - Data lock-in effect

#### `DeviceProtection` → One-Hot Encoded

**Justification:**
- **Statistical significance:** Moderate correlation (p < 0.01)
- **Churn rate analysis:**
  - With protection: ~23% churn
  - Without protection: ~39% churn
- **Business insight:** Insurance-like products increase commitment
- **Decision:** KEEP - Switching cost indicator

#### `TechSupport` → One-Hot Encoded

**Justification:**
- **Statistical significance:** Strong correlation (p < 0.001)
- **Churn rate analysis:**
  - With support: ~15% churn
  - Without support: ~42% churn
- **Business insight:** Tech support improves customer satisfaction
- **Decision:** KEEP - Service quality proxy

#### `StreamingTV` → One-Hot Encoded

**Justification:**
- **Statistical significance:** Weak correlation (p = 0.08)
- **Churn rate analysis:** Similar across categories
- **Business insight:** Entertainment services may indicate lifestyle
- **Decision:** KEEP - May interact with other features

#### `StreamingMovies` → One-Hot Encoded

**Justification:**
- **Statistical significance:** Weak correlation (p = 0.10)
- **Churn rate analysis:** Similar across categories
- **Decision:** KEEP - Similar reasoning to StreamingTV

---

### Category 5: Contract & Billing

#### `Contract` → One-Hot Encoded

**Justification:**
- **Statistical significance:** STRONGEST PREDICTOR (p < 0.0001)
- **Categories:**
  - "Month-to-month" - No commitment, HIGH CHURN
  - "One year" - Moderate commitment
  - "Two year" - High commitment, LOW CHURN
- **Churn rate analysis:**
  - Month-to-month: ~43% churn ⚠️
  - One year: ~11% churn
  - Two year: ~3% churn
- **Business insight:** Contract length is the single best churn predictor
- **Decision:** KEEP + ENGINEER - Also used for interaction features

**Encoding Result:**
- `Contract_One year` (1 if one-year contract)
- `Contract_Two year` (1 if two-year contract)
- Reference category: "Month-to-month"

#### `PaperlessBilling` → Binary Encoded (Yes=1, No=0)

**Justification:**
- **Statistical significance:** Strong correlation (p < 0.001)
- **Churn rate analysis:**
  - Paperless: ~34% churn
  - Paper billing: ~16% churn
- **Business insight:** Digital-first customers may be more price-sensitive and comparison-shop online
- **Decision:** KEEP - Behavioral indicator

#### `PaymentMethod` → One-Hot Encoded

**Justification:**
- **Statistical significance:** Strong correlation (p < 0.001)
- **Categories:**
  - "Electronic check" - HIGH CHURN ⚠️
  - "Mailed check" - Moderate churn
  - "Bank transfer (automatic)" - Low churn
  - "Credit card (automatic)" - Low churn
- **Churn rate analysis:**
  - Electronic check: ~45% churn ⚠️
  - Mailed check: ~19% churn
  - Bank transfer: ~17% churn
  - Credit card: ~15% churn
- **Business insight:** Electronic check users are less committed (no auto-pay), easier to stop payments
- **Decision:** KEEP - Payment behavior strongly indicates commitment

**Encoding Result:**
- `PaymentMethod_Electronic check`
- `PaymentMethod_Mailed check`
- `PaymentMethod_Credit card (automatic)`
- Reference category: "Bank transfer (automatic)"

---

### Category 6: Financial Features

#### `MonthlyCharges` → Direct Use (Numeric)

**Justification:**
- **Statistical significance:** Moderate correlation (correlation = 0.19)
- **Range:** $18.25 - $118.75
- **Business insight:** Higher charges correlate with more services but also higher churn
- **Churn rate analysis:**
  - Low charges (<$35): ~15% churn
  - Medium charges ($35-$70): ~25% churn
  - High charges (>$70): ~35% churn
- **Decision:** KEEP + ENGINEER - Also used for derived features

#### `TotalCharges` → Direct Use (Numeric)

**Justification:**
- **Statistical significance:** Moderate negative correlation (correlation = -0.20)
- **Data quality issue:** Contains empty strings for new customers
- **Imputation strategy:** Set to MonthlyCharges for tenure=0 customers
- **Business insight:** Higher total charges = longer tenure = lower churn
- **Decision:** KEEP + ENGINEER - Used for ratio calculations

---

## Feature Engineering Process

### Derived Feature 1: `avg_monthly_charges`

```python
avg_monthly_charges = TotalCharges / tenure
```

**Justification:**
- **Purpose:** Captures pricing consistency over time
- **Business insight:** Customers whose average differs from current monthly may have had pricing changes
- **Handling:** For tenure=0, use MonthlyCharges directly

### Derived Feature 2: `tenure_to_charge_ratio`

```python
tenure_to_charge_ratio = tenure / MonthlyCharges
```

**Justification:**
- **Purpose:** Value-for-money indicator
- **Interpretation:** Higher ratio = more tenure per dollar spent = better value perception
- **SHAP importance:** 2nd highest feature importance (0.24)

### Derived Feature 3: `total_to_monthly_ratio`

```python
total_to_monthly_ratio = TotalCharges / (MonthlyCharges * tenure)
```

**Justification:**
- **Purpose:** Identifies pricing stability
- **Interpretation:** Ratio close to 1 = consistent pricing; deviation = price changes
- **Business insight:** Price increases may trigger churn consideration

### Derived Feature 4: `is_high_value`

```python
is_high_value = 1 if MonthlyCharges > 75th_percentile else 0
```

**Justification:**
- **Purpose:** Segment high-value customers
- **Threshold:** $70 (75th percentile)
- **Business insight:** High-value customers need different retention strategies

### Derived Feature 5: `tenure_group_*` (5 binary columns)

```python
bins = [0, 12, 24, 48, 72, inf]
labels = ["0-1yr", "1-2yr", "2-4yr", "4-6yr", "6+yr"]
tenure_group = pd.cut(tenure, bins=bins, labels=labels)
```

**Justification:**
- **Purpose:** Capture non-linear tenure effects
- **Business insight:** Churn risk follows distinct phases:
  - **0-1yr (0-1yr):** Highest risk - still evaluating
  - **1-2yr (1-2yr):** High risk - contract renewal decision
  - **2-4yr (2-4yr):** Medium risk - established but not loyal
  - **4-6yr (4-6yr):** Low risk - habit formed
  - **6+yr (6+yr):** Lowest risk - loyal customer

**One-hot encoding creates:**
- `tenure_group_0-1yr`
- `tenure_group_1-2yr`
- `tenure_group_2-4yr`
- `tenure_group_4-6yr`
- `tenure_group_6+yr`

### Derived Feature 6: `contract_tenure_interaction`

```python
# Contract encoded as: Month-to-month=0, One year=1, Two year=2
contract_value = Contract_One_year + (Contract_Two_year * 2)
contract_tenure_interaction = contract_value * tenure
```

**Justification:**
- **Purpose:** Capture interaction between contract commitment and tenure
- **SHAP importance:** HIGHEST feature importance (0.61)
- **Business insight:** 
  - Long-term contract + high tenure = very loyal customer
  - Month-to-month + low tenure = highest churn risk
- **Interpretation:**
  - Value = 0: Month-to-month (any tenure)
  - Value = tenure: One-year contract
  - Value = 2 × tenure: Two-year contract

---

## Dropped Features

### `customerID` → DROPPED

**Justification:**
- **Type:** Unique identifier
- **Predictive value:** None - just an ID
- **Reason for exclusion:**
  1. No business meaning for prediction
  2. Would cause data leakage (model would memorize specific customers)
  3. Not available for new customers
- **Usage:** Passed through API for tracking purposes only

---

## Encoding Strategies

### Binary Encoding (0/1)

Used for two-category features where one category is a clear reference:

| Feature | Encoding |
|---------|----------|
| gender | Male=1, Female=0 |
| Partner | Yes=1, No=0 |
| Dependents | Yes=1, No=0 |
| PhoneService | Yes=1, No=0 |
| PaperlessBilling | Yes=1, No=0 |

**Rationale:** Simple, interpretable, no dimensionality increase.

### One-Hot Encoding

Used for multi-category features where no natural ordering exists:

| Feature | Categories | Reference |
|---------|------------|-----------|
| MultipleLines | Yes, No, No phone service | No |
| InternetService | DSL, Fiber optic, No | DSL |
| OnlineSecurity | Yes, No, No internet service | No |
| OnlineBackup | Yes, No, No internet service | No |
| DeviceProtection | Yes, No, No internet service | No |
| TechSupport | Yes, No, No internet service | No |
| StreamingTV | Yes, No, No internet service | No |
| StreamingMovies | Yes, No, No internet service | No |
| Contract | Month-to-month, One year, Two year | Month-to-month |
| PaymentMethod | 4 payment types | Bank transfer |

**Rationale:** 
- Preserves all category information
- No assumption of ordering
- Reference category chosen as most common or baseline

---

## Final Feature Set

### Complete List of 40 Features

```
ORIGINAL NUMERIC FEATURES (3):
├── tenure
├── MonthlyCharges
└── TotalCharges

BINARY ENCODED FEATURES (6):
├── gender
├── SeniorCitizen
├── Partner
├── Dependents
├── PhoneService
└── PaperlessBilling

ONE-HOT ENCODED FEATURES (21):
├── MultipleLines_No phone service
├── MultipleLines_Yes
├── InternetService_Fiber optic
├── InternetService_No
├── OnlineSecurity_No internet service
├── OnlineSecurity_Yes
├── OnlineBackup_No internet service
├── OnlineBackup_Yes
├── DeviceProtection_No internet service
├── DeviceProtection_Yes
├── TechSupport_No internet service
├── TechSupport_Yes
├── StreamingTV_No internet service
├── StreamingTV_Yes
├── StreamingMovies_No internet service
├── StreamingMovies_Yes
├── Contract_One year
├── Contract_Two year
├── PaymentMethod_Credit card (automatic)
├── PaymentMethod_Electronic check
└── PaymentMethod_Mailed check

DERIVED/ENGINEERED FEATURES (10):
├── avg_monthly_charges
├── tenure_to_charge_ratio
├── total_to_monthly_ratio
├── is_high_value
├── tenure_group_0-1yr
├── tenure_group_1-2yr
├── tenure_group_2-4yr
├── tenure_group_4-6yr
├── tenure_group_6+yr
└── contract_tenure_interaction
```

---

## Feature Importance Analysis

### SHAP Feature Importance (Top 10)

Based on the trained Logistic Regression model:

| Rank | Feature | SHAP Value | Interpretation |
|:----:|---------|:----------:|----------------|
| 1 | `contract_tenure_interaction` | 0.61 | Most important - combines contract + tenure |
| 2 | `tenure_to_charge_ratio` | 0.24 | Value perception indicator |
| 3 | `InternetService_Fiber optic` | 0.23 | Fiber customers churn more |
| 4 | `MonthlyCharges` | 0.21 | Higher charges = higher churn |
| 5 | `PaymentMethod_Electronic check` | 0.15 | E-check users at higher risk |
| 6 | `tenure` | 0.14 | New customers churn more |
| 7 | `Contract_Two year` | 0.12 | Long contracts reduce churn |
| 8 | `TechSupport_Yes` | 0.10 | Tech support reduces churn |
| 9 | `OnlineSecurity_Yes` | 0.09 | Security services reduce churn |
| 10 | `PaperlessBilling` | 0.08 | Paperless billing increases churn |

### Key Insights from Feature Importance

1. **Interaction features are powerful:** `contract_tenure_interaction` is the #1 predictor
2. **Service-level features matter:** Internet type, tech support, security
3. **Payment behavior is predictive:** Electronic check is a churn signal
4. **Tenure is foundational:** Both direct and derived tenure features rank high

---

## Best Practices & Recommendations

### For Model Updates

1. **Re-validate feature importance** after each retraining
2. **Monitor feature distributions** in production for drift
3. **Consider A/B testing** new engineered features

### For New Features

When adding new features, ensure:
- [ ] Statistical significance (p < 0.05 with target)
- [ ] Business interpretability
- [ ] Availability at prediction time
- [ ] No data leakage from future information

### For Production Deployment

1. **Store feature transformers** (encoders, scalers) with the model
2. **Validate input features** match expected schema
3. **Handle missing values** consistently with training
4. **Log feature values** for debugging and monitoring

---

## Appendix: Code Reference

### Feature Engineering Code Location

```
src/features/feature_engineering.py
├── FeatureEngineer class
│   ├── create_derived_features()
│   ├── create_interaction_features()
│   ├── handle_categorical_tenure_group()
│   └── engineer_features()
```

### Preprocessing in API

```
deployment/fastapi_app/main.py
├── preprocess_customer()
│   ├── Binary encoding
│   ├── One-hot encoding
│   ├── Derived feature creation
│   └── Feature ordering
```

---

## Document History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | December 2025 | Initial comprehensive documentation |

---

*This document is part of the Telco Customer Churn Prediction project documentation.*
