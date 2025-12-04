# 🧠 Model Interpretation Figures

This folder contains **SHAP (SHapley Additive exPlanations)** visualizations that explain how the model makes predictions. These charts are essential for understanding the "why" behind predictions and building trust with stakeholders.

---

## 📈 Available Charts

### 1. `shap_summary.png`
**SHAP Summary Plot: Global Feature Importance**

| Aspect | Description |
|--------|-------------|
| **What it shows** | All features ranked by importance, with individual data points |
| **How to read** | Higher position = more important; color shows feature value (red=high, blue=low) |
| **Key insight** | Reveals which features drive predictions AND how they affect outcomes |
| **Unique value** | Shows directionality - whether high values increase or decrease churn risk |

**Reading the Plot:**
```
Feature A    ━━━━━━━━━━━━━━━━━●●●●●●●●●●    (Most important)
Feature B    ━━━━━━━━━●●●●●●●●●              
Feature C    ━━━━●●●●●●●                     
Feature D    ━●●●●●                          (Least important)
             ←── Decrease churn    Increase churn ──→
```

**Color Interpretation:**
- 🔴 **Red dots on right**: High feature values increase churn
- 🔵 **Blue dots on right**: Low feature values increase churn
- **Spread**: Wide spread = feature has varied effects across customers

---

### 2. `shap_importance.png`
**SHAP Feature Importance Bar Chart**

| Aspect | Description |
|--------|-------------|
| **What it shows** | Mean absolute SHAP value for each feature |
| **How to read** | Longer bars = more influential features on average |
| **Key insight** | Simple ranking of feature importance |
| **Business value** | Prioritize which factors to focus on for retention strategies |

**Top 5 Features (from our model):**
| Rank | Feature | Importance | Business Meaning |
|:----:|---------|:----------:|------------------|
| 1 | `contract_tenure_interaction` | 0.61 | Contract type × loyalty combo |
| 2 | `tenure_to_charge_ratio` | 0.24 | Value-for-money perception |
| 3 | `InternetService_Fiber optic` | 0.23 | Fiber optic service flag |
| 4 | `MonthlyCharges` | 0.21 | Monthly bill amount |
| 5 | `PaymentMethod_Electronic check` | 0.15 | Payment method risk factor |

---

### 3. `shap_dependence_*.png`
**SHAP Dependence Plots: Feature Effect Analysis**

We have 5 dependence plots for the top features:

#### `shap_dependence_contract_tenure_interaction.png`
| Aspect | Description |
|--------|-------------|
| **What it shows** | How the contract×tenure interaction affects churn prediction |
| **Pattern** | Higher values (long tenure + long contract) → lower churn risk |
| **Business insight** | Long-term customers on annual contracts are very stable |

#### `shap_dependence_tenure_to_charge_ratio.png`
| Aspect | Description |
|--------|-------------|
| **What it shows** | Effect of tenure relative to charges |
| **Pattern** | Higher ratio → lower churn (more value for money) |
| **Business insight** | Customers paying high charges early in tenure are at risk |

#### `shap_dependence_MonthlyCharges.png`
| Aspect | Description |
|--------|-------------|
| **What it shows** | How monthly charges affect churn probability |
| **Pattern** | Higher charges → higher churn risk |
| **Business insight** | Price-sensitive customers may need discount offers |

#### `shap_dependence_InternetService_Fiber optic.png`
| Aspect | Description |
|--------|-------------|
| **What it shows** | Fiber optic service impact on churn |
| **Pattern** | Fiber optic = 1 correlates with higher churn |
| **Business insight** | Fiber customers may have service quality issues |

#### `shap_dependence_PaymentMethod_Electronic check.png`
| Aspect | Description |
|--------|-------------|
| **What it shows** | Electronic check payment method effect |
| **Pattern** | E-check users have higher churn risk |
| **Business insight** | Encourage automatic payment enrollment |

---

### 4. `shap_values.csv`
**Raw SHAP Values Data**

| Aspect | Description |
|--------|-------------|
| **What it contains** | SHAP value for each feature for each customer |
| **How to use** | For custom analysis, dashboards, or individual explanations |
| **Format** | Rows = customers, Columns = features |

**Use Cases:**
- Build custom visualizations
- Individual customer explanations
- Segment-level analysis
- Export to BI tools

---

## 🎯 How to Read SHAP Plots

### Understanding SHAP Values

| SHAP Value | Meaning |
|------------|---------|
| **Positive (+)** | Feature pushes prediction toward churn |
| **Negative (-)** | Feature pushes prediction toward retention |
| **Zero (0)** | Feature has no effect for this customer |
| **Magnitude** | Strength of the effect |

### Example Customer Explanation
```
Customer X: 85% churn probability

Contributing factors:
  ▓▓▓▓▓▓▓▓▓▓ Month-to-month contract    +0.25
  ▓▓▓▓▓▓▓▓   High monthly charges        +0.18
  ▓▓▓▓▓      Electronic check payment    +0.12
  ▓▓         Short tenure                 +0.08
  ▒▒▒        Has tech support            -0.05
  ═══════════════════════════════════════════
  Base rate: 0.265 → Final: 0.85
```

---

## 💡 Business Applications

| Use Case | How SHAP Helps |
|----------|----------------|
| **Customer Support** | Explain why a customer is flagged as high-risk |
| **Product Strategy** | Identify which services correlate with churn |
| **Pricing Decisions** | Understand price sensitivity impact |
| **Retention Campaigns** | Target based on specific risk factors |
| **Compliance/Audit** | Provide transparent model explanations |

---

## Regenerating Interpretation Plots

```python
from src.visualization import SHAPVisualizer

visualizer = SHAPVisualizer(model, X_train)
visualizer.plot_summary(X_test, output_path='reports/figures/interpretation/')
visualizer.plot_dependence('MonthlyCharges', X_test)
```
