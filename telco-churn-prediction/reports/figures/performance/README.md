# 📈 Performance Figures

This folder contains multi-model performance visualizations and business-focused metrics charts. These are essential for model validation, threshold tuning, and executive presentations.

---

## 📊 Available Charts

### 1. `roc_curves.png`
**Multi-Model ROC Curves Comparison**

| Aspect | Description |
|--------|-------------|
| **What it shows** | ROC curves for all 9 models overlaid on one plot |
| **How to read** | Models with curves closer to top-left are better |
| **Key insight** | Visualizes how all models compare in discrimination ability |
| **Best for** | Technical audiences, model selection meetings |

**Reading Multiple Curves:**
```
        1.0 ┤  ╭─── Logistic Regression (0.845)
            │ ╱╭── CatBoost (0.844)
    TPR     │╱╱╭── XGBoost (0.835)
            │╱╱╱
        0.5 ┤╱╱╱
            │╱╱
            │╱
        0.0 ┼──────────────────
           0.0       0.5      1.0
                    FPR
```

**Legend Guide:**
- Each line represents one model
- Numbers in legend = AUC score
- Higher AUC = better model

---

### 2. `pr_curves.png`
**Multi-Model Precision-Recall Curves**

| Aspect | Description |
|--------|-------------|
| **What it shows** | PR curves for all models, crucial for imbalanced data |
| **How to read** | Curves closer to top-right corner are better |
| **Key insight** | PR curves are more informative than ROC when classes are imbalanced |
| **Why important** | Our dataset has 26.5% churn rate (imbalanced) |

**Precision-Recall Trade-off:**
| High Precision | High Recall |
|----------------|-------------|
| Fewer false alarms | Catch more churners |
| Better for limited retention budget | Better when missing churners is costly |
| "Quality" of predictions | "Coverage" of predictions |

---

### 3. `model_comparison.png`
**Comprehensive Model Comparison Dashboard**

| Aspect | Description |
|--------|-------------|
| **What it shows** | Multi-panel comparison of all models across key metrics |
| **Panels included** | Accuracy, ROC-AUC, Precision, Recall, F1-Score |
| **How to read** | Each panel shows ranking for that specific metric |
| **Best for** | Executive presentations, comprehensive model review |

**Sample Layout:**
```
┌─────────────────┬─────────────────┐
│   Accuracy      │    ROC-AUC      │
│   [bar chart]   │   [bar chart]   │
├─────────────────┼─────────────────┤
│   Precision     │    Recall       │
│   [bar chart]   │   [bar chart]   │
├─────────────────┴─────────────────┤
│           F1-Score                │
│          [bar chart]              │
└───────────────────────────────────┘
```

---

### 4. `cumulative_gains.png`
**Cumulative Gains Chart**

| Aspect | Description |
|--------|-------------|
| **What it shows** | Percentage of churners captured vs. percentage of customers contacted |
| **How to read** | Steeper curve = model identifies churners earlier in the ranking |
| **Key insight** | Shows practical value - how many churners you catch if you contact X% of customers |
| **Business value** | Directly ties to ROI of retention campaigns |

**Reading the Chart:**
```
100% ┤         ╭──────── Perfect Model
     │        ╱
% of │      ╱╱──── Our Model
churners   ╱╱
captured │╱╱
  50% ┤╱╱
     │╱ ╱
     │╱╱───── Random (baseline)
   0%┼─────────────────────
     0%      50%      100%
     % of customers contacted
```

**Example Interpretation:**
> "If we contact the top 30% of at-risk customers (as ranked by our model), we'll capture 70% of all churners."

---

### 5. `lift_curve.png`
**Lift Chart**

| Aspect | Description |
|--------|-------------|
| **What it shows** | How much better the model is vs. random selection at each decile |
| **How to read** | Lift > 1 means model is better than random |
| **Key insight** | Quantifies model's improvement over no-model approach |
| **Business value** | Justifies using the model vs. random targeting |

**Reading Lift Values:**
| Lift Value | Meaning |
|------------|---------|
| **Lift = 1.0** | Same as random selection |
| **Lift = 2.0** | 2x better than random |
| **Lift = 3.0** | 3x better than random |

**Decile Interpretation:**
```
Decile 1 (Top 10%):  Lift = 3.2x
  → Top 10% by score contains 32% of churners
  
Decile 2:            Lift = 2.5x
Decile 3:            Lift = 1.8x
...
Decile 10 (Bottom):  Lift = 0.2x
  → Bottom 10% contains only 2% of churners
```

---

## 🎯 Quick Reference: Which Chart for What Decision?

| Business Question | Chart to Use |
|-------------------|--------------|
| "Which model is best overall?" | `roc_curves.png` |
| "How do models compare on imbalanced data?" | `pr_curves.png` |
| "Summary for executive presentation?" | `model_comparison.png` |
| "How many churners can we catch with limited budget?" | `cumulative_gains.png` |
| "How much better is the model vs. random?" | `lift_curve.png` |

---

## 💼 Business Metrics Explained

### Cumulative Gains - Campaign ROI Example

Suppose you have 10,000 customers and a $50 per-customer retention cost:

| Strategy | Customers Contacted | Churners Caught | Cost | Savings* |
|----------|--------------------:|----------------:|-----:|----------|
| **Random** | 3,000 (30%) | 795 (30%) | $150K | $159K |
| **Model** | 3,000 (30%) | 1,855 (70%) | $150K | $371K |
| **Improvement** | - | +1,060 churners | $0 | **+$212K** |

*Assuming $200 average revenue per retained customer

### Lift - Prioritization Value

With a lift of 3.2x in the top decile:
- Top 10% of ranked customers = 1,000 customers
- Contains ~265 churners (vs. ~80 expected randomly)
- **3.2x more efficient targeting**

---

## Regenerating Performance Charts

```python
from src.visualization import PerformanceVisualizer

visualizer = PerformanceVisualizer(output_dir='reports/figures/performance/')
visualizer.plot_multi_roc(models_dict, X_test, y_test)
visualizer.plot_cumulative_gains(y_test, y_pred_proba)
visualizer.plot_lift_curve(y_test, y_pred_proba)
```
