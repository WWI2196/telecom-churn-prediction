# 🔍 Model Evaluation Figures

This folder contains detailed evaluation visualizations for individual models. Currently focused on **CatBoost** as the production candidate due to its strong performance and native categorical feature handling.

---

## 📈 Available Charts

### 1. `roc_curve_catboost.png`
**ROC Curve: Receiver Operating Characteristic**

| Aspect | Description |
|--------|-------------|
| **What it shows** | Trade-off between True Positive Rate (TPR) and False Positive Rate (FPR) at different thresholds |
| **How to read** | Curve closer to top-left corner = better model |
| **Key insight** | Shows model's ability to distinguish churners from non-churners |
| **AUC Score** | Area Under Curve - single number summarizing performance |

**Interpretation:**
```
           │ Perfect Model (AUC = 1.0)
    1.0 ───┤ ●━━━━━━━━━━━━━━━
           │ ┃
    TPR    │ ┃   ╭── Our Model Curve
           │ ┃  ╱
    0.5 ───┤ ┃ ╱
           │ ┃╱
           │ ●
    0.0 ───┼─────────────────
           0.0      0.5     1.0
                   FPR
```

- **Random guess** = diagonal line (AUC = 0.5)
- **Perfect model** = top-left corner (AUC = 1.0)
- **Our model** = curve between them (AUC ≈ 0.84)

---

### 2. `pr_curve_catboost.png`
**Precision-Recall Curve**

| Aspect | Description |
|--------|-------------|
| **What it shows** | Trade-off between Precision and Recall at different thresholds |
| **How to read** | Higher curve = better performance on imbalanced data |
| **Key insight** | More informative than ROC for imbalanced datasets (26.5% churn rate) |
| **Business relevance** | Shows cost of catching more churners (more false alarms) |

**When to Use:**
- ✅ Prefer PR curve when classes are imbalanced
- ✅ When false positives have different costs than false negatives
- ✅ For business decisions about retention campaign targeting

**Reading the Curve:**
- **High Precision, Low Recall**: Fewer predictions, but very accurate
- **Low Precision, High Recall**: Catch more churners, but more false alarms

---

### 3. `confusion_matrix_catboost.png`
**Confusion Matrix: Prediction Breakdown**

| Aspect | Description |
|--------|-------------|
| **What it shows** | 2x2 grid showing correct vs. incorrect predictions |
| **How to read** | Diagonal = correct predictions; off-diagonal = errors |
| **Key insight** | Reveals the types of mistakes the model makes |
| **Business impact** | Quantifies false positives (wasted resources) and false negatives (missed churners) |

**Matrix Structure:**
```
                    Predicted
                 No      Yes
              ┌──────┬──────┐
Actual   No   │  TN  │  FP  │
              ├──────┼──────┤
         Yes  │  FN  │  TP  │
              └──────┴──────┘
```

| Cell | Meaning | Business Impact |
|------|---------|-----------------|
| **TN** (True Negative) | Correctly identified loyal customer | No action needed |
| **TP** (True Positive) | Correctly identified churner | Target for retention |
| **FP** (False Positive) | Loyal customer flagged as churner | Unnecessary retention spend |
| **FN** (False Negative) | Missed churner | Lost customer revenue |

---

### 4. `threshold_analysis_catboost.png`
**Threshold Optimization Analysis**

| Aspect | Description |
|--------|-------------|
| **What it shows** | How Precision, Recall, and F1 change at different probability thresholds |
| **How to read** | Find the threshold that optimizes your business goal |
| **Key insight** | Default threshold (0.5) may not be optimal |
| **Business value** | Customize model for aggressive vs. conservative retention strategies |

**Threshold Selection Guide:**
| Threshold | Strategy | Use Case |
|-----------|----------|----------|
| **Low (0.3)** | Aggressive | Catch all potential churners; accept more false positives |
| **Default (0.5)** | Balanced | Standard classification |
| **High (0.7)** | Conservative | Only flag high-confidence churners; fewer resources needed |

**Optimal Threshold:**
- F1-maximizing threshold marked with vertical line
- Consider business costs when selecting final threshold

---

## 🎯 Quick Reference: Which Chart Answers What?

| Question | Chart to Use |
|----------|--------------|
| "How good is the model overall?" | `roc_curve_catboost.png` |
| "How does it perform on imbalanced data?" | `pr_curve_catboost.png` |
| "What mistakes does it make?" | `confusion_matrix_catboost.png` |
| "What threshold should we use?" | `threshold_analysis_catboost.png` |

---

## Generating Evaluation Charts for Other Models

```python
from src.visualization import ModelVisualizer

visualizer = ModelVisualizer(output_dir='reports/figures/evaluation')
visualizer.plot_roc_curve(y_true, y_pred_proba, model_name='XGBoost')
visualizer.plot_confusion_matrix(y_true, y_pred, model_name='XGBoost')
```
