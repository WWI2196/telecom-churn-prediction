# 📊 Model Comparison Figures

This folder contains visualizations that compare all 9 trained models to help identify the best performer for production deployment.

---

## 📈 Available Charts

### 1. `model_comparison_roc_auc.png`
**Bar Chart: ROC-AUC Scores Comparison**

| Aspect | Description |
|--------|-------------|
| **What it shows** | ROC-AUC score for each model, sorted from highest to lowest |
| **How to read** | Taller bars = better discrimination between churners and non-churners |
| **Key insight** | Quickly identifies which model best separates the two classes |
| **Business value** | Higher ROC-AUC means more accurate identification of at-risk customers |

**Interpretation Guide:**
- 🟢 **0.85+**: Excellent - Strong predictive power
- 🟡 **0.75-0.85**: Good - Acceptable for production
- 🔴 **<0.75**: Fair - May need improvement

---

### 2. `model_comparison_heatmap.png`
**Heatmap: Multi-Metric Performance Matrix**

| Aspect | Description |
|--------|-------------|
| **What it shows** | All metrics (Accuracy, Precision, Recall, F1, ROC-AUC) for all models |
| **How to read** | Darker colors = higher values; rows are models, columns are metrics |
| **Key insight** | Reveals trade-offs (e.g., high recall but low precision) |
| **Business value** | Helps choose model based on specific business priorities |

**Color Scale:**
- 🟦 Dark Blue: High performance (>0.8)
- 🟨 Yellow: Medium performance (0.6-0.8)
- 🟥 Red: Lower performance (<0.6)

---

### 3. `model_comparison_radar.png`
**Radar/Spider Chart: Multi-Dimensional Comparison**

| Aspect | Description |
|--------|-------------|
| **What it shows** | Each model's performance across 5 metrics as a polygon |
| **How to read** | Larger, more circular shapes = better overall performance |
| **Key insight** | Visualizes the balance between different metrics |
| **Business value** | Identifies well-rounded models vs. specialists |

**Reading Tips:**
- Models with balanced shapes perform well across all metrics
- Spiky shapes indicate strength in some areas, weakness in others
- Overlapping areas show where models perform similarly

---

### 4. `model_family_comparison.png`
**Grouped Bar Chart: Model Family Performance**

| Aspect | Description |
|--------|-------------|
| **What it shows** | Performance grouped by model type (Classic ML, Boosting, Deep Learning, Ensemble) |
| **How to read** | Compare groups to see which family performs best |
| **Key insight** | Determines if complex models outperform simpler ones |
| **Business value** | Informs future modeling strategy and resource allocation |

**Model Families:**
- **Classic ML**: Logistic Regression, Decision Tree, Random Forest, SVM
- **Gradient Boosting**: XGBoost, LightGBM, CatBoost
- **Deep Learning**: MLP Neural Network
- **Ensembles**: Voting, Stacking

---

## 🎯 Key Findings from Current Results

| Rank | Model | ROC-AUC | Notable Feature |
|:----:|-------|:-------:|-----------------|
| 🥇 | Logistic Regression | 0.8453 | Best overall, highly interpretable |
| 🥈 | Voting Ensemble | 0.8446 | Most balanced precision/recall |
| 🥉 | CatBoost | 0.8437 | Best for categorical features |

---

## Usage Recommendations

| If your priority is... | Look at this chart |
|------------------------|-------------------|
| Overall best model | `model_comparison_roc_auc.png` |
| Trade-off analysis | `model_comparison_heatmap.png` |
| Balanced performance | `model_comparison_radar.png` |
| Model complexity decision | `model_family_comparison.png` |
