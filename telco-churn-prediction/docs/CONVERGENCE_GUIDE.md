# 🔄 Model Convergence Guide

This document explains how iterative optimization algorithms converge during training, and how to properly configure them to avoid convergence warnings.

---

## What is Convergence?

**Convergence** occurs when an optimization algorithm finds the optimal solution (or gets close enough that further iterations don't significantly improve results).

### Visual Explanation

```
Error
  │
1.0├──●
   │    ╲
0.8├─────●
   │       ╲
0.6├─────────●
   │           ╲
0.4├─────────────●
   │               ╲____●____●____●  ← Converged! (error stops decreasing)
0.2├─────────────────────────────────
   │
0.0└──────────────────────────────────────▶ Iterations
       10   50   100  150  200  250
```

---

## Why Convergence Warnings Happen

### The Warning
```
ConvergenceWarning: lbfgs failed to converge after 1000 iteration(s)
Increase the number of iterations (max_iter=1000).
```

### Root Causes

| Cause | Why It Happens | Solution |
|-------|----------------|----------|
| **Unscaled features** | Features with vastly different scales confuse the optimizer | Use `StandardScaler` |
| **Too few iterations** | Algorithm hit the limit before finding optimal | Increase `max_iter` (with scaling) |
| **Poor tolerance setting** | Stopping criteria too strict | Adjust `tol` parameter |
| **Complex data** | Many features, non-linear relationships | Use gradient boosting models instead |

---

## ❌ Wrong Approach: Just Increase `max_iter`

```python
# DON'T DO THIS - Wastes time without fixing the root cause
LogisticRegression(max_iter=100000)  # ❌ Arbitrary large number
```

**Problems:**
- Wastes compute time if data is unscaled
- Algorithm may still not converge
- Doesn't address the actual issue

---

## ✅ Correct Approach: Scale Data + Proper Parameters

### 1. Scale Your Features (Most Important!)

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Why scaling works:**
```
BEFORE SCALING:                 AFTER SCALING:
Feature 1:    0.5 - 2.0        Feature 1:  -1.2 to +1.5
Feature 2: 1000 - 50000   →    Feature 2:  -1.5 to +1.8
Feature 3: 0.001 - 0.999       Feature 3:  -0.9 to +1.1

Large differences confuse      All features on same scale
the optimizer                  → Fast, reliable convergence
```

### 2. Configure Parameters Properly

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000,      # Safety limit (NOT the target)
    tol=1e-4,           # Stop when improvement < 0.0001
    solver='lbfgs',     # Efficient for scaled data
    random_state=42
)

# Train on SCALED data
model.fit(X_train_scaled, y_train)
```

---

## Key Parameters Explained

### `tol` (Tolerance)
- **What it does**: Stops training when improvement between iterations is less than this value
- **Default**: `1e-4` (0.0001)
- **Lower value**: More precise but slower
- **Higher value**: Faster but less precise

```python
# Iteration improvements example:
# Iter 100: loss = 0.2500
# Iter 101: loss = 0.2499  → improvement = 0.0001 = tol
# STOP! Converged.
```

### `max_iter` (Maximum Iterations)
- **What it does**: Safety limit to prevent infinite loops
- **Purpose**: Backup, NOT the target
- **With scaling**: Usually converges in 100-500 iterations
- **Recommended**: Set to 1000 as safety margin

### `solver` (Optimization Algorithm)
| Solver | Best For | Speed |
|--------|----------|-------|
| `lbfgs` | Small-medium datasets | Fast |
| `saga` | Large datasets, L1/L2 | Medium |
| `newton-cg` | Very precise | Slow |
| `liblinear` | Small datasets, L1 | Fast |

---

## Models That Need Scaling

| Model | Needs Scaling? | Why |
|-------|:--------------:|-----|
| **Logistic Regression** | ✅ Yes | Gradient-based optimization |
| **SVM** | ✅ Yes | Distance-based calculations |
| **MLP Neural Network** | ✅ Yes | Gradient descent |
| **KNN** | ✅ Yes | Distance-based |
| Random Forest | ❌ No | Tree-based (scale invariant) |
| XGBoost | ❌ No | Tree-based |
| LightGBM | ❌ No | Tree-based |
| CatBoost | ❌ No | Tree-based |
| Decision Tree | ❌ No | Tree-based |

---

## Our Production Configuration

### Logistic Regression
```python
LogisticRegression(
    max_iter=1000,      # Safety limit
    tol=1e-4,           # Default tolerance (good balance)
    solver='lbfgs',     # Efficient for our data size
    random_state=42
)
# + StandardScaler preprocessing
# Result: Converges in ~150 iterations, ROC-AUC = 0.8417
```

### SVM
```python
SVC(
    probability=True,
    tol=1e-3,           # SVM default
    max_iter=-1,        # No limit (let it converge naturally)
    random_state=42
)
# + StandardScaler preprocessing
# Result: Converges reliably, ROC-AUC = 0.7962
```

### MLP Neural Network
```python
MLPClassifier(
    hidden_layer_sizes=(100, 50),
    max_iter=500,           # Safety limit
    tol=1e-4,               # Default tolerance
    early_stopping=True,    # Stop if validation doesn't improve
    validation_fraction=0.1,
    n_iter_no_change=10,    # Stop after 10 stagnant iterations
    random_state=42
)
# + StandardScaler preprocessing
# Result: Converges in ~200 iterations, ROC-AUC = 0.8411
```

---

## Troubleshooting

### Still Getting Warnings After Scaling?

1. **Check your scaler is fitted correctly**
   ```python
   # WRONG: fitting on test data
   X_test_scaled = scaler.fit_transform(X_test)  # ❌
   
   # RIGHT: transform only (use training fit)
   X_test_scaled = scaler.transform(X_test)  # ✅
   ```

2. **Check for infinite/NaN values**
   ```python
   import numpy as np
   print(np.isnan(X_train).sum())  # Should be 0
   print(np.isinf(X_train).sum())  # Should be 0
   ```

3. **Try a different solver**
   ```python
   # If lbfgs doesn't work, try saga
   LogisticRegression(solver='saga', max_iter=1000)
   ```

4. **Increase tolerance (less strict)**
   ```python
   LogisticRegression(tol=1e-3)  # Less strict than 1e-4
   ```

---

## Summary

| Step | Action | Why |
|:----:|--------|-----|
| 1 | Scale features with `StandardScaler` | Primary fix - addresses root cause |
| 2 | Set reasonable `max_iter` (1000) | Safety limit, not target |
| 3 | Use default `tol=1e-4` | Good balance of speed/precision |
| 4 | Enable `early_stopping` for MLP | Prevents overfitting |

**Remember**: With proper scaling, most algorithms converge in 100-500 iterations. The `max_iter` parameter is a safety net, not the solution to convergence problems.

---

*Document created: December 2024*
*Last updated: December 2024*
