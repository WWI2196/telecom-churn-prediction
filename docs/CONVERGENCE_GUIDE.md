# Model Convergence Guide

This document explains how iterative optimization algorithms converge during training, and how to properly configure them to avoid convergence warnings.

---

## Table of Contents

- [What is Convergence](#what-is-convergence)
- [Why Convergence Warnings Happen](#why-convergence-warnings-happen)
- [Correct Approach](#correct-approach)
- [Key Parameters](#key-parameters)
- [Models That Need Scaling](#models-that-need-scaling)
- [Practical Examples](#practical-examples)
- [Troubleshooting](#troubleshooting)

---

## What is Convergence

Convergence occurs when an optimization algorithm finds the optimal solution (or gets close enough that further iterations do not significantly improve results).

### Convergence Visualization

```mermaid
xychart-beta
    title "Model Training Convergence"
    x-axis "Iterations" [0, 50, 100, 150, 200, 250, 300]
    y-axis "Loss" 0 --> 1.0
    line [1.0, 0.6, 0.4, 0.3, 0.25, 0.23, 0.22]
```

### Convergence States

```mermaid
stateDiagram-v2
    [*] --> Training
    Training --> Improving: Loss decreasing
    Improving --> Improving: Continue iterations
    Improving --> Converged: Loss stable
    Converged --> [*]: Training complete
    
    Training --> NotConverging: Loss not decreasing
    NotConverging --> Warning: Max iterations reached
    Warning --> [*]: Training incomplete
```

---

## Why Convergence Warnings Happen

### The Warning Message

```
ConvergenceWarning: lbfgs failed to converge after 1000 iteration(s)
Increase the number of iterations (max_iter=1000).
```

### Root Causes

```mermaid
flowchart TB
    A[Convergence Warning] --> B{Root Cause?}
    
    B --> C[Unscaled Features]
    C --> C1[Features have different scales]
    C --> C2[Large values dominate gradient]
    
    B --> D[Too Few Iterations]
    D --> D1[Algorithm stopped early]
    D --> D2[Not enough time to converge]
    
    B --> E[Poor Tolerance]
    E --> E1[Stopping criteria too strict]
    E --> E2[Never meets threshold]
    
    B --> F[Complex Data]
    F --> F1[Many features]
    F --> F2[Non-linear relationships]
```

### Impact of Feature Scaling

```mermaid
graph LR
    subgraph "Before Scaling"
        A1[Feature 1: 0.5 - 2.0]
        A2[Feature 2: 1000 - 50000]
        A3[Feature 3: 0.001 - 0.999]
    end
    
    subgraph "Problem"
        B[Large differences confuse optimizer]
    end
    
    subgraph "After Scaling"
        C1[Feature 1: -1.2 to +1.5]
        C2[Feature 2: -1.5 to +1.8]
        C3[Feature 3: -0.9 to +1.1]
    end
    
    subgraph "Result"
        D[All features on same scale<br/>Fast, reliable convergence]
    end
    
    A1 --> B
    A2 --> B
    A3 --> B
    B --> C1
    B --> C2
    B --> C3
    C1 --> D
    C2 --> D
    C3 --> D
```

---

## Correct Approach

### Wrong vs Right Approach

```mermaid
flowchart TB
    subgraph "Wrong Approach"
        A1[Just increase max_iter]
        A1 --> A2[max_iter=100000]
        A2 --> A3[Wastes compute time]
        A3 --> A4[May still not converge]
    end
    
    subgraph "Correct Approach"
        B1[Scale features first]
        B1 --> B2[StandardScaler]
        B2 --> B3[Fast convergence]
        B3 --> B4[max_iter=1000 is enough]
    end
```

### Scaling Pipeline

```mermaid
flowchart LR
    A[Raw Features] --> B[StandardScaler.fit_transform]
    B --> C[Scaled Features]
    C --> D[Train Model]
    D --> E[Fast Convergence]
    
    F[New Data] --> G[StandardScaler.transform]
    G --> H[Scaled New Data]
    H --> I[Predict]
```

### Code Example

```python
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Step 1: Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 2: Train with reasonable parameters
model = LogisticRegression(
    max_iter=1000,      # Safety limit, not target
    tol=1e-4,           # Stop when improvement < 0.0001
    solver='lbfgs',     # Efficient for scaled data
    random_state=42
)

# Step 3: Fit on scaled data
model.fit(X_train_scaled, y_train)
```

---

## Key Parameters

### Parameter Relationships

```mermaid
flowchart TB
    subgraph "Stopping Conditions"
        A[max_iter<br/>Maximum iterations allowed]
        B[tol<br/>Minimum improvement required]
    end
    
    subgraph "Training Loop"
        C[Iteration 1]
        D[Iteration N]
        E{Improvement > tol?}
        F{Reached max_iter?}
    end
    
    subgraph "Outcome"
        G[Converged<br/>Found optimal solution]
        H[Warning<br/>Hit max_iter limit]
    end
    
    C --> D
    D --> E
    E -->|No| G
    E -->|Yes| F
    F -->|No| D
    F -->|Yes| H
```

### Tolerance (tol) Explained

```mermaid
xychart-beta
    title "Effect of Tolerance on Convergence"
    x-axis "Iterations" [1, 10, 50, 100, 150, 200]
    y-axis "Loss Improvement" 0 --> 0.1
    line [0.08, 0.03, 0.005, 0.0002, 0.00005, 0.00001]
```

At iteration 100, improvement (0.0002) is less than tol (0.0001), so training stops.

### Solver Comparison

```mermaid
graph TB
    subgraph "Solvers"
        A[lbfgs<br/>Small-medium datasets<br/>Fast]
        B[saga<br/>Large datasets<br/>L1/L2 support]
        C[newton-cg<br/>Very precise<br/>Slow]
        D[liblinear<br/>Small datasets<br/>L1 support]
    end
    
    subgraph "Recommendation"
        E[Default: lbfgs]
        F[Large data: saga]
        G[High precision: newton-cg]
    end
    
    A --> E
    B --> F
    C --> G
```

| Solver | Best For | Speed | Memory |
|--------|----------|-------|--------|
| `lbfgs` | Small-medium datasets | Fast | Moderate |
| `saga` | Large datasets, L1/L2 | Medium | Low |
| `newton-cg` | Very precise solutions | Slow | High |
| `liblinear` | Small datasets, L1 | Fast | Low |

---

## Models That Need Scaling

### Scaling Requirements by Model

```mermaid
graph TB
    subgraph "Needs Scaling"
        A[Logistic Regression]
        B[SVM]
        C[MLP Neural Network]
        D[KNN]
    end
    
    subgraph "Scale Invariant"
        E[Random Forest]
        F[XGBoost]
        G[LightGBM]
        H[CatBoost]
        I[Decision Tree]
    end
    
    subgraph "Reason: Gradient-based"
        J[Uses gradient descent]
    end
    
    subgraph "Reason: Tree-based"
        K[Splits on feature values]
    end
    
    A --> J
    B --> J
    C --> J
    D --> J
    E --> K
    F --> K
    G --> K
    H --> K
    I --> K
```

### Model Categories

| Model | Needs Scaling | Reason |
|-------|:-------------:|--------|
| Logistic Regression | Yes | Gradient-based optimization |
| SVM | Yes | Distance-based calculations |
| MLP Neural Network | Yes | Gradient descent |
| KNN | Yes | Distance-based |
| Random Forest | No | Tree-based (scale invariant) |
| XGBoost | No | Tree-based |
| LightGBM | No | Tree-based |
| CatBoost | No | Tree-based |
| Decision Tree | No | Tree-based |

---

## Practical Examples

### Training Pipeline with Scaling

```mermaid
flowchart TB
    subgraph "Data Preparation"
        A[Load Data] --> B[Train/Test Split]
        B --> C[Fit Scaler on Train]
        C --> D[Transform Train and Test]
    end
    
    subgraph "Model Training"
        D --> E[Initialize Model<br/>max_iter=1000, tol=1e-4]
        E --> F[Fit on Scaled Train]
        F --> G{Converged?}
    end
    
    subgraph "Outcome"
        G -->|Yes| H[Model Ready]
        G -->|No| I[Investigate Data]
    end
```

### Complete Code Example

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# 1. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Train model with proper parameters
model = LogisticRegression(
    max_iter=1000,
    tol=1e-4,
    solver='lbfgs',
    random_state=42,
    class_weight='balanced'  # Handle imbalanced data
)
model.fit(X_train_scaled, y_train)

# 4. Evaluate
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"ROC-AUC: {roc_auc:.4f}")
```

---

## Troubleshooting

### Decision Tree for Convergence Issues

```mermaid
flowchart TB
    A[Convergence Warning] --> B{Features Scaled?}
    
    B -->|No| C[Apply StandardScaler]
    C --> D[Retrain Model]
    D --> E{Still Warning?}
    
    B -->|Yes| F{Many Features?}
    
    E -->|No| G[Problem Solved]
    E -->|Yes| F
    
    F -->|Yes| H[Try Feature Selection]
    H --> I[Reduce to Top Features]
    I --> D
    
    F -->|No| J{Complex Relationships?}
    
    J -->|Yes| K[Use Tree-based Model]
    K --> L[XGBoost, LightGBM, etc.]
    
    J -->|No| M[Increase max_iter]
    M --> N[Set max_iter=5000]
    N --> D
```

### Common Issues and Solutions

| Issue | Symptom | Solution |
|-------|---------|----------|
| Unscaled data | Warning after few iterations | Apply StandardScaler |
| Too strict tolerance | Never converges | Increase tol to 1e-3 |
| Complex data | Slow convergence | Use tree-based model |
| Many features | Memory issues | Feature selection first |
| Imbalanced data | Poor performance | Use class_weight='balanced' |

### Monitoring Convergence

```python
# Check if model converged
if model.n_iter_ == model.max_iter:
    print("Warning: Model may not have converged")
    print(f"Iterations used: {model.n_iter_}")
else:
    print(f"Converged in {model.n_iter_} iterations")
```

---

## Summary

### Best Practices

```mermaid
flowchart LR
    A[Always Scale<br/>Gradient Models] --> B[Set Reasonable<br/>max_iter=1000]
    B --> C[Use Default<br/>tol=1e-4]
    C --> D[Monitor<br/>n_iter_]
    D --> E[Use Tree Models<br/>for Complex Data]
```

1. **Always scale features** for gradient-based models
2. **Set max_iter as safety limit**, not target
3. **Use default tolerance** (1e-4) unless specific needs
4. **Monitor convergence** by checking n_iter_
5. **Consider tree-based models** for complex, non-linear data
