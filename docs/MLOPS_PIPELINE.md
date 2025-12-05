# MLOps Pipeline Documentation

This document provides comprehensive documentation for the MLOps pipeline, including architecture, workflows, and configuration.

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Data Pipeline](#data-pipeline)
- [Model Training Pipeline](#model-training-pipeline)
- [Model Evaluation](#model-evaluation)
- [Deployment Pipeline](#deployment-pipeline)
- [Monitoring and Drift Detection](#monitoring-and-drift-detection)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

---

## Overview

The MLOps pipeline automates the entire machine learning lifecycle from data ingestion to model deployment and monitoring.

### Pipeline Components

```mermaid
graph TB
    subgraph "Data Pipeline"
        A[Data Ingestion] --> B[Data Validation]
        B --> C[Data Cleaning]
        C --> D[Feature Engineering]
    end

    subgraph "Training Pipeline"
        D --> E[Data Splitting]
        E --> F[Model Training]
        F --> G[Hyperparameter Tuning]
        G --> H[Model Evaluation]
    end

    subgraph "Deployment Pipeline"
        H --> I{Threshold Check}
        I -->|Pass| J[Model Registry]
        J --> K[Container Build]
        K --> L[Cloud Run Deploy]
    end

    subgraph "Monitoring Pipeline"
        L --> M[Performance Monitoring]
        M --> N[Drift Detection]
        N -->|Drift| A
    end
```

---

## Pipeline Architecture

### End-to-End Flow

```mermaid
flowchart TB
    subgraph "Source"
        A[IBM Telco Dataset<br/>Kaggle/GitHub]
    end

    subgraph "Ingestion"
        A --> B[DataLoader]
        B --> C[Validation<br/>Schema Check]
    end

    subgraph "Processing"
        C --> D[DataCleaner<br/>Handle Missing]
        D --> E[FeatureEngineer<br/>Create Features]
        E --> F[DataSplitter<br/>Train/Val/Test]
    end

    subgraph "Training"
        F --> G[BaselineModels]
        F --> H[AdvancedModels]
        G --> I[Evaluation]
        H --> I
    end

    subgraph "Selection"
        I --> J{Best Model<br/>ROC-AUC >= 0.75}
        J -->|Yes| K[Save Model]
        J -->|No| L[Fail Pipeline]
    end

    subgraph "Deployment"
        K --> M[Docker Build]
        M --> N[Artifact Registry]
        N --> O[Cloud Run]
    end
```

### Component Responsibilities

| Component | Class | Responsibility |
|-----------|-------|----------------|
| Data Loading | `DataLoader` | Download and load raw data |
| Data Cleaning | `DataCleaner` | Handle missing values, outliers |
| Feature Engineering | `FeatureEngineer` | Create derived features |
| Data Splitting | `DataSplitter` | Split into train/val/test |
| Baseline Models | `BaselineModels` | Train classic ML models |
| Advanced Models | `AdvancedModels` | Train boosting/DL models |
| Model Selection | `ModelSelection` | Select best performing model |

---

## Data Pipeline

### Data Flow

```mermaid
flowchart LR
    subgraph "Raw Data"
        A[7,043 Customers<br/>21 Features]
    end

    subgraph "Cleaning"
        A --> B[Handle Missing<br/>TotalCharges: 11 nulls]
        B --> C[Type Conversion<br/>Numeric casting]
        C --> D[Outlier Detection<br/>IQR method]
    end

    subgraph "Engineering"
        D --> E[Create Interactions<br/>tenure x contract]
        E --> F[Create Ratios<br/>charges / tenure]
        F --> G[Encode Categories<br/>One-hot encoding]
    end

    subgraph "Output"
        G --> H[Processed Data<br/>36 Features]
    end
```

### Feature Engineering Details

```mermaid
graph TB
    subgraph "Original Features (21)"
        A1[tenure]
        A2[MonthlyCharges]
        A3[TotalCharges]
        A4[Contract]
        A5[InternetService]
        A6[PaymentMethod]
    end

    subgraph "Engineered Features (+15)"
        B1[contract_tenure_interaction]
        B2[tenure_to_charge_ratio]
        B3[avg_monthly_spend]
        B4[service_count]
        B5[has_premium_support]
        B6[tenure_group]
    end

    subgraph "Final Features (36)"
        C[Processed Dataset]
    end

    A1 --> B1
    A4 --> B1
    A1 --> B2
    A2 --> B2
    A3 --> B3
    A1 --> B3
    B1 --> C
    B2 --> C
```

### Data Validation Rules

| Check | Rule | Action on Failure |
|-------|------|-------------------|
| Schema | All expected columns present | Fail pipeline |
| Types | Numeric columns are numeric | Convert or fail |
| Nulls | < 5% missing values | Impute or remove |
| Duplicates | No duplicate customer IDs | Remove duplicates |
| Range | Values within expected ranges | Flag anomalies |

---

## Model Training Pipeline

### Training Flow

```mermaid
flowchart TB
    subgraph "Data Preparation"
        A[Load Processed Data] --> B[Split Data]
        B --> C[Scale Features]
    end

    subgraph "Baseline Training"
        C --> D[Logistic Regression]
        C --> E[Decision Tree]
        C --> F[Random Forest]
        C --> G[SVM]
    end

    subgraph "Advanced Training"
        C --> H[XGBoost]
        C --> I[LightGBM]
        C --> J[CatBoost]
        C --> K[MLP Neural Network]
        C --> L[Voting Ensemble]
    end

    subgraph "Evaluation"
        D --> M[Compute Metrics]
        E --> M
        F --> M
        G --> M
        H --> M
        I --> M
        J --> M
        K --> M
        L --> M
    end

    M --> N[Rank Models]
    N --> O[Select Best]
```

### Model Categories

```mermaid
graph LR
    subgraph "Baseline Models"
        A1[Logistic Regression<br/>Linear, Interpretable]
        A2[Decision Tree<br/>Rule-based]
        A3[Random Forest<br/>Ensemble of Trees]
        A4[SVM<br/>Margin-based]
    end

    subgraph "Advanced Models"
        B1[XGBoost<br/>Gradient Boosting]
        B2[LightGBM<br/>Fast Gradient Boosting]
        B3[CatBoost<br/>Categorical-native]
        B4[MLP<br/>Neural Network]
        B5[Voting Ensemble<br/>Model Combination]
    end
```

### Hyperparameter Tuning

```mermaid
flowchart TB
    A[Define Search Space] --> B[Cross-Validation Setup<br/>5-fold CV]
    B --> C[Optuna Optimization<br/>100 trials]
    C --> D[Best Parameters]
    D --> E[Retrain with Best Params]
    E --> F[Final Model]
```

---

## Model Evaluation

### Evaluation Metrics

```mermaid
graph TB
    subgraph "Primary Metrics"
        A[ROC-AUC<br/>Ranking ability]
        B[F1-Score<br/>Balance precision/recall]
    end

    subgraph "Secondary Metrics"
        C[Precision<br/>Accuracy of positive predictions]
        D[Recall<br/>Coverage of actual positives]
        E[Accuracy<br/>Overall correctness]
    end

    subgraph "Business Metrics"
        F[Cost Matrix<br/>False positive/negative costs]
        G[Lift<br/>Improvement over baseline]
    end
```

### Model Comparison Process

```mermaid
flowchart LR
    A[Train All Models] --> B[Evaluate on Test Set]
    B --> C[Compute All Metrics]
    C --> D[Rank by ROC-AUC]
    D --> E{Best ROC-AUC >= 0.75?}
    E -->|Yes| F[Accept Model]
    E -->|No| G[Reject - Retrain]
```

### Threshold Selection

```mermaid
graph TB
    A[Default Threshold: 0.5] --> B[Analyze PR Curve]
    B --> C[Find Optimal Threshold]
    C --> D[Balance Precision/Recall]
    D --> E[Set Production Threshold]
```

---

## Deployment Pipeline

### Deployment Flow

```mermaid
flowchart TB
    subgraph "Build Phase"
        A[Best Model Saved] --> B[Create Dockerfile]
        B --> C[Build Container]
        C --> D[Run Tests]
    end

    subgraph "Registry Phase"
        D --> E[Push to GHCR]
        E --> F[Tag with SHA]
        F --> G[Push to Artifact Registry]
    end

    subgraph "Deploy Phase"
        G --> H[Deploy to Cloud Run]
        H --> I[Configure Scaling]
        I --> J[Set Environment Vars]
    end

    subgraph "Verification"
        J --> K[Health Check]
        K --> L{Healthy?}
        L -->|Yes| M[Route Traffic]
        L -->|No| N[Rollback]
    end
```

### Cloud Run Configuration

```mermaid
graph TB
    subgraph "Cloud Run Service"
        A[churn-prediction-api]
        
        subgraph "Configuration"
            B[Memory: 1Gi]
            C[CPU: 1]
            D[Min Instances: 0]
            E[Max Instances: 3]
            F[Port: 8000]
        end
        
        subgraph "Environment"
            G[MODEL_PATH=/app/models]
            H[LOG_LEVEL=INFO]
        end
    end
```

---

## Monitoring and Drift Detection

### Monitoring Architecture

```mermaid
flowchart TB
    subgraph "Data Collection"
        A[Prediction Requests] --> B[Log Features]
        A --> C[Log Predictions]
        A --> D[Log Latency]
    end

    subgraph "Storage"
        B --> E[Feature Store]
        C --> F[Prediction Log]
        D --> G[Metrics Store]
    end

    subgraph "Analysis"
        E --> H[Drift Detection]
        F --> I[Performance Tracking]
        G --> J[SLA Monitoring]
    end

    subgraph "Alerting"
        H --> K{Drift > Threshold?}
        I --> L{Accuracy Drop?}
        J --> M{Latency High?}
        K -->|Yes| N[Alert: Retrain]
        L -->|Yes| N
        M -->|Yes| O[Alert: Scale]
    end
```

### Drift Detection Process

```mermaid
flowchart LR
    A[Production Data] --> B[Compare to Training]
    B --> C[Calculate PSI<br/>Population Stability Index]
    C --> D{PSI > 0.2?}
    D -->|Yes| E[Significant Drift<br/>Trigger Retrain]
    D -->|No| F[Normal<br/>Continue Monitoring]
```

### Weekly Monitoring Schedule

```mermaid
gantt
    title Weekly MLOps Schedule
    dateFormat  X
    axisFormat %d

    section Data
    Collect Production Data    :a1, 0, 1d
    Calculate Drift Metrics    :a2, after a1, 1d

    section Model
    Evaluate Performance       :b1, after a2, 1d
    Compare to Baseline        :b2, after b1, 1d

    section Action
    Retrain if Needed          :c1, after b2, 2d
    Deploy Updates             :c2, after c1, 1d
```

---

## Configuration

### Pipeline Configuration (config.yaml)

```yaml
# Data settings
data:
  source: "kaggle"  # or "github"
  raw_path: "data/raw/telco_churn.csv"
  processed_path: "data/processed/"

# Splitting configuration
splitting:
  test_size: 0.2
  validation_size: 0.2
  random_state: 42
  stratify: true

# Model training
models:
  random_state: 42
  baseline:
    - logistic_regression
    - decision_tree
    - random_forest
    - svm
  advanced:
    - xgboost
    - lightgbm
    - catboost
    - mlp
    - voting_ensemble

# Hyperparameter optimization
optimization:
  enabled: true
  n_trials: 100
  cv_folds: 5
  metric: "roc_auc"

# Thresholds
thresholds:
  roc_auc_minimum: 0.75
  drift_psi_maximum: 0.2
  latency_p95_maximum: 500  # ms

# Monitoring
monitoring:
  enabled: true
  schedule: "weekly"
  alert_channels:
    - email
    - slack
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `MODEL_PATH` | Path to model files | `/app/models` |
| `LOG_LEVEL` | Logging verbosity | `INFO` |
| `METRICS_ENABLED` | Enable Prometheus metrics | `true` |
| `MAX_WORKERS` | Prediction workers | `4` |

---

## Troubleshooting

### Common Issues

```mermaid
flowchart TB
    A[Pipeline Failure] --> B{Which Stage?}
    
    B -->|Data| C[Data Issues]
    C --> C1[Check data source]
    C --> C2[Validate schema]
    C --> C3[Check for nulls]
    
    B -->|Training| D[Training Issues]
    D --> D1[Check memory]
    D --> D2[Verify dependencies]
    D --> D3[Check convergence]
    
    B -->|Deployment| E[Deployment Issues]
    E --> E1[Check credentials]
    E --> E2[Verify image]
    E --> E3[Check quotas]
    
    B -->|Monitoring| F[Monitoring Issues]
    F --> F1[Check endpoints]
    F --> F2[Verify metrics]
    F --> F3[Check alerts]
```

### Error Resolution

| Error | Cause | Solution |
|-------|-------|----------|
| `Dataset not found` | Missing data file | Run data download script |
| `Convergence warning` | Unscaled features | Apply StandardScaler |
| `ROC-AUC below threshold` | Poor model fit | Increase training data or trials |
| `Deployment failed` | Invalid credentials | Regenerate service account key |
| `Health check failed` | Container crash | Check logs, increase memory |

---

## Workflow Triggers

### GitHub Actions Triggers

```mermaid
flowchart LR
    subgraph "Triggers"
        A[Push to main]
        B[Push to develop]
        C[Pull Request]
        D[Weekly Schedule]
        E[Manual Dispatch]
    end

    subgraph "Workflows"
        F[CI/CD Pipeline]
        G[MLOps Pipeline]
        H[Frontend CI/CD]
    end

    A --> F
    A --> G
    B --> F
    B --> G
    C --> F
    C --> G
    D --> G
    E --> G
```

---

## Model Versioning and Registry

### Model Artifact Management

```mermaid
flowchart TB
    subgraph "Training Output"
        A[Trained Model] --> B[Model Artifacts]
        B --> C[model.pkl]
        B --> D[scaler.pkl]
        B --> E[metadata.json]
    end

    subgraph "Versioning"
        C --> F[Git SHA Tag]
        D --> F
        E --> F
        F --> G[models/best_model/]
    end

    subgraph "Registry"
        G --> H[GitHub Repository]
        G --> I[Docker Image]
        I --> J[Container Registry]
    end
```

### Artifact Contents

| Artifact | Contents | Purpose |
|----------|----------|---------|
| `model.pkl` | Trained model weights | Inference |
| `scaler.pkl` | Feature scaler | Preprocessing |
| `metadata.json` | Training metrics, parameters | Auditing |
| `feature_names.json` | Feature list and order | Validation |

---

## Security Considerations

### Secrets Management

```mermaid
flowchart TB
    subgraph "Secrets Storage"
        A[GitHub Secrets]
        B[GCP Secret Manager]
    end

    subgraph "CI/CD Access"
        A --> C[GCP_SA_KEY]
        A --> D[GCP_PROJECT_ID]
        A --> E[VERCEL_TOKEN]
    end

    subgraph "Runtime Access"
        B --> F[API Keys]
        B --> G[Database Credentials]
    end

    subgraph "Never Commit"
        H[.env files with secrets]
        I[Service account keys]
        J[API tokens]
    end
```

### Security Best Practices

| Practice | Implementation |
|----------|----------------|
| No hardcoded secrets | Use environment variables |
| Minimal permissions | Least privilege service accounts |
| Rotate credentials | Regular key rotation schedule |
| Scan for secrets | Pre-commit hooks |
| Audit logs | Cloud logging enabled |

---

## Rollback Procedures

### Rollback Flow

```mermaid
flowchart TB
    A[Issue Detected] --> B{Severity?}
    
    B -->|Critical| C[Immediate Rollback]
    B -->|High| D[Planned Rollback]
    B -->|Medium| E[Fix Forward]
    
    C --> F[Revert to Previous Image]
    F --> G[Update Cloud Run]
    G --> H[Verify Health]
    
    D --> I[Identify Last Good Version]
    I --> J[Schedule Maintenance]
    J --> G
    
    E --> K[Create Hotfix]
    K --> L[Deploy Fix]
    L --> H
```

### Rollback Commands

```bash
# List available revisions
gcloud run revisions list --service=churn-prediction-api

# Rollback to specific revision
gcloud run services update-traffic churn-prediction-api \
  --to-revisions=REVISION_NAME=100

# Rollback to previous revision
gcloud run services update-traffic churn-prediction-api \
  --to-latest
```

---

## Performance Benchmarks

### Inference Latency

| Percentile | Target | Actual |
|------------|--------|--------|
| P50 | < 50ms | ~35ms |
| P90 | < 100ms | ~75ms |
| P95 | < 200ms | ~120ms |
| P99 | < 500ms | ~250ms |

### Throughput

| Metric | Value |
|--------|-------|
| Requests per second | ~100 RPS |
| Concurrent users | ~50 |
| Cold start time | ~3s |

### Resource Usage

```mermaid
xychart-beta
    title "Resource Usage Under Load"
    x-axis ["Idle", "10 RPS", "50 RPS", "100 RPS"]
    y-axis "Memory (MB)" 0 --> 800
    bar [256, 320, 450, 620]
```

---

## Future Enhancements

### Planned Improvements

```mermaid
roadmap
    title MLOps Roadmap
    section Q1
        A/B Testing Framework: done, a1
        Feature Store Integration: active, a2
    section Q2
        Real-time Monitoring Dashboard: b1
        Automated Retraining: b2
    section Q3
        Multi-model Serving: c1
        Explainability API: c2
    section Q4
        Edge Deployment: d1
        Federated Learning: d2
```

### Enhancement Details

| Enhancement | Description | Priority |
|-------------|-------------|----------|
| A/B Testing | Compare model versions in production | High |
| Feature Store | Centralized feature management | High |
| Real-time Dashboard | Grafana/DataDog integration | Medium |
| Auto-retraining | Trigger retraining on drift | Medium |
| Explainability | SHAP values in API response | Low |

