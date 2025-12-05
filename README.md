# Telco Customer Churn Prediction

<!-- GitHub Actions Badges -->
[![CI/CD Pipeline](https://github.com/username/telco-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/username/telco-churn-prediction/actions/workflows/ci.yml)
[![MLOps Pipeline](https://github.com/username/telco-churn-prediction/actions/workflows/mlops.yml/badge.svg)](https://github.com/username/telco-churn-prediction/actions/workflows/mlops.yml)
[![Frontend CI/CD](https://github.com/username/telco-churn-prediction/actions/workflows/frontend.yml/badge.svg)](https://github.com/username/telco-churn-prediction/actions/workflows/frontend.yml)

<!-- Technology Badges -->
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Next.js](https://img.shields.io/badge/Next.js-16-black.svg)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<!-- Deployment Badges -->
[![Vercel](https://img.shields.io/badge/Vercel-Deployed-black.svg)](https://vercel.com)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://churn-predictor.streamlit.app)

<p align="center">
  <img src="https://img.icons8.com/fluency/96/combo-chart.png" alt="Churn Prediction" width="120"/>
</p>

<p align="center">
  <b>An end-to-end machine learning pipeline for predicting customer churn</b><br>
  <i>Built with scikit-learn, XGBoost, LightGBM, CatBoost, FastAPI, and Streamlit</i>
</p>

---

## Latest Model Results

> **Best Model: Logistic Regression** with ROC-AUC of **84.17%**

### Comprehensive Model Comparison (Test Set)

| Rank | Model | ROC-AUC | F1-Score | Recall | Precision | Accuracy |
|:----:|-------|:-------:|:--------:|:------:|:---------:|:--------:|
| 1 | **Logistic Regression** | **0.8417** | 0.6173 | 0.7914 | 0.5060 | 0.7395 |
| 2 | MLP Neural Network | 0.8411 | 0.5892 | 0.6310 | 0.5528 | 0.7722 |
| 3 | Random Forest | 0.8407 | 0.6309 | 0.7540 | 0.5423 | 0.7658 |
| 4 | CatBoost | 0.8403 | 0.6198 | 0.8021 | 0.5051 | 0.7388 |
| 5 | LightGBM | 0.8357 | 0.6256 | 0.7460 | 0.5386 | 0.7630 |
| 6 | Voting Ensemble | 0.8332 | 0.6168 | 0.7273 | 0.5351 | 0.7587 |
| 7 | XGBoost | 0.8209 | 0.6168 | 0.7059 | 0.5477 | 0.7672 |
| 8 | SVM | 0.7962 | 0.6192 | 0.7914 | 0.5086 | 0.7417 |
| 9 | Decision Tree | 0.7573 | 0.5661 | 0.7273 | 0.4634 | 0.7040 |

*Last updated: December 2024*

### Key Insights

 **Top Churn Predictors** (SHAP Feature Importance):
1. `contract_tenure_interaction` (0.61) - Contract type × tenure interaction
2. `tenure_to_charge_ratio` (0.24) - Value-for-money indicator
3. `InternetService_Fiber optic` (0.23) - Fiber optic customers churn more
4. `MonthlyCharges` (0.21) - Higher charges correlate with churn
5. `PaymentMethod_Electronic check` (0.15) - E-check users at higher risk

 **Business Metrics**:
- Dataset: 7,043 customers (IBM Telco dataset)
- Churn Rate: 26.5%
- Model can identify **80%+ of churners** (high recall)

---

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/your-username/telco-churn-prediction.git
cd telco-churn-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Models

```bash
# Run the full training pipeline
python src/train_pipeline.py

# Or run comprehensive model comparison
python src/compare_all_models.py
```

### 3. Launch Dashboard

```bash
# Start the modern UI dashboard
streamlit run ui/app.py
```

### 4. Start API Server

```bash
# Launch FastAPI server
uvicorn deployment.fastapi_app.main:app --reload --port 8000
```

---

## Project Structure

```
telco-churn-prediction/
│
├──  data/
│   ├── raw/                    # Original Telco dataset
│   ├── processed/              # Cleaned & engineered features
│   └── interim/                # Intermediate processing files
│
├──  models/
│   ├── baseline/               # Logistic Regression, Decision Tree, RF
│   ├── advanced/               # XGBoost, LightGBM, CatBoost
│   └── best_model/             # Production-ready model
│
├──  reports/
│   ├── figures/                # Visualizations (ROC curves, SHAP plots)
│   │   ├── comparison/         # Model comparison charts
│   │   ├── evaluation/         # Confusion matrices, PR curves
│   │   ├── interpretation/     # SHAP summary & dependence plots
│   │   └── performance/        # Performance dashboards
│   └── metrics/                # CSV/JSON metrics files
│
├──  src/
│   ├── data/                   # DataLoader, DataCleaner
│   ├── features/               # FeatureEngineer, transformations
│   ├── models/                 # All model classes
│   │   ├── baseline_models.py
│   │   ├── advanced_models.py
│   │   ├── extended_models.py  # SVM, MLP, Ensembles, Survival
│   │   └── model_selection.py
│   ├── visualization/          # Plotting utilities
│   ├── utils/                  # Logger, config, helpers
│   ├── train_pipeline.py       # Main training orchestrator
│   └── compare_all_models.py   # Comprehensive comparison
│
├──  ui/
│   ├── app.py                  # Modern Streamlit dashboard
│   ├── .streamlit/config.toml  # Theme configuration
│   └── requirements.txt
│
├──  deployment/
│   ├── fastapi_app/            # REST API
│   ├── streamlit_app/          # Legacy Streamlit app
│   ├── docker/                 # Docker configurations
│   └── monitoring/             # Grafana & Prometheus configs
│       ├── grafana/
│       │   ├── dashboards/     # Pre-configured dashboards
│       │   └── provisioning/   # Auto-provisioning configs
│       └── prometheus/
│           ├── prometheus.yml  # Scrape configuration
│           └── alerts/         # Alert rules
│
├──  notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├──  tests/
│   └── test_*.py               # Unit tests
│
├──  config/
│   └── config.yaml             # Central configuration
│
├──  frontend/                  # Next.js Dashboard
│   ├── src/
│   │   ├── app/                # App router pages
│   │   ├── components/         # UI components
│   │   └── lib/                # Utilities
│   ├── vercel.json             # Vercel deployment config
│   └── package.json
│
├──  .github/
│   └── workflows/
│       ├── ci.yml              # CI pipeline
│       ├── mlops.yml           # Full MLOps pipeline
│       ├── frontend.yml        # Frontend CI/CD + Vercel
│       └── deploy.yml          # Unified deployment
│
├──  docs/
│   └── CI_CD_SETUP.md          # Complete CI/CD documentation
│
├──  Docker files
│   ├── Dockerfile.api
│   ├── Dockerfile.streamlit
│   ├── docker-compose.yml
│   └── docker-compose.monitoring.yml  # Full MLOps stack
│
└──  requirements.txt
```

---

## 🚀 CI/CD Pipeline

### Automated Workflows

| Workflow | Purpose | Trigger |
|----------|---------|---------|
| **CI** | Lint, test, build Docker | Push, PR |
| **MLOps** | Train, validate, deploy models | Push, weekly schedule, manual |
| **Frontend** | Build, deploy to Vercel | Push to `frontend/**` |
| **Deploy** | Unified multi-service deployment | Manual |

### Setup Guide

1. **Fork/Clone** the repository
2. **Add secrets** in GitHub Settings → Secrets:
   - `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID` (for frontend)
   - Optional: `GCP_SA_KEY` (for Cloud Run) or `RAILWAY_TOKEN`
3. **Push to main** - workflows run automatically

📖 **Full documentation:** [docs/CI_CD_SETUP.md](docs/CI_CD_SETUP.md)

---

##  Model Architecture

### Models Implemented

| Category | Models | Best For |
|----------|--------|----------|
| **Classic ML** | Logistic Regression, Decision Tree, Random Forest, SVM | Interpretability, baseline |
| **Gradient Boosting** | XGBoost, LightGBM, CatBoost | High accuracy, production |
| **Deep Learning** | MLP Neural Network | Complex patterns, large data |
| **Ensembles** | Stacking, Voting | Maximum accuracy |
| **Survival Analysis** | Cox Proportional Hazards | Time-to-churn modeling |

### Pipeline Flow

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Raw Data  │ ──▶ │   Cleaning  │ ──▶ │  Features   │ ──▶ │   Split     │
│   (7,043)   │     │   & EDA     │     │  Engineering│     │ Train/Val/Test│
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                                                                   │
       ┌───────────────────────────────────────────────────────────┘
       ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Train     │ ──▶ │  Optimize   │ ──▶ │  Evaluate   │ ──▶ │   Deploy    │
│   Models    │     │  (Optuna)   │     │  & Explain  │     │   API/UI    │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
```

---

##  Dashboard Features

<table>
<tr>
<td width="50%">

###  Dashboard Home
- Real-time KPI metrics
- Churn risk distribution
- Monthly trend analysis
- Recent predictions table

</td>
<td width="50%">

###  Prediction Engine
- Single customer prediction
- Probability gauge charts
- Risk level classification
- Actionable recommendations

</td>
</tr>
<tr>
<td>

###  Analytics
- Segment analysis
- Contract type breakdown
- Cohort analysis
- Trend monitoring

</td>
<td>

###  Model Performance
- ROC/PR curves
- Confusion matrix
- SHAP feature importance
- Model comparison

</td>
</tr>
</table>

---

##  API Usage

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch predictions |
| GET | `/model/info` | Model metadata |

### Example Request

```python
import requests

customer = {
    "tenure": 12,
    "MonthlyCharges": 75.50,
    "TotalCharges": 906.0,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check"
    # ... other features
}

response = requests.post(
    "http://localhost:8000/predict",
    json=customer
)

print(response.json())
# {
#     "customer_id": "CUST-001",
#     "churn_probability": 0.72,
#     "churn_prediction": "Yes",
#     "risk_level": "High",
#     "top_factors": ["Month-to-month contract", "Electronic check payment"]
# }
```

---

##  Docker Deployment

```bash
# Build and run all services
docker-compose up -d

# Services available:
# - API:       http://localhost:8000
# - Dashboard: http://localhost:8501
# - Docs:      http://localhost:8000/docs
```

### Full MLOps Stack with Monitoring

```bash
# Launch complete stack (API, Dashboard, Prometheus, Grafana)
docker-compose -f docker-compose.monitoring.yml up -d

# Additional services:
# - Prometheus: http://localhost:9090
# - Grafana:    http://localhost:3000 (admin/admin123)
```

---

##  Monitoring & Observability

### Grafana Dashboards
- **Model Performance**: ROC-AUC, accuracy, precision, recall gauges
- **Prediction Volume**: Request rates and churn predictions over time
- **Data Drift**: Feature distribution drift monitoring
- **API Health**: Latency, error rates, active connections

### Prometheus Alerts
- Model accuracy degradation
- High API latency (P95 > 500ms)
- Data drift detection
- System resource alerts

### Model Monitoring
```python
from src.monitoring import DriftDetector, PerformanceTracker

# Detect data drift
detector = DriftDetector('data/processed/train.csv')
report = detector.generate_report(production_data)

# Track performance
tracker = PerformanceTracker()
tracker.log_prediction(customer_id, prediction, probability)
metrics = tracker.calculate_metrics(period_days=7)
```

---

##  Visualizations

### Model Comparison
![Model Comparison](reports/figures/comparison/model_comparison_roc_auc.png)

### Feature Importance (SHAP)
![SHAP Summary](reports/figures/interpretation/shap_summary.png)

---

## 🔧 Configuration

Edit `config/config.yaml` to customize:

```yaml
# Model settings
models:
  random_state: 42
  
# Data splitting
splitting:
  test_size: 0.2
  validation_size: 0.2
  
# Optimization
optimization:
  n_trials: 100
  cv_folds: 5
```

---

##  Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

---

##  CI/CD & GitOps

### GitHub Actions Pipelines

**CI Pipeline** (`ci.yml`):
- Code linting (flake8, black, isort)
- Unit tests with coverage
- Docker image builds
- Security scanning

**MLOps Pipeline** (`mlops.yml`):
- Model training & validation
- Performance threshold checks
- Automated deployment (staging → production)
- Weekly model monitoring

### Workflow Triggers
```yaml
# Automatic on push to main/develop
# Scheduled weekly model checks
# Manual retraining via workflow_dispatch
```

---

## 📚 Documentation

For detailed technical guides, see:

| Document | Description |
|----------|-------------|
| [Feature Selection Guide](docs/FEATURE_SELECTION_GUIDE.md) | **Comprehensive feature selection & engineering justification** |
| [Convergence Guide](docs/CONVERGENCE_GUIDE.md) | Understanding ML convergence, proper settings, and troubleshooting |
| [Models Guide](models/README.md) | Comprehensive model documentation and usage |
| [Reports Guide](reports/README.md) | Visualization and metrics documentation |
| [Metrics Guide](reports/metrics/README.md) | Performance metrics and comparison data |

---

##  References

- [IBM Telco Customer Churn Dataset](https://www.kaggle.com/blastchar/telco-customer-churn)
- [SHAP: SHapley Additive exPlanations](https://github.com/slundberg/shap)
- [Optuna: Hyperparameter Optimization](https://optuna.org/)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
