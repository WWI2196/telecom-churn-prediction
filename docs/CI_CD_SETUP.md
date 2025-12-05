# CI/CD Pipeline Documentation

This document provides comprehensive instructions for setting up and using the CI/CD pipeline for the Churn Prediction project.

## 📋 Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Prerequisites](#prerequisites)
4. [GitHub Actions Workflows](#github-actions-workflows)
5. [Vercel Deployment Setup](#vercel-deployment-setup)
6. [API Deployment Options](#api-deployment-options)
7. [Environment Variables & Secrets](#environment-variables--secrets)
8. [Manual Deployment](#manual-deployment)
9. [Monitoring & Alerts](#monitoring--alerts)
10. [Troubleshooting](#troubleshooting)

---

## Overview

The CI/CD pipeline automates the entire software delivery process:

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│   Commit    │───▶│  Lint/Test   │───▶│    Build    │───▶│   Deploy     │
│   (Push)    │    │  (Quality)   │    │  (Artifacts)│    │  (Staging)   │
└─────────────┘    └──────────────┘    └─────────────┘    └──────────────┘
                                                                 │
                                                                 ▼
                   ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
                   │   Monitor    │◀───│  Health     │◀───│   Deploy     │
                   │   (Metrics)  │    │  (Check)    │    │ (Production) │
                   └──────────────┘    └─────────────┘    └──────────────┘
```

### Components

| Component | Technology | Purpose |
|-----------|------------|---------|
| **ML Pipeline** | Python, scikit-learn | Model training & evaluation |
| **API** | FastAPI, Docker | Model serving & predictions |
| **Frontend** | Next.js, Vercel | User dashboard |
| **Monitoring** | Prometheus, Grafana | Metrics & alerting |

---

## Architecture

### Workflow Files

```
.github/workflows/
├── ci.yml           # Basic CI for all branches
├── mlops.yml        # ML pipeline: train, validate, deploy models
├── frontend.yml     # Frontend CI/CD with Vercel
└── deploy.yml       # Unified deployment (manual trigger)
```

### Trigger Summary

| Workflow | Trigger | Branches |
|----------|---------|----------|
| `ci.yml` | push, PR | main, develop |
| `mlops.yml` | push, PR, schedule (weekly), manual | main, develop |
| `frontend.yml` | push, PR (frontend changes only) | main, develop |
| `deploy.yml` | manual (workflow_dispatch) | any |

---

## Prerequisites

### Required Accounts

1. **GitHub** - Repository hosting
2. **Vercel** - Frontend deployment (free tier available)
3. **Docker Hub / GHCR** - Container registry
4. **Optional**: Google Cloud, Railway, or AWS for API hosting

### Local Tools

```bash
# Install required CLI tools
npm install -g vercel
pip install kagglehub  # For dataset download
```

---

## GitHub Actions Workflows

### 1. CI Workflow (`ci.yml`)

Basic continuous integration for every commit:

```yaml
Jobs:
1. lint      - Code quality (flake8, black, isort)
2. test      - Run pytest with coverage
3. build     - Build Docker images (main branch only)
4. security  - Security scanning (pip-audit)
```

### 2. MLOps Workflow (`mlops.yml`)

Complete ML pipeline:

```yaml
Jobs:
1. lint      - Code quality + type checking (mypy)
2. test      - Tests with coverage + artifact upload
3. train     - Model training & validation (ROC-AUC threshold: 0.75)
4. build     - Docker images pushed to GHCR
5. security  - Trivy vulnerability scanning
6. deploy    - Staging → Production (with approval)
7. monitor   - Weekly drift detection (scheduled)
```

### 3. Frontend Workflow (`frontend.yml`)

Next.js specific pipeline:

```yaml
Jobs:
1. lint      - ESLint + TypeScript type check
2. build     - Next.js production build
3. preview   - Deploy PR previews to Vercel
4. production - Deploy main branch to Vercel
5. lighthouse - Performance audit (post-deploy)
6. e2e       - Playwright tests (optional)
```

### 4. Deploy Workflow (`deploy.yml`)

Manual unified deployment:

```yaml
Inputs:
- deploy_api: true/false
- deploy_frontend: true/false
- environment: staging/production

Jobs:
1. deploy-api      - Cloud Run, Railway, or GHCR
2. deploy-frontend - Vercel
3. health-check    - Verify deployments
4. notify          - Slack notifications
```

---

## Vercel Deployment Setup

### Step 1: Install Vercel CLI

```bash
npm install -g vercel
```

### Step 2: Link Project

```bash
cd frontend
vercel login
vercel link
```

This creates `.vercel/project.json` with your project settings.

### Step 3: Get Vercel IDs

After linking, get your IDs:

```bash
cat .vercel/project.json
# Output:
# {"projectId":"prj_xxx","orgId":"team_xxx"}
```

### Step 4: Get Vercel Token

1. Go to https://vercel.com/account/tokens
2. Create new token with name: `github-actions`
3. Copy the token

### Step 5: Add GitHub Secrets

Go to **Repository → Settings → Secrets and variables → Actions**

Add these secrets:

| Secret | Value |
|--------|-------|
| `VERCEL_TOKEN` | Your Vercel token |
| `VERCEL_ORG_ID` | From `.vercel/project.json` |
| `VERCEL_PROJECT_ID` | From `.vercel/project.json` |

### Step 6: Configure Environment Variables in Vercel

In Vercel Dashboard → Project → Settings → Environment Variables:

| Variable | Value | Environment |
|----------|-------|-------------|
| `NEXT_PUBLIC_API_URL` | `https://api.yourdomain.com` | Production |
| `NEXT_PUBLIC_API_URL` | `https://staging-api.yourdomain.com` | Preview |

---

## API Deployment Options

### Option 1: Google Cloud Run

**Secrets needed:**
- `GCP_SA_KEY` - Service account JSON key
- `GCP_PROJECT` - Project ID

**Variables needed:**
- `DEPLOY_TARGET` = `cloud-run`
- `GCP_REGION` = `us-central1`

```bash
# Create service account
gcloud iam service-accounts create github-actions
gcloud projects add-iam-policy-binding PROJECT_ID \
  --member="serviceAccount:github-actions@PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/run.admin"
gcloud iam service-accounts keys create key.json \
  --iam-account=github-actions@PROJECT_ID.iam.gserviceaccount.com
```

### Option 2: Railway

**Secrets needed:**
- `RAILWAY_TOKEN` - Railway API token

**Variables needed:**
- `DEPLOY_TARGET` = `railway`

```bash
# Get Railway token
railway login
railway whoami  # Shows token info
```

### Option 3: GitHub Container Registry (Self-hosted)

**Variables needed:**
- `DEPLOY_TARGET` = `ghcr`

Images pushed to: `ghcr.io/username/churn-prediction-api:tag`

---

## Environment Variables & Secrets

### Complete Secrets List

| Secret | Required | Used By |
|--------|----------|---------|
| `VERCEL_TOKEN` | ✅ Frontend | frontend.yml, deploy.yml |
| `VERCEL_ORG_ID` | ✅ Frontend | frontend.yml, deploy.yml |
| `VERCEL_PROJECT_ID` | ✅ Frontend | frontend.yml, deploy.yml |
| `GCP_SA_KEY` | Cloud Run only | deploy.yml |
| `RAILWAY_TOKEN` | Railway only | deploy.yml |
| `CODECOV_TOKEN` | Optional | ci.yml, mlops.yml |
| `SLACK_WEBHOOK_URL` | Optional | deploy.yml |

### Complete Variables List

| Variable | Default | Description |
|----------|---------|-------------|
| `DEPLOY_TARGET` | `ghcr` | `cloud-run`, `railway`, or `ghcr` |
| `GCP_PROJECT` | - | Google Cloud project ID |
| `GCP_REGION` | `us-central1` | Google Cloud region |
| `API_URL` | `http://localhost:8000` | Backend API URL |

---

## Manual Deployment

### Deploy Frontend Only

```bash
cd frontend
vercel --prod  # Production
vercel         # Preview
```

### Deploy API Only

```bash
# Build locally
docker build -t churn-api -f Dockerfile.api .

# Push to registry
docker tag churn-api ghcr.io/username/churn-api:latest
docker push ghcr.io/username/churn-api:latest
```

### Trigger Workflow Manually

1. Go to **Actions** tab in GitHub
2. Select **Deploy All Services**
3. Click **Run workflow**
4. Choose options and click **Run**

---

## Monitoring & Alerts

### GitHub Actions Status Badge

Add to your README:

```markdown
![CI](https://github.com/username/churn-prediction/workflows/CI%2FCD%20Pipeline/badge.svg)
![MLOps](https://github.com/username/churn-prediction/workflows/MLOps%20Pipeline/badge.svg)
![Frontend](https://github.com/username/churn-prediction/workflows/Frontend%20CI%2FCD/badge.svg)
```

### Slack Notifications

1. Create a Slack App with Incoming Webhooks
2. Add `SLACK_WEBHOOK_URL` as a repository variable
3. Notifications sent on deployments

### Grafana Dashboards

After deploying with monitoring:

```bash
docker-compose -f docker-compose.monitoring.yml up -d
```

Access Grafana at http://localhost:3000 (admin/admin123)

---

## Prometheus & Grafana Monitoring

### Overview

The monitoring stack includes:

| Service | Port | Purpose |
|---------|------|---------|
| **Prometheus** | 9090 | Metrics collection & alerting |
| **Grafana** | 3000 | Visualization & dashboards |
| **Node Exporter** | 9100 | Host system metrics |
| **cAdvisor** | 8080 | Container metrics |
| **Redis** | 6379 | Prediction caching |

### Local Deployment

```bash
# Start full monitoring stack
docker-compose -f docker-compose.monitoring.yml up -d

# Check services
docker-compose -f docker-compose.monitoring.yml ps

# View logs
docker-compose -f docker-compose.monitoring.yml logs -f
```

### Prometheus Configuration

Located at: `deployment/monitoring/prometheus/prometheus.yml`

**Scrape targets:**
- `churn-api:8000/metrics` - API metrics (15s interval)
- `churn-api:8000/model/metrics` - ML model metrics (60s interval)
- `node-exporter:9100` - System metrics
- `cadvisor:8080` - Container metrics

### Grafana Setup

**Default credentials:** admin / admin123

**Pre-configured dashboards:**
- `deployment/monitoring/grafana/dashboards/churn_monitoring.json`

**Key metrics tracked:**
- API request latency (p50, p95, p99)
- Prediction throughput (requests/sec)
- Model inference time
- Churn probability distribution
- Container CPU/Memory usage
- System load & disk I/O

### Alert Rules

Located at: `deployment/monitoring/prometheus/alerts/`

**Available alerts:**
- High API latency (> 500ms)
- Low prediction accuracy
- High error rate (> 5%)
- Container memory pressure
- Model drift detected

### Cloud Monitoring Options

#### Option 1: Grafana Cloud (Recommended)

1. Create free account at https://grafana.com/cloud
2. Get your Prometheus remote write URL and API key
3. Add to `prometheus.yml`:

```yaml
remote_write:
  - url: "https://prometheus-xxx.grafana.net/api/prom/push"
    basic_auth:
      username: "YOUR_USER_ID"
      password: "YOUR_API_KEY"
```

#### Option 2: AWS CloudWatch

Use the CloudWatch agent with Prometheus metrics:

```bash
# Install CloudWatch agent in your container
pip install aws-embedded-metrics
```

#### Option 3: Google Cloud Monitoring

```bash
# Configure Prometheus to export to GCP
gcloud services enable monitoring.googleapis.com
```

---

## Docker Backend Deployment

### Deployment Options

| Platform | Pros | Cons | Cost |
|----------|------|------|------|
| **Docker Compose (VPS)** | Full control, monitoring included | Self-managed | $5-20/mo |
| **Google Cloud Run** | Auto-scaling, managed | No persistent storage | Pay-per-use |
| **Railway** | Easy deploy, free tier | Limited free tier | $5+/mo |
| **Render** | Simple, auto-deploy | Cold starts | Free-$7/mo |

### Option 1: Docker Compose on VPS (DigitalOcean/AWS/GCP)

```bash
# 1. SSH to your server
ssh user@your-server

# 2. Clone repository
git clone https://github.com/WWI2196/telecom-churn-prediction.git
cd telecom-churn-prediction

# 3. Pull images from GHCR
echo $GITHUB_TOKEN | docker login ghcr.io -u USERNAME --password-stdin
docker-compose -f docker-compose.monitoring.yml pull

# 4. Start all services
docker-compose -f docker-compose.monitoring.yml up -d

# 5. Verify
curl http://localhost:8000/health
```

**Required ports:**
- 8000: API
- 8501: Streamlit Dashboard
- 3001: Next.js Frontend
- 9090: Prometheus
- 3000: Grafana

### Option 2: Google Cloud Run

```bash
# 1. Build and push to GCR
gcloud auth configure-docker
docker build -t gcr.io/PROJECT_ID/churn-api -f Dockerfile.api .
docker push gcr.io/PROJECT_ID/churn-api

# 2. Deploy
gcloud run deploy churn-api \
  --image gcr.io/PROJECT_ID/churn-api \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 1

# 3. Get URL
gcloud run services describe churn-api --format='value(status.url)'
```

### Option 3: Railway

```bash
# 1. Install Railway CLI
npm install -g @railway/cli

# 2. Login and init
railway login
railway init

# 3. Deploy
railway up

# 4. Get URL
railway domain
```

### Option 4: Render

1. Connect GitHub repo at https://render.com
2. Create new "Web Service"
3. Select `Dockerfile.api`
4. Set environment variables:
   - `MODEL_PATH=/app/models/best_model`
   - `LOG_LEVEL=INFO`
5. Deploy!

### GitHub Actions Workflow

Use `deploy-fullstack.yml` for automated deployments:

```bash
# Manual trigger via GitHub CLI
gh workflow run deploy-fullstack.yml \
  --field environment=production \
  --field deploy_target=cloud-run \
  --field include_monitoring=true
```

### Environment Variables for Backend

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `MODEL_PATH` | Yes | `/app/models/best_model` | Path to trained model |
| `LOG_LEVEL` | No | `INFO` | Logging level |
| `PROMETHEUS_MULTIPROC_DIR` | No | `/tmp/prometheus` | Prometheus metrics dir |
| `REDIS_URL` | No | - | Redis connection string |
| `CORS_ORIGINS` | No | `*` | Allowed CORS origins |

---

## Troubleshooting

### Common Issues

#### 1. Vercel deployment fails

```bash
# Check Vercel CLI is logged in
vercel whoami

# Verify project is linked
cat frontend/.vercel/project.json

# Check token is valid
vercel ls --token $VERCEL_TOKEN
```

#### 2. Docker build fails in CI

```bash
# Ensure Dockerfile syntax is correct
docker build -t test -f Dockerfile.api .

# Check for missing files in .dockerignore
cat .dockerignore
```

#### 3. Model training fails

```bash
# Check dataset exists
ls data/raw/

# Run training locally
python src/train_pipeline.py --skip-eda --no-hpo
```

#### 4. Tests fail in CI

```bash
# Run tests locally with same Python version
python -m pytest tests/ -v

# Check coverage
pytest --cov=src tests/
```

### Debug Mode

Add to workflow step for more details:

```yaml
- name: Debug
  run: |
    echo "Event: ${{ github.event_name }}"
    echo "Ref: ${{ github.ref }}"
    echo "SHA: ${{ github.sha }}"
    env
```

---

## Quick Reference

### Deployment Checklist

- [ ] Repository has `main` branch
- [ ] Vercel project linked (`frontend/.vercel/`)
- [ ] All required secrets configured
- [ ] Environment variables set in Vercel
- [ ] Docker files tested locally
- [ ] Tests passing locally

### Workflow Commands

```bash
# Lint code
flake8 src/ && black --check src/ && isort --check-only src/

# Run tests
pytest tests/ -v --cov=src

# Build Docker
docker build -t churn-api -f Dockerfile.api .

# Build frontend
cd frontend && npm run build

# Deploy frontend preview
cd frontend && vercel

# Deploy frontend production
cd frontend && vercel --prod
```

---

## Support

For issues:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review GitHub Actions logs
3. Open an issue in the repository
