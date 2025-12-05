# CI/CD Pipeline Documentation

This document provides comprehensive documentation for the CI/CD pipeline, including architecture, setup, and configuration.

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Workflow Files](#workflow-files)
- [CI/CD Pipeline Stages](#cicd-pipeline-stages)
- [Frontend Pipeline](#frontend-pipeline)
- [Deployment Configuration](#deployment-configuration)
- [Secrets and Variables](#secrets-and-variables)
- [Troubleshooting](#troubleshooting)

---

## Overview

The CI/CD pipeline automates code quality checks, testing, security scanning, Docker image building, and deployment to cloud services.

### Pipeline Summary

```mermaid
flowchart LR
    A[Code Push] --> B[Lint and Test]
    B --> C[Security Scan]
    C --> D[Build Images]
    D --> E[Container Scan]
    E --> F[Push to Registry]
    F --> G[Deploy to Cloud]
```

### Deployment Targets

| Service | Platform | URL |
|---------|----------|-----|
| API | Google Cloud Run | `https://<your-service>.run.app` |
| Frontend | Vercel | Deployed via Vercel |
| Images | GitHub Container Registry | `ghcr.io/<username>/<repo>-api` |
| Images | Google Artifact Registry | `<region>-docker.pkg.dev/<project-id>/<repo>` |

> **Note**: Replace placeholders with your actual deployment values.

---

## Pipeline Architecture

### Complete CI/CD Flow

```mermaid
flowchart TB
    subgraph "Trigger"
        A[Push to main/develop]
        B[Pull Request]
    end

    subgraph "Stage 1: Quality"
        C[Flake8 Linting]
        D[Black Formatting]
        E[isort Imports]
    end

    subgraph "Stage 2: Testing"
        F[Unit Tests]
        G[Coverage Report]
        H[Upload to Codecov]
    end

    subgraph "Stage 3: Security"
        I[pip-audit]
        J[Dependency Scan]
    end

    subgraph "Stage 4: Build"
        K[Build API Image]
        L[Build Dashboard Image]
        M[Save Artifacts]
    end

    subgraph "Stage 5: Trivy Scan"
        N[Container Vulnerabilities]
        O[IaC Scan]
        P[SARIF Upload]
    end

    subgraph "Stage 6: Push"
        Q[Push to GHCR]
        R[Tag with SHA]
    end

    subgraph "Stage 7: Deploy"
        S[Push to Artifact Registry]
        T[Deploy to Cloud Run]
        U[Health Check]
    end

    A --> C
    B --> C
    C --> D --> E --> F
    F --> G --> H --> I
    I --> J --> K
    K --> L --> M --> N
    N --> O --> P --> Q
    Q --> R --> S --> T --> U
```

### Parallel Execution

```mermaid
flowchart TB
    subgraph "Parallel Jobs"
        A[Lint Job] --> D[Build Job]
        B[Test Job] --> D
        C[Security Job] --> D
    end

    subgraph "Sequential Jobs"
        D --> E[Trivy Scan]
        E --> F[Push Images]
        F --> G[Deploy]
    end
```

---

## Workflow Files

### File Structure

```
.github/workflows/
├── ci.yml           # Main CI/CD pipeline
├── mlops.yml        # ML training pipeline
└── frontend.yml     # Frontend deployment
```

### Workflow Triggers

```mermaid
flowchart LR
    subgraph "Events"
        A[push]
        B[pull_request]
        C[schedule]
        D[workflow_dispatch]
    end

    subgraph "ci.yml"
        E[Runs on push to main/develop]
        F[Runs on PRs to main]
    end

    subgraph "mlops.yml"
        G[Runs on push to main/develop]
        H[Weekly schedule]
        I[Manual trigger with retrain option]
    end

    subgraph "frontend.yml"
        J[Runs when frontend/ changes]
        K[Deploys to Vercel]
    end

    A --> E
    A --> G
    A --> J
    B --> F
    C --> H
    D --> I
```

---

## CI/CD Pipeline Stages

### Stage 1: Code Quality

```mermaid
flowchart LR
    subgraph "Linting"
        A[Checkout Code] --> B[Setup Python 3.10]
        B --> C[Install Tools]
        C --> D[Flake8]
        D --> E[Black Check]
        E --> F[isort Check]
    end
```

Configuration:
- Flake8: Max line length 100, various ignores for flexibility
- Black: Standard formatting check
- isort: Import sorting validation

### Stage 2: Testing

```mermaid
flowchart LR
    subgraph "Testing"
        A[Install Dependencies] --> B[Run pytest]
        B --> C[Generate Coverage XML]
        C --> D[Generate HTML Report]
        D --> E[Upload to Codecov]
        E --> F[Save Artifact]
    end
```

Configuration:
- pytest with coverage enabled
- Parallel test execution with pytest-xdist
- Coverage threshold: 70%

### Stage 3: Security Scanning

```mermaid
flowchart LR
    subgraph "Security"
        A[Install pip-audit] --> B[Scan Dependencies]
        B --> C[Report Vulnerabilities]
        C --> D[Continue on Warning]
    end
```

### Stage 4: Docker Build

```mermaid
flowchart TB
    subgraph "Build Process"
        A[Checkout Code]
        B[Set Image Tags]
        
        subgraph "API Image"
            C[docker build -f Dockerfile.api]
            D[Tag as latest and SHA]
        end
        
        subgraph "Dashboard Image"
            E[docker build -f Dockerfile.streamlit]
            F[Tag as latest and SHA]
        end
        
        G[Save as tar artifacts]
    end

    A --> B
    B --> C --> D --> G
    B --> E --> F --> G
```

### Stage 5: Trivy Security Scan

```mermaid
flowchart TB
    subgraph "Container Scanning"
        A[Load Docker Images]
        B[Trivy Scan API Image]
        C[Trivy Scan Dashboard Image]
        D[Generate SARIF Report]
        E[Upload to GitHub Security]
    end

    subgraph "IaC Scanning"
        F[Scan Dockerfiles]
        G[Scan docker-compose]
        H[Report Misconfigurations]
    end

    A --> B --> C --> D --> E
    F --> G --> H
```

### Stage 6: Push to Registry

```mermaid
flowchart LR
    subgraph "GitHub Container Registry"
        A[Login to GHCR] --> B[Push API Image]
        B --> C[Push Dashboard Image]
        C --> D[Tag with SHA]
    end
```

### Stage 7: Deploy to Cloud Run

```mermaid
flowchart TB
    subgraph "Deployment"
        A[Download API Artifact]
        B[Load Docker Image]
        C[Authenticate to GCP]
        D[Setup gcloud CLI]
        E[Enable Artifact Registry]
        F[Create AR Repository]
        G[Push to Artifact Registry]
        H[Deploy to Cloud Run]
        I[Get Service URL]
        J[Health Check]
    end

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J
```

Cloud Run Configuration:
- Region: us-central1
- Memory: 1Gi
- CPU: 1
- Min instances: 0 (scale to zero)
- Max instances: 3
- Port: 8000

---

## Frontend Pipeline

### Frontend CI/CD Flow

```mermaid
flowchart TB
    subgraph "Trigger"
        A[Push to frontend/]
    end

    subgraph "Quality"
        B[ESLint]
        C[TypeScript Check]
    end

    subgraph "Build"
        D[npm ci]
        E[npm run build]
    end

    subgraph "Deploy"
        F[Vercel CLI]
        G[Pull Environment]
        H[Build with Vercel]
        I[Deploy Preview or Production]
    end

    A --> B --> C --> D --> E --> F --> G --> H --> I
```

### Environment Variable Flow

```mermaid
flowchart LR
    subgraph "GitHub"
        A[Repository Variable: API_URL]
    end

    subgraph "Build"
        B[NEXT_PUBLIC_API_URL]
    end

    subgraph "Vercel"
        C[Production Deployment]
    end

    A --> B --> C
```

---

## Deployment Configuration

### Google Cloud Run Setup

```mermaid
flowchart TB
    subgraph "GCP Project"
        A[your-project-id]
        
        subgraph "APIs Enabled"
            B[Cloud Run API]
            C[Artifact Registry API]
            D[IAM API]
        end
        
        subgraph "Service Account"
            E[github-actions@...]
            F[roles/run.admin]
            G[roles/artifactregistry.admin]
            H[roles/iam.serviceAccountUser]
            I[roles/serviceusage.serviceUsageAdmin]
        end
    end
```

### Artifact Registry Setup

```mermaid
flowchart LR
    subgraph "Registry"
        A[REGION-docker.pkg.dev]
        B[your-project-id]
        C[your-repo-name]
        D[api:SHA]
    end

    A --> B --> C --> D
```

### Vercel Setup

```mermaid
flowchart TB
    subgraph "Vercel Configuration"
        A[Project Connected to GitHub]
        B[Auto-deploy disabled]
        C[Deploy via GitHub Actions]
    end

    subgraph "Environment"
        D[NEXT_PUBLIC_API_URL]
        E[Production Environment]
    end

    A --> B --> C
    D --> E
```

---

## Secrets and Variables

### GitHub Secrets

```mermaid
mindmap
  root((GitHub Secrets))
    GCP
      GCP_PROJECT_ID
      GCP_SA_KEY
    Vercel
      VERCEL_TOKEN
      VERCEL_ORG_ID
      VERCEL_PROJECT_ID
    Auto-provided
      GITHUB_TOKEN
```

### Setup Instructions

1. **GCP Service Account Key**:
```bash
# Create service account
gcloud iam service-accounts create github-actions \
    --display-name="GitHub Actions"

# Grant roles
gcloud projects add-iam-policy-binding PROJECT_ID \
    --member="serviceAccount:github-actions@PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/run.admin"

# Create key
gcloud iam service-accounts keys create key.json \
    --iam-account=github-actions@PROJECT_ID.iam.gserviceaccount.com

# Add to GitHub Secrets as GCP_SA_KEY (base64 encoded)
```

2. **Vercel Token**:
   - Go to Vercel Dashboard
   - Settings - Tokens
   - Create new token
   - Add to GitHub Secrets as VERCEL_TOKEN

3. **Vercel Project IDs**:
   - Go to Project Settings
   - Copy Project ID and Org ID
   - Add to GitHub Secrets

### GitHub Variables

| Variable | Value | Usage |
|----------|-------|-------|
| `API_URL` | `https://<your-service>.run.app` | Frontend API endpoint (set after Cloud Run deployment) |

---

## Troubleshooting

### Common Issues

```mermaid
flowchart TB
    A[Pipeline Failed] --> B{Which Job?}
    
    B -->|Lint| C[Code Quality Issue]
    C --> C1[Run locally: flake8 src/]
    C --> C2[Run locally: black src/]
    
    B -->|Test| D[Test Failure]
    D --> D1[Run locally: pytest tests/ -v]
    D --> D2[Check test logs]
    
    B -->|Build| E[Docker Build Failed]
    E --> E1[Check Dockerfile syntax]
    E --> E2[Verify dependencies]
    
    B -->|Trivy| F[Security Vulnerabilities]
    F --> F1[Update dependencies]
    F --> F2[Review SARIF report]
    
    B -->|Deploy| G[Deployment Failed]
    G --> G1[Check GCP credentials]
    G --> G2[Verify quotas]
    G --> G3[Check service account permissions]
```

### Error Messages and Solutions

| Error | Cause | Solution |
|-------|-------|----------|
| `Repository not found` | Missing `contents: read` permission | Add permission to job |
| `BuildKit pull failed` | Docker Hub issues | Use `driver: docker` |
| `Permission denied to enable service` | Missing `serviceusage` role | Add `roles/serviceusage.serviceUsageAdmin` |
| `Image path not supported` | GHCR not supported by Cloud Run | Push to Artifact Registry first |
| `Health check failed` | Container not starting | Check logs, increase memory |

### Debugging Commands

```bash
# Check workflow runs
gh run list --workflow=ci.yml

# View run logs
gh run view RUN_ID --log

# Re-run failed jobs
gh run rerun RUN_ID --failed

# Test Docker build locally
docker build -f Dockerfile.api -t test-api .
docker run -p 8000:8000 test-api
curl http://localhost:8000/health
```

---

## Pipeline Metrics

### Success Rate Tracking

```mermaid
xychart-beta
    title "Pipeline Success Rate (Last 7 Days)"
    x-axis ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    y-axis "Success Rate %" 0 --> 100
    bar [95, 100, 90, 100, 100, 85, 100]
```

### Average Duration

| Stage | Average Duration |
|-------|------------------|
| Lint | 30s |
| Test | 2m |
| Build | 3m |
| Trivy Scan | 1m |
| Push | 1m |
| Deploy | 2m |
| **Total** | **~10m** |

---

## Best Practices

1. **Keep secrets secure**: Never commit secrets to repository
2. **Use specific versions**: Pin action versions (e.g., `actions/checkout@v4`)
3. **Fail fast**: Put quick checks early in the pipeline
4. **Cache dependencies**: Use GitHub Actions cache for faster builds
5. **Monitor costs**: Set up billing alerts for cloud resources
6. **Document changes**: Update this doc when modifying workflows
