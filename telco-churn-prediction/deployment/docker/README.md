# Docker Configuration

This directory contains Docker configuration files for containerized deployment.

## Files
- `Dockerfile.api` - FastAPI backend container
- `Dockerfile.ui` - Streamlit dashboard container
- `Dockerfile.monitoring` - Monitoring stack container
- `docker-compose.yml` - Multi-container orchestration

## Quick Start

```bash
# Build and run all services
docker-compose up -d

# Build specific service
docker build -f Dockerfile.api -t churn-api .

# View logs
docker-compose logs -f
```

## Services
- **API**: http://localhost:8000
- **Dashboard**: http://localhost:8501
- **Grafana**: http://localhost:3000
- **Prometheus**: http://localhost:9090
