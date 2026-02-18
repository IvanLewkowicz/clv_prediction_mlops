# Customer Lifetime Value (CLV) Prediction

> MLOps Zoomcamp Final Project — End-to-end ML pipeline for predicting 90-day Customer Lifetime Value using the UCI Online Retail dataset.

---

## Problem Description

**What problem does this solve?**

E-commerce businesses need to identify which customers are likely to generate the most revenue in the next 90 days. This allows them to:
- Prioritize marketing spend on high-value customers
- Design personalized retention campaigns
- Allocate customer support resources efficiently

**Approach**

We use the classic **RFM (Recency, Frequency, Monetary)** framework to engineer features from transactional data, then train an **XGBoost regression** model to predict each customer's revenue over the next 90 days. The model output is also used for customer segmentation (`low_value`, `medium_value`, `high_value`).

**Dataset**

[UCI Online Retail Dataset](https://archive.ics.uci.edu/ml/datasets/Online+Retail) — ~500k real UK e-commerce transactions from 2010–2011. Downloaded automatically by the pipeline.

---

## Architecture

```
                  ┌─────────────────────────────────────┐
                  │        Prefect Workflow               │
                  │  download → features → train → monitor│
                  └──────────────┬──────────────────────-─┘
                                 │
         ┌───────────────────────┼──────────────────────┐
         │                       │                      │
   ┌─────▼─────┐          ┌──────▼──────┐        ┌──────▼──────┐
   │  MLflow   │          │  XGBoost    │        │  Evidently  │
   │ Tracking  │          │   Model     │        │  Monitoring │
   │ Registry  │          │ (log CLV)   │        │  Reports    │
   └───────────┘          └──────┬──────┘        └─────────────┘
                                 │
                          ┌──────▼──────┐
                          │  FastAPI    │
                          │  /predict   │
                          │  (Docker)   │
                          └─────────────┘
```

---

## Technologies Used

| Category | Tool | Why |
|---|---|---|
| Package/Env management | [uv](https://docs.astral.sh/uv/) | Fast, modern Python package manager |
| Experiment tracking | [MLflow](https://mlflow.org/) | Tracks params/metrics, stores model artifacts |
| Model registry | MLflow Model Registry | Registers + versions trained models |
| Workflow orchestration | [Prefect](https://www.prefect.io/) | Orchestrates the full training pipeline with retries |
| Model deployment | [FastAPI](https://fastapi.tiangolo.com/) + Docker | REST API served in a container |
| Model monitoring | [Evidently](https://www.evidentlyai.com/) | Data drift detection + HTML reports |
| CI/CD | GitHub Actions | Linting, testing, Docker build on every push |
| IaC / Containerization | Docker Compose | Runs MLflow + API together |
| Linter | [Ruff](https://docs.astral.sh/ruff/) | Fast Python linter + formatter |

---

## Project Structure

```
clv-prediction/
├── .github/workflows/ci.yml     # CI/CD pipeline (lint + test + docker build)
├── .pre-commit-config.yaml      # Pre-commit hooks (ruff)
├── Makefile                     # All commands in one place
├── pyproject.toml               # uv/pip deps + ruff + pytest config
├── docker-compose.yml           # MLflow + API services
│
├── src/
│   ├── data.py       # Download UCI dataset + build RFM features
│   ├── train.py      # XGBoost training with MLflow logging + registry
│   ├── predict.py    # Load model from registry and predict
│   └── monitor.py    # Evidently drift detection + alerting
│
├── pipeline/
│   └── flow.py       # Prefect flow (full orchestrated pipeline)
│
├── serve/
│   ├── app.py        # FastAPI prediction service
│   └── Dockerfile    # Container for the API
│
├── tests/
│   ├── test_data.py        # Unit tests - data/features
│   ├── test_predict.py     # Unit tests - prediction logic
│   └── test_integration.py # Integration test - full API call
│
├── monitoring/reports/     # Evidently HTML reports (gitignored)
└── data/                   # Raw + processed data (gitignored)
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- `pip install uv` (or run `make setup`)

### 1. Setup environment

```bash
git clone https://github.com/YOUR_USERNAME/clv-prediction.git
cd clv-prediction

# Install uv and all dependencies
make setup
```

This installs everything via `uv` and sets up pre-commit hooks.

### 2. Download data + train (all in one)

```bash
make pipeline
```

This runs the full Prefect flow:
1. Downloads UCI Online Retail dataset (~24MB xlsx)
2. Engineers RFM features and saves to `data/features.parquet`
3. Trains XGBoost, logs to MLflow, registers model
4. Generates Evidently monitoring report

### 3. Or run step by step

```bash
make download    # Download raw data
make prepare     # Build features
make train       # Train + register model
make monitor     # Generate drift report
```

### 4. Launch MLflow UI

```bash
make mlflow-ui
# Open http://localhost:5000
```

### 5. Serve predictions

```bash
make serve
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

#### Example prediction request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "recency": 30,
    "frequency": 8,
    "monetary": 650.0,
    "avg_order_value": 81.25,
    "num_products": 12
  }'
```

Response:
```json
{
  "clv_90d": 423.15,
  "customer_segment": "medium_value"
}
```

### 6. Run with Docker Compose

```bash
make docker-up
# MLflow UI: http://localhost:5000
# API:       http://localhost:8000
```

---

## Running Tests

```bash
make test          # All tests
make test-cov      # Tests with coverage report
make lint          # Ruff linter
make format        # Auto-format code
```

---

## Monitoring

After training, generate the Evidently drift report:

```bash
make monitor
# Report saved to monitoring/reports/drift_report.html
```

Open the HTML file in your browser to see:
- Data drift per feature (RFM components)
- Regression performance metrics
- Automatic alert if >50% of features show drift (triggers retraining recommendation)

---

## Evaluation Criteria Checklist

| Criterion | Implementation | Score |
|---|---|---|
| **Problem description** | CLV prediction clearly described above | 2/2 |
| **Cloud** | Docker Compose (containerized deployment) | 2/4 |
| **Experiment tracking** | MLflow tracks all runs (params, metrics, artifacts) | 2/4 |
| **Model registry** | MLflow Model Registry with versioning | +2 = 4/4 |
| **Workflow orchestration** | Prefect flow with tasks, retries, logging | 2/4 |
| **Model deployment** | FastAPI + Dockerfile (containerized) | 4/4 |
| **Model monitoring** | Evidently drift report + conditional alert | 4/4 |
| **Reproducibility** | `make setup` + pinned deps in pyproject.toml | 4/4 |
| **Unit tests** | `tests/test_data.py`, `tests/test_predict.py` | 1/1 |
| **Integration test** | `tests/test_integration.py` (full API call) | 1/1 |
| **Linter** | Ruff configured in pyproject.toml | 1/1 |
| **Makefile** | All commands available via `make` | 1/1 |
| **Pre-commit hooks** | `.pre-commit-config.yaml` with ruff | 1/1 |
| **CI/CD pipeline** | GitHub Actions: lint + test + docker build | 2/2 |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | MLflow backend URI |
| `MODEL_NAME` | `clv-xgboost` | Registered model name |
| `MODEL_STAGE` | `latest` | Model version to serve |
