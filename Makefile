.PHONY: setup install download prepare train serve pipeline test lint format clean mlflow-ui help

PYTHON = python
UV = uv

help:
	@echo "CLV Prediction - Available Commands"
	@echo "===================================="
	@echo "  make setup      - Install uv and project dependencies"
	@echo "  make install    - Install dependencies only"
	@echo "  make download   - Download raw dataset from UCI"
	@echo "  make prepare    - Build features from raw data"
	@echo "  make train      - Train model and log to MLflow"
	@echo "  make pipeline   - Run full Prefect pipeline"
	@echo "  make serve      - Start FastAPI prediction server"
	@echo "  make mlflow-ui  - Open MLflow tracking UI"
	@echo "  make monitor    - Generate Evidently monitoring report"
	@echo "  make test       - Run all tests"
	@echo "  make lint       - Run ruff linter"
	@echo "  make format     - Auto-format code with ruff"
	@echo "  make docker-up  - Start all services via docker-compose"
	@echo "  make clean      - Remove generated artifacts"

setup:
	pip install uv
	$(UV) pip install --system -e ".[dev]"
	pre-commit install
	@echo "Setup complete!"

install:
	$(UV) pip install --system -e ".[dev]"

download:
	$(PYTHON) -m src.data

prepare:
	$(PYTHON) -c "from src.data import prepare_dataset; prepare_dataset()"

train:
	$(PYTHON) -m src.train

pipeline:
	$(PYTHON) pipeline/flow.py

serve:
	uvicorn serve.app:app --reload --host 0.0.0.0 --port 8000

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000

monitor:
	$(PYTHON) -m src.monitor

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=src --cov=serve --cov-report=term-missing

lint:
	ruff check src/ serve/ pipeline/ tests/

format:
	ruff format src/ serve/ pipeline/ tests/
	ruff check --fix src/ serve/ pipeline/ tests/

docker-up:
	docker-compose up --build

docker-down:
	docker-compose down

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	rm -rf .ruff_cache .pytest_cache htmlcov .coverage
	rm -rf monitoring/reports/*.html
