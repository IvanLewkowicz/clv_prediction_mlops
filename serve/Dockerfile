FROM python:3.11-slim

WORKDIR /app

# Install uv
RUN pip install uv

# Copy project files
COPY pyproject.toml .
COPY src/ ./src/

# Install dependencies via uv (no dev extras)
RUN uv pip install --system .

# Copy the service
COPY serve/app.py ./serve/app.py

ENV MLFLOW_TRACKING_URI=sqlite:///mlflow.db
ENV MODEL_NAME=clv-xgboost
ENV MODEL_STAGE=latest

EXPOSE 8000

CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
