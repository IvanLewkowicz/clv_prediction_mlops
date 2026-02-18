FROM python:3.11-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy project files
COPY pyproject.toml .
COPY src/ src/
COPY deployment/app.py app.py

# Install dependencies (no dev deps)
RUN uv pip install --system --no-cache .

# MLflow DB location (can be overridden by env var)
ENV MLFLOW_TRACKING_URI=sqlite:///mlflow.db

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
