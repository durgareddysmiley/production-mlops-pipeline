# MLOps Production Pipeline

This project implements an end-to-end MLOps pipeline for Breast Cancer classification.

## Features
- **DVC**: Data versioning for raw datasets.
- **MLflow**: Experiment tracking, model logging, and model registry.
- **FastAPI**: Containerized REST API for model serving.
- **Evidently AI**: Data drift detection and monitoring.
- **Automated Retraining**: Conditional retraining triggered by detected drift.
- **Docker Compose**: Orchestration of Postgres, MLflow, and the API.

## Project Structure
- `src/api/`: FastAPI application.
- `src/data_processing.py`: Data cleaning and validation.
- `src/train.py`: Model training and MLflow integration.
- `src/monitoring.py`: Drift detection.
- `src/retrain.py`: Retraining trigger logic.
- `data/`: Raw and processed data.
- `reports/`: Validation and drift reports.
- `tests/`: Unit tests.

## How to Run

1. **Environment Setup**:
   ```bash
   cp .env.example .env
   ```

2. **Docker Compose**:
   ```bash
   docker-compose up --build
   ```
   - MLflow UI: `http://localhost:5000`
   - API: `http://localhost:8000`

3. **Running Pipeline Manually**:
   - Process Data: `python -m src.data_processing`
   - Train Model: `python -m src.train`
   - Detect Drift: `python -m src.monitoring`
   - Retrain: `python -m src.retrain`

## Testing
Run tests with coverage:
```bash
pytest --cov=src tests/
```
