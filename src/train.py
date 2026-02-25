import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from src.config import settings
import os

def train():
    # Set experiment
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.EXPERIMENT_NAME)
    
    # Load data
    df = pd.read_csv(settings.DATA_PROCESSED_PATH)
    X = df.drop("target", axis=1)
    y = df["target"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Start MLflow run
    with mlflow.start_run() as run:
        params = {
            "n_estimators": 100,
            "max_depth": 5,
            "random_state": 42
        }
        mlflow.log_params(params)
        
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        f1 = f1_score(y_test, predictions)
        acc = accuracy_score(y_test, predictions)
        
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("accuracy", acc)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        print(f"Run ID: {run.info.run_id}, F1 Score: {f1}")
        return run.info.run_id

def register_production_model(run_id: str):
    client = MlflowClient(settings.MLFLOW_TRACKING_URI)
    model_name = settings.MODEL_NAME
    
    # Register model
    result = mlflow.register_model(
        f"runs:/{run_id}/model",
        model_name
    )
    
    # Transition to Production
    client.transition_model_version_stage(
        name=model_name,
        version=result.version,
        stage="Production"
    )
    print(f"Model {model_name} version {result.version} transitioned to Production.")

if __name__ == "__main__":
    # Simulate multiple runs as per requirement
    for i in range(3):
        print(f"Starting run {i+1}...")
        last_run_id = train()
    
    # Register the last one (best in this simple case) as production
    register_production_model(last_run_id)
