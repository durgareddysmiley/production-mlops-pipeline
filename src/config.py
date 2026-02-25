from pydantic_settings import BaseSettings, SettingsConfigDict
import os

class Settings(BaseSettings):
    POSTGRES_USER: str = "mlflow_user"
    POSTGRES_PASSWORD: str = "mlflow_pass"
    POSTGRES_DB: str = "mlflow_db"
    MLFLOW_TRACKING_URI: str = "http://mlflow-server:5000"
    DATABASE_URL: str = "postgresql://mlflow_user:mlflow_pass@db:5432/mlflow_db"
    
    DATA_RAW_PATH: str = "data/raw/data.csv"
    DATA_PROCESSED_PATH: str = "data/processed/data.csv"
    
    MODEL_NAME: str = "production-model"
    EXPERIMENT_NAME: str = "breast-cancer-prediction"
    
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
