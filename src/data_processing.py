import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import settings
import os
import json

def process_data(raw_path: str, processed_path: str):
    """
    Cleans and processes raw data.
    """
    print(f"Loading data from {raw_path}...")
    df = pd.read_csv(raw_path)
    
    # Basic cleaning / feature engineering (Breast Cancer is already clean, but we'll show the flow)
    # df = df.dropna()
    
    print(f"Saving processed data to {processed_path}...")
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)
    return df

def validate_data(df: pd.DataFrame):
    """
    Simulates data validation with Great Expectations (simplified for this task).
    In a real scenario, you'd use the GE library extensively.
    """
    print("Validating data...")
    # Simulation: Check if target exists and no nulls
    success = "target" in df.columns and not df.isnull().values.any()
    
    results = {
        "success": success,
        "statistics": {
            "row_count": len(df),
            "column_count": len(df.columns)
        }
    }
    
    validation_path = "great_expectations/uncommitted/validations/data_suite/results.json"
    os.makedirs(os.path.dirname(validation_path), exist_ok=True)
    with open(validation_path, "w") as f:
        json.dump(results, f)
    
    return success

if __name__ == "__main__":
    df = process_data(settings.DATA_RAW_PATH, settings.DATA_PROCESSED_PATH)
    validate_data(df)
