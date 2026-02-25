import pytest
import pandas as pd
import os
from src.data_processing import process_data, validate_data

def test_process_data(tmp_path):
    # Create dummy raw data
    raw_data = pd.DataFrame({"a": [1, 2], "target": [0, 1]})
    raw_path = tmp_path / "raw.csv"
    raw_data.to_csv(raw_path, index=False)
    
    processed_path = tmp_path / "processed.csv"
    
    df = process_data(str(raw_path), str(processed_path))
    
    assert os.path.exists(processed_path)
    assert len(df) == 2
    assert "target" in df.columns

def test_validate_data():
    df = pd.DataFrame({"target": [0, 1], "feature": [0.5, 0.6]})
    assert validate_data(df) is True
    
    df_invalid = pd.DataFrame({"feature": [0.5, 0.6]}) # Missing target
    assert validate_data(df_invalid) is False
