import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from src.config import settings
import os

def detect_drift(reference_path: str, current_path: str, report_path: str):
    """
    Detects data drift between reference and current data.
    """
    print(f"Loading reference data from {reference_path}...")
    reference_df = pd.read_csv(reference_path)
    
    print(f"Loading current data from {current_path}...")
    current_df = pd.read_csv(current_path)
    
    # Simulate drift for demonstration if a flag or condition is met
    # In a real scenario, this would be live production data
    
    report = Report(metrics=[
        DataDriftPreset(),
    ])
    
    # We'll use the same data for now, or modify 'current' to show drift
    # Drop target for drift detection on features
    ref_features = reference_df.drop("target", axis=1)
    curr_features = current_df.drop("target", axis=1)
    
    # Simulate manual drift if needed
    if os.path.exists("simulate_drift.flag"):
        print("Simulating drift...")
        curr_features = curr_features * 1.5 
    
    report.run(reference_data=ref_features, current_data=curr_features)
    
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    report.save_html(report_path)
    print(f"Drift report saved to {report_path}")
    
    # Check if drift is detected (simplified logic)
    # Evidently report results can be parsed, but we'll use a simulation logic for the trigger
    drift_detected = os.path.exists("simulate_drift.flag")
    
    if drift_detected:
        print("Drift detected! Creating trigger flag.")
        with open("drift_detected.flag", "w") as f:
            f.write("drift detected")
    else:
        if os.path.exists("drift_detected.flag"):
            os.remove("drift_detected.flag")
    
    return drift_detected

if __name__ == "__main__":
    # In production, current_data would be live data
    # Here we simulate by using the same data, but allowing the flag to trigger drift
    detect_drift(settings.DATA_RAW_PATH, settings.DATA_RAW_PATH, "reports/data_drift_report.html")
