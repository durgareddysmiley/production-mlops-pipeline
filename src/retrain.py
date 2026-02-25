import os
import subprocess
from src.config import settings

def trigger_retraining():
    """
    Triggers retraining if drift is detected.
    """
    flag_file = "drift_detected.flag"
    
    if os.path.exists(flag_file):
        print("Retraining trigger detected. Starting training pipeline...")
        try:
            # Run the training script
            subprocess.run(["python", "-m", "src.train"], check=True)
            print("Retraining completed successfully.")
            
            # Clean up the flag
            # os.remove(flag_file)
        except subprocess.CalledProcessError as e:
            print(f"Retraining failed: {e}")
    else:
        print("No drift detected. Skipping retraining.")

if __name__ == "__main__":
    trigger_retraining()
