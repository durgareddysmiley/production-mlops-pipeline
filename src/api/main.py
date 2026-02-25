from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.sklearn
import pandas as pd
from src.config import settings
import os

app = FastAPI(title="MLOps Production API")

class PredictionInput(BaseModel):
    mean_radius: float
    mean_texture: float
    mean_perimeter: float
    mean_area: float
    mean_smoothness: float
    mean_compactness: float
    mean_concavity: float
    mean_concave_points: float
    mean_symmetry: float
    mean_fractal_dimension: float
    radius_error: float
    texture_error: float
    perimeter_error: float
    area_error: float
    smoothness_error: float
    compactness_error: float
    concavity_error: float
    concave_points_error: float
    symmetry_error: float
    fractal_dimension_error: float
    worst_radius: float
    worst_texture: float
    worst_perimeter: float
    worst_area: float
    worst_smoothness: float
    worst_compactness: float
    worst_concavity: float
    worst_concave_points: float
    worst_symmetry: float
    worst_fractal_dimension: float

model = None

def load_model():
    global model
    try:
        model_uri = f"models:/{settings.MODEL_NAME}/Production"
        model = mlflow.sklearn.load_model(model_uri)
        print(f"Model {settings.MODEL_NAME} loaded from MLflow.")
    except Exception as e:
        print(f"Failed to load model from MLflow: {e}")
        model = None

@app.on_event("startup")
async def startup_event():
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    load_model()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: PredictionInput):
    if model is None:
        load_model()
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
    
    input_df = pd.DataFrame([data.dict().values()], columns=data.dict().keys())
    
    feature_names = [
        'mean radius', 'mean texture', 'mean perimeter', 'mean area',
        'mean smoothness', 'mean compactness', 'mean concavity',
        'mean concave points', 'mean symmetry', 'mean fractal dimension',
        'radius error', 'texture error', 'perimeter error', 'area error',
        'smoothness error', 'compactness error', 'concavity error',
        'concave points error', 'symmetry error', 'fractal_dimension_error',
        'worst radius', 'worst texture', 'worst perimeter', 'worst area',
        'worst smoothness', 'worst compactness', 'worst concavity',
        'worst concave points', 'worst symmetry', 'worst fractal dimension'
    ]
    mapping = {k: v for k, v in zip(data.dict().keys(), feature_names)}
    input_df.columns = [mapping[col] for col in input_df.columns]
    
    prediction = model.predict(input_df)
    return {"prediction": int(prediction[0])}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
