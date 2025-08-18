# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
from typing import List

# Load model and metadata
model = joblib.load("iris_model.pkl")
feature_names = joblib.load("feature_names.pkl")
target_names = joblib.load("target_names.pkl")

app = FastAPI(title="Iris Classification API", 
              description="API for classifying iris flowers")

# Define input schema
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class PredictionOutput(BaseModel):
    species: str
    species_id: int
    confidence: float
    features_used: List[str]

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "Iris Classification API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: IrisFeatures):
    try:
        # Convert input to numpy array
        features = np.array([
            [input_data.sepal_length, 
             input_data.sepal_width, 
             input_data.petal_length, 
             input_data.petal_width]
        ])
        
        # Make prediction
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = probabilities.max()
        
        return PredictionOutput(
            species=target_names[prediction],
            species_id=int(prediction),
            confidence=float(confidence),
            features_used=feature_names.tolist()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "problem_type": "classification",
        "features": feature_names.tolist(),
        "classes": target_names.tolist()
    }