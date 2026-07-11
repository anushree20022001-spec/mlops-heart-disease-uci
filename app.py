from fastapi import FastAPI, Request
from pydantic import BaseModel
import numpy as np
import joblib
import logging
from prometheus_fastapi_instrumentator import Instrumentator

# Configure API Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MLOps_API")

app = FastAPI(title="Heart Disease Risk Prediction API", version="1.0.0")

# Task 8: Prometheus Monitoring Instrumentation
Instrumentator().instrument(app).expose(app)

model = joblib.load("src/best_model.pkl")
scaler = joblib.load("src/scaler.pkl")

class PatientData(BaseModel):
    features: list[float]

@app.get("/")
def home():
    return {"status": "online", "message": "Heart Disease Model API is active"}

@app.post("/predict")
def predict(data: PatientData, request: Request):
    logger.info(f"Incoming Request from {request.client.host}")
    
    input_arr = np.array(data.features).reshape(1, -1)
    scaled_input = scaler.transform(input_arr)
    
    pred = int(model.predict(scaled_input)[0])
    prob = float(np.max(model.predict_proba(scaled_input)))
    
    result = {
        "prediction": pred,
        "confidence": round(prob, 4),
        "risk_status": "High Risk" if pred == 1 else "Low Risk"
    }
    logger.info(f"Prediction Result: {result}")
    return result
