import pytest
import numpy as np
import os
import joblib

def test_artifacts_exist():
    """Verify that model and scaler artifacts are saved."""
    assert os.path.exists("src/best_model.pkl")
    assert os.path.exists("src/scaler.pkl")

def test_model_inference():
    """Verify that the model outputs expected probability format."""
    model = joblib.load("src/best_model.pkl")
    scaler = joblib.load("src/scaler.pkl")
    
    # Dummy patient feature vector (13 features)
    dummy_input = np.array([[55, 1, 2, 130, 250, 0, 1, 145, 0, 1.5, 1, 0, 2]])
    scaled_input = scaler.transform(dummy_input)
    
    pred = model.predict(scaled_input)
    prob = model.predict_proba(scaled_input)
    
    assert pred[0] in [0, 1]
    assert 0.0 <= prob[0][1] <= 1.0

# Run pytest inside Colab
!pytest tests/
