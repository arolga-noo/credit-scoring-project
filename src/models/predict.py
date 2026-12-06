import joblib
import pandas as pd

def load_model(model_path="models/model.pkl"):
    return joblib.load(model_path)

def predict(model, data: dict) -> dict:
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]
    return {
        "default_prediction": int(prediction),
        "default_probability": float(probability)
    }