# flake8: noqa
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fastapi import FastAPI
from pydantic import BaseModel
from src.models.predict import load_model, predict as make_prediction

app = FastAPI(title="Credit Default Prediction API")

MODEL_PATH = "models/model.pkl"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Модель не найдена по пути {MODEL_PATH}. Сначала запусти обучение.")

model = load_model(MODEL_PATH)


class ClientData(BaseModel):
    LIMIT_BAL: float
    SEX: int
    EDUCATION: int
    MARRIAGE: int
    AGE: int
    PAY_0: int
    PAY_2: int
    PAY_3: int
    BILL_AMT1: float
    BILL_AMT2: float
    PAY_AMT1: float
    PAY_AMT2: float
    AGE_BIN: int
    AVG_PAY_AMT: float
    PAY_TO_BILL_RATIO: float


@app.post("/predict")
def predict_endpoint(data: ClientData):
    result = make_prediction(model, data.model_dump())
    return result


@app.get("/")
def read_root():
    return {"message": "API is alive!"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
