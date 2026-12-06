import joblib
import os
import pandas as pd


def test_model_exists():
    assert os.path.exists("models/model.pkl"), "Файл модели не найден!"


def test_model_prediction():
    model = joblib.load("models/model.pkl")

    test_data = pd.DataFrame(
        {
            "LIMIT_BAL": [50000.0],
            "SEX": [2],
            "EDUCATION": [2],
            "MARRIAGE": [1],
            "AGE": [30],
            "PAY_0": [0],
            "PAY_2": [0],
            "PAY_3": [0],
            "BILL_AMT1": [10000.0],
            "BILL_AMT2": [10000.0],
            "PAY_AMT1": [2000.0],
            "PAY_AMT2": [2000.0],
            "AGE_BIN": [2],
            "AVG_PAY_AMT": [2000.0],
            "PAY_TO_BILL_RATIO": [0.2],
        }
    )

    prediction = model.predict(test_data)
    probability = model.predict_proba(test_data)

    assert len(prediction) == 1
    assert 0 <= probability[0][1] <= 1
