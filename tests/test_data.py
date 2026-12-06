import pytest
import pandas as pd
from src.data.validation import validate_data


@pytest.fixture
def valid_data():
    return pd.DataFrame(
        {
            "LIMIT_BAL": [50000.0],
            "SEX": [2],
            "EDUCATION": [2],
            "MARRIAGE": [1],
            "AGE": [30],
            "PAY_0": [0],
            "BILL_AMT1": [10000.0],
            "PAY_AMT1": [2000.0],
            "AGE_BIN": [2],
            "AVG_PAY_AMT": [2000.0],
            "PAY_TO_BILL_RATIO": [0.2],
            "default": [0],
        }
    )


def test_validation_passes(valid_data):
    assert validate_data(valid_data) is True


def test_validation_fails_on_anomaly(valid_data):
    bad_data = valid_data.copy()
    bad_data.loc[0, "AGE"] = 150

    with pytest.raises(ValueError):
        validate_data(bad_data)


def test_validation_fails_on_null(valid_data):
    bad_data = valid_data.copy()
    bad_data.loc[0, "LIMIT_BAL"] = None

    with pytest.raises(ValueError):
        validate_data(bad_data)
