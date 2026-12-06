import pandas as pd
import numpy as np


def calculate_psi(expected, actual, buckets=10):
    def scale_range(input_data, min_val, max_val):
        input_data = np.clip(input_data, min_val, max_val)
        return (input_data - min_val) / (max_val - min_val)

    breakpoints = np.arange(0, buckets + 1) / buckets * 100
    breakpoints = np.percentile(expected, breakpoints)

    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)

    def sub_psi(e_perc, a_perc):
        if e_perc == 0:
            e_perc = 0.0001
        if a_perc == 0:
            a_perc = 0.0001
        return (e_perc - a_perc) * np.log(e_perc / a_perc)

    return np.sum([sub_psi(e, a) for e, a in zip(expected_percents, actual_percents)])


def main():
    print("Загрузка тренировочных данных")
    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    # Имитируем поступление новых данных (берем часть теста)
    new_data = test_df.sample(frac=0.2, random_state=42)

    print("Расчет PSI для ключевых признаков:")
    features = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"]

    for feature in features:
        psi_value = calculate_psi(train_df[feature], new_data[feature])
        status = "Критический дрифт!" if psi_value > 0.2 else "ОК"
        print(f"{feature}: PSI = {psi_value:.4f} ({status})")


if __name__ == "__main__":
    main()
