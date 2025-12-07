import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import CONFIG



def load_series() -> pd.DataFrame:
    df = pd.read_excel(CONFIG["data_path"], sheet_name=CONFIG["sheet_name"])
    df[CONFIG["date_col"]] = pd.to_datetime(df[CONFIG["date_col"]], dayfirst=True)
    df = df.sort_values(CONFIG["date_col"]).reset_index(drop=True)
    return df


def scale_series(values: np.ndarray) -> tuple[np.ndarray, MinMaxScaler]:
    values = values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)
    return scaled.squeeze(), scaler


def make_windows(series: np.ndarray):
    win = CONFIG["input_window"]
    horizon = CONFIG["forecast_horizon"]
    X, y = [], []
    for start in range(len(series) - win - horizon + 1):
        end = start + win
        X.append(series[start:end])
        y.append(series[end:end + horizon])
    X = np.array(X)[..., np.newaxis]
    y = np.array(y)
    return X, y


def train_val_test_split(X, y):
    test_size = CONFIG["test_size"]
    n = len(X)
    n_test = int(n * test_size)
    n_val = int((n - n_test) * 0.2)

    X_train = X[: n - n_test - n_val]
    y_train = y[: n - n_test - n_val]

    X_val = X[n - n_test - n_val: n - n_test]
    y_val = y[n - n_test - n_val: n - n_test]

    X_test = X[n - n_test:]
    y_test = y[n - n_test:]

    return X_train, y_train, X_val, y_val, X_test, y_test
