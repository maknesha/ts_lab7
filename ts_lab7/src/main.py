from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error

from src.config import CONFIG
from src.data_prep import load_series, scale_series, make_windows, train_val_test_split
from src.model import build_lstm_model


def ensure_dirs():
    Path("output/plots").mkdir(parents=True, exist_ok=True)
    Path("output/tables").mkdir(parents=True, exist_ok=True)


def plot_series(dates, values, fname):
    plt.figure(figsize=(10, 4))
    plt.plot(dates, values)
    plt.xlabel("Дата")
    plt.ylabel("Значення ряду")
    plt.title("Початковий часовий ряд")
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()


def plot_forecast(true_vals, pred_vals, fname):
    x = np.arange(len(true_vals))
    plt.figure(figsize=(10, 4))
    plt.plot(x, true_vals, label="Реальні значення")
    plt.plot(x, pred_vals, label="Прогноз LSTM")
    plt.legend()
    plt.xlabel("Індекс точки")
    plt.ylabel("Значення")
    plt.title("Прогноз часовго ряду на тестовій вибірці")
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()


def main():
    ensure_dirs()
    tf.random.set_seed(CONFIG["random_seed"])

    df = load_series()
    dates = df[CONFIG["date_col"]].values
    values = df[CONFIG["value_col"]].values.astype(float)

    plot_series(dates, values, "output/plots/raw_series.png")

    scaled, scaler = scale_series(values)
    X, y = make_windows(scaled)
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X, y)

    model = build_lstm_model()
    cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=CONFIG["patience"],
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG["epochs"],
        batch_size=CONFIG["batch_size"],
        callbacks=[cb],
        verbose=1
    )

    y_pred_scaled = model.predict(X_test)
    y_test_flat = y_test.reshape(-1, 1)
    y_pred_flat = y_pred_scaled.reshape(-1, 1)

    y_test_inv = scaler.inverse_transform(y_test_flat).squeeze()
    y_pred_inv = scaler.inverse_transform(y_pred_flat).squeeze()

    rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
    mae = mean_absolute_error(y_test_inv, y_pred_inv)

    metrics_df = pd.DataFrame({
        "metric": ["RMSE", "MAE"],
        "value": [rmse, mae]
    })
    metrics_df.to_csv("output/tables/lstm_metrics.csv", index=False)

    plot_forecast(
        y_test_inv,
        y_pred_inv,
        "output/plots/test_forecast.png"
    )

    last_segment = scaled[-CONFIG["input_window"]:]
    future_scaled = []
    current_input = last_segment.copy()

    for _ in range(CONFIG["forecast_horizon"]):
        pred = model.predict(current_input.reshape(1, -1, 1), verbose=0)[0]
        next_val = pred[0]
        future_scaled.append(next_val)
        current_input = np.concatenate([current_input[1:], [next_val]])

    future_scaled = np.array(future_scaled).reshape(-1, 1)
    future_inv = scaler.inverse_transform(future_scaled).squeeze()

    future_df = pd.DataFrame({
        "step_ahead": np.arange(1, CONFIG["forecast_horizon"] + 1),
        "forecast": future_inv
    })
    future_df.to_csv("output/tables/future_forecast.csv", index=False)


if __name__ == "__main__":
    main()
