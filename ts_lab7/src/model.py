import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam

from src.config import CONFIG



def build_lstm_model() -> tf.keras.Model:
    win = CONFIG["input_window"]
    horizon = CONFIG["forecast_horizon"]

    model = Sequential([
        LSTM(64, input_shape=(win, 1)),
        Dense(32, activation="relu"),
        Dense(horizon)
    ])

    model.compile(
        optimizer=Adam(learning_rate=CONFIG["lr"]),
        loss="mse",
        metrics=[
            tf.keras.metrics.MeanSquaredError(name="mse"),
            tf.keras.metrics.MeanAbsoluteError(name="mae")
        ]
    )
    return model
