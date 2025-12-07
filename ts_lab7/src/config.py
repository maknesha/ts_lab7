from pathlib import Path

CONFIG = {
    "data_path": Path("data/Oschadbank_3curr.xlsx"),
    "sheet_name": "Лист1",
    "date_col": "Дата",
    "value_col": "USD",
    "test_size": 0.2,
    "input_window": 30,
    "forecast_horizon": 7,
    "batch_size": 32,
    "epochs": 80,
    "lr": 1e-3,
    "patience": 7,
    "random_seed": 42,
}
