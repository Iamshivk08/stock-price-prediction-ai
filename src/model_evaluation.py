import numpy as np

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from sklearn.model_selection import train_test_split

from utils import load_data, preprocess_data, load_model


DATA_PATH = "../data/stock_data.csv"


def main():

    data = load_data(DATA_PATH)
    data = preprocess_data(data)

    X = data[["Open", "High", "Low", "Volume"]]
    y = data["Close"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = load_model("../models/stock_price_model.pkl")

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("=" * 45)
    print("Stock Price Prediction Evaluation")
    print("=" * 45)
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"R²   : {r2:.4f}")