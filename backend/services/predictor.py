from pathlib import Path
import joblib
import pandas as pd


# Get backend directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Model:
# backend/models/stock_price_model.pkl
MODEL_PATH = BASE_DIR / "models" / "stock_price_model.pkl"

print("MODEL PATH:", MODEL_PATH)
print("MODEL EXISTS:", MODEL_PATH.exists())

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found at: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


def predict_stock_price(
    open_price: float,
    high: float,
    low: float,
    volume: float
):
    data = pd.DataFrame({
        "Open": [open_price],
        "High": [high],
        "Low": [low],
        "Volume": [volume]
    })

    prediction = model.predict(data)

    return float(prediction[0])