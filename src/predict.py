import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "stock_price_model.pkl")

model = joblib.load(MODEL_PATH)

print("Enter Stock Details")

open_price = float(input("Open Price : "))
high_price = float(input("High Price : "))
low_price = float(input("Low Price : "))
volume = int(input("Volume : "))

sample = pd.DataFrame({
    "Open": [open_price],
    "High": [high_price],
    "Low": [low_price],
    "Volume": [volume]
})

prediction = model.predict(sample)

print("\nPredicted Closing Price:", round(prediction[0], 2))