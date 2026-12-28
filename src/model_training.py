import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)


# ============================================================
# PROJECT PATHS
# ============================================================

# src/
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# stock-price-prediction-ai/
PROJECT_DIR = os.path.dirname(BASE_DIR)

# dataset/stock_data.csv
DATA_PATH = os.path.join(
    PROJECT_DIR,
    "dataset",
    "stock_data.csv"
)

# backend/models/
MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "backend",
    "models"
)

# backend/models/stock_price_model.pkl
MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stock_price_model.pkl"
)

# Create model directory if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# CHECK DATASET
# ============================================================

print("=" * 60)
print("STOCK PRICE PREDICTION - MODEL TRAINING")
print("=" * 60)

print("\nDataset path:")
print(DATA_PATH)

if not os.path.exists(DATA_PATH):
    print("\n❌ Dataset not found!")
    print(f"Expected location:\n{DATA_PATH}")
    raise FileNotFoundError(DATA_PATH)

print("\n✅ Dataset found!")


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading dataset...")

# Your stock_data.csv is a normal CSV file
data = pd.read_csv(DATA_PATH)

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("Shape:", data.shape)

print("\nColumns:")
print(data.columns.tolist())

print("\nFirst 5 rows:")
print(data.head())


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

data.columns = data.columns.str.strip()


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]

missing_columns = [
    column
    for column in required_columns
    if column not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("\n✅ Required columns found.")


# ============================================================
# REMOVE DATE COLUMN
# ============================================================

if "Date" in data.columns:
    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    data = data.drop(
        "Date",
        axis=1
    )


# ============================================================
# CONVERT NUMERIC COLUMNS
# ============================================================

for column in data.columns:
    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )


# ============================================================
# HANDLE MISSING VALUES
# ============================================================

print("\nMissing values before cleaning:")
print(data.isnull().sum())

data = data.ffill()

# Remove remaining rows containing NaN
data = data.dropna()

print("\nMissing values after cleaning:")
print(data.isnull().sum())


# ============================================================
# FEATURES & TARGET
# ============================================================

X = data[
    [
        "Open",
        "High",
        "Low",
        "Volume"
    ]
]

y = data["Close"]


print("\n" + "=" * 60)
print("FEATURES & TARGET")
print("=" * 60)

print("Features:")
print(X.columns.tolist())

print("\nTarget:")
print("Close")


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n" + "=" * 60)
print("DATA SPLIT")
print("=" * 60)

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

print("\n" + "=" * 60)
print("TRAINING RANDOM FOREST")
print("=" * 60)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print("✅ Model training completed.")


# ============================================================
# PREDICTIONS
# ============================================================

predictions = model.predict(X_test)


# ============================================================
# EVALUATION
# ============================================================

mse = mean_squared_error(
    y_test,
    predictions
)

rmse = mse ** 0.5

mae = mean_absolute_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)


print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"R²   : {r2:.4f}")


# ============================================================
# SAVE MODEL
# ============================================================

print("\n" + "=" * 60)
print("SAVING MODEL")
print("=" * 60)

print("Model path:")
print(MODEL_PATH)

joblib.dump(
    model,
    MODEL_PATH
)

print("\n✅ Model saved successfully!")


# ============================================================
# VERIFY SAVED MODEL
# ============================================================

print("\nVerifying saved model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model was not created!"
    )

file_size = os.path.getsize(
    MODEL_PATH
)

print(f"Model file size: {file_size:,} bytes")

if file_size == 0:
    raise ValueError(
        "Model file is empty!"
    )

# Try loading the model
loaded_model = joblib.load(
    MODEL_PATH
)

print("✅ Model loaded successfully!")

print(
    "Model type:",
    type(loaded_model).__name__
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.to_string(index=False))


# ============================================================
# SAMPLE PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("SAMPLE PREDICTIONS")
print("=" * 60)

result = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

print(
    result.head(10).to_string(index=False)
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nModel:")
print(MODEL_PATH)

print(f"\nR² Score: {r2:.4f}")
print(f"RMSE    : {rmse:.4f}")
print(f"MAE     : {mae:.4f}")