import pandas as pd
import joblib


def load_data(file_path):
    return pd.read_csv(file_path)


def preprocess_data(data):
    data.fillna(method="ffill", inplace=True)
    data["Date"] = pd.to_datetime(data["Date"])
    data.set_index("Date", inplace=True)
    return data


def save_model(model, filename):
    joblib.dump(model, filename)


def load_model(filename):
    return joblib.load(filename)