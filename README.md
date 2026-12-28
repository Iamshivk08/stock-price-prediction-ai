# Stock Price Prediction AI

A machine-learning stock closing-price prediction application built around the original project files and UI. The project includes a Streamlit dashboard, FastAPI prediction service, trained Random Forest model, historical CSV dataset, model-training/evaluation scripts, and an exploratory notebook.

## Architecture

- **Streamlit frontend:** `src/app.py` — original multi-page dark dashboard (Dashboard, Analytics, Batch Prediction, History, About).
- **FastAPI backend:** `backend/app.py` — health endpoints and `/predict/` REST endpoint.
- **ML inference:** `backend/services/predictor.py` — loads the saved Random Forest model from `backend/models/stock_price_model.pkl`.
- **Dataset:** `dataset/stock_data.csv`.
- **Training:** `src/model_training.py`.
- **Evaluation:** `src/model_evaluation.py`.
- **Notebook:** `notebooks/exploratory_analysis.ipynb`.

## Project structure

```text
stock-price-prediction-ai/
├── api/
│   └── index.py
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   ├── models/stock_price_model.pkl
│   ├── routes/prediction.py
│   ├── schemas/prediction_schema.py
│   └── services/predictor.py
├── dataset/
│   ├── stock_data.csv
│   └── README.md
├── models/
│   ├── stock_price_model.pkl
│   └── README.md
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── app.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── predict.py
│   ├── style.css
│   └── utils.py
├── requirements.txt
├── run_api.bat
├── run_dashboard.bat
└── vercel.json
```

## Windows setup

Use Python 3.12 (recommended for the pinned scikit-learn model compatibility). Open CMD in this project directory:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Start the application

Open **two CMD windows**, both in the project directory, and activate `.venv` in each.

**Terminal 1 — FastAPI:**

```bat
.venv\Scripts\activate
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

API docs: http://127.0.0.1:8000/docs  
Health check: http://127.0.0.1:8000/health

**Terminal 2 — Streamlit:**

```bat
.venv\Scripts\activate
python -m streamlit run src/app.py
```

Dashboard: http://localhost:8501

You can also use `run_api.bat` and `run_dashboard.bat` after installing dependencies.

## API example

`POST http://127.0.0.1:8000/predict/`

```json
{
  "open": 100.34,
  "high": 103.90,
  "low": 98.85,
  "volume": 2143892
}
```

Response:

```json
{
  "prediction": 101.23,
  "algorithm": "Random Forest Regressor"
}
```

The numeric response above is illustrative; the actual output comes from the included model.

## Retrain the model

The training script reads `dataset/stock_data.csv` and saves the model to `backend/models/stock_price_model.pkl`:

```bat
.venv\Scripts\activate
python src\model_training.py
```

The existing saved model is retained; retraining overwrites the backend model file.

## GitHub

Create an empty GitHub repository, then from this project directory run:

```bat
git init
git add .
git commit -m "Repair and document Stock Price Prediction AI"
git branch -M main
git remote add origin https://github.com/Iamshivk08/stock-price-prediction-ai.git
git push -u origin main
```

If `origin` already exists:

```bat
git remote set-url origin https://github.com/Iamshivk08/stock-price-prediction-ai.git
git push -u origin main
```

## Notes and limitations

- The API fix aligns the route import with the actual `predict_stock_price` function in the existing predictor service.
- The dashboard API base URL defaults to `http://127.0.0.1:8000`; it can be overridden with the `STOCK_API_URL` environment variable.
- The existing trained model uses four input features: Open, High, Low, and Volume. The app predicts Close from those supplied values.
- The training script now reads the supplied comma-separated CSV correctly.
- Stock prices are uncertain. Historical model performance does not guarantee future results. This project is for education and demonstration, not a trading recommendation or financial advice.
