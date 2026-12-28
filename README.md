# 📈 Stock Price Prediction AI

An AI-powered Stock Price Prediction application that uses Machine Learning to analyze historical stock market data and generate stock price predictions through an interactive dashboard.

## 🚀 Project Overview

Stock Price Prediction AI combines machine learning, data analysis, and interactive visualization to help users explore historical stock trends and forecast potential future prices.

The application provides a user-friendly Streamlit dashboard and a FastAPI backend for prediction services.

## ✨ Key Features

- 📊 Interactive stock market dashboard.
- 🤖 Machine Learning-based stock price prediction.
- 🌲 Random Forest Regression model.
- 📈 Historical stock data analysis.
- 📉 Data visualization and trend exploration.
- 🔌 FastAPI-based prediction API.
- 📚 API documentation through Swagger UI.
- 🖥️ Streamlit web interface.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Model | Random Forest Regressor |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| API Server | Uvicorn |

## 📂 Project Structure

```text
stock-price-prediction-ai/
│
├── backend/
│   ├── app.py
│   ├── routes/
│   ├── models/
│   │   └── stock_price_model.pkl
│   └── requirements.txt
│
├── src/
│   ├── app.py
│   └── model_training.py
│
├── dataset/
├── requirements.txt
├── .gitignore
├── run_api.bat
├── run_dashboard.bat
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Iamshivk08/stock-price-prediction-ai.git
cd stock-price-prediction-ai
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Start the FastAPI backend

```bash
python -m uvicorn backend.app:app --reload --port 8000
```

Backend URL:

http://127.0.0.1:8000

Swagger API Documentation:

http://127.0.0.1:8000/docs

### 6. Start the Streamlit dashboard

Open another terminal, activate the virtual environment, and run:

```bash
python -m streamlit run src/app.py
```

Dashboard URL:

http://localhost:8501

## 🧠 Machine Learning Model

The project uses a Random Forest Regressor to learn patterns from historical stock market data and generate predictions.

The existing trained model is stored as:

```text
backend/models/stock_price_model.pkl
```

The model is loaded by the backend for prediction requests.

## 🔗 API Documentation

FastAPI provides interactive API documentation through Swagger UI.

- API Base URL: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

## 📸 Application Preview

Add your actual dashboard screenshots here after uploading them to the repository.

```markdown
![Dashboard](screenshots/dashboard.png)
```

## 🎯 Project Objectives

- Explore historical stock market data.
- Apply machine learning to stock price forecasting.
- Visualize stock trends interactively.
- Build an integrated ML application with a web dashboard and API.

## 🔮 Future Improvements

- Real-time stock market data integration.
- Support for multiple stock symbols.
- Additional machine learning models.
- Model performance comparison.
- Improved prediction evaluation and reporting.
- Cloud deployment.

## 👨‍💻 Author

**Bala Siva**

- GitHub: [@Iamshivk08](https://github.com/Iamshivk08)

## 📄 Disclaimer

This project is developed for educational and research purposes. Stock market predictions are estimates and should not be considered financial advice or guaranteed investment recommendations.

---

⭐ If you find this project useful, consider giving it a star!
