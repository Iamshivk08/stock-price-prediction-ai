
# 📈 Stock Price Prediction AI

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green?style=for-the-badge" alt="Machine Learning"/>
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Status-Active-success?style=for-the-badge" alt="Status"/>
</p>

<p align="center">
  <b>An AI-powered stock market prediction and analysis application built using Python, Machine Learning, FastAPI, and Streamlit.</b>
</p>

<p align="center">
  <a href="https://github.com/Iamshivk08">
    <img src="https://img.shields.io/badge/GitHub-Iamshivk08-181717?style=flat&logo=github" alt="GitHub"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=flat&logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/ML-Random%20Forest-orange?style=flat" alt="ML"/>
</p>

---

## 🚀 Project Overview

Stock Price Prediction AI is a machine learning-based application designed to analyze historical stock market data and predict stock prices using a trained Random Forest Regression model.

The application combines an interactive Streamlit dashboard with a FastAPI backend to provide a convenient interface for exploring stock market trends and generating predictions.

## ✨ Key Features

- 🤖 Machine Learning-based stock price prediction.
- 🌲 Random Forest Regression model.
- 📊 Interactive stock market dashboard.
- 📈 Historical stock data analysis.
- 📉 Stock trend visualization.
- ⚡ FastAPI backend integration.
- 🔗 REST API-based prediction services.
- 📚 Interactive Swagger API documentation.
- 📦 Pre-trained ML model integration.
- 🖥️ User-friendly Streamlit interface.

---

## 🛠️ Tech Stack

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge" alt="Seaborn"/>
  <img src="https://img.shields.io/badge/Joblib-3776AB?style=for-the-badge" alt="Joblib"/>
  <img src="https://img.shields.io/badge/YFinance-008080?style=for-the-badge" alt="YFinance"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white" alt="Git"/>
  <img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/>
</p>

### 🧠 Machine Learning Model

- Random Forest Regressor
- Scikit-learn
- Joblib – Model Serialization

### 📦 Python Libraries

`Pandas` · `NumPy` · `Scikit-learn` · `Plotly` · `Matplotlib` · `Seaborn` · `YFinance` · `Statsmodels` · `Joblib` · `Requests`

---

## 🏗️ Project Architecture

```text
                 STOCK PRICE PREDICTION AI
                           |
             +-------------+-------------+
             |                           |
       Streamlit UI                 FastAPI Backend
             |                           |
       User Interface             Prediction API
             |                           |
             +-------------+-------------+
                           |
                  Trained ML Model
                           |
                 Random Forest Model
                           |
                 Prediction Results
                           |
                 Dashboard Display
```

---

## 📂 Project Structure

```text
stock-price-prediction-ai/
│
├── backend/
│   ├── app.py
│   ├── routes/
│   │   └── prediction.py
│   ├── models/
│   │   └── stock_price_model.pkl
│   └── requirements.txt
│
├── src/
│   ├── app.py
│   └── model_training.py
│
├── dataset/
│
├── requirements.txt
├── .gitignore
├── run_api.bat
├── run_dashboard.bat
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/Iamshivk08/stock-price-prediction-ai.git
cd stock-price-prediction-ai
```

### 2️⃣ Create a Virtual Environment

```bash
python -m venv .venv
```

### 3️⃣ Activate Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4️⃣ Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5️⃣ Start the FastAPI Backend

```bash
python -m uvicorn backend.app:app --reload --port 8000
```

Backend URL: `http://127.0.0.1:8000`

Swagger API Documentation: `http://127.0.0.1:8000/docs`

### 6️⃣ Start the Streamlit Dashboard

Open another PowerShell terminal, navigate to the project directory, and activate the virtual environment.

```bash
python -m streamlit run src/app.py
```

Dashboard URL: `http://localhost:8501`

---

## 🧠 Machine Learning Workflow

1. Collect historical stock market data.
2. Load and preprocess the dataset.
3. Prepare the features for model training.
4. Train or load the Random Forest Regression model.
5. Generate predictions using the trained model.
6. Process prediction requests through FastAPI.
7. Display results through the Streamlit dashboard.

---

## 🔌 API Documentation

| Component | URL |
|---|---|
| Backend | `http://127.0.0.1:8000` |
| Swagger UI | `http://127.0.0.1:8000/docs` |
| Streamlit Dashboard | `http://localhost:8501` |

Use Swagger UI to explore and test the available API endpoints.

---

## 📸 Application Screenshots

Add actual application screenshots inside a `screenshots` folder.

```markdown
![Stock Prediction Dashboard](screenshots/dashboard.png)
```

---

## 🎯 Project Objectives

- Apply machine learning to stock price forecasting.
- Analyze historical financial data.
- Build an interactive stock analysis dashboard.
- Integrate a trained ML model with a REST API.
- Demonstrate practical machine learning application development.

---

## 🔮 Future Enhancements

- Real-time stock market data integration.
- Support for multiple stock symbols.
- Additional machine learning algorithms.
- Model performance comparison.
- Improved prediction evaluation.
- Cloud deployment and production API integration.

---

## 👨‍💻 Author

### Bala Siva

🎓 B.Tech Student | AI & Machine Learning Enthusiast | Software Developer

<p align="center">
  <a href="https://github.com/Iamshivk08">
    <img src="https://img.shields.io/badge/GitHub-Iamshivk08-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Profile"/>
  </a>
</p>

---

## ⚠️ Disclaimer

This project is developed for educational and research purposes. Stock market predictions are estimates and are not guaranteed to reflect actual market performance. This application should not be used as the sole basis for financial or investment decisions.

<p align="center">
  ⭐ If you find this project interesting, consider giving it a star!
</p>

<p align="center">
  <b>Built with Python, Machine Learning and AI.</b>
</p>
