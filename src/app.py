import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import os
import requests
import joblib
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Stock Price Prediction AI",
    page_icon="📈",
    layout="wide"
)


# ==========================================================
# MODERN ANIMATED DASHBOARD STYLING
# ==========================================================

st.markdown("""
<style>

@keyframes pageFade {
    from {
        opacity: 0;
        transform: translateY(14px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes floatGlow {
    0%, 100% {
        transform: translateY(0px);
    }
    50% {
        transform: translateY(-8px);
    }
}

@keyframes pulseGlow {
    0%, 100% {
        box-shadow: 0 0 0 rgba(79,157,255,0);
    }
    50% {
        box-shadow: 0 0 28px rgba(79,157,255,.20);
    }
}

@keyframes gradientMove {
    0% {
        background-position: 0% 50%;
    }
    50% {
        background-position: 100% 50%;
    }
    100% {
        background-position: 0% 50%;
    }
}

@keyframes shimmer {
    0% {
        transform: translateX(-120%);
    }
    100% {
        transform: translateX(120%);
    }
}

.stApp {
    background:
        radial-gradient(circle at 85% 5%, rgba(79,157,255,.18), transparent 28%),
        radial-gradient(circle at 10% 20%, rgba(124,92,255,.14), transparent 25%),
        radial-gradient(circle at 70% 80%, rgba(0,212,255,.08), transparent 25%),
        #080f1d;
    background-size: 140% 140%;
    animation: gradientMove 18s ease infinite;
}

.main .block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
    animation: pageFade .7s ease-out;
}

section[data-testid="stSidebar"] {
    background:
        linear-gradient(180deg, #080f1d 0%, #101a31 55%, #0b1325 100%);
    border-right: 1px solid rgba(255,255,255,.08);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}

/* Animated title */
h1 {
    font-size: 3rem !important;
    font-weight: 850 !important;
    letter-spacing: -1.8px;
    background:
        linear-gradient(
            90deg,
            #ffffff,
            #78b7ff,
            #9d8cff,
            #ffffff
        );
    background-size: 300% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradientMove 7s ease infinite;
}

/* Section headings */
h2, h3 {
    font-weight: 750 !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    position: relative;
    overflow: hidden;
    background:
        linear-gradient(
            145deg,
            rgba(255,255,255,.095),
            rgba(255,255,255,.035)
        );
    border: 1px solid rgba(255,255,255,.10);
    border-radius: 20px;
    padding: 18px 20px;
    min-height: 118px;
    box-shadow:
        0 15px 40px rgba(0,0,0,.22),
        inset 0 1px 0 rgba(255,255,255,.05);
    transition:
        transform .25s ease,
        border-color .25s ease,
        box-shadow .25s ease;
    animation: pageFade .7s ease both;
}

div[data-testid="stMetric"]::after {
    content: "";
    position: absolute;
    top: 0;
    left: -120%;
    width: 70%;
    height: 100%;
    background: linear-gradient(
        90deg,
        transparent,
        rgba(255,255,255,.07),
        transparent
    );
    transform: skewX(-18deg);
    pointer-events: none;
}

div[data-testid="stMetric"]:hover::after {
    animation: shimmer .8s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-7px) scale(1.015);
    border-color: rgba(79,157,255,.48);
    box-shadow:
        0 20px 48px rgba(0,0,0,.28),
        0 0 25px rgba(79,157,255,.10);
}

div[data-testid="stMetricLabel"] {
    font-size: .9rem;
    font-weight: 600;
    color: #9eacc3;
}

div[data-testid="stMetricValue"] {
    font-size: 1.7rem;
    font-weight: 800;
    color: #f4f7fb;
}

/* Input cards */
div[data-testid="stNumberInput"] {
    background: rgba(255,255,255,.035);
    border: 1px solid rgba(255,255,255,.08);
    border-radius: 16px;
    padding: 12px 14px 6px 14px;
    transition: all .25s ease;
}

div[data-testid="stNumberInput"]:focus-within {
    transform: translateY(-3px);
    border-color: rgba(79,157,255,.65);
    box-shadow: 0 0 24px rgba(79,157,255,.12);
}

div[data-testid="stNumberInput"] input {
    font-size: 1.05rem;
    font-weight: 650;
}

/* Main prediction button */
div.stButton > button {
    position: relative;
    overflow: hidden;
    width: 100%;
    min-height: 56px;
    border-radius: 15px;
    border: 1px solid rgba(120,183,255,.35);
    background:
        linear-gradient(
            120deg,
            #2878ff,
            #6c5ce7,
            #2878ff
        );
    background-size: 220% auto;
    color: white;
    font-size: 1.08rem;
    font-weight: 800;
    box-shadow:
        0 12px 30px rgba(40,120,255,.25),
        0 0 0 rgba(79,157,255,0);
    animation: pulseGlow 3s ease-in-out infinite;
    transition: all .25s ease;
}

div.stButton > button:hover {
    transform: translateY(-4px) scale(1.01);
    background-position: 100% center;
    box-shadow:
        0 18px 42px rgba(40,120,255,.38),
        0 0 28px rgba(79,157,255,.18);
}

div.stButton > button:active {
    transform: translateY(0) scale(.99);
}

/* Download button */
div[data-testid="stDownloadButton"] button {
    border-radius: 12px;
    font-weight: 700;
    transition: all .2s ease;
}

div[data-testid="stDownloadButton"] button:hover {
    transform: translateY(-2px);
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 14px;
    animation: pageFade .4s ease-out;
}

/* Dataframe */
div[data-testid="stDataFrame"] {
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,.08);
    animation: pageFade .6s ease-out;
}

/* Charts */
div[data-testid="stPlotlyChart"] {
    border-radius: 18px;
    overflow: hidden;
    animation: pageFade .7s ease-out;
    transition: transform .25s ease, box-shadow .25s ease;
}

div[data-testid="stPlotlyChart"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 15px 40px rgba(0,0,0,.18);
}

/* Sidebar success/info cards */
section[data-testid="stSidebar"] div[data-testid="stAlert"] {
    transition: transform .2s ease;
}

section[data-testid="stSidebar"] div[data-testid="stAlert"]:hover {
    transform: translateX(4px);
}

/* Dividers */
hr {
    border-color: rgba(255,255,255,.08) !important;
}

/* Footer */
.stCaption {
    opacity: .75;
}

/* Mobile */
@media (max-width: 900px) {
    h1 {
        font-size: 2.2rem !important;
    }

    .main .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# LOAD CSS
# ==========================================================

css_file = os.path.join(
    os.path.dirname(__file__),
    "style.css"
)

if os.path.exists(css_file):
    with open(css_file, encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )


# ==========================================================
# FASTAPI CONFIGURATION
# ==========================================================

API_URL = os.getenv("STOCK_API_URL", "http://127.0.0.1:8000").rstrip("/")


# ==========================================================
# SESSION STATE
# ==========================================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    # ------------------------------------------------------
    # LOGO
    # ------------------------------------------------------

    st.markdown("## 📈 Stock Price AI")
    st.caption("Intelligent Market Analytics")

    st.markdown("---")


    # ------------------------------------------------------
    # MENU
    # ------------------------------------------------------

    selected = option_menu(
        menu_title=None,

        options=[
            "Dashboard",
            "Analytics",
            "Batch Prediction",
            "History",
            "About"
        ],

        icons=[
            "house-fill",
            "graph-up-arrow",
            "cloud-upload-fill",
            "clock-history",
            "person-fill"
        ],

        default_index=0
    )

    st.markdown("---")


    # ------------------------------------------------------
    # MODEL INFORMATION
    # ------------------------------------------------------

    st.markdown("### 🤖 AI Model")

    st.success("Random Forest Regressor")

    st.markdown("### 🎯 Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("R²", "99.65%")

    with col2:
        st.metric("RMSE", "1.286")

    st.metric("MAE", "1.071")

    st.markdown("---")


    # ------------------------------------------------------
    # DATASET
    # ------------------------------------------------------

    st.markdown("### 📊 Dataset")

    st.info("📁 1072 Historical Records")

    st.markdown("#### Features")

    st.markdown(
        """
        - Open
        - High
        - Low
        - Volume
        """
    )

    st.markdown("---")


    # ------------------------------------------------------
    # SYSTEM STATUS
    # ------------------------------------------------------

    st.markdown("### ⚙️ System Status")

    # Check FastAPI backend

    try:

        health_response = requests.get(
            f"{API_URL}/",
            timeout=2
        )

        if health_response.status_code == 200:
            st.success("🟢 API Online")
        else:
            st.warning("🟡 API Running")

    except requests.exceptions.RequestException:

        st.error("🔴 API Offline")

    st.info("Version 2.0")

    st.markdown("---")


    # ------------------------------------------------------
    # DEVELOPER
    # ------------------------------------------------------

    st.markdown("### 👨‍💻 Developer")

    st.markdown(
        """
        **Bala Siva Katam**

        Java Full Stack Developer

        Machine Learning Enthusiast
        """
    )

    st.caption("© 2026 All Rights Reserved")


# ==========================================================
# PROFESSIONAL MULTI-PAGE DASHBOARD
# ==========================================================

def call_prediction_api(open_price, high_price, low_price, volume):
    payload={"open":float(open_price),"high":float(high_price),"low":float(low_price),"volume":float(volume)}
    response=requests.post(f"{API_URL}/predict/",json=payload,timeout=10)
    if response.status_code != 200:
        raise RuntimeError(f"API returned status {response.status_code}: {response.text}")
    result=response.json()
    return float(result["prediction"]),result.get("algorithm","Random Forest Regressor")

def save_prediction(o,h,l,v,p):
    st.session_state.history.append({"Open":round(float(o),4),"High":round(float(h),4),"Low":round(float(l),4),"Volume":int(v),"Prediction":round(float(p),2)})

def get_history():
    return pd.DataFrame(st.session_state.history) if st.session_state.history else pd.DataFrame(columns=["Open","High","Low","Volume","Prediction"])

st.title("📈 Stock Price Prediction AI")
st.subheader("AI-powered closing price prediction dashboard")
st.caption("Real-time predictions powered by Random Forest Regressor • FastAPI • Streamlit")
st.markdown("🟢 **LIVE PREDICTION ENGINE**  ·  FastAPI connected  ·  Random Forest ready")

st.divider()

# ==========================================================
# REAL MODEL ANALYTICS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

# Your project uses "dataset", not "data".
DATA_PATH_CANDIDATES = [
    os.path.join(PROJECT_DIR, "dataset", "stock_data.csv"),
    os.path.join(PROJECT_DIR, "dataset", "stock_data_normalized.csv"),
    os.path.join(PROJECT_DIR, "data", "stock_data.csv"),
    os.path.join(PROJECT_DIR, "data", "stock_data_normalized.csv"),
    os.path.join(BASE_DIR, "dataset", "stock_data.csv"),
]

MODEL_PATH_CANDIDATES = [
    os.path.join(
        PROJECT_DIR,
        "backend",
        "models",
        "stock_price_model.pkl"
    ),
    os.path.join(
        PROJECT_DIR,
        "models",
        "stock_price_model.pkl"
    ),
]


def find_existing_path(candidates):
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


@st.cache_data(show_spinner=False)
def load_real_analytics():

    data_path = find_existing_path(DATA_PATH_CANDIDATES)

    if data_path is None:
        raise FileNotFoundError(
            "Dataset not found.\n\n"
            "Put stock_data.csv inside:\n"
            f"{os.path.join(PROJECT_DIR, 'dataset')}"
        )

    model_path = find_existing_path(MODEL_PATH_CANDIDATES)

    if model_path is None:
        raise FileNotFoundError(
            "Model not found.\n\n"
            "Expected:\n"
            f"{os.path.join(PROJECT_DIR, 'backend', 'models', 'stock_price_model.pkl')}"
        )

    # Automatically supports comma-separated and tab-separated CSV files.
    data = pd.read_csv(
        data_path,
        sep=None,
        engine="python"
    )

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    missing = [
        column
        for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    # Convert model columns to numeric.
    for column in required:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=required
    ).copy()

    # Preserve Date when available.
    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(
            data["Date"],
            errors="coerce"
        )

    X = data[
        ["Open", "High", "Low", "Volume"]
    ]

    y = data["Close"]

    # EXACTLY the same split as evaluate.py.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = joblib.load(model_path)

    predictions = model.predict(X_test)

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    # Build a real test-set analytics dataframe.
    prediction_df = X_test.copy()

    prediction_df["Actual"] = y_test.to_numpy()

    prediction_df["Predicted"] = predictions

    prediction_df["Error"] = (
        prediction_df["Actual"]
        - prediction_df["Predicted"]
    )

    prediction_df["Absolute_Error"] = (
        prediction_df["Error"].abs()
    )

    prediction_df["Percentage_Error"] = np.where(
        prediction_df["Actual"] != 0,
        (
            prediction_df["Absolute_Error"]
            / prediction_df["Actual"].abs()
        ) * 100,
        0
    )

    prediction_df["Sample"] = np.arange(
        1,
        len(prediction_df) + 1
    )

    # Add original dates when available.
    if "Date" in data.columns:
        date_lookup = data.loc[
            X_test.index,
            "Date"
        ]

        prediction_df["Date"] = (
            date_lookup.to_numpy()
        )

    # Real Random Forest feature importance.
    if hasattr(model, "feature_importances_"):

        feature_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": model.feature_importances_
        })

        feature_df = feature_df.sort_values(
            "Importance",
            ascending=False
        )

    else:

        feature_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": np.nan
        })

    # Dynamic error buckets.
    prediction_df["Error_Band"] = pd.cut(
        prediction_df["Absolute_Error"],
        bins=[
            -np.inf,
            0.5,
            1.0,
            2.0,
            5.0,
            np.inf
        ],
        labels=[
            "< 0.5",
            "0.5 - 1",
            "1 - 2",
            "2 - 5",
            "> 5"
        ]
    )

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "dataset_rows": len(data),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "feature_df": feature_df,
        "prediction_df": prediction_df,
        "model_path": model_path,
        "data_path": data_path
    }



# ==========================================================
# HISTORICAL STOCK DATA FOR DASHBOARD
# ==========================================================

HISTORICAL_DATA_CANDIDATES = [
    os.path.join(PROJECT_DIR, "dataset", "stock_data.csv"),
    os.path.join(PROJECT_DIR, "dataset", "stock_data_normalized.csv"),
    os.path.join(PROJECT_DIR, "data", "stock_data.csv"),
    os.path.join(PROJECT_DIR, "data", "stock_data_normalized.csv"),
    os.path.join(BASE_DIR, "dataset", "stock_data.csv"),
]


@st.cache_data(show_spinner=False)
def load_historical_stock_data():

    data_path = find_existing_path(
        HISTORICAL_DATA_CANDIDATES
    )

    if data_path is None:
        raise FileNotFoundError(
            "Historical stock dataset not found."
        )

    data = pd.read_csv(
        data_path,
        sep=None,
        engine="python"
    )

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            "Historical dataset is missing: "
            + ", ".join(missing)
        )

    for column in required_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    if "Date" in data.columns:

        data["Date"] = pd.to_datetime(
            data["Date"],
            errors="coerce"
        )

    else:

        data["Date"] = pd.date_range(
            end=pd.Timestamp.today(),
            periods=len(data),
            freq="D"
        )

    data = data.dropna(
        subset=[
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]
    ).copy()

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    # Real technical indicators calculated from the dataset.
    data["MA20"] = (
        data["Close"]
        .rolling(window=20)
        .mean()
    )

    data["MA50"] = (
        data["Close"]
        .rolling(window=50)
        .mean()
    )

    data["Daily_Change"] = (
        data["Close"].pct_change() * 100
    )

    data["High_Low_Range"] = (
        data["High"] - data["Low"]
    )

    return data, data_path


# ==========================================================
# GLOBAL MODEL LOADER
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

MODEL_PATH_CANDIDATES = [
    os.path.join(
        PROJECT_DIR,
        "backend",
        "models",
        "stock_price_model.pkl"
    ),
    os.path.join(
        PROJECT_DIR,
        "models",
        "stock_price_model.pkl"
    ),
    os.path.join(
        BASE_DIR,
        "models",
        "stock_price_model.pkl"
    ),
]

MODEL_PATH = next(
    (
        path
        for path in MODEL_PATH_CANDIDATES
        if os.path.isfile(path)
    ),
    None
)

if MODEL_PATH is None:
    st.error(
        "❌ Random Forest model not found.\n\n"
        "Expected:\n"
        + "\n".join(MODEL_PATH_CANDIDATES)
    )
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as model_error:
    st.error("❌ Unable to load the Random Forest model.")
    st.exception(model_error)
    st.stop()

if selected == "Dashboard":

    st.subheader("🏠 AI Stock Prediction Dashboard")

    st.caption(
        "Interactive market analysis powered by your real historical "
        "stock dataset and Random Forest prediction model."
    )

    # ======================================================
    # LOAD REAL HISTORICAL DATA
    # ======================================================

    try:

        with st.spinner(
            "📊 Loading historical market data..."
        ):
            stock_data, historical_path = (
                load_historical_stock_data()
            )

        # ==================================================
        # DATE FILTER
        # ==================================================

        st.markdown("### 📅 Market Data Range")

        min_date = stock_data["Date"].min().date()
        max_date = stock_data["Date"].max().date()

        date_col, range_col = st.columns([2, 1])

        with date_col:

            selected_dates = st.date_input(
                "Select date range",
                value=(
                    min_date,
                    max_date
                ),
                min_value=min_date,
                max_value=max_date,
                key="dashboard_date_range"
            )

        with range_col:

            chart_type = st.selectbox(
                "Price chart",
                [
                    "Candlestick",
                    "Closing Price",
                    "Moving Averages"
                ],
                key="dashboard_chart_type"
            )

        # Handle Streamlit single-date selection safely.
        if isinstance(
            selected_dates,
            tuple
        ) and len(selected_dates) == 2:

            start_date, end_date = selected_dates

        else:

            start_date = min_date
            end_date = max_date

        filtered_data = stock_data[
            (
                stock_data["Date"].dt.date
                >= start_date
            )
            &
            (
                stock_data["Date"].dt.date
                <= end_date
            )
        ].copy()

        if filtered_data.empty:

            st.warning(
                "No stock records are available "
                "for the selected date range."
            )

        else:

            # ==================================================
            # LIVE MARKET METRICS
            # ==================================================

            latest = filtered_data.iloc[-1]

            if len(filtered_data) > 1:

                previous_close = (
                    filtered_data.iloc[-2]["Close"]
                )

            else:

                previous_close = latest["Close"]

            price_change = (
                latest["Close"]
                - previous_close
            )

            if previous_close != 0:

                price_change_pct = (
                    price_change
                    / previous_close
                    * 100
                )

            else:

                price_change_pct = 0.0

            avg_volume = (
                filtered_data["Volume"]
                .mean()
            )

            high_price = (
                filtered_data["High"]
                .max()
            )

            low_price = (
                filtered_data["Low"]
                .min()
            )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "💰 Latest Close",
                f"₹ {latest['Close']:.2f}",
                f"{price_change:+.2f} "
                f"({price_change_pct:+.2f}%)"
            )

            c2.metric(
                "🔝 Period High",
                f"₹ {high_price:.2f}"
            )

            c3.metric(
                "🔻 Period Low",
                f"₹ {low_price:.2f}"
            )

            c4.metric(
                "📊 Avg Volume",
                f"{avg_volume:,.0f}"
            )

            st.markdown("<br>", unsafe_allow_html=True)

            # ==================================================
            # MAIN PRICE CHART
            # ==================================================

            st.subheader(
                "🕯️ Interactive Stock Price"
            )

            if chart_type == "Candlestick":

                price_fig = go.Figure()

                price_fig.add_trace(
                    go.Candlestick(
                        x=filtered_data["Date"],
                        open=filtered_data["Open"],
                        high=filtered_data["High"],
                        low=filtered_data["Low"],
                        close=filtered_data["Close"],
                        name="OHLC"
                    )
                )

                price_fig.update_layout(
                    title=(
                        "OHLC Candlestick Chart"
                    ),
                    xaxis_title="Date",
                    yaxis_title="Price",
                    template="plotly_dark",
                    height=560,
                    xaxis_rangeslider_visible=True,
                    hovermode="x unified"
                )

            elif chart_type == "Closing Price":

                price_fig = go.Figure()

                price_fig.add_trace(
                    go.Scatter(
                        x=filtered_data["Date"],
                        y=filtered_data["Close"],
                        mode="lines",
                        name="Close",
                        line={"width": 2}
                    )
                )

                price_fig.update_layout(
                    title="Historical Closing Price",
                    xaxis_title="Date",
                    yaxis_title="Closing Price",
                    template="plotly_dark",
                    height=560,
                    hovermode="x unified"
                )

            else:

                price_fig = go.Figure()

                price_fig.add_trace(
                    go.Scatter(
                        x=filtered_data["Date"],
                        y=filtered_data["Close"],
                        mode="lines",
                        name="Close",
                        line={"width": 2}
                    )
                )

                price_fig.add_trace(
                    go.Scatter(
                        x=filtered_data["Date"],
                        y=filtered_data["MA20"],
                        mode="lines",
                        name="20-Day MA",
                        line={"width": 2}
                    )
                )

                price_fig.add_trace(
                    go.Scatter(
                        x=filtered_data["Date"],
                        y=filtered_data["MA50"],
                        mode="lines",
                        name="50-Day MA",
                        line={"width": 2}
                    )
                )

                price_fig.update_layout(
                    title=(
                        "Closing Price with "
                        "20-Day & 50-Day Moving Averages"
                    ),
                    xaxis_title="Date",
                    yaxis_title="Price",
                    template="plotly_dark",
                    height=560,
                    hovermode="x unified"
                )

            st.plotly_chart(
                price_fig,
                use_container_width=True
            )

            # ==================================================
            # MOVING AVERAGE CHART
            # ==================================================

            st.subheader(
                "📉 Moving Average Analysis"
            )

            ma_data = filtered_data[
                [
                    "Date",
                    "Close",
                    "MA20",
                    "MA50"
                ]
            ].dropna()

            if not ma_data.empty:

                ma_fig = go.Figure()

                ma_fig.add_trace(
                    go.Scatter(
                        x=ma_data["Date"],
                        y=ma_data["Close"],
                        mode="lines",
                        name="Close"
                    )
                )

                ma_fig.add_trace(
                    go.Scatter(
                        x=ma_data["Date"],
                        y=ma_data["MA20"],
                        mode="lines",
                        name="20-Day MA"
                    )
                )

                ma_fig.add_trace(
                    go.Scatter(
                        x=ma_data["Date"],
                        y=ma_data["MA50"],
                        mode="lines",
                        name="50-Day MA"
                    )
                )

                ma_fig.update_layout(
                    title="Trend & Moving Averages",
                    xaxis_title="Date",
                    yaxis_title="Price",
                    template="plotly_dark",
                    height=430,
                    hovermode="x unified"
                )

                st.plotly_chart(
                    ma_fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "At least 50 historical records are "
                    "required to display both moving averages."
                )

            # ==================================================
            # VOLUME CHART
            # ==================================================

            st.subheader(
                "📊 Trading Volume"
            )

            volume_fig = go.Figure()

            volume_fig.add_trace(
                go.Bar(
                    x=filtered_data["Date"],
                    y=filtered_data["Volume"],
                    name="Volume"
                )
            )

            volume_fig.update_layout(
                title="Historical Trading Volume",
                xaxis_title="Date",
                yaxis_title="Volume",
                template="plotly_dark",
                height=400,
                hovermode="x unified"
            )

            st.plotly_chart(
                volume_fig,
                use_container_width=True
            )

            # ==================================================
            # DAILY CHANGE
            # ==================================================

            st.subheader(
                "📈 Daily Price Movement"
            )

            change_fig = px.line(
                filtered_data,
                x="Date",
                y="Daily_Change",
                markers=True,
                title="Daily Closing Price Change (%)"
            )

            change_fig.add_hline(
                y=0,
                line_dash="dash"
            )

            change_fig.update_layout(
                template="plotly_dark",
                height=380,
                xaxis_title="Date",
                yaxis_title="Change (%)"
            )

            st.plotly_chart(
                change_fig,
                use_container_width=True
            )

            # ==================================================
            # CURRENT AI PREDICTION
            # ==================================================

            st.divider()

            st.subheader(
                "🤖 AI Closing Price Prediction"
            )

            pred_left, pred_right = st.columns(2)

            with pred_left:

                open_price = st.number_input(
                    "Open Price",
                    min_value=0.0,
                    value=float(
                        latest["Open"]
                    ),
                    step=0.01,
                    key="dashboard_open"
                )

                low_price = st.number_input(
                    "Low Price",
                    min_value=0.0,
                    value=float(
                        latest["Low"]
                    ),
                    step=0.01,
                    key="dashboard_low"
                )

            with pred_right:

                high_price = st.number_input(
                    "High Price",
                    min_value=0.0,
                    value=float(
                        latest["High"]
                    ),
                    step=0.01,
                    key="dashboard_high"
                )

                volume = st.number_input(
                    "Volume",
                    min_value=0,
                    value=int(
                        latest["Volume"]
                    ),
                    step=1000,
                    key="dashboard_volume"
                )

            if st.button(
                "🚀 Predict Closing Price",
                use_container_width=True,
                key="dashboard_predict"
            ):

                sample = pd.DataFrame({
                    "Open": [open_price],
                    "High": [high_price],
                    "Low": [low_price],
                    "Volume": [volume]
                })

                prediction = model.predict(
                    sample
                )[0]

                difference = (
                    prediction
                    - float(latest["Close"])
                )

                st.success(
                    "Prediction completed successfully."
                )

                pc1, pc2, pc3 = st.columns(3)

                pc1.metric(
                    "🤖 Predicted Close",
                    f"₹ {prediction:.2f}"
                )

                pc2.metric(
                    "📌 Latest Actual Close",
                    f"₹ {latest['Close']:.2f}"
                )

                pc3.metric(
                    "📊 Prediction vs Latest",
                    f"₹ {difference:+.2f}"
                )

                st.session_state.history.append({
                    "Open": open_price,
                    "High": high_price,
                    "Low": low_price,
                    "Volume": volume,
                    "Prediction": round(
                        float(prediction),
                        2
                    )
                })

            # ==================================================
            # DATA PREVIEW
            # ==================================================

            with st.expander(
                "🔍 View Historical Dataset"
            ):

                preview = filtered_data.copy()

                if "Date" in preview.columns:

                    preview["Date"] = (
                        preview["Date"]
                        .dt.strftime("%Y-%m-%d")
                    )

                st.dataframe(
                    preview,
                    use_container_width=True,
                    hide_index=True
                )

            with st.expander(
                "🔧 Dashboard Data Source"
            ):

                st.write(
                    "**Dataset:**",
                    historical_path
                )

                st.write(
                    "**Records displayed:**",
                    f"{len(filtered_data):,}"
                )

                st.write(
                    "**Date range:**",
                    f"{start_date} → {end_date}"
                )

    except Exception as e:

        st.error(
            "❌ Unable to load historical dashboard data."
        )

        st.exception(e)

        st.info(
            "Expected structure:\n\n"
            "stock-price-prediction-ai/\n"
            "├── dataset/\n"
            "│   └── stock_data.csv\n"
            "├── backend/\n"
            "│   └── models/\n"
            "│       └── stock_price_model.pkl\n"
            "└── src/\n"
            "    └── app.py"
        )

elif selected == "Analytics":

    st.subheader("📊 Dynamic Model Analytics")

    st.caption(
        "All charts and metrics below are calculated from your real "
        "dataset and saved Random Forest model using the same "
        "80/20 split and random_state=42 as evaluate.py."
    )

    try:

        with st.spinner(
            "🤖 Loading real model analytics..."
        ):
            analytics = load_real_analytics()

        pred_df = analytics["prediction_df"].copy()
        feature_df = analytics["feature_df"].copy()

        # ======================================================
        # LIVE MODEL SUMMARY
        # ======================================================

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "🎯 R² Score",
            f"{analytics['r2']:.4f}"
        )

        m2.metric(
            "📉 RMSE",
            f"{analytics['rmse']:.4f}"
        )

        m3.metric(
            "📏 MAE",
            f"{analytics['mae']:.4f}"
        )

        m4.metric(
            "🧮 MSE",
            f"{analytics['mse']:.4f}"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        info1, info2, info3, info4 = st.columns(4)

        info1.info(
            f"📁 Dataset\n\n"
            f"**{analytics['dataset_rows']:,} rows**"
        )

        info2.info(
            f"🏋️ Training Set\n\n"
            f"**{analytics['train_rows']:,} rows**"
        )

        info3.info(
            f"🧪 Test Set\n\n"
            f"**{analytics['test_rows']:,} rows**"
        )

        info4.info(
            "🔀 Split\n\n"
            "**80% / 20%**"
        )

        st.divider()

        # ======================================================
        # ANALYTICS CONTROLS
        # ======================================================

        st.subheader("🎛️ Analytics Controls")

        control1, control2, control3 = st.columns(3)

        with control1:

            max_samples = len(pred_df)

            sample_count = st.slider(
                "Test samples to display",
                min_value=min(10, max_samples),
                max_value=max_samples,
                value=min(100, max_samples),
                step=max(
                    1,
                    max_samples // 100
                ),
                key="analytics_sample_count"
            )

        with control2:

            chart_mode = st.selectbox(
                "Prediction chart",
                [
                    "Actual vs Predicted",
                    "Prediction Error",
                    "Absolute Error"
                ],
                key="analytics_chart_mode"
            )

        with control3:

            error_mode = st.selectbox(
                "Error analysis",
                [
                    "Residual vs Actual",
                    "Error Distribution",
                    "Absolute Error"
                ],
                key="analytics_error_mode"
            )

        # Use the selected number of real test samples.
        display_df = pred_df.head(
            sample_count
        ).copy()

        st.caption(
            f"Showing {len(display_df):,} of "
            f"{len(pred_df):,} real test-set samples."
        )

        st.divider()

        # ======================================================
        # REAL FEATURE IMPORTANCE
        # ======================================================

        st.subheader("🎯 Real Feature Importance")

        if feature_df["Importance"].notna().all():

            feature_chart = feature_df.sort_values(
                "Importance",
                ascending=True
            )

            fig = px.bar(
                feature_chart,
                x="Importance",
                y="Feature",
                orientation="h",
                text="Importance",
                color="Importance",
                title="Random Forest Feature Importance",
            )

            fig.update_traces(
                texttemplate="%{text:.4f}",
                textposition="outside"
            )

            fig.update_layout(
                template="plotly_dark",
                height=430,
                showlegend=False,
                xaxis_title="Importance",
                yaxis_title="Feature",
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.warning(
                "The loaded model does not provide "
                "feature_importances_."
            )

        st.divider()

        # ======================================================
        # DYNAMIC PREDICTION CHART
        # ======================================================

        st.subheader("📈 Test Set Prediction Analysis")

        if chart_mode == "Actual vs Predicted":

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=display_df["Sample"],
                    y=display_df["Actual"],
                    mode="lines+markers",
                    name="Actual",
                    line={"width": 2},
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=display_df["Sample"],
                    y=display_df["Predicted"],
                    mode="lines+markers",
                    name="Predicted",
                    line={"width": 2},
                )
            )

            fig.update_layout(
                title=(
                    "Real Actual vs Predicted "
                    "Closing Prices"
                ),
                xaxis_title="Test Sample",
                yaxis_title="Closing Price",
                template="plotly_dark",
                hovermode="x unified",
                height=480,
            )

        elif chart_mode == "Prediction Error":

            fig = px.line(
                display_df,
                x="Sample",
                y="Error",
                markers=True,
                title="Prediction Error Across Test Samples",
            )

            fig.add_hline(
                y=0,
                line_dash="dash",
                annotation_text="Zero Error"
            )

            fig.update_layout(
                template="plotly_dark",
                height=480,
                xaxis_title="Test Sample",
                yaxis_title="Error",
            )

        else:

            fig = px.line(
                display_df,
                x="Sample",
                y="Absolute_Error",
                markers=True,
                title="Absolute Prediction Error",
            )

            fig.update_layout(
                template="plotly_dark",
                height=480,
                xaxis_title="Test Sample",
                yaxis_title="Absolute Error",
            )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ======================================================
        # ACCURACY SCATTER
        # ======================================================

        st.subheader("🔎 Prediction Accuracy")

        scatter = px.scatter(
            display_df,
            x="Actual",
            y="Predicted",
            color="Absolute_Error",
            size="Absolute_Error",
            hover_data=[
                "Sample",
                "Error",
                "Percentage_Error"
            ],
            title="Actual Price vs Predicted Price",
            labels={
                "Actual": "Actual Closing Price",
                "Predicted": "Predicted Closing Price",
                "Absolute_Error": "Absolute Error"
            },
        )

        min_value = min(
            display_df["Actual"].min(),
            display_df["Predicted"].min()
        )

        max_value = max(
            display_df["Actual"].max(),
            display_df["Predicted"].max()
        )

        scatter.add_trace(
            go.Scatter(
                x=[
                    min_value,
                    max_value
                ],
                y=[
                    min_value,
                    max_value
                ],
                mode="lines",
                name="Perfect Prediction",
                line={
                    "dash": "dash"
                },
            )
        )

        scatter.update_layout(
            template="plotly_dark",
            height=480,
        )

        st.plotly_chart(
            scatter,
            use_container_width=True
        )

        st.divider()

        # ======================================================
        # ERROR ANALYSIS
        # ======================================================

        st.subheader("📉 Dynamic Error Analysis")

        if error_mode == "Residual vs Actual":

            error_fig = px.scatter(
                display_df,
                x="Actual",
                y="Error",
                color="Absolute_Error",
                size="Absolute_Error",
                hover_data=[
                    "Sample",
                    "Predicted",
                    "Percentage_Error"
                ],
                title="Residuals vs Actual Price",
            )

            error_fig.add_hline(
                y=0,
                line_dash="dash"
            )

            error_fig.update_layout(
                template="plotly_dark",
                height=430,
            )

        elif error_mode == "Error Distribution":

            error_fig = px.histogram(
                display_df,
                x="Error",
                nbins=30,
                marginal="box",
                title="Real Prediction Error Distribution",
            )

            error_fig.add_vline(
                x=0,
                line_dash="dash"
            )

            error_fig.update_layout(
                template="plotly_dark",
                height=430,
            )

        else:

            error_fig = px.histogram(
                display_df,
                x="Absolute_Error",
                nbins=30,
                marginal="box",
                title="Real Absolute Error Distribution",
            )

            error_fig.update_layout(
                template="plotly_dark",
                height=430,
            )

        st.plotly_chart(
            error_fig,
            use_container_width=True
        )

        # ======================================================
        # ERROR SUMMARY
        # ======================================================

        st.subheader("📌 Error Summary")

        ec1, ec2, ec3, ec4 = st.columns(4)

        ec1.metric(
            "Mean Error",
            f"{display_df['Error'].mean():.4f}"
        )

        ec2.metric(
            "Max Absolute Error",
            f"{display_df['Absolute_Error'].max():.4f}"
        )

        ec3.metric(
            "Median Absolute Error",
            f"{display_df['Absolute_Error'].median():.4f}"
        )

        ec4.metric(
            "Mean % Error",
            f"{display_df['Percentage_Error'].mean():.2f}%"
        )

        # ======================================================
        # ERROR BAND DISTRIBUTION
        # ======================================================

        st.subheader("📊 Error Band Distribution")

        error_band = (
            display_df["Error_Band"]
            .value_counts()
            .reindex(
                [
                    "< 0.5",
                    "0.5 - 1",
                    "1 - 2",
                    "2 - 5",
                    "> 5"
                ],
                fill_value=0
            )
            .reset_index()
        )

        error_band.columns = [
            "Error Band",
            "Samples"
        ]

        band_fig = px.bar(
            error_band,
            x="Error Band",
            y="Samples",
            text="Samples",
            title="Prediction Samples by Absolute Error",
        )

        band_fig.update_traces(
            textposition="outside"
        )

        band_fig.update_layout(
            template="plotly_dark",
            height=400,
        )

        st.plotly_chart(
            band_fig,
            use_container_width=True
        )

        # ======================================================
        # REAL TEST SET TABLE
        # ======================================================

        st.subheader("📋 Real Test Set Predictions")

        table_df = display_df.copy()

        if "Date" in table_df.columns:

            table_df["Date"] = (
                pd.to_datetime(
                    table_df["Date"],
                    errors="coerce"
                )
                .dt.strftime("%Y-%m-%d")
            )

            table_columns = [
                "Date",
                "Open",
                "High",
                "Low",
                "Volume",
                "Actual",
                "Predicted",
                "Error",
                "Absolute_Error",
                "Percentage_Error"
            ]

            table_columns = [
                column
                for column in table_columns
                if column in table_df.columns
            ]

            table_df = table_df[
                table_columns
            ]

        else:

            table_df = table_df[
                [
                    "Open",
                    "High",
                    "Low",
                    "Volume",
                    "Actual",
                    "Predicted",
                    "Error",
                    "Absolute_Error",
                    "Percentage_Error"
                ]
            ]

        st.dataframe(
            table_df,
            use_container_width=True,
            hide_index=True
        )

        # ======================================================
        # DOWNLOAD REAL ANALYTICS
        # ======================================================

        analytics_csv = (
            pred_df.to_csv(
                index=False
            )
            .encode("utf-8")
        )

        st.download_button(
            "📥 Download Full Test Analytics CSV",
            data=analytics_csv,
            file_name="stock_test_predictions.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_real_analytics"
        )

        st.success(
            "✅ Analytics are dynamically calculated from "
            "your real dataset and saved model."
        )

        with st.expander("🔧 Analytics File Paths"):

            st.write(
                "**Dataset:**",
                analytics["data_path"]
            )

            st.write(
                "**Model:**",
                analytics["model_path"]
            )

    except Exception as e:

        st.error(
            "❌ Unable to load real analytics."
        )

        st.exception(e)

        st.info(
            "Expected structure:\n\n"
            "stock-price-prediction-ai/\n"
            "├── dataset/\n"
            "│   └── stock_data.csv\n"
            "├── backend/\n"
            "│   └── models/\n"
            "│       └── stock_price_model.pkl\n"
            "└── src/\n"
            "    └── app.py"
        )

elif selected == "Batch Prediction":

    st.subheader("📂 Batch Stock Price Prediction")
    st.caption(
        "Upload multiple stock records and generate closing-price "
        "predictions using the Random Forest model."
    )

    required_features = ["Open", "High", "Low", "Volume"]

    st.markdown("### 📤 Upload Prediction Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        help="CSV must contain Open, High, Low and Volume columns.",
        key="batch_prediction_upload"
    )

    template_df = pd.DataFrame({
        "Open": [175.50, 176.20],
        "High": [178.20, 179.10],
        "Low": [174.80, 175.40],
        "Volume": [32000000, 35000000]
    })

    st.download_button(
        "📥 Download CSV Template",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="batch_prediction_template.csv",
        mime="text/csv",
        use_container_width=True,
        key="batch_template_download"
    )

    if uploaded_file is None:
        st.info("👆 Upload a CSV file to start batch prediction.")
        st.dataframe(
            template_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        try:
            batch_df = pd.read_csv(
                uploaded_file,
                sep=None,
                engine="python"
            )

            missing = [
                c for c in required_features
                if c not in batch_df.columns
            ]

            if missing:
                st.error(
                    "❌ Missing required columns: "
                    + ", ".join(missing)
                )
                st.info(
                    "Required: "
                    + ", ".join(required_features)
                )
            else:
                result_df = batch_df.copy()

                for column in required_features:
                    result_df[column] = pd.to_numeric(
                        result_df[column],
                        errors="coerce"
                    )

                invalid_mask = (
                    result_df[required_features]
                    .isna()
                    .any(axis=1)
                )

                invalid_mask |= result_df["Open"] <= 0
                invalid_mask |= result_df["High"] <= 0
                invalid_mask |= result_df["Low"] <= 0
                invalid_mask |= result_df["Volume"] < 0
                invalid_mask |= (
                    result_df["Low"] > result_df["High"]
                )

                valid_df = result_df[~invalid_mask].copy()
                invalid_df = result_df[invalid_mask].copy()

                st.success(
                    f"✅ File loaded: {len(result_df):,} rows"
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "📄 Total Rows",
                    f"{len(result_df):,}"
                )
                c2.metric(
                    "✅ Valid Rows",
                    f"{len(valid_df):,}"
                )
                c3.metric(
                    "❌ Invalid Rows",
                    f"{len(invalid_df):,}"
                )
                valid_percentage = (
                    len(valid_df) / len(result_df) * 100
                    if len(result_df)
                    else 0
                )

                c4.metric(
                    "📊 Valid %",
                    f"{valid_percentage:.1f}%"
                )

                if not invalid_df.empty:
                    with st.expander("⚠️ View Invalid Rows"):
                        st.dataframe(
                            invalid_df,
                            use_container_width=True,
                            hide_index=True
                        )

                with st.expander("👀 Preview Uploaded Data"):
                    st.dataframe(
                        result_df.head(100),
                        use_container_width=True,
                        hide_index=True
                    )

                if valid_df.empty:
                    st.error(
                        "❌ No valid rows are available for prediction."
                    )
                else:
                    st.markdown("### 🤖 Generate Batch Predictions")

                    if st.button(
                        "🚀 Run Batch Prediction",
                        use_container_width=True,
                        key="run_batch_prediction"
                    ):
                        progress = st.progress(
                            0,
                            text="Preparing prediction..."
                        )

                        X_batch = valid_df[required_features]

                        progress.progress(
                            30,
                            text="🤖 Running Random Forest..."
                        )

                        predictions = model.predict(X_batch)

                        progress.progress(
                            80,
                            text="📊 Preparing results..."
                        )

                        results = valid_df.copy()

                        results["Predicted Close"] = (
                            predictions.round(2)
                        )

                        results["Prediction Change"] = (
                            results["Predicted Close"]
                            - results["Open"]
                        ).round(2)

                        results["Prediction Change %"] = np.where(
                            results["Open"] != 0,
                            (
                                results["Prediction Change"]
                                / results["Open"]
                                * 100
                            ),
                            0
                        ).round(2)

                        progress.progress(
                            100,
                            text="✅ Batch prediction completed."
                        )

                        st.session_state["batch_results"] = results

                    if "batch_results" in st.session_state:
                        results = st.session_state["batch_results"]

                        st.divider()
                        st.markdown("### 📊 Batch Prediction Results")

                        avg_prediction = results[
                            "Predicted Close"
                        ].mean()

                        highest = results[
                            "Predicted Close"
                        ].max()

                        lowest = results[
                            "Predicted Close"
                        ].min()

                        avg_change = results[
                            "Prediction Change %"
                        ].mean()

                        r1, r2, r3, r4 = st.columns(4)

                        r1.metric(
                            "🤖 Predictions",
                            f"{len(results):,}"
                        )
                        r2.metric(
                            "💰 Average Prediction",
                            f"₹ {avg_prediction:.2f}"
                        )
                        r3.metric(
                            "🔝 Highest",
                            f"₹ {highest:.2f}"
                        )
                        r4.metric(
                            "📈 Avg Change",
                            f"{avg_change:+.2f}%"
                        )

                        st.dataframe(
                            results,
                            use_container_width=True,
                            hide_index=True
                        )

                        st.subheader("📈 Prediction Distribution")

                        distribution_fig = px.histogram(
                            results,
                            x="Predicted Close",
                            nbins=30,
                            marginal="box",
                            title="Predicted Closing Price Distribution"
                        )

                        distribution_fig.update_layout(
                            template="plotly_dark",
                            height=430,
                            xaxis_title="Predicted Closing Price",
                            yaxis_title="Records"
                        )

                        st.plotly_chart(
                            distribution_fig,
                            use_container_width=True
                        )

                        st.subheader("📊 Prediction Change")

                        change_fig = px.bar(
                            results,
                            y="Prediction Change %",
                            color="Prediction Change %",
                            title="Predicted Change from Opening Price (%)"
                        )

                        change_fig.add_hline(
                            y=0,
                            line_dash="dash"
                        )

                        change_fig.update_layout(
                            template="plotly_dark",
                            height=430,
                            xaxis_title="Record",
                            yaxis_title="Change (%)"
                        )

                        st.plotly_chart(
                            change_fig,
                            use_container_width=True
                        )

                        results_csv = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "📥 Download Batch Predictions CSV",
                            data=results_csv,
                            file_name="batch_stock_predictions.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="batch_predictions_download"
                        )

                        st.success(
                            "✅ Batch prediction results are ready."
                        )

        except Exception as e:
            st.error("❌ Unable to process the uploaded CSV.")
            st.exception(e)

elif selected == "History":

    st.subheader("📜 Prediction History")

    st.caption(
        "Review, analyze, filter and export predictions generated "
        "during this Streamlit session."
    )

    # ======================================================
    # COLLECT SINGLE-PREDICTION HISTORY
    # ======================================================

    single_history = st.session_state.get(
        "history",
        []
    )

    # ======================================================
    # COLLECT BATCH-PREDICTION HISTORY
    # ======================================================

    batch_results = st.session_state.get(
        "batch_results"
    )

    history_rows = []

    for item in single_history:

        history_rows.append({
            "Type": "Single",
            "Open": item.get("Open"),
            "High": item.get("High"),
            "Low": item.get("Low"),
            "Volume": item.get("Volume"),
            "Predicted Close": item.get(
                "Prediction"
            )
        })

    if (
        isinstance(
            batch_results,
            pd.DataFrame
        )
        and not batch_results.empty
    ):

        for _, row in batch_results.iterrows():

            history_rows.append({
                "Type": "Batch",
                "Open": row.get("Open"),
                "High": row.get("High"),
                "Low": row.get("Low"),
                "Volume": row.get("Volume"),
                "Predicted Close": row.get(
                    "Predicted Close"
                )
            })

    if not history_rows:

        st.info(
            "📭 No predictions have been generated yet."
        )

        st.markdown(
            """
            ### 🚀 Start making predictions

            Use **Dashboard** for individual predictions or
            **Batch Prediction** for CSV-based predictions.
            """
        )

    else:

        history_df = pd.DataFrame(
            history_rows
        )

        history_df[
            "Predicted Close"
        ] = pd.to_numeric(
            history_df["Predicted Close"],
            errors="coerce"
        )

        history_df = history_df.dropna(
            subset=["Predicted Close"]
        ).reset_index(
            drop=True
        )

        # ==================================================
        # FILTERS
        # ==================================================

        st.markdown("### 🎛️ History Filters")

        f1, f2, f3 = st.columns(
            [1, 1, 2]
        )

        with f1:

            selected_type = st.selectbox(
                "Prediction Type",
                [
                    "All",
                    "Single",
                    "Batch"
                ],
                key="history_type_filter"
            )

        with f2:

            sort_order = st.selectbox(
                "Sort",
                [
                    "Newest First",
                    "Oldest First",
                    "Highest Prediction",
                    "Lowest Prediction"
                ],
                key="history_sort"
            )

        with f3:

            search_value = st.text_input(
                "🔎 Search",
                placeholder=(
                    "Search prediction type..."
                ),
                key="history_search"
            )

        filtered_history = history_df.copy()

        if selected_type != "All":

            filtered_history = filtered_history[
                filtered_history["Type"]
                == selected_type
            ]

        if search_value.strip():

            mask = filtered_history[
                "Type"
            ].astype(str).str.contains(
                search_value.strip(),
                case=False,
                na=False
            )

            filtered_history = filtered_history[
                mask
            ]

        if sort_order == "Highest Prediction":

            filtered_history = filtered_history.sort_values(
                "Predicted Close",
                ascending=False
            )

        elif sort_order == "Lowest Prediction":

            filtered_history = filtered_history.sort_values(
                "Predicted Close",
                ascending=True
            )

        elif sort_order == "Oldest First":

            filtered_history = filtered_history.iloc[
                ::-1
            ]

        else:

            filtered_history = filtered_history.reset_index(
                drop=True
            )

        filtered_history = filtered_history.reset_index(
            drop=True
        )

        # ==================================================
        # SUMMARY METRICS
        # ==================================================

        total_predictions = len(
            filtered_history
        )

        average_prediction = (
            filtered_history[
                "Predicted Close"
            ].mean()
            if total_predictions
            else 0
        )

        highest_prediction = (
            filtered_history[
                "Predicted Close"
            ].max()
            if total_predictions
            else 0
        )

        lowest_prediction = (
            filtered_history[
                "Predicted Close"
            ].min()
            if total_predictions
            else 0
        )

        h1, h2, h3, h4 = st.columns(4)

        h1.metric(
            "🤖 Total Predictions",
            f"{total_predictions:,}"
        )

        h2.metric(
            "💰 Average",
            f"₹ {average_prediction:.2f}"
        )

        h3.metric(
            "🔝 Highest",
            f"₹ {highest_prediction:.2f}"
        )

        h4.metric(
            "🔻 Lowest",
            f"₹ {lowest_prediction:.2f}"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if filtered_history.empty:

            st.warning(
                "No records match the selected filters."
            )

        else:

            # ==================================================
            # TREND CHART
            # ==================================================

            st.subheader(
                "📈 Prediction Trend"
            )

            trend_df = filtered_history.copy()

            trend_df[
                "Prediction #"
            ] = range(
                1,
                len(trend_df) + 1
            )

            trend_fig = px.line(
                trend_df,
                x="Prediction #",
                y="Predicted Close",
                markers=True,
                title="Predicted Closing Price Trend"
            )

            trend_fig.update_layout(
                template="plotly_dark",
                height=420,
                xaxis_title="Prediction",
                yaxis_title="Predicted Close",
                hovermode="x unified"
            )

            st.plotly_chart(
                trend_fig,
                use_container_width=True
            )

            # ==================================================
            # DISTRIBUTION
            # ==================================================

            st.subheader(
                "📊 Prediction Distribution"
            )

            distribution_fig = px.histogram(
                filtered_history,
                x="Predicted Close",
                color="Type",
                nbins=25,
                marginal="box",
                title="Distribution of Predicted Prices"
            )

            distribution_fig.update_layout(
                template="plotly_dark",
                height=420,
                xaxis_title="Predicted Close",
                yaxis_title="Records"
            )

            st.plotly_chart(
                distribution_fig,
                use_container_width=True
            )

            # ==================================================
            # HISTORY TABLE
            # ==================================================

            st.subheader(
                "📋 Prediction Records"
            )

            display_df = filtered_history.copy()

            for column in [
                "Open",
                "High",
                "Low",
                "Predicted Close"
            ]:

                if column in display_df.columns:

                    display_df[column] = (
                        display_df[column]
                        .round(2)
                    )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            # ==================================================
            # EXPORT
            # ==================================================

            st.subheader(
                "📥 Export History"
            )

            export_csv = filtered_history.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "📥 Download Prediction History",
                data=export_csv,
                file_name="prediction_history.csv",
                mime="text/csv",
                use_container_width=True,
                key="history_download"
            )

        # ==================================================
        # CLEAR HISTORY
        # ==================================================

        st.divider()

        st.subheader(
            "🗑️ History Management"
        )

        st.warning(
            "Clearing history removes prediction records "
            "from the current Streamlit session."
        )

        if st.button(
            "🗑️ Clear All Prediction History",
            use_container_width=True,
            key="clear_prediction_history"
        ):

            st.session_state.history = []

            if "batch_results" in st.session_state:

                del st.session_state[
                    "batch_results"
                ]

            st.success(
                "✅ Prediction history cleared."
            )

            st.rerun()

elif selected == "About":

    st.subheader("ℹ️ About Stock Price Prediction AI")

    st.caption(
        "An AI-powered stock price prediction and analytics platform "
        "built with Machine Learning, FastAPI and Streamlit."
    )

    # ======================================================
    # HERO
    # ======================================================

    st.markdown(
        """
        <div class="card" style="padding:28px;margin:10px 0 25px 0;">
            <h2>📈 Stock Price Prediction AI</h2>
            <p style="font-size:17px;">
                A complete machine-learning application for predicting
                stock closing prices from Open, High, Low and Volume data.
            </p>
            <p>
                The application combines a trained Random Forest Regressor,
                real historical market analytics, interactive visualizations,
                batch prediction and a FastAPI backend.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ======================================================
    # PROJECT METRICS
    # ======================================================

    st.markdown("### 📊 Project Overview")

    a1, a2, a3, a4 = st.columns(4)

    a1.metric(
        "🤖 Algorithm",
        "Random Forest"
    )

    a2.metric(
        "🎯 R² Score",
        "99.65%"
    )

    a3.metric(
        "📊 Features",
        "4"
    )

    a4.metric(
        "📁 Records",
        "1072"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ======================================================
    # MODEL
    # ======================================================

    st.markdown("### 🤖 Machine Learning Model")

    model_left, model_right = st.columns(2)

    with model_left:

        st.markdown(
            """
            **Random Forest Regressor**

            The model predicts the stock's closing price using:

            - Open Price
            - High Price
            - Low Price
            - Trading Volume

            The trained model is stored as:

            `backend/models/stock_price_model.pkl`
            """
        )

    with model_right:

        model_metrics = pd.DataFrame({
            "Metric": [
                "R²",
                "RMSE",
                "MAE",
                "MSE"
            ],
            "Value": [
                "0.9965",
                "1.2862",
                "1.0712",
                "1.6544"
            ]
        })

        st.dataframe(
            model_metrics,
            use_container_width=True,
            hide_index=True
        )

    # ======================================================
    # TECHNOLOGY STACK
    # ======================================================

    st.markdown("### 🛠️ Technology Stack")

    tech1, tech2, tech3, tech4 = st.columns(4)

    with tech1:

        st.markdown(
            """
            ### 🐍 Python

            Machine learning, data
            processing and application logic.
            """
        )

    with tech2:

        st.markdown(
            """
            ### ⚡ FastAPI

            Backend REST API for
            prediction requests.
            """
        )

    with tech3:

        st.markdown(
            """
            ### 🎨 Streamlit

            Interactive frontend,
            dashboard and analytics.
            """
        )

    with tech4:

        st.markdown(
            """
            ### 📊 Plotly

            Interactive financial
            and model visualizations.
            """
        )

    # ======================================================
    # ML WORKFLOW
    # ======================================================

    st.markdown("### 🔄 Machine Learning Workflow")

    workflow_steps = [
        ("1️⃣", "Collect", "Load historical stock data"),
        ("2️⃣", "Preprocess", "Clean and prepare features"),
        ("3️⃣", "Train", "Train Random Forest Regressor"),
        ("4️⃣", "Evaluate", "Calculate regression metrics"),
        ("5️⃣", "Save", "Store trained model"),
        ("6️⃣", "Predict", "Generate closing-price predictions")
    ]

    workflow_cols = st.columns(3)

    for index, (number, title, description) in enumerate(
        workflow_steps
    ):

        with workflow_cols[index % 3]:

            st.markdown(
                f"""
                <div class="card" style="min-height:130px;margin-bottom:15px;">
                    <h3>{number} {title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    # ======================================================
    # ARCHITECTURE
    # ======================================================

    st.markdown("### 🏗️ Application Architecture")

    st.code(
        """
stock-price-prediction-ai/
│
├── backend/
│   ├── app.py
│   ├── routes/
│   │   └── prediction.py
│   ├── services/
│   │   └── predictor.py
│   ├── schemas/
│   │   └── prediction_schema.py
│   └── models/
│       └── stock_price_model.pkl
│
├── dataset/
│   └── stock_data.csv
│
├── src/
│   ├── app.py
│   ├── style.css
│   └── ...
│
├── models/
│   └── stock_price_model.pkl
│
├── train.py
├── evaluate.py
├── predict.py
└── utils.py
        """,
        language="text"
    )

    # ======================================================
    # API FLOW
    # ======================================================

    st.markdown("### 🔌 Prediction API Flow")

    st.code(
        """
Streamlit Frontend
       │
       │  POST /predict/
       ▼
FastAPI Backend
       │
       ▼
Pydantic Validation
       │
       ▼
Random Forest Model
       │
       ▼
Predicted Closing Price
       │
       ▼
JSON Response
       │
       ▼
Streamlit Dashboard
        """,
        language="text"
    )

    # ======================================================
    # FEATURES
    # ======================================================

    st.markdown("### ✨ Application Features")

    features = [
        "🤖 Random Forest closing-price prediction",
        "📈 Interactive historical stock charts",
        "🕯️ OHLC candlestick visualization",
        "📉 20-day and 50-day moving averages",
        "📊 Trading-volume analysis",
        "🧠 Dynamic real-model analytics",
        "📂 CSV batch prediction",
        "📜 Prediction history",
        "📥 CSV export",
        "🔌 FastAPI prediction backend",
        "🎨 Interactive Streamlit dashboard"
    ]

    feature_cols = st.columns(3)

    for index, feature in enumerate(features):

        with feature_cols[index % 3]:

            st.success(feature)

    # ======================================================
    # PROJECT DATA
    # ======================================================

    st.markdown("### 📁 Project Data")

    data_col1, data_col2 = st.columns(2)

    with data_col1:

        st.info(
            "📊 Historical Records\n\n"
            "1,072"
        )

    with data_col2:

        st.info(
            "🎯 Model Type\n\n"
            "Random Forest Regressor"
        )

    # ======================================================
    # DEVELOPER
    # ======================================================

    st.divider()

    st.markdown("### 👨‍💻 Developer")

    dev1, dev2 = st.columns([1, 2])

    with dev1:

        st.markdown(
            """
            <div style="text-align:center;padding:20px;">
                <div style="font-size:70px;">👨‍💻</div>
                <h2>Bala Siva Katam</h2>
                <p>Java Full Stack Developer</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with dev2:

        st.markdown(
            """
            **Skills & Interests**

            - Java Full Stack Development
            - Python & Machine Learning
            - SQL & Database Development
            - REST API Development
            - Data Analytics
            - Software Engineering
            """
        )

    # ======================================================
    # FUTURE ENHANCEMENTS
    # ======================================================

    st.markdown("### 🚀 Future Enhancements")

    future = [
        "Live market-data integration",
        "Multiple stock/company selection",
        "LSTM and Transformer comparison",
        "Prediction confidence intervals",
        "User authentication",
        "Cloud deployment",
        "Automated model retraining",
        "Real-time alerts"
    ]

    for item in future:

        st.markdown(
            f"- 🔹 {item}"
        )

    # ======================================================
    # FOOTER
    # ======================================================

    st.divider()

    st.markdown(
        """
        <div style="text-align:center;padding:20px;">
            <h3>📈 Stock Price Prediction AI</h3>
            <p>
                Built with Python • Scikit-learn • FastAPI • Streamlit • Plotly
            </p>
            <p style="opacity:0.7;">
                © 2026 All Rights Reserved
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )