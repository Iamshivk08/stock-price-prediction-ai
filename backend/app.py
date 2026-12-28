from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from backend.routes.prediction import router as prediction_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("✅ Stock Price Prediction API Started")
    yield   
    print("🛑 Stock Price Prediction API Stopped")


app = FastAPI(
    title="Stock Price Prediction API",
    description="Backend API for Stock Price Prediction AI",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",   # Streamlit
        "http://127.0.0.1:8501",
        "http://localhost:3000",   # React (optional)
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(prediction_router)


@app.get("/", tags=["Home"])
def home():
    return {
        "status": "Running",
        "message": "Stock Price Prediction API",
        "version": "1.0.0"
    }


@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "healthy"
    }