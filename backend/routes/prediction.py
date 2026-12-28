from fastapi import APIRouter, HTTPException

from backend.services.predictor import predict_stock_price
from backend.schemas.prediction_schema import (
    PredictionRequest,
    PredictionResponse
)

router = APIRouter(
    prefix="/predict",
    tags=["Prediction"]
)


@router.post("/", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        prediction = predict_stock_price(
            request.open,
            request.high,
            request.low,
            request.volume
        )

        return PredictionResponse(
            prediction=prediction,
            algorithm="Random Forest Regressor"
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )