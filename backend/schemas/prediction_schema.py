from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):

    open: float = Field(..., gt=0)

    high: float = Field(..., gt=0)

    low: float = Field(..., gt=0)

    volume: float = Field(..., gt=0)


class PredictionResponse(BaseModel):

    prediction: float

    algorithm: str