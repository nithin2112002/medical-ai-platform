from datetime import datetime
from typing import Dict, Optional

from pydantic import BaseModel


class PredictionResponse(BaseModel):
    id: int
    predicted_class: str
    confidence: float
    class_probabilities: Dict[str, float]
    gradcam_overlay_base64: str
    llm_report: str
    created_at: datetime

    class Config:
        from_attributes = True


class HistoryItem(BaseModel):
    id: int
    created_at: datetime
    filename: Optional[str]
    predicted_class: str
    confidence: float
    class_probabilities: Dict[str, float]
    llm_report: Optional[str]

    class Config:
        from_attributes = True


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
