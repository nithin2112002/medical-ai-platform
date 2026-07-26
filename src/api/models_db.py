from datetime import datetime

from sqlalchemy import Column, Integer, String, Float, Text, DateTime

from src.api.database import Base


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    filename = Column(String, nullable=True)
    patient_context = Column(Text, nullable=True)

    predicted_class = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    class_probabilities_json = Column(Text, nullable=False)  # JSON string

    gradcam_image_path = Column(String, nullable=True)
    llm_report = Column(Text, nullable=True)
