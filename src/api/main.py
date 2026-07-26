"""
Medical Intelligence Platform - REST API

Run with:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""
import base64
import json
import os
import sys
import uuid

from fastapi import FastAPI, File, UploadFile, Form, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import io

from sqlalchemy.orm import Session
from sqlalchemy import desc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src import config
from src.api.database import Base, engine, get_db
from src.api.models_db import PredictionRecord
from src.api import schemas
from src.model.predict import predict_image
from src.llm.report_generator import generate_report

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Advanced AI Medical Intelligence Platform",
    description="Medical image classification, Grad-CAM explainability, "
                "and LLM-assisted report generation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["meta"])
def root():
    return {
        "name": "Advanced AI Medical Intelligence Platform",
        "docs": "/docs",
        "endpoints": ["/health", "/predict", "/history", "/history/{id}"],
    }


@app.get("/health", response_model=schemas.HealthResponse, tags=["meta"])
def health():
    return {
        "status": "ok",
        "model_loaded": os.path.exists(config.MODEL_PATH),
    }


@app.post("/predict", response_model=schemas.PredictionResponse, tags=["inference"])
async def predict(
    file: UploadFile = File(..., description="Medical image file (JPEG/PNG/DICOM-converted PNG)"),
    patient_context: str = Form("", description="Optional free-text clinical context"),
    generate_llm_report: bool = Form(True, description="Whether to generate an LLM report"),
    db: Session = Depends(get_db),
):
    if not os.path.exists(config.MODEL_PATH):
        raise HTTPException(status_code=503, detail="Model not trained/loaded yet.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read uploaded image.")

    result = predict_image(image)

    # Save Grad-CAM overlay to disk
    gradcam_bytes = base64.b64decode(result["gradcam_overlay_base64"])
    gradcam_filename = f"gradcam_{uuid.uuid4().hex}.png"
    gradcam_path = os.path.join(config.GRADCAM_OUTPUT_DIR, gradcam_filename)
    with open(gradcam_path, "wb") as f:
        f.write(gradcam_bytes)

    llm_report = ""
    if generate_llm_report:
        llm_report = generate_report(result, patient_context=patient_context)

    record = PredictionRecord(
        filename=file.filename,
        patient_context=patient_context,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        class_probabilities_json=json.dumps(result["class_probabilities"]),
        gradcam_image_path=gradcam_path,
        llm_report=llm_report,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return schemas.PredictionResponse(
        id=record.id,
        predicted_class=record.predicted_class,
        confidence=record.confidence,
        class_probabilities=result["class_probabilities"],
        gradcam_overlay_base64=result["gradcam_overlay_base64"],
        llm_report=llm_report,
        created_at=record.created_at,
    )


@app.get("/history", response_model=list[schemas.HistoryItem], tags=["history"])
def get_history(limit: int = 20, db: Session = Depends(get_db)):
    records = (
        db.query(PredictionRecord)
        .order_by(desc(PredictionRecord.created_at))
        .limit(limit)
        .all()
    )
    return [
        schemas.HistoryItem(
            id=r.id,
            created_at=r.created_at,
            filename=r.filename,
            predicted_class=r.predicted_class,
            confidence=r.confidence,
            class_probabilities=json.loads(r.class_probabilities_json),
            llm_report=r.llm_report,
        )
        for r in records
    ]


@app.get("/history/{record_id}", tags=["history"])
def get_history_item(record_id: int, db: Session = Depends(get_db)):
    record = db.query(PredictionRecord).filter(PredictionRecord.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Record not found")

    gradcam_b64 = None
    if record.gradcam_image_path and os.path.exists(record.gradcam_image_path):
        with open(record.gradcam_image_path, "rb") as f:
            gradcam_b64 = base64.b64encode(f.read()).decode("utf-8")

    return JSONResponse({
        "id": record.id,
        "created_at": record.created_at.isoformat(),
        "filename": record.filename,
        "patient_context": record.patient_context,
        "predicted_class": record.predicted_class,
        "confidence": record.confidence,
        "class_probabilities": json.loads(record.class_probabilities_json),
        "llm_report": record.llm_report,
        "gradcam_overlay_base64": gradcam_b64,
    })


@app.delete("/history/{record_id}", tags=["history"])
def delete_history_item(record_id: int, db: Session = Depends(get_db)):
    record = db.query(PredictionRecord).filter(PredictionRecord.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Record not found")
    db.delete(record)
    db.commit()
    return {"deleted": record_id}
