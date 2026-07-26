"""
Basic test suite for the API. Run with:
    pytest tests/test_api.py -v

Requires a trained model at saved_models/disease_classifier.pt
(run `python -m src.model.train` first if missing).
"""
import io
import os
import sys

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.api.main import app
from src import config

client = TestClient(app)


def _sample_image_bytes():
    sample_dir = os.path.join(config.DATA_DIR, "DISEASE")
    sample_file = os.path.join(sample_dir, os.listdir(sample_dir)[0])
    with open(sample_file, "rb") as f:
        return f.read(), os.path.basename(sample_file)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"


@pytest.mark.skipif(not os.path.exists(config.MODEL_PATH), reason="model not trained")
def test_predict_and_history():
    img_bytes, fname = _sample_image_bytes()
    r = client.post(
        "/predict",
        files={"file": (fname, img_bytes, "image/png")},
        data={"patient_context": "test patient", "generate_llm_report": "false"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] in config.CLASS_NAMES
    assert 0.0 <= body["confidence"] <= 1.0
    assert "gradcam_overlay_base64" in body and len(body["gradcam_overlay_base64"]) > 100

    record_id = body["id"]

    r2 = client.get("/history")
    assert r2.status_code == 200
    assert any(item["id"] == record_id for item in r2.json())

    r3 = client.get(f"/history/{record_id}")
    assert r3.status_code == 200
    assert r3.json()["id"] == record_id


def test_predict_rejects_bad_file():
    r = client.post(
        "/predict",
        files={"file": ("bad.txt", b"not an image", "text/plain")},
    )
    assert r.status_code == 400


def test_history_404():
    r = client.get("/history/999999")
    assert r.status_code == 404
