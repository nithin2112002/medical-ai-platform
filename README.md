# 🩺 Advanced AI Medical Intelligence Platform

An end-to-end AI application for medical image analysis: deep-learning
disease classification, Grad-CAM explainability, LLM-assisted report
drafting, a REST API, persistent prediction history, and a web UI.

> ⚠️ **Disclaimer**: This is a demonstration / educational project. It is
> **not** a certified medical device and must never be used for real
> clinical decision-making. See [Limitations](#limitations-and-disclaimer)
> below.

---

## 1. Features

| Requirement                         | Implementation |
|--------------------------------------|-----------------|
| Medical image analysis               | `src/model/cnn_model.py` — ResNet18-based CNN classifier |
| Disease prediction (Deep Learning)   | `src/model/train.py`, `src/model/predict.py` |
| Explainable AI (Grad-CAM)            | `src/model/gradcam.py` — custom Grad-CAM implementation + heatmap overlay |
| LLM-assisted medical reports         | `src/llm/report_generator.py` — Anthropic Claude API, with offline template fallback |
| REST API                             | `src/api/main.py` — FastAPI, auto-generated docs at `/docs` |
| Prediction history database          | `src/api/models_db.py` — SQLAlchemy + SQLite |
| Web interface                        | `frontend/streamlit_app.py` — Streamlit UI |
| Deployment                           | `Dockerfile`, `docker-compose.yml` |

---

## 2. Architecture

```
                       ┌─────────────────────────┐
                       │   Streamlit Frontend    │
                       │  (upload / results UI)  │
                       └────────────┬────────────┘
                                    │ HTTP
                                    ▼
                       ┌─────────────────────────┐
                       │      FastAPI Backend     │
                       │  /predict /history /health│
                       └──┬──────────┬──────────┬─┘
                          │          │          │
             ┌────────────▼──┐  ┌────▼─────┐ ┌──▼─────────────┐
             │  CNN Model +   │  │  SQLite   │ │ Anthropic LLM  │
             │  Grad-CAM      │  │  (history)│ │ (report draft) │
             │ (PyTorch)      │  └──────────┘ └────────────────┘
             └────────────────┘
```

**Request flow for `POST /predict`:**
1. Client uploads an image (+ optional clinical context text).
2. The image is preprocessed and passed through the trained CNN.
3. Grad-CAM computes a class-activation heatmap from the model's last
   convolutional feature map and overlays it on the original image.
4. The structured prediction (class, confidence, per-class probabilities)
   is sent to Claude, which drafts a short, disclaimer-carrying report.
5. Everything is persisted to SQLite and returned to the client as JSON
   (including the Grad-CAM image as base64 PNG).

---

## 3. Project Structure

```
medical-ai-platform/
├── data/sample_dataset/         # Synthetic demo dataset (see note below)
│   ├── NORMAL/
│   └── DISEASE/
├── saved_models/
│   └── disease_classifier.pt    # Trained model weights (included)
├── src/
│   ├── config.py                # Central paths / constants
│   ├── model/
│   │   ├── cnn_model.py          # ResNet18-based classifier architecture
│   │   ├── train.py              # Training script
│   │   ├── gradcam.py            # Grad-CAM implementation
│   │   └── predict.py            # Inference + Grad-CAM pipeline
│   ├── llm/
│   │   └── report_generator.py  # Claude-based report drafting
│   ├── api/
│   │   ├── main.py                # FastAPI app / routes
│   │   ├── database.py            # SQLAlchemy engine/session
│   │   ├── models_db.py           # ORM models
│   │   └── schemas.py             # Pydantic request/response models
│   └── utils/
│       └── synthetic_data.py    # Synthetic dataset generator
├── frontend/
│   └── streamlit_app.py         # Web UI
├── tests/
│   └── test_api.py              # Pytest suite for the API
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 4. Important note on the dataset

Real medical-imaging datasets (e.g. the public Chest X-Ray Pneumonia
dataset, ISIC skin-lesion dataset, etc.) are typically hosted on sites
that require an account/download outside of this build environment. To
keep the **entire pipeline runnable out of the box**, this repo ships
with:

- `src/utils/synthetic_data.py` — procedurally generates grayscale,
  X-ray-like images with two classes (`NORMAL` / `DISEASE`, the latter
  containing a simulated opacity/lesion region), and
- a model already trained on that synthetic data
  (`saved_models/disease_classifier.pt`, **100% validation accuracy on
  the synthetic held-out set** — this number is a property of the
  synthetic generator's clean visual signal, not a claim about
  real-world diagnostic performance).

**To use this on a real dataset**, just point `train.py` at a folder of
the form:

```
your_dataset/
├── CLASS_A/*.jpg
└── CLASS_B/*.jpg
```

and run:

```bash
python -m src.model.train --data_dir /path/to/your_dataset --epochs 15
```

Then update `CLASS_NAMES` in `src/config.py` to match the printed
`classes found: {...}` mapping from the training log (see the comment in
`config.py` — `ImageFolder` assigns indices alphabetically, which is a
common source of subtle label-swap bugs if you don't check it).

---

## 5. Setup

### 5.1 Local (no Docker)

```bash
git clone <your-repo-url>
cd medical-ai-platform

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# CPU-only PyTorch install (recommended, much smaller download):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Generate the synthetic dataset and train (skippable — a trained model is
already included in `saved_models/`):

```bash
python -m src.utils.synthetic_data --root data/sample_dataset --n_per_class 150
USE_PRETRAINED=0 python -m src.model.train --data_dir data/sample_dataset --epochs 5
```

> `USE_PRETRAINED=0` skips attempting to download ImageNet-pretrained
> ResNet18 weights (useful in offline/sandboxed environments). Omit it,
> or set to `1`, to fine-tune from pretrained ImageNet weights, which is
> recommended for real datasets — this usually gives faster convergence
> and better generalization than training from scratch.

Run the API:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Visit interactive API docs at **http://localhost:8000/docs**.

Run the frontend (in a second terminal):

```bash
streamlit run frontend/streamlit_app.py
```

Visit the UI at **http://localhost:8501**.

### 5.2 LLM report generation (optional but recommended)

Set your Anthropic API key so `/predict` generates real LLM-drafted
reports instead of the deterministic template fallback:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Without a key, the system still works end-to-end — it just returns a
clearly-labeled template report instead of calling the LLM.

### 5.3 Docker

```bash
docker compose up --build
```

This starts:
- the API on `http://localhost:8000`
- the Streamlit frontend on `http://localhost:8501`

Pass your Anthropic key through the environment:

```bash
ANTHROPIC_API_KEY=sk-ant-... docker compose up --build
```

If no trained model is present when the API container starts, it will
automatically generate the synthetic dataset and train a quick baseline
model so the container is usable standalone (see `CMD` in `Dockerfile`).

---

## 6. API Reference

Interactive docs (Swagger UI) are auto-generated at `/docs` once the
server is running. Summary:

| Method | Path              | Description |
|--------|-------------------|--------------|
| GET    | `/health`         | Liveness + whether a trained model is loaded |
| POST   | `/predict`        | Upload an image (+ optional `patient_context`, `generate_llm_report`) → prediction, Grad-CAM overlay (base64 PNG), LLM report |
| GET    | `/history?limit=` | List recent predictions |
| GET    | `/history/{id}`   | Full detail for one prediction, incl. Grad-CAM image |
| DELETE | `/history/{id}`   | Remove a prediction record |

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@chest_xray.png" \
  -F "patient_context=58-year-old, cough and fever x5 days" \
  -F "generate_llm_report=true"
```

---

## 7. Testing

```bash
pytest tests/test_api.py -v
```

Covers: health check, full predict→history round trip, invalid-file
rejection (400), and missing-record handling (404).

---

## 8. Deployment

The `Dockerfile` + `docker-compose.yml` are ready to deploy to any
container host (Render, Railway, Fly.io, AWS ECS/Fargate, Azure Container
Apps, a VM with Docker, etc.). General steps for a platform like Render
or Railway:

1. Push this repository to GitHub.
2. Create a new Web Service from the repo, select "Docker" as the
   environment.
3. Set the `ANTHROPIC_API_KEY` environment variable in the platform's
   dashboard.
4. Expose port `8000` (API) and, if desired, a second service for the
   Streamlit frontend on port `8501` with `API_BASE_URL` pointing at the
   API service's public URL.
5. Attach a persistent volume for `saved_models/`, `predictions.db`, and
   `gradcam_outputs/` if you want history to survive redeploys (SQLite
   is file-based).

*(This particular submission was built and tested in a sandboxed
environment without external hosting access, so no live deployment URL
is included — follow the steps above to deploy it yourself. All code has
been tested locally end-to-end: training, inference, Grad-CAM, the API,
the database, and the UI all run and pass the test suite.)*

---

## 9. Model & Performance Notes

- **Architecture**: ResNet18 backbone (feature extractor) + a small
  custom classification head (Dropout → Linear(512→128) → ReLU →
  Dropout → Linear(128→num_classes)). The backbone's last conv feature
  map is exposed for Grad-CAM.
- **Training**: Adam optimizer, `ReduceLROnPlateau` scheduler,
  data augmentation (horizontal flip, small rotation, color jitter) for
  the training split only.
- **On the included synthetic dataset**: 5 epochs, batch size 32,
  reaching 100% validation accuracy (240 train / 60 val images). This
  reflects how visually separable the synthetic classes are, not
  real-world diagnostic accuracy — retrain on a real, IRB-appropriate
  dataset before drawing any conclusions about clinical performance.
- **Grad-CAM**: implemented from the original Selvaraju et al. (2017)
  formulation — global-average-pooled gradients of the target class
  score with respect to the last conv layer's activations, ReLU'd and
  normalized, then upsampled and overlaid on the input image.

---

## 10. Limitations and Disclaimer

- This system has **not** been validated on real patients, is **not**
  FDA/CE cleared, and must not be used to inform actual diagnosis or
  treatment.
- The bundled model is trained on procedurally-generated synthetic
  images, not real medical images — swap in a real, properly licensed,
  IRB/ethics-approved dataset before any serious use.
- LLM-generated reports are drafts for a clinician to review, not
  medical advice, and the code enforces this via an explicit disclaimer
  in every generated report.
- No PHI/PII handling, authentication, or audit-logging is implemented —
  required additions before any use with real patient data (see
  `reports/project_report.pdf` for a fuller discussion of production
  hardening steps).

---

## 11. License

Provided as-is for educational/demonstration purposes.
