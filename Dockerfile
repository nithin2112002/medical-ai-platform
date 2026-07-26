FROM python:3.11-slim

WORKDIR /app

# System deps required by opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Use the CPU-only PyTorch wheel index for a much smaller image.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.13.0 torchvision==0.28.0 \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

EXPOSE 8000

# If no trained model exists yet, generate synthetic demo data and train a
# quick baseline model on container startup so the API is usable out of the
# box. Replace with your own trained model for production use.
CMD ["sh", "-c", "\
    if [ ! -f saved_models/disease_classifier.pt ]; then \
      echo 'No trained model found - generating synthetic demo dataset and training a baseline model...'; \
      python -m src.utils.synthetic_data --root data/sample_dataset --n_per_class 100; \
      USE_PRETRAINED=0 python -m src.model.train --data_dir data/sample_dataset --epochs 5; \
    fi; \
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 \
    "]
