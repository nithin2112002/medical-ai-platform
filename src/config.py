import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "sample_dataset")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
MODEL_PATH = os.path.join(MODEL_DIR, "disease_classifier.pt")
DB_PATH = os.path.join(BASE_DIR, "predictions.db")
GRADCAM_OUTPUT_DIR = os.path.join(BASE_DIR, "gradcam_outputs")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

IMG_SIZE = 224
# IMPORTANT: torchvision.datasets.ImageFolder assigns class indices in
# alphabetical order of the subfolder names, NOT the order you might expect.
# For our data/sample_dataset/{DISEASE,NORMAL} folders that means:
#   index 0 -> "DISEASE", index 1 -> "NORMAL"
# If you train on a different dataset with different class folder names,
# update this list to match `ImageFolder(...).classes` (printed by train.py
# at the start of training as "classes found: {...}").
CLASS_NAMES = ["DISEASE", "NORMAL"]
NUM_CLASSES = len(CLASS_NAMES)

DEVICE = "cpu"  # switched to "cuda" automatically at runtime if available

# LLM report generation
ANTHROPIC_MODEL = "claude-sonnet-4-6"
ANTHROPIC_API_KEY_ENV = "ANTHROPIC_API_KEY"

for d in (MODEL_DIR, GRADCAM_OUTPUT_DIR, UPLOAD_DIR):
    os.makedirs(d, exist_ok=True)
