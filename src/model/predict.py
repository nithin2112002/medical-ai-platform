import base64
import io
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src import config
from src.model.cnn_model import DiseaseClassifier, load_model
from src.model.gradcam import GradCAM, overlay_heatmap

_TRANSFORM = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_model = None
_gradcam = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _ensure_loaded():
    global _model, _gradcam
    if _model is None:
        if not os.path.exists(config.MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model found at {config.MODEL_PATH}. "
                f"Run `python -m src.model.train` first."
            )
        _model = load_model(config.MODEL_PATH, num_classes=config.NUM_CLASSES, device=_device)
        _gradcam = GradCAM(_model, target_layer_name="features")


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def predict_image(image: Image.Image) -> dict:
    """
    Runs classification + Grad-CAM on a PIL image.
    Returns a dict with prediction, confidence, per-class probabilities,
    and a base64-encoded Grad-CAM heatmap overlay image.
    """
    _ensure_loaded()

    image = image.convert("RGB")
    original_resized = image.resize((config.IMG_SIZE, config.IMG_SIZE))
    original_np = np.array(original_resized)

    input_tensor = _TRANSFORM(image).unsqueeze(0).to(_device)
    input_tensor.requires_grad_(True)

    cam, class_idx, probs = _gradcam.generate(input_tensor)
    overlay = overlay_heatmap(original_np, cam)
    overlay_img = Image.fromarray(overlay)

    result = {
        "predicted_class": config.CLASS_NAMES[class_idx],
        "predicted_class_idx": class_idx,
        "confidence": float(probs[class_idx]),
        "class_probabilities": {
            name: float(probs[i]) for i, name in enumerate(config.CLASS_NAMES)
        },
        "gradcam_overlay_base64": _pil_to_b64(overlay_img),
    }
    return result


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("image_path")
    args = p.parse_args()
    img = Image.open(args.image_path)
    res = predict_image(img)
    print({k: v for k, v in res.items() if k != "gradcam_overlay_base64"})
