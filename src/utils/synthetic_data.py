"""
Synthetic medical-image dataset generator.

This project is designed to train on ANY labeled folder-of-images dataset
(e.g. the public "Chest X-Ray Pneumonia" dataset, ISIC skin-lesion dataset,
etc.) via `src/model/train.py --data_dir <path>`.

For environments without internet access to real medical datasets, this
script generates a small, structurally-similar synthetic dataset (grayscale
"X-ray-like" images with and without a simulated opacity/lesion) purely so
the full pipeline (training -> Grad-CAM -> API -> DB -> report) can be
exercised end-to-end without any external downloads.

Replace this with a real dataset for production use. See README.md.
"""
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

IMG_SIZE = 224


def _make_lung_field(draw, w, h, opacity_lesion=False, rng=random):
    # Base "ribcage" texture
    for i in range(6):
        y = int(h * (0.15 + i * 0.12))
        draw.line([(w * 0.1, y), (w * 0.9, y + rng.randint(-5, 5))],
                  fill=180 + rng.randint(-10, 10), width=2)

    # Two lung ovals (darker regions)
    for cx_frac in (0.32, 0.68):
        cx, cy = w * cx_frac, h * 0.55
        rx, ry = w * 0.22, h * 0.32
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                      fill=60 + rng.randint(-10, 10))

    if opacity_lesion:
        # Add a brighter irregular "opacity" patch simulating disease
        side = rng.choice([0.32, 0.68])
        cx, cy = w * side + rng.randint(-15, 15), h * (0.45 + rng.random() * 0.2)
        r = rng.randint(18, 34)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                      fill=170 + rng.randint(-15, 15))
        draw.ellipse([cx - r * 0.6, cy - r * 0.6, cx + r * 0.6, cy + r * 0.6],
                      fill=200)


def generate_image(label: int, seed: int) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), color=20)
    draw = ImageDraw.Draw(img)
    _make_lung_field(draw, IMG_SIZE, IMG_SIZE, opacity_lesion=bool(label), rng=rng)
    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    noise = np.random.default_rng(seed).normal(0, 6, (IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype(np.float32) + noise
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def build_dataset(root: str, n_per_class: int = 120, seed: int = 42):
    classes = {"NORMAL": 0, "DISEASE": 1}
    for cls, label in classes.items():
        out_dir = os.path.join(root, cls)
        os.makedirs(out_dir, exist_ok=True)
        for i in range(n_per_class):
            img = generate_image(label, seed=seed * 1000 + label * 500 + i)
            img.save(os.path.join(out_dir, f"{cls.lower()}_{i:04d}.png"))
    print(f"Synthetic dataset written to {root} "
          f"({n_per_class} images/class, classes={list(classes.keys())})")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/sample_dataset")
    p.add_argument("--n_per_class", type=int, default=120)
    args = p.parse_args()
    build_dataset(args.root, args.n_per_class)
