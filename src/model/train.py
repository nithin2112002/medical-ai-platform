"""
Training script for the disease classifier.

Usage:
    python -m src.model.train --data_dir data/sample_dataset --epochs 8
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.model.cnn_model import DiseaseClassifier
from src import config


def get_transforms(train: bool):
    base = [
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    if train:
        aug = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
        return transforms.Compose(aug + base)
    return transforms.Compose(base)


def train(data_dir, epochs=8, batch_size=16, lr=1e-4, val_split=0.2, out_path=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device={device}")

    # NOTE: torchvision's random_split returns Subsets that share the SAME
    # underlying dataset object, so mutating `.transform` on one subset
    # would affect the other. To keep independent train/val transforms we
    # build two separate ImageFolder instances over the same files and
    # split on indices instead.
    index_ds = datasets.ImageFolder(data_dir)
    class_to_idx = index_ds.class_to_idx
    print(f"[train] classes found: {class_to_idx}")

    n_total = len(index_ds)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val
    train_idx, val_idx = random_split(
        range(n_total), [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )
    train_idx, val_idx = list(train_idx), list(val_idx)

    train_full = datasets.ImageFolder(data_dir, transform=get_transforms(train=True))
    val_full = datasets.ImageFolder(data_dir, transform=get_transforms(train=False))
    train_ds = torch.utils.data.Subset(train_full, train_idx)
    val_ds = torch.utils.data.Subset(val_full, val_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    use_pretrained = os.environ.get("USE_PRETRAINED", "1") != "0"
    model = None
    if use_pretrained:
        try:
            model = DiseaseClassifier(num_classes=len(class_to_idx), pretrained=True).to(device)
        except Exception as e:
            print(f"[train] could not download pretrained ImageNet weights ({e}); "
                  f"falling back to training from scratch. Set USE_PRETRAINED=0 to skip "
                  f"this download attempt entirely in offline environments.")
    if model is None:
        model = DiseaseClassifier(num_classes=len(class_to_idx), pretrained=False).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)

    best_val_acc = 0.0
    out_path = out_path or config.MODEL_PATH
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # Validation
        model.eval()
        val_correct, val_total, val_loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss_sum / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)
        scheduler.step(val_loss)

        dt = time.time() - t0
        print(f"[epoch {epoch}/{epochs}] train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} ({dt:.1f}s)")
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                             val_loss=val_loss, val_acc=val_acc))

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), out_path)
            print(f"[train] saved best model (val_acc={val_acc:.3f}) -> {out_path}")

    print(f"[train] done. best_val_acc={best_val_acc:.3f}")
    return history, class_to_idx


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=config.DATA_DIR)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    train(args.data_dir, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
