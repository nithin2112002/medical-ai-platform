"""
Disease classifier model.

Uses a ResNet18 backbone (transfer learning) with a custom classification
head. ResNet18 is chosen for a good accuracy/speed/size trade-off, and
because its final conv layer (`layer4`) is a natural, well-tested target
for Grad-CAM.
"""
import torch
import torch.nn as nn
from torchvision import models


class DiseaseClassifier(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)

        # Keep everything except the final FC layer so we can expose the
        # last conv feature map for Grad-CAM.
        self.features = nn.Sequential(*list(backbone.children())[:-2])  # -> (B, 512, 7, 7)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        feat_map = self.features(x)          # (B, 512, 7, 7) - Grad-CAM target
        pooled = self.pool(feat_map)
        logits = self.classifier(pooled)
        return logits

    def forward_with_features(self, x):
        feat_map = self.features(x)
        pooled = self.pool(feat_map)
        logits = self.classifier(pooled)
        return logits, feat_map


def load_model(model_path: str, num_classes: int = 2, device: str = "cpu") -> DiseaseClassifier:
    model = DiseaseClassifier(num_classes=num_classes, pretrained=False)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
