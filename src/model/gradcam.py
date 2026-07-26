"""
Grad-CAM (Gradient-weighted Class Activation Mapping) implementation.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
Networks via Gradient-based Localization" (2017).

This is a self-contained implementation (no external grad-cam dependency)
so it stays lightweight and easy to audit/modify.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer_name: str = "features"):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None

        target_layer = dict(model.named_modules())[target_layer_name]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        """
        input_tensor: (1, C, H, W)
        Returns: (heatmap [H,W] in [0,1], predicted_class_idx, class_probs)
        """
        self.model.zero_grad()
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)[0]

        if class_idx is None:
            class_idx = int(torch.argmax(probs).item())

        score = logits[0, class_idx]
        score.backward()

        gradients = self.gradients[0]          # (C, h, w)
        activations = self.activations[0]      # (C, h, w)

        weights = gradients.mean(dim=(1, 2))   # (C,) - global average pooled gradients
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        cam = cam.cpu().numpy()
        return cam, class_idx, probs.detach().cpu().numpy()


def overlay_heatmap(original_rgb_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45):
    """
    original_rgb_uint8: (H, W, 3) uint8 RGB image
    cam: (h, w) float in [0,1] (smaller resolution feature-map size)
    Returns overlayed (H, W, 3) uint8 RGB image.
    """
    h, w = original_rgb_uint8.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (heatmap.astype(np.float32) * alpha +
               original_rgb_uint8.astype(np.float32) * (1 - alpha))
    return np.clip(overlay, 0, 255).astype(np.uint8)
