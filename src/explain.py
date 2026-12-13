import os
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom

from model import LungLens3DNet
from preprocess import load_itk_image, resample_image, normalize_hu, extract_patch
import SimpleITK as sitk


class GradCAM3D:
    """3D Gradient-weighted Class Activation Mapping for LungLens3DNet."""

    def __init__(self, model: LungLens3DNet, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor: torch.Tensor) -> tuple[float, np.ndarray]:
        """
        input_tensor: shape (1, 1, D, H, W)
        Returns: (nodule_probability, heatmap_3d_normalized in [0, 1] of shape (D, H, W))
        """
        self.model.eval()
        self.model.zero_grad()

        input_tensor = input_tensor.clone().detach().requires_grad_(True)
        logit = self.model(input_tensor)
        prob = float(torch.sigmoid(logit).item())

        logit.backward(torch.ones_like(logit))

        # Global-average-pool gradients across spatial dimensions (D', H', W')
        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)  # (1, C, 1, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=False)  # (1, D', H', W')
        cam = F.relu(cam).squeeze(0).cpu().numpy()

        # Upsample 3D CAM back to original patch shape (D, H, W)
        target_shape = input_tensor.shape[2:]
        zoom_factors = [t / s for t, s in zip(target_shape, cam.shape)]
        heatmap = zoom(cam, zoom_factors, order=1)

        if heatmap.max() > 0:
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        else:
            heatmap = np.zeros(target_shape, dtype=np.float32)

        return prob, heatmap.astype(np.float32)

    def close(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()


def load_trained_model(model_path: str = "models/lunglens_3d.pth", device: torch.device = None):
    if device is None:
        device = torch.device("cpu")
    model = LungLens3DNet(in_channels=1, dropout=0.0).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def scan_full_volume(
    vol_norm: np.ndarray,
    model: LungLens3DNet,
    device: torch.device,
    patch_size=(32, 64, 64),
    stride=(16, 32, 32),
    top_k: int = 5,
    batch_size: int = 16,
) -> list[dict]:
    """
    Sliding-window 3D candidate detector over a normalized (Z, Y, X) CT volume.
    Filters out air/solid bone windows using mean HU intensity bounds, scores remaining
    3D patches, and applies simple 3D non-maximum suppression.
    """
    z_max, y_max, x_max = vol_norm.shape
    pz, py, px = patch_size
    sz, sy, sx = stride

    coords = []
    patches = []

    for cz in range(pz // 2, z_max - pz // 2, sz):
        for cy in range(py // 2, y_max - py // 2, sy):
            for cx in range(px // 2, x_max - px // 2, sx):
                # Quick parenchyma filter on central 16x32x32 core
                core = vol_norm[cz - 8 : cz + 8, cy - 16 : cy + 16, cx - 16 : cx + 16]
                mean_val = float(core.mean())
                if 0.06 <= mean_val <= 0.75:
                    patch = extract_patch(vol_norm, (cz, cy, cx), patch_size=patch_size)
                    coords.append((cz, cy, cx))
                    patches.append(patch)

    if not patches:
        return []

    probs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch_np = np.stack(patches[i : i + batch_size], axis=0)[:, None, ...]  # (B, 1, D, H, W)
            batch_t = torch.from_numpy(batch_np).to(device)
            logits = model(batch_t)
            batch_probs = torch.sigmoid(logits).cpu().numpy().tolist()
            probs.extend(batch_probs)

    # Sort descending by probability and apply 3D distance suppression (min 24mm apart)
    ranked = sorted(zip(probs, coords), key=lambda x: x[0], reverse=True)
    detections = []
    for prob, (cz, cy, cx) in ranked:
        if all(
            np.sqrt((cz - d["cz"]) ** 2 + (cy - d["cy"]) ** 2 + (cx - d["cx"]) ** 2) >= 24.0
            for d in detections
        ):
            detections.append({
                "cz": int(cz),
                "cy": int(cy),
                "cx": int(cx),
                "probability": float(prob),
            })
        if len(detections) >= top_k:
            break

    return detections
