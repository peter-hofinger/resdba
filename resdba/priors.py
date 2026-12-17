"""Sharp monocular depth whose edges the refined depth is snapped onto.

Depth Anything V2 (Yang et al., NeurIPS 2024) predicts inverse depth up to a scale and a
shift per image. Both are fitted to the depth being refined, so only the position of the
edges is taken from the network.
"""

from functools import cache

import torch
from torch.nn import functional

MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"
REVISION = "7581137eff8d4e94f6e796d3baea0e9fa79b22d2"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PATCH, SHORT_SIDE = 14, 518  # the network's patch and training size
OUTLIER = 3.0  # pixels this many median errors off the first fit lie beside edges


@cache
def load_depth_anything(device: torch.device) -> torch.nn.Module:
    """Return Depth Anything V2 Large in bfloat16, loaded once per device.

    The weights are under CC BY-NC 4.0 (no commercial use).
    """
    from transformers import AutoModelForDepthEstimation

    model = AutoModelForDepthEstimation.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16
    )
    return model.to(device).eval()


@torch.inference_mode()
def relative_inverse_depth(
    images: torch.Tensor, model: torch.nn.Module, batch: int = 4
) -> torch.Tensor:
    """Predict ``(V, H, W)`` for images ``(V, H, W, 3)`` in [0, 1]."""
    height, width = images.shape[1:3]
    scale = SHORT_SIDE / min(height, width)
    size = tuple(round(n * scale / PATCH) * PATCH for n in (height, width))
    normalized = (images - images.new_tensor(MEAN)) / images.new_tensor(STD)
    parts = []
    for part in normalized.permute(0, 3, 1, 2).split(batch):
        pixels = functional.interpolate(part, size, mode="bicubic", antialias=True)
        found = model(pixel_values=pixels.to(torch.bfloat16)).predicted_depth.float()
        parts.append(functional.interpolate(found[:, None], (height, width), mode="bilinear"))
    return torch.cat(parts)[:, 0]


def fit_to_depth(inverse: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """Depth ``(V, H, W)`` of an affine-invariant inverse depth, fitted to ``depth`` per view.

    Two rounds of least squares in inverse depth, the second without the first's outliers.
    """
    x, y = inverse.flatten(1).double(), 1 / depth.flatten(1).double()
    weight = torch.ones_like(x)
    for _ in range(2):
        total = weight.sum(1, keepdim=True)
        mean_x, mean_y = ((weight * t).sum(1, keepdim=True) / total for t in (x, y))
        slope = (weight * (x - mean_x) * (y - mean_y)).sum(1, keepdim=True)
        slope = slope / (weight * (x - mean_x) ** 2).sum(1, keepdim=True)
        fit = mean_y + slope * (x - mean_x)
        error = (fit - y).abs()
        weight = (error <= OUTLIER * error.median(1, keepdim=True).values).double()
    nearest_to_zero = 0.5 * y.amin(1, keepdim=True)
    return (1 / fit.clamp_min(nearest_to_zero)).view_as(depth)
