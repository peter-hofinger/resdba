"""Monocular prior depth from DepthPro, cached per image."""

from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Protocol

import numpy as np
import torch

from resdba.matches import load_or_compute, tensor_digest

MODEL_ID = "apple/DepthPro-hf"
REVISION = "de816c8ce7168afcb231f96d501d72b869d0beda"


class DepthPredictor(Protocol):
    """A monocular depth model, identified for caching."""

    model_id: str
    settings: Mapping[str, object]

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Predict depth ``(H, W)`` for one image ``(H, W, 3)`` in [0, 1]."""
        ...


class DepthProPredictor:
    """DepthPro in bfloat16, loaded on first use.

    The weights are under Apple's AMLR license (non-commercial research use).
    """

    model_id = f"{MODEL_ID}@{REVISION}"
    settings: ClassVar[dict[str, object]] = {"dtype": "bfloat16", "resize": "bilinear"}

    def __init__(self, device: torch.device | str) -> None:
        """Remember where to run."""
        self.device = device

    @cached_property
    def components(self) -> tuple[object, torch.nn.Module]:
        """The upstream image processor and model."""
        from transformers import AutoImageProcessor, DepthProForDepthEstimation

        processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=REVISION)
        model = DepthProForDepthEstimation.from_pretrained(
            MODEL_ID, revision=REVISION, dtype=torch.bfloat16
        )
        return processor, model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Predict depth ``(H, W)``, bilinearly resized to the input size."""
        processor, model = self.components
        inputs = processor(
            images=image.permute(2, 0, 1).float(), return_tensors="pt", do_rescale=False
        )
        outputs = model(pixel_values=inputs["pixel_values"].to(self.device, torch.bfloat16))
        outputs.predicted_depth = outputs.predicted_depth.float()
        outputs.field_of_view = outputs.field_of_view.float()
        (result,) = processor.post_process_depth_estimation(
            outputs, target_sizes=[tuple(image.shape[:2])]
        )
        return result["predicted_depth"]


def prior_depths(
    images: torch.Tensor, predictor: DepthPredictor, cache_dir: str | Path | None = None
) -> torch.Tensor:
    """Prior depth ``(V, H, W)`` for images ``(V, H, W, 3)``, on the CPU."""
    depths = []
    for image in images:
        key = {
            "model_id": predictor.model_id,
            "settings": dict(predictor.settings),
            "image_digest": tensor_digest(image),
        }

        def compute(image: torch.Tensor = image) -> dict[str, np.ndarray]:
            return {"depth": predictor(image).float().cpu().numpy()}

        depths.append(torch.from_numpy(load_or_compute(cache_dir, "prior", key, compute)["depth"]))
    return torch.stack(depths)
