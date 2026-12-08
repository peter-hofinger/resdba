"""Precision-weighted grid correspondences from RoMa v2, with an atomic cache."""

import hashlib
import json
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Protocol

import numpy as np
import torch

from resdba.cameras import (
    denormalize_pixels,
    normalize_pixels,
    pixel_grid,
    require,
    sample_bilinear,
)
from resdba.config import ResDBAConfig

CORRELATION_ROWS = 32


@dataclass(frozen=True)
class Matches:
    """``M`` directed correspondences from integer pixels of view ``i`` into view ``j``.

    Pixels are ``(u, v)``. ``precision`` stores ``(p00, p01, p11)`` of the 2 x 2
    inverse covariance of the target location, in pixels^-2.
    """

    view_i: torch.Tensor
    view_j: torch.Tensor
    uv_i: torch.Tensor
    uv_j: torch.Tensor
    precision: torch.Tensor

    def __post_init__(self) -> None:
        """Validate shapes, dtypes and positive-definite precisions."""
        count = len(self.view_i)
        for name in ("view_i", "view_j", "uv_i"):
            require(getattr(self, name).dtype == torch.long, f"{name} must be int64")
        require(self.view_i.shape == (count,), "view_i must be (M,)")
        require(self.view_j.shape == (count,), "view_j must be (M,)")
        require(self.uv_i.shape == (count, 2), "uv_i must be (M, 2)")
        require(self.uv_j.shape == (count, 2), "uv_j must be (M, 2)")
        require(self.precision.shape == (count, 3), "precision must be (M, 3)")
        require(torch.isfinite(self.uv_j).all(), "uv_j must be finite")
        require(torch.isfinite(self.precision).all(), "precision must be finite")
        require((self.view_i != self.view_j).all(), "a view cannot match itself")
        p00, p01, p11 = self.precision.double().unbind(-1)
        require((p00 > 0).all() and (p00 * p11 > p01 * p01).all(), "precision must be SPD")

    def __len__(self) -> int:
        """Return the number of correspondences."""
        return len(self.view_i)

    def check_bounds(self, views: int, height: int, width: int) -> None:
        """Require every index to fit a ``(views, height, width)`` problem."""
        indices = torch.stack((self.view_i, self.view_j))
        require(((indices >= 0) & (indices < views)).all(), "view index out of range")
        upper = self.uv_i.new_tensor([width, height])
        require(((self.uv_i >= 0) & (self.uv_i < upper)).all(), "source pixel out of range")

    def to(self, device: torch.device | str) -> "Matches":
        """Move all tensors to ``device``."""
        return Matches(*(getattr(self, field.name).to(device) for field in fields(self)))


@dataclass(frozen=True)
class DirectedWarp:
    """Dense prediction from image A to image B on an ``(h, w)`` grid over image A.

    ``warp`` holds normalized ``(x, y)`` positions in B, ``overlap`` lies in [0, 1]
    and ``precision`` is in pixels^-2 of the ``(h, w)`` grid laid over image B.
    """

    warp: torch.Tensor
    overlap: torch.Tensor
    precision: torch.Tensor


class DenseMatcher(Protocol):
    """A bidirectional dense matcher, identified for caching."""

    model_id: str
    settings: Mapping[str, object]

    def __call__(
        self, image_a: torch.Tensor, image_b: torch.Tensor
    ) -> tuple[DirectedWarp, DirectedWarp]:
        """Match two ``(H, W, 3)`` images, returning ``(A->B, B->A)``."""
        ...


def chunk_rows(correlate: Callable[..., torch.Tensor], rows: int) -> Callable[..., torch.Tensor]:
    """Evaluate RoMa v2's PyTorch local correlation a few image rows at a time.

    The correlation of a pixel depends only on its own source feature and warp, so
    the result is unchanged. ``feature1``, the searched image, stays whole.
    """

    def chunked(
        feature0: torch.Tensor,
        feature1: torch.Tensor,
        warp: torch.Tensor,
        local_window: torch.Tensor,
        batch: int,
        window: int,
        channels: int,
        radius: int,
        height: int,
        *rest: object,
    ) -> torch.Tensor:
        parts = [
            correlate(
                feature0[:, :, start : start + rows],
                feature1,
                warp[:, start : start + rows],
                local_window,
                batch,
                window,
                channels,
                radius,
                min(rows, height - start),
                *rest,
            )
            for start in range(0, height, rows)
        ]
        return torch.cat(parts, dim=2)

    return chunked


class RoMaV2Matcher:
    """RoMa v2 in its ``precise`` setting, loaded on first use.

    RoMa v2 picks its own device (CUDA when available).
    """

    model_id = "Parskatt/RoMaV2@95c9968:romav2.0.1.pt"
    settings: ClassVar[dict[str, object]] = {"setting": "precise"}

    @cached_property
    def model(self) -> torch.nn.Module:
        """The upstream model (needs the ``eval`` extra)."""
        from romav2 import RoMaV2, local_correlation

        # Without the compiled fused-local-corr extension, the unchunked PyTorch
        # fallback needs more than 10 GB of GPU memory in the precise setting.
        if local_correlation.local_corr is None:
            native = local_correlation.native_torch_local_corr
            local_correlation.native_torch_local_corr = chunk_rows(native, CORRELATION_ROWS)
        return RoMaV2(RoMaV2.Cfg(**self.settings))

    def __call__(
        self, image_a: torch.Tensor, image_b: torch.Tensor
    ) -> tuple[DirectedWarp, DirectedWarp]:
        """Match two ``(H, W, 3)`` images in [0, 1]."""
        model = self.model
        from romav2.device import device

        a, b = (image.permute(2, 0, 1)[None].float().to(device) for image in (image_a, image_b))
        preds = model.match(a, b)
        return tuple(
            DirectedWarp(
                preds[f"warp_{way}"][0],
                preds[f"overlap_{way}"][0, ..., 0],
                preds[f"precision_{way}"][0],
            )
            for way in ("AB", "BA")
        )


def clamp_precision(precision: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Clamp the eigenvalues of symmetric ``(p00, p01, p11)`` matrices in closed form."""
    p00, p01, p11 = precision.unbind(-1)
    mean, half = (p00 + p11) / 2, (p00 - p11) / 2
    radius = torch.hypot(half, p01)
    large = (mean + radius).clamp(low, high)
    small = (mean - radius).clamp(low, high)
    # Rebuild with the original eigenvectors, given by the double angle (cos, sin).
    isotropic = radius == 0
    divisor = torch.where(isotropic, torch.ones_like(radius), radius)
    cos = torch.where(isotropic, torch.ones_like(radius), half / divisor)
    sin = p01 / divisor
    center, spread = (large + small) / 2, (large - small) / 2
    return torch.stack((center + spread * cos, spread * sin, center - spread * cos), dim=-1)


def grid_correspondences(
    forward: DirectedWarp,
    backward: DirectedWarp,
    size: tuple[int, int],
    cfg: ResDBAConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Filter ``(uv_i, uv_j, precision)`` on the stride grid of ``(H, W)`` images."""
    height, width = size
    warp = forward.warp.double()
    grid_h, grid_w = warp.shape[:2]
    uv = pixel_grid(height, width, warp)[:: cfg.stride, :: cfg.stride].reshape(-1, 2)
    source = normalize_pixels(uv, height, width)
    target = sample_bilinear(warp.permute(2, 0, 1), source).T
    overlap = sample_bilinear(forward.overlap.double()[None], source)[0]
    back = sample_bilinear(backward.warp.double().permute(2, 0, 1), target).T
    cycle = torch.linalg.vector_norm(denormalize_pixels(back, height, width) - uv, dim=-1)
    keep = (overlap >= cfg.overlap_min) & (cycle <= cfg.cycle_max) & (target.abs() <= 1).all(-1)

    matrices = forward.precision.double().reshape(grid_h, grid_w, 4).permute(2, 0, 1)
    p00, p01, p10, p11 = sample_bilinear(matrices, source[keep])
    scale_u, scale_v = grid_w / width, grid_h / height
    pixel = torch.stack(
        (p00 * scale_u**2, (p01 + p10) / 2 * scale_u * scale_v, p11 * scale_v**2), dim=-1
    )
    return (
        uv[keep].long(),
        denormalize_pixels(target[keep], height, width),
        clamp_precision(pixel, cfg.precision_min, cfg.precision_max),
    )


def tensor_digest(tensor: torch.Tensor) -> str:
    """SHA-256 of a tensor's dtype, shape and bytes."""
    array = tensor.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256(f"{array.dtype}{array.shape}".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def load_or_compute(
    cache_dir: str | Path | None,
    name: str,
    key: Mapping[str, object],
    compute: Callable[[], dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Return cached arrays for ``key``, or compute and atomically store them."""
    if cache_dir is None:
        return compute()
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    path = Path(cache_dir) / f"{name}-{digest[:32]}.npz"
    if path.exists():
        with np.load(path) as stored:
            return dict(stored)
    arrays = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)  # noqa: SIM115
    temporary = Path(handle.name)
    try:
        with handle:
            np.savez(handle, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return arrays


def match_views(
    images: torch.Tensor,
    pairs: list[tuple[int, int]],
    cfg: ResDBAConfig,
    matcher: DenseMatcher,
    cache_dir: str | Path | None = None,
) -> Matches:
    """Match images ``(V, H, W, 3)`` in both directions of every covisible pair.

    Each undirected pair ``{i, j}`` is run through the matcher exactly once.
    """
    undirected = sorted({(min(pair), max(pair)) for pair in pairs})
    require(undirected, "no covisible view pairs to match")
    size = (images.shape[1], images.shape[2])

    def compute() -> dict[str, np.ndarray]:
        columns: dict[str, list[torch.Tensor]] = {field.name: [] for field in fields(Matches)}
        for a, b in undirected:
            ab, ba = matcher(images[a], images[b])
            for i, j, forward, backward in ((a, b, ab, ba), (b, a, ba, ab)):
                uv_i, uv_j, precision = grid_correspondences(forward, backward, size, cfg)
                columns["view_i"].append(torch.full_like(uv_i[:, 0], i))
                columns["view_j"].append(torch.full_like(uv_i[:, 0], j))
                columns["uv_i"].append(uv_i)
                columns["uv_j"].append(uv_j)
                columns["precision"].append(precision)
        return {name: torch.cat(parts).cpu().numpy() for name, parts in columns.items()}

    settings = {
        **matcher.settings,
        "stride": cfg.stride,
        "overlap_min": cfg.overlap_min,
        "cycle_max": cfg.cycle_max,
        "precision_min": cfg.precision_min,
        "precision_max": cfg.precision_max,
    }
    key = {
        "model_id": matcher.model_id,
        "settings": settings,
        "pairs": undirected,
        "image_digest": tensor_digest(images),
    }
    arrays = load_or_compute(cache_dir, "matches", key, compute)
    return Matches(**{name: torch.from_numpy(array) for name, array in arrays.items()})
