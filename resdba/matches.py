"""Correspondences and how they are read from dense two-way warps."""

from collections.abc import Iterator
from dataclasses import dataclass, fields

import torch
from torch.nn import functional

from resdba.cameras import denormalize_pixels, normalize_pixels, require
from resdba.config import ResDBAConfig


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


def read(maps: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """Sample ``(B, h, w, C)`` bilinearly at normalized ``(B, N, 2)``, giving ``(B, N, C)``."""
    out = functional.grid_sample(
        maps.permute(0, 3, 1, 2),
        at[:, None],
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return out[:, :, 0].mT


def consistent_matches(
    decoded: Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    size: tuple[int, int],
    cfg: ResDBAConfig,
) -> Matches:
    """Read every batch on a pixel grid and keep what survives the round trip.

    A match needs overlap, a target inside the image, and to return within ``cycle_max``
    pixels of where it started when the other direction's warp is applied to it.
    """
    height, width = size
    parts = []
    for directed, warp, overlap, precision in decoded:
        device, half = warp.device, len(warp) // 2
        first = cfg.stride // 2
        v, u = torch.meshgrid(
            torch.arange(first, height, cfg.stride, device=device),
            torch.arange(first, width, cfg.stride, device=device),
            indexing="ij",
        )
        uv = torch.stack((u, v), dim=-1).reshape(-1, 2)
        start = normalize_pixels(uv.float(), height, width).expand(len(warp), -1, -1)
        maps = torch.cat((warp, overlap[..., None], precision), dim=-1).float()
        found = read(maps, start)
        target = found[..., :2]
        back = read(maps[..., :2].roll(half, 0), target)
        cycle = (denormalize_pixels(back, height, width) - uv).norm(dim=-1)
        keep = (found[..., 2] >= cfg.overlap_min) & (cycle <= cfg.cycle_max)
        keep &= (target.abs() <= 1).all(-1)
        row, point = keep.nonzero().unbind(1)
        p00, p01, p11 = found[row, point, 3:].double().unbind(-1)
        along, down = 1 / width, 1 / height
        scaled = torch.stack((p00 * along**2, p01 * along * down, p11 * down**2), dim=-1)
        parts.append(
            (
                directed[row, 0],
                directed[row, 1],
                uv[point],
                denormalize_pixels(target[row, point].double(), height, width),
                clamp_precision(scaled, cfg.precision_min, cfg.precision_max),
            )
        )
    return Matches(*(torch.cat(column) for column in zip(*parts, strict=True)))
