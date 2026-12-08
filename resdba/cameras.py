"""Pinhole cameras, SE(3), projection, lifting and covisibility.

Conventions: OpenCV camera frame (+x right, +y down, +z forward), integer pixel
centers, ``world_to_cam`` poses and camera z-depth.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional

Z_MIN = 1e-3
ROTATION_TOL = 1e-4
SMALL_ANGLE_SQ = 1e-6
STACK_NDIM = 3  # a stack of 2D maps or matrices
PIXEL_EDGE = 0.5  # half the footprint of a pixel around its integer center


def require(condition: object, message: str) -> None:
    """Raise ``ValueError`` unless a public-boundary contract holds."""
    if not condition:
        raise ValueError(message)


def require_depth(depth: torch.Tensor, name: str, shape: tuple[int, ...] | None = None) -> None:
    """Check that ``depth`` is a finite, positive ``(V, H, W)`` floating tensor."""
    require(
        depth.ndim == STACK_NDIM and depth.is_floating_point(), f"{name} must be (V, H, W) floating"
    )
    require(shape is None or depth.shape == shape, f"{name} must have shape {shape}")
    require(torch.isfinite(depth).all() and (depth > 0).all(), f"{name} must be finite and > 0")


@dataclass(frozen=True)
class Cameras:
    """``V`` pinhole cameras: intrinsics ``(V, 3, 3)`` and poses ``(V, 4, 4)``."""

    k: torch.Tensor
    world_to_cam: torch.Tensor

    def __post_init__(self) -> None:
        """Validate intrinsics and rigid poses."""
        k, pose = self.k, self.world_to_cam
        require(k.ndim == STACK_NDIM and k.shape[1:] == (3, 3), "k must be (V, 3, 3)")
        require(pose.shape == (len(k), 4, 4), "world_to_cam must be (V, 4, 4)")
        require(k.is_floating_point() and pose.is_floating_point(), "cameras must be floating")
        require(torch.isfinite(k).all() and torch.isfinite(pose).all(), "cameras must be finite")
        require((k[:, 0, 0] > 0).all() and (k[:, 1, 1] > 0).all(), "focal lengths must be > 0")
        bottom = k.new_tensor([0.0, 0.0, 1.0])
        require((k[:, 1, 0] == 0).all() and (k[:, 2] == bottom).all(), "k must be upper triangular")
        require((pose[:, 3] == pose.new_tensor([0.0, 0.0, 0.0, 1.0])).all(), "invalid pose row")
        rotation = pose[:, :3, :3]
        identity = torch.eye(3, dtype=pose.dtype, device=pose.device)
        error = (rotation @ rotation.mT - identity).abs().max()
        require(error < ROTATION_TOL, "rotations must be orthonormal")
        require((torch.linalg.det(rotation.double()) > 0).all(), "rotations must be proper")


def skew(vector: torch.Tensor) -> torch.Tensor:
    """Cross-product matrices ``(..., 3, 3)`` of vectors ``(..., 3)``."""
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    rows = (zero, -z, y, z, zero, -x, -y, x, zero)
    return torch.stack(rows, dim=-1).reshape(*vector.shape[:-1], 3, 3)


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """Exponential map of twists ``[wx, wy, wz, vx, vy, vz]`` to ``(..., 4, 4)``."""
    omega, v = xi[..., :3], xi[..., 3:]
    angle_sq = (omega * omega).sum(-1)[..., None, None]
    small = angle_sq < SMALL_ANGLE_SQ
    safe_sq = torch.where(small, torch.ones_like(angle_sq), angle_sq)
    angle = safe_sq.sqrt()
    a = torch.where(small, 1 - angle_sq / 6, angle.sin() / angle)
    b = torch.where(small, 0.5 - angle_sq / 24, 2 * (angle / 2).sin() ** 2 / safe_sq)
    c = torch.where(small, 1 / 6 - angle_sq / 120, (angle - angle.sin()) / (safe_sq * angle))
    hat = skew(omega)
    hat_sq = hat @ hat
    identity = torch.eye(3, dtype=xi.dtype, device=xi.device)
    transform = torch.eye(4, dtype=xi.dtype, device=xi.device).repeat(*xi.shape[:-1], 1, 1)
    transform[..., :3, :3] = identity + a * hat + b * hat_sq
    translation = (identity + b * hat + c * hat_sq) @ v[..., None]
    transform[..., :3, 3] = translation[..., 0]
    return transform


def invert_se3(transform: torch.Tensor) -> torch.Tensor:
    """Invert rigid transforms ``(..., 4, 4)``."""
    rotation = transform[..., :3, :3].mT
    inverse = transform.clone()
    inverse[..., :3, :3] = rotation
    inverse[..., :3, 3] = -(rotation @ transform[..., :3, 3:])[..., 0]
    return inverse


def transform_points(transform: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Apply one ``(4, 4)`` rigid transform to points ``(..., 3)``."""
    return points @ transform[:3, :3].mT + transform[:3, 3]


def pixel_grid(height: int, width: int, like: torch.Tensor) -> torch.Tensor:
    """Integer pixel centers ``(H, W, 2)`` as ``(u, v)``, matching ``like``."""
    v, u = torch.meshgrid(
        torch.arange(height, dtype=like.dtype, device=like.device),
        torch.arange(width, dtype=like.dtype, device=like.device),
        indexing="ij",
    )
    return torch.stack((u, v), dim=-1)


def normalize_pixels(uv: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Map pixel coordinates to ``[-1, 1]`` (``align_corners=False``)."""
    return (uv + 0.5) / uv.new_tensor([width, height]) * 2 - 1


def denormalize_pixels(grid: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Inverse of :func:`normalize_pixels`."""
    return (grid + 1) / 2 * grid.new_tensor([width, height]) - 0.5


def sample_bilinear(maps: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Sample maps ``(C, H, W)`` at normalized points ``(N, 2)``, giving ``(C, N)``."""
    samples = functional.grid_sample(
        maps[None],
        grid[None, None].to(maps.dtype),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return samples[0, :, 0]


def lift(k: torch.Tensor, depth: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Camera-frame points ``(..., 3)`` from z-depth ``(...)`` at pixels ``(..., 2)``."""
    homogeneous = torch.cat((uv, torch.ones_like(uv[..., :1])), dim=-1)
    rays = torch.linalg.solve_triangular(k, homogeneous[..., None], upper=True)[..., 0]
    return depth[..., None] * rays


def project(k: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Pixels ``(..., 2)`` of camera-frame points, with z floored at ``Z_MIN``."""
    normalized = points[..., :2] / points[..., 2:].clamp_min(Z_MIN)
    return (k[..., :2, :2] @ normalized[..., None])[..., 0] + k[..., :2, 2]


def covisibility(depth: torch.Tensor, cameras: Cameras, depth_tol: float) -> torch.Tensor:
    """Directed ``(V, V)`` fractions of view ``i`` pixels consistently seen by view ``j``."""
    views, height, width = depth.shape
    uv = pixel_grid(height, width, depth).reshape(-1, 2)
    k = cameras.k.to(depth)
    pose = cameras.world_to_cam.to(depth)
    cam_to_world = invert_se3(pose)
    fractions = depth.new_zeros(views, views)
    upper = uv.new_tensor([width, height]) - PIXEL_EDGE
    for i in range(views):
        world = transform_points(cam_to_world[i], lift(k[i], depth[i].reshape(-1), uv))
        for j in range(views):
            if i == j:
                continue
            points = transform_points(pose[j], world)
            target = project(k[j], points)
            z = points[:, 2]
            inside = (z > Z_MIN) & ((target >= -PIXEL_EDGE) & (target <= upper)).all(-1)
            other = sample_bilinear(depth[j : j + 1], normalize_pixels(target, height, width))[0]
            consistent = (z.clamp_min(Z_MIN).log() - other.log()).abs() < depth_tol
            fractions[i, j] = (inside & consistent).to(depth.dtype).mean()
    return fractions


def covisible_pairs(
    depth: torch.Tensor, cameras: Cameras, depth_tol: float, min_fraction: float
) -> list[tuple[int, int]]:
    """Directed pairs ``(i, j)`` whose covisible fraction reaches ``min_fraction``."""
    fractions = covisibility(depth, cameras, depth_tol)
    keep = fractions >= min_fraction
    keep.fill_diagonal_(fill_value=False)
    return [(i, j) for i, j in keep.nonzero().tolist()]
