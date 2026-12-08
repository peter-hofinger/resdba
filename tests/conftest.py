"""Analytic synthetic scenes shared by the tests."""

from dataclasses import dataclass

import pytest
import torch

from resdba.cameras import Cameras, invert_se3, lift, pixel_grid, project, se3_exp, transform_points
from resdba.matches import Matches


@dataclass(frozen=True)
class Plane:
    """World plane ``normal . X = offset``, optionally clipped in world ``x``."""

    normal: tuple[float, float, float]
    offset: float
    color: tuple[float, float, float]
    x_range: tuple[float, float] = (-1e9, 1e9)


# A slanted wall behind a slanted foreground strip: two depth discontinuities.
PLANES = (
    Plane((0.08, -0.05, 1.0), 5.0, (0.1, 0.2, 0.9)),
    Plane((-0.12, 0.06, 1.0), 3.0, (0.9, 0.2, 0.1), (-0.7, 0.55)),
)


@dataclass(frozen=True)
class Scene:
    cameras: Cameras
    images: torch.Tensor
    depth: torch.Tensor

    @property
    def size(self) -> tuple[int, int, int]:
        return tuple(self.depth.shape)


def raycast(
    k: torch.Tensor, pose: torch.Tensor, uv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact z-depth and plane index along the camera rays through pixels ``(N, 2)``."""
    cam_to_world = invert_se3(pose)
    origin = cam_to_world[:3, 3]
    rays = lift(k, torch.ones_like(uv[:, 0]), uv) @ cam_to_world[:3, :3].mT
    depth = torch.full_like(uv[:, 0], torch.inf)
    index = torch.zeros(len(uv), dtype=torch.long)
    for i, plane in enumerate(PLANES):
        normal = uv.new_tensor(plane.normal)
        z = (plane.offset - normal @ origin) / (rays @ normal)
        x = origin[0] + z * rays[:, 0]
        hit = (z > 0) & (z < depth) & (x >= plane.x_range[0]) & (x <= plane.x_range[1])
        depth = torch.where(hit, z, depth)
        index[hit] = i
    return depth, index


def build_scene(views: int = 3, height: int = 48, width: int = 64, baseline: float = 0.45) -> Scene:
    focal = 0.9 * width
    k = torch.tensor(
        [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]], dtype=torch.float64
    )
    poses = []
    for view in range(views):
        shift = view - (views - 1) / 2
        center = torch.tensor([baseline * shift, 0.12 * (view % 2), 0.05 * view], dtype=k.dtype)
        # Toe the cameras in towards a point about four units ahead.
        yaw = -torch.atan(center[0] / 4.0)
        pitch = torch.atan(center[1] / 4.0)
        twist = torch.stack((pitch, yaw, yaw * 0, yaw * 0, yaw * 0, yaw * 0))
        cam_to_world = invert_se3(se3_exp(twist))
        cam_to_world[:3, 3] = center
        poses.append(invert_se3(cam_to_world))
    cameras = Cameras(k.repeat(views, 1, 1), torch.stack(poses))

    uv = pixel_grid(height, width, k).reshape(-1, 2)
    colors = k.new_tensor([plane.color for plane in PLANES])
    images, depths = [], []
    for view in range(views):
        depth, index = raycast(k, cameras.world_to_cam[view], uv)
        images.append(colors[index].reshape(height, width, 3))
        depths.append(depth.reshape(height, width))
    return Scene(cameras, torch.stack(images), torch.stack(depths))


def exact_matches(
    scene: Scene, stride: int = 2, precision: float = 4.0, pairs: list | None = None
) -> Matches:
    """Occlusion-aware ground-truth correspondences on a pixel stride grid."""
    views, height, width = scene.size
    k, pose = scene.cameras.k, scene.cameras.world_to_cam
    uv = pixel_grid(height, width, k)[::stride, ::stride].reshape(-1, 2)
    u, v = uv.long().unbind(-1)
    parts = []
    for i, j in pairs or [(i, j) for i in range(views) for j in range(views) if i != j]:
        world = transform_points(invert_se3(pose[i]), lift(k[i], scene.depth[i][v, u], uv))
        points = transform_points(pose[j], world)
        target = project(k[j], points)
        visible_depth, _ = raycast(k[j], pose[j], target)
        keep = ((visible_depth - points[:, 2]).abs() < 1e-6) & (points[:, 2] > 0)
        keep &= ((target >= 0) & (target <= target.new_tensor([width - 1, height - 1]))).all(-1)
        count = int(keep.sum())
        parts.append(
            (
                torch.full((count,), i),
                torch.full((count,), j),
                uv[keep].long(),
                target[keep],
                k.new_tensor([precision, 0.0, precision]).repeat(count, 1),
            )
        )
    return Matches(*(torch.cat(column) for column in zip(*parts, strict=True)))


@pytest.fixture(scope="session")
def make_scene() -> type:
    return build_scene


@pytest.fixture(scope="session")
def make_matches() -> type:
    return exact_matches
