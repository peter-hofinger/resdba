import pytest
import torch
from torch.nn import functional

from resdba.cameras import (
    Cameras,
    invert_se3,
    lift,
    normalize_pixels,
    pixel_grid,
    project,
    se3_exp,
    skew,
)


def random_twists(count: int, scale: float) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return scale * torch.randn(count, 6, generator=generator, dtype=torch.float64)


@pytest.mark.parametrize("scale", [1e-9, 5e-4, 0.3, 2.0])
def test_se3_exp_round_trip_and_orthogonality(scale: float) -> None:
    twists = random_twists(16, scale)
    transform = se3_exp(twists)
    identity = torch.eye(4, dtype=torch.float64).expand(16, 4, 4)
    rotation = transform[:, :3, :3]
    torch.testing.assert_close(transform @ se3_exp(-twists), identity, atol=1e-12, rtol=0)
    torch.testing.assert_close(transform @ invert_se3(transform), identity, atol=1e-12, rtol=0)
    torch.testing.assert_close(rotation @ rotation.mT, identity[:, :3, :3], atol=1e-12, rtol=0)
    assert (torch.linalg.det(rotation) > 0).all()


@pytest.mark.parametrize("scale", [1e-4, 1.0])
def test_se3_exp_matches_matrix_exponential_rotation_first(scale: float) -> None:
    twists = random_twists(8, scale)
    generator = torch.zeros(8, 4, 4, dtype=torch.float64)
    generator[:, :3, :3] = skew(twists[:, :3])
    generator[:, :3, 3] = twists[:, 3:]
    torch.testing.assert_close(
        se3_exp(twists), torch.linalg.matrix_exp(generator), atol=1e-12, rtol=0
    )


def test_lift_project_identity() -> None:
    k = torch.tensor([[50.0, 0.3, 15.5], [0, 55.0, 11.5], [0, 0, 1]], dtype=torch.float64)
    uv = pixel_grid(24, 32, k)
    depth = 1 + torch.rand(24, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    points = lift(k, depth, uv)
    torch.testing.assert_close(points[..., 2], depth, atol=1e-14, rtol=0)
    torch.testing.assert_close(project(k, points), uv, atol=1e-12, rtol=0)


def test_normalized_pixels_sample_integer_centers_exactly() -> None:
    values = torch.arange(30, dtype=torch.float64).reshape(1, 1, 5, 6)
    at = normalize_pixels(pixel_grid(5, 6, values), 5, 6)
    sampled = functional.grid_sample(values, at[None], align_corners=False)
    torch.testing.assert_close(sampled, values, atol=1e-12, rtol=0)


def mirrored_cameras(offset: float) -> Cameras:
    k = torch.tensor([[40.0, 0, 31.5], [0, 40.0, 23.5], [0, 0, 1]], dtype=torch.float64)
    poses = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    poses[0, 0, 3] = offset
    poses[1, 0, 3] = -offset
    return Cameras(k.repeat(2, 1, 1), poses)


def test_cameras_reject_invalid_matrices() -> None:
    good = mirrored_cameras(0.5)
    scaled = good.world_to_cam.clone()
    scaled[0, :3, :3] *= 1.01
    reflected = good.world_to_cam.clone()
    reflected[0, 0, 0] = -1
    bad_k = good.k.clone()
    bad_k[0, 0, 0] = 0
    for k, pose in ((good.k, scaled), (good.k, reflected), (bad_k, good.world_to_cam)):
        with pytest.raises(ValueError, match=r"rotations|focal"):
            Cameras(k, pose)
