"""The reprojection error, its derivatives and the robust kernel."""

import math

import pytest
import torch

from resdba.cameras import Cameras, se3_exp
from resdba.matches import Matches
from resdba.reprojection import Observations, robust_cost, robust_weight


def random(*shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


def perturbed_poses(cameras: Cameras, rotation: float, translation: float) -> Cameras:
    twist = random(len(cameras.k), 6, seed=7)
    twist[:, :3] *= rotation / twist[:, :3].norm(dim=-1, keepdim=True)
    twist[:, 3:] *= translation / twist[:, 3:].norm(dim=-1, keepdim=True)
    twist[0] = 0
    return Cameras(cameras.k, se3_exp(twist) @ cameras.world_to_cam)


def noisy_problem(make_scene: type, make_matches: type, matched_precision: tuple) -> tuple:
    """Build a small, anisotropically weighted problem away from its optimum."""
    scene = make_scene(views=3, height=16, width=20)
    matches = make_matches(scene, stride=4)
    precision = matches.precision.new_tensor(matched_precision).expand(len(matches), 3)
    matches = Matches(
        matches.view_i,
        matches.view_j,
        matches.uv_i,
        matches.uv_j + 0.7 * random(len(matches), 2, seed=1),
        precision,
    )
    cameras = perturbed_poses(scene.cameras, 0.03, 0.06)
    depth = scene.depth * (0.05 * random(*scene.depth.shape, seed=2)).exp()
    return cameras, depth, matches


def test_robust_weight_is_twice_the_cost_derivative() -> None:
    s = torch.linspace(0.1, 50, 20, dtype=torch.float64, requires_grad=True)
    (gradient,) = torch.autograd.grad(robust_cost(s, 3.0).sum(), s)
    torch.testing.assert_close(2 * gradient, robust_weight(s, 3.0).detach(), atol=1e-14, rtol=0)
    assert float(robust_cost(s.new_tensor(1e-8), 3.0)) == pytest.approx(0.5e-8, rel=1e-6)


def relative_error(analytic: torch.Tensor, numeric: torch.Tensor) -> float:
    return float((analytic - numeric).abs().max() / numeric.abs().max())


def test_analytic_jacobians_match_central_differences(make_scene: type, make_matches: type) -> None:
    cameras, depth, matches = noisy_problem(make_scene, make_matches, (3.0, 0.8, 1.5))
    observations = Observations.build(cameras.k, matches)
    pose = cameras.world_to_cam
    log_depth = depth[matches.view_i, matches.uv_i[:, 1], matches.uv_i[:, 0]].log()
    _, j_depth, j_i, j_j = observations.jacobians(pose, log_depth)

    step = 1e-6
    numeric = (
        observations.residuals(pose, log_depth + step)[0]
        - observations.residuals(pose, log_depth - step)[0]
    ) / (2 * step)
    assert relative_error(j_depth, numeric) < 1e-5

    for view in range(len(pose)):
        columns = []
        for axis in range(6):
            twist = torch.zeros(6, dtype=torch.float64)
            twist[axis] = step
            plus, minus = pose.clone(), pose.clone()
            plus[view] = se3_exp(twist) @ pose[view]
            minus[view] = se3_exp(-twist) @ pose[view]
            columns.append(
                (
                    observations.residuals(plus, log_depth)[0]
                    - observations.residuals(minus, log_depth)[0]
                )
                / (2 * step)
            )
        numeric = torch.stack(columns, dim=-1)
        as_source = observations.view_i == view
        as_target = observations.view_j == view
        assert relative_error(j_i[as_source], numeric[as_source]) < 1e-5
        assert relative_error(j_j[as_target], numeric[as_target]) < 1e-5
        untouched = ~(as_source | as_target)
        assert numeric[untouched].abs().max() == 0


def test_behind_camera_observations_have_no_linear_weight(
    make_scene: type, make_matches: type
) -> None:
    cameras, depth, matches = noisy_problem(make_scene, make_matches, (1.0, 0.0, 1.0))
    pose = cameras.world_to_cam.clone()
    turn = torch.tensor([0.0, math.pi, 0, 0, 0, 0], dtype=torch.float64)
    pose[1] = se3_exp(turn) @ pose[1]
    observations = Observations.build(cameras.k, matches)
    log_depth = depth[matches.view_i, matches.uv_i[:, 1], matches.uv_i[:, 0]].log()
    residual, behind = observations.residuals(pose, log_depth)
    _, j_depth, j_i, j_j = observations.jacobians(pose, log_depth)
    into_turned = observations.view_j == 1
    assert behind[into_turned].all()
    assert torch.isfinite(residual).all()
    assert j_depth[into_turned].abs().max() == 0
    assert j_i[into_turned].abs().max() == 0
    assert j_j[into_turned].abs().max() == 0
