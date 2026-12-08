import itertools
import math

import pytest
import torch

from resdba import schur_ba
from resdba.cameras import Cameras, invert_se3, se3_exp
from resdba.config import ResDBAConfig
from resdba.matches import Matches
from resdba.schur_ba import (
    Observations,
    SparseProblem,
    robust_cost,
    robust_weight,
    sparse_bundle_adjust,
)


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
    observations = Observations.build(cameras.k, matches, depth.shape[1:])
    pose = cameras.world_to_cam
    log_depth = depth.reshape(-1)[observations.pixel].log()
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
    observations = Observations.build(cameras.k, matches, depth.shape[1:])
    log_depth = depth.reshape(-1)[observations.pixel].log()
    residual, behind = observations.residuals(pose, log_depth)
    _, j_depth, j_i, j_j = observations.jacobians(pose, log_depth)
    into_turned = observations.view_j == 1
    assert behind[into_turned].all()
    assert torch.isfinite(residual).all()
    assert j_depth[into_turned].abs().max() == 0
    assert j_i[into_turned].abs().max() == 0
    assert j_j[into_turned].abs().max() == 0


@pytest.mark.parametrize("damping", [1e-7, 1e-3, 10.0])
def test_schur_step_matches_the_dense_solve(
    make_scene: type, make_matches: type, damping: float
) -> None:
    cameras, depth, matches = noisy_problem(make_scene, make_matches, (3.0, 0.8, 1.5))
    cfg = ResDBAConfig()
    problem = SparseProblem(cameras, depth, matches, cfg)
    pose = cameras.world_to_cam
    delta = 0.03 * random(len(problem.pixels), seed=3)
    step_c, step_d = problem.solve(problem.linearize(pose, delta), damping)

    # Rebuild the whole system independently as one dense, weighted Jacobian.
    observations, views, points = problem.observations, len(depth), len(problem.pixels)
    count = len(matches)
    residual, j_depth, j_i, j_j = observations.jacobians(
        pose, (problem.log_depth0 + delta)[problem.point]
    )
    p00, p01, p11 = matches.precision.unbind(-1)
    precision = torch.stack((p00, p01, p01, p11), dim=-1).reshape(-1, 2, 2)
    s = torch.einsum("mi,mij,mj->m", residual, precision, residual)
    root = torch.linalg.cholesky(robust_weight(s, cfg.c_reproj)[:, None, None] * precision).mT

    jacobian = torch.zeros(2 * count + points, 6 * views + points, dtype=torch.float64)
    target = torch.zeros(2 * count + points, dtype=torch.float64)
    for m in range(count):
        rows = slice(2 * m, 2 * m + 2)
        i, j = int(matches.view_i[m]), int(matches.view_j[m])
        jacobian[rows, 6 * i : 6 * i + 6] = root[m] @ j_i[m]
        jacobian[rows, 6 * j : 6 * j + 6] = root[m] @ j_j[m]
        jacobian[rows, 6 * views + problem.point[m]] = root[m] @ j_depth[m]
        target[rows] = root[m] @ residual[m]
    anchor = robust_weight((delta / cfg.sigma_anchor) ** 2, cfg.c_reproj) / cfg.sigma_anchor**2
    jacobian[2 * count :, 6 * views :] = torch.diag(anchor.sqrt())
    target[2 * count :] = anchor.sqrt() * delta

    hessian = jacobian.T @ jacobian
    gradient = jacobian.T @ target
    diagonal = hessian.diagonal()
    damped = hessian.clone()
    damped.diagonal()[: 6 * views] += damping * diagonal[: 6 * views] + 1e-6 + 1e-9
    damped.diagonal()[6 * views :] = diagonal[6 * views :] * (1 + damping) + 1e-6
    dense = torch.zeros_like(gradient)
    dense[6:] = torch.linalg.solve(damped[6:, 6:], -gradient[6:])

    assert step_c[0].abs().max() == 0
    full = torch.cat((step_c.reshape(-1), step_d))
    assert relative_error(full, dense) < 1e-10


def test_chunked_accumulation_is_exact(
    make_scene: type, make_matches: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    cameras, depth, matches = noisy_problem(make_scene, make_matches, (3.0, 0.8, 1.5))
    problem = SparseProblem(cameras, depth, matches, ResDBAConfig())
    pose = cameras.world_to_cam
    delta = 0.03 * random(len(problem.pixels), seed=3)
    whole = problem.linearize(pose, delta), problem.energy(pose, delta)
    monkeypatch.setattr(schur_ba, "CHUNK", 7)
    split = problem.linearize(pose, delta), problem.energy(pose, delta)
    for name in ("h_cc", "g_c", "h_dd", "g_d", "couple_i", "couple_j"):
        expected = getattr(whole[0], name)
        assert (getattr(split[0], name) - expected).abs().max() <= 1e-12 * expected.abs().max()
    assert split[1] == pytest.approx(whole[1], rel=1e-12)


def test_recovers_poses_and_depths(make_scene: type, make_matches: type) -> None:
    scene = make_scene(views=4, height=96, width=128, baseline=0.6)
    matches = make_matches(scene, stride=2)
    truth = scene.cameras.world_to_cam
    corrupted = perturbed_poses(scene.cameras, math.radians(1.5), 0.08)
    noise = 0.03 * random(*scene.depth.shape, seed=4)
    # Zero-mean log noise: the anchor cannot undo a global depth-scale bias.
    noise -= noise.mean()
    depth = scene.depth * noise.exp()

    result = sparse_bundle_adjust(corrupted, depth, matches, ResDBAConfig())

    assert len(result.energy) > 2
    assert all(b < a for a, b in itertools.pairwise(result.energy))
    assert result.energy[-1] < 0.2 * result.energy[0]
    assert torch.equal(result.world_to_cam[0], truth[0])

    centers = invert_se3(truth)[:, :3, 3]
    baseline = torch.pdist(centers).mean()
    center_error = (invert_se3(result.world_to_cam)[:, :3, 3] - centers).norm(dim=-1)
    initial_error = (invert_se3(corrupted.world_to_cam)[:, :3, 3] - centers).norm(dim=-1)
    assert initial_error.max() > 0.05 * baseline
    assert center_error.max() < 0.01 * baseline

    delta_rotation = result.world_to_cam[:, :3, :3] @ truth[:, :3, :3].mT
    cosine = (delta_rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    assert torch.rad2deg(torch.arccos(cosine.clamp(-1, 1))).max() < 0.1

    matched = torch.zeros(scene.depth.numel(), dtype=torch.bool)
    matched[Observations.build(scene.cameras.k, matches, scene.depth.shape[1:]).pixel] = True
    matched = matched.reshape(scene.depth.shape)
    before = (depth / scene.depth - 1).abs()[matched].median()
    after = (result.depth / scene.depth - 1).abs()[matched].median()
    assert before > 0.015
    assert after < 0.01
    assert torch.equal(result.depth[~matched], depth[~matched])
