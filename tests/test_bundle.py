"""The coarse joint solver: interpolation, derivatives and known answers."""

import math
from dataclasses import replace

import pytest
import torch

from resdba import ResDBAConfig, reprojection
from resdba.bundle import BundleProblem, Knots, bundle_adjust
from resdba.cameras import Cameras, se3_exp

CFG = ResDBAConfig(
    grid=8,
    stride=2,
    match_weight=1.0,
    sigma_pose=1e3,
    sigma_anchor=1e3,
    sigma_center=0.03,
    c_start=3.0,
    c_anchor=3.0,
    optimize_intrinsics=False,
    rel_tol=1e-12,
    gn_iters=15,
)


@pytest.fixture(scope="module")
def scene(make_scene: type) -> object:
    return make_scene(views=3, height=48, width=64)


def wrong(scene: object, degrees: float = 1.0, shift: float = 0.04) -> Cameras:
    generator = torch.Generator().manual_seed(0)
    twist = torch.randn(len(scene.depth), 6, generator=generator, dtype=torch.float64)
    twist[:, :3] *= math.radians(degrees) / twist[:, :3].norm(dim=-1, keepdim=True)
    twist[:, 3:] *= shift / twist[:, 3:].norm(dim=-1, keepdim=True)
    twist[0] = 0
    return Cameras(scene.cameras.k, se3_exp(twist) @ scene.cameras.world_to_cam)


def test_interpolation_reproduces_constants_and_stays_on_its_side_of_an_edge(
    scene: object,
) -> None:
    knots = Knots.build(scene.depth.log(), 8, 0.05)
    ones = torch.ones_like(knots.at_knot)
    torch.testing.assert_close(knots.expand(0.3 * ones), 0.3 * torch.ones_like(scene.depth))
    near = scene.images[..., 0] > 0.5  # the foreground strip
    at_near = knots.at_knot < math.log(4.0)
    spread = knots.expand(at_near.double())
    # A pixel whose four knots all lie on the other side can only follow them.
    assert spread[near].median() > 0.99
    assert spread[~near].median() < 0.01
    assert ((spread > 0.1) & (spread < 0.9)).double().mean() < 0.02


def test_stiffness_is_the_laplacian_of_a_uniform_image(scene: object) -> None:
    flat = torch.full_like(scene.images, 0.5)
    knots = Knots.build(scene.depth.log(), 8, 0.05)
    stiff = knots.stiffness(flat, 0.05)
    rows, cols = knots.shape
    assert stiff.shape == (3, rows * cols, rows * cols)
    torch.testing.assert_close(stiff, stiff.mT)
    torch.testing.assert_close(stiff.sum(-1), torch.zeros(3, rows * cols, dtype=torch.double))
    ramp = torch.arange(cols, dtype=torch.double).expand(rows, cols).flatten()
    # One unit across every horizontal knot edge.
    torch.testing.assert_close(ramp @ stiff[0] @ ramp, ramp.new_tensor(rows * (cols - 1.0)))
    edged = knots.stiffness(scene.images, 0.05)
    assert edged[0].diagonal().sum() < 0.95 * stiff[0].diagonal().sum()


def test_step_solves_the_normal_equations(scene: object, make_matches: type) -> None:
    """The gradient of the quadratic model vanishes at the step: check by autograd."""
    matches = make_matches(scene, stride=4)
    cfg = replace(CFG, sigma_anchor=0.04, sigma_pose=0.1, c_anchor=1e6, optimize_intrinsics=True)
    cameras = wrong(scene)
    problem = BundleProblem(scene.images, cameras, scene.depth, matches, cfg)
    pose = problem.home
    generator = torch.Generator().manual_seed(1)
    x = 0.01 * torch.randn(problem.knots.at_knot.shape, generator=generator, dtype=torch.double)
    lens = torch.tensor([0.01, 0.4, -0.3], dtype=torch.double)
    shift, change, bend = problem.step(pose, x, lens, 1e6)

    def rows(xi: torch.Tensor, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """All whitened residuals of E, so that E = |rows|^2 / 2 without robustness."""
        moved = torch.cat((pose[:1], se3_exp(xi) @ pose[1:]))
        log_depth = problem.log_depth + problem.at_match.read(z)
        error, _ = problem.seen(c).residuals(moved, log_depth)
        match = (problem.observations.whitener @ error[..., None]).flatten()
        gap = problem.at_pixel.read(z) * problem.area**0.5 / cfg.sigma_anchor
        values, vectors = torch.linalg.eigh(problem.stiffness)
        smooth = values.clamp_min(0).sqrt() * (vectors.mT @ z[..., None])[..., 0]
        prior = (problem.trust.sqrt() * problem.drift(moved)).flatten()
        return torch.cat((match, gap, smooth.flatten(), prior, problem.lens_trust.sqrt() * c))

    still = torch.zeros(2, 6, dtype=torch.double)
    autodiff = torch.autograd.functional
    value, moved = autodiff.jvp(rows, (still, x, lens), (shift[1:], change, bend))
    at_step, at_start = (autodiff.vjp(rows, (still, x, lens), y)[1] for y in (value + moved, value))
    for residual, start in zip(at_step, at_start, strict=True):
        assert residual.abs().max() < 1e-5 * start.abs().max()
    torch.testing.assert_close(
        problem.energy(pose, x, lens, 1e6)[0], float(value.square().sum() / 2), rtol=1e-6, atol=0
    )


def test_recovers_corrupted_cameras_and_a_smooth_depth_error(
    scene: object, make_matches: type
) -> None:
    views, height, width = scene.size
    matches = make_matches(scene, stride=2)
    phase = torch.arange(views, dtype=torch.double)[:, None, None]
    u = torch.arange(width, dtype=torch.double) / width
    v = torch.arange(height, dtype=torch.double)[:, None] / height
    error = 0.04 * torch.sin(math.pi * u + phase) * torch.cos(math.pi * v / 2)
    depth = scene.depth * error.exp()
    start = wrong(scene)
    cfg = replace(CFG, sigma_smooth=10.0)
    result = bundle_adjust(scene.images, start, depth, matches, cfg)
    assert all(b < a for a, b in zip(result.energy, result.energy[1:], strict=False))
    assert result.energy[-1] < 1e-3 * result.energy[0]

    def off(log_depth: torch.Tensor) -> torch.Tensor:
        gap = (log_depth - scene.depth.log()).reshape(-1)
        return (gap - gap.median()).abs().median()

    assert off(result.depth.log()) < 0.1 * off(depth.log())
    scale = (result.depth.log() - scene.depth.log()).median().exp()

    def turn(pose: torch.Tensor) -> torch.Tensor:
        gap = pose[:, :3, :3] @ scene.cameras.world_to_cam[:, :3, :3].mT
        return (gap - torch.eye(3, dtype=torch.double)).flatten(1).norm(dim=-1).max()

    assert turn(result.cameras.world_to_cam) < 0.1 * turn(start.world_to_cam)
    truth = scene.cameras.world_to_cam
    origin = truth @ torch.linalg.inv(truth[0])
    found = result.cameras.world_to_cam @ torch.linalg.inv(result.cameras.world_to_cam[0])
    torch.testing.assert_close(found[:, :3, 3] / scale, origin[:, :3, 3], atol=0.01, rtol=0)


def test_exact_input_is_a_fixed_point_and_scale_passes_through(
    scene: object, make_matches: type
) -> None:
    matches = make_matches(scene, stride=4)
    cfg = replace(CFG, sigma_anchor=0.04, sigma_pose=0.003)
    still = bundle_adjust(scene.images, scene.cameras, scene.depth, matches, cfg)
    torch.testing.assert_close(still.depth, scene.depth, rtol=1e-6, atol=0)
    start = wrong(scene)
    bumped = scene.depth * 1.02
    one = bundle_adjust(scene.images, start, bumped, matches, cfg)
    pose = start.world_to_cam.clone()
    pose[:, :3, 3] *= 7.0
    seven = bundle_adjust(scene.images, Cameras(start.k, pose), 7.0 * bumped, matches, cfg)
    torch.testing.assert_close(seven.depth, 7.0 * one.depth, rtol=1e-6, atol=0)


def test_false_matches_behind_a_camera_do_not_stop_the_solver(
    scene: object, make_matches: type
) -> None:
    good = make_matches(scene, stride=4)
    away = scene.cameras.world_to_cam.clone()
    away[2] = torch.diag(away.new_tensor([-1, 1, -1, 1])) @ away[2]  # turned by 180 degrees
    cameras = Cameras(scene.cameras.k, away)
    false = (good.view_i == 2) | (good.view_j == 2)
    assert false.double().mean() > CFG.behind_max
    depth = scene.depth.clone()
    depth[:2] *= torch.tensor([0.98, 1.02], dtype=depth.dtype)[:, None, None]
    result = bundle_adjust(scene.images, cameras, depth, good, CFG)
    assert len(result.energy) > 1
    assert result.energy[-1] < result.energy[0]


def test_accumulating_in_chunks_is_exact(
    scene: object, make_matches: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    matches = make_matches(scene, stride=4)
    problem = BundleProblem(scene.images, wrong(scene), scene.depth, matches, CFG)
    x = torch.full_like(problem.knots.at_knot, 0.01)
    lens = torch.zeros(3, dtype=torch.double)
    whole = (
        *problem.step(problem.home, x, lens, 3.0),
        problem.energy(problem.home, x, lens, 3.0)[0],
    )
    monkeypatch.setattr(reprojection, "CHUNK", 100)
    parts = (
        *problem.step(problem.home, x, lens, 3.0),
        problem.energy(problem.home, x, lens, 3.0)[0],
    )
    assert len(matches) > 300
    for a, b in zip(whole, parts, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)


def test_recovers_a_wrong_focal_length_and_principal_point(
    make_scene: type, make_matches: type
) -> None:
    """2 % of focal length and 15 px of 504 (2 px of 64), with poses and depth, are found."""
    scene = make_scene(views=5, height=48, width=64)
    matches = make_matches(scene, stride=2)
    k = scene.cameras.k.clone()
    k[:, 0, 0] *= 1.02
    k[:, 1, 1] *= 1.02
    k[:, 0, 2] += 1.9
    k[:, 1, 2] -= 1.0
    start = Cameras(k, wrong(scene).world_to_cam)
    cfg = replace(CFG, sigma_smooth=10.0, sigma_anchor=0.5, optimize_intrinsics=True, gn_iters=40)
    out = bundle_adjust(scene.images, start, scene.depth * 1.01, matches, cfg)
    off = (out.cameras.k - scene.cameras.k).abs()[0]
    assert off[0, 0] < 0.2 * 0.02 * scene.cameras.k[0, 0, 0]
    assert off[:2, 2].max() < 0.3
    fixed = bundle_adjust(
        scene.images, start, scene.depth * 1.01, matches, replace(cfg, optimize_intrinsics=False)
    )
    assert out.energy[-1] < 0.1 * fixed.energy[-1]


def test_a_patch_at_twice_its_depth(scene: object, make_matches: type) -> None:
    """A falling cutoff needs fewer steps; an anchor that yields leaves less of the error."""
    matches = make_matches(scene, stride=2)
    patch = torch.zeros_like(scene.depth, dtype=torch.bool)
    patch[1, 14:36, 18:46] = True
    depth = torch.where(patch, 2 * scene.depth, scene.depth)
    # The weight gives the toy image's few matches the pull they have in a real one.
    base = replace(CFG, sigma_anchor=0.04, sigma_pose=0.003, match_weight=50.0)

    def left(**change: float) -> float:
        cfg = replace(base, **change)
        out = bundle_adjust(scene.images, scene.cameras, depth, matches, cfg)
        return float((out.depth / scene.depth).log().abs()[patch].median() / math.log(2))

    best = left(gn_iters=20)
    assert left(gn_iters=4) > 1.5 * best
    assert left(gn_iters=6, c_start=27.0) < 1.05 * best
    assert left(gn_iters=6, c_start=27.0, c_anchor=0.5) < 0.9 * best
