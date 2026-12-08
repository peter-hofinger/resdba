import itertools

import pytest
import torch

from resdba.config import ResDBAConfig
from resdba.dense_gn import DenseProblem, Smoothness, dense_gauss_newton, pcg
from resdba.matches import Matches


def random(*shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


def textured(views: int, height: int, width: int) -> torch.Tensor:
    """Colors whose neighbor differences give a wide spread of edge weights."""
    return (0.5 + 0.04 * random(views, height, width, 3, seed=0)).clamp(0, 1)


def test_laplacian_is_symmetric_and_matches_the_smoothness_energy() -> None:
    smoothness = Smoothness.from_images(textured(2, 9, 11), 0.05, 1.0)
    x, y = random(2, 9, 11, seed=1), random(2, 9, 11, seed=2)
    assert abs((x * smoothness.apply(y)).sum() - (y * smoothness.apply(x)).sum()) < 1e-10
    assert abs(0.5 * (x * smoothness.apply(x)).sum() - smoothness.energy(x)) < 1e-10
    assert smoothness.apply(torch.ones_like(x)).abs().max() < 1e-12


def test_laplacian_counts_every_neighbor_edge_once() -> None:
    images = textured(1, 4, 5)
    sigma_image, sigma_smooth = 0.05, 0.005
    smoothness = Smoothness.from_images(images, sigma_image, sigma_smooth)
    expected = torch.zeros(20, 20, dtype=torch.float64)
    for v in range(4):
        for u in range(5):
            for dv, du in ((0, 1), (1, 0)):
                if v + dv >= 4 or u + du >= 5:
                    continue
                difference = images[0, v, u] - images[0, v + dv, u + du]
                w = torch.exp(-difference.square().sum() / (2 * sigma_image**2)) / sigma_smooth**2
                a, b = v * 5 + u, (v + dv) * 5 + u + du
                expected[a, a] += w
                expected[b, b] += w
                expected[a, b] -= w
                expected[b, a] -= w
    basis = torch.eye(20, dtype=torch.float64)
    actual = torch.stack(
        [smoothness.apply(column.reshape(1, 4, 5)).reshape(-1) for column in basis]
    )
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-9)
    torch.testing.assert_close(
        smoothness.diagonal().reshape(-1), expected.diagonal(), rtol=1e-12, atol=1e-9
    )


def small_problem(make_scene: type, make_matches: type) -> DenseProblem:
    scene = make_scene(views=2, height=8, width=10)
    matches = make_matches(scene, stride=2, precision=3.0)
    depth = scene.depth * (0.05 * random(*scene.depth.shape, seed=3)).exp()
    images = textured(2, 8, 10)
    return DenseProblem(images, scene.cameras, depth, matches, ResDBAConfig())


def test_gradient_matches_central_differences_of_the_energy(
    make_scene: type, make_matches: type
) -> None:
    problem = small_problem(make_scene, make_matches)
    delta = 0.02 * random(2, 8, 10, seed=4)
    gradient, hessian = problem.linearize(delta)
    assert (hessian > 0).all()
    step = 1e-6
    for seed in range(3):
        direction = random(2, 8, 10, seed=5 + seed)
        upper, _ = problem.energy(delta + step * direction)
        lower, _ = problem.energy(delta - step * direction)
        assert (upper - lower) / (2 * step) == pytest.approx(
            float((gradient * direction).sum()), rel=1e-6
        )


def test_pcg_matches_a_direct_dense_solve(make_scene: type, make_matches: type) -> None:
    problem = small_problem(make_scene, make_matches)
    delta = torch.zeros(2, 8, 10, dtype=torch.float64)
    gradient, hessian = problem.linearize(delta)
    smoothness = problem.smoothness

    def matvec(x: torch.Tensor) -> torch.Tensor:
        return hessian * x + smoothness.apply(x)

    basis = torch.eye(delta.numel(), dtype=torch.float64)
    matrix = torch.stack([matvec(column.reshape(delta.shape)).reshape(-1) for column in basis])
    exact = torch.linalg.solve(matrix, -gradient.reshape(-1))
    step = pcg(matvec, -gradient, hessian + smoothness.diagonal(), 1000, 1e-12)
    assert (step.reshape(-1) - exact).abs().max() / exact.abs().max() < 1e-6


def test_pcg_handles_a_zero_right_hand_side() -> None:
    rhs = torch.zeros(4, dtype=torch.float64)
    assert torch.equal(pcg(lambda x: 2 * x, rhs, rhs + 2, 10, 1e-4), rhs)


def test_stage2_propagates_inside_segments_and_keeps_color_edges(
    make_scene: type, make_matches: type
) -> None:
    # Enough resolution and views for the matches to outweigh the depth anchor.
    scene = make_scene(views=4, height=96, width=256, baseline=0.45)
    foreground = scene.images[..., 0] > 0.5
    # A different log-depth bias per color segment, which Stage 2 has to undo.
    bias = torch.where(foreground, -0.03, 0.03).to(scene.depth)
    depth = scene.depth * bias.exp()

    # Remove every match whose source lies in a patch inside one foreground segment.
    # Corrections travel about sigma_anchor / sigma_smooth = 8 pixels into such a hole.
    patch = torch.zeros_like(foreground)
    patch[1, 42:56, 145:159] = True
    assert foreground[patch].all()
    matches = make_matches(scene, stride=2, precision=10.0)
    u, v = matches.uv_i.unbind(-1)
    keep = ~patch[matches.view_i, v, u]
    matches = Matches(
        matches.view_i[keep],
        matches.view_j[keep],
        matches.uv_i[keep],
        matches.uv_j[keep],
        matches.precision[keep],
    )

    cfg = ResDBAConfig()
    result = dense_gauss_newton(scene.images, scene.cameras, depth, matches, cfg)

    assert len(result.energy) > 1
    assert all(b < a for a, b in itertools.pairwise(result.energy))
    assert result.energy[-1] < 0.5 * result.energy[0]

    error = (result.depth / scene.depth).log().abs()
    initial = bias.abs()
    assert error.median() < 0.2 * initial.median()
    assert error[patch].max() < 0.35 * initial.median()

    delta = (result.depth / depth).log()
    same = foreground[:, :, 1:] == foreground[:, :, :-1]
    steps = (delta[:, :, 1:] - delta[:, :, :-1]).abs()
    assert steps[same].max() < 0.005

    log_depth, log_truth = result.depth.log(), scene.depth.log()
    jump = log_truth[:, :, 1:] - log_truth[:, :, :-1]
    recovered = log_depth[:, :, 1:] - log_depth[:, :, :-1]
    assert jump[~same].abs().min() > 0.3
    assert (recovered - jump)[~same].abs().median() < 0.02

    # Without color edges the smoothness term blurs the correction across the jump.
    flat = dense_gauss_newton(
        torch.full_like(scene.images, 0.5), scene.cameras, depth, matches, cfg
    )
    flat_recovered = flat.depth.log()[:, :, 1:] - flat.depth.log()[:, :, :-1]
    assert (flat_recovered - jump)[~same].abs().median() > 3 * (
        (recovered - jump)[~same].abs().median()
    )
