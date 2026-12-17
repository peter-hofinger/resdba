"""The sparse view graph."""

import pytest
import torch

from resdba import graph
from resdba.cameras import Cameras, se3_exp
from resdba.graph import covisible_fractions, spanning_tree, sparse_pairs


def mirrored_cameras(offset: float) -> Cameras:
    k = torch.tensor([[40.0, 0, 31.5], [0, 40.0, 23.5], [0, 0, 1]], dtype=torch.float64)
    poses = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    poses[0, 0, 3] = offset
    poses[1, 0, 3] = -offset
    return Cameras(k.repeat(2, 1, 1), poses)


def test_fractions_are_exact_for_a_mirrored_scene() -> None:
    depth = torch.full((2, 48, 64), 4.0, dtype=torch.float64)
    fractions = covisible_fractions(depth, mirrored_cameras(0.5), 0.1)
    # A 1.0 baseline at depth 4 shifts the image by 40 / 4 = 10 of 64 pixels.
    expected = torch.tensor([[0, 54 / 64], [54 / 64, 0]], dtype=torch.float64)
    torch.testing.assert_close(fractions, expected)
    # Six times the baseline leaves 4 columns.
    assert covisible_fractions(depth, mirrored_cameras(3.0), 0.1).max() == 4 / 64


def test_a_depth_disagreement_beyond_the_tolerance_is_not_covisible() -> None:
    depth = torch.full((2, 48, 64), 4.0, dtype=torch.float64)
    depth[1] *= 1.2  # |log 1.2| = 0.18
    assert covisible_fractions(depth, mirrored_cameras(0.5), 0.1).max() == 0
    loose = covisible_fractions(depth, mirrored_cameras(0.5), 0.3)
    assert min(loose[0, 1], loose[1, 0]) > 0.5


def test_points_behind_the_camera_are_not_covisible() -> None:
    cameras = mirrored_cameras(0.5)
    poses = cameras.world_to_cam.clone()
    poses[1] = se3_exp(torch.tensor([0.0, torch.pi, 0, 0, 0, 0], dtype=torch.float64))
    depth = torch.full((2, 48, 64), 4.0, dtype=torch.float64)
    assert covisible_fractions(depth, Cameras(cameras.k, poses), 0.1).max() == 0


def test_coarse_fractions_agree_with_the_dense_ones(
    make_scene: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = make_scene(views=4, height=96, width=128)
    coarse = covisible_fractions(scene.depth, scene.cameras, 0.1)
    monkeypatch.setattr(graph, "GRID", 128)
    dense = covisible_fractions(scene.depth, scene.cameras, 0.1)
    assert (coarse - dense).abs().max() < 0.03
    assert dense.max() > 0.5


def test_spanning_tree_is_maximal_and_connected() -> None:
    generator = torch.Generator().manual_seed(0)
    score = torch.rand(7, 7, generator=generator)
    score = score + score.mT
    edges = spanning_tree(score)
    assert len(edges) == 6
    group = list(range(7))
    # Kruskal's greedy rule gives the same total.
    ranked = sorted(((float(score[i, j]), i, j) for i in range(7) for j in range(i)), reverse=True)
    total = 0.0
    for value, i, j in ranked:
        if group[i] != group[j]:
            total += value
            group = [group[i] if g == group[j] else g for g in group]
    assert abs(total - sum(float(score[i, j]) for i, j in edges)) < 1e-5


def test_pairs_grow_linearly_and_the_tree_bridges_failed_geometry() -> None:
    views = 40
    gap = (torch.arange(views)[:, None] - torch.arange(views)).abs()
    similar = torch.exp(-gap / 10.0)
    covisible = similar.clone().fill_diagonal_(0)
    # The predicted poses of the last five views are wrong: they see nothing.
    covisible[35:] = 0
    covisible[:, 35:] = 0
    pairs = sparse_pairs(covisible, similar, neighbors=4, least=0.1)
    assert len(pairs) <= views * 4 + views - 1
    assert all(i < j for i, j in pairs)
    assert {(0, 1), (0, 2), (10, 12), (34, 35), (35, 36), (38, 39)} <= set(pairs)
    assert (10, 20) not in pairs
    chain = sparse_pairs(torch.zeros(views, views), similar, neighbors=4, least=0.1)
    assert chain == [(i, i + 1) for i in range(views - 1)]


def test_the_larger_direction_decides_covisibility() -> None:
    covisible = torch.zeros(3, 3)
    covisible[2, 0] = 0.5
    covisible[0, 1] = covisible[1, 2] = 0.05
    assert (0, 2) in sparse_pairs(covisible, torch.eye(3), neighbors=2, least=0.1)
