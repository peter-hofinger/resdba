"""Sparse view graph: which pairs of views are worth matching.

Matching all pairs costs ``O(V^2)``. Every view keeps its best neighbors by covisibility,
read from a coarse projection of the predicted depth, and a maximum spanning tree keeps the
graph connected.
"""

import torch
from torch.nn import functional

from resdba.cameras import PIXEL_EDGE, Z_MIN, Cameras, invert_se3, lift, pixel_grid

GRID = 64  # samples per image side of the covisibility test


def covisible_fractions(depth: torch.Tensor, cameras: Cameras, depth_tol: float) -> torch.Tensor:
    """Directed ``(V, V)`` share of view ``i`` seen by ``j`` at an agreeing depth.

    Every view is read on at most ``GRID x GRID`` pixels, so ``V^2`` projections stay cheap.
    """
    views, height, width = depth.shape
    uv = pixel_grid(height, width, depth)
    rows, cols = (
        torch.linspace(0, n - 1, min(n, GRID), device=depth.device).round().long()
        for n in (height, width)
    )
    uv = uv[rows][:, cols].reshape(-1, 2)
    coarse = depth[:, rows][:, :, cols].reshape(views, -1)
    k, pose = cameras.k.to(depth), cameras.world_to_cam.to(depth)
    points = lift(k[:, None], coarse, uv.expand(views, -1, 2))
    to_world = invert_se3(pose)
    world = points @ to_world[:, :3, :3].mT + to_world[:, None, :3, 3]
    upper = uv.new_tensor([width, height])
    fractions = []
    for j in range(views):
        seen = world @ pose[j, :3, :3].mT + pose[j, :3, 3]
        z = seen[..., 2]
        pixel = seen @ k[j].mT
        pixel = pixel[..., :2] / z.clamp_min(Z_MIN)[..., None]
        inside = (z > Z_MIN) & ((pixel >= -PIXEL_EDGE) & (pixel <= upper - PIXEL_EDGE)).all(-1)
        there = functional.grid_sample(
            depth[None, j : j + 1],
            ((pixel + PIXEL_EDGE) / upper * 2 - 1)[None],
            mode="nearest",
            align_corners=False,
            padding_mode="border",
        )[0, 0]
        agree = (z.clamp_min(Z_MIN).log() - there.log()).abs() < depth_tol
        fractions.append((inside & agree).to(depth.dtype).mean(-1))
    return torch.stack(fractions, dim=1).fill_diagonal_(0)


def spanning_tree(score: torch.Tensor) -> list[tuple[int, int]]:
    """Edges ``(i, j)`` of a maximum spanning tree of a symmetric score (Prim)."""
    score = score.cpu()
    best, parent = score[0].clone(), torch.zeros(len(score), dtype=torch.long)
    outside = torch.ones(len(score), dtype=torch.bool)
    outside[0] = False
    edges = []
    while outside.any():
        new = int(best.masked_fill(~outside, -torch.inf).argmax())
        edges.append((int(parent[new]), new))
        outside[new] = False
        closer = score[new] > best
        best = torch.where(closer, score[new], best)
        parent = torch.where(closer, torch.full_like(parent, new), parent)
    return edges


def sparse_pairs(
    covisible: torch.Tensor, similar: torch.Tensor, *, neighbors: int, least: float
) -> list[tuple[int, int]]:
    """Undirected pairs ``i < j``: every view's best neighbors and a spanning tree.

    ``covisible`` are directed fractions, of which the larger direction counts. The cosine
    similarity ``similar`` only breaks the ties of views that no covisible pair connects.
    """
    both = torch.maximum(covisible, covisible.mT)
    top = both.topk(min(neighbors, len(both) - 1), dim=1)
    keep = torch.zeros_like(both, dtype=torch.bool)
    keep.scatter_(1, top.indices, top.values >= least)
    keep |= keep.mT.clone()
    for i, j in spanning_tree(both + 1e-3 * (similar - 1)):
        keep[min(i, j), max(i, j)] = True
    return [(i, j) for i, j in keep.triu(1).nonzero().tolist()]
