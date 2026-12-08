"""End-to-end ResDBA refinement."""

from dataclasses import dataclass
from pathlib import Path

import torch

from resdba.cameras import Cameras, covisible_pairs, require, require_depth
from resdba.config import ResDBAConfig
from resdba.dense_gn import dense_gauss_newton
from resdba.edge_snap import snap_edges
from resdba.matches import Matches, RoMaV2Matcher, match_views
from resdba.priors import DepthProPredictor, prior_depths
from resdba.schur_ba import sparse_bundle_adjust


@dataclass(frozen=True)
class ResDBAResult:
    """Refined geometry, in the dtypes and on the devices of the inputs."""

    depth: torch.Tensor  # (V, H, W), after Stage 3
    world_to_cam: torch.Tensor  # (V, 4, 4), view 0 unchanged
    depth_stage2: torch.Tensor  # (V, H, W), before edge snapping
    energy_stage1: tuple[float, ...]  # initial E_1 and every accepted step
    energy_stage2: tuple[float, ...]  # initial E_2 and every accepted step


def refine(
    images: torch.Tensor,
    depth: torch.Tensor,
    k: torch.Tensor,
    world_to_cam: torch.Tensor,
    cfg: ResDBAConfig | None = None,
    *,
    matches: Matches | None = None,
    prior_depth: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    cache_dir: str | Path | None = None,
) -> ResDBAResult:
    """Refine the depths and poses of ``V >= 2`` views.

    Args:
        images: ``(V, H, W, 3)`` floating colors in [0, 1].
        depth: ``(V, H, W)`` positive camera z-depth.
        k: ``(V, 3, 3)`` intrinsics in pixels, with integer pixel centers.
        world_to_cam: ``(V, 4, 4)`` rigid OpenCV poses. View 0 fixes the gauge.
        cfg: settings; defaults to :class:`ResDBAConfig`.
        matches: correspondences to use instead of running RoMa v2 on covisible views.
        prior_depth: ``(V, H, W)`` monocular depth, of any scale, instead of DepthPro.
        device: where to solve; defaults to the device of ``depth``.
        cache_dir: where to cache RoMa v2 matches and DepthPro priors.

    Returns:
        The refined geometry.

    """
    cfg = cfg or ResDBAConfig()
    require_depth(depth, "depth")
    views, height, width = depth.shape
    require(views >= 2, "refinement needs at least two views")  # noqa: PLR2004
    require(images.shape == (views, height, width, 3), "images must be (V, H, W, 3)")
    require(images.is_floating_point(), "images must be floating")
    require(((images >= 0) & (images <= 1)).all(), "images must be finite and in [0, 1]")
    require(len(k) == views, "k must have one matrix per view")
    Cameras(k, world_to_cam)
    if prior_depth is not None:
        require_depth(prior_depth, "prior_depth", depth.shape)

    device = torch.device(device or depth.device)
    colors = images.to(device)
    initial = depth.to(device, torch.float64)
    cameras = Cameras(k.to(device, torch.float64), world_to_cam.to(device, torch.float64))

    if matches is None:
        pairs = covisible_pairs(initial, cameras, cfg.covis_depth, cfg.covis_min)
        require(pairs, "no covisible view pairs; check depth scale and poses")
        matches = match_views(colors, pairs, cfg, RoMaV2Matcher(), cache_dir)
    require(len(matches) > 0, "there are no correspondences to optimize")
    matches = matches.to(device)
    matches.check_bounds(views, height, width)

    sparse = sparse_bundle_adjust(cameras, initial, matches, cfg)
    refined = Cameras(cameras.k, sparse.world_to_cam)
    dense = dense_gauss_newton(colors, refined, initial, matches, cfg)

    if prior_depth is None:
        prior_depth = prior_depths(colors, DepthProPredictor(device), cache_dir)
    snapped = snap_edges(
        dense.depth, prior_depth.to(device, torch.float64), radius=cfg.snap_radius, tau=cfg.snap_tau
    )

    return ResDBAResult(
        depth=snapped.to(depth),
        world_to_cam=sparse.world_to_cam.to(world_to_cam),
        depth_stage2=dense.depth.to(depth),
        energy_stage1=sparse.energy,
        energy_stage2=dense.energy,
    )
