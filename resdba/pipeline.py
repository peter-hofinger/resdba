"""End-to-end ResDBA refinement."""

from dataclasses import dataclass

import torch

from resdba.bundle import bundle_adjust
from resdba.cameras import Cameras, require, require_depth
from resdba.config import ResDBAConfig
from resdba.edge_snap import snap_edges
from resdba.graph import covisible_fractions, sparse_pairs
from resdba.matches import Matches, consistent_matches
from resdba.priors import fit_to_depth, load_depth_anything, relative_inverse_depth
from resdba.roma import SceneMatcher, load_roma


@dataclass(frozen=True)
class ResDBAResult:
    """Refined geometry, in the dtypes and on the devices of the inputs."""

    depth: torch.Tensor  # (V, H, W), after edge snapping
    k: torch.Tensor  # (V, 3, 3), one camera if its focal length was solved
    world_to_cam: torch.Tensor  # (V, 4, 4), view 0 unchanged
    depth_unsnapped: torch.Tensor  # (V, H, W), before the last edge snapping
    energy: tuple[float, ...]  # E at the input and after every step, at its cutoff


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
) -> ResDBAResult:
    """Refine the depths and poses of ``V >= 2`` views.

    Args:
        images: ``(V, H, W, 3)`` floating colors in [0, 1].
        depth: ``(V, H, W)`` positive camera z-depth.
        k: ``(V, 3, 3)`` intrinsics in pixels, with integer pixel centers. The views are
            taken to share one camera with a centered principal point, whose focal length
            is solved; otherwise set ``cfg.optimize_intrinsics`` to false.
        world_to_cam: ``(V, 4, 4)`` rigid OpenCV poses. View 0 fixes the gauge.
        cfg: settings; defaults to :class:`ResDBAConfig`.
        matches: correspondences to use instead of running RoMa v2 on the view graph.
        prior_depth: ``(V, H, W)`` monocular depth, of any scale, whose edges are used
            instead of Depth Anything V2's.
        device: where to solve; defaults to the device of ``depth``. RoMa v2 always runs
            on CUDA when available.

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
    given = depth.to(device, torch.float64)
    matrices = k.to(device, torch.float64)
    if cfg.optimize_intrinsics:
        matrices = one_camera(matrices, height, width)
    cameras = Cameras(matrices, world_to_cam.to(device, torch.float64))

    if matches is None:
        matches = match_views(colors, given, cameras, cfg, load_roma())
    require(len(matches) > 0, "there are no correspondences to optimize")
    matches = matches.to(device)
    matches.check_bounds(views, height, width)
    if prior_depth is None:
        inverse = relative_inverse_depth(colors.float(), load_depth_anything(device))
        prior_depth = fit_to_depth(inverse, given)
    prior = prior_depth.to(device, torch.float64)

    # A blurred edge would tie the knots on its two sides together, so it is snapped first;
    # the solve moves the surfaces, which needs a second pass.
    sharp = snap_edges(given, prior, radius=cfg.snap_radius, tau=cfg.snap_tau)
    solved = bundle_adjust(colors, cameras, sharp, matches, cfg)
    snapped = snap_edges(solved.depth, prior, radius=cfg.snap_radius, tau=cfg.snap_tau)
    return ResDBAResult(
        depth=snapped.to(depth),
        k=solved.cameras.k.to(k),
        world_to_cam=solved.cameras.world_to_cam.to(world_to_cam),
        depth_unsnapped=solved.depth.to(depth),
        energy=solved.energy,
    )


def one_camera(k: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Give every view the median focal lengths of ``k`` and the image center."""
    shared = k.new_zeros(3, 3)
    shared[0, 0], shared[1, 1] = k[:, 0, 0].median(), k[:, 1, 1].median()
    shared[0, 2], shared[1, 2], shared[2, 2] = (width - 1) / 2, (height - 1) / 2, 1
    return shared.expand_as(k)


def match_views(
    images: torch.Tensor,
    depth: torch.Tensor,
    cameras: Cameras,
    cfg: ResDBAConfig,
    model: torch.nn.Module,
) -> Matches:
    """Match every edge of the sparse view graph in both directions."""
    matcher = SceneMatcher(
        model, size=cfg.match_size, stride=cfg.match_stride, batch=cfg.match_batch
    )
    descriptors = matcher.encode(images).to(depth.device)
    pairs = sparse_pairs(
        covisible_fractions(depth, cameras, cfg.covis_depth),
        descriptors @ descriptors.mT,
        neighbors=cfg.neighbors,
        least=cfg.covis_min,
    )
    return consistent_matches(matcher.decode(pairs), tuple(images.shape[1:3]), cfg)
