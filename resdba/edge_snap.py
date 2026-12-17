"""Edge snapping: two-parameter, scale-invariant inverse-depth plane snapping.

Pixels on a depth ramp are moved onto the inverse-depth tangent plane of the
clean neighbor whose monocular-prior depth is most similar to their own, bounded
by the inverse depths in the window. The donor is chosen before its plane is
evaluated, so the bound can never hand a pixel to a less similar surface. The
ramp test and the donor choice use only log differences, so the result scales
exactly with the depth and does not depend on the scale of the prior.
"""

import torch
from torch.nn import functional

from resdba.cameras import require, require_depth

TINY = 1e-6
STENCIL = 3  # side of the ramp-detection and slope neighborhoods
# Ramp pixels processed at once, which bounds the memory of the windows.
CHUNK = 1 << 15


def log_range(log_map: torch.Tensor) -> torch.Tensor:
    """Max minus min of ``(V, H, W)`` over each 3 x 3 neighborhood."""
    pooled = [functional.max_pool2d(x[:, None], STENCIL, 1, 1)[:, 0] for x in (log_map, -log_map)]
    return pooled[0] + pooled[1]


def central_slopes(rho: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel ``(d rho / du, d rho / dv)``; border pixels copy their neighbor's."""
    across = 0.5 * (rho[:, :, 2:] - rho[:, :, :-2])
    down = 0.5 * (rho[:, 2:] - rho[:, :-2])
    return (
        functional.pad(across[:, None], (1, 1, 0, 0), mode="replicate")[:, 0],
        functional.pad(down[:, None], (0, 0, 1, 1), mode="replicate")[:, 0],
    )


def snap_edges(
    depth: torch.Tensor, prior: torch.Tensor, *, radius: int, tau: float
) -> torch.Tensor:
    """Snap ramp pixels of ``depth (V, H, W)`` using the edges of ``prior (V, H, W)``.

    ``radius`` is the half width of the donor window and ``tau`` the threshold on
    the 3 x 3 log-depth range above which a pixel counts as a ramp pixel.
    """
    require_depth(depth, "depth")
    require_depth(prior, "prior", depth.shape)
    height, width = depth.shape[1:]
    require(min(height, width) >= STENCIL, "depth must be at least 3 x 3")

    log_prior = prior.to(depth.dtype).clamp_min(TINY).log()
    ramp = (log_range(depth.clamp_min(TINY).log()) > tau) | (log_range(log_prior) > tau)
    rho = 1 / depth.clamp_min(TINY)
    slope_u, slope_v = central_slopes(rho)

    offsets = torch.arange(-radius, radius + 1, device=depth.device)
    offset_v, offset_u = (x.reshape(-1) for x in torch.meshgrid(offsets, offsets, indexing="ij"))
    out = depth.clone()
    for view in range(len(depth)):
        flat_rho, flat_u, flat_v, flat_log_prior, flat_ramp = (
            x[view].reshape(-1) for x in (rho, slope_u, slope_v, log_prior, ramp)
        )
        for pixels in flat_ramp.nonzero()[:, 0].split(CHUNK):
            v, u = pixels // width, pixels % width
            # Clamped indices are replicate padding with offsets to the real donor.
            donor_u = (u[:, None] + offset_u).clamp(0, width - 1)
            donor_v = (v[:, None] + offset_v).clamp(0, height - 1)
            donor = donor_v * width + donor_u
            clean = ~flat_ramp[donor]
            gap = (flat_log_prior[donor] - flat_log_prior[pixels, None]).abs()
            gap = torch.where(clean, gap, torch.full_like(gap, torch.inf))
            best = gap.argmin(1, keepdim=True)
            found = clean.gather(1, best)[:, 0]
            chosen = donor.gather(1, best)[:, 0]
            plane = (
                flat_rho[chosen]
                - flat_u[chosen] * (chosen % width - u)
                - flat_v[chosen] * (chosen // width - v)
            )
            window = flat_rho[donor]
            snapped = 1 / plane.clamp(window.amin(1), window.amax(1))
            out[view].view(-1)[pixels[found]] = snapped[found]
    return out
