"""Robust, precision-weighted reprojection errors and their derivatives.

A match from pixel ``u`` of view ``i`` to ``v`` in view ``j`` has the error::

    r = pi(K_j T_j T_i^-1 (exp(d) K_i^-1 u)) - v,   rho(s) = c^2 / 2 * log(1 + s / c^2)

in pixels, with ``s = r^T L r`` for the matcher's predicted inverse covariance ``L``.
"""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import torch

from resdba.cameras import Z_MIN, invert_se3, lift, project, skew
from resdba.matches import Matches

CHUNK = 1 << 18  # matches processed at once, which bounds the memory of the Jacobians


def robust_cost(s: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Cauchy cost ``rho(s)`` of squared normalized residuals."""
    return 0.5 * cutoff**2 * torch.log1p(s / cutoff**2)


def robust_weight(s: torch.Tensor, cutoff: float) -> torch.Tensor:
    """IRLS weight ``2 rho'(s)``."""
    return 1 / (1 + s / cutoff**2)


@dataclass(frozen=True)
class Observations:
    """Constant per-match quantities of the reprojection model (float64)."""

    view_i: torch.Tensor
    view_j: torch.Tensor
    ray: torch.Tensor  # (M, 3), unit-z ray in view i
    k: torch.Tensor  # (V, 3, 3)
    target: torch.Tensor  # (M, 2)
    whitener: torch.Tensor  # (M, 2, 2), U with U^T U = precision

    @classmethod
    def build(cls, k: torch.Tensor, matches: Matches) -> "Observations":
        """Precompute rays and precision square roots for ``matches``."""
        source = matches.uv_i.to(k.dtype)
        p00, p01, p11 = matches.precision.to(k.dtype).unbind(-1)
        u00 = p00.sqrt()
        u01 = p01 / u00
        u11 = (p11 - u01 * u01).sqrt()
        whitener = torch.stack((u00, u01, torch.zeros_like(u00), u11), dim=-1).reshape(-1, 2, 2)
        return cls(
            view_i=matches.view_i,
            view_j=matches.view_j,
            ray=lift(k[matches.view_i], torch.ones_like(source[:, 0]), source),
            k=k,
            target=matches.uv_j.to(k.dtype),
            whitener=whitener,
        )

    def chunks(self) -> Iterator[tuple[slice, "Observations"]]:
        """Split into consecutive blocks of at most ``CHUNK`` matches."""
        for start in range(0, len(self.view_i), CHUNK):
            rows = slice(start, start + CHUNK)
            names = ("view_i", "view_j", "ray", "target", "whitener")
            yield rows, replace(self, **{name: getattr(self, name)[rows] for name in names})

    def points(
        self, pose: torch.Tensor, log_depth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the source point, its copy in view ``j`` and the rotation ``i -> j``."""
        relative = (pose[None] @ invert_se3(pose)[:, None])[:, :, :3]
        rigid = relative[self.view_i, self.view_j]
        source = log_depth.exp()[:, None] * self.ray
        rotation = rigid[..., :3]
        target = (rotation @ source[..., None])[..., 0] + rigid[..., 3]
        return source, target, rotation

    def residuals(
        self, pose: torch.Tensor, log_depth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pixel errors ``(M, 2)`` and a behind-camera mask ``(M,)``."""
        _, points, _ = self.points(pose, log_depth)
        return project(self.k[self.view_j], points) - self.target, points[:, 2] <= Z_MIN

    def jacobians(
        self, pose: torch.Tensor, log_depth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``r (M, 2)``, ``J_d (M, 2)``, ``J_i`` and ``J_j (M, 2, 6)``.

        Pose derivatives are for left perturbations ``exp(xi) @ T`` with
        ``xi = [rotation, translation]``. Behind-camera rows are zero.
        """
        source, points, rotation = self.points(pose, log_depth)
        k_j = self.k[self.view_j]
        residual = project(k_j, points) - self.target
        x, y, z = points.unbind(-1)
        inv_z = torch.where(z > Z_MIN, 1 / z.clamp_min(Z_MIN), torch.zeros_like(z))
        zero = torch.zeros_like(z)
        perspective = torch.stack(
            (inv_z, zero, -x * inv_z**2, zero, inv_z, -y * inv_z**2), dim=-1
        ).reshape(-1, 2, 3)
        d_point = k_j[:, :2, :2] @ perspective

        identity = torch.eye(3, dtype=z.dtype, device=z.device).expand(len(z), 3, 3)
        d_pose_j = torch.cat((-skew(points), identity), dim=-1)
        d_pose_i = rotation @ torch.cat((skew(source), -identity), dim=-1)
        d_depth = (d_point @ (rotation @ source[..., None]))[..., 0]
        return residual, d_depth, d_point @ d_pose_i, d_point @ d_pose_j

    def mahalanobis(self, residual: torch.Tensor) -> torch.Tensor:
        """Squared precision-weighted norms ``r^T L r``."""
        return (self.whitener @ residual[..., None])[..., 0].square().sum(-1)
