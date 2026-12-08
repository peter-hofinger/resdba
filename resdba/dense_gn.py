"""Stage 2: dense edge-weighted log-depth Gauss-Newton with Jacobi-PCG.

With cameras frozen, minimizes over a full-resolution log-depth residual ``delta``
(``log D = log D_0 + delta``), starting from zero::

    E_2 = sum_m rho(r_m^T L_m r_m) + sum_u rho(delta_u^2 / sigma_anchor^2)
        + 1 / (2 sigma_smooth^2) * sum_{(u,v) in N4} w_uv (delta_u - delta_v)^2
    w_uv = exp(-|I_u - I_v|^2 / (2 sigma_image^2))

Each undirected 4-neighbor edge is counted once.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from resdba.cameras import Cameras
from resdba.config import ResDBAConfig
from resdba.matches import Matches
from resdba.schur_ba import Observations, robust_cost, robust_weight

LINE_SEARCH = (1.0, 0.5, 0.25, 0.125)


@dataclass(frozen=True)
class Smoothness:
    """Edge weights ``w_uv / sigma_smooth^2`` of the 4-neighbor graph of each view."""

    across: torch.Tensor  # (V, H, W - 1), between (v, u) and (v, u + 1)
    down: torch.Tensor  # (V, H - 1, W), between (v, u) and (v + 1, u)

    @classmethod
    def from_images(
        cls, images: torch.Tensor, sigma_image: float, sigma_smooth: float
    ) -> "Smoothness":
        """Build color-edge-aware weights from images ``(V, H, W, 3)`` in [0, 1]."""

        def weight(difference: torch.Tensor) -> torch.Tensor:
            distance_sq = difference.square().sum(-1)
            return torch.exp(-distance_sq / (2 * sigma_image**2)) / sigma_smooth**2

        images = images.double()
        return cls(
            weight(images[:, :, 1:] - images[:, :, :-1]),
            weight(images[:, 1:] - images[:, :-1]),
        )

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x^T L x / 2``."""
        across = self.across * (x[:, :, 1:] - x[:, :, :-1]).square()
        down = self.down * (x[:, 1:] - x[:, :-1]).square()
        return 0.5 * (across.sum() + down.sum())

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the graph Laplacian ``L`` to ``(V, H, W)``."""
        out = torch.zeros_like(x)
        flux = self.across * (x[:, :, 1:] - x[:, :, :-1])
        out[:, :, 1:] += flux
        out[:, :, :-1] -= flux
        flux = self.down * (x[:, 1:] - x[:, :-1])
        out[:, 1:] += flux
        out[:, :-1] -= flux
        return out

    def diagonal(self) -> torch.Tensor:
        """Return the diagonal of ``L``, the weighted pixel degree."""
        views, height, width_minus_one = self.across.shape
        out = self.across.new_zeros(views, height, width_minus_one + 1)
        out[:, :, 1:] += self.across
        out[:, :, :-1] += self.across
        out[:, 1:] += self.down
        out[:, :-1] += self.down
        return out


def pcg(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    diagonal: torch.Tensor,
    iters: int,
    tol: float,
) -> torch.Tensor:
    """Solve an SPD system with Jacobi-preconditioned conjugate gradients.

    Stops after ``iters`` iterations or once ``|residual| <= tol * |rhs|``.
    """
    x = torch.zeros_like(rhs)
    residual = rhs.clone()
    threshold = tol * rhs.norm()
    z = residual / diagonal
    direction = z.clone()
    rz = (residual * z).sum()
    for _ in range(iters):
        if residual.norm() <= threshold:
            break
        product = matvec(direction)
        alpha = rz / (direction * product).sum()
        x += alpha * direction
        residual -= alpha * product
        z = residual / diagonal
        rz_next = (residual * z).sum()
        direction = z + (rz_next / rz) * direction
        rz = rz_next
    return x


class DenseProblem:
    """Stage-2 energy and linearization with frozen cameras."""

    def __init__(
        self,
        images: torch.Tensor,
        cameras: Cameras,
        depth: torch.Tensor,
        matches: Matches,
        cfg: ResDBAConfig,
    ) -> None:
        """Precompute the observations and the image-driven smoothness graph."""
        self.cfg = cfg
        self.pose = cameras.world_to_cam.double()
        self.observations = Observations.build(cameras.k.double(), matches, depth.shape[1:])
        self.log_depth0 = depth.double().log()
        self.smoothness = Smoothness.from_images(images, cfg.sigma_image, cfg.sigma_smooth)

    def energy(self, delta: torch.Tensor) -> tuple[float, float]:
        """Return ``E_2`` and the fraction of observations behind their camera."""
        cfg = self.cfg
        log_depth = (self.log_depth0 + delta).reshape(-1)
        total = robust_cost((delta / cfg.sigma_anchor) ** 2, cfg.c_reproj).sum()
        total = total + self.smoothness.energy(delta)
        behind = torch.zeros_like(total)
        for _, obs in self.observations.chunks():
            residual, hidden = obs.residuals(self.pose, log_depth[obs.pixel])
            total = total + robust_cost(obs.mahalanobis(residual), cfg.c_reproj).sum()
            behind = behind + hidden.sum()
        return float(total), float(behind) / len(self.observations.pixel)

    def linearize(self, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the gradient and the diagonal data-plus-anchor Hessian ``(V, H, W)``."""
        cfg = self.cfg
        log_depth = (self.log_depth0 + delta).reshape(-1)
        weight = robust_weight((delta / cfg.sigma_anchor) ** 2, cfg.c_reproj) / cfg.sigma_anchor**2
        gradient = weight * delta + self.smoothness.apply(delta)
        hessian = weight.clone()
        for _, obs in self.observations.chunks():
            residual, d_depth, _, _ = obs.jacobians(self.pose, log_depth[obs.pixel])
            root = robust_weight(obs.mahalanobis(residual), cfg.c_reproj).sqrt()
            whitener = root[:, None, None] * obs.whitener
            error = (whitener @ residual[..., None])[..., 0]
            a = (whitener @ d_depth[..., None])[..., 0]
            gradient.view(-1).index_add_(0, obs.pixel, (a * error).sum(-1))
            hessian.view(-1).index_add_(0, obs.pixel, a.square().sum(-1))
        return gradient, hessian


@dataclass(frozen=True)
class DenseResult:
    """Stage-2 output."""

    depth: torch.Tensor  # (V, H, W), float64
    energy: tuple[float, ...]  # initial value followed by every accepted step


def dense_gauss_newton(
    images: torch.Tensor,
    cameras: Cameras,
    depth: torch.Tensor,
    matches: Matches,
    cfg: ResDBAConfig,
) -> DenseResult:
    """Run IRLS Gauss-Newton on ``E_2`` from ``delta = 0``."""
    problem = DenseProblem(images, cameras, depth, matches, cfg)
    smoothness = problem.smoothness
    degree = smoothness.diagonal()
    delta = torch.zeros_like(problem.log_depth0)
    cost, _ = problem.energy(delta)
    energy = [cost]
    for _ in range(cfg.gn_iters):
        gradient, hessian = problem.linearize(delta)

        def matvec(x: torch.Tensor, diag: torch.Tensor = hessian) -> torch.Tensor:
            return diag * x + smoothness.apply(x)

        step = pcg(matvec, -gradient, hessian + degree, cfg.cg_iters, cfg.cg_tol)
        step = step.clamp(-cfg.step_max, cfg.step_max)
        for alpha in LINE_SEARCH:
            trial = (delta + alpha * step).clamp(-cfg.delta_max, cfg.delta_max)
            trial_cost, behind = problem.energy(trial)
            # A non-finite trial cost fails the comparison and is rejected.
            if behind <= cfg.behind_max and trial_cost < cost:
                break
        else:
            break
        drop = (cost - trial_cost) / cost
        delta, cost = trial, trial_cost
        energy.append(cost)
        if drop < cfg.rel_tol:
            break
    return DenseResult((problem.log_depth0 + delta).exp(), tuple(energy))
