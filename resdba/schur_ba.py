"""Stage 1: sparse precision-weighted bundle adjustment with a Schur complement.

Minimizes over poses ``T_i`` (view 0 fixed) and matched-pixel log-depths ``d_p``::

    E_1 = sum_m rho(r_m^T L_m r_m) + sum_p rho((d_p - d_p0)^2 / sigma_anchor^2)
    rho(s) = c^2 / 2 * log(1 + s / c^2)

where ``r_m`` is the reprojection error in pixels. This module also provides the
reprojection model shared with Stage 2.
"""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import torch

from resdba.cameras import Z_MIN, Cameras, invert_se3, lift, project, se3_exp, skew
from resdba.config import ResDBAConfig
from resdba.matches import Matches

# Absolute damping floors that keep unobserved parameters well posed.
CAMERA_FLOOR = 1e-6
DEPTH_FLOOR = 1e-6
SCHUR_FLOOR = 1e-9
DOF = 6
# Matches processed at once, which bounds the memory of residuals and Jacobians.
CHUNK = 1 << 19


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
    pixel: torch.Tensor  # flat source index into (V, H, W)
    ray: torch.Tensor  # (M, 3), unit-z ray in view i
    k: torch.Tensor  # (V, 3, 3)
    target: torch.Tensor  # (M, 2)
    whitener: torch.Tensor  # (M, 2, 2), U with U^T U = precision

    @classmethod
    def build(cls, k: torch.Tensor, matches: Matches, size: tuple[int, int]) -> "Observations":
        """Precompute rays and precision square roots for ``matches``."""
        height, width = size
        u, v = matches.uv_i.unbind(-1)
        source = matches.uv_i.to(k.dtype)
        p00, p01, p11 = matches.precision.to(k.dtype).unbind(-1)
        u00 = p00.sqrt()
        u01 = p01 / u00
        u11 = (p11 - u01 * u01).sqrt()
        whitener = torch.stack((u00, u01, torch.zeros_like(u00), u11), dim=-1).reshape(-1, 2, 2)
        return cls(
            view_i=matches.view_i,
            view_j=matches.view_j,
            pixel=(matches.view_i * height + v) * width + u,
            ray=lift(k[matches.view_i], torch.ones_like(source[:, 0]), source),
            k=k,
            target=matches.uv_j.to(k.dtype),
            whitener=whitener,
        )

    def chunks(self) -> Iterator[tuple[slice, "Observations"]]:
        """Split into consecutive blocks of at most ``CHUNK`` matches."""
        for start in range(0, len(self.view_i), CHUNK):
            rows = slice(start, start + CHUNK)
            names = ("view_i", "view_j", "pixel", "ray", "target", "whitener")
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


@dataclass(frozen=True)
class NormalEquations:
    """Arrow-shaped Gauss-Newton system over cameras and per-point log-depths.

    The camera-depth coupling is kept as one 6-vector per match and side.
    """

    h_cc: torch.Tensor  # (6V, 6V)
    g_c: torch.Tensor  # (6V,)
    h_dd: torch.Tensor  # (P,)
    g_d: torch.Tensor  # (P,)
    couple_i: torch.Tensor  # (M, 6)
    couple_j: torch.Tensor  # (M, 6)
    point: torch.Tensor  # (M,), sorted point index of each match


class SparseProblem:
    """Stage-1 energy and linearization over matched pixels."""

    def __init__(
        self, cameras: Cameras, depth: torch.Tensor, matches: Matches, cfg: ResDBAConfig
    ) -> None:
        """Index the unique matched source pixels as depth variables."""
        self.cfg = cfg
        self.views = len(depth)
        observations = Observations.build(cameras.k.double(), matches, depth.shape[1:])
        self.observations = observations
        self.pixels, self.point = torch.unique(observations.pixel, return_inverse=True)
        self.log_depth0 = depth.double().reshape(-1)[self.pixels].log()

    def energy(self, pose: torch.Tensor, delta: torch.Tensor) -> tuple[float, float]:
        """Return ``E_1`` and the fraction of observations behind their camera."""
        cfg = self.cfg
        log_depth = self.log_depth0 + delta
        total = robust_cost((delta / cfg.sigma_anchor) ** 2, cfg.c_reproj).sum()
        behind = torch.zeros_like(total)
        for rows, obs in self.observations.chunks():
            residual, hidden = obs.residuals(pose, log_depth[self.point[rows]])
            total = total + robust_cost(obs.mahalanobis(residual), cfg.c_reproj).sum()
            behind = behind + hidden.sum()
        return float(total), float(behind) / len(self.point)

    def linearize(self, pose: torch.Tensor, delta: torch.Tensor) -> NormalEquations:
        """Accumulate the robustified Gauss-Newton system."""
        cfg, views = self.cfg, self.views
        log_depth = self.log_depth0 + delta
        weight = robust_weight((delta / cfg.sigma_anchor) ** 2, cfg.c_reproj) / cfg.sigma_anchor**2
        h_dd = weight.clone()
        g_d = weight * delta
        h_cc = delta.new_zeros(views, views, DOF, DOF)
        g_c = delta.new_zeros(views, DOF)
        couple_i = delta.new_zeros(len(self.point), DOF)
        couple_j = delta.new_zeros(len(self.point), DOF)

        for rows, obs in self.observations.chunks():
            point = self.point[rows]
            residual, d_depth, d_i, d_j = obs.jacobians(pose, log_depth[point])
            root = robust_weight(obs.mahalanobis(residual), cfg.c_reproj).sqrt()
            whitener = root[:, None, None] * obs.whitener
            error = (whitener @ residual[..., None])[..., 0]
            a = (whitener @ d_depth[..., None])[..., 0]
            b_i, b_j = whitener @ d_i, whitener @ d_j

            h_dd.index_add_(0, point, a.square().sum(-1))
            g_d.index_add_(0, point, (a * error).sum(-1))
            couple_i[rows] = (b_i.mT @ a[..., None])[..., 0]
            couple_j[rows] = (b_j.mT @ a[..., None])[..., 0]

            pair = obs.view_i * views + obs.view_j
            for code in pair.unique().tolist():
                i, j = divmod(code, views)
                member = pair == code
                jac_i = b_i[member].reshape(-1, DOF)
                jac_j = b_j[member].reshape(-1, DOF)
                flat = error[member].reshape(-1)
                h_cc[i, i] += jac_i.T @ jac_i
                h_cc[i, j] += jac_i.T @ jac_j
                h_cc[j, i] += jac_j.T @ jac_i
                h_cc[j, j] += jac_j.T @ jac_j
                g_c[i] += jac_i.T @ flat
                g_c[j] += jac_j.T @ flat

        return NormalEquations(
            h_cc=h_cc.permute(0, 2, 1, 3).reshape(views * DOF, views * DOF),
            g_c=g_c.reshape(-1),
            h_dd=h_dd,
            g_d=g_d,
            couple_i=couple_i,
            couple_j=couple_j,
            point=self.point,
        )

    def solve(self, system: NormalEquations, damping: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve the damped system by eliminating the diagonal depth block.

        Returns camera steps ``(V, 6)`` (zero for view 0) and depth steps ``(P,)``.
        """
        obs, views = self.observations, self.views
        reduced = system.h_cc + torch.diag(damping * system.h_cc.diagonal() + CAMERA_FLOOR)
        rhs = system.g_c.clone()
        pivot = system.h_dd * (1 + damping) + DEPTH_FLOOR

        # Points are sorted by source view, so eliminate one anchor view at a time.
        anchor = obs.view_i
        for view in anchor.unique().tolist():
            rows = anchor == view
            point = system.point[rows]
            first, last = int(point.min()), int(point.max()) + 1
            local = (point - first) * views
            coupling = system.g_c.new_zeros((last - first) * views, DOF)
            coupling.index_add_(0, local + view, system.couple_i[rows])
            coupling.index_add_(0, local + obs.view_j[rows], system.couple_j[rows])
            coupling = coupling.reshape(last - first, views * DOF)
            scaled = coupling / pivot[first:last, None]
            reduced -= coupling.T @ scaled
            rhs -= scaled.T @ system.g_d[first:last]

        free = reduced[DOF:, DOF:]
        identity = torch.eye(len(free), dtype=free.dtype, device=free.device)
        step_c = torch.zeros_like(rhs)
        step_c[DOF:] = torch.linalg.solve(free + SCHUR_FLOOR * identity, -rhs[DOF:])
        step_c = step_c.reshape(views, DOF)

        back = (system.couple_i * step_c[obs.view_i]).sum(-1)
        back += (system.couple_j * step_c[obs.view_j]).sum(-1)
        step_d = -system.g_d.index_add(0, system.point, back) / pivot
        return step_c, step_d


@dataclass(frozen=True)
class SparseResult:
    """Stage-1 output: refined poses and matched-pixel depths."""

    world_to_cam: torch.Tensor  # (V, 4, 4), float64
    depth: torch.Tensor  # (V, H, W), input depth with matched pixels updated
    energy: tuple[float, ...]  # initial value followed by every accepted step


def sparse_bundle_adjust(
    cameras: Cameras, depth: torch.Tensor, matches: Matches, cfg: ResDBAConfig
) -> SparseResult:
    """Run Levenberg-Marquardt on ``E_1``."""
    problem = SparseProblem(cameras, depth, matches, cfg)
    pose = cameras.world_to_cam.double().clone()
    delta = torch.zeros_like(problem.log_depth0)
    cost, _ = problem.energy(pose, delta)
    energy = [cost]
    damping = cfg.damping_init
    system = None
    for _ in range(cfg.lm_iters):
        system = system or problem.linearize(pose, delta)
        step_c, step_d = problem.solve(system, damping)
        trial_pose = pose.clone()
        trial_pose[1:] = se3_exp(step_c[1:].clamp(-cfg.step_max, cfg.step_max)) @ pose[1:]
        step_d = step_d.clamp(-cfg.step_max, cfg.step_max)
        trial_delta = (delta + step_d).clamp(-cfg.delta_max, cfg.delta_max)
        trial_cost, behind = problem.energy(trial_pose, trial_delta)
        # A non-finite trial cost fails the comparison and is rejected.
        if behind <= cfg.behind_max and trial_cost < cost:
            drop = (cost - trial_cost) / cost
            pose, delta, cost, system = trial_pose, trial_delta, trial_cost, None
            energy.append(cost)
            damping = max(damping / 10, cfg.damping_min)
            if drop < cfg.rel_tol:
                break
        else:
            damping = min(damping * 10, cfg.damping_max)

    refined = depth.double().clone()
    refined.view(-1)[problem.pixels] = (problem.log_depth0 + delta).exp()
    return SparseResult(pose, refined, tuple(energy))
