"""Joint bundle adjustment of cameras and a coarse log-depth residual.

The error of a predicted log-depth map is smooth, so its correction lives on a coarse
grid of knots ``x`` per view: ``log D = log D_0 + B x``. With poses ``T`` this minimizes::

    E = sum_m w rho(r_m^T L_m r_m) + sum_u a rho((B x)_u^2 / sigma_anchor^2)
      + 1 / (2 sigma_smooth^2) sum_(k,l) c_kl (x_k - x_l)^2 + pose prior

over matches ``m`` and pixels ``u``, both sampled on a stride grid; ``w`` and ``a`` give
each sample the weight of the pixels it stands for.

``B`` interpolates bilinearly between the four surrounding knots, each scaled by how close
its depth is to the pixel's and renormalized, so a correction does not leak across a depth
edge and a constant correction is reproduced exactly.

All views share a correction ``c = (log f, cx, cy)`` of the intrinsics with a Gaussian
prior. It enters like a camera: three more unknowns next to the poses.

A match constrains the depth of its *source* view only. The depth block of the normal
equations is therefore block diagonal, one small dense matrix per view, and a batched
Cholesky factorization solves every Gauss-Newton step exactly, cameras included. Time is
linear in the matches and the views, but for the reduced camera system: its coupling to the
knots is quadratic and its solution cubic in the views, both small at 100 of them.
"""

from dataclasses import dataclass, replace

import torch
from torch.nn import functional

from resdba.cameras import Z_MIN, Cameras, invert_se3, lift, se3_exp
from resdba.config import ResDBAConfig
from resdba.matches import Matches
from resdba.reprojection import Observations, robust_cost, robust_weight

DOF = 6
LENS = 3  # log focal length and principal point
STEPS = (1.0, 0.5, 0.25, 0.125)
BLEED = 1e-3  # least affinity of a knot, which keeps the interpolation defined
FLOOR = 1e-9
W_MIN = 1e-3  # least color affinity, which keeps the harmonic mean finite


@dataclass(frozen=True)
class Knots:
    """Edge-aware bilinear interpolation from a knot grid to the pixels of each view."""

    shape: tuple[int, int]  # knots per column and row
    log_depth: torch.Tensor  # (V, H, W)
    at_knot: torch.Tensor  # (V, K), log-depth at the knots
    tau: float

    @classmethod
    def build(cls, log_depth: torch.Tensor, spacing: int, tau: float) -> "Knots":
        """Place knots at most ``spacing`` pixels apart, the outer ones on the border."""
        _, height, width = log_depth.shape
        shape = tuple(-(-(n - 1) // spacing) + 1 for n in (height, width))
        rows, cols = (
            torch.linspace(0, n - 1, count, device=log_depth.device).round().long()
            for n, count in zip((height, width), shape, strict=True)
        )
        return cls(shape, log_depth, log_depth[:, rows][:, :, cols].flatten(1), tau)

    def weights(self, view: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> tuple:
        """Return the knots ``(N, 4)`` around each pixel and their weights, summing to 1."""
        _, height, width = self.log_depth.shape
        rows, cols = self.shape
        y = v.double() * (rows - 1) / (height - 1)
        x = u.double() * (cols - 1) / (width - 1)
        top, left = y.long().clamp_max(rows - 2), x.long().clamp_max(cols - 2)
        fy, fx = y - top, x - left
        corner = top * cols + left
        knot = torch.stack((corner, corner + 1, corner + cols, corner + cols + 1), dim=-1)
        bilinear = torch.stack(((1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx), dim=-1)
        gap = self.at_knot[view[:, None], knot] - self.log_depth[view, v, u][:, None]
        weight = bilinear * (torch.exp(-0.5 * (gap / self.tau) ** 2) + BLEED)
        return knot, weight / weight.sum(-1, keepdim=True)

    def stiffness(self, images: torch.Tensor, sigma_image: float) -> torch.Tensor:
        """Return the knot graph Laplacian ``(V, K, K)`` of the pixels' color-weighted one.

        Pixel edges between two knots act in series along a row and in parallel across
        rows, so their weights combine by a harmonic and then an arithmetic mean.
        """
        views, (rows, cols) = len(images), self.shape
        colors = images.double()
        out = colors.new_zeros(views, rows * cols, rows * cols)
        index = torch.arange(rows * cols, device=images.device).reshape(rows, cols)
        for axis, size in ((2, (rows, cols - 1)), (1, (rows - 1, cols))):
            distance = colors.diff(dim=axis).square().sum(-1)
            resistance = 1 / torch.exp(-distance / (2 * sigma_image**2)).clamp_min(W_MIN)
            series = (len_if(resistance, axis, 1, size[0]), len_if(resistance, axis, 2, size[1]))
            path = 1 / functional.adaptive_avg_pool2d(resistance, series)
            weight = functional.adaptive_avg_pool2d(path, size).flatten(1)
            a = index[: size[0], : size[1]].flatten()
            b = a + (1 if axis == 2 else cols)  # noqa: PLR2004 - the column axis
            out[:, a, a] += weight
            out[:, b, b] += weight
            out[:, a, b] -= weight
            out[:, b, a] -= weight
        return out

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        """Interpolate knot values ``(V, K)`` to all pixels ``(V, H, W)``."""
        views, height, width = self.log_depth.shape
        out = []
        pixel = torch.arange(height * width, device=x.device)
        for view in range(views):
            knot, weight = self.weights(torch.full_like(pixel, view), pixel % width, pixel // width)
            out.append((weight * x[view][knot]).sum(-1).reshape(height, width))
        return torch.stack(out)


def len_if(values: torch.Tensor, axis: int, path: int, pooled: int) -> int:
    """Size of dimension ``path`` after pooling along ``axis`` only."""
    return pooled if path == axis else values.shape[path]


@dataclass(frozen=True)
class Samples:
    """Pixels where the correction is read: their view, knots and weights."""

    view: torch.Tensor  # (N,)
    knot: torch.Tensor  # (N, 4), index into K
    weight: torch.Tensor  # (N, 4)

    def read(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``B x`` at the samples."""
        return (self.weight * x[self.view[:, None], self.knot]).sum(-1)

    def add_hessian(self, out: torch.Tensor, scale: torch.Tensor) -> None:
        """Add ``sum_n scale_n b_n b_n^T`` to the per-view blocks ``(V, K, K)``."""
        count = out.shape[1]
        code = (self.view[:, None] * count + self.knot)[:, :, None] * count + self.knot[:, None]
        value = scale[:, None, None] * self.weight[:, :, None] * self.weight[:, None]
        out.view(-1).index_add_(0, code.flatten(), value.flatten())

    def add_rows(self, out: torch.Tensor, value: torch.Tensor) -> None:
        """Add ``sum_n b_n value_n^T`` to ``(V, K, C)`` for values ``(N, C)``."""
        code = (self.view[:, None] * out.shape[1] + self.knot).flatten()
        rows = (self.weight[..., None] * value[:, None]).flatten(0, 1)
        out.flatten(0, 1).index_add_(0, code, rows)


@dataclass(frozen=True)
class BundleResult:
    """Refined cameras and depth, and ``E`` at the start and after every step."""

    cameras: Cameras
    depth: torch.Tensor  # (V, H, W), float64
    energy: tuple[float, ...]


class BundleProblem:
    """The energy ``E`` and its Gauss-Newton step."""

    def __init__(
        self,
        images: torch.Tensor,
        cameras: Cameras,
        depth: torch.Tensor,
        matches: Matches,
        cfg: ResDBAConfig,
    ) -> None:
        """Precompute everything that stays constant during the solve."""
        self.cfg = cfg
        views, height, width = depth.shape
        self.home = cameras.world_to_cam.double()
        self.knots = Knots.build(depth.double().log(), cfg.grid, cfg.snap_tau)
        self.k = cameras.k.double()
        self.uv = matches.uv_i.double()
        self.observations = Observations.build(self.k, matches)
        spread = (cfg.sigma_focal, cfg.sigma_center * width, cfg.sigma_center * width)
        self.lens_trust = depth.new_tensor(spread, dtype=torch.double) ** -2
        self.log_depth = self.knots.log_depth[
            matches.view_i, matches.uv_i[:, 1], matches.uv_i[:, 0]
        ]
        u, v = matches.uv_i.unbind(-1)
        self.at_match = Samples(matches.view_i, *self.knots.weights(matches.view_i, u, v))
        view, v, u = torch.meshgrid(
            torch.arange(views, device=depth.device),
            torch.arange(cfg.stride // 2, height, cfg.stride, device=depth.device),
            torch.arange(cfg.stride // 2, width, cfg.stride, device=depth.device),
            indexing="ij",
        )
        view, u, v = view.flatten(), u.flatten(), v.flatten()
        self.at_pixel = Samples(view, *self.knots.weights(view, u, v))
        self.area = float(height * width * views) / len(view)
        self.stiffness = self.knots.stiffness(images, cfg.sigma_image) / cfg.sigma_smooth**2
        ones = torch.ones(3, dtype=torch.double, device=depth.device)
        scale = depth.double().median()
        self.trust = torch.cat((ones, ones / scale**2)) / cfg.sigma_pose**2

    def seen(self, lens: torch.Tensor) -> Observations:
        """Return the matches under the intrinsics corrected by ``lens``."""
        if not self.cfg.optimize_intrinsics:
            return self.observations
        k = corrected(self.k, lens)
        view = self.observations.view_i
        ray = lift(k[view], torch.ones_like(self.uv[:, 0]), self.uv)
        return replace(self.observations, k=k, ray=ray)

    def drift(self, pose: torch.Tensor) -> torch.Tensor:
        """First-order twists ``(V, 6)`` from the given poses to ``pose``."""
        moved = pose @ invert_se3(self.home)
        odd = (moved - moved.mT) / 2
        return torch.stack((odd[:, 2, 1], odd[:, 0, 2], odd[:, 1, 0], *moved[:, :3, 3].T), dim=-1)

    def energy(
        self, pose: torch.Tensor, x: torch.Tensor, lens: torch.Tensor, cutoff: float
    ) -> tuple[float, float]:
        """Return ``E`` and the share of matches that fall behind their target camera."""
        cfg = self.cfg
        log_depth = self.log_depth + self.at_match.read(x)
        data, behind = x.new_zeros(()), 0
        for rows, obs in self.seen(lens).chunks():
            residual, hidden = obs.residuals(pose, log_depth[rows])
            data = data + robust_cost(obs.mahalanobis(residual), cutoff).sum()
            behind += int(hidden.sum())
        gap = self.at_pixel.read(x) / cfg.sigma_anchor
        total = (
            cfg.match_weight * data
            + self.area * robust_cost(gap.square(), cfg.c_anchor).sum()
            + 0.5 * torch.einsum("vk,vkl,vl->", x, self.stiffness, x)
            + 0.5 * (self.trust * self.drift(pose).square()).sum()
            + 0.5 * (self.lens_trust * lens.square()).sum()
        )
        return float(total), behind / len(log_depth)

    def step(
        self, pose: torch.Tensor, x: torch.Tensor, lens: torch.Tensor, cutoff: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve one Gauss-Newton system exactly for twists, knots and intrinsics."""
        cfg = self.cfg
        views, count = x.shape
        gap = self.at_pixel.read(x)
        yielded = robust_weight((gap / cfg.sigma_anchor) ** 2, cfg.c_anchor)
        anchor = self.area * yielded / cfg.sigma_anchor**2
        hessian = self.stiffness.clone()
        gradient = self.stiffness @ x[..., None]
        self.at_pixel.add_hessian(hessian, anchor)
        self.at_pixel.add_rows(gradient, (anchor * gap)[:, None])
        force = self.trust * self.drift(pose)
        block = x.new_zeros(views * views, DOF, DOF)  # every ordered pair of views
        coupling = x.new_zeros(views * count * views, DOF)  # knot x camera
        lens_block, lens_force = torch.diag(self.lens_trust), self.lens_trust * lens
        lens_camera, lens_knot = x.new_zeros(views, DOF, LENS), x.new_zeros(views, count, LENS)

        for rows, obs in self.seen(lens).chunks():
            at = Samples(
                self.at_match.view[rows], self.at_match.knot[rows], self.at_match.weight[rows]
            )
            residual, d_depth, d_i, d_j = obs.jacobians(pose, self.log_depth[rows] + at.read(x))
            weight = cfg.match_weight * robust_weight(obs.mahalanobis(residual), cutoff)
            whitener = weight.sqrt()[:, None, None] * obs.whitener
            error = (whitener @ residual[..., None])[..., 0]
            a = (whitener @ d_depth[..., None])[..., 0]
            b = torch.stack((whitener @ d_i, whitener @ d_j), dim=1)  # (M, 2 sides, 2, 6)
            side = torch.stack((obs.view_i, obs.view_j), dim=1)  # (M, 2)
            at.add_hessian(hessian, a.square().sum(-1))
            at.add_rows(gradient, (a * error).sum(-1, keepdim=True))
            code = side[:, :, None] * views + side[:, None]
            product = torch.einsum("mpac,mqad->mpqcd", b, b)
            block.index_add_(0, code.flatten(), product.flatten(0, 2))
            pull = torch.einsum("mpac,ma->mpc", b, error)
            force.index_add_(0, side.flatten(), pull.flatten(0, 1))
            mixed = torch.einsum("mpac,ma->mpc", b, a)
            code = (obs.view_i[:, None] * count + at.knot)[:, :, None] * views + side[:, None]
            value = at.weight[:, :, None, None] * mixed[:, None]  # (M, 4 knots, 2 sides, 6)
            coupling.index_add_(0, code.flatten(), value.flatten(0, 2))
            if cfg.optimize_intrinsics:
                c = whitener @ lens_jacobian(obs, pose, self.log_depth[rows] + at.read(x))
                lens_block = lens_block + torch.einsum("mac,mad->cd", c, c)
                lens_force = lens_force + torch.einsum("mac,ma->c", c, error)
                at.add_rows(lens_knot, torch.einsum("mac,ma->mc", c, a))
                cross = torch.einsum("mpac,mad->mpcd", b, c)
                lens_camera.index_add_(0, side.flatten(), cross.flatten(0, 1))

        camera = block.reshape(views, views, DOF, DOF).permute(0, 2, 1, 3)
        camera = camera.reshape(views * DOF, views * DOF) + torch.diag(self.trust.repeat(views))
        force, coupling = force.flatten(), coupling.reshape(views, count, views * DOF)
        if cfg.optimize_intrinsics:
            edge = lens_camera.flatten(0, 1)
            camera = torch.cat((torch.cat((camera, edge), 1), torch.cat((edge.mT, lens_block), 1)))
            force, coupling = torch.cat((force, lens_force)), torch.cat((coupling, lens_knot), -1)
        shift, change = solve_arrow(hessian, coupling, gradient, camera, force)
        twists, bend = shift.split((views * DOF, len(shift) - views * DOF))
        return twists.reshape(views, DOF), change, bend if len(bend) else torch.zeros_like(lens)


def bundle_adjust(
    images: torch.Tensor,
    cameras: Cameras,
    depth: torch.Tensor,
    matches: Matches,
    cfg: ResDBAConfig,
) -> BundleResult:
    """Descend ``E`` by Gauss-Newton steps, each halved until it lowers ``E``.

    Behind its camera a match has no useful gradient, so a step may not push more than
    ``behind_max`` of them there, or more than already started there. The matches' cutoff
    falls from ``c_start`` to ``c_reproj`` over the first steps, so that large errors move.
    """
    problem = BundleProblem(images, cameras, depth, matches, cfg)
    pose = problem.home.clone()
    x = torch.zeros_like(problem.knots.at_knot)
    lens = torch.zeros_like(problem.lens_trust)
    cutoff = cfg.c_start
    first, behind = problem.energy(pose, x, lens, cutoff)
    energy, allowed = [first], max(cfg.behind_max, behind)
    for _ in range(cfg.gn_iters):
        shift, change, turn = problem.step(pose, x, lens, cutoff)
        shift = shift.clamp(-cfg.step_max, cfg.step_max)
        change = change.clamp(-cfg.step_max, cfg.step_max)
        for scale in STEPS:
            trial = pose.clone()
            trial[1:] = se3_exp(scale * shift[1:]) @ pose[1:]
            moved = (x + scale * change).clamp(-cfg.delta_max, cfg.delta_max)
            bent = lens + scale * turn
            cost, behind = problem.energy(trial, moved, bent, cutoff)
            if cost < energy[-1] and behind <= allowed:
                break
        else:
            if cutoff <= cfg.c_reproj:
                break
            trial, moved, bent, cost = pose, x, lens, energy[-1]
        done = (energy[-1] - cost) / energy[-1] < cfg.rel_tol and cutoff <= cfg.c_reproj
        pose, x, lens = trial, moved, bent
        energy.append(cost)
        if done:
            break
        if cutoff > cfg.c_reproj:
            cutoff = max(cutoff / 3, cfg.c_reproj)
            energy[-1], _ = problem.energy(pose, x, lens, cutoff)
    refined = (problem.knots.log_depth + problem.knots.expand(x)).exp()
    k = corrected(problem.k, lens).to(cameras.k) if cfg.optimize_intrinsics else cameras.k
    return BundleResult(Cameras(k, pose.to(cameras.world_to_cam)), refined, tuple(energy))


def solve_arrow(
    hessian: torch.Tensor,
    coupling: torch.Tensor,
    gradient: torch.Tensor,
    shared: torch.Tensor,
    force: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve one dense block ``(V, K, K)`` per view bordered by ``shared (C, C)`` unknowns.

    The knots are eliminated by Cholesky factorization; the first camera stays fixed.
    """
    hessian.diagonal(dim1=1, dim2=2).add_(FLOOR)
    factor = torch.linalg.cholesky(hessian)
    half = torch.cat((coupling, gradient), dim=-1)
    half = torch.linalg.solve_triangular(factor, half, upper=False)
    rows = half.flatten(0, 1)  # (V K, C + 1); one product needs no copy of this block
    gram = rows.mT @ rows
    reduced, force = shared - gram[:-1, :-1], force - gram[:-1, -1]
    free = reduced[DOF:, DOF:]
    free = free + FLOOR * torch.diag(free.diagonal().clamp_min(1.0))
    shift = torch.zeros_like(force)
    shift[DOF:] = torch.linalg.solve(free, -force[DOF:])
    tail = -half[..., -1:] - half[..., :-1] @ shift[:, None]
    change = torch.linalg.solve_triangular(factor.mT, tail, upper=True)[..., 0]
    return shift, change


def corrected(k: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Scale the focal lengths of ``(V, 3, 3)`` by ``exp(lens[0])`` and shift the centers."""
    scale = torch.ones_like(k)
    scale[:, 0, 0] = scale[:, 1, 1] = lens[0].exp()
    offset = torch.zeros_like(k)
    offset[:, :2, 2] = lens[1:]
    return k * scale + offset


def lens_jacobian(obs: Observations, pose: torch.Tensor, log_depth: torch.Tensor) -> torch.Tensor:
    """Differentiate the pixel errors, ``(M, 2, 3)``, by ``(log f, cx, cy)`` of all views."""
    _, points, rotation = obs.points(pose, log_depth)
    k_i, k_j = obs.k[obs.view_i], obs.k[obs.view_j]
    x, y, z = points.unbind(-1)
    inverse = torch.where(z > Z_MIN, 1 / z.clamp_min(Z_MIN), torch.zeros_like(z))
    a, b = x * inverse, y * inverse
    zero, one = torch.zeros_like(z), torch.ones_like(z)
    perspective = torch.stack((inverse, zero, -a * inverse, zero, inverse, -b * inverse), dim=-1)
    d_point = k_j[:, :2, :2] @ perspective.reshape(-1, 2, 3)
    fx, fy = k_i[:, 0, 0], k_i[:, 1, 1]
    d_ray = torch.stack((-obs.ray[:, 0], -1 / fx, zero, -obs.ray[:, 1], zero, -1 / fy), dim=-1)
    moved = d_point @ rotation[..., :2] @ d_ray.reshape(-1, 2, 3) * log_depth.exp()[:, None, None]
    direct = torch.stack((k_j[:, 0, 0] * a, one, zero, k_j[:, 1, 1] * b, zero, one), dim=-1)
    return moved + direct.reshape(-1, 2, 3) * (z > Z_MIN)[:, None, None]
