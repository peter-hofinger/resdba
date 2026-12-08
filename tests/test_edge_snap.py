import pytest
import torch

from resdba import edge_snap
from resdba.edge_snap import snap_edges

RADIUS, TAU = 7, 0.05
HEIGHT, WIDTH = 40, 64
# Inverse-depth planes (offset, d/du, d/dv) of the left, foreground side.
FALLING = (0.55, -0.0012, 0.0007)  # stays inside the donor window's value range
RISING = (0.52, 0.0012, 0.0)  # tilts past the window maximum towards the edge


def slanted_step(
    slant: float, plane: tuple[float, float, float] = FALLING
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two slanted planes meeting at an edge, blurred over a 5-pixel ramp.

    Returns the true depth, the blurred depth and the signed column offset of every
    pixel from the first background column.
    """
    v, u = torch.meshgrid(
        torch.arange(HEIGHT, dtype=torch.float64),
        torch.arange(WIDTH, dtype=torch.float64),
        indexing="ij",
    )
    foreground = 1 / (plane[0] + plane[1] * u + plane[2] * v)
    background = 1 / (0.22 - 0.0004 * u + 0.0003 * v)
    offset = u - (32 + torch.round(slant * (v - HEIGHT / 2)))
    truth = torch.where(offset < 0, foreground, background)
    blend = (offset + 3) / 6
    blurred = torch.where(offset.abs() <= 2, (1 - blend) * foreground + blend * background, truth)
    return truth[None], blurred[None], offset[None]


@pytest.mark.parametrize("slant", [0.0, 0.5])
def test_snaps_ramps_onto_their_slanted_planes(slant: float) -> None:
    truth, blurred, offset = slanted_step(slant)
    prior = 0.4 * truth**1.1  # sharp edges, unknown scale and mild distortion
    snapped = snap_edges(blurred, prior, radius=RADIUS, tau=TAU)

    ramp = offset.abs() <= 2
    assert (blurred - truth)[ramp].abs().min() > 0.1
    assert (snapped - truth)[ramp].abs().max() < 1e-4
    # Away from the edge nothing changes, not even by rounding.
    interior = offset.abs() > 4
    assert interior.sum() > 0.8 * interior.numel()
    assert torch.equal(snapped[interior], blurred[interior])
    assert (snapped - truth).abs().max() < 1e-4


def test_foreground_tilting_past_the_window_range_never_jumps_to_the_background() -> None:
    truth, blurred, offset = slanted_step(0.0, RISING)
    prior = 0.4 * truth**1.1
    snapped = snap_edges(blurred, prior, radius=RADIUS, tau=TAU)

    assert (offset.abs() <= 3).sum() == 280  # ramp pixels, including both clean rims
    # The surfaces differ by a factor of more than two in depth.
    assert ((snapped / truth).log().abs() > 0.1).sum() == 0
    # Two columns lie past the window maximum, which is the value three columns
    # before the edge, so they are clamped at most two pixels' worth of slope short.
    error = (1 / snapped - 1 / truth).abs()
    beyond = (offset == -2) | (offset == -1)
    assert error[beyond].max() <= 2 * RISING[1] + 1e-12
    assert error[~beyond].max() < 1e-12

    scaled = snap_edges(8.0 * blurred, 0.25 * prior, radius=RADIUS, tau=TAU)
    assert (scaled / 8.0 - snapped).abs().max() < 1e-12


def test_exact_scale_invariance() -> None:
    generator = torch.Generator().manual_seed(0)
    _, blurred, offset = slanted_step(0.3)
    depth = blurred.repeat(2, 1, 1)
    depth *= (0.01 * torch.randn(depth.shape, generator=generator, dtype=torch.float64)).exp()
    prior = (blurred * torch.where(offset < 0, 1.0, 1.2)).repeat(2, 1, 1)
    prior *= (0.01 * torch.randn(prior.shape, generator=generator, dtype=torch.float64)).exp()

    base = snap_edges(depth, prior, radius=RADIUS, tau=TAU)
    scaled = snap_edges(8.0 * depth, 0.25 * prior, radius=RADIUS, tau=TAU)
    assert (base != depth).sum() > 200
    assert (scaled / 8.0 - base).abs().max() < 1e-12


def test_snapped_values_stay_inside_their_window_range() -> None:
    generator = torch.Generator().manual_seed(1)
    _, blurred, _ = slanted_step(0.3)
    depth = blurred * (0.02 * torch.randn(blurred.shape, generator=generator)).double().exp()
    snapped = snap_edges(depth, blurred, radius=RADIUS, tau=TAU)
    changed = (snapped != depth)[0].nonzero()
    assert len(changed) > 200
    rho = 1 / depth[0]
    for v, u in changed.tolist():
        window = rho[max(v - RADIUS, 0) : v + RADIUS + 1, max(u - RADIUS, 0) : u + RADIUS + 1]
        assert window.min() - 1e-12 <= 1 / snapped[0, v, u] <= window.max() + 1e-12


def test_pixels_without_a_valid_donor_are_unchanged() -> None:
    # A checkerboard makes every pixel a ramp pixel, so there is no clean donor.
    board = torch.arange(12)[:, None] + torch.arange(12)
    depth = torch.where(board % 2 == 0, 1.0, 2.0).double()[None]
    snapped = snap_edges(depth, depth, radius=RADIUS, tau=TAU)
    assert torch.isfinite(snapped).all()
    assert torch.equal(snapped, depth)


def test_smooth_depth_is_untouched() -> None:
    truth, _, _ = slanted_step(0.0)
    plane = truth[:, :, :24]
    assert torch.equal(snap_edges(plane, plane, radius=RADIUS, tau=TAU), plane)


def test_chunking_does_not_change_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    truth, blurred, _ = slanted_step(0.5)
    whole = snap_edges(blurred, truth, radius=RADIUS, tau=TAU)
    monkeypatch.setattr(edge_snap, "CHUNK", 5)
    assert torch.equal(snap_edges(blurred, truth, radius=RADIUS, tau=TAU), whole)


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_rejects_invalid_depth_and_prior(bad: float) -> None:
    depth = torch.ones(1, 4, 4, dtype=torch.float64)
    broken = depth.clone()
    broken[0, 1, 1] = bad
    with pytest.raises(ValueError, match="depth"):
        snap_edges(broken, depth, radius=RADIUS, tau=TAU)
    with pytest.raises(ValueError, match="prior"):
        snap_edges(depth, broken, radius=RADIUS, tau=TAU)
