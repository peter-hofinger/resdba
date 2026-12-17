"""Correspondence extraction from dense two-way warps."""

import pytest
import torch

from resdba.cameras import normalize_pixels, pixel_grid
from resdba.config import ResDBAConfig
from resdba.matches import Matches, clamp_precision, consistent_matches

HEIGHT, WIDTH = 12, 16
SIZE = (HEIGHT, WIDTH)
GRID = (24, 64)  # a finer, anisotropically scaled network grid
CFG = ResDBAConfig(stride=2)


def shifted(
    there: tuple, back: tuple, precision: tuple = (WIDTH**2, 0.0, HEIGHT**2), overlap: float = 1.0
) -> Matches:
    """Read translations ``0 -> 1`` and ``1 -> 0``, precision per unit of the image side."""
    grid_h, grid_w = GRID
    uv = pixel_grid(grid_h, grid_w, torch.zeros(1, dtype=torch.float64))
    in_image = (uv + 0.5) * uv.new_tensor([WIDTH / grid_w, HEIGHT / grid_h]) - 0.5
    target = in_image + uv.new_tensor([there, back])[:, None, None]
    decoded = (
        torch.tensor([[0, 1], [1, 0]]),
        normalize_pixels(target, HEIGHT, WIDTH),
        torch.full((2, *GRID), overlap),
        torch.tensor(precision).expand(2, *GRID, 3),
    )
    found = consistent_matches(iter([decoded]), SIZE, CFG)
    rows = found.view_i == 0
    return Matches(*(getattr(found, name)[rows] for name in Matches.__dataclass_fields__))


def test_extracts_subpixel_targets_on_the_stride_grid() -> None:
    per_side = (1.6 * WIDTH**2, 0.16 * WIDTH * HEIGHT, 1.6 * HEIGHT**2)
    found = shifted((3.25, -1.25), (-3.25, 1.25), per_side)
    assert (found.uv_i % 2 == 1).all()
    expected = found.uv_i + torch.tensor([3.25, -1.25], dtype=torch.float64)
    torch.testing.assert_close(found.uv_j, expected, atol=1e-4, rtol=0)
    # Every kept target lies inside the image, and none that fits is dropped.
    assert (found.uv_j >= -0.5).all()
    assert (found.uv_j <= torch.tensor([WIDTH - 0.5, HEIGHT - 0.5])).all()
    assert len(found) == 6 * 6  # u = 1, 3, ..., 11 and v = 1, 3, ..., 11
    # Neither the network grid nor its input size changes the unit.
    wanted = torch.tensor([1.6, 0.16, 1.6], dtype=torch.float64)
    torch.testing.assert_close(found.precision, wanted.expand(len(found), 3), atol=1e-5, rtol=0)


def test_filters_low_overlap_and_cycle_inconsistency() -> None:
    assert len(shifted((2.0, 0.0), (-2.0, 0.0))) > 0
    # 1.4 px of cycle error passes the 1.5 px threshold and 1.6 px does not.
    assert len(shifted((2.0, 0.0), (-3.4, 0.0))) > 0
    assert len(shifted((2.0, 0.0), (-3.6, 0.0))) == 0
    assert len(shifted((2.0, 0.0), (-2.0, 0.0), overlap=0.49)) == 0


def test_closed_form_eigenvalue_clamp_matches_eigh() -> None:
    generator = torch.Generator().manual_seed(0)
    factor = 3 * torch.randn(500, 2, 2, generator=generator, dtype=torch.float64)
    matrices = factor @ factor.mT
    matrices[0] = torch.eye(2) * 50  # isotropic, above the range
    matrices[1] = torch.eye(2) * 0.01  # isotropic, below the range
    matrices[2] = torch.tensor([[0.5, 0.0], [0.0, 40.0]])
    packed = torch.stack((matrices[:, 0, 0], matrices[:, 0, 1], matrices[:, 1, 1]), dim=-1)

    values, vectors = torch.linalg.eigh(matrices)
    expected = vectors @ torch.diag_embed(values.clamp(0.1, 10.0)) @ vectors.mT
    p00, p01, p11 = clamp_precision(packed, 0.1, 10.0).unbind(-1)
    actual = torch.stack((p00, p01, p01, p11), dim=-1).reshape(-1, 2, 2)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)


def test_matches_reject_invalid_tensors() -> None:
    zero, one = torch.zeros(1, dtype=torch.long), torch.ones(1, dtype=torch.long)
    uv = torch.zeros(1, 2, dtype=torch.long)
    target = torch.zeros(1, 2)
    good = torch.tensor([[1.0, 0.0, 1.0]])
    Matches(zero, one, uv, target, good).check_bounds(2, 4, 4)
    with pytest.raises(ValueError, match="SPD"):
        Matches(zero, one, uv, target, torch.tensor([[1.0, 2.0, 1.0]]))
    with pytest.raises(ValueError, match="itself"):
        Matches(zero, zero, uv, target, good)
    with pytest.raises(ValueError, match="finite"):
        Matches(zero, one, uv, target / 0, good)
    with pytest.raises(ValueError, match="source pixel"):
        Matches(zero, one, uv + 4, target, good).check_bounds(2, 4, 4)
    with pytest.raises(ValueError, match="view index"):
        Matches(zero, one, uv, target, good).check_bounds(1, 4, 4)
