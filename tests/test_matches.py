"""Correspondence extraction and the thin model wrappers, with fake models."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from resdba.cameras import normalize_pixels, pixel_grid
from resdba.config import ResDBAConfig
from resdba.matches import (
    DirectedWarp,
    Matches,
    RoMaV2Matcher,
    clamp_precision,
    grid_correspondences,
)
from resdba.priors import DepthProPredictor

HEIGHT, WIDTH = 12, 16
GRID = (24, 64)  # a finer, anisotropically scaled network grid


def shifted_warp(shift_u: float, shift_v: float, precision: tuple) -> DirectedWarp:
    """Build a translation by ``shift`` image pixels, predicted on the network grid."""
    grid_h, grid_w = GRID
    like = torch.zeros(1, dtype=torch.float64)
    uv = pixel_grid(grid_h, grid_w, like)
    in_image = (uv + 0.5) * uv.new_tensor([WIDTH / grid_w, HEIGHT / grid_h]) - 0.5
    target = in_image + uv.new_tensor([shift_u, shift_v])
    p00, p01, p11 = precision
    matrix = torch.tensor([[p00, p01], [p01, p11]], dtype=torch.float64)
    return DirectedWarp(
        normalize_pixels(target, HEIGHT, WIDTH),
        torch.ones(GRID, dtype=torch.float64),
        matrix.expand(*GRID, 2, 2),
    )


def test_extracts_subpixel_targets_on_the_stride_grid() -> None:
    forward = shifted_warp(3.25, -1.5, (0.1, 0.02, 0.4))
    backward = shifted_warp(-3.25, 1.5, (1.0, 0.0, 1.0))
    uv_i, uv_j, precision = grid_correspondences(forward, backward, (HEIGHT, WIDTH), ResDBAConfig())
    assert (uv_i % 2 == 0).all()
    expected = uv_i + uv_i.new_tensor([3.25, -1.5], dtype=torch.float64)
    torch.testing.assert_close(uv_j, expected, atol=1e-9, rtol=0)
    # Every kept target lies inside the image, and none that fits is dropped.
    assert (uv_j >= -0.5).all()
    assert (uv_j <= uv_j.new_tensor([WIDTH - 0.5, HEIGHT - 0.5])).all()
    assert len(uv_i) == 7 * 5  # u = 0, 2, ..., 12 and v = 2, 4, ..., 10
    # The grid is 4x finer than the image across and 2x down.
    wanted = uv_j.new_tensor([0.1 * 16, 0.02 * 8, 0.4 * 4]).expand_as(precision)
    torch.testing.assert_close(precision, wanted, atol=1e-12, rtol=0)


def test_filters_low_overlap_and_cycle_inconsistency() -> None:
    cfg = ResDBAConfig()
    forward = shifted_warp(2.0, 0.0, (1.0, 0.0, 1.0))
    consistent = shifted_warp(-2.0, 0.0, (1.0, 0.0, 1.0))
    size = (HEIGHT, WIDTH)
    total = len(grid_correspondences(forward, consistent, size, cfg)[0])
    assert total > 0
    # 1.4 px of cycle error passes the 1.5 px threshold and 1.6 px does not.
    near = shifted_warp(-3.4, 0.0, (1.0, 0.0, 1.0))
    far = shifted_warp(-3.6, 0.0, (1.0, 0.0, 1.0))
    assert len(grid_correspondences(forward, near, size, cfg)[0]) > 0
    assert len(grid_correspondences(forward, far, size, cfg)[0]) == 0
    unsure = DirectedWarp(forward.warp, 0.49 * forward.overlap, forward.precision)
    assert len(grid_correspondences(unsure, consistent, size, cfg)[0]) == 0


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


def test_roma_wrapper_maps_both_directions(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_device = ModuleType("romav2.device")
    fake_device.device = torch.device("cpu")
    monkeypatch.setitem(sys.modules, "romav2.device", fake_device)
    seen = []

    def match(a: torch.Tensor, b: torch.Tensor) -> dict[str, torch.Tensor]:
        seen.append((a.shape, b.shape))
        preds = {}
        for value, way in enumerate(("AB", "BA")):
            preds[f"warp_{way}"] = torch.full((1, 4, 4, 2), float(value))
            preds[f"overlap_{way}"] = torch.full((1, 4, 4, 1), float(value))
            preds[f"precision_{way}"] = torch.full((1, 4, 4, 2, 2), float(value))
        return preds

    matcher = RoMaV2Matcher()
    matcher.model = SimpleNamespace(match=match)
    ab, ba = matcher(torch.zeros(5, 6, 3), torch.zeros(5, 6, 3))
    assert seen == [((1, 3, 5, 6), (1, 3, 5, 6))]
    assert ab.warp.shape == (4, 4, 2)
    assert ab.overlap.shape == (4, 4)
    assert ab.precision.shape == (4, 4, 2, 2)
    assert ab.warp.max() == 0
    assert ba.warp.min() == 1


def fake_correlation(
    feature0: torch.Tensor,
    feature1: torch.Tensor,
    warp: torch.Tensor,
    local_window: torch.Tensor,
    batch: int,
    window: int,
    channels: int,
    _radius: int,
    height: int,
    width: int,
) -> torch.Tensor:
    assert feature0.shape == (batch, channels, height, width)
    assert warp.shape == (batch, height, width, 2)
    pixel = feature0.sum(1, keepdim=True) + warp.sum(-1)[:, None] + feature1.mean()
    return pixel * local_window.sum(-1).reshape(1, window, 1, 1)


@pytest.mark.parametrize("compiled", [None, object()])
def test_pytorch_correlation_fallback_is_chunked_exactly(
    monkeypatch: pytest.MonkeyPatch, compiled: object
) -> None:
    class Model:
        Cfg = dict

        def __init__(self, cfg: dict) -> None:
            self.cfg = cfg

    package = ModuleType("romav2")
    package.RoMaV2 = Model
    package.local_correlation = SimpleNamespace(
        local_corr=compiled, native_torch_local_corr=fake_correlation
    )
    monkeypatch.setitem(sys.modules, "romav2", package)
    assert RoMaV2Matcher().model.cfg == {"setting": "precise"}

    installed = package.local_correlation.native_torch_local_corr
    if compiled is not None:
        assert installed is fake_correlation
        return
    assert installed is not fake_correlation
    generator = torch.Generator().manual_seed(0)
    arguments = (
        torch.rand(2, 3, 70, 5, generator=generator),
        torch.rand(2, 3, 70, 5, generator=generator),
        torch.rand(2, 70, 5, 2, generator=generator),
        torch.rand(1, 9, 2, generator=generator),
        2,
        9,
        3,
        1,
        70,
        5,
    )
    torch.testing.assert_close(installed(*arguments), fake_correlation(*arguments))


def test_depthpro_wrapper_runs_bfloat16_and_resizes_to_the_input() -> None:
    calls = {}

    class Processor:
        def __call__(self, **kwargs: object) -> dict[str, torch.Tensor]:
            calls["processor"] = kwargs
            return {"pixel_values": kwargs["images"][None]}

        def post_process_depth_estimation(
            self, outputs: SimpleNamespace, target_sizes: list
        ) -> list[dict[str, torch.Tensor]]:
            calls["dtype_out"] = outputs.predicted_depth.dtype
            return [{"predicted_depth": torch.ones(target_sizes[0])}]

    def model(pixel_values: torch.Tensor) -> SimpleNamespace:
        calls["dtype_in"] = pixel_values.dtype
        return SimpleNamespace(
            predicted_depth=torch.ones(1, 4, 4, dtype=torch.bfloat16),
            field_of_view=torch.ones(1, dtype=torch.bfloat16),
        )

    predictor = DepthProPredictor("cpu")
    predictor.components = (Processor(), model)
    assert predictor(torch.zeros(5, 6, 3)).shape == (5, 6)
    assert calls["processor"]["do_rescale"] is False
    assert calls["processor"]["images"].shape == (3, 5, 6)
    assert calls["dtype_in"] == torch.bfloat16
    assert calls["dtype_out"] == torch.float32
