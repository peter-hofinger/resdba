from pathlib import Path

import numpy as np
import pytest
import torch

from resdba.cameras import normalize_pixels, pixel_grid
from resdba.config import ResDBAConfig
from resdba.matches import DirectedWarp, Matches, load_or_compute, match_views
from resdba.priors import prior_depths


class Counter:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> dict[str, np.ndarray]:
        self.calls += 1
        return {"values": np.arange(5.0) * self.calls}


def test_cache_hits_are_deterministic_and_keyed(tmp_path: Path) -> None:
    compute = Counter()
    first = load_or_compute(tmp_path, "item", {"a": 1, "b": 2}, compute)
    again = load_or_compute(tmp_path, "item", {"b": 2, "a": 1}, compute)
    assert compute.calls == 1
    np.testing.assert_array_equal(again["values"], first["values"])
    load_or_compute(tmp_path, "item", {"a": 1, "b": 3}, compute)
    assert compute.calls == 2
    assert len(list(tmp_path.glob("item-*.npz"))) == 2


def test_no_cache_directory_always_computes() -> None:
    compute = Counter()
    load_or_compute(None, "item", {}, compute)
    load_or_compute(None, "item", {}, compute)
    assert compute.calls == 2


def test_writes_a_temporary_sibling_then_replaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moves = []
    replace = Path.replace

    def spy(source: Path, target: Path) -> Path:
        moves.append((source, target, source.exists(), target.exists()))
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", spy)
    load_or_compute(tmp_path / "cache", "item", {}, Counter())
    ((source, target, source_existed, target_existed),) = moves
    assert source.parent == target.parent
    assert source_existed
    assert not target_existed
    assert list(target.parent.iterdir()) == [target]


def test_a_failed_write_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(handle: object, **_: object) -> None:
        handle.write(b"partial")
        message = "disk full"
        raise OSError(message)

    monkeypatch.setattr(np, "savez", crash)
    with pytest.raises(OSError, match="disk full"):
        load_or_compute(tmp_path, "item", {}, Counter())
    assert list(tmp_path.iterdir()) == []


class IdentityMatcher:
    """A fake matcher that maps every pixel onto itself."""

    def __init__(self, model_id: str = "fake", settings: dict | None = None) -> None:
        self.model_id = model_id
        self.settings = settings or {"resolution": 8}
        self.calls = 0

    def __call__(
        self, image_a: torch.Tensor, _image_b: torch.Tensor
    ) -> tuple[DirectedWarp, DirectedWarp]:
        self.calls += 1
        height, width = image_a.shape[:2]
        uv = pixel_grid(height, width, image_a.double())
        warp = DirectedWarp(
            normalize_pixels(uv, height, width),
            torch.ones(height, width),
            torch.eye(2).expand(height, width, 2, 2),
        )
        return warp, warp


def assert_same_matches(a: Matches, b: Matches) -> None:
    for name in ("view_i", "view_j", "uv_i", "uv_j", "precision"):
        assert torch.equal(getattr(a, name), getattr(b, name))


def test_match_cache_invalidates_on_any_input_change(tmp_path: Path) -> None:
    images = torch.rand(3, 8, 10, 3, generator=torch.Generator().manual_seed(0))
    cfg, pairs = ResDBAConfig(), [(0, 1), (1, 0)]
    matcher = IdentityMatcher()
    first = match_views(images, pairs, cfg, matcher, tmp_path)
    assert matcher.calls == 1
    # Same inputs hit the cache, also when the pair is only listed one way round.
    assert_same_matches(match_views(images, pairs, cfg, matcher, tmp_path), first)
    assert_same_matches(match_views(images, [(1, 0)], cfg, matcher, tmp_path), first)
    assert matcher.calls == 1

    changed = images.clone()
    changed[2, 0, 0, 0] = 1 - changed[2, 0, 0, 0]
    variants = (
        (changed, pairs, cfg, matcher),
        (images, [(0, 2)], cfg, matcher),
        (images, pairs, ResDBAConfig(cycle_max=2.0), matcher),
        (images, pairs, ResDBAConfig(precision_max=5.0), matcher),
        (images, pairs, cfg, IdentityMatcher(model_id="other")),
        (images, pairs, cfg, IdentityMatcher(settings={"resolution": 16})),
    )
    for expected_files, (batch, wanted, config, model) in enumerate(variants, start=2):
        match_views(batch, wanted, config, model, tmp_path)
        assert len(list(tmp_path.glob("matches-*.npz"))) == expected_files
    # Settings that matching does not use must not invalidate anything.
    match_views(images, pairs, ResDBAConfig(sigma_smooth=0.1), matcher, tmp_path)
    assert len(list(tmp_path.glob("matches-*.npz"))) == len(variants) + 1


class ConstantPredictor:
    def __init__(self, model_id: str = "fake", value: float = 2.0) -> None:
        self.model_id = model_id
        self.settings = {"value": value}
        self.calls = 0

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.settings["value"] + image.mean(-1)


def test_prior_is_cached_per_image(tmp_path: Path) -> None:
    images = torch.rand(2, 6, 7, 3, generator=torch.Generator().manual_seed(0))
    predictor = ConstantPredictor()
    first = prior_depths(images, predictor, tmp_path)
    assert first.shape == (2, 6, 7)
    assert predictor.calls == 2
    assert torch.equal(prior_depths(images, predictor, tmp_path), first)
    assert torch.equal(prior_depths(images.flip(0), predictor, tmp_path), first.flip(0))
    assert predictor.calls == 2

    changed = images.clone()
    changed[1] = 1 - changed[1]
    prior_depths(changed, predictor, tmp_path)
    assert predictor.calls == 3
    for other in (ConstantPredictor(model_id="other"), ConstantPredictor(value=3.0)):
        prior_depths(images, other, tmp_path)
        assert other.calls == 2
