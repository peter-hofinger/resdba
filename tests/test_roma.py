"""Scene-wise matching: the correlation identity, reuse of encodings and batching."""

import torch
from torch.nn import functional

from resdba.cameras import normalize_pixels, pixel_grid
from resdba.config import ResDBAConfig
from resdba.matches import clamp_precision, consistent_matches
from resdba.roma import SceneMatcher, lattice_correlation


def test_lattice_correlation_equals_sampling_every_window_position() -> None:
    generator = torch.Generator().manual_seed(0)
    batch, channels, height, width, radius = 2, 5, 9, 13, 3
    f0, f1 = torch.randn(2, batch, channels, height, width, generator=generator).double()
    # Some targets lie outside, where features count as zero.
    warp = 2.6 * torch.rand(batch, height, width, 2, generator=generator).double() - 1.3
    across = torch.linspace(
        -2 * radius / width, 2 * radius / width, 2 * radius + 1, dtype=torch.double
    )
    down = torch.linspace(
        -2 * radius / height, 2 * radius / height, 2 * radius + 1, dtype=torch.double
    )
    v, u = torch.meshgrid(down, across, indexing="ij")
    window = torch.stack((u, v), dim=-1).reshape(1, -1, 2)
    expected = torch.stack(
        [
            (f0 * functional.grid_sample(f1, warp + offset, align_corners=False)).sum(1)
            for offset in window[0]
        ],
        dim=1,
    )
    found = lattice_correlation(
        f0, f1, warp, window, batch, window.shape[1], channels, radius, height, width
    )
    torch.testing.assert_close(found, expected / channels**0.5, atol=1e-10, rtol=0)


SIZE = (12, 16)
SHIFTS = {(0, 1): (3.0, -1.0), (0, 2): (2.0, 2.0)}


class FakeRoMa(torch.nn.Module):
    """Views are told apart by their brightness; pairs are translations of `SHIFTS`."""

    anchor_width = 32

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.encoded = 0
        self.refiners = {"4": self.refine}

    def f(self, images: torch.Tensor) -> list[torch.Tensor]:
        self.encoded += len(images)
        view = images.mean((1, 2, 3)).mul(10).round()
        return [view.view(-1, 1, 1, 1).expand(-1, 2, 2, 3)] * 2

    @staticmethod
    def refiner_features(images: torch.Tensor) -> dict[int, torch.Tensor]:
        return {s: images[:, :1, ::s, ::s].permute(0, 2, 3, 1) for s in (1, 2, 4)}

    @staticmethod
    def matcher(f_a: list, f_b: list, **_: object) -> dict[str, torch.Tensor]:
        pairs = torch.stack((f_a[0], f_b[0]), dim=1)[:, :, 0, 0, 0].round().int().tolist()
        grid = pixel_grid(*SIZE, torch.zeros(1))
        out = {}
        for way, sign in (("AB", 1), ("BA", -1)):
            shift = torch.tensor([SHIFTS[tuple(p)] for p in pairs]) * sign
            target = grid + shift[:, None, None]
            out[f"warp_{way}"] = normalize_pixels(target, *SIZE)
            out[f"confidence_{way}"] = torch.full((len(pairs), *SIZE, 1), 9.0)
        return out

    @staticmethod
    def refine(*, prev_warp: torch.Tensor, f_A: torch.Tensor, **_: object) -> dict:  # noqa: N803
        batch, height, width, _ = prev_warp.shape
        assert f_A.shape[:3] == prev_warp.shape[:3]
        confidence = torch.tensor([9.0, 2.0, 0.0, 3.0]).expand(batch, height, width, 4)
        return {"warp": prev_warp, "confidence": confidence}


def test_every_view_is_encoded_once_and_pairs_are_matched_both_ways() -> None:
    images = torch.tensor([0.0, 0.1, 0.2])[:, None, None, None].expand(3, *SIZE, 3)
    model = FakeRoMa()
    matcher = SceneMatcher(model, size=32, stride=4, batch=1)
    descriptors = matcher.encode(images, batch=2)
    assert model.encoded == 3
    assert descriptors.shape == (3, 3)
    cfg = ResDBAConfig(stride=2)
    found = consistent_matches(matcher.decode(list(SHIFTS)), SIZE, cfg)
    whole = SceneMatcher(model, size=32, stride=4, batch=8)
    whole.encode(images)
    together = consistent_matches(whole.decode(list(SHIFTS)), SIZE, cfg)
    order = [m.view_i * 10 + m.view_j for m in (found, together)]
    assert set(order[0].tolist()) == {1, 2, 10, 20}
    assert torch.equal(order[0].bincount(), order[1].bincount())
    # The fake states precision 2 and 3 in pixels of its 32 x 32 input.
    wanted = torch.tensor([2.0 * (32 / SIZE[1]) ** 2, 0.0, 3.0 * (32 / SIZE[0]) ** 2])
    limits = cfg.precision_min, cfg.precision_max
    torch.testing.assert_close(
        found.precision[0], clamp_precision(wanted.double(), *limits), atol=1e-5, rtol=0
    )
    for (i, j), shift in SHIFTS.items():
        for a, b, sign in ((i, j, 1), (j, i, -1)):
            rows = (found.view_i == a) & (found.view_j == b)
            moved = found.uv_j[rows] - found.uv_i[rows]
            # The fake warp lives on a coarser grid, whose border is extrapolated flat.
            inner = ((found.uv_i[rows] > 3) & (found.uv_i[rows] < 9)).all(-1)
            wanted = sign * moved.new_tensor(shift).expand_as(moved[inner])
            torch.testing.assert_close(moved[inner], wanted, atol=1e-4, rtol=0)


def test_images_follow_the_model_to_its_device() -> None:
    class Elsewhere(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patches = torch.nn.Conv2d(3, 5, 8, 8, device="meta")

        def f(self, images: torch.Tensor) -> list[torch.Tensor]:
            return [self.patches(images).permute(0, 2, 3, 1)]

        def refiner_features(self, images: torch.Tensor) -> dict[int, torch.Tensor]:
            return {4: images}

    matcher = SceneMatcher(Elsewhere(), size=32, stride=4, batch=1)
    descriptors = matcher.encode(torch.rand(3, *SIZE, 3))
    assert (descriptors.shape, descriptors.device.type) == ((3, 5), "meta")
