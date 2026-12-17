import importlib.util
import math
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

import resdba
from resdba import ResDBAConfig, ResDBAResult, pipeline, refine
from resdba.cameras import invert_se3, lift, normalize_pixels, pixel_grid, project, se3_exp
from resdba.config import METHOD_PARAMS

ROOT = Path(__file__).resolve().parents[1]


def world_points(depth: torch.Tensor, k: torch.Tensor, world_to_cam: torch.Tensor) -> torch.Tensor:
    uv = pixel_grid(*depth.shape[1:], depth.double())
    poses = invert_se3(world_to_cam.double())
    return torch.stack(
        [
            lift(matrix.double(), view.double(), uv) @ pose[:3, :3].T + pose[:3, 3]
            for matrix, view, pose in zip(k, depth, poses, strict=True)
        ]
    )


def corrupt(scene: object) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Perturb the poses, warp the depth smoothly and blur it across segment edges.

    The warp is not a per-layer offset: in a two-layer scene the camera poses can
    absorb one, so the solver would have no way to tell it from a pose error.
    """
    views, height, width = scene.size
    generator = torch.Generator().manual_seed(0)
    twist = torch.randn(views, 6, generator=generator, dtype=torch.float64)
    twist[:, :3] *= math.radians(1.0) / twist[:, :3].norm(dim=-1, keepdim=True)
    twist[:, 3:] *= 0.04 / twist[:, 3:].norm(dim=-1, keepdim=True)
    twist[0] = 0

    foreground = scene.images[..., 0] > 0.5
    columns = torch.arange(width, dtype=torch.float64)
    rows = torch.arange(height, dtype=torch.float64)[:, None]
    phase = torch.arange(views, dtype=torch.float64)[:, None, None]
    warp = 0.03 * torch.sin(2 * math.pi * columns / width + 2 * phase)
    warp = warp + 0.02 * torch.sin(2 * math.pi * rows / height + phase)
    depth = scene.depth * warp.exp()
    padded = torch.nn.functional.pad(depth[:, None], (2, 2, 0, 0), mode="replicate")
    blurred = torch.nn.functional.avg_pool2d(padded, (1, 5), 1)[:, 0]
    # Exactly the pixels whose 5-pixel window straddles a segment boundary.
    jumps = (foreground[:, :, 1:] != foreground[:, :, :-1]).float()
    beside = torch.nn.functional.pad(jumps, (0, 1)) + torch.nn.functional.pad(jumps, (1, 0))
    edge = torch.nn.functional.max_pool2d(beside[:, None], (1, 3), 1, (0, 1))[:, 0] > 0
    depth = torch.where(edge, blurred, depth)

    inputs = {
        "images": scene.images.float(),
        "depth": depth.float(),
        "k": scene.cameras.k.float(),
        "world_to_cam": (se3_exp(twist) @ scene.cameras.world_to_cam).float(),
    }
    return inputs, edge


@pytest.fixture(scope="module")
def case(make_scene: type, make_matches: type) -> dict:
    scene = make_scene(views=4, height=96, width=256, baseline=0.45)
    inputs, edge = corrupt(scene)
    return {
        "scene": scene,
        "inputs": inputs,
        "edge": edge,
        "matches": make_matches(scene, stride=8, precision=10.0),
        "prior": 0.5 * scene.depth.float(),
    }


def point_error(case: dict, depth: torch.Tensor, world_to_cam: torch.Tensor) -> torch.Tensor:
    scene = case["scene"]
    truth = world_points(scene.depth, scene.cameras.k, scene.cameras.world_to_cam)
    return (world_points(depth, case["inputs"]["k"], world_to_cam) - truth).norm(dim=-1)


def test_solve_and_snaps_improve_the_points(case: dict) -> None:
    inputs = case["inputs"]
    # The focal length is exact here, and the corrupted depth would only bias it.
    result = refine(
        **inputs,
        cfg=ResDBAConfig(optimize_intrinsics=False),
        matches=case["matches"],
        prior_depth=case["prior"],
    )
    start = point_error(case, inputs["depth"], inputs["world_to_cam"])
    solved = point_error(case, result.depth_unsnapped, result.world_to_cam)
    snapped = point_error(case, result.depth, result.world_to_cam)

    assert solved.mean() < 0.35 * start.mean()
    assert snapped.mean() < 1.01 * solved.mean()
    assert snapped.median() < 0.3 * start.median()
    edge = case["edge"]
    assert snapped[edge].median() < 0.05 * start[edge].median()
    assert torch.equal(result.k, inputs["k"])
    assert len(result.energy) > 1


def test_output_contract(case: dict) -> None:
    inputs = {key: value.clone() for key, value in case["inputs"].items()}
    result = refine(**inputs, matches=case["matches"], prior_depth=case["prior"])
    again = refine(**inputs, matches=case["matches"], prior_depth=case["prior"])

    assert isinstance(result, ResDBAResult)
    for name in ("depth", "depth_unsnapped"):
        output = getattr(result, name)
        assert output.shape == inputs["depth"].shape
        assert output.dtype == torch.float32
        assert output.device == inputs["depth"].device
        assert torch.isfinite(output).all()
        assert (output > 0).all()
    assert result.k.shape == (4, 3, 3)
    assert (result.k == result.k[0]).all()
    assert result.world_to_cam.shape == (4, 4, 4)
    assert result.world_to_cam.dtype == torch.float32
    assert torch.equal(result.world_to_cam[0], inputs["world_to_cam"][0])
    assert torch.equal(result.depth, again.depth)
    assert torch.equal(result.world_to_cam, again.world_to_cam)
    for key, value in case["inputs"].items():
        assert torch.equal(inputs[key], value), f"{key} was modified"


class GroundTruthMatcher:
    """Stand-in for RoMa v2: exact dense warps between the synthetic views."""

    def __init__(self, scene: object) -> None:
        self.scene = scene
        self.matched = []

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        assert torch.equal(images, self.scene.images.float())
        return torch.eye(len(images))

    def decode(self, pairs: list[tuple[int, int]]) -> Iterator[tuple]:
        self.matched += pairs
        size = self.scene.depth.shape[1:]
        for i, j in pairs:
            yield (
                torch.tensor([[i, j], [j, i]]),
                torch.stack((self.warp(i, j), self.warp(j, i))),
                torch.ones(2, *size),
                torch.tensor([10.0 * size[1] ** 2, 0, 10.0 * size[0] ** 2]).expand(2, *size, 3),
            )

    def warp(self, i: int, j: int) -> torch.Tensor:
        scene = self.scene
        points = world_points(scene.depth, scene.cameras.k, scene.cameras.world_to_cam)[i]
        pose = scene.cameras.world_to_cam[j]
        target = project(scene.cameras.k[j], points @ pose[:3, :3].T + pose[:3, 3])
        return normalize_pixels(target, *scene.depth.shape[1:])


def test_default_matching_and_prior_paths(case: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    scene = case["scene"]
    matcher = GroundTruthMatcher(scene)
    monkeypatch.setattr(pipeline, "load_roma", lambda: None)
    monkeypatch.setattr(pipeline, "SceneMatcher", lambda *_, **__: matcher)
    used = []
    monkeypatch.setattr(pipeline, "load_depth_anything", used.append)
    # The network knows inverse depth up to an affine map only.
    monkeypatch.setattr(
        pipeline, "relative_inverse_depth", lambda *_: 3.0 / scene.depth.float() + 0.7
    )
    inputs = case["inputs"]
    result = refine(**inputs)

    before = point_error(case, inputs["depth"], inputs["world_to_cam"])
    after = point_error(case, result.depth, result.world_to_cam)
    assert after.median() < 0.4 * before.median()
    assert used == [torch.device("cpu")]
    assert len(set(matcher.matched)) == len(matcher.matched) >= 3


def test_one_camera_replaces_noisy_intrinsics(case: dict) -> None:
    inputs = {key: value.clone() for key, value in case["inputs"].items()}
    inputs["k"][:, 0, 2] += torch.tensor([3.0, -2.0, 1.0, 4.0])
    inputs["k"][:, 0, 0] *= torch.tensor([1.0, 1.04, 0.97, 1.0])
    given = {"matches": case["matches"], "prior_depth": case["prior"]}
    noisy, clean = refine(**inputs, **given), refine(**case["inputs"], **given)
    torch.testing.assert_close(noisy.k, clean.k)
    torch.testing.assert_close(noisy.world_to_cam, clean.world_to_cam)


@pytest.mark.parametrize(
    ("key", "change", "message"),
    [
        ("depth", lambda x: x * float("nan"), "depth"),
        ("depth", lambda x: -x, "depth"),
        ("images", lambda x: x * 255, "images"),
        ("images", lambda x: x.permute(0, 3, 1, 2), "images"),
        ("k", lambda x: x[:2], "k must"),
        ("world_to_cam", lambda x: 2 * x, "pose|rotation"),
    ],
)
def test_rejects_bad_inputs(case: dict, key: str, change: object, message: str) -> None:
    inputs = {**case["inputs"], key: change(case["inputs"][key])}
    with pytest.raises(ValueError, match=message):
        refine(**inputs, matches=case["matches"], prior_depth=case["prior"])


def test_rejects_a_single_view_and_a_bad_prior(case: dict) -> None:
    single = {key: value[:1] for key, value in case["inputs"].items()}
    with pytest.raises(ValueError, match="two views"):
        refine(**single)
    with pytest.raises(ValueError, match="prior_depth"):
        refine(**case["inputs"], matches=case["matches"], prior_depth=case["prior"][:, :10])


def test_yaml_and_dataclass_defaults_agree(tmp_path: Path) -> None:
    path = ROOT / "configs" / "default.yaml"
    assert ResDBAConfig.from_yaml(path) == ResDBAConfig()
    assert len(METHOD_PARAMS) == 6
    incomplete = tmp_path / "config.yaml"
    incomplete.write_text("c_reproj: 3.0\n")
    with pytest.raises(ValueError, match="exactly"):
        ResDBAConfig.from_yaml(incomplete)
    with pytest.raises(ValueError, match="snap_radius"):
        ResDBAConfig(snap_radius=7.5)
    with pytest.raises(ValueError, match="optimize_intrinsics"):
        ResDBAConfig(optimize_intrinsics=1)
    with pytest.raises(ValueError, match="sigma_anchor"):
        ResDBAConfig(sigma_anchor=0.0)
    assert resdba.__all__ == ["ResDBAConfig", "ResDBAResult", "refine"]


def load_demo() -> ModuleType:
    spec = importlib.util.spec_from_file_location("demo", ROOT / "scripts" / "demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_cli_round_trip(case: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    demo = load_demo()

    def injected(**kwargs: object) -> ResDBAResult:
        return refine(**kwargs, matches=case["matches"], prior_depth=case["prior"])

    monkeypatch.setattr(demo, "refine", injected)
    source, output, cloud = tmp_path / "in.npz", tmp_path / "out.npz", tmp_path / "out.ply"
    arrays = {key: value.numpy() for key, value in case["inputs"].items()}
    arrays["images"] = (arrays["images"] * 255).round().astype(np.uint8)
    np.savez(source, **arrays)
    demo.main([str(source), "-o", str(output), "--ply", str(cloud), "--device", "cpu"])

    with np.load(output) as saved:
        assert set(saved) == {"images", "depth", "k", "world_to_cam", "depth_unsnapped"}
        assert saved["depth"].shape == arrays["depth"].shape
    header, body = cloud.read_bytes().split(b"end_header\n")
    count = case["inputs"]["depth"].numel()
    assert f"element vertex {count}".encode() in header
    assert len(body) == count * 15
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.npz", "out.npz", "out.ply"]

    np.savez(source, images=arrays["images"])
    with pytest.raises(ValueError, match="lacks"):
        demo.main([str(source), "-o", str(output)])
