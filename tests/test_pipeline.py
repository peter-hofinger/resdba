import importlib.util
import itertools
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

import resdba
from resdba import ResDBAConfig, ResDBAResult, pipeline, refine
from resdba.cameras import invert_se3, lift, normalize_pixels, pixel_grid, project, se3_exp
from resdba.config import METHOD_PARAMS
from resdba.matches import DirectedWarp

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
    absorb one, so Stage 1 would have no way to tell it from a pose error.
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
        "matches": make_matches(scene, stride=2, precision=10.0),
        "prior": 0.5 * scene.depth.float(),
    }


def point_error(case: dict, depth: torch.Tensor, world_to_cam: torch.Tensor) -> torch.Tensor:
    scene = case["scene"]
    truth = world_points(scene.depth, scene.cameras.k, scene.cameras.world_to_cam)
    return (world_points(depth, case["inputs"]["k"], world_to_cam) - truth).norm(dim=-1)


def test_each_stage_improves_the_points(case: dict) -> None:
    inputs = case["inputs"]
    result = refine(**inputs, matches=case["matches"], prior_depth=case["prior"])
    start = point_error(case, inputs["depth"], inputs["world_to_cam"])
    stage1 = point_error(case, inputs["depth"], result.world_to_cam)
    stage2 = point_error(case, result.depth_stage2, result.world_to_cam)
    stage3 = point_error(case, result.depth, result.world_to_cam)

    assert stage1.mean() < 0.85 * start.mean()
    assert stage2.mean() < 0.6 * stage1.mean()
    assert stage3.mean() < 0.9 * stage2.mean()
    assert stage3.median() < 0.3 * start.median()
    edge = case["edge"]
    assert stage3[edge].median() < 0.25 * stage2[edge].median()
    for energy in (result.energy_stage1, result.energy_stage2):
        assert len(energy) > 1
        assert all(b < a for a, b in itertools.pairwise(energy))


def test_output_contract(case: dict) -> None:
    inputs = {key: value.clone() for key, value in case["inputs"].items()}
    result = refine(**inputs, matches=case["matches"], prior_depth=case["prior"])
    again = refine(**inputs, matches=case["matches"], prior_depth=case["prior"])

    assert isinstance(result, ResDBAResult)
    for name in ("depth", "depth_stage2"):
        output = getattr(result, name)
        assert output.shape == inputs["depth"].shape
        assert output.dtype == torch.float32
        assert output.device == inputs["depth"].device
        assert torch.isfinite(output).all()
        assert (output > 0).all()
    assert result.world_to_cam.shape == (4, 4, 4)
    assert result.world_to_cam.dtype == torch.float32
    assert torch.equal(result.world_to_cam[0], inputs["world_to_cam"][0])
    assert torch.equal(result.depth, again.depth)
    assert torch.equal(result.world_to_cam, again.world_to_cam)
    for key, value in case["inputs"].items():
        assert torch.equal(inputs[key], value), f"{key} was modified"


class GroundTruthMatcher:
    """Stand-in for RoMa v2: exact dense warps between the synthetic views."""

    model_id = "ground-truth"

    def __init__(self, scene: object) -> None:
        self.scene = scene
        self.settings = {}

    def __call__(
        self, image_a: torch.Tensor, image_b: torch.Tensor
    ) -> tuple[DirectedWarp, DirectedWarp]:
        a, b = (
            next(
                i for i, known in enumerate(self.scene.images.float()) if torch.equal(known, image)
            )
            for image in (image_a, image_b)
        )
        return self.warp(a, b), self.warp(b, a)

    def warp(self, i: int, j: int) -> DirectedWarp:
        scene = self.scene
        height, width = scene.depth.shape[1:]
        points = world_points(scene.depth, scene.cameras.k, scene.cameras.world_to_cam)[i]
        pose = scene.cameras.world_to_cam[j]
        in_j = points @ pose[:3, :3].T + pose[:3, 3]
        target = project(scene.cameras.k[j], in_j)
        return DirectedWarp(
            normalize_pixels(target, height, width),
            torch.ones(height, width),
            10 * torch.eye(2).expand(height, width, 2, 2),
        )


def test_default_matching_and_prior_paths(
    case: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scene = case["scene"]
    used = []

    class Prior:
        model_id = "fake-prior"
        settings = {}  # noqa: RUF012

        def __init__(self, device: torch.device) -> None:
            used.append(device)

        def __call__(self, image: torch.Tensor) -> torch.Tensor:
            view = next(i for i, x in enumerate(scene.images.float()) if torch.equal(x, image))
            return case["prior"][view]

    monkeypatch.setattr(pipeline, "RoMaV2Matcher", lambda: GroundTruthMatcher(scene))
    monkeypatch.setattr(pipeline, "DepthProPredictor", Prior)
    inputs = case["inputs"]
    result = refine(**inputs, cache_dir=tmp_path)

    before = point_error(case, inputs["depth"], inputs["world_to_cam"])
    after = point_error(case, result.depth, result.world_to_cam)
    assert after.median() < 0.4 * before.median()
    assert used == [torch.device("cpu")]
    assert len(list(tmp_path.glob("matches-*.npz"))) == 1
    assert len(list(tmp_path.glob("prior-*.npz"))) == 4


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
        assert set(saved) == {"images", "depth", "k", "world_to_cam", "depth_stage2"}
        assert saved["depth"].shape == arrays["depth"].shape
    header, body = cloud.read_bytes().split(b"end_header\n")
    count = case["inputs"]["depth"].numel()
    assert f"element vertex {count}".encode() in header
    assert len(body) == count * 15
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.npz", "out.npz", "out.ply"]

    np.savez(source, images=arrays["images"])
    with pytest.raises(ValueError, match="lacks"):
        demo.main([str(source), "-o", str(output)])
