"""Refine a multi-view reconstruction stored as ``.npz``.

The input holds ``images (V, H, W, 3)`` (uint8, or floating in [0, 1]),
``depth (V, H, W)``, ``k (V, 3, 3)`` and ``world_to_cam (V, 4, 4)``.
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import IO

import numpy as np
import torch

from resdba import ResDBAConfig, refine
from resdba.cameras import invert_se3, lift, pixel_grid

KEYS = ("images", "depth", "k", "world_to_cam")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def load(path: Path) -> dict[str, torch.Tensor]:
    """Read the four required arrays, scaling uint8 images to [0, 1]."""
    with np.load(path) as data:
        missing = [key for key in KEYS if key not in data]
        if missing:
            msg = f"{path} lacks the arrays {missing}"
            raise ValueError(msg)
        arrays = {key: torch.from_numpy(data[key]) for key in KEYS}
    if arrays["images"].dtype == torch.uint8:
        arrays["images"] = arrays["images"].float() / 255
    return arrays


def write_atomically(path: Path, write: Callable[[IO[bytes]], None]) -> None:
    """Write through a temporary sibling so that ``path`` is never half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            write(handle)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_ply(handle: IO[bytes], scene: dict[str, torch.Tensor]) -> None:
    """Write every pixel as a colored world-space point (binary PLY)."""
    depth = scene["depth"].double()
    uv = pixel_grid(*depth.shape[1:], depth).reshape(-1, 2)
    poses = invert_se3(scene["world_to_cam"].double())
    points = torch.cat(
        [
            lift(k.double(), view.reshape(-1), uv) @ pose[:3, :3].T + pose[:3, 3]
            for k, view, pose in zip(scene["k"], depth, poses, strict=True)
        ]
    )
    colors = (scene["images"].reshape(-1, 3) * 255).round().to(torch.uint8)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    vertices = np.empty(len(points), dtype=fields)
    for index, name in enumerate(("x", "y", "z")):
        vertices[name] = points[:, index].numpy()
    for index, name in enumerate(("red", "green", "blue")):
        vertices[name] = colors[:, index].numpy()
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(vertices)}"]
    header += [f"property {'float' if kind == '<f4' else 'uchar'} {name}" for name, kind in fields]
    handle.write(("\n".join([*header, "end_header"]) + "\n").encode("ascii"))
    handle.write(vertices.tobytes())


def main(argv: list[str] | None = None) -> None:
    """Run ResDBA on one ``.npz`` file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="input .npz")
    parser.add_argument("-o", "--output", type=Path, required=True, help="refined .npz")
    parser.add_argument("--ply", type=Path, help="also write the refined point cloud")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/cache"))
    args = parser.parse_args(argv)

    scene = load(args.input)
    result = refine(
        **scene,
        cfg=ResDBAConfig.from_yaml(args.config),
        device=args.device,
        cache_dir=args.cache_dir,
    )
    refined = {**scene, "depth": result.depth, "world_to_cam": result.world_to_cam}
    arrays = {key: value.numpy() for key, value in refined.items()}
    arrays["depth_stage2"] = result.depth_stage2.numpy()
    write_atomically(args.output, lambda handle: np.savez(handle, **arrays))
    if args.ply:
        write_atomically(args.ply, lambda handle: write_ply(handle, refined))

    for stage, energy in enumerate((result.energy_stage1, result.energy_stage2), start=1):
        print(f"stage {stage}: E {energy[0]:.4g} -> {energy[-1]:.4g} in {len(energy) - 1} steps")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
