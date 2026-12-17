"""ResDBA configuration."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

METHOD_PARAMS = (
    "c_reproj",
    "sigma_anchor",
    "sigma_smooth",
    "sigma_image",
    "snap_radius",
    "snap_tau",
)


def require_bool(name: str, value: object) -> None:
    """Reject anything but a bool."""
    if type(value) is not bool:
        msg = f"{name} must be a bool, got {value!r}"
        raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class ResDBAConfig:
    """The six method hyperparameters, followed by fixed numerical settings."""

    # Method hyperparameters, mirrored in configs/default.yaml.
    c_reproj: float = 3.0
    sigma_anchor: float = 0.04
    sigma_smooth: float = 0.005
    sigma_image: float = 0.05
    snap_radius: int = 7
    snap_tau: float = 0.05

    # View graph: each view's most covisible neighbors.
    covis_depth: float = 0.10
    covis_min: float = 0.10
    neighbors: int = 8

    # Matching: RoMa v2's square input, its last refiner and the pairs decoded at once.
    match_size: int = 640
    match_stride: int = 4
    match_batch: int = 4
    overlap_min: float = 0.5
    cycle_max: float = 1.5
    precision_min: float = 0.1
    precision_max: float = 10.0

    # Solver: pixels between samples and between knots, weight of a match, pose prior.
    stride: int = 8
    grid: int = 16
    match_weight: float = 16.0
    sigma_pose: float = 0.003
    step_max: float = 0.5
    delta_max: float = 2.0
    behind_max: float = 0.01
    rel_tol: float = 1e-5
    gn_iters: int = 6

    # Cauchy cutoffs: the anchor yields early to the matches, whose own cutoff starts at
    # c_start and falls by 3 a step to c_reproj.
    c_anchor: float = 0.5
    c_start: float = 27.0

    # One camera for all views: its focal length is solved, its center held. Priors: the
    # log of the focal length's factor, and the center's shift over the image width.
    optimize_intrinsics: bool = True
    sigma_focal: float = 0.05
    sigma_center: float = 1e-6

    def __post_init__(self) -> None:
        """Reject non-positive or wrongly typed settings."""
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is bool:
                require_bool(field.name, value)
                continue
            allowed = (int,) if field.type is int else (int, float)
            if type(value) not in allowed or not value > 0:
                msg = f"{field.name} must be a positive {field.type.__name__}, got {value!r}"
                raise ValueError(msg)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ResDBAConfig":
        """Load a YAML file that sets exactly the six method hyperparameters."""
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, dict) or set(values) != set(METHOD_PARAMS):
            msg = f"{path} must define exactly {METHOD_PARAMS}"
            raise ValueError(msg)
        return cls(**values)
