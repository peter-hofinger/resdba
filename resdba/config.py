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

    # Covisibility and matching.
    covis_depth: float = 0.10
    covis_min: float = 0.10
    stride: int = 2
    overlap_min: float = 0.5
    cycle_max: float = 1.5
    precision_min: float = 0.1
    precision_max: float = 10.0

    # Solver limits shared by Stages 1 and 2.
    step_max: float = 0.5
    delta_max: float = 2.0
    behind_max: float = 0.01
    rel_tol: float = 1e-5

    # Stage 1: Schur-complement Levenberg-Marquardt.
    lm_iters: int = 20
    damping_init: float = 1e-3
    damping_min: float = 1e-7
    damping_max: float = 1e6

    # Stage 2: Gauss-Newton with Jacobi-preconditioned CG.
    gn_iters: int = 10
    cg_iters: int = 50
    cg_tol: float = 1e-4

    def __post_init__(self) -> None:
        """Reject non-positive or wrongly typed settings."""
        for field in fields(self):
            value = getattr(self, field.name)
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
