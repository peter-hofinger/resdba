# ResDBA

**Residual Dense Bundle Adjustment for Feed-Forward 3D Reconstruction.**

ResDBA takes the per-view depth maps and cameras that any feed-forward model predicts
and refines them. It corrects the poses, optimizes a dense *residual* on top of the
predicted log-depth, and snaps blurred depth edges onto sharp ones. The library does
not depend on a particular backbone.

## Method

Conventions used everywhere: OpenCV camera frame (+x right, +y down, +z forward),
integer pixel centers, `world_to_cam` poses `T_i`, camera z-depth `D_i`, log-depth
`d = log D`, and left pose perturbations `T_i <- exp(xi) T_i` with
`xi = [rotation, translation]`. View 0 is fixed as the gauge.

The robust kernel is the Cauchy cost `rho(s) = c²/2 · log(1 + s/c²)`.

**Correspondences.** A directed view pair `(i, j)` is covisible if at least 10% of the
pixels of `i`, lifted with `D_i`, land inside `j` with a log-depth within 0.10 of `D_j`.
[RoMa v2](https://github.com/Parskatt/RoMaV2) matches every covisible pair in both
directions on a stride-2 grid. Matches need overlap ≥ 0.5, forward-backward error
≤ 1.5 px and a target inside the image. The predicted 2×2 precision `L_m` is expressed in image pixels, with its
eigenvalues clamped to [0.1, 10].

**Stage 1: sparse bundle adjustment.** Levenberg-Marquardt over the poses and the
log-depths of matched pixels, eliminating the depths with a Schur complement:

```
E_1 = Σ_m rho(r_mᵀ L_m r_m) + Σ_p rho((d_p − d_p⁰)² / sigma_anchor²)
```

`r_m` is the reprojection error in pixels and `d⁰` the input log-depth.

**Stage 2: dense depth residual.** With the Stage-1 cameras frozen, Gauss-Newton with
Jacobi-preconditioned CG over a full-resolution `delta` (`log D = d⁰ + delta`, starting
at zero):

```
E_2 = Σ_m rho(r_mᵀ L_m r_m) + Σ_u rho(delta_u² / sigma_anchor²)
    + 1/(2 sigma_smooth²) · Σ_(u,v)∈N4 w_uv (delta_u − delta_v)²
w_uv = exp(−‖I_u − I_v‖² / (2 sigma_image²))
```

Each 4-neighbor edge is counted once.

**Stage 3: edge snapping.** A pixel is on a *ramp* if the 3×3 range of log-depth, or of
log monocular prior (DepthPro), exceeds `snap_tau`. For each ramp pixel `p`, ResDBA picks
the clean (non-ramp) pixel `q` of the surrounding window whose prior depth is closest to
that of `p`. The inverse-depth tangent plane at `q` predicts `rho_q − ∇rho_q · (q − p)`
at `p`, which is clamped to the range of inverse depths in the window. The prior is only
compared with itself in log space, so its scale is irrelevant, and the result scales
exactly with the input depth.

### Hyperparameters

All six live in [`configs/default.yaml`](configs/default.yaml). Fixed numerical settings
are the remaining fields of [`ResDBAConfig`](resdba/config.py).

| Name | Default | Role |
| --- | --- | --- |
| `c_reproj` | 3.0 | Cauchy cutoff for reprojection and depth anchor |
| `sigma_anchor` | 0.04 | log-depth anchor scale |
| `sigma_smooth` | 0.005 | log-depth smoothness scale |
| `sigma_image` | 0.05 | RGB edge-weight scale, colors in [0, 1] |
| `snap_radius` | 7 | Stage-3 window radius (15×15) |
| `snap_tau` | 0.05 | Stage-3 ramp threshold on the log range |

## Install

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra eval
```

The `eval` extra adds RoMa v2, pinned to a commit. Without it, `refine()` works if you
pass your own `matches`. Model weights download on first use.

**GPU memory.** RoMa v2 runs in its `precise` setting (800 then 1280 px). The full demo on
four 384×512 views peaked at 6.2 GB reserved on a 10 GB RTX 3080. RoMa v2 normally uses
the compiled `fused-local-corr` extension. Where that is unavailable, its PyTorch fallback
does not fit in 10 GB, so ResDBA evaluates it a few rows at a time, with identical results.

## Quickstart

Put your backbone's output in an `.npz` with these arrays, all views at one resolution:

| Key | Shape | Content |
| --- | --- | --- |
| `images` | `(V, H, W, 3)` | `uint8`, or float in [0, 1] |
| `depth` | `(V, H, W)` | positive camera z-depth |
| `k` | `(V, 3, 3)` | intrinsics in pixels |
| `world_to_cam` | `(V, 4, 4)` | OpenCV poses |

```bash
uv run python scripts/demo.py scene.npz -o runs/refined.npz --ply runs/refined.ply
```

The output has the same four keys plus `depth_stage2`, the depth before edge snapping.
Matches and priors are cached in `runs/cache`.

If your intrinsics put the first pixel center at (0.5, 0.5), subtract 0.5 from `cx` and
`cy` first.

## API

```python
from resdba import ResDBAConfig, refine

result = refine(
    images,  # (V, H, W, 3) float in [0, 1]
    depth,  # (V, H, W)
    k,  # (V, 3, 3)
    world_to_cam,  # (V, 4, 4)
    ResDBAConfig(),
    matches=None,  # resdba.matches.Matches; default: RoMa v2 on covisible pairs
    prior_depth=None,  # (V, H, W), any scale; default: DepthPro
    device="cuda",
    cache_dir="runs/cache",
)
result.depth  # (V, H, W), refined
result.world_to_cam  # (V, 4, 4), view 0 unchanged
result.depth_stage2  # (V, H, W), before edge snapping
result.energy_stage1, result.energy_stage2
```

Inputs are checked at the boundary and invalid ones raise `ValueError`. RoMa v2 chooses
its own device (CUDA when available), whatever `device` says.

## Behavior to know

- **A view without correspondences is left as predicted.** Its pose does not move, and no
  error is raised.
- **Global depth scale is only anchored to the input.** A uniform scale error in the
  predicted depth is kept.
- **Layered depth errors can look like pose errors.** If a scene has few depth layers and
  each is biased differently, Stage 1 may explain the bias by moving the cameras.
- **Stage 2 corrections are local.** They spread about
  `sigma_anchor / sigma_smooth` = 8 pixels into regions without matches.
- **Stage 3 removes structures thinner than 3 pixels.** They contain no clean pixel to
  donate a plane, so they take the depth of a neighboring surface.
- **Stage 3 clamping is approximate.** Where a surface's true inverse depth lies beyond
  every value in the window, the pixel stays on that surface but stops at the window's
  extreme.

## Development

```bash
uv run ruff check && uv run ruff format --check && uv run pytest -q
```

The tests run on CPU on analytic synthetic scenes, with fake models in place of RoMa v2
and DepthPro. The method has not been evaluated on a real dataset in this repository, so
no accuracy is claimed here.

## Third-Party Licenses

This repository has no license yet. It contains no third-party code; models are
downloaded and run at runtime only.

| Component | Used for | License |
| --- | --- | --- |
| [DepthPro](https://huggingface.co/apple/DepthPro-hf) weights | Stage-3 prior | Apple AMLR, **non-commercial research only** |
| [RoMa v2](https://github.com/Parskatt/RoMaV2) | correspondences | MIT |
| [DINOv3](https://github.com/facebookresearch/dinov3) (code fetched by RoMa v2) | features | Meta's custom DINOv3 License |
| PyTorch, torchvision, NumPy | library | BSD |
| Transformers | DepthPro runtime | Apache-2.0 |
| PyYAML | configuration | MIT |

Check the model licenses before any use beyond research. To avoid DepthPro's terms, pass
another model's output as `prior_depth`.
