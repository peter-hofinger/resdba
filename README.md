# ResDBA

**Residual Dense Bundle Adjustment for Feed-Forward 3D Reconstruction.**

ResDBA takes the per-view depth maps and cameras that any feed-forward model predicts
and refines them. It corrects the poses and the shared focal length together with a smooth
*residual* on top of the predicted log-depth, and snaps blurred depth edges onto sharp ones. Its time grows almost
linearly with the number of views, and 100 of them fit on a 10 GB GPU. The library does not
depend on a particular backbone.

## Method

Conventions used everywhere: OpenCV camera frame (+x right, +y down, +z forward),
integer pixel centers, `world_to_cam` poses `T_i`, camera z-depth `D_i`, log-depth
`d = log D`, and left pose perturbations `T_i <- exp(xi) T_i` with
`xi = [rotation, translation]`. View 0 is fixed as the gauge.

The robust kernel is the Cauchy cost `rho(s) = c²/2 · log(1 + s/c²)`.

**View graph.** Matching every pair of views costs `O(V²)`. Each view instead keeps its 8
most covisible neighbors, and a maximum spanning tree keeps the graph connected. View `i` is
covisible with `j` as far as its pixels, lifted with `D_i` and read on a 64×64 grid, land
inside `j` with a log-depth within 0.10 of `D_j`.

**Correspondences.** [RoMa v2](https://github.com/Parskatt/RoMaV2) encodes every view once
at 640×640 and matches the graph's pairs in batches, in both directions. Its warp is read
after the refiner at stride 4, every 8 pixels. Matches need overlap ≥ 0.5, forward-backward
error ≤ 1.5 px and a target inside the image. The predicted 2×2 precision `L_m` is expressed
in image pixels, with its eigenvalues clamped to [0.1, 10].

**Bundle adjustment.** The error of a predicted depth map is smooth, so its correction lives
on a coarse grid of knots `x`, one every 16 pixels: `log D = d⁰ + B x`. Poses `T`, knots and the
factor `f` on the focal length minimize one energy:

```
E = w · Σ_m rho(r_mᵀ L_m r_m) + Σ_u rho((B x)_u² / sigma_anchor²)
  + 1/(2 sigma_smooth²) · Σ_(k,l) c_kl (x_k − x_l)² + priors on T and f
```

`r_m` is the reprojection error in pixels. The weight `c_kl` of two neighboring knots is the
color affinity `exp(−‖I_u − I_v‖² / (2 sigma_image²))` of the pixels between them, combined
like resistors: in series along a row, in parallel across rows. `B` interpolates bilinearly
between four knots, each scaled by how close its depth is to the pixel's, so a correction
does not leak across a depth edge and a constant one is reproduced exactly.

A match constrains the depth of its *source* view only. The depth block of the normal
equations is therefore one small dense matrix per view, and a batched Cholesky factorization
solves every Gauss-Newton step exactly, cameras included, without inner iterations.

The anchor has its own, low cutoff (0.5 sigma): a prediction that contradicts many matches
is given up instead of averaged with them. The cutoff of the matches starts at 27 sigma and
falls by 3 a step to 3, so that large errors can move.

**Intrinsics.** Feed-forward models often predict a slightly different camera for each view of
the same video. All views therefore start from the median focal lengths and a principal point in the
image center; the focal length is then solved and the center held. Set `optimize_intrinsics=False` to keep
`k` as given, which is right for calibrated, cropped or different cameras.

**Edge snapping.** It runs before the adjustment, where a blurred edge would tie the knots on
both of its sides together, and again after it. The sharp edges come from
[Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf), whose
affine-invariant inverse depth is fitted to `D_i` per view. A pixel is on a *ramp* if the
3×3 range of log-depth, or of the log prior, exceeds `snap_tau`. For each ramp pixel `p`,
ResDBA picks the clean (non-ramp) pixel `q` of the surrounding window whose prior depth is
closest to that of `p`. The inverse-depth tangent plane at `q` predicts `rho_q − ∇rho_q · (q − p)`
at `p`, which is clamped to the range of inverse depths in the window. The prior is only
compared with itself in log space, so its scale is irrelevant, and the result scales
exactly with the input depth.

### Hyperparameters

All six live in [`configs/default.yaml`](configs/default.yaml). Fixed numerical settings
are the remaining fields of [`ResDBAConfig`](resdba/config.py).

| Name | Default | Role |
| --- | --- | --- |
| `c_reproj` | 3.0 | final Cauchy cutoff of the reprojection errors |
| `sigma_anchor` | 0.04 | log-depth anchor scale |
| `sigma_smooth` | 0.005 | log-depth smoothness scale |
| `sigma_image` | 0.05 | RGB edge-weight scale, colors in [0, 1] |
| `snap_radius` | 7 | edge-snapping window radius (15×15) |
| `snap_tau` | 0.05 | log-depth range that marks an edge |

## Results

Chamfer distance in cm over all pixels after one Sim(3) alignment, as mean / median over
scenes with 20 views each. Settings were chosen on 15 other Hypersim and 5 other ScanNet++
scenes; the scenes below were read once. The first version adjusts every pixel and matches
all pairs; on Hypersim a variant of it was measured that takes 58 s without the backbone.

| Hypersim | Déjà View | LoopMap |
| --- | --- | --- |
| **validation, 11 scenes** | | |
| no refinement | 5.10 / 3.97 | 6.19 / 3.91 |
| per-pixel, all pairs | **3.80 / 3.09** | 5.89 / **3.47** |
| **this version** | 3.94 / 3.46 | **4.05** / 3.51 |
| **27 further scenes** | 25 kept | 26 kept |
| no refinement | 3.94 / 2.64 | 3.61 / 1.94 |
| per-pixel, all pairs | **3.55 / 2.35** | **3.46 / 1.89** |
| **this version** | 3.65 / 2.36 | 3.62 / 2.07 |

Scenes on which the backbone itself is off by more than 50 cm are left out of the second
block, a rule fixed before the run. Over all 27 the means are 10.35, 9.38 and **7.89** for
Déjà View and **6.54**, 6.66 and 6.73 for LoopMap.

On 20 real ScanNet++ rooms, with Déjà View:

| ScanNet++ | Chamfer (cm) | F1 at 5 cm | pose AUC at 3° | time |
| --- | --- | --- | --- | --- |
| no refinement | 2.09 | 0.914 | 0.826 | |
| first version, intrinsics as given | 1.87 | 0.933 | 0.696 | 128 s |
| **this version** | **1.73** | **0.938** | **0.951** | 8.5 s |

**What to expect.** The low cutoff of the anchor is a trade. It repairs predictions that are
far off (one LoopMap scene: 28.9 to 7.5 cm) and can damage good ones (the worst: 0.8 to 2.1
cm). On LoopMap's further scenes it gains nothing on average. Set `c_anchor=3.0` to stay
closer to a backbone you trust.

| Views | 20 | 40 | 60 | 80 | 100 |
| --- | --- | --- | --- | --- | --- |
| time (s) | 8.5 | 17.4 | 26.8 | 37.2 | 47.6 |
| peak memory (GB) | 5.0 | 5.7 | 6.4 | 7.0 | 7.7 |
| Chamfer, Déjà View → refined (cm) | 1.60 → 1.13 | 1.43 → 1.08 | 1.27 → 1.01 | 1.30 → 1.02 | 1.23 → 1.00 |

Measured on one living room with an RTX 3080 (10 GB), median of 3 runs, images in memory,
weights loaded, nothing cached, without the backbone. Most of the time is matching. All
models' weights together take 2.3 GB of the memory, the backbone's included. The per-pixel
variant reaches 1.04 cm at 20 views in 58 s and runs out of memory at 30.

## Install

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra eval
```

The `eval` extra adds RoMa v2, pinned to a commit. Without it, `refine()` works if you
pass your own `matches`. Model weights download on first use.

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

The output has the same four keys plus `depth_unsnapped`, the depth before the last edge
snapping.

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
    matches=None,  # resdba.matches.Matches; default: RoMa v2 on the view graph
    prior_depth=None,  # (V, H, W), any scale; default: Depth Anything V2
    device="cuda",
)
result.depth  # (V, H, W), refined
result.k  # (V, 3, 3), one camera if its focal length was solved
result.world_to_cam  # (V, 4, 4), view 0 unchanged
result.depth_unsnapped  # (V, H, W), before the last edge snapping
result.energy  # E at the input and after every step
```

Inputs are checked at the boundary and invalid ones raise `ValueError`. RoMa v2 chooses
its own device (CUDA when available), whatever `device` says.

## Behavior to know

- **A view without correspondences is left as predicted.** Its pose does not move, and no
  error is raised.
- **Global depth scale is only anchored to the input.** A uniform scale error in the
  predicted depth is kept.
- **Layered depth errors can look like pose errors.** If a scene has few depth layers and
  each is biased differently, the solver may explain the bias by moving the cameras.
- **All views are taken to share one camera with a centered principal point.** Pass
  `optimize_intrinsics=False` if they do not.
- **The principal point is not estimated.** A tight prior holds it in the image center;
  raise `sigma_center` to free it, which made poses worse in our tests.
- **Corrections are smooth.** Errors finer than the knot grid are left to edge snapping.
- **Edge snapping removes structures thinner than 3 pixels.** They contain no clean pixel to
  donate a plane, so they take the depth of a neighboring surface.
- **Edge snapping clamps approximately.** Where a surface's true inverse depth lies beyond
  every value in the window, the pixel stays on that surface but stops at the window's
  extreme.

## Development

```bash
uv run ruff check && uv run ruff format --check && uv run pytest -q
```

The tests run on CPU on analytic synthetic scenes, with fake models in place of RoMa v2
and Depth Anything V2. The evaluation behind [Results](#results) is not part of this
repository.

## Third-Party Licenses

This repository has no license yet. It contains no third-party code; models are
downloaded and run at runtime only.

| Component | Used for | License |
| --- | --- | --- |
| [Depth Anything V2 Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf) weights | edge prior | CC BY-NC 4.0, **non-commercial only** |
| [RoMa v2](https://github.com/Parskatt/RoMaV2) | correspondences | MIT |
| [DINOv3](https://github.com/facebookresearch/dinov3) (code fetched by RoMa v2) | features | Meta's custom DINOv3 License |
| PyTorch, torchvision, NumPy | library | BSD |
| Transformers | Depth Anything V2 runtime | Apache-2.0 |
| PyYAML | configuration | MIT |

Check the model licenses before any use beyond research. To avoid the edge prior's terms,
pass another model's output as `prior_depth`.
