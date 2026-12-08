# ResDBA

## Architecture
- `resdba/` is a pure library. No backbone, no dataset, no I/O beyond config and caches.
- `scripts/` holds CLIs and adapters. Adapters bend to the library, never the reverse.
- `main` is always publishable SOTA. Experiments live elsewhere.

## Geometry & Math
- OpenCV camera frame: +x right, +y down, +z forward.
- Integer pixel centers. Normalized coords: `(p + 0.5) / size * 2 - 1`.
- Poses are `world_to_cam`. Depth is camera z. View 0 is the gauge.
- Twists are `[rotation, translation]`, applied on the left.
- Scale invariance is exact, or it is a bug.
- Assert contracts at public boundaries. Fail loudly.
- Every analytic Jacobian has a finite-difference test.

## Scientific Discipline
- Tune on dev only. Val and test stay frozen.
- Pre-register the claim before running it.
- Ablate to delete: a part that does not pay for itself goes, flag and all.
- Report no number you did not measure.

## Crash-Safe & Cached
- Cache keys hash the model, settings and inputs.
- Write a temp sibling, then `Path.replace`. Never a half-written file.
- Same inputs, same outputs.

## Clean-Room & Licensing
- Direct dependencies are MIT-compatible.
- Never copy or vendor non-permissive code.
- External models are loaded at runtime only. Their licenses are documented.
- Attribute every dataset visual.

## Minimal & Verified
- Six method hyperparameters. A seventh needs a very good reason.
- Every line is live. No dead flags.
- Never weaken a test to make it pass.
- Done means: `uv run ruff check --fix && uv run ruff format && uv run pytest -q`
