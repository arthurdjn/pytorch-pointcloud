---
name: pretrained-regression
description: Run and interpret the pretrained output snapshot tests of torch-pointcloud (`tests/models/test_pretrained.py --run-pretrained`, which CI never runs) and decide whether a failure is a regression, an intended change or float noise. Use it before every commit, push or PR that touches code a registered checkpoint runs through, that is anything under `src/torch_pointcloud/models`, `layers`, `ops`, `transforms`, `inferers`, `utils` or `datasets`, a registered `transform`, `input_keys`, `hparams` or weights `url`, `tests/conftest.py` or the fixtures under `tests/data`, even when the user only says "verify", "is this safe to push", "run the tests" or "ready to merge". Also use it when a pretrained test fails, when someone wants to regenerate snapshots or pass `--force-regen`, when asking whether benchmark scores still hold after a change, and before a release or version bump.
---

# Pretrained regression checks

Every registered checkpoint has a stored output: `tests/data/models/<name>.safetensors` holds what the model returned
on two fixture samples pushed through its registered transform. `tests/models/test_pretrained.py` recomputes that
output and compares (`atol=5e-3`, `rtol=5e-2`). It is the only test that notices when a change in a layer, an op or a
transform moves the numbers of released weights.

CI skips it: the tests are marked `pretrained` and need the weights on disk. The local run is the only gate. Release
0.0.22 shipped with 14 of these tests failing while the unit suite was green.

## When to run

Run it when the diff touches anything a checkpoint executes:

- `src/torch_pointcloud/{models,layers,ops,transforms,inferers,utils,datasets}`;
- a registry entry: `transform`, `input_keys`, `hparams`, `pretrained_filter_fn`, the weights `url`;
- `tests/conftest.py` (the fixture dataset constructors) or `tests/data/datasets`.

The whole file (253 tests) takes two minutes on the GPU once the weights are in the page cache and up to ten when
they are read cold from a hard drive, so run all of it instead of guessing which models a change reaches: transforms and
ops are shared by families that do not look related. Docs, CI files, examples and
`CHANGELOG.md` alone do not need it.

## Run

```bash
uv run --no-sync pytest tests/models/test_pretrained.py --run-pretrained -q
```

- **On the GPU, with the GPU otherwise idle.** The test compares on `cuda` when it is available and the snapshots are
  GPU outputs. Sparse models are skipped without CUDA, so a CPU run checks less and proves little. A failure seen
  while another job shares the GPU gets rerun alone before any diagnosis.
- **In a worktree** use the main checkout's environment and the worktree's sources, or the run silently tests `main`:
  `UV_PROJECT_ENVIRONMENT=<main checkout>/.venv PYTHONPATH=$PWD/src uv run --no-sync pytest ...`
- **Weights** come from `$TORCH_POINTCLOUD_CACHE_DIR`, or `~/.cache/torch-pointcloud` when it is unset. Check it before
  the run, or every checkpoint downloads again.

Widen the run when the change calls for it:

| Change | Also run |
| --- | --- |
| A model file, the registry, weight loading | `pytest tests/models --run-pretrained -q` (strict loads and the per-model pretrained smoke tests, about 15 minutes) |
| A registered transform, `input_keys`, an inferer, a metric, an example script | `pytest tests/examples/test_examples.py --run-examples --run-pretrained -q` (about 25 minutes) |
| A module rename or a restructured submodule | the default suite: the architecture snapshots `tests/data/models/*.json` catch `state_dict` key changes |

All green: report the counts and stop. The rest of this file is for a failure.

## Reading a failure

The assertion prints one number, `output values changed (max abs diff 4.5)`, which says nothing about how much of
the output moved. Get the picture first:

```bash
uv run --no-sync python .claude/skills/pretrained-regression/scripts/replay_snapshot.py <name> [<name> ...]
```

```text
minkunet18-w16.semantickitti.mit-han-lab: FAIL max_abs_diff=2.25248 mean_abs_diff=0.00105 rows_off=22/2048 argmax_agreement=1.0000
```

`rows_off` is the number of points (or samples) outside the tolerance, `argmax_agreement` the share of predictions
that kept their class. The script replays `test_pretrained_model` for names in `PRETRAINED_MODELS`; the detection
tests build synthetic inputs of their own and are rerun with `pytest -k <name>`. It replays
the checkout it is run from, so a checkout that does not hold the script can call it by its absolute path.

A failure has one of four causes. Do not regenerate anything before you know which.

| Cause | What it looks like | What to do |
| --- | --- | --- |
| **Regression** | Many rows off, argmax agreement drops, or the shape changed. The diff was not supposed to touch this model's inputs or arithmetic. | Fix the code. The snapshot is right. |
| **Intended change** | The diff deliberately changes what the model receives or computes: a corrected transform, new `input_keys`, repointed weights. Often a handful of rows off, large differences on them. | Prove the new behaviour is the right one with the benchmark (below), then regenerate. |
| **Float noise on a tie** | One or two rows off out of thousands, argmax unchanged, and the code path of this model did not change. Typical of feature-space k-NN (DGCNN), FPS and anything that sorts near-equal values. | Find what differs between the run that wrote the snapshot and this one (device, TF32, a shared GPU). Regenerate only if the snapshot was written off the GPU. |
| **Run-to-run flake** | The same command on the idle GPU passes on some runs and fails on others, each failure with the same difference: the model lands on one of two outputs. | Rerun the test alone eight times and report the count. Do not regenerate: that only picks one of the two outcomes. The cure is a deterministic model path or a more stable reduction in the test. |

### Which commit, which input

Two experiments separate the causes. Both need a checkout of the base commit in a scratch directory:

```bash
main=<main checkout>
replay=$PWD/.claude/skills/pretrained-regression/scripts/replay_snapshot.py
base=$(git merge-base HEAD origin/main)
git worktree add --detach "$SCRATCH/base" "$base"
(cd "$SCRATCH/base" && UV_PROJECT_ENVIRONMENT=$main/.venv PYTHONPATH=$PWD/src \
    uv run --no-sync python $replay --save "$SCRATCH/base-batches" <names>)
uv run --no-sync python $replay --against "$SCRATCH/base-batches" <names>
git worktree remove --force "$SCRATCH/base"
```

1. **Does the base pass against its own snapshots?** If the first command already fails, the snapshot was stale
   before your change. Say so plainly: it is a pre-existing failure, not yours. Find the commit with
   `git log --oneline -- <model file> <its transform and layer files> tests/data/models/<name>.safetensors` and
   replay the commits around the one that changed the code without touching the snapshot.
2. **Which model input changed?** `--against` prints every key of the collated batch, the model inputs marked:

   ```text
     batch (model input): equal
     pos_grid (model input): rows_changed=2/2048 max_abs_diff=196
     x (model input): rows_changed=2/2048 max_abs_diff=9.83336
   ```

   Inputs equal and outputs different means the model code changed. An input that differs points at the transform
   or the dataset. Rows are compared in place, so a transform that reorders points reports every row after the
   first move.

For a suspected tie, `--device cpu` against `--device cuda` on the same checkout shows whether the two devices
disagree on that row. Pretraining models draw their masks on the device, so their CPU output never matches a GPU
snapshot: that is expected, not a finding.

## Are the benchmark scores still right

A snapshot test says the output moved, never whether it got better or worse. When outputs change on purpose, the
registered score is the evidence that the new behaviour is the correct one, so measure before regenerating:

1. `examples/benchmark.sh` has one line per checkpoint with its benchmark script. Run that script on the real
   dataset for every affected checkpoint. A run of several hours is the user's call.
2. Compare with the `score` column of `docs/data/models.csv`, which mirrors `WeightsDict(metrics=...)`.
3. Same score to the printed digits: nothing to register. A different score: update `metrics` in the registry,
   rebuild the tables with `docs/scripts/build_model_tables.py`, add a `CHANGELOG.md` line, and refresh the Hub cards
   with the `hf-model-cards` skill. A score that drops needs an explanation before it is registered; the project bar is
   to stay within about half a point of the authors' number.

For float noise on a tie (one point in thousands, argmax unchanged) a full benchmark of one affected checkpoint is
enough to confirm the score did not move.

## Regenerating snapshots

`--force-regen` rewrites the stored output with whatever the model returns now. It turns the current behaviour into
the reference, so it comes last, after the cause is known and the score is checked.

```bash
uv run --no-sync pytest tests/models/test_pretrained.py --run-pretrained --force-regen -q -k "minkunet and semantickitti"
uv run --no-sync pytest tests/models/test_pretrained.py --run-pretrained -q
git status --short tests/data/models
```

- **Scope it with `-k`** to the names you diagnosed. Outputs carry float noise around `1e-6` from one process to the
  next, so an unscoped run rewrites all 253 files and buries the real change in the diff.
- **On the idle GPU, never with `CUDA_VISIBLE_DEVICES=""`.** A snapshot written on CPU fails on the GPU for every
  model with a near-tie. The DGCNN S3DIS snapshots of 0.0.22 were written that way.
- A regenerating run reports each rewritten test as `FAILED ... Regenerated '<path>'`. That is how the test signals
  the write. The second command, without the flag, must be fully green.
- `git status` must list exactly the snapshots you meant to change. Anything else is noise: restore it.
- Stage the snapshots with the code change that made them move, in the same PR. A snapshot regenerated later, in
  another PR, is how the two drift apart.
- Run the full file twice if a regenerated model has a tie: a snapshot that only passes every other run is not a
  reference.

## Report

Lead with the verdict, then one line per failing checkpoint:

```text
Pretrained snapshots: 239 passed, 14 failed (GPU, idle)
- minkunet18-w16.semantickitti.mit-han-lab: intended change (#501, voxel rounding), 22/2048 rows, argmax 100%,
  benchmark 58.89 mIoU = registered. Regenerated.
- dgcnn.s3dis-area3.an-tao: float noise, 1/8192 rows, snapshot written on CPU. Regenerated on the GPU.
```

State what was not run (a skipped optional dependency, a benchmark left to the user) instead of leaving it out.

## Known cases

- **MinkUNet, SemanticKITTI (12 checkpoints).** A fix replaced `Translate` + `Voxelize` by `Quantize(rounding=
  "nearest")` in the registered transform, the authors' rounding. One point of the 2048 in the fixture batch sat on a
  cell boundary and moved to the neighbouring voxel; the sparse convolutions spread that over a few dozen rows with
  differences up to 4.5 in the logits. Argmax unchanged, benchmark within 0.01 mIoU. Intended change, snapshots not
  regenerated in the PR.
- **DGCNN, S3DIS (2 of 6 checkpoints).** The snapshots were regenerated on CPU. In the third EdgeConv layer one point
  has two candidates for its 20th neighbour at distances `1.5386013` and `1.5386014`; CPU and GPU pick different ones.
  One row of 8192 off by 0.05. Float noise, cured by regenerating on the GPU.
- **Group-Free 3D, `groupfree3d-w2x-l12-o256.scannet.ze-liu`.** Fails about one run in four alone on the idle GPU,
  always with `max abs diff 4.0524`, and passes otherwise. The CUDA scatter sum of `knn_interpolate` adds in a varying
  order, two seed logits sit within 3e-6 of each other, and the top-k returns them in either order: the same 256
  candidates with two rows swapped.
- **PTv3, `ptv3.dales.jayakumar-pujar`.** Fails about one run in six, with a difference near 0.1. spconv picks the
  float32 kernel of each convolution width by timing it at first use, and kernels of different tile depths round
  differently.
- **PVCNN, `pvcnn-c0p125.s3dis-area5.mit-han-lab`.** Its output moves by 0.008 to 0.011 between processes, right at the
  tolerance, with no row off in a replay and the argmax unchanged. The cause is not known.

The last three flake on `main` too: rerun the test alone, report it, and never regenerate it.
