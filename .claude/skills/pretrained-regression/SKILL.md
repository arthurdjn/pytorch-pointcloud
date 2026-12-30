---
name: pretrained-regression
description: Check that the released weights still give the same output after a change to a model, layer, op, transform or registry entry. Covers the snapshot tests, reading a failure and regenerating a snapshot.
---

# I changed a model: are the released weights still right?

`tests/models/test_pretrained.py` runs every registered checkpoint on two samples and compares the output with a
snapshot in `tests/data/models`. CI skips it, so this local run is the only check.

## When

Before a push that touches `src/torch_pointcloud`, a registry entry (`transform`, `input_keys`, `hparams`, `url`),
`tests/conftest.py` or `tests/data/datasets`, and before a release.

## Steps

1. Run all of it. Layers and transforms are shared by models that do not look related.

   ```bash
   uv run --no-sync pytest tests/models/test_pretrained.py --run-pretrained -q
   ```

   Use the GPU, with nothing else on it: the snapshots were written there, and sparse models are skipped without one.
   In a worktree, take the environment of the main checkout and the sources of the worktree:

   ```bash
   PYTHONPATH=$PWD/src uv run --no-sync --project <main checkout> pytest tests/models/test_pretrained.py --run-pretrained -q
   ```

2. If a transform, an inferer or a metric changed, run the examples too:

   ```bash
   uv run --no-sync pytest tests/examples/test_examples.py --run-examples --run-pretrained -q
   ```

3. Read each failure. The message says how far the output moved and how much of it:

   ```
   output values changed (max abs diff 2.25, 22/2048 rows off, 100.00% equal argmax, atol=0.005, rtol=0.05)
   ```

4. Find the cause among these four before you change anything:
   - **Regression.** Many rows are off, fewer predictions are equal, or the shape changed, and the change was not meant to
     reach this model. Fix the code.
   - **Intended change.** The model now receives or computes something else on purpose. Prove that it is better or equal
     with the benchmark of the checkpoint (its line in `examples/benchmark.sh`, compared with `docs/data/models.csv`),
     then regenerate.
   - **Tie.** One or two rows are off, the predictions are equal, and the code of this model did not change: two
     neighbors at the same distance swapped. Find what differs from the run that wrote the snapshot, often the device.
     Regenerate only if it was not written on the GPU.
   - **Flake.** The same command passes on some runs. Run the test alone a few times and report how often it fails. Do
     not regenerate.
5. Report the counts, the cause of each failure, and what you did not run.

To see whether a failure is yours, run the same test on the commit you started from:
`git worktree add --detach <folder> origin/main`.

## Regenerate a snapshot

Only for an intended change with a checked score, or a snapshot that was not written on the GPU. Name the checkpoints
with `-k`: without it, every file changes by float noise.

```bash
uv run --no-sync pytest tests/models/test_pretrained.py --run-pretrained --force-regen -q -k "<name>"
uv run --no-sync pytest tests/models/test_pretrained.py --run-pretrained -q
git status --short tests/data/models
```

The first command reports every file it writes as a failure, the second must pass. Commit the snapshots with the change
that moved them.

## What can go wrong

- Every checkpoint downloads again: `$TORCH_POINTCLOUD_CACHE_DIR` is not set in this shell.
- These fail now and then on `main` too:
  - `groupfree3d-w2x-l12-o256.scannet.ze-liu`, about one run in four, always by 4.0524;
  - `ptv3.dales.jayakumar-pujar`, about one run in six, by about 0.1;
  - `pvcnn-c0p125.s3dis-area5.mit-han-lab`, by about 0.01, just over the tolerance.

Next: when a score changed, update `metrics` in the registry, rebuild the tables with
`docs/scripts/build_model_tables.py`, and publish it with `hf-model-cards` after the merge.
