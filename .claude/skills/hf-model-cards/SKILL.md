---
name: hf-model-cards
description: Bring the Hugging Face organization torch-pointcloud in line with the registry. Covers model cards, configs and collections after a merge, and uploading new weights or renaming a checkpoint.
---

# A model is merged: the Hub must follow

Each checkpoint whose weights we host is a repository `torch-pointcloud/<name>` with `model.safetensors`, `config.json`
and `README.md`. The last two are rendered from the registry and from `assets/`. Never edit them on the Hub.

## When

After the merge of a new checkpoint, or of a change to the name, scores, license, dataset, transform, `hparams` or paper of
one.

## Steps

From the root of an up-to-date `main`. Every script takes names or globs, and all checkpoints without one.

```bash
S=.claude/skills/hf-model-cards/scripts
```

1. Render into `build/cards`, which is emptied first. This builds the models, so it needs their optional packages and,
   for SPVCNN, a GPU.

   ```bash
   uv run --no-sync python $S/render_cards.py 'pointmlp-*'
   ```

2. Run the code of the cards, on the GPU. A card that fails is not published.

   ```bash
   failed=
   for card in build/cards/*/README.md; do
     sed -n '/^```python$/,/^```$/{//!p}' $card | uv run --no-sync python - || failed="$failed $card"
   done
   echo "failed: ${failed:-none}"
   ```

3. Read the differences with the Hub. Each line must come from the change that you publish. If not, correct the registry
   or `assets/cards.json` and render again.

   ```bash
   uv run --no-sync python $S/publish.py
   ```

4. Upload, once the maintainer has agreed to this list:

   ```bash
   uv run --no-sync python $S/publish.py --execute
   ```

5. Update the collections, first without `--execute`:

   ```bash
   uv run --no-sync python $S/sync_collections.py 'pointmlp-*'
   uv run --no-sync python $S/sync_collections.py 'pointmlp-*' --execute
   ```

6. Compare the Hub with the registry: `make test-hub`.

## New weights

The registry pins the commit that holds the weights, so they are uploaded before the merge. If the authors have a safe file
on the Hub (`.safetensors`, or one that `torch.load(weights_only=True)` opens), register that file with a
`pretrained_filter_fn` and skip this section: it needs no repository of ours.

1. Save them with `save_file(state_dict, "model.safetensors", metadata={"format": "pt"})`.
2. Upload them, after the maintainer has agreed, and read the commit:

   ```bash
   hf upload torch-pointcloud/<name> model.safetensors
   hf models info torch-pointcloud/<name> --expand sha
   ```

3. Register `url="hf://torch-pointcloud/<name>/resolve/<sha>/model.safetensors"`.
4. Add what is new, an architecture, a dataset or an author, to `assets/cards.json`, and its citation to
   `assets/refs.bib`. The tests name what is missing: `uv run --no-sync pytest .claude/skills/hf-model-cards/tests`.

## Rename a checkpoint

In the pull request that renames it, after the maintainer has agreed. The Hub redirects the former name and the pinned
commit stays valid, so released versions still load the weights.

```bash
hf repos move torch-pointcloud/<old> torch-pointcloud/<new>
git grep -l 'torch-pointcloud/<old>/' src | xargs sed -i 's|torch-pointcloud/<old>/|torch-pointcloud/<new>/|'
```

After the merge, follow the steps for `<new>`, and give both names to `sync_collections.py`.

## What can go wrong

- `KeyError` in `render_cards.py`: a row is missing in `assets/cards.json` or `assets/refs.bib`.
- `RepositoryNotFoundError` in `publish.py`: the weights are not uploaded yet.
- An upload is refused: `hf auth whoami` must list `torch-pointcloud`.
- The commit of the registry is not the last one of the repository: normal after an upload of a card. `make test-hub`
  checks that both hold the same weights.
- A repository under `kept` in `assets/cards.json` serves released versions, while the registry now loads the file of the
  authors. Only its `config.json` is updated. Never delete or rename it, and add a row when another checkpoint moves.

Next: `pretrained-regression` tells whether a score still holds, `deprecation` keeps the former name of a checkpoint
working.
