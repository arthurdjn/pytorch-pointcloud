---
name: hf-model-cards
description: Create, refresh, verify, publish, rename or remove the Hugging Face model cards, weight repositories and collections of torch-pointcloud (organisation `torch-pointcloud`, one repository per registered checkpoint) and keep them in sync with this repository's model registry. Use it whenever the user mentions Hugging Face, the Hub, HF, model cards, a checkpoint's README, model-index metrics, collections, pinning or re-pinning a weights revision, publishing or updating pretrained weights, renaming or moving a checkpoint, or after any change to a registered checkpoint's name, task, metrics, license, dataset, transform, forward signature or paper, even when they only say "update the cards", "push the weights" or "is the Hub up to date".
---

# Hugging Face model cards and weights for torch-pointcloud

The Hub is a mirror of the registry, never a second source of truth. Every registered checkpoint whose weights
live in the organisation (`weights=WeightsDict(url="hf://torch-pointcloud/...")` in
`src/torch_pointcloud/models/*.py`) is one public repository `torch-pointcloud/<checkpoint>` holding exactly three
files, `model.safetensors`, `config.json` and `README.md`, and every card, config, note and collection is rendered
from the registry. So "sync" always means: change the registry (or the data it points at), re-render, diff, verify,
push. Never hand-edit a card or a config on the Hub or in the cache. A checkpoint that loads the authors' own Hub file has no repository
here: see "Weights hosted by the authors".

## The mirror, piece by piece

| Where | What | Who owns it |
| --- | --- | --- |
| `src/torch_pointcloud/models/<module>.py` | `WeightsDict`: `url`, `dataset`, `metrics`, `classes`, `author`, `license`; `hparams`, `transform`, `input_keys` | the registry (source of truth) |
| `url` = `hf://torch-pointcloud/<name>/resolve/<40-hex sha>/model.safetensors` | the Hub path, pinned to the commit that holds the weights | pinned by the test `test_registered_weights_urls_pin_a_hub_revision` |
| `~/.cache/torch-pointcloud/models/<name>/<sha>/model.safetensors` | the cached weight file (`cache_path(url)`) | `resolve_weights` downloads it |
| `~/.cache/torch-pointcloud/models/<name>/README.md` | the rendered card, i.e. the upload tree | `build_model_cards.py` |
| `~/.cache/torch-pointcloud/models/<name>/config.json` | the rendered config: the registry entry as data (name, task, `hparams`, `input_keys`, dataset, metrics, classes, author, license) | `build_model_configs.py` |
| `docs/data/papers.json` | paper title and URL | docs data |
| `references/refs.bib` (this skill) | the BibTeX entries the cards cite | the skill, one entry per table `bibkey` |
| Hub collections: 5 tasks + one per architecture + one per `AUTHOR_COLLECTIONS` source (Open3D-ML) | items with a "dataset - metrics" note | `build_hub_collections.py`; the `OpenPoints` collection is maintained by hand, never touch it |

The cache is `$TORCH_POINTCLOUD_CACHE_DIR` when it is set and `~/.cache/torch-pointcloud` otherwise.

A card is rendered by instantiating the model: parameter count, input channels, classes, feature width and the
exact `model(...)` call come off the live object, the sample keys come from the registered transform, and the
install section names the optional packages the family needs. That is why a card never drifts from the code, and
also why rendering a family needs that family's optional dependency installed (use `--only`).

The repository head moves every time a card is pushed, so `HEAD != pinned revision` is normal. What must hold is
that the `model.safetensors` served at the pinned revision is the one at head (same LFS sha256); the audit checks
exactly that, no download needed.

## Weights hosted by the authors

The registry loads the authors' own file instead of a copy when all four hold:

1. the file is on the Hugging Face Hub;
2. the `url` pins a commit, `hf://<namespace>/<repo>/resolve/<40-hex sha>/<file>`;
3. it loads safely: `.safetensors`, or a `.pth` that opens with `torch.load(weights_only=True)`;
4. its size is reasonable: a training checkpoint a few times the weights is acceptable, one far beyond that is not.

The keys are then mapped at load by `pretrained_filter_fn` and no `torch-pointcloud` repository is created, gated or
not. Sonata, Concerto, Utonia and the DALES PTv3 work this way. Any other file (Google Drive, GitHub releases, an
unsafe or inflated file) is converted once and uploaded to `torch-pointcloud/<name>`.

- `hub_common.registered_checkpoints` skips these entries (and any entry whose `url` is a tuple of files), so no
  script renders, uploads, pins or collects them.
- Their former `torch-pointcloud/<name>` repositories, under the registered or former name
  (`hub_common.kept_repositories`), stay published as they are: released versions still load them, and they are
  the fallback if the authors' repository disappears. Never delete, re-upload or rename them; their cards, weights
  and collection items are frozen. `audit_hub.py` prints them as a `NOTE kept for released versions` line and
  `build_hub_collections.py --prune` leaves their items in place.
- Their `config.json` is the one file that follows the registry (`hub_common.kept_checkpoints`): rendered from
  the entry the weights are registered under today, so `name` in the file is the registered name even when the
  repository carries a former one. `build_model_configs.py` renders it, `upload_model_hub.py --configs` pushes it
  and `audit_hub.py` reports it under `kept configs`.

## Download counts

The Hub counts a download on every GET or HEAD of a repository's query file. The `torch-pointcloud` library is
registered in [huggingface.js](https://github.com/huggingface/huggingface.js/pull/2662) with `model.safetensors` as
that file, so a card must keep `library_name: torch-pointcloud`. Counts aggregate with about a day of delay.

`config.json` is the registry entry as data, for readers and tools; the loader never requests it.

## Scripts

All live in this skill's `scripts/` directory and run from the repository root with the project environment
(`uv run --no-sync python .claude/skills/hf-model-cards/scripts/<script>.py`). They import `torch_pointcloud`
from the editable install and refuse to run against anything else, and they need `huggingface_hub`, which is not
a project dependency (`uv pip install huggingface_hub`). Every script that writes to the Hub, the cache or `src/`
is a dry run until `--execute` is passed. `--only GLOB` restricts any of them to matching names.

| Script | Does |
| --- | --- |
| `audit_hub.py` | Read-only report: registry vs cache vs Hub repositories vs collections. `--cards DIR` diffs rendered cards and configs against the served `README.md` and `config.json`, `--revisions` checks the pinned weights are the head weights, `--sha256` also hashes the cached files. Exit 1 when anything differs. |
| `build_model_cards.py` | Renders cards. `--out DIR` writes to a scratch tree (always do this first), no `--out` writes into the cache (the upload tree). |
| `build_model_configs.py` | Writes each checkpoint's `config.json` from the registry entry (no model instantiation, so no optional dependency needed). Same `--out` / `--only` as the card builder. |
| `run_card_blocks.py` | Executes every `python` fence of the rendered cards, one interpreter per card, `--workers N` in parallel. |
| `upload_model_hub.py` | Commits `README.md`, `config.json` and/or `model.safetensors` per repository (`--cards`, `--configs`, `--weights`, `--file` for a new weight file). Prints the new commit sha after a weights upload. |
| `pin_revisions.py` | Rewrites the registry `url` to a revision and moves or copies (`--file`) the cached weights under it: `--revision SHA` for one checkpoint, `--head` for every match of `--only` (each to its own repository head). |
| `move_repo.py OLD NEW` | Renames a checkpoint everywhere: Hub repository, cache directory, registry URL. |
| `build_hub_collections.py` | Creates or syncs the task and architecture collections and their notes; `--prune` drops items no longer registered. |

## Tests

`uv run --no-sync pytest .claude/skills/hf-model-cards/tests` runs the scripts' tests in under a second: a dummy
checkpoint registered for the test, a models cache under `tmp_path` and a `Mock` Hub API, so nothing reaches the
network or the real cache. Run them after changing a script or a builder table; `test_bibtex_has_an_entry_for_every_bibkey`
catches a `bibkey` missing from `references/refs.bib`. Lint and type-check the skill with
`uv run --no-sync ruff check .claude/skills/hf-model-cards` and
`MYPYPATH=.claude/skills/hf-model-cards/scripts uv run --no-sync mypy .claude/skills/hf-model-cards/scripts .claude/skills/hf-model-cards/tests`.

## Workflows

### Is the Hub in sync?

```bash
uv run --no-sync python .claude/skills/hf-model-cards/scripts/audit_hub.py --revisions
```

The repository's own gate is `make test-hub` (`pytest tests/models/test_hub_sync.py --run-hub`, the `Hub Sync`
workflow nightly and after a push to `main` touching the models): every hosted checkpoint has a public
repository, its card metrics and license and its `config.json` follow the registry, and the pinned weights are the head
weights, without rendering a card. It names the repositories kept under a former name the registry
has dropped (`FORMER_KEPT_REPOSITORIES`); add a row there when a deprecation of a moved checkpoint is removed.

Cards and configs are only comparable after rendering, so for a full answer render first into a scratch directory
(`build_model_cards.py --out <dir>` and `build_model_configs.py --out <dir>`), then
`audit_hub.py --cards <dir> --revisions`. Rendering all cards needs every optional dependency and takes a few
minutes; the configs render in seconds without any. When a change is local to a family, render and audit with
`--only "<family>-*"`. A `DIFF cards` line on `config.json` alone means the registry entry changed (metrics,
hparams, classes, license) without a config push: run the refresh workflow below for that family.

### Refresh the cards and configs (after a metric, name, task, license, hparams, transform, signature or paper change)

1. Render to scratch: `build_model_cards.py --out <scratch>/cards [--only ...]` and
   `build_model_configs.py --out <scratch>/cards [--only ...]` (the config changes with the registry entry: hparams,
   input keys, dataset, metrics, classes, author, license).
2. Diff against the Hub: `audit_hub.py --cards <scratch>/cards --verbose [--only ...]`. Read the diff. Every
   changed line must be explained by the change that motivated the refresh; an unexpected line (a lost input
   key, a changed parameter count, a `KeyError` at render time) is a bug to fix in the registry or the builder,
   not something to push.
3. Run the snippets of the changed cards: `run_card_blocks.py --dir <scratch>/cards [--only ...]`. All of them
   must run clean; GPU-only families need the CUDA device, and a card whose usage block fails must never ship.
4. Install into the cache: re-run the builders without `--out` (or copy the scratch files over), then
   `upload_model_hub.py --cards --configs [--only ...]` as a dry run and read the list.
5. Push only on the user's explicit go: add `--execute`. Publishing is outward-facing; do not infer permission
   from "make them in sync".
6. Verify: `audit_hub.py --cards <scratch>/cards [--only ...]` must report `OK cards`, meaning the served
   `README.md` and `config.json` are byte-identical to what was rendered.

### Publish new weights for an already registered checkpoint

1. Save the file as safetensors with `__metadata__ {"format": "pt"}` (the Hub only recognises the file that
   way) and check `load_state_dict` strict-loads it into the registered architecture.
2. `upload_model_hub.py --only <name> --weights --file <path> --execute` (after the dry run). Note the printed
   commit sha.
3. `pin_revisions.py --only <name> --revision <sha> --file <path> --execute`: rewrites the `url` in the module,
   places the file under the new revision in the cache, repoints the compat symlink if there is one.
4. `uv run --no-sync pytest tests/models/test_registered_models.py -k urls`, then re-render and push the card and
   config (the parameter count or metrics may have moved), then `build_hub_collections.py --execute` (the note
   carries the metrics).

### Publish brand-new checkpoints

The registry needs a revision before the Hub has one, so bootstrap with a placeholder: register each checkpoint
with `url="hf://torch-pointcloud/<name>/resolve/" + "0" * 40 + "/model.safetensors"`, its `dataset`, `metrics`,
`classes`, `author` and `license`, and put the file at `cache_path(url)` (that is
`~/.cache/torch-pointcloud/models/<name>/000...0/model.safetensors`). A card never names the revision and its
snippets load the cached placeholder file, so cards are rendered and run before anything exists on the Hub, and
card, config and weights go up in one commit per repository. `GLOB` matches the new checkpoints (e.g. `"*.open3d"`).

1. Add the rows a new architecture, dataset or author needs to the builder tables, and each new `bibkey` to
   `references/refs.bib`: see `references/card-anatomy.md`.
2. Render to scratch and run: `build_model_cards.py --only GLOB --out <scratch>/cards`,
   `build_model_configs.py --only GLOB --out <scratch>/cards`, then `run_card_blocks.py --dir <scratch>/cards
   --only GLOB`. Read every card and config; all snippets must run clean.
3. Install into the cache (`build_model_cards.py --only GLOB`, `build_model_configs.py --only GLOB`), then
   `upload_model_hub.py --only GLOB` as a dry run: card, config and weights, one repository each, created public.
4. On the user's explicit go: the same command with `--execute`.
5. `pin_revisions.py --only GLOB --head --execute` moves every file from the placeholder to its repository head
   and rewrites the URLs; then `uv run --no-sync pytest tests/models/test_registered_models.py -k urls`.
6. `build_hub_collections.py` (dry run, then `--execute`): the new items, and a collection for a new architecture.
7. Verify: `audit_hub.py --cards <scratch>/cards --revisions --only GLOB` reports `OK cards` and `OK revisions`.

### Rename or move a checkpoint

1. Rename it in the registry (the `@register_model` name and any `BASE_MODELS` parent that names it), leaving
   the `url` as is for the moment.
2. `move_repo.py <old> <new>` then `--execute`: moves the Hub repository (history and the pinned revision
   survive, the old id redirects), renames the cache directory, rewrites the URL prefix in `src/`.
3. Render and push the card and config for the new name (the title, `model-index` name and `name` field change),
   then `build_hub_collections.py --prune --execute`, whose items still point at the old id.

### Unpublish a checkpoint

Never for a checkpoint whose weights moved to the authors' repository (see "Weights hosted by the authors").
Deleting is irreversible and the user runs it: `hf repos delete torch-pointcloud/<name>`. Before that, remove the
registration and run `build_hub_collections.py --prune --execute`; move the cache directory to
`~/.cache/torch-pointcloud/_unregistered/` rather than deleting it. `audit_hub.py` then reports the repository as
"on the Hub but not registered" until it is gone.

### Collections

`build_hub_collections.py` is idempotent: run it after any registry change. It fetches the collections first,
so its dry run is the plan. Items are keyed by repository id and notes are synced explicitly because
`add_collection_item(exists_ok=True)` returns on an existing item without touching its note. Collection order on
the organisation page is not reliably scriptable: `position` sometimes no-ops, so check the page and finish by
drag-and-drop in the UI if order matters.

## Rules, and why

- **Dry run, diff, then push on an explicit go.** Every script defaults to a dry run and the audit is read-only.
  A push publishes to every public repository of the organisation at once, and the only reliable review is the diff of the rendered cards and configs against what is served.
- **Render to a scratch directory before writing into the cache.** The cache is the upload tree, and the
  uploader takes whatever `README.md` is there. Comparing scratch against the served READMEs is what makes the
  diff meaningful.
- **Pushing uses the `hf` CLI login.** `hf auth whoami` must list `orgs=torch-pointcloud`; a fine-grained token
  needs org-level repo write. Nothing in `src/` writes to the Hub.
- **A card must run.** The usage and feature-extraction snippets are executed before every publish because a
  builder change once served `KeyError: 'octree'` on three cards. The runner concatenates a card's fences into
  one namespace, exactly as a reader would paste them.
- **Trust the audit's sha comparison over any local reasoning about revisions.** `HEAD != pinned` is normal
  after a card push; only the LFS sha256 of `model.safetensors` at the two revisions says whether a re-pin is
  needed.
- **Cards are not regenerated per release.** The package BibTeX has no version field for that reason; a card
  changes when the checkpoint's facts change.
- **Nothing in `docs/data/models.csv` is a source for the cards**; it is itself generated from the registry.
  Metrics live in the registry `metrics` dict.
- **Environment.** Always `uv run --no-sync python` from the repository root. If `import torch_geometric`
  segfaults, the venv has drifted (reinstall the torch stack; `docker/install.sh` has the compatible versions); nothing on the Hub side is at fault. The builder reads
  this skill's `references/refs.bib`, which needs an entry for every `bibkey` in the tables.

## Before reporting done

Say exactly which of these ran and what they printed: the rendered-vs-Hub diff of cards and configs (which lines,
why), the snippet run (`N/N cards ran clean`), the upload (dry run or executed, how many repositories, the commit
sha for weights), and the final audit (`OK cards`, `OK revisions`, `OK collections`). A push that was not re-audited is not done.

For how each line of a card is derived, and which hand-maintained table to extend for a new family, dataset,
author, licence or optional dependency, read `references/card-anatomy.md`.
