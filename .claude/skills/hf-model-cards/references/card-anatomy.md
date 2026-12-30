# Card anatomy: where every line comes from

`build_model_cards.py` renders one `README.md` per registered checkpoint. This maps each part of a card to its
source, then lists the hand-maintained tables that must grow with the registry. Read this when a render raises
`KeyError`, when a diff shows a line you cannot explain, or when adding a family, dataset, author or dependency.

## Frontmatter

| Line | Source |
| --- | --- |
| `license:` | `weights["license"]` through `HF_LICENSES` (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `CC-BY-NC-4.0` only; a new licence string needs a row and a `test_registered_weights_urls_name_the_hub_repo` update) |
| `library_name: torch-pointcloud` | constant |
| `tags:` | `point-cloud`, `3d`, `pytorch`, `torch-pointcloud`, the architecture tag (`ARCHITECTURES[module]["tag"]`, default: module name with `-`), the task tag (`TASK_TAGS`) |
| `datasets:` | `DATASETS[weights["dataset"]]["tag"]` (the Hub dataset id, e.g. every S3DIS area maps to `s3dis`) |
| `base_model:` | `BASE_MODELS[name prefix]`: the registered pretraining checkpoint a fine-tune descends from; omitted on the pretrain itself |
| `model-index:` | one result: task type from `MODEL_INDEX_TASKS` (custom `point-cloud-*` / `3d-object-detection` types pass the Hub validator), dataset title and tag from `DATASETS`, one metric per `weights["metrics"]` entry with `metric_type` (`mAP*`/`AP/*` -> `map`, `*mIoU` -> `mean_iou`, else `accuracy`) |

No `pipeline_tag`: the Hub has none for point clouds. Pretraining checkpoints get no `model-index`.

## Body

| Section | Source |
| --- | --- |
| Title | `# Model card for <name>` |
| Summary | `ARTICLES` / vowel rule + `ARCHITECTURES[module]["title"]` + `TASK_SUMMARIES[task]` + `(summary)` + `Trained on <dataset title>` (`Pretrained` for pretraining) |
| Non-commercial blockquote | added when `license == "CC-BY-NC-4.0"`, naming the upstream repository |
| Model Type | `TASK_TITLES[task]` |
| Params (M), Input channels, Classes, Features | read off `create_model(name, task=task)`: `sum(numel)`, `model.in_channels`, `model.num_classes`, `model.num_features` (features omitted for pretraining) |
| Dataset | `DATASETS[dataset]["title"]` |
| Metrics | `weights["metrics"]` (`name value`, `:g` formatting); omitted when the checkpoint registers no metrics (the pretraining weights) |
| Paper | `{{ paper("<key>") }}` in the module header -> `docs/data/papers.json[key]["title"]`, URL from the same entry or `https://arxiv.org/abs/<key>` |
| Converted from | `weight_source(module, author)`: `FAIR_SOURCES` for `author == "fair"`, `POINTCEPT_SOURCES` for concerto/utonia, `PVCNN_SOURCE`, otherwise `WEIGHT_SOURCES[author]` |
| Install | `pip install torch-pointcloud`, with the `PYPI_EXTRAS` it needs, plus the other `MODULE_EXTRAS` packages of the checkpoint or its module and `flash-attn` when `hparams["use_flash_attn"]`, linking `INSTALL_URL` |
| Usage | see below |
| Feature extraction | classification / segmentation: `forward_features(...)` then `reset_classifier(num_classes=0)` + `forward` with the `(B, F)` / `(N, F)` shape comment; detection: `forward_features` only with the channel count; pretraining: no section |
| Citation | one `bibtex` fence: `ARCHITECTURES[module]["bibkey"]`, then `DATASETS[dataset]["bibkey"]`, then `PACKAGE_BIBTEX` (the `@software` entry with the concept DOI, no version), all entries read from `references/refs.bib` |

## The usage snippet

The snippet is derived, not written:

1. `sample_keys(transform, model)` walks the registered transform (`Compose` steps in order). Every attribute
   named `keys` or ending in `_key(s)` is a read unless it starts with `dst_`, which is a write; a key is needed
   when it is read before any step produced it. `batch` is always produced (by `collate`). Then every required
   parameter of `model.forward` (plus `pos` when optional) is needed unless produced; `x` and `depth` are never
   sample keys (`data.get("x")`, `data["octree"].depth`). Keys are ordered by `KEY_ORDER`.
2. Each needed key renders through `SAMPLE_VALUES` (`pos`, `color`, `normal`, `intensity`, `timestamp`,
   `gps_time`, `norm_pos`, `category`, `segment`, `instance`, `face`, `block_center`, `scene_max`). A transform reading a key
   absent from `SAMPLE_VALUES` is a `KeyError` at render time: add the row.
3. The transform is applied when registered, then `collate([data])`; voxel detectors (a `voxels` forward
   parameter) collate with `batch_from="pos_voxel"` because their batch index counts voxels. Registration models (a
   `ref_pos` forward parameter) collate with `cat_keys=["ref_pos"]`, pair two patches from `REGISTRATION_EXTENTS`
   instead of `SAMPLE_VALUES`, and the snippet ends with `model.decode(out)`.
4. `CUDA_ONLY_MODULES` get `.cuda()` on the model and the batch; everything else runs on CPU.
5. `forward_call` builds `logits = model(...)` (or `out = ...` when the return annotation is not `Tensor`) from
   the forward signature, wrapping at 96 columns.

So a change to a transform's key attributes, to a forward signature, to `num_features` or to `reset_classifier`
changes cards. That is intended: the diff step of the refresh workflow is where such a change is noticed.

## Hand-maintained tables in `build_model_cards.py`

| Table | Keyed by | Add a row when |
| --- | --- | --- |
| `ARCHITECTURES` | model module name | a new module registers weights (`title`, `summary`, `bibkey`, optional `tag`) |
| `WEIGHT_SOURCES` | `weights["author"]` | a new author tag appears (`owner/repo` on GitHub) |
| `FAIR_SOURCES`, `POINTCEPT_SOURCES`, `PVCNN_SOURCE` | module | an author tag shared by several upstreams |
| `DATASETS` | `weights["dataset"]` | a new dataset tag (`title`, Hub `tag`, `bibkey`); every S3DIS area and ScanObjectNN variant is its own key |
| `BASE_MODELS` | name prefix (before the first `.`) | a new fine-tune family with a registered pretrain |
| `MODULE_EXTRAS` | module, or checkpoint when a module's checkpoints differ | a family whose model or registered transform does not run on a bare `pip install torch-pointcloud`; `test_module_extras_name_every_optional_package` reads the packages from the code and fails when a row misses one |
| `PROMPTS` | `weights["dataset"]` | an open-vocabulary checkpoint on a new dataset: three names to prompt that its scenes hold |
| `CUDA_ONLY_MODULES` | module | a family whose kernels have no CPU path |
| `SAMPLE_VALUES` | sample key | a transform reads a key the table lacks |
| `FORWARD_KEYS`, `FEATURE_KEYS` | forward parameter | a parameter's sample key is named differently (`voxels` -> `voxel`, `ref_batch` -> `batch_ref_pos`), or is an optional feature read with `data.get` (`x`, `ref_x`) |
| `REGISTRATION_EXTENTS` | `weights["dataset"]` | a registration checkpoint on a new dataset: side of the flat synthetic patch the card pairs, in the dataset's units (a Gaussian cloud floods the coarse matching with superpoints and runs out of memory) |
| `HF_LICENSES`, `TASK_*`, `MODEL_INDEX_TASKS` | licence / task | a new licence or task |
| `ARTICLES` | architecture title | the vowel rule picks the wrong article |

`build_hub_collections.py` reuses `ARCHITECTURES`, `DATASETS` and `TASK_TITLES`; its `COLLECTION_TITLES` maps the
six tasks onto the five task collections (semantic and part segmentation share one), and its `AUTHOR_COLLECTIONS`
maps an author tag to the title of a collection holding all of that source's checkpoints (`open3d` -> `Open3D-ML`).

Every `bibkey` must exist in this skill's `references/refs.bib`: a row with a new `bibkey` comes with its entry
there, and a render that fails on a missing key means the entry was not added.

## Verifying a push without downloading weights

`HfApi().model_info(repo_id, revision=..., files_metadata=True)` returns each file's LFS `sha256`, the content
hash of `model.safetensors`; `audit_hub.py --revisions` compares it at the pinned revision and at head, and
`--sha256` against the cached file. The same listing gives the git blob id of each plain file, so `--cards DIR`
compares the rendered `README.md` and `config.json` with the served ones by blob id (`sha1("blob <size>\0" + bytes)`)
and fetches `raw/main/<file>` only for a file that differs, to print its diff. Never fetch or `HEAD`
`raw/main/config.json` as a check: every request to it counts as a download. The listing also says whether the
pinned revision holds `config.json`, the file whose requests the Hub counts as downloads while the library is not
registered in huggingface.js.
