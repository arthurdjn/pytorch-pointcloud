"""Shared plumbing of the Hub scripts: the repository root and the registry view.

Every script here imports `torch_pointcloud` from the environment it runs in, so the repository root is the one that
editable install points at. The registry is the source of truth: a checkpoint is published exactly when it is
registered with weights under `hf://torch-pointcloud/`, in the Hub repository `torch-pointcloud/<name>`, at the
revision its `url` pins. A checkpoint loading the authors' own Hub file has no repository to sync; the repository it
may have had before (a kept repository) keeps its card and weights and only follows the registry's `config.json`.
"""

import fnmatch
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

from huggingface_hub import HfApi

import torch_pointcloud
from torch_pointcloud.config import MODELS_DIR
from torch_pointcloud.models import _registry
from torch_pointcloud.models._registry import _REGISTERED_MODELS, Task, WeightsDict, cache_path
from torch_pointcloud.utils.hub import HF_URL_RE

HF_NAMESPACE = "torch-pointcloud"
REPO_ROOT = Path(torch_pointcloud.__file__).resolve().parents[2]

Checkpoints = Dict[str, Tuple[Task, Dict[str, Any]]]
"""Checkpoints hosted in the organisation: name to `(task, registry entry)`."""
KeptCheckpoints = Dict[str, Tuple[Task, str, Dict[str, Any]]]
"""Kept repositories: repository name to `(task, registered name, registry entry)`."""


def check_repo_root() -> Path:
    """Return the repository root, refusing to run against a non-editable install (no sources to read or edit)."""
    if not (REPO_ROOT / "pyproject.toml").is_file() or not (REPO_ROOT / "src" / "torch_pointcloud").is_dir():
        raise SystemExit(
            f"torch_pointcloud is imported from {torch_pointcloud.__file__}, which is not an editable checkout. "
            "Run these scripts with the repository's environment: uv run --no-sync python <script>."
        )
    return REPO_ROOT


def hosted_here(weights: WeightsDict) -> bool:
    """Whether the weights live in a `torch-pointcloud` repository rather than in the authors' own Hub repository."""
    return isinstance(weights["url"], str) and weights["url"].startswith(f"hf://{HF_NAMESPACE}/")


def registered_checkpoints(only: str = "*") -> Checkpoints:
    """Map every registered checkpoint name matching the glob whose weights live in the organisation to its
    `(task, registry entry)`, sorted by name."""
    checkpoints: Checkpoints = {}
    for task, entries in _REGISTERED_MODELS.items():
        for name, entry in entries.items():
            if entry["weights"] is not None and hosted_here(entry["weights"]) and fnmatch.fnmatch(name, only):
                checkpoints[name] = (task, dict(entry))
    return dict(sorted(checkpoints.items()))


def kept_repositories() -> Set[str]:
    """Organisation repositories of the checkpoints that moved to the authors' own Hub file, under their registered
    and former names. Released versions still load them, so they stay published and are never deleted."""
    moved = {
        name
        for entries in _REGISTERED_MODELS.values()
        for name, entry in entries.items()
        if entry["weights"] is not None and not hosted_here(entry["weights"])
    }
    deprecated: Dict[Task, Dict[str, str]] = getattr(
        _registry, "_DEPRECATED_MODELS", {}
    )  # absent before deprecated_names=
    return moved | {old for former_names in deprecated.values() for old, new in former_names.items() if new in moved}


def hub_repositories(api: HfApi) -> Set[str]:
    """The names of the organisation's repositories on the Hub."""
    return {model.id.split("/", 1)[1] for model in api.list_models(author=HF_NAMESPACE, limit=None)}


def kept_checkpoints(api: HfApi, only: str = "*") -> KeptCheckpoints:
    """Map every kept repository matching the glob that exists on the Hub to the `(task, registered name, registry
    entry)` its weights are registered under today; the repository name is that name or a former one. Nothing is
    listed from the Hub when no kept repository matches."""
    kept = {repo for repo in kept_repositories() if fnmatch.fnmatch(repo, only)}
    if not kept:
        return {}
    kept &= hub_repositories(api)
    deprecated: Dict[Task, Dict[str, str]] = getattr(_registry, "_DEPRECATED_MODELS", {})
    checkpoints: KeptCheckpoints = {}
    for task, entries in _REGISTERED_MODELS.items():
        for repo in kept:
            name = deprecated.get(task, {}).get(repo, repo)
            if name in entries:
                checkpoints[repo] = (task, name, dict(entries[name]))
    return dict(sorted(checkpoints.items()))


def repo_id(name: str) -> str:
    """The Hub repository of a checkpoint."""
    return f"{HF_NAMESPACE}/{name}"


def hub_url(weights: WeightsDict) -> str:
    """The single `hf://` URL of a checkpoint; weights split over several files are never hosted here."""
    url = weights["url"]
    if not isinstance(url, str):
        raise SystemExit(f"Not a single Hub file: {url!r}")
    return url


def hub_parts(weights: WeightsDict) -> Dict[str, str]:
    """Split a registered `hf://` URL into `namespace`, `repo`, `revision` and `file`."""
    match = HF_URL_RE.match(hub_url(weights))
    if match is None:
        raise SystemExit(f"Not a Hub URL: {weights['url']!r}")
    return match.groupdict()


def repo_dir(weights: WeightsDict, root: Optional[Path] = None) -> Path:
    """The local directory mirroring a checkpoint's repository: `README.md` and `config.json` plus
    `<revision>/model.safetensors`."""
    return Path(root or MODELS_DIR, hub_parts(weights)["repo"])


def card_path(weights: WeightsDict, root: Optional[Path] = None) -> Path:
    """Where the rendered model card of a checkpoint lives (in the models cache unless `root` is given)."""
    return repo_dir(weights, root) / "README.md"


def config_path(weights: WeightsDict, root: Optional[Path] = None) -> Path:
    """Where the rendered `config.json` of a checkpoint lives (in the models cache unless `root` is given)."""
    return repo_dir(weights, root) / "config.json"


def kept_config_path(repo: str, root: Optional[Path] = None) -> Path:
    """Where the rendered `config.json` of a kept repository lives (in the models cache unless `root` is given)."""
    return Path(root or MODELS_DIR, repo, "config.json")


def weights_path(weights: WeightsDict) -> Path:
    """The cached weight file of a checkpoint, at the revision the registry pins."""
    return cache_path(hub_url(weights))
