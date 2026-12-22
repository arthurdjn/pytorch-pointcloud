"""Report what is out of sync between the registry, the local models cache and the Hugging Face Hub.

Read-only. Always compares the registered checkpoints with the cache directories and the organisation's
repositories, the kept repositories' `config.json` with the registry, and the registry-derived collections with the
live ones. Optional, slower checks: `--cards DIR` diffs freshly rendered cards and configs against the `README.md`
and `config.json` each repository serves (git blob ids are compared first and a file is fetched only to print its
diff); `--revisions` compares the weight file at the pinned revision with
the one at the repository head (an LFS sha256 comparison, no download); `--sha256` also hashes the cached weight files.
Exit status 1 when anything differs.

Usage:
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/audit_hub.py
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/audit_hub.py --cards /tmp/cards --only "pointnext-*"
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/audit_hub.py --revisions --sha256
"""

import argparse
import difflib
import hashlib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from build_hub_collections import collections, existing_collections, plan
from hub_common import (
    HF_NAMESPACE,
    Checkpoints,
    KeptCheckpoints,
    card_path,
    check_repo_root,
    config_path,
    hub_parts,
    kept_checkpoints,
    kept_config_path,
    kept_repositories,
    registered_checkpoints,
    repo_id,
    weights_path,
)
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoSibling

from torch_pointcloud.config import MODELS_DIR
from torch_pointcloud.utils.hub import HF_ENDPOINT


def section(title: str, problems: List[str]) -> int:
    """Print a check's outcome and return how many problems it found."""
    print(f"{'OK ' if not problems else 'DIFF'} {title}" + (f" ({len(problems)})" if problems else ""))
    for problem in problems:
        print(f"    {problem}")
    return len(problems)


def hub_file(name: str, filename: str) -> Optional[str]:
    """The text file a repository serves at its head, or `None` when the repository has none."""
    try:
        with urllib.request.urlopen(f"{HF_ENDPOINT}/{repo_id(name)}/raw/main/{filename}") as response:
            return response.read().decode()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def hub_files(api: HfApi, name: str, revision: Optional[str]) -> Dict[str, RepoSibling]:
    """The files of a repository at a revision, with their git blob id and, for an LFS file, their sha256 (the
    content hashes, so no download is needed)."""
    info = api.model_info(repo_id(name), revision=revision, files_metadata=True)
    return {sibling.rfilename: sibling for sibling in info.siblings or []}


def hub_models(api: HfApi) -> Dict[str, Any]:
    """The organisation's repositories, keyed by checkpoint name."""
    return {model.id.split("/", 1)[1]: model for model in api.list_models(author=HF_NAMESPACE, limit=None)}


def lfs_sha256(sibling: Optional[RepoSibling]) -> Optional[str]:
    """The sha256 of an LFS file on the Hub, `None` for a missing or plain git file."""
    return sibling.lfs.sha256 if sibling is not None and sibling.lfs else None


def blob_id(data: bytes) -> str:
    """The git blob id of a file's content, what the Hub reports for a plain git file."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def file_sha256(path: Path) -> str:
    """The sha256 of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_diff(name: str, filename: str, rendered: str, verbose: bool) -> List[str]:
    """The audit lines for a rendered text file that differs from the served one (fetched here, for the diff)."""
    served = hub_file(name, filename) or ""
    diff = list(difflib.unified_diff(served.splitlines(), rendered.splitlines(), "hub", "rendered", lineterm="", n=0))
    changed = [line for line in diff[2:] if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    lines = [f"{name}: {filename}, {len(changed)} changed lines"]
    if verbose:
        lines.extend(f"    {line}" for line in diff)
    return lines


def check_cache(checkpoints: Checkpoints) -> List[str]:
    """The checkpoints whose weights, card or config are missing from the models cache."""
    problems: List[str] = []
    for name, (_, entry) in checkpoints.items():
        weights = entry["weights"]
        expected = [
            ("cached weights", weights_path(weights)),
            ("rendered card", card_path(weights)),
            ("rendered config", config_path(weights)),
        ]
        problems += [f"{name}: no {what} at {path}" for what, path in expected if not path.is_file()]
    return problems


def unregistered_cache_dirs(everything: Checkpoints) -> List[str]:
    """The cache directories that are not registered checkpoints (stale renames, parked conversions)."""
    return sorted(path.name for path in Path(MODELS_DIR).iterdir() if path.is_dir() and path.name not in everything)


def check_repositories(
    hub: Dict[str, Any], checkpoints: Checkpoints, everything: Checkpoints, kept: List[str]
) -> List[str]:
    """Registered checkpoints without a repository, repositories without a registration, private repositories."""
    problems = [f"not on the Hub: {name}" for name in checkpoints if name not in hub]
    problems += [f"on the Hub but not registered: {name}" for name in sorted(set(hub) - set(everything) - set(kept))]
    problems += [f"private: {name}" for name, model in sorted(hub.items()) if model.private]
    return problems


def check_kept_configs(api: HfApi, kept: KeptCheckpoints, cards_dir: Optional[Path], verbose: bool) -> List[str]:
    """The kept repositories whose `config.json` is missing or, with a render directory, differs from it."""
    problems: List[str] = []
    for repo in kept:
        if not kept_config_path(repo).is_file():
            problems.append(f"{repo}: no rendered config at {kept_config_path(repo)}")
        served = hub_files(api, repo, None).get("config.json")
        if served is None:
            problems.append(f"{repo}: no config.json on the Hub")
        elif cards_dir:
            rendered = kept_config_path(repo, cards_dir)
            if not rendered.is_file():
                problems.append(f"{repo}: config.json not rendered in {cards_dir}")
            elif blob_id(rendered.read_bytes()) != served.blob_id:
                problems.extend(text_diff(repo, "config.json", rendered.read_text(), verbose))
    return problems


def check_cards(api: HfApi, hub: Dict[str, Any], checkpoints: Checkpoints, cards_dir: Path, verbose: bool) -> List[str]:
    """The rendered cards and configs that differ from the files each repository serves at its head."""
    problems: List[str] = []
    for name, (_, entry) in checkpoints.items():
        weights = entry["weights"]
        at_head = hub_files(api, name, None) if name in hub else {}
        rendered_files = [
            ("README.md", card_path(weights, cards_dir)),
            ("config.json", config_path(weights, cards_dir)),
        ]
        for filename, rendered in rendered_files:
            if not rendered.is_file():
                problems.append(f"{name}: {filename} not rendered in {cards_dir}")
            elif filename not in at_head:
                problems.append(f"{name}: no {filename} on the Hub")
            elif blob_id(rendered.read_bytes()) != at_head[filename].blob_id:
                problems.extend(text_diff(name, filename, rendered.read_text(), verbose))
    return problems


def check_revisions(api: HfApi, hub: Dict[str, Any], checkpoints: Checkpoints, sha256: bool) -> List[str]:
    """Pinned revisions whose weights are missing, differ from the head or differ from the cached file."""
    problems: List[str] = []
    for name, (_, entry) in checkpoints.items():
        if name not in hub:
            continue
        weights = entry["weights"]
        pinned = hub_parts(weights)["revision"]
        at_pin, at_head = hub_files(api, name, pinned), hub_files(api, name, None)
        pinned_weights = at_pin.get("model.safetensors")

        if pinned_weights is None:
            problems.append(f"{name}: no model.safetensors at pinned revision {pinned}")
        elif lfs_sha256(pinned_weights) != lfs_sha256(at_head.get("model.safetensors")):
            problems.append(f"{name}: head weights differ from the pinned revision {pinned[:10]} (re-pin)")
        if (
            sha256
            and weights_path(weights).is_file()
            and file_sha256(weights_path(weights)) != lfs_sha256(pinned_weights)
        ):
            problems.append(f"{name}: cached file differs from the Hub file at the pinned revision")
    return problems


def check_collections(api: HfApi) -> List[str]:
    """Missing collections, and the items or notes that differ from what the registry derives."""
    existing = existing_collections(api)
    problems: List[str] = []
    for title, wanted in collections():
        if title not in existing:
            problems.append(f"missing collection: {title}")
        for kind, rows in plan(existing.get(title), wanted).items():
            problems.extend(f"{title}: {kind} {item}" for item, _ in rows)
    return problems


def main() -> None:
    check_repo_root()
    parser = argparse.ArgumentParser(description="Audit the registry against the models cache and the Hub.")
    parser.add_argument("--only", default="*", help="Glob over checkpoint names for the per-checkpoint checks.")
    parser.add_argument(
        "--cards", type=Path, help="Directory of rendered cards and configs to diff against the Hub files."
    )
    parser.add_argument("--revisions", action="store_true", help="Compare pinned and head weights on the Hub.")
    parser.add_argument(
        "--sha256", action="store_true", help="Also hash the cached weight files (implies --revisions)."
    )
    parser.add_argument("--verbose", action="store_true", help="Print full card diffs.")
    args = parser.parse_args()
    args.revisions = args.revisions or args.sha256

    api = HfApi()
    checkpoints = registered_checkpoints(args.only)
    everything = registered_checkpoints()
    problems = section("cache", check_cache(checkpoints))

    stale = unregistered_cache_dirs(everything)
    if stale:
        print(f"NOTE cache directories that are not registered checkpoints ({len(stale)}): {', '.join(stale)}")

    hub = hub_models(api)
    kept = sorted(set(hub) & kept_repositories())
    if kept:
        print(
            f"NOTE kept for released versions, weights now load from the authors' repository ({len(kept)}): "
            f"{', '.join(kept)}"
        )
    problems += section("repositories", check_repositories(hub, checkpoints, everything, kept))
    problems += section(
        "kept configs", check_kept_configs(api, kept_checkpoints(api, args.only), args.cards, args.verbose)
    )
    if args.cards:
        problems += section("cards", check_cards(api, hub, checkpoints, args.cards, args.verbose))
    if args.revisions:
        problems += section("revisions", check_revisions(api, hub, checkpoints, args.sha256))
    problems += section("collections", check_collections(api))

    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
