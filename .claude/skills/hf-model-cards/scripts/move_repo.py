"""Rename a published checkpoint: move its Hub repository, its cache directory and the registry URL together.

Run it after renaming the checkpoint in the registry (the `@register_model` name), while its `url=` still names the
old repository. The Hub keeps history across a move, so the pinned revision stays valid; the old repository id
redirects. Afterwards, render and push the new card (it names the checkpoint) and sync the collections with
`--prune`, since their items still point at the old id. Dry run unless `--execute`.

Usage:
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/move_repo.py OLD NEW
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/move_repo.py OLD NEW --execute
"""

import argparse
from pathlib import Path
from typing import List

from hub_common import HF_NAMESPACE, REPO_ROOT, check_repo_root, repo_id
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

from torch_pointcloud.config import MODELS_DIR


def url_prefix(name: str) -> str:
    """The start every registered `url` of a checkpoint's repository shares."""
    return f"hf://{HF_NAMESPACE}/{name}/resolve/"


def registry_sources(prefix: str) -> List[Path]:
    """The package modules whose text contains the URL prefix, i.e. the ones registering the checkpoint."""
    package = REPO_ROOT / "src" / "torch_pointcloud"
    return [path for path in sorted(package.rglob("*.py")) if prefix in path.read_text()]


def on_hub(api: HfApi, repo: str) -> bool:
    """Whether the repository exists on the Hub."""
    try:
        api.repo_info(repo, repo_type="model")
    except RepositoryNotFoundError:
        return False
    return True


def move(api: HfApi, old: str, new: str, sources: List[Path], hub: bool) -> None:
    """Move the Hub repository, rename the cache directory and rewrite the registered URLs."""
    if hub:
        api.move_repo(repo_id(old), repo_id(new), repo_type="model")
    old_dir = Path(MODELS_DIR, old)
    if old_dir.is_dir():
        old_dir.rename(Path(MODELS_DIR, new))
    for source in sources:
        source.write_text(source.read_text().replace(url_prefix(old), url_prefix(new)))


def main() -> None:
    check_repo_root()
    parser = argparse.ArgumentParser(description="Rename a checkpoint on the Hub, in the cache and in the registry.")
    parser.add_argument("old", help="Current checkpoint name (Hub repository and cache directory).")
    parser.add_argument("new", help="New checkpoint name.")
    parser.add_argument("--execute", action="store_true", help="Apply (default: dry run).")
    args = parser.parse_args()

    api = HfApi()
    hub = on_hub(api, repo_id(args.old))
    sources = registry_sources(url_prefix(args.old))
    old_dir, new_dir = Path(MODELS_DIR, args.old), Path(MODELS_DIR, args.new)

    print(f"{repo_id(args.old)} -> {repo_id(args.new)}")
    print(f"  hub: {'move repository' if hub else 'no repository to move'}")
    print(f"  cache: {'move ' + old_dir.as_posix() if old_dir.is_dir() else 'no directory to move'}")
    for source in sources:
        print(f"  {source.relative_to(REPO_ROOT)}: rewrite url")
    if not sources:
        print(f"  registry: no url names {args.old} (already rewritten, or the checkpoint is unregistered)")
    if new_dir.exists():
        raise SystemExit(f"{new_dir} already exists.")
    if not args.execute:
        print("Dry run. Pass --execute to apply.")
        return

    move(api, args.old, args.new, sources, hub)
    print("Done. Next: render and push the card for the new name, then build_hub_collections.py --prune --execute.")


if __name__ == "__main__":
    main()
