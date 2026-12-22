"""Re-pin registered checkpoints to a Hub revision, keeping the registry, the cache and the Hub consistent.

The registry URL pins the commit its weights are served from. After new weights are pushed, the URL must name the
commit that holds them and the cache must hold the file under that revision, or `create_model(pretrained=True)`
keeps loading the old file. This rewrites the `url=` string in the module that registers the checkpoint, then moves
(or, with `--file`, copies) the weight file into `<cache>/<checkpoint>/<revision>/`. `--head` pins every checkpoint
matching `--only` to the head of its own repository, which is how a batch of new checkpoints leaves the placeholder
revision. Dry run unless `--execute`.

Usage:
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/pin_revisions.py --only NAME --revision SHA --execute
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/pin_revisions.py --only NAME --revision SHA --file new.safetensors --execute
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/pin_revisions.py --only "*.open3d" --head --execute   # pin to the Hub heads
"""

import argparse
import inspect
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from hub_common import check_repo_root, hub_parts, registered_checkpoints, repo_id
from huggingface_hub import HfApi

from torch_pointcloud.models._registry import cache_path


def rewrite_url(source: Path, old_url: str, new_url: str) -> None:
    """Replace the one occurrence of the registered URL in the module that registers the checkpoint."""
    text = source.read_text()
    if text.count(old_url) != 1:
        raise SystemExit(f"Expected exactly one occurrence of {old_url!r} in {source}, found {text.count(old_url)}.")
    source.write_text(text.replace(old_url, new_url))


def place_weights(old_path: Path, new_path: Path, file: Optional[Path]) -> None:
    """Put the weight file under the new revision: a copy of `file`, or the cached file moved from the old one."""
    new_path.parent.mkdir(parents=True, exist_ok=True)
    if file:
        shutil.copyfile(file, new_path)
    elif old_path.is_file() and old_path != new_path:
        old_path.replace(new_path)
        if not any(old_path.parent.iterdir()):
            old_path.parent.rmdir()


def repoint_link(link: Path, target: Path) -> None:
    """Point a compatibility symlink of the pre-revision cache layout at the file under the new revision."""
    link.unlink()
    link.symlink_to(target.relative_to(link.parent))


def pin(name: str, entry: Dict[str, Any], revision: str, file: Optional[Path], execute: bool) -> None:
    """Rewrite the registered URL of one checkpoint to `revision` and move its cached weights under it."""
    weights = entry["weights"]
    old_url = weights["url"]
    parts = hub_parts(weights)
    new_url = f"hf://{parts['namespace']}/{parts['repo']}/resolve/{revision}/{parts['file']}"
    source = Path(inspect.getsourcefile(entry["fn"]) or "")
    old_path, new_path = cache_path(old_url), cache_path(new_url)
    link = new_path.parent.parent / new_path.name

    print(f"{name}: {parts['revision'][:10]} -> {revision[:10]}")
    print(f"  {source}: rewrite url")
    if old_url == new_url:
        print("  already pinned to that revision")
    if file:
        print(f"  copy {file} -> {new_path}")
    elif old_path.is_file() and old_url != new_url:
        print(f"  move {old_path} -> {new_path}")
    else:
        print(f"  no cached file to move; the next create_model(pretrained=True) downloads {new_path.name}")
    if link.is_symlink():
        print(f"  repoint {link} -> {new_path.relative_to(link.parent)}")
    if not execute:
        return

    rewrite_url(source, old_url, new_url)
    place_weights(old_path, new_path, file)
    if link.is_symlink():
        repoint_link(link, new_path)


def main() -> None:
    check_repo_root()
    parser = argparse.ArgumentParser(description="Pin registered checkpoints to a Hub revision.")
    parser.add_argument("--only", required=True, help="Glob over checkpoint names.")
    parser.add_argument("--revision", help="Commit sha to pin (40 hex characters, one checkpoint).")
    parser.add_argument("--head", action="store_true", help="Pin each checkpoint to the head of its Hub repository.")
    parser.add_argument("--file", type=Path, help="Weight file to place in the cache at the new revision.")
    parser.add_argument("--execute", action="store_true", help="Apply (default: dry run).")
    args = parser.parse_args()

    checkpoints = registered_checkpoints(args.only)
    if not checkpoints:
        raise SystemExit(f"No registered checkpoint with weights matches {args.only!r}.")
    if bool(args.revision) == args.head:
        raise SystemExit("Pass exactly one of --revision SHA or --head.")
    if (args.revision or args.file) and len(checkpoints) != 1:
        raise SystemExit("--revision and --file need an --only glob matching exactly one checkpoint.")

    api = HfApi()
    for name, (_, entry) in checkpoints.items():
        revision = args.revision or api.model_info(repo_id(name)).sha or ""
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise SystemExit(f"Not a commit sha: {revision!r}")
        pin(name, entry, revision, args.file, args.execute)

    if not args.execute:
        print("Dry run. Pass --execute to apply.")
        return
    print("Done. Run: uv run --no-sync pytest tests/models/test_registered_models.py -k urls")


if __name__ == "__main__":
    main()
