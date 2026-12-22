"""Publish registered checkpoints to the Hugging Face Hub, one repository per checkpoint.

For each checkpoint, `README.md` (rendered by `build_model_cards.py`), `config.json` (rendered by
`build_model_configs.py`) and `model.safetensors` (the cached file at the pinned revision) are committed to
`torch-pointcloud/<checkpoint>`. The registry, not the filesystem, decides what is published. Every run is a dry run
unless `--execute` is passed. A weights upload moves the repository head, so the command prints the new commit and
the `pin_revisions.py` call that re-pins the registry to it. A kept repository (`hub_common.kept_checkpoints`) only
ever receives its `config.json`; its card and weights stay as released.

Usage:
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/upload_model_hub.py                       # dry run, all
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/upload_model_hub.py --cards --execute     # cards only
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/upload_model_hub.py --configs --execute   # config.json only
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/upload_model_hub.py --only "pointnext-*" --cards --execute
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/upload_model_hub.py --only NAME --weights --file new.safetensors --execute
"""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

from hub_common import (
    Checkpoints,
    KeptCheckpoints,
    card_path,
    check_repo_root,
    config_path,
    hub_parts,
    kept_checkpoints,
    kept_config_path,
    registered_checkpoints,
    repo_id,
    weights_path,
)
from huggingface_hub import CommitOperationAdd, HfApi

from torch_pointcloud.models._registry import WeightsDict

Files = List[Tuple[str, Path]]
"""The files of one commit: `(path in the repository, local file)` pairs."""
Plan = List[Tuple[str, Files]]
"""One entry per repository to update: `(checkpoint or kept repository name, files)`."""


def checkpoint_files(weights: WeightsDict, cards: bool, configs: bool, weight_file: Optional[Path]) -> Files:
    """The files a hosted checkpoint's commit carries; `weight_file` replaces the cached weights when given."""
    files: Files = []
    if cards:
        files.append(("README.md", card_path(weights)))
    if configs:
        files.append(("config.json", config_path(weights)))
    if weight_file is not None:
        files.append(("model.safetensors", weight_file))
    return files


def build_plan(
    checkpoints: Checkpoints, kept: KeptCheckpoints, cards: bool, configs: bool, weights: bool, file: Optional[Path]
) -> Tuple[Plan, List[str]]:
    """Pair every repository with the files to commit, and list the names whose files are not all rendered."""
    plan: Plan = []
    missing: List[str] = []
    for name, (_, entry) in checkpoints.items():
        weight_file = (file or weights_path(entry["weights"])) if weights else None
        files = checkpoint_files(entry["weights"], cards, configs, weight_file)
        if all(path.is_file() for _, path in files):
            plan.append((name, files))
        else:
            missing.append(name)

    for repo in kept:
        files = [("config.json", kept_config_path(repo))]
        if files[0][1].is_file():
            plan.append((repo, files))
        else:
            missing.append(repo)
    return plan, missing


def print_plan(plan: Plan, checkpoints: Checkpoints, kept: KeptCheckpoints) -> None:
    """One line per repository: its size and license, `(kept)` for a kept repository, then the total."""
    total = 0
    for name, files in plan:
        size = sum(path.stat().st_size for _, path in files)
        total += size
        entry = kept[name][2] if name in kept else checkpoints[name][1]
        suffix = "  (kept)" if name in kept else ""
        print(f"{repo_id(name):72} {size / 1e6:8.0f} MB  {entry['weights']['license']}{suffix}")
    print(f"{len(plan)} repositories, {total / 1e9:.1f} GB")


def upload(api: HfApi, name: str, files: Files, private: bool, create: bool) -> str:
    """Commit the files to the checkpoint's repository, creating it first when asked; return the commit sha."""
    repo = repo_id(name)
    if create:
        api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
        if private and not api.repo_info(repo, repo_type="model").private:
            raise SystemExit(f"{repo} exists and is public; make it private before uploading with --private.")

    operations = [CommitOperationAdd(path_in_repo=target, path_or_fileobj=path) for target, path in files]
    what = " and ".join(target for target, _ in files)
    info = api.create_commit(repo, operations, repo_type="model", commit_message=f"Update {what} for {name}")
    return str(info.oid)


def repin_hint(name: str, oid: str, file: Optional[Path]) -> str:
    """The `pin_revisions.py` call that points the registry at the commit a weights upload created."""
    file_option = f" --file {file.as_posix()}" if file else ""
    return (
        "  weights changed: re-pin the registry with\n"
        "  uv run --no-sync python .claude/skills/hf-model-cards/scripts/pin_revisions.py "
        f"--only {name} --revision {oid}{file_option} --execute"
    )


def main() -> None:
    check_repo_root()
    parser = argparse.ArgumentParser(description="Upload registered checkpoints to the Hugging Face Hub.")
    parser.add_argument("--only", default="*", help="Glob over checkpoint names (default: all).")
    parser.add_argument("--cards", action="store_true", help="Upload README.md (default: cards, configs and weights).")
    parser.add_argument(
        "--configs", action="store_true", help="Upload config.json (default: cards, configs and weights)."
    )
    parser.add_argument(
        "--weights", action="store_true", help="Upload model.safetensors (default: cards, configs and weights)."
    )
    parser.add_argument("--file", type=Path, help="Weight file to upload instead of the cached one (one checkpoint).")
    parser.add_argument("--private", action="store_true", help="Create missing repositories as private.")
    parser.add_argument("--execute", action="store_true", help="Upload (default: dry run).")
    args = parser.parse_args()
    if not (args.cards or args.configs or args.weights):
        args.cards = args.configs = args.weights = True

    api = HfApi()
    checkpoints = registered_checkpoints(args.only)
    kept = kept_checkpoints(api, args.only) if args.configs else {}
    if args.file and (len(checkpoints) != 1 or not args.weights):
        raise SystemExit("--file needs --weights and an --only glob matching exactly one checkpoint.")

    plan, missing = build_plan(checkpoints, kept, args.cards, args.configs, args.weights, args.file)
    print_plan(plan, checkpoints, kept)
    if missing:
        raise SystemExit(
            f"Not ready (missing README.md, config.json or model.safetensors in the cache): {', '.join(missing)}"
        )
    if not args.execute:
        print("Dry run. Pass --execute to upload.")
        return

    for name, files in plan:
        oid = upload(api, name, files, args.private, create=name not in kept)
        print(f"uploaded {repo_id(name)} @ {oid}")
        if name not in kept and args.weights and oid != hub_parts(checkpoints[name][1]["weights"])["revision"]:
            print(repin_hint(name, oid, args.file))


if __name__ == "__main__":
    main()
