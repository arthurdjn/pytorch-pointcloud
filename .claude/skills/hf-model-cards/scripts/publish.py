"""Print how the cards in `build/cards` differ from the Hub, and upload them with `--execute`."""

import argparse
from difflib import unified_diff
from pathlib import Path
from typing import List, Sequence

from huggingface_hub import hf_hub_download, upload_folder
from huggingface_hub.errors import RemoteEntryNotFoundError
from huggingface_hub.utils.tqdm import disable_progress_bars
from render_cards import ORGANIZATION, OUT, matches


def served_text(repository: str, filename: str) -> str:
    try:
        return Path(hf_hub_download(f"{ORGANIZATION}/{repository}", filename)).read_text()
    except RemoteEntryNotFoundError:
        return ""


def changed_files(folder: Path) -> List[str]:
    """Print the diff of every file that differs from the Hub, and return their names."""
    changed = []
    for path in sorted(folder.iterdir()):
        served, rendered = served_text(folder.name, path.name), path.read_text()
        if served == rendered:
            continue
        changed.append(path.name)
        title = f"{folder.name}/{path.name}"
        print(
            *unified_diff(served.splitlines(), rendered.splitlines(), f"hub/{title}", title, n=0, lineterm=""), sep="\n"
        )
    return changed


def publish(patterns: Sequence[str], execute: bool, out: Path = OUT) -> None:
    folders = [folder for folder in sorted(out.iterdir()) if matches(folder.name, patterns)]
    changes = {folder: files for folder in folders if (files := changed_files(folder))}
    if not execute:
        print(f"{len(changes)} of {len(folders)} repositories differ. Pass --execute to upload.")
        return

    for folder, files in changes.items():
        upload_folder(
            repo_id=f"{ORGANIZATION}/{folder.name}",
            folder_path=folder,
            allow_patterns=files,
            commit_message="Update the model card",
        )
    print(f"{len(changes)} of {len(folders)} repositories updated.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=["*"], help="checkpoint names or globs (default: all rendered)")
    parser.add_argument("--execute", action="store_true", help="upload (default: only print the diff)")
    args = parser.parse_args()
    disable_progress_bars()
    publish(args.names, args.execute)


if __name__ == "__main__":
    main()
