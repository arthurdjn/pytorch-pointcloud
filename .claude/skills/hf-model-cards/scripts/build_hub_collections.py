"""Create or sync the Hugging Face collections grouping the published checkpoints.

One collection per task (pinned first), one per architecture and one per weight source of `AUTHOR_COLLECTIONS`, all
derived from the registry, so a registry change only needs a re-run. Items carry the dataset and metrics as their
note. The dry run fetches the collections and prints what would change (missing items, stale notes and, with
`--prune`, items no longer registered). Collections whose title the registry does not produce are never touched: the
`OpenPoints` one is hand-made.

Usage:
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/build_hub_collections.py                    # dry run
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/build_hub_collections.py --execute
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/build_hub_collections.py --prune --execute
"""

import argparse
from typing import Any, Dict, List, Optional, Tuple

from build_model_cards import ARCHITECTURES, DATASETS, TASK_TITLES
from hub_common import HF_NAMESPACE, check_repo_root, kept_repositories, registered_checkpoints, repo_id
from huggingface_hub import HfApi
from huggingface_hub.hf_api import Collection

from torch_pointcloud.models._registry import Task

Items = List[Tuple[str, str]]
"""The items of one collection: `(repository id, note)` pairs."""
Changes = Dict[str, Items]
"""What separates a collection from the registry, keyed `add`, `note` (stale note) and `extra`."""

COLLECTION_TITLES: Dict[str, str] = {
    "pretraining": "Self-supervised pretraining",
    "semantic-segmentation": "Point cloud segmentation",
    "part-segmentation": "Point cloud segmentation",
    "instance-segmentation": "Point cloud instance segmentation",
    "open-vocabulary-segmentation": "Point cloud segmentation",
    "detection": "Point cloud object detection",
    "classification": "Point cloud classification",
    "registration": "Point cloud registration",
}
# Weight sources that get a collection of their own, keyed by `weights["author"]`.
AUTHOR_COLLECTIONS: Dict[str, str] = {"open3d": "Open3D-ML"}


def note(task: Task, weights: Dict[str, Any]) -> str:
    """The collection-item note of a checkpoint: its dataset and metrics."""
    dataset = weights.get("dataset")
    parts = [DATASETS[dataset]["title"]] if dataset else [TASK_TITLES["pretraining"]]
    metrics = weights.get("metrics")
    if metrics:
        parts.append(", ".join(f"{metric} {value:g}" for metric, value in metrics.items()))
    return " - ".join(parts)


def collections() -> List[Tuple[str, Items]]:
    """The `(title, items)` pairs the registry derives: the tasks first, then the architectures, then the sources."""
    by_task: Dict[str, Items] = {}
    by_family: Dict[str, Items] = {}
    by_author: Dict[str, Items] = {}
    for name, (task, entry) in registered_checkpoints().items():
        weights = entry["weights"]
        module = entry["fn"].__module__.rsplit(".", 1)[-1]
        item = (repo_id(name), note(task, weights))
        by_task.setdefault(COLLECTION_TITLES[task], []).append(item)
        family = ARCHITECTURES[module]
        by_family.setdefault(family.get("collection", family["title"]), []).append(item)
        if weights["author"] in AUTHOR_COLLECTIONS:
            by_author.setdefault(AUTHOR_COLLECTIONS[weights["author"]], []).append(item)

    tasks = [(title, by_task[title]) for title in dict.fromkeys(COLLECTION_TITLES.values()) if title in by_task]
    families = sorted(by_family.items(), key=lambda pair: pair[0].lower())
    return tasks + families + sorted(by_author.items(), key=lambda pair: pair[0].lower())


def existing_collections(api: HfApi) -> Dict[str, Collection]:
    """The organisation's collections, with their items, keyed by title."""
    found: Dict[str, Collection] = {}
    for summary in api.list_collections(owner=HF_NAMESPACE, limit=None):
        found[summary.title] = api.get_collection(summary.slug)
    return found


def plan(collection: Optional[Collection], items: Items) -> Changes:
    """What separates a collection from its registry-derived items; a kept repository is never an extra."""
    existing = {entry.item_id: entry for entry in collection.items} if collection else {}
    wanted = dict(items)
    changes: Changes = {"add": [], "note": [], "extra": []}
    for item, item_note in items:
        entry = existing.get(item)
        if entry is None:
            changes["add"].append((item, item_note))
        elif (entry.note or "") != item_note:
            changes["note"].append((item, item_note))

    kept = {repo_id(name) for name in kept_repositories()}
    changes["extra"] = [
        (item, entry.note or "") for item, entry in existing.items() if item not in wanted and item not in kept
    ]
    return changes


def describe(title: str, items: Items, collection: Optional[Collection], changes: Changes) -> str:
    """One line per collection: its size, whether it exists and what would change."""
    line = f"{title:32} {len(items):3} items"
    if collection is None:
        line += "  (missing)"
    if any(changes.values()):
        counts = ", ".join(f"{len(rows)} {kind}" for kind, rows in changes.items() if rows)
        line += f"  -> {counts}"
    return line


def apply(
    api: HfApi,
    title: str,
    position: int,
    collection: Optional[Collection],
    changes: Changes,
    prune: bool,
    private: bool,
) -> None:
    """Create the collection when missing, add the items, refresh stale notes and, with `prune`, drop the extras."""
    if collection is None:
        collection = api.create_collection(title, namespace=HF_NAMESPACE, private=private, exists_ok=True)
        api.update_collection_metadata(collection.slug, position=position)
    entries = {entry.item_id: entry for entry in collection.items}

    # `add_collection_item(exists_ok=True)` leaves an existing item's note untouched, so notes are synced explicitly.
    for item, item_note in changes["add"]:
        api.add_collection_item(collection.slug, item, item_type="model", note=item_note or None)
    for item, item_note in changes["note"]:
        api.update_collection_item(collection.slug, entries[item].item_object_id, note=item_note)
    if prune:
        for item, _ in changes["extra"]:
            api.delete_collection_item(collection.slug, entries[item].item_object_id)


def main() -> None:
    check_repo_root()
    parser = argparse.ArgumentParser(description="Create or sync the Hub collections from the registry.")
    parser.add_argument("--private", action="store_true", help="Create missing collections as private.")
    parser.add_argument("--prune", action="store_true", help="Also remove items that are no longer registered.")
    parser.add_argument("--execute", action="store_true", help="Apply (default: dry run).")
    args = parser.parse_args()

    api = HfApi()
    existing = existing_collections(api)
    pending = 0
    for position, (title, items) in enumerate(collections()):
        collection = existing.get(title)
        changes = plan(collection, items)
        print(describe(title, items, collection, changes))
        for kind, rows in changes.items():
            for item, item_note in rows:
                print(f"    {kind:5} {item}  {item_note}")
        pending += len(changes["add"]) + len(changes["note"]) + (len(changes["extra"]) if args.prune else 0)
        if args.execute:
            apply(api, title, position, collection, changes, args.prune, args.private)

    if not args.execute:
        print(f"Dry run: {pending} changes. Pass --execute to apply." if pending else "Collections are in sync.")


if __name__ == "__main__":
    main()
