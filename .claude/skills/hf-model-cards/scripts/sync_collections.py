"""Print how the collections of the Hub differ from the registry, and update them with `--execute`."""

import argparse
from collections import defaultdict
from typing import Dict, Sequence

from huggingface_hub import HfApi
from render_cards import CHECKPOINTS, DATA, HOSTED, ORGANIZATION, format_metrics, matches


def registered_collections() -> Dict[str, Dict[str, str]]:
    """The note of every checkpoint, by collection title: one collection per task and architecture."""
    collections: Dict[str, Dict[str, str]] = defaultdict(dict)
    for name in HOSTED:
        task, entry, weights = CHECKPOINTS[name]
        architecture = DATA["architectures"][entry["fn"].__module__.rsplit(".", 1)[-1]]
        dataset = DATA["datasets"][weights["dataset"]]
        note = " - ".join(filter(None, [dataset["title"], format_metrics(weights)]))
        collections[DATA["tasks"][task]["collection"]][name] = note
        collections[architecture.get("collection", architecture["title"])][name] = note
        if weights["author"] in DATA["author_collections"]:
            collections[DATA["author_collections"][weights["author"]]][name] = note
    return collections


def sync(api: HfApi, patterns: Sequence[str], execute: bool) -> None:
    """Only touch the collections of the registry, and in them only the matching checkpoints."""
    slugs = {collection.title: collection.slug for collection in api.list_collections(owner=ORGANIZATION)}
    for title, checkpoints in registered_collections().items():
        notes = {name: note for name, note in checkpoints.items() if matches(name, patterns)}
        listed = api.get_collection(slugs[title]).items if title in slugs else []
        items = {item.item_id.split("/")[1]: item for item in listed if item.item_id.startswith(f"{ORGANIZATION}/")}

        added = [name for name in notes if name not in items]
        updated = [name for name in notes if name in items and items[name].note != notes[name]]
        removed = [n for n in items if n not in checkpoints and n not in DATA["kept"] and matches(n, patterns)]
        for action, names in (("add", added), ("update", updated), ("remove", removed)):
            for name in names:
                print(f"{title}: {action} {name}  {notes.get(name, '')}")
        if not execute or not (added or updated or removed):
            continue

        slug = slugs.get(title) or api.create_collection(title, namespace=ORGANIZATION).slug
        for name in added:
            api.add_collection_item(slug, f"{ORGANIZATION}/{name}", item_type="model", note=notes[name])
        for name in updated:
            api.update_collection_item(slug, items[name].item_object_id, note=notes[name])
        for name in removed:
            api.delete_collection_item(slug, items[name].item_object_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=["*"], help="checkpoint names or globs (default: all)")
    parser.add_argument("--execute", action="store_true", help="update the Hub (default: only print the changes)")
    args = parser.parse_args()
    sync(HfApi(), args.names, args.execute)


if __name__ == "__main__":
    main()
