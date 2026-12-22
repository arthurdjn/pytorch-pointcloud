from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import build_hub_collections
import hub_common
import pytest
from build_hub_collections import apply, collections, describe, note, plan
from hub_common import registered_checkpoints


def item(item_id: str, note: str, object_id: str) -> Any:
    return SimpleNamespace(item_id=item_id, note=note, item_object_id=object_id)


def test_note_joins_dataset_and_metrics(card_tables: None) -> None:
    assert (
        note("classification", {"dataset": "dummyset", "metrics": {"OA": 90.5, "mAcc": 88.0}})
        == "DummySet - OA 90.5, mAcc 88"
    )
    assert note("pretraining", {}) == "Self-supervised pretraining"


def test_collections_group_by_task_architecture_and_author(
    dummy_checkpoint: str, card_tables: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, entry = registered_checkpoints(dummy_checkpoint)[dummy_checkpoint]
    monkeypatch.setattr(hub_common, "_REGISTERED_MODELS", {task: {dummy_checkpoint: entry}})
    monkeypatch.setitem(build_hub_collections.AUTHOR_COLLECTIONS, "tester", "Testers")

    expected_item = (f"torch-pointcloud/{dummy_checkpoint}", "DummySet - OA 90.5, mAcc 88")
    assert collections() == [
        ("Point cloud classification", [expected_item]),
        ("Dummy", [expected_item]),
        ("Testers", [expected_item]),
    ]


def test_plan_separates_additions_stale_notes_and_extras() -> None:
    collection: Any = SimpleNamespace(
        items=[item("torch-pointcloud/a", "old", "1"), item("torch-pointcloud/gone", "", "2")]
    )
    items = [("torch-pointcloud/a", "new"), ("torch-pointcloud/b", "fresh")]

    assert plan(collection, items) == {
        "add": [("torch-pointcloud/b", "fresh")],
        "note": [("torch-pointcloud/a", "new")],
        "extra": [("torch-pointcloud/gone", "")],
    }
    assert plan(None, items) == {"add": items, "note": [], "extra": []}


def test_describe_summarizes_the_changes() -> None:
    changes = {"add": [("x", "")], "note": [], "extra": [("y", ""), ("z", "")]}

    line = describe("Point cloud segmentation", [("x", "")], None, changes)

    assert line.startswith("Point cloud segmentation ")
    assert "1 items  (missing)  -> 1 add, 2 extra" in line
    existing: Any = SimpleNamespace(items=[])
    assert describe("Point cloud segmentation", [], existing, {"add": [], "note": [], "extra": []}).endswith("0 items")


def test_apply_creates_a_missing_collection_and_adds_its_items(fake_api: Mock) -> None:
    fake_api.create_collection.return_value = SimpleNamespace(slug="torch-pointcloud/t", items=[])
    changes = {"add": [("torch-pointcloud/b", "fresh")], "note": [], "extra": []}

    apply(fake_api, "Title", 3, None, changes, prune=False, private=True)

    fake_api.create_collection.assert_called_once_with(
        "Title", namespace="torch-pointcloud", private=True, exists_ok=True
    )
    fake_api.update_collection_metadata.assert_called_once_with("torch-pointcloud/t", position=3)
    fake_api.add_collection_item.assert_called_once_with(
        "torch-pointcloud/t", "torch-pointcloud/b", item_type="model", note="fresh"
    )


@pytest.mark.parametrize(
    ("prune", "deleted"),
    [pytest.param(True, True, id="prune"), pytest.param(False, False, id="keep-extras")],
)
def test_apply_refreshes_notes_and_prunes_on_request(fake_api: Mock, prune: bool, deleted: bool) -> None:
    collection: Any = SimpleNamespace(
        slug="torch-pointcloud/t",
        items=[item("torch-pointcloud/a", "old", "1"), item("torch-pointcloud/gone", "", "2")],
    )
    changes = {"add": [], "note": [("torch-pointcloud/a", "new")], "extra": [("torch-pointcloud/gone", "")]}

    apply(fake_api, "Title", 0, collection, changes, prune=prune, private=False)

    fake_api.create_collection.assert_not_called()
    fake_api.update_collection_item.assert_called_once_with("torch-pointcloud/t", "1", note="new")
    assert fake_api.delete_collection_item.called is deleted
    if deleted:
        fake_api.delete_collection_item.assert_called_once_with("torch-pointcloud/t", "2")
