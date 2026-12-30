import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from huggingface_hub import ModelCard

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import publish
from render_cards import CHECKPOINTS, HOSTED, card_context, render
from sync_collections import sync

ONE_PER_TASK = {CHECKPOINTS[name][0]: name for name in HOSTED}


@pytest.mark.parametrize("name", ONE_PER_TASK.values(), ids=ONE_PER_TASK)
def test_card_renders(name: str, tmp_path: Path) -> None:
    assert render([name], tmp_path / "cards") == [name]

    card = ModelCard.load(tmp_path / "cards" / name / "README.md")
    assert card.data.library_name == "torch-pointcloud"
    assert f"# Model card for {name}" in card.text
    for code in re.findall(r"```python\n(.*?)```", card.text, re.S):
        compile(code, name, "exec")


@pytest.mark.parametrize("name", HOSTED)
def test_checkpoint_has_its_data_and_citation(name: str) -> None:
    context = card_context(name)

    assert context["task_name"] == "registration" or context["sample"]
    assert len(context["citations"]) >= 2


def test_publish_uploads_only_with_execute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    upload = Mock()
    monkeypatch.setattr(publish, "upload_folder", upload)
    monkeypatch.setattr(publish, "served_text", lambda repository, filename: "same")
    for filename, text in (("README.md", "new"), ("config.json", "same")):
        (tmp_path / "pointnet").mkdir(exist_ok=True)
        (tmp_path / "pointnet" / filename).write_text(text)

    publish.publish(["*"], execute=False, out=tmp_path)
    upload.assert_not_called()

    publish.publish(["*"], execute=True, out=tmp_path)
    upload.assert_called_once()
    assert upload.call_args.kwargs["allow_patterns"] == ["README.md"]


def test_sync_removes_only_matching_unregistered_checkpoints() -> None:
    names = ["pointmlp-old.modelnet40.xu-ma", "votenet-old.scannet.fair", "sonata-base.pretrain.fair"]
    items = [SimpleNamespace(item_id=f"torch-pointcloud/{name}", item_object_id=name, note="") for name in names]
    api = Mock()
    api.list_collections.return_value = [
        SimpleNamespace(title="PointMLP", slug="pointmlp"),
        SimpleNamespace(title="OpenPoints", slug="openpoints"),
    ]
    api.get_collection.return_value = SimpleNamespace(items=items)

    sync(api, ["pointmlp-old.*", "sonata-*"], execute=False)
    api.delete_collection_item.assert_not_called()

    sync(api, ["pointmlp-old.*", "sonata-*"], execute=True)
    api.delete_collection_item.assert_called_once_with("pointmlp", "pointmlp-old.modelnet40.xu-ma")
    assert {call.args[0] for call in api.get_collection.call_args_list} == {"pointmlp"}
    api.add_collection_item.assert_not_called()
    api.create_collection.assert_not_called()
