from pathlib import Path
from types import SimpleNamespace
from typing import Tuple
from unittest.mock import Mock

import pytest
from hub_common import (
    card_path,
    config_path,
    hosted_here,
    hub_parts,
    hub_url,
    kept_checkpoints,
    kept_config_path,
    kept_repositories,
    registered_checkpoints,
    repo_dir,
    repo_id,
    weights_path,
)

from torch_pointcloud.models import WeightsDict


def test_registered_checkpoints_keep_the_hosted_names(dummy_checkpoint: str, kept_checkpoint: Tuple[str, str]) -> None:
    checkpoints = registered_checkpoints("dummy-*")

    assert list(checkpoints) == [dummy_checkpoint]
    task, entry = checkpoints[dummy_checkpoint]
    assert task == "classification"
    assert entry["weights"]["dataset"] == "dummyset"
    assert registered_checkpoints("no-such-*") == {}


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        pytest.param("hf://torch-pointcloud/x/resolve/main/model.safetensors", True, id="organisation"),
        pytest.param("hf://tester/x/resolve/main/model.safetensors", False, id="authors"),
        pytest.param(
            ("hf://torch-pointcloud/x/resolve/main/a", "hf://torch-pointcloud/x/resolve/main/b"),
            False,
            id="several-files",
        ),
    ],
)
def test_hosted_here(url: object, expected: bool) -> None:
    assert hosted_here(WeightsDict(url=url)) is expected  # type: ignore[typeddict-item]


def test_hub_parts_split_the_pinned_url(dummy_checkpoint: str) -> None:
    _, entry = registered_checkpoints(dummy_checkpoint)[dummy_checkpoint]

    assert hub_parts(entry["weights"]) == {
        "namespace": "torch-pointcloud",
        "repo": dummy_checkpoint,
        "revision": "0" * 40,
        "file": "model.safetensors",
    }


def test_hub_url_refuses_several_files() -> None:
    with pytest.raises(SystemExit, match="Not a single Hub file"):
        hub_url(WeightsDict(url=("hf://a/b/resolve/c/d", "hf://a/b/resolve/c/e")))


def test_paths_mirror_the_repository_layout(dummy_checkpoint: str, models_dir: Path, tmp_path: Path) -> None:
    _, entry = registered_checkpoints(dummy_checkpoint)[dummy_checkpoint]
    weights = entry["weights"]

    assert repo_id(dummy_checkpoint) == f"torch-pointcloud/{dummy_checkpoint}"
    assert repo_dir(weights) == models_dir / dummy_checkpoint
    assert card_path(weights) == models_dir / dummy_checkpoint / "README.md"
    assert config_path(weights) == models_dir / dummy_checkpoint / "config.json"
    assert weights_path(weights) == models_dir / dummy_checkpoint / ("0" * 40) / "model.safetensors"
    assert card_path(weights, tmp_path / "out") == tmp_path / "out" / dummy_checkpoint / "README.md"
    assert kept_config_path("former.name", tmp_path / "out") == tmp_path / "out" / "former.name" / "config.json"


def test_kept_repositories_include_moved_checkpoints_and_their_former_names(kept_checkpoint: Tuple[str, str]) -> None:
    name, former = kept_checkpoint

    assert {name, former} <= kept_repositories()


def test_kept_checkpoints_resolve_former_names_through_the_hub(
    kept_checkpoint: Tuple[str, str], fake_api: Mock
) -> None:
    name, former = kept_checkpoint
    fake_api.list_models.return_value = [SimpleNamespace(id=f"torch-pointcloud/{former}")]

    kept = kept_checkpoints(fake_api, "dummy-*")

    assert list(kept) == [former]
    task, registered, entry = kept[former]
    assert (task, registered) == ("classification", name)
    assert entry["weights"]["metrics"] == {"OA": 80.0}
    fake_api.list_models.assert_called_once_with(author="torch-pointcloud", limit=None)


def test_kept_checkpoints_skip_the_hub_when_nothing_matches(fake_api: Mock) -> None:
    assert kept_checkpoints(fake_api, "no-such-*") == {}
    fake_api.list_models.assert_not_called()
