from pathlib import Path
from types import SimpleNamespace
from typing import Any, Tuple
from unittest.mock import Mock

import pytest
from hub_common import card_path, config_path, kept_config_path, registered_checkpoints, weights_path
from upload_model_hub import build_plan, print_plan, repin_hint, upload


def render_everything(name: str, models_dir: Path) -> None:
    weights = registered_checkpoints(name)[name][1]["weights"]
    for path in (card_path(weights), config_path(weights), weights_path(weights)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 1000)


def test_build_plan_waits_for_every_file(dummy_checkpoint: str, models_dir: Path) -> None:
    checkpoints = registered_checkpoints(dummy_checkpoint)
    weights = checkpoints[dummy_checkpoint][1]["weights"]

    assert build_plan(checkpoints, {}, True, True, True, None) == ([], [dummy_checkpoint])

    render_everything(dummy_checkpoint, models_dir)
    plan, missing = build_plan(checkpoints, {}, True, True, True, None)
    assert missing == []
    assert plan == [
        (
            dummy_checkpoint,
            [
                ("README.md", card_path(weights)),
                ("config.json", config_path(weights)),
                ("model.safetensors", weights_path(weights)),
            ],
        )
    ]
    assert build_plan(checkpoints, {}, True, False, False, None)[0] == [
        (dummy_checkpoint, [("README.md", card_path(weights))])
    ]


def test_build_plan_takes_a_replacement_weight_file(dummy_checkpoint: str, models_dir: Path, tmp_path: Path) -> None:
    checkpoints = registered_checkpoints(dummy_checkpoint)
    new_file = tmp_path / "new.safetensors"
    new_file.write_bytes(b"new")

    plan, missing = build_plan(checkpoints, {}, False, False, True, new_file)

    assert (plan, missing) == ([(dummy_checkpoint, [("model.safetensors", new_file)])], [])


def test_build_plan_gives_kept_repositories_their_config_only(
    kept_checkpoint: Tuple[str, str], models_dir: Path
) -> None:
    name, former = kept_checkpoint
    kept: Any = {former: ("classification", name, registered_checkpoints("*")[list(registered_checkpoints("*"))[0]][1])}

    assert build_plan({}, kept, True, True, True, None) == ([], [former])

    kept_config_path(former).parent.mkdir(parents=True)
    kept_config_path(former).write_text("{}\n")
    assert build_plan({}, kept, True, True, True, None) == ([(former, [("config.json", kept_config_path(former))])], [])


def test_print_plan(dummy_checkpoint: str, models_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    checkpoints = registered_checkpoints(dummy_checkpoint)
    render_everything(dummy_checkpoint, models_dir)
    plan, _ = build_plan(checkpoints, {}, True, True, True, None)

    print_plan(plan, checkpoints, {})

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"torch-pointcloud/{dummy_checkpoint}")
    assert lines[0].endswith("0 MB  MIT")
    assert lines[1] == "1 repositories, 0.0 GB"


def test_upload_commits_the_files(fake_api: Mock, tmp_path: Path) -> None:
    fake_api.create_commit.return_value = SimpleNamespace(oid="b" * 40)
    card = tmp_path / "README.md"
    card.write_text("# card\n")

    oid = upload(fake_api, "x", [("README.md", card)], private=False, create=True)

    assert oid == "b" * 40
    fake_api.create_repo.assert_called_once_with("torch-pointcloud/x", repo_type="model", private=False, exist_ok=True)
    (repo, operations), kwargs = fake_api.create_commit.call_args
    assert repo == "torch-pointcloud/x"
    assert [operation.path_in_repo for operation in operations] == ["README.md"]
    assert kwargs == {"repo_type": "model", "commit_message": "Update README.md for x"}


def test_upload_leaves_a_kept_repository_as_it_is(fake_api: Mock, tmp_path: Path) -> None:
    fake_api.create_commit.return_value = SimpleNamespace(oid="b" * 40)
    config = tmp_path / "config.json"
    config.write_text("{}\n")

    upload(fake_api, "old-name", [("config.json", config)], private=False, create=False)

    fake_api.create_repo.assert_not_called()
    assert fake_api.create_commit.call_args.kwargs["commit_message"] == "Update config.json for old-name"


def test_upload_refuses_a_public_repository_when_private_is_asked(fake_api: Mock, tmp_path: Path) -> None:
    fake_api.repo_info.return_value = SimpleNamespace(private=False)

    with pytest.raises(SystemExit, match="exists and is public"):
        upload(fake_api, "x", [("README.md", tmp_path)], private=True, create=True)
    fake_api.create_commit.assert_not_called()


def test_repin_hint_names_the_command(tmp_path: Path) -> None:
    hint = repin_hint("x", "b" * 40, tmp_path / "new.safetensors")

    assert hint.endswith(f"--only x --revision {'b' * 40} --file {(tmp_path / 'new.safetensors').as_posix()} --execute")
    assert repin_hint("x", "b" * 40, None).endswith(f"--only x --revision {'b' * 40} --execute")
