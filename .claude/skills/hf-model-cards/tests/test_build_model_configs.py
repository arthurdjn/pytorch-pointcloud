import json
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple
from unittest.mock import Mock

import build_model_configs
import pytest
from build_model_configs import build, render
from hub_common import registered_checkpoints


def test_render_is_the_registry_entry_as_data(dummy_checkpoint: str) -> None:
    task, entry = registered_checkpoints(dummy_checkpoint)[dummy_checkpoint]

    text = render(dummy_checkpoint, task, entry)
    config = json.loads(text)

    assert text.endswith("}\n")
    assert config == {
        "library_name": "torch-pointcloud",
        "name": dummy_checkpoint,
        "task": "classification",
        "hparams": {"in_channels": 3, "num_classes": 4},
        "input_keys": ["x", "pos", "batch"],
        "dataset": "dummyset",
        "metrics": {"OA": 90.5, "mAcc": 88.0},
        "classes": ["a", "b", "c", "d"],
        "author": "tester",
        "license": "MIT",
    }


def test_build_writes_hosted_and_kept_configs(
    dummy_checkpoint: str,
    kept_checkpoint: Tuple[str, str],
    models_dir: Path,
    fake_api: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    name, former = kept_checkpoint
    fake_api.list_models.return_value = [SimpleNamespace(id=f"torch-pointcloud/{former}")]
    monkeypatch.setattr(build_model_configs, "HfApi", lambda: fake_api)
    out = tmp_path / "out"

    build(out, "dummy-*")

    hosted = json.loads((out / dummy_checkpoint / "config.json").read_text())
    kept = json.loads((out / former / "config.json").read_text())
    assert hosted["name"] == dummy_checkpoint
    assert kept["name"] == name
    assert not (out / name).exists()
    assert capsys.readouterr().out == f"Wrote 1 configs and 1 kept configs to {out.as_posix()}\n"


def test_build_defaults_to_the_models_cache(
    dummy_checkpoint: str, models_dir: Path, fake_api: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_model_configs, "HfApi", lambda: fake_api)

    build(None, dummy_checkpoint)

    assert (models_dir / dummy_checkpoint / "config.json").is_file()
