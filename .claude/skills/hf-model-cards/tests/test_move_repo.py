from pathlib import Path
from unittest.mock import Mock

import move_repo
import pytest
from huggingface_hub.errors import RepositoryNotFoundError
from move_repo import move, on_hub, registry_sources, url_prefix


def test_registry_sources_find_the_modules_naming_the_repository(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(move_repo, "REPO_ROOT", tmp_path)
    models = tmp_path / "src" / "torch_pointcloud" / "models"
    models.mkdir(parents=True)
    (models / "a.py").write_text(f'url="{url_prefix("old")}abc/model.safetensors"\n')
    (models / "b.py").write_text(f'url="{url_prefix("other")}abc/model.safetensors"\n')

    assert registry_sources(url_prefix("old")) == [models / "a.py"]


def test_on_hub(fake_api: Mock) -> None:
    assert on_hub(fake_api, "torch-pointcloud/x") is True

    fake_api.repo_info.side_effect = RepositoryNotFoundError("missing", response=Mock())
    assert on_hub(fake_api, "torch-pointcloud/x") is False


@pytest.mark.parametrize(
    ("hub", "moved"), [pytest.param(True, True, id="on-hub"), pytest.param(False, False, id="local-only")]
)
def test_move_renames_everywhere(fake_api: Mock, models_dir: Path, tmp_path: Path, hub: bool, moved: bool) -> None:
    source = tmp_path / "a.py"
    source.write_text(f'url="{url_prefix("old")}abc/model.safetensors"\n')
    (models_dir / "old").mkdir()

    move(fake_api, "old", "new", [source], hub=hub)

    assert fake_api.move_repo.called is moved
    if moved:
        fake_api.move_repo.assert_called_once_with("torch-pointcloud/old", "torch-pointcloud/new", repo_type="model")
    assert (models_dir / "new").is_dir() and not (models_dir / "old").exists()
    assert source.read_text() == f'url="{url_prefix("new")}abc/model.safetensors"\n'
