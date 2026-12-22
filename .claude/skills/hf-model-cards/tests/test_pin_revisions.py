import importlib.util
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import pytest
from hub_common import registered_checkpoints
from pin_revisions import pin, place_weights, rewrite_url

from torch_pointcloud.models._registry import cache_path


def registry_module(tmp_path: Path, url: str) -> Tuple[Path, Callable[..., Any]]:
    """Write a module registering `url` and return it with a function whose source file is that module."""
    source = tmp_path / "dummy_models.py"
    source.write_text(f'URL = "{url}"\n\n\ndef factory(**hparams):\n    return None\n')
    spec = importlib.util.spec_from_file_location("dummy_models", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return source, module.factory


def pinned_entry(name: str, fn: Callable[..., Any]) -> Dict[str, Any]:
    entry = dict(registered_checkpoints(name)[name][1])
    entry["fn"] = fn
    return entry


def test_rewrite_url_replaces_the_single_occurrence(tmp_path: Path) -> None:
    source, _ = registry_module(tmp_path, "hf://org/x/resolve/old/model.safetensors")

    rewrite_url(source, "hf://org/x/resolve/old/model.safetensors", "hf://org/x/resolve/new/model.safetensors")

    assert source.read_text().startswith('URL = "hf://org/x/resolve/new/model.safetensors"')
    with pytest.raises(SystemExit, match="found 0"):
        rewrite_url(source, "hf://org/x/resolve/old/model.safetensors", "hf://org/x/resolve/new/model.safetensors")


def test_place_weights_moves_the_cached_file_and_drops_the_empty_revision(tmp_path: Path) -> None:
    old, new = tmp_path / "old" / "model.safetensors", tmp_path / "new" / "model.safetensors"
    old.parent.mkdir()
    old.write_bytes(b"w")

    place_weights(old, new, None)

    assert new.read_bytes() == b"w"
    assert not old.parent.exists()


def test_place_weights_copies_a_given_file(tmp_path: Path) -> None:
    old, new, file = tmp_path / "old" / "model.safetensors", tmp_path / "new" / "model.safetensors", tmp_path / "f"
    old.parent.mkdir()
    old.write_bytes(b"old")
    file.write_bytes(b"new")

    place_weights(old, new, file)

    assert new.read_bytes() == b"new"
    assert old.read_bytes() == b"old"


def test_pin_dry_run_changes_nothing(
    dummy_checkpoint: str, models_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old_url = registered_checkpoints(dummy_checkpoint)[dummy_checkpoint][1]["weights"]["url"]
    source, factory = registry_module(tmp_path, old_url)
    before = source.read_text()

    pin(dummy_checkpoint, pinned_entry(dummy_checkpoint, factory), "a" * 40, None, execute=False)

    out = capsys.readouterr().out
    assert out.startswith(f"{dummy_checkpoint}: 0000000000 -> aaaaaaaaaa\n  {source}: rewrite url\n")
    assert "no cached file to move" in out
    assert source.read_text() == before


def test_pin_rewrites_the_url_moves_the_weights_and_repoints_the_link(
    dummy_checkpoint: str, models_dir: Path, tmp_path: Path
) -> None:
    old_url = registered_checkpoints(dummy_checkpoint)[dummy_checkpoint][1]["weights"]["url"]
    new_url = old_url.replace("0" * 40, "a" * 40)
    source, factory = registry_module(tmp_path, old_url)
    old_path, new_path = cache_path(old_url), cache_path(new_url)
    old_path.parent.mkdir(parents=True)
    old_path.write_bytes(b"w")
    link = models_dir / dummy_checkpoint / "model.safetensors"
    link.symlink_to(old_path.relative_to(link.parent))

    pin(dummy_checkpoint, pinned_entry(dummy_checkpoint, factory), "a" * 40, None, execute=True)

    assert new_url in source.read_text() and old_url not in source.read_text()
    assert new_path.read_bytes() == b"w"
    assert not old_path.parent.exists()
    assert link.resolve() == new_path.resolve()
