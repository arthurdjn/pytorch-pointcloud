import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple
from unittest.mock import Mock

import audit_hub
import pytest
from audit_hub import (
    blob_id,
    check_cache,
    check_cards,
    check_kept_configs,
    check_repositories,
    check_revisions,
    file_sha256,
    section,
    text_diff,
    unregistered_cache_dirs,
)
from hub_common import card_path, config_path, kept_config_path, registered_checkpoints, weights_path


def sibling(rfilename: str, blob: str = "", sha256: Optional[str] = None) -> Any:
    return SimpleNamespace(rfilename=rfilename, blob_id=blob, lfs=SimpleNamespace(sha256=sha256) if sha256 else None)


def model_info(pinned: List[Any], head: List[Any]) -> Any:
    """A `model_info` double serving one file list at the pinned revision and another at the head."""

    def info(repo: str, revision: Optional[str] = None, files_metadata: bool = False) -> Any:
        return SimpleNamespace(siblings=head if revision is None else pinned)

    return info


def test_blob_id_is_the_git_hash() -> None:
    assert blob_id(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_file_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"abc")

    assert file_sha256(path) == hashlib.sha256(b"abc").hexdigest()


def test_section_prints_the_outcome_and_counts(capsys: pytest.CaptureFixture[str]) -> None:
    assert section("cache", []) == 0
    assert section("cards", ["a: differs", "b: differs"]) == 2
    assert capsys.readouterr().out == "OK  cache\nDIFF cards (2)\n    a: differs\n    b: differs\n"


def test_text_diff_counts_changed_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_hub, "hub_file", lambda name, filename: "a\nb\nc\n")

    assert text_diff("x", "README.md", "a\nB\nc\nd\n", verbose=False) == ["x: README.md, 3 changed lines"]
    verbose = text_diff("x", "README.md", "a\nB\nc\nd\n", verbose=True)
    assert verbose[0] == "x: README.md, 3 changed lines"
    assert "    -b" in verbose and "    +B" in verbose and "    +d" in verbose


def test_check_cache_names_every_missing_file(dummy_checkpoint: str, models_dir: Path) -> None:
    checkpoints = registered_checkpoints(dummy_checkpoint)
    weights = checkpoints[dummy_checkpoint][1]["weights"]

    problems = check_cache(checkpoints)
    assert [problem.split(" at ")[0] for problem in problems] == [
        f"{dummy_checkpoint}: no cached weights",
        f"{dummy_checkpoint}: no rendered card",
        f"{dummy_checkpoint}: no rendered config",
    ]

    for path in (weights_path(weights), card_path(weights), config_path(weights)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    assert check_cache(checkpoints) == []


def test_unregistered_cache_dirs(dummy_checkpoint: str, models_dir: Path) -> None:
    (models_dir / dummy_checkpoint).mkdir()
    (models_dir / "stale-name").mkdir()
    (models_dir / "a-file").write_bytes(b"")

    assert unregistered_cache_dirs(registered_checkpoints("dummy-*")) == ["stale-name"]


def test_check_repositories() -> None:
    hub = {
        "a": SimpleNamespace(private=False),
        "p": SimpleNamespace(private=True),
        "kept": SimpleNamespace(private=False),
    }
    checkpoints: Any = {"a": None, "b": None}

    assert check_repositories(hub, checkpoints, checkpoints, ["kept"]) == [
        "not on the Hub: b",
        "on the Hub but not registered: p",
        "private: p",
    ]


@pytest.mark.parametrize(
    ("pinned", "head", "expected"),
    [
        pytest.param(
            [sibling("model.safetensors", sha256="s1"), sibling("config.json")],
            [sibling("model.safetensors", sha256="s1"), sibling("config.json")],
            [],
            id="in-sync",
        ),
        pytest.param(
            [sibling("model.safetensors", sha256="s1"), sibling("config.json")],
            [sibling("model.safetensors", sha256="s2")],
            ["head weights differ from the pinned revision 0000000000 (re-pin)"],
            id="new-weights-at-head",
        ),
        pytest.param(
            [sibling("model.safetensors", sha256="s1")],
            [sibling("model.safetensors", sha256="s1")],
            [],
            id="no-config-at-pin",
        ),
        pytest.param(
            [sibling("config.json")],
            [sibling("model.safetensors", sha256="s1")],
            [f"no model.safetensors at pinned revision {'0' * 40}"],
            id="weights-missing-at-pin",
        ),
    ],
)
def test_check_revisions(
    dummy_checkpoint: str, fake_api: Mock, pinned: List[Any], head: List[Any], expected: List[str]
) -> None:
    fake_api.model_info.side_effect = model_info(pinned, head)
    checkpoints = registered_checkpoints(dummy_checkpoint)

    problems = check_revisions(fake_api, {dummy_checkpoint: None}, checkpoints, sha256=False)

    assert problems == [f"{dummy_checkpoint}: {line}" for line in expected]
    assert check_revisions(fake_api, {}, checkpoints, sha256=False) == []


def test_check_revisions_hashes_the_cached_file(dummy_checkpoint: str, models_dir: Path, fake_api: Mock) -> None:
    checkpoints = registered_checkpoints(dummy_checkpoint)
    cached = weights_path(checkpoints[dummy_checkpoint][1]["weights"])
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"weights")
    files = [sibling("model.safetensors", sha256=hashlib.sha256(b"weights").hexdigest()), sibling("config.json")]
    fake_api.model_info.side_effect = model_info(files, files)

    assert check_revisions(fake_api, {dummy_checkpoint: None}, checkpoints, sha256=True) == []

    cached.write_bytes(b"other weights")
    assert check_revisions(fake_api, {dummy_checkpoint: None}, checkpoints, sha256=True) == [
        f"{dummy_checkpoint}: cached file differs from the Hub file at the pinned revision"
    ]


def test_check_cards_compares_blob_ids(
    dummy_checkpoint: str, fake_api: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoints = registered_checkpoints(dummy_checkpoint)
    weights = checkpoints[dummy_checkpoint][1]["weights"]
    card, config = card_path(weights, tmp_path), config_path(weights, tmp_path)
    card.parent.mkdir(parents=True)
    card.write_text("# card\n")
    config.write_text('{"name": "new"}\n')
    served = [
        sibling("README.md", blob=blob_id(b"# card\n")),
        sibling("config.json", blob=blob_id(b'{"name": "old"}\n')),
    ]
    fake_api.model_info.side_effect = model_info(served, served)
    monkeypatch.setattr(audit_hub, "hub_file", lambda name, filename: '{"name": "old"}\n')

    problems = check_cards(fake_api, {dummy_checkpoint: None}, checkpoints, tmp_path, verbose=False)

    assert problems == [f"{dummy_checkpoint}: config.json, 2 changed lines"]


def test_check_cards_reports_missing_files(dummy_checkpoint: str, fake_api: Mock, tmp_path: Path) -> None:
    checkpoints = registered_checkpoints(dummy_checkpoint)
    card = card_path(checkpoints[dummy_checkpoint][1]["weights"], tmp_path)
    card.parent.mkdir(parents=True)
    card.write_text("# card\n")
    fake_api.model_info.side_effect = model_info([], [])

    assert check_cards(fake_api, {dummy_checkpoint: None}, checkpoints, tmp_path, verbose=False) == [
        f"{dummy_checkpoint}: no README.md on the Hub",
        f"{dummy_checkpoint}: config.json not rendered in {tmp_path}",
    ]


def test_check_kept_configs(kept_checkpoint: Tuple[str, str], models_dir: Path, fake_api: Mock, tmp_path: Path) -> None:
    name, former = kept_checkpoint
    kept: Any = {former: ("classification", name, None)}
    fake_api.model_info.side_effect = model_info([], [])

    assert check_kept_configs(fake_api, kept, None, verbose=False) == [
        f"{former}: no rendered config at {kept_config_path(former)}",
        f"{former}: no config.json on the Hub",
    ]

    kept_config_path(former).parent.mkdir(parents=True)
    kept_config_path(former).write_text("{}\n")
    rendered = kept_config_path(former, tmp_path)
    rendered.parent.mkdir(parents=True)
    rendered.write_text("{}\n")
    fake_api.model_info.side_effect = model_info([], [sibling("config.json", blob=blob_id(b"{}\n"))])
    assert check_kept_configs(fake_api, kept, tmp_path, verbose=False) == []
