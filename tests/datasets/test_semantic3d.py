# mypy: disable-error-code="arg-type,call-overload,attr-defined"
import shutil
from pathlib import Path
from typing import Any, Callable
from unittest.mock import Mock

import pytest
import torch

from torch_pointcloud.datasets import Semantic3D
from torch_pointcloud.datasets.semantic3d import (
    SEMANTIC3D_CLASSES,
    SEMANTIC3D_IGNORE_IDX,
    load_semantic3d_data,
)

# Must match generate.py's `--num-points` default.
NUM_POINTS_PER_SCENE = 1024
TRAIN_SCENE = "bildstein_station1_xyz_intensity_rgb"
TEST_SCENE = "MarketplaceFeldkirch_Station4_rgb_intensity-reduced"


def test_load_semantic3d_data_with_labels(datasets_dir: Path) -> None:
    """Loader returns positions, intensity, color, and segment for train scenes."""
    raw = datasets_dir / "Semantic3D" / "raw"
    data = load_semantic3d_data(raw / f"{TRAIN_SCENE}.txt", raw / f"{TRAIN_SCENE}.labels")

    assert isinstance(data["pos"], torch.Tensor)
    assert data["pos"].shape == (NUM_POINTS_PER_SCENE, 3)
    assert data["pos"].dtype == torch.float32

    assert isinstance(data["intensity"], torch.Tensor)
    assert data["intensity"].shape == (NUM_POINTS_PER_SCENE, 1)
    assert data["intensity"].dtype == torch.float32

    assert isinstance(data["color"], torch.Tensor)
    assert data["color"].shape == (NUM_POINTS_PER_SCENE, 3)
    assert data["color"].dtype == torch.uint8

    assert isinstance(data["segment"], torch.Tensor)
    assert data["segment"].shape == (NUM_POINTS_PER_SCENE,)
    assert data["segment"].dtype == torch.int64


def test_load_semantic3d_data_without_labels(datasets_dir: Path) -> None:
    """Loader skips `segment` when no `.labels` file is provided (held-out test scenes)."""
    raw = datasets_dir / "Semantic3D" / "raw"
    data = load_semantic3d_data(raw / f"{TEST_SCENE}.txt")

    assert "segment" not in data
    assert data["pos"].shape == (NUM_POINTS_PER_SCENE, 3)
    assert data["intensity"].shape == (NUM_POINTS_PER_SCENE, 1)
    assert data["color"].shape == (NUM_POINTS_PER_SCENE, 3)


def test_load_semantic3d_data_skips_missing_labels(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """If a `.labels` path is passed but doesn't exist, the loader still works."""
    datasets_dir = datasets_dir_factory("Semantic3D/raw/**/*")
    raw = datasets_dir / "Semantic3D" / "raw"
    data = load_semantic3d_data(raw / f"{TEST_SCENE}.txt", raw / f"{TEST_SCENE}.labels")
    assert "segment" not in data


def test_semantic3d_dataset_not_found() -> None:
    """Raises a clear error when the dataset directory is missing."""
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        _ = Semantic3D(root="not-found")


def test_semantic3d_dataset_invalid_split(datasets_dir_factory: Callable[..., Path]) -> None:
    """Unknown split values are rejected up-front."""
    datasets_dir = datasets_dir_factory("Semantic3D/raw/**/*")
    with pytest.raises(ValueError, match="Unknown split"):
        _ = Semantic3D(root=datasets_dir, split="bogus")


def test_semantic3d_dataset_train_scene(datasets_dir_factory: Callable[..., Path]) -> None:
    """Default `train` split exposes the fixture's train scene with labels."""
    datasets_dir = datasets_dir_factory("Semantic3D/raw/**/*")
    dataset = Semantic3D(root=datasets_dir, scenes=[TRAIN_SCENE])
    assert dataset.raw_files_exist()
    assert len(dataset) == 1

    sample = dataset[0]
    assert sample["pos"].shape == (NUM_POINTS_PER_SCENE, 3)
    assert sample["pos"].dtype == torch.float32
    assert sample["intensity"].shape == (NUM_POINTS_PER_SCENE, 1)
    assert sample["color"].shape == (NUM_POINTS_PER_SCENE, 3)
    assert sample["segment"].shape == (NUM_POINTS_PER_SCENE,)
    assert sample["name"] == TRAIN_SCENE


def test_semantic3d_dataset_test_scene_has_no_labels(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """Held-out test scenes lack `.labels`; loader should not fabricate a segment key."""
    datasets_dir = datasets_dir_factory("Semantic3D/raw/**/*")
    dataset = Semantic3D(root=datasets_dir, split="test", scenes=[TEST_SCENE])
    sample = dataset[0]
    assert "segment" not in sample
    assert sample["pos"].shape == (NUM_POINTS_PER_SCENE, 3)
    assert sample["name"] == TEST_SCENE


def test_semantic3d_dataset_custom_scenes_override_split(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """Passing `scenes=` lets users mix and match scenes for ad-hoc tasks."""
    datasets_dir = datasets_dir_factory("Semantic3D/raw/**/*")
    dataset = Semantic3D(root=datasets_dir, scenes=[TRAIN_SCENE, TEST_SCENE])
    assert dataset.scenes == (TRAIN_SCENE, TEST_SCENE)
    assert len(dataset) == 2


def test_semantic3d_dataset_segment_ids_in_class_set(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """Segment ids returned for train scenes stay within the documented 9-class range."""
    datasets_dir = datasets_dir_factory("Semantic3D/raw/**/*")
    dataset = Semantic3D(root=datasets_dir, scenes=[TRAIN_SCENE])
    sample = dataset[0]

    valid_ids = set(range(len(SEMANTIC3D_CLASSES)))
    unique = set(int(v) for v in sample["segment"].unique().tolist())
    assert unique.issubset(valid_ids)


def test_semantic3d_dataset_ignore_index_in_class_set() -> None:
    """`SEMANTIC3D_IGNORE_IDX` matches the documented `unlabelled` class."""
    assert SEMANTIC3D_CLASSES[SEMANTIC3D_IGNORE_IDX] == "unlabelled"


def test_semantic3d_dataset_transform_called(datasets_dir_factory: Callable[..., Path]) -> None:
    """Transform is invoked exactly once per `__getitem__`."""
    datasets_dir = datasets_dir_factory("Semantic3D/raw/**/*")

    transform = Mock(side_effect=lambda data: data)
    dataset = Semantic3D(root=datasets_dir, scenes=[TRAIN_SCENE], transform=transform)
    _ = list(dataset)
    assert transform.call_count == len(dataset)


def test_semantic3d_dataset_load_is_lazy(datasets_dir_factory: Callable[..., Path]) -> None:
    """Construction enumerates files but doesn't read scenes; reads happen in `__getitem__`."""
    datasets_dir = datasets_dir_factory("Semantic3D/raw/**/*")

    transform = Mock(side_effect=lambda data: data)
    dataset = Semantic3D(root=datasets_dir, scenes=[TRAIN_SCENE], transform=transform)
    assert transform.call_count == 0
    _ = dataset[0]
    assert transform.call_count == 1


def test_semantic3d_archive_url() -> None:
    """Training scenes sit under `training1/`, reduced-8 test scenes under `testing2/` with a `.txt.7z` suffix."""
    assert Semantic3D.archive_url(TRAIN_SCENE).endswith(f"/point-clouds/training1/{TRAIN_SCENE}.7z")
    assert Semantic3D.archive_url(TEST_SCENE).endswith(f"/point-clouds/testing2/{TEST_SCENE}.txt.7z")
    with pytest.raises(ValueError, match="Unknown Semantic3D scene"):
        Semantic3D.archive_url("bogus_station1")


def test_semantic3d_download_requires_accepted_terms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`download=True` without `accept_terms=True` asks on the terminal, and a refusal raises before any request."""
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    download_mock = Mock()
    monkeypatch.setattr("torch_pointcloud.datasets.semantic3d.download_url", download_mock)
    with pytest.raises(RuntimeError, match="terms-of-use"):
        _ = Semantic3D(root=tmp_path, scenes=[TRAIN_SCENE], download=True, show_progress=False)
    download_mock.assert_not_called()


def test_semantic3d_download_extracts_requested_scenes(
    datasets_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scene takes its own name whatever the archive calls it; only the requested scenes' labels are extracted."""
    py7zr = pytest.importorskip("py7zr")
    # A fake mirror packing the fixture scene the way the benchmark does: one 7z per scene, one for all labels.
    fixtures = datasets_dir / "Semantic3D" / "raw"
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    with py7zr.SevenZipFile(mirror / f"{TRAIN_SCENE}.7z", "w") as writer:
        writer.write(fixtures / f"{TRAIN_SCENE}.txt", "station1_xyz_intensity_rgb.txt")
    other = "bildstein_station3_xyz_intensity_rgb.labels"
    with py7zr.SevenZipFile(mirror / "sem8_labels_training.7z", "w") as writer:
        writer.write(fixtures / f"{TRAIN_SCENE}.labels", f"{TRAIN_SCENE}.labels")
        writer.write(fixtures / f"{TRAIN_SCENE}.labels", other)

    def fake_download(url: str, file_path: Path, **kwargs: Any) -> str:
        shutil.copyfile(mirror / url.rsplit("/", 1)[1], file_path)
        return str(file_path)

    monkeypatch.setattr("torch_pointcloud.datasets.semantic3d.download_url", fake_download)
    dataset = Semantic3D(root=tmp_path, scenes=[TRAIN_SCENE], download=True, accept_terms=True, show_progress=False)
    raw = tmp_path / "Semantic3D" / "raw"
    assert (raw / f"{TRAIN_SCENE}.txt").exists()
    assert (raw / f"{TRAIN_SCENE}.labels").exists()
    assert not (raw / other).exists()
    assert dataset[0]["segment"].shape == (NUM_POINTS_PER_SCENE,)


class _TruncatedArchive:
    """7z archive whose extraction is interrupted after the first bytes of a file."""

    def __init__(self, file: Path, mode: str) -> None:
        self.file = file

    def __enter__(self) -> "_TruncatedArchive":
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def extractall(self, path: Path) -> None:
        self.extract(path, targets=[self.file.with_suffix(".txt").name])

    def extract(self, path: Path, targets: list[str]) -> None:
        Path(path, targets[0]).write_text("0")
        raise KeyboardInterrupt


@pytest.mark.parametrize("suffix", [".txt", ".labels"])
def test_semantic3d_interrupted_extraction_leaves_no_file(
    suffix: str, datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets_dir = datasets_dir_factory("Semantic3D/raw/**/*")
    missing = datasets_dir / "Semantic3D" / "raw" / f"{TRAIN_SCENE}{suffix}"
    missing.unlink()
    monkeypatch.setattr("torch_pointcloud.datasets.semantic3d.download_url", Mock())
    monkeypatch.setattr("torch_pointcloud.datasets.semantic3d.py7zr", Mock(SevenZipFile=_TruncatedArchive))
    with pytest.raises(KeyboardInterrupt):
        _ = Semantic3D(root=datasets_dir, scenes=[TRAIN_SCENE], download=True, accept_terms=True, show_progress=False)
    assert not missing.exists()
