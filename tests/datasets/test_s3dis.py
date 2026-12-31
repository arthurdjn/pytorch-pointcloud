# mypy: disable-error-code="arg-type,call-overload,attr-defined"
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from torch_pointcloud.datasets import S3DIS, S3DISHdf5
from torch_pointcloud.datasets.s3dis import (
    S3DIS_CLASSES,
    S3DIS_DETECTION_CLASSES,
    S3DIS_DETECTION_LABELS,
    load_s3dis_object,
    load_s3dis_room,
    tile_s3dis_room,
)
from torch_pointcloud.utils.data import DataKeys


def test_load_s3dis_room(datasets_dir: Path) -> None:
    """Test that the S3DIS room data is loaded correctly"""
    room_dir = datasets_dir / "S3DIS" / "raw" / "Area_1" / "conferenceRoom_1"
    data = load_s3dis_room(room_dir)

    assert isinstance(data["pos"], torch.Tensor)
    assert isinstance(data["color"], torch.Tensor)
    assert isinstance(data["instance"], torch.Tensor)
    assert isinstance(data["segment"], torch.Tensor)
    assert data["pos"].shape[1] == 3
    assert data["color"].shape[1] == 3
    assert data["instance"].ndim == 1
    assert data["segment"].ndim == 1


def test_load_s3dis_room_order_independent(datasets_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Instance ids and per-point labels do not depend on the filesystem ordering of annotation files"""
    room_dir = datasets_dir / "S3DIS" / "raw" / "Area_1" / "conferenceRoom_1"
    data = load_s3dis_room(room_dir)

    original_rglob = Path.rglob

    def reversed_rglob(self: Path, pattern: str) -> Iterator[Path]:
        return reversed(list(original_rglob(self, pattern)))

    monkeypatch.setattr(Path, "rglob", reversed_rglob)
    data_reversed = load_s3dis_room(room_dir)

    assert torch.equal(data["pos"], data_reversed["pos"])
    assert torch.equal(data["segment"], data_reversed["segment"])
    assert torch.equal(data["instance"], data_reversed["instance"])


def test_s3dis_detection_labels_index_the_detection_classes() -> None:
    assert [S3DIS_CLASSES[label] for label in S3DIS_DETECTION_LABELS] == list(S3DIS_DETECTION_CLASSES)
    assert S3DIS_DETECTION_CLASSES == ("table", "chair", "sofa", "bookcase", "board")


def test_s3dis_dataset_not_found() -> None:
    """Raises an error if the dataset is not found"""
    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = S3DIS(root="not-found", show_progress=False)


@pytest.mark.parametrize("areas", [["Area_1"], ["Area_1", "Area_2"], "all"])
def test_s3dis_dataset_raw_files_exist(datasets_dir_factory: Callable[..., Path], areas: str | list[str]) -> None:
    """Test that the raw files exist"""
    datasets_dir = datasets_dir_factory("S3DIS/raw/**/*")
    dataset = S3DIS(root=datasets_dir, areas=areas, show_progress=False)
    assert dataset.raw_files_exist()


@pytest.mark.parametrize("areas", [["Area_1"], ["Area_1", "Area_2"], "all"])
def test_s3dis_dataset_raw_files_not_exist(areas: str | list[str]) -> None:
    """Test that an error is raised if the raw files do not exist"""
    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = S3DIS(root="not-found", areas=areas, show_progress=False)


@pytest.mark.parametrize("areas", [["Area_1"], ["Area_1", "Area_2"], "all"])
def test_s3dis_dataset_processed_files_exist(datasets_dir_factory: Callable[..., Path], areas: str | list[str]) -> None:
    """Test that the processed files exist"""
    datasets_dir = datasets_dir_factory("S3DIS/processed_aligned/**/*")
    dataset = S3DIS(root=datasets_dir, areas=areas, show_progress=False)
    assert dataset.processed_files_exist()


@pytest.mark.parametrize("areas", [["Area_1"], ["Area_1", "Area_2"], "all"])
@patch("torch_pointcloud.datasets.s3dis.load_s3dis_room", wraps=load_s3dis_room)
def test_s3dis_dataset_split(
    mock_load: Mock,
    datasets_dir_factory: Callable[..., Path],
    areas: str | list[str],
) -> None:
    """Test that the dataset does not load raw data if the processed data exists"""
    datasets_dir = datasets_dir_factory("S3DIS/processed_aligned/**/*")

    dataset = S3DIS(root=datasets_dir, areas=areas, show_progress=False)
    assert len(dataset) > 0
    _ = list(dataset)

    assert mock_load.call_count == 0


@pytest.mark.parametrize("areas", [["Area_1"], ["Area_1", "Area_2"], "all"])
@patch("torch_pointcloud.datasets.s3dis.load_s3dis_room", wraps=load_s3dis_room)
def test_s3dis_dataset_process_split(
    mock_load: Mock,
    datasets_dir_factory: Callable[..., Path],
    areas: str | list[str],
) -> None:
    """Test that the dataset loads raw data if the processed data does not exist"""
    datasets_dir = datasets_dir_factory("S3DIS/raw/**/*")

    dataset = S3DIS(root=datasets_dir, areas=areas, show_progress=False)
    assert len(dataset) > 0
    _ = list(dataset)

    assert mock_load.call_count > 0


def test_s3dis_dataset_progress(datasets_dir_factory: Callable[..., Path], capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the dataset displays a progress bar during processing"""
    datasets_dir = datasets_dir_factory("S3DIS/raw/**/*")

    dataset = S3DIS(root=datasets_dir, show_progress=True)
    assert len(dataset) > 0
    captured = capsys.readouterr()
    assert "Processing" in captured.err
    assert captured.out == ""


def test_s3dis_dataset_without_progress(
    datasets_dir_factory: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that the dataset does not display a progress bar during processing"""
    datasets_dir = datasets_dir_factory("S3DIS/raw/**/*")

    dataset = S3DIS(root=datasets_dir, show_progress=False)
    assert len(dataset) > 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


def test_s3dis_dataset_progress_with_cached_processed(
    datasets_dir_factory: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that no progress bar is shown if the processed dataset already exists"""
    datasets_dir = datasets_dir_factory("S3DIS/processed_aligned/**/*")

    dataset = S3DIS(root=datasets_dir, show_progress=True)
    assert len(dataset) > 0
    captured = capsys.readouterr()
    assert "Processing" not in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("classes", [["wall"], ["wall", "floor", "ceiling"]])
def test_s3dis_dataset_classes(datasets_dir_factory: Callable[..., Path], classes: list[str]) -> None:
    """Test that the dataset loads specific classes"""
    datasets_dir = datasets_dir_factory("S3DIS/raw/**/*")

    dataset = S3DIS(root=datasets_dir, classes=classes, show_progress=False)
    assert len(dataset) > 0
    assert all(cls in dataset.classes for cls in classes)

    class_ids = set([*dataset.class_to_idx.values(), -1])
    for data in dataset:
        labels = data["segment"].unique().tolist()
        assert set(labels).issubset(class_ids)


def test_s3dis_dataset_class_subset_without_clutter_uses_ignore_index(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """Unselected classes map to the ignore index -1 when 'clutter' is not selected"""
    datasets_dir = datasets_dir_factory("S3DIS/raw/**/*")

    dataset = S3DIS(root=datasets_dir, classes=["wall", "floor"], show_progress=False)
    labels = torch.cat([data["segment"] for data in dataset])
    assert set(labels.unique().tolist()) <= {-1, 0, 1}
    assert (labels == -1).any()


def test_s3dis_dataset_class_subset_with_clutter_uses_clutter_index(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """Unselected classes map to the new index of 'clutter' when it is selected"""
    datasets_dir = datasets_dir_factory("S3DIS/raw/**/*")

    dataset = S3DIS(root=datasets_dir, classes=["wall", "clutter"], show_progress=False)
    clutter_idx = dataset.class_to_idx["clutter"]
    assert clutter_idx == 1

    labels = torch.cat([data["segment"] for data in dataset])
    assert set(labels.unique().tolist()) <= {0, clutter_idx}
    assert (labels == clutter_idx).any()


def test_s3dis_dataset_all_classes(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that the dataset loads all classes"""
    datasets_dir = datasets_dir_factory("S3DIS/raw/**/*")

    dataset = S3DIS(root=datasets_dir, classes="all", show_progress=False)
    assert len(dataset) > 0


def test_s3dis_dataset_transform(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that the dataset is transformed correctly after being processed"""
    datasets_dir = datasets_dir_factory("S3DIS/processed_aligned/**/*")

    transform = Mock(side_effect=lambda data: data)
    dataset = S3DIS(root=datasets_dir, transform=transform, show_progress=False)
    _ = list(dataset)
    assert transform.call_count == len(dataset)


def test_s3dis_tile_blocks(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that tile_blocks splits rooms into fixed-size blocks"""
    datasets_dir = datasets_dir_factory("S3DIS/processed_aligned/**/*")

    dataset_rooms = S3DIS(root=datasets_dir, show_progress=False)
    num_rooms = len(dataset_rooms)

    dataset_blocks = S3DIS(
        root=datasets_dir,
        block_size=1.0,
        block_stride=1.0,
        num_nodes=64,
        min_num_nodes=1,
        show_progress=False,
    )

    assert len(dataset_blocks) >= num_rooms

    for data in dataset_blocks:
        assert data["pos"].shape == (64, 3)
        assert data["segment"].shape == (64,)
        assert "scene_max" in data


def test_s3dis_tile_blocks_preserves_cache(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that changing tile_blocks does not require reprocessing"""
    datasets_dir = datasets_dir_factory("S3DIS/processed_aligned/**/*")

    dataset_a = S3DIS(
        root=datasets_dir,
        block_size=1.0,
        block_stride=1.0,
        num_nodes=64,
        min_num_nodes=1,
        show_progress=False,
    )
    dataset_b = S3DIS(
        root=datasets_dir,
        block_size=2.0,
        block_stride=2.0,
        num_nodes=32,
        min_num_nodes=1,
        show_progress=False,
    )

    assert dataset_a.processed_files_exist()
    assert dataset_b.processed_files_exist()
    assert len(dataset_a) != len(dataset_b) or dataset_a[0]["pos"].shape != dataset_b[0]["pos"].shape


def test_s3dis_tile_room_blocks_own_their_scene_max() -> None:
    """Editing one block's `scene_max` in place must not leak into the other blocks"""
    generator = torch.Generator().manual_seed(0)
    room = {"pos": torch.rand(300, 3, generator=generator) * torch.tensor([2.5, 2.5, 1.0])}
    blocks = tile_s3dis_room(room, block_size=1.0, block_stride=1.0, num_nodes=32, min_num_nodes=1)

    assert len(blocks) > 1
    expected = blocks[1]["scene_max"].clone()
    blocks[0]["scene_max"].mul_(0.0)
    assert torch.equal(blocks[1]["scene_max"], expected)


def test_s3dis_process_writes_final_files_only(datasets_dir_factory: Callable[..., Path]) -> None:
    """Processing an area leaves the five final `.npy` files, the `meta.json` stamp and no `.tmp` leftovers"""
    datasets_dir = datasets_dir_factory("S3DIS/raw/**/*")

    dataset = S3DIS(root=datasets_dir, areas=["Area_1"], show_progress=False)
    area_dir = Path(dataset.processed_dir) / "Area_1"
    names = sorted(p.name for p in area_dir.iterdir())
    assert names == ["color.npy", "instance.npy", "meta.json", "offset.npy", "pos.npy", "segment.npy"]


def test_s3dis_download_retries_corrupt_archive_with_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A corrupt archive is re-downloaded with `overwrite=True` and a second MD5 mismatch raises"""
    calls: list[tuple[str, Any]] = []

    def fake_download(url: str, file_path: Any = "", **kwargs: Any) -> str:
        calls.append((Path(file_path).name, kwargs.get("overwrite", False)))
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(file_path).write_bytes(b"corrupt")
        return str(file_path)

    monkeypatch.setattr("torch_pointcloud.datasets.s3dis.download_url", fake_download)

    archive = tmp_path / "S3DIS" / "raw" / "Stanford3dDataset_v1.2_Aligned_Version.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"corrupt")

    with pytest.raises(RuntimeError, match="MD5"):
        _ = S3DIS(root=tmp_path, download=True, accept_terms=True, show_progress=False)

    assert ("Stanford3dDataset_v1.2_Aligned_Version.zip", True) in calls


def test_s3dis_download_requires_accepted_terms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`download=True` without `accept_terms=True` asks on the terminal, and a refusal raises before any request"""
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    download_mock = Mock()
    monkeypatch.setattr("torch_pointcloud.datasets.s3dis.download_url", download_mock)
    with pytest.raises(RuntimeError, match="terms-of-use"):
        _ = S3DIS(root=tmp_path, download=True, show_progress=False)
    download_mock.assert_not_called()


def test_s3dis_dataset_leftover_archive_detected(datasets_dir_factory: Callable[..., Path]) -> None:
    """An archive without the extraction marker means an interrupted extraction, so the raw tree is rejected"""
    datasets_dir = datasets_dir_factory("S3DIS/raw/**/*")
    archive_path = datasets_dir / "S3DIS" / "raw" / "Stanford3dDataset_v1.2_Aligned_Version.zip"
    archive_path.write_bytes(b"partial")

    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = S3DIS(root=datasets_dir, areas=["Area_1"], show_progress=False)

    (datasets_dir / "S3DIS" / "raw" / ".extraction_complete").touch()
    dataset = S3DIS(root=datasets_dir, areas=["Area_1"], show_progress=False)
    assert len(dataset) > 0


def test_s3dis_download_marks_extraction_complete(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful download() ends by writing the extraction marker next to the kept archive"""

    def fake_download(url: str, file_path: Any = "", **kwargs: Any) -> str:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(file_path).write_bytes(b"archive")
        return str(file_path)

    def fake_extract(zip_path: Any, out_dir: Any, **kwargs: Any) -> str:
        ceiling_path = Path(out_dir, "Area_5", "hallway_6", "Annotations", "ceiling_1.txt")
        ceiling_path.parent.mkdir(parents=True, exist_ok=True)
        ceiling_path.write_text("0.0 0.0 0.0 0 0 0\n")
        return str(out_dir)

    datasets_dir = datasets_dir_factory("S3DIS/processed_aligned/**/*")
    dataset = S3DIS(root=datasets_dir, areas=["Area_1"], accept_terms=True, show_progress=False)
    monkeypatch.setattr("torch_pointcloud.datasets.s3dis.download_url", fake_download)
    monkeypatch.setattr("torch_pointcloud.datasets.s3dis.extract_zip", fake_extract)
    monkeypatch.setattr("torch_pointcloud.datasets.s3dis.is_hash_valid", lambda *args, **kwargs: True)

    dataset.download()

    assert (Path(dataset.raw_dir) / ".extraction_complete").exists()


def test_s3dis_hdf5_download_retries_corrupt_archive_with_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupt HDF5 archive is re-downloaded with `overwrite=True` and a second MD5 mismatch raises"""
    calls: list[tuple[str, Any]] = []

    def fake_download(url: str, file_path: Any = "", **kwargs: Any) -> str:
        calls.append((Path(file_path).name, kwargs.get("overwrite", False)))
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(file_path).write_bytes(b"corrupt")
        return str(file_path)

    monkeypatch.setattr("torch_pointcloud.datasets.s3dis.download_url", fake_download)

    with pytest.raises(RuntimeError, match="MD5"):
        _ = S3DISHdf5(root=tmp_path, download=True, accept_terms=True, show_progress=False)

    assert ("indoor3d_sem_seg_hdf5_data.zip", True) in calls


HDF5_GLOB = "S3DIS/indoor3d_sem_seg_hdf5_data/**/*"


def test_s3dis_hdf5_download_requires_accepted_terms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`download=True` without `accept_terms=True` asks on the terminal, and a refusal raises before any request"""
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    download_mock = Mock()
    monkeypatch.setattr("torch_pointcloud.datasets.s3dis.download_url", download_mock)
    with pytest.raises(RuntimeError, match="terms-of-use"):
        _ = S3DISHdf5(root=tmp_path, download=True, show_progress=False)
    download_mock.assert_not_called()


def test_s3dis_hdf5_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing dataset raises without attempting a download (the default is `download=False`)"""
    download_mock = Mock()
    monkeypatch.setattr("torch_pointcloud.datasets.s3dis.download_url", download_mock)
    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = S3DISHdf5(root="not-found", show_progress=False)
    download_mock.assert_not_called()


def test_s3dis_hdf5_download_extracts_flat_and_loads(
    tmp_path: Path, datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real archive nests every member under `indoor3d_sem_seg_hdf5_data/`, which is already the last
    component of `raw_dir`; extraction must land the files directly in `raw_dir` so a fresh
    `download=True` construction loads without manual placement."""
    fixture_dir = datasets_dir_factory(HDF5_GLOB) / "S3DIS" / "indoor3d_sem_seg_hdf5_data"
    archive_path = tmp_path / "indoor3d_sem_seg_hdf5_data.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        for file_path in sorted(fixture_dir.iterdir()):
            zf.write(file_path, arcname=f"indoor3d_sem_seg_hdf5_data/{file_path.name}")

    def fake_download(url: str, file_path: Any = "", **kwargs: Any) -> str:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(archive_path, file_path)
        return str(file_path)

    monkeypatch.setattr("torch_pointcloud.datasets.s3dis.download_url", fake_download)
    monkeypatch.setattr("torch_pointcloud.datasets.s3dis.is_hash_valid", lambda *args, **kwargs: True)

    root = tmp_path / "fresh"
    dataset = S3DISHdf5(root=root, download=True, accept_terms=True, show_progress=False)
    assert Path(dataset.raw_dir, "all_files.txt").exists()
    assert not Path(dataset.raw_dir, "indoor3d_sem_seg_hdf5_data").exists()
    assert len(dataset) > 0


def test_s3dis_hdf5_force_download_implies_download(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`force_download=True` triggers the download even when `download` is left False"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)
    mock = Mock()
    monkeypatch.setattr(S3DISHdf5, "download", mock)

    _ = S3DISHdf5(root=datasets_dir, force_download=True, show_progress=False)
    mock.assert_called_once_with(force=True, show_progress=False)


def test_s3dis_hdf5_load(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that the HDF5 dataset loads and returns samples with correct keys and shapes"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    dataset = S3DISHdf5(root=datasets_dir, download=False, show_progress=False)
    assert len(dataset) > 0

    sample = dataset[0]
    assert sample["pos"].shape == (4096, 3)
    assert sample["color"].shape == (4096, 3)
    assert sample["norm_pos"].shape == (4096, 3)
    assert sample["segment"].shape == (4096,)


@pytest.mark.parametrize("areas", [["Area_1"], ["Area_5"], ["Area_1", "Area_2"]])
def test_s3dis_hdf5_area_filter(datasets_dir_factory: Callable[..., Path], areas: list[str]) -> None:
    """Test that area filtering returns only blocks from the requested areas"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    dataset_all = S3DISHdf5(root=datasets_dir, areas="all", download=False, show_progress=False)
    dataset_sub = S3DISHdf5(root=datasets_dir, areas=areas, download=False, show_progress=False)

    assert 0 < len(dataset_sub) < len(dataset_all)


def test_s3dis_hdf5_all_areas(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that loading all areas returns data from every area"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    dataset = S3DISHdf5(root=datasets_dir, areas="all", download=False, show_progress=False)
    assert len(dataset) > 0


def test_s3dis_hdf5_transform(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that the transform is called for every sample"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    transform = Mock(side_effect=lambda data: data)
    dataset = S3DISHdf5(root=datasets_dir, transform=transform, download=False, show_progress=False)
    _ = list(dataset)
    assert transform.call_count == len(dataset)


def test_s3dis_hdf5_segment_labels_valid(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that segment labels are within the valid class range"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    dataset = S3DISHdf5(root=datasets_dir, download=False, show_progress=False)
    num_classes = len(S3DIS_CLASSES)

    for sample in dataset:
        labels = sample["segment"]
        assert labels.min() >= 0
        assert labels.max() < num_classes


def test_s3dis_hdf5_tensor_dtypes(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that returned tensors have expected dtypes"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    dataset = S3DISHdf5(root=datasets_dir, download=False, show_progress=False)
    sample = dataset[0]

    assert sample["pos"].dtype == torch.float32
    assert sample["color"].dtype == torch.float32
    assert sample["norm_pos"].dtype == torch.float32
    assert sample["segment"].dtype == torch.int64


def test_s3dis_hdf5_class_subset_without_clutter_uses_ignore_index(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """Unselected classes map to the ignore index -1 when 'clutter' is not selected"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    dataset = S3DISHdf5(root=datasets_dir, classes=["wall", "floor"], download=False, show_progress=False)
    assert dataset.class_to_idx == {"wall": 0, "floor": 1}

    labels = torch.cat([sample["segment"] for sample in dataset])
    assert set(labels.unique().tolist()) <= {-1, 0, 1}
    assert (labels == -1).any()


def test_s3dis_hdf5_class_subset_with_clutter_uses_clutter_index(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """Unselected classes map to the new index of 'clutter' when it is selected"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    dataset = S3DISHdf5(root=datasets_dir, classes=["wall", "clutter"], download=False, show_progress=False)
    clutter_idx = dataset.class_to_idx["clutter"]
    assert clutter_idx == 1

    labels = torch.cat([sample["segment"] for sample in dataset])
    assert set(labels.unique().tolist()) <= {0, clutter_idx}
    assert (labels == clutter_idx).any()


def test_s3dis_hdf5_class_subset_matches_full_labels(datasets_dir_factory: Callable[..., Path]) -> None:
    """The remapped subset labels agree point-wise with the full 13-class labels"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    dataset_all = S3DISHdf5(root=datasets_dir, download=False, show_progress=False)
    dataset_sub = S3DISHdf5(root=datasets_dir, classes=["floor", "wall"], download=False, show_progress=False)

    full = dataset_all[0]["segment"]
    sub = dataset_sub[0]["segment"]
    floor_idx = S3DIS_CLASSES.index("floor")
    wall_idx = S3DIS_CLASSES.index("wall")
    assert torch.equal(sub == 0, full == floor_idx)
    assert torch.equal(sub == 1, full == wall_idx)
    assert torch.equal(sub == -1, (full != floor_idx) & (full != wall_idx))


def test_s3dis_hdf5_invalid_class_raises(datasets_dir_factory: Callable[..., Path]) -> None:
    """An unknown class name raises instead of being silently ignored"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    with pytest.raises(ValueError, match="Unknown class"):
        _ = S3DISHdf5(root=datasets_dir, classes=["wall", "spaceship"], download=False, show_progress=False)  # type: ignore[list-item]


def test_s3dis_hdf5_getitem_tensors_own_their_memory(datasets_dir_factory: Callable[..., Path]) -> None:
    """In-place edits on a returned sample never reach the cached numpy block"""
    datasets_dir = datasets_dir_factory(HDF5_GLOB)

    dataset = S3DISHdf5(root=datasets_dir, download=False, show_progress=False)
    original = dataset[0]["pos"].clone()
    dataset[0]["pos"].fill_(123.0)
    assert torch.equal(dataset[0]["pos"], original)


def test_s3dis_dataset_getitem_returns_shallow_copy(datasets_dir_factory: Callable[..., Path]) -> None:
    """User edits on a returned sample dict never reach the in-memory cache"""
    datasets_dir = datasets_dir_factory("S3DIS/processed_aligned/**/*")

    dataset = S3DIS(root=datasets_dir, show_progress=False)
    sample = dataset[0]
    assert sample is not dataset.data[0]
    sample["extra"] = 1
    assert "extra" not in dataset[0]


def test_tile_s3dis_room_keeps_every_point_without_num_nodes() -> None:
    from torch_pointcloud.datasets.s3dis import tile_s3dis_room

    torch.manual_seed(0)
    room = {DataKeys.POS: torch.rand(500, 3) * torch.tensor([3.0, 2.0, 2.5]), DataKeys.SEGMENT: torch.arange(500)}
    blocks = tile_s3dis_room(room, block_size=1.0, block_stride=1.0, num_nodes=None, min_num_nodes=1)
    assert blocks and all(block[DataKeys.POS].shape[0] == block[DataKeys.SEGMENT].shape[0] for block in blocks)
    assert {int(index) for block in blocks for index in block[DataKeys.SEGMENT]} == set(range(500))
    fixed = tile_s3dis_room(room, block_size=1.0, block_stride=1.0, num_nodes=64, min_num_nodes=1)
    assert all(block[DataKeys.POS].shape[0] == 64 for block in fixed)


def test_s3dis_process_stamps_cache_meta(datasets_dir_factory: Callable[..., Path]) -> None:
    """Processing writes `cache_meta` next to the cache, with the class's `format_version`."""
    datasets_dir = datasets_dir_factory("S3DIS/**/*")
    dataset = S3DIS(
        root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=True
    )
    meta = json.loads(Path(dataset.processed_dir, "Area_5/meta.json").read_text())
    assert meta == dataset.cache_meta
    assert meta["format_version"] == S3DIS.format_version


def test_s3dis_stale_format_version_raises(datasets_dir_factory: Callable[..., Path]) -> None:
    """A cache stamped with another `format_version` raises instead of being served, until it is regenerated."""
    datasets_dir = datasets_dir_factory("S3DIS/**/*")
    dataset = S3DIS(
        root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=True
    )
    meta_path = Path(dataset.processed_dir, "Area_5/meta.json")
    meta = json.loads(meta_path.read_text())
    meta["format_version"] += 1
    meta_path.write_text(json.dumps(meta))

    with pytest.raises(RuntimeError, match="force_process=True"):
        S3DIS(
            root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=False
        )

    rebuilt = S3DIS(
        root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=True
    )
    assert json.loads(meta_path.read_text()) == rebuilt.cache_meta


def test_s3dis_cache_without_meta_is_served(datasets_dir_factory: Callable[..., Path]) -> None:
    """A cache from before the stamp existed is served as is and left unstamped."""
    datasets_dir = datasets_dir_factory("S3DIS/**/*")
    dataset = S3DIS(
        root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=True
    )
    meta_path = Path(dataset.processed_dir, "Area_5/meta.json")
    meta_path.unlink()

    legacy = S3DIS(
        root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=False
    )
    assert len(legacy) == len(dataset)
    assert not meta_path.exists()


def test_s3dis_stamp_without_format_version_is_version_one(datasets_dir_factory: Callable[..., Path]) -> None:
    """A stamp written before `format_version` existed counts as version 1 and is served."""
    datasets_dir = datasets_dir_factory("S3DIS/**/*")
    dataset = S3DIS(
        root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=True
    )
    meta_path = Path(dataset.processed_dir, "Area_5/meta.json")
    meta = json.loads(meta_path.read_text())
    del meta["format_version"]
    meta_path.write_text(json.dumps(meta))

    legacy = S3DIS(
        root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=False
    )
    assert len(legacy) == len(dataset)


def test_s3dis_interrupted_rebuild_leaves_incomplete_stamp(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stamp is marked incomplete before the cache is rewritten, so a failed forced rebuild is never served."""
    datasets_dir = datasets_dir_factory("S3DIS/**/*")
    dataset = S3DIS(
        root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=True
    )
    meta_path = Path(dataset.processed_dir, "Area_5/meta.json")

    def interrupted(self: S3DIS, num_workers: Optional[int] = None, show_progress: bool = True) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(S3DIS, "write_processed_files", interrupted)
    with pytest.raises(KeyboardInterrupt):
        S3DIS(
            root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=True
        )
    assert json.loads(meta_path.read_text()) == {**dataset.cache_meta, "complete": False}


def test_s3dis_incomplete_cache_is_stamped_incomplete(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`write_processed_files` returning False leaves the stamp marked incomplete."""
    datasets_dir = datasets_dir_factory("S3DIS/**/*")
    dataset = S3DIS(
        root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=True
    )
    meta_path = Path(dataset.processed_dir, "Area_5/meta.json")

    def incomplete(self: S3DIS, num_workers: Optional[int] = None, show_progress: bool = True) -> bool:
        return False

    monkeypatch.setattr(S3DIS, "write_processed_files", incomplete)
    S3DIS(root=datasets_dir, areas=("Area_5",), aligned=True, download=False, show_progress=False, force_process=True)
    assert json.loads(meta_path.read_text()) == {**dataset.cache_meta, "complete": False}


def test_load_s3dis_room_skips_duplicated_annotation_file(datasets_dir: Path) -> None:
    room_dir = datasets_dir / "S3DIS" / "raw" / "Area_1" / "conferenceRoom_1"
    expected = load_s3dis_room(room_dir)

    annotation_path = sorted(room_dir.glob("Annotations/*.txt"))[0]
    shutil.copy(annotation_path, annotation_path.with_name(f"{annotation_path.stem} (1).txt"))
    data = load_s3dis_room(room_dir)

    assert torch.equal(data["pos"], expected["pos"])
    assert torch.equal(data["instance"], expected["instance"])


def test_load_s3dis_room_reads_nul_byte_as_separator(datasets_dir: Path) -> None:
    room_dir = datasets_dir / "S3DIS" / "raw" / "Area_1" / "conferenceRoom_1"
    expected = load_s3dis_room(room_dir)

    annotation_path = sorted(room_dir.glob("Annotations/*.txt"))[0]
    lines = annotation_path.read_text().splitlines()
    lines[0] = "\x00".join(lines[0].rsplit(" ", 1))
    annotation_path.write_text("\n".join(lines) + "\n")
    data = load_s3dis_room(room_dir)

    assert torch.equal(data["pos"], expected["pos"])
    assert torch.equal(data["color"], expected["color"])


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("1.5 2.0 3.0 10 20 30\n4.0 5.0 6.5 40 50 60\n", id="clean"),
        pytest.param("1.5 2.0 3.0 10 20\x0030\n4.0\x005.0 6.5 40 50 60\n", id="nul-separators"),
    ],
)
def test_load_s3dis_object_reads_the_same_points_with_or_without_nul_bytes(tmp_path: Path, content: str) -> None:
    object_path = tmp_path / "chair_1.txt"
    object_path.write_text(content)

    points = load_s3dis_object(object_path)

    assert points.dtype == np.float32
    assert points.tolist() == [[1.5, 2.0, 3.0, 10.0, 20.0, 30.0], [4.0, 5.0, 6.5, 40.0, 50.0, 60.0]]


def test_load_s3dis_object_raises_on_a_malformed_value(tmp_path: Path) -> None:
    object_path = tmp_path / "chair_1.txt"
    object_path.write_text("1.5 2.0 3.0 10 20 3x0\n")

    with pytest.raises(ValueError):
        load_s3dis_object(object_path)


def test_tile_s3dis_room_smaller_than_a_block() -> None:
    generator = torch.Generator().manual_seed(0)
    room = {"pos": torch.rand(200, 3, generator=generator) * 0.3}
    blocks = tile_s3dis_room(room, block_size=1.0, block_stride=0.5, num_nodes=None)
    assert len(blocks) == 1 and blocks[0]["pos"].shape == (200, 3)
