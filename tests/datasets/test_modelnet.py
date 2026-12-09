# mypy: disable-error-code="arg-type,call-overload"
import functools
import hashlib
import io
import json
import os
import pickle
import tarfile
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Tuple, Type, Union
from unittest.mock import Mock, patch

import h5py
import numpy as np
import pytest
import torch

from torch_pointcloud.datasets import ModelNet10, ModelNet40, ModelNet40Hdf5, ModelNetNormalResampled
from torch_pointcloud.datasets.modelnet import (
    load_modelnet_data,
    load_modelnet_normal_resampled_data,
)
from torch_pointcloud.utils.data import DataKeys

ModelNet10NormalResampled = functools.partial(ModelNetNormalResampled, variant="10")
ModelNet10NormalResampled.__name__ = "ModelNetNormalResampled"  # type: ignore[attr-defined]
ModelNet40NormalResampled = functools.partial(ModelNetNormalResampled, variant="40")
ModelNet40NormalResampled.__name__ = "ModelNetNormalResampled"  # type: ignore[attr-defined]
ModelNetDataset = Union[ModelNet10, ModelNet40]


def _zip_bytes(member: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zip_file:
        zip_file.writestr(member, "data")
    return buffer.getvalue()


def _targz_bytes(member: str) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar_file:
        info = tarfile.TarInfo(member)
        content = b"data"
        info.size = len(content)
        tar_file.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


@contextmanager
def _serve_download(content: bytes) -> Iterator[Mock]:
    """Patch the network so that download_url receives `content` as the remote file."""
    with patch("torch_pointcloud.datasets.utils.urlopen") as mock_urlopen:
        response = Mock()
        response.read.side_effect = [content, b""]
        response.length = len(content)
        mock_urlopen.return_value.__enter__.return_value = response
        yield mock_urlopen


class _MarkerPayload:
    """Pickle payload whose deserialization would run a shell command."""

    def __init__(self, command: str) -> None:
        self.command = command

    def __reduce__(self) -> Tuple[Any, ...]:
        return (os.system, (self.command,))


@pytest.mark.parametrize("dataset_name", ["ModelNet10", "ModelNet40"])
def test_load_modelnet_data(datasets_dir: Path, dataset_name: str) -> None:
    """Test that the modelnet data is loaded correctly"""
    file_path = datasets_dir / dataset_name / "raw" / "chair" / "train" / "chair_0001.off"
    data = load_modelnet_data(file_path, 0)

    assert isinstance(data["pos"], torch.Tensor)
    assert isinstance(data["face"], torch.Tensor)
    assert isinstance(data["label"], torch.Tensor)

    assert data["label"].item() == 0
    # Loose ndim/feature-dim assertions: the fixture is regenerated at ~1024
    # vertices today, but the loader contract is independent of vertex count.
    assert data["pos"].ndim == 2 and data["pos"].shape[1] == 3
    assert data["face"].ndim == 2 and data["face"].shape[1] == 3


@pytest.mark.parametrize("dataset_name", ["ModelNetNormalResampled"])
def test_load_modelnet_normal_resampled_data(datasets_dir: Path, dataset_name: str) -> None:
    """Test that the modelnet normal resampled data is loaded correctly"""
    file_path = datasets_dir / dataset_name / "raw" / "chair" / "chair_0001.txt"
    data = load_modelnet_normal_resampled_data(file_path, 0)

    assert isinstance(data["pos"], torch.Tensor)
    assert isinstance(data["normal"], torch.Tensor)
    assert isinstance(data["label"], torch.Tensor)

    # Loose ndim/feature-dim assertions: the fixture is regenerated at ~1024
    # points today, but the loader contract is independent of point count.
    assert data["pos"].ndim == 2 and data["pos"].shape[1] == 3
    assert data["normal"].shape == data["pos"].shape
    assert data["label"].item() == 0


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40, ModelNet10NormalResampled, ModelNet40NormalResampled])
def test_modelnet_dataset_not_found(tmp_path: Path, dataset_cls: Type[ModelNetDataset]) -> None:
    """Raises an error if the dataset is not found"""
    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = dataset_cls(root=tmp_path, show_progress=False)


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40, ModelNet10NormalResampled, ModelNet40NormalResampled])
@pytest.mark.parametrize("train", [True, False])
def test_modelnet_dataset_raw_files_exist(
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    train: bool,
) -> None:
    """Test that the raw files exist"""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/raw/**/*")
    dataset = dataset_cls(root=datasets_dir, train=train, show_progress=False)
    assert dataset.raw_files_exist()


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40, ModelNet10NormalResampled, ModelNet40NormalResampled])
@pytest.mark.parametrize("train", [True, False])
def test_modelnet_dataset_raw_files_not_exist(dataset_cls: Type[ModelNetDataset], train: bool) -> None:
    """Test that the raw files do not exist"""
    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = dataset_cls(root="not-found", train=train, show_progress=False)


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40, ModelNet10NormalResampled, ModelNet40NormalResampled])
@pytest.mark.parametrize("train", [True, False])
def test_modelnet_dataset_processed_files_exist(
    datasets_dir_factory: Callable[..., Path], dataset_cls: Type[ModelNetDataset], train: bool
) -> None:
    """Test that the processed files exist"""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/processed/**/*")
    dataset = dataset_cls(root=datasets_dir, train=train, show_progress=False)
    assert dataset.processed_files_exist()


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40, ModelNet10NormalResampled, ModelNet40NormalResampled])
@pytest.mark.parametrize("train", [True, False])
def test_modelnet_dataset_processed_files_not_exist(dataset_cls: Type[ModelNetDataset], train: bool) -> None:
    """Test that the processed files do not exist"""
    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = dataset_cls(root="not-found", train=train, show_progress=False)


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40])
@pytest.mark.parametrize("train", [True, False])
@patch("torch_pointcloud.datasets.modelnet.load_modelnet_data")
def test_modelnet_dataset_already_processed(
    mock_load: Mock,
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    train: bool,
) -> None:
    """Test that the dataset is loaded correctly for different splits"""
    mock_load.side_effect = load_modelnet_data
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/processed/**/*")

    dataset = dataset_cls(root=datasets_dir, train=train, show_progress=False)
    assert len(dataset) > 0
    _ = list(dataset)

    assert mock_load.call_count == 0


@pytest.mark.parametrize("dataset_cls", [ModelNet10NormalResampled, ModelNet40NormalResampled])
@pytest.mark.parametrize("train", [True, False])
@patch("torch_pointcloud.datasets.modelnet.load_modelnet_normal_resampled_data")
def test_modelnet_normal_resampled_dataset_already_processed(
    mock_load: Mock,
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    train: bool,
) -> None:
    """Test that the dataset is loaded correctly for different splits"""
    mock_load.side_effect = load_modelnet_normal_resampled_data
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/processed/**/*")

    dataset = dataset_cls(root=datasets_dir, train=train, show_progress=False)
    assert len(dataset) > 0
    _ = list(dataset)

    assert mock_load.call_count == 0


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40])
@pytest.mark.parametrize("train", [True, False])
@patch("torch_pointcloud.datasets.modelnet.load_modelnet_data")
def test_modelnet_dataset_process_split(
    mock_load: Mock,
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    train: bool,
) -> None:
    """Test that the dataset is processed correctly for different splits
    when the processed data does not already exist"""
    mock_load.side_effect = load_modelnet_data
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/raw/**/*")

    dataset = dataset_cls(root=datasets_dir, train=train, show_progress=False)
    assert len(dataset) > 0
    _ = list(dataset)

    assert mock_load.call_count == len(dataset)


@pytest.mark.parametrize("dataset_cls", [ModelNet10NormalResampled, ModelNet40NormalResampled])
@pytest.mark.parametrize("train", [True, False])
@patch("torch_pointcloud.datasets.modelnet.load_modelnet_normal_resampled_data")
def test_modelnet_normal_resampled_dataset_process_split(
    mock_load: Mock,
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    train: bool,
) -> None:
    """Test that the dataset is processed correctly for different splits
    when the processed data does not already exist"""
    mock_load.side_effect = load_modelnet_normal_resampled_data
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/raw/**/*")

    dataset = dataset_cls(root=datasets_dir, train=train, show_progress=False)
    assert len(dataset) > 0
    _ = list(dataset)

    assert mock_load.call_count == len(dataset)


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40])
@pytest.mark.parametrize("train", [True, False])
@patch("torch_pointcloud.datasets.modelnet.load_modelnet_data")
def test_modelnet_dataset_process_split_forced(
    mock_load: Mock,
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    train: bool,
) -> None:
    """Test that the dataset is processed correctly for different splits
    regardless of whether the processed data already exists"""
    mock_load.side_effect = load_modelnet_data
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/**/*", symlinks=False)

    dataset = dataset_cls(root=datasets_dir, train=train, show_progress=False, force_process=True)
    assert len(dataset) > 0
    _ = list(dataset)

    assert mock_load.call_count == len(dataset)


@pytest.mark.parametrize("dataset_cls", [ModelNet10NormalResampled, ModelNet40NormalResampled])
@pytest.mark.parametrize("train", [True, False])
@patch("torch_pointcloud.datasets.modelnet.load_modelnet_normal_resampled_data")
def test_modelnet_normal_resampled_dataset_process_split_forced(
    mock_load: Mock,
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    train: bool,
) -> None:
    """Test that the dataset is processed correctly for different splits
    regardless of whether the processed data already exists"""
    mock_load.side_effect = load_modelnet_normal_resampled_data
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/**/*", symlinks=False)

    dataset = dataset_cls(root=datasets_dir, train=train, show_progress=False, force_process=True)
    assert len(dataset) > 0
    _ = list(dataset)

    assert mock_load.call_count == len(dataset)


def test_modelnet_download_redownloads_corrupt_resource(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached archive that fails the checksum is re-downloaded (overwritten) instead of being reused."""
    datasets_dir = datasets_dir_factory("ModelNet10/processed/**/*")
    dataset = ModelNet10(root=datasets_dir, show_progress=False)
    archive = _zip_bytes("ModelNet10/dummy.off")
    monkeypatch.setattr(dataset, "md5", hashlib.md5(archive).hexdigest())
    resource_path = Path(dataset.raw_dir, dataset.resource)
    resource_path.parent.mkdir(parents=True, exist_ok=True)
    resource_path.write_bytes(b"corrupt")

    with _serve_download(archive) as mock_urlopen:
        dataset.download()

    assert mock_urlopen.called
    assert Path(dataset.raw_dir, "dummy.off").exists()
    assert not resource_path.exists()


def test_modelnet_download_raises_when_redownload_still_corrupt(datasets_dir_factory: Callable[..., Path]) -> None:
    """If the re-downloaded archive still fails the checksum, download() raises with both hashes."""
    datasets_dir = datasets_dir_factory("ModelNet10/processed/**/*")
    dataset = ModelNet10(root=datasets_dir, show_progress=False)
    resource_path = Path(dataset.raw_dir, dataset.resource)
    resource_path.parent.mkdir(parents=True, exist_ok=True)
    resource_path.write_bytes(b"corrupt")

    with _serve_download(b"still corrupt") as mock_urlopen:
        with pytest.raises(RuntimeError, match="MD5 hash mismatch") as excinfo:
            dataset.download()

    assert mock_urlopen.called
    assert dataset.md5 in str(excinfo.value)
    assert hashlib.md5(b"still corrupt").hexdigest() in str(excinfo.value)


def test_modelnet_force_download_overwrites_valid_resource(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """force re-downloads the archive even when a valid one is already on disk."""
    datasets_dir = datasets_dir_factory("ModelNet10/raw/**/*")
    dataset = ModelNet10(root=datasets_dir, show_progress=False)
    archive = _zip_bytes("ModelNet10/dummy.off")
    monkeypatch.setattr(dataset, "md5", hashlib.md5(archive).hexdigest())
    resource_path = Path(dataset.raw_dir, dataset.resource)
    resource_path.write_bytes(archive)

    with _serve_download(archive) as mock_urlopen:
        dataset.download(force=True)

    assert mock_urlopen.called


def test_modelnet_normal_resampled_download_redownloads_corrupt_resource(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached archive that fails the checksum is re-downloaded (overwritten) instead of being reused."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/processed/**/*")
    dataset = ModelNet10NormalResampled(root=datasets_dir, show_progress=False)
    archive = _targz_bytes("modelnet40_normal_resampled/dummy.txt")
    monkeypatch.setattr(dataset, "md5", hashlib.md5(archive).hexdigest())
    resource_path = Path(dataset.raw_dir, dataset.resource)
    resource_path.parent.mkdir(parents=True, exist_ok=True)
    resource_path.write_bytes(b"corrupt")

    with _serve_download(archive) as mock_urlopen:
        dataset.download()

    assert mock_urlopen.called
    assert Path(dataset.raw_dir, "dummy.txt").exists()
    assert not resource_path.exists()


def test_modelnet_normal_resampled_download_raises_when_redownload_still_corrupt(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """If the re-downloaded archive still fails the checksum, download() raises with both hashes."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/processed/**/*")
    dataset = ModelNet10NormalResampled(root=datasets_dir, show_progress=False)
    resource_path = Path(dataset.raw_dir, dataset.resource)
    resource_path.parent.mkdir(parents=True, exist_ok=True)
    resource_path.write_bytes(b"corrupt")

    with _serve_download(b"still corrupt") as mock_urlopen:
        with pytest.raises(RuntimeError, match="MD5 hash mismatch") as excinfo:
            dataset.download()

    assert mock_urlopen.called
    assert dataset.md5 in str(excinfo.value)
    assert hashlib.md5(b"still corrupt").hexdigest() in str(excinfo.value)


def test_modelnet_normal_resampled_force_download_overwrites_valid_resource(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """force re-downloads the archive even when a valid one is already on disk."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/raw/**/*")
    dataset = ModelNet10NormalResampled(root=datasets_dir, show_progress=False)
    archive = _targz_bytes("modelnet40_normal_resampled/dummy.txt")
    monkeypatch.setattr(dataset, "md5", hashlib.md5(archive).hexdigest())
    resource_path = Path(dataset.raw_dir, dataset.resource)
    resource_path.write_bytes(archive)

    with _serve_download(archive) as mock_urlopen:
        dataset.download(force=True)

    assert mock_urlopen.called


def test_modelnet_normal_resampled_download_strips_archive_root_dir(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Extraction strips the archive's root directory, named after the resource minus its '.tar.gz' suffix."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/processed/**/*")
    dataset = ModelNet10NormalResampled(root=datasets_dir, show_progress=False)
    archive = _targz_bytes("modelnet40_normal_resampled/dummy.txt")
    monkeypatch.setattr(dataset, "md5", hashlib.md5(archive).hexdigest())

    with _serve_download(archive):
        dataset.download()

    assert Path(dataset.raw_dir, "dummy.txt").exists()
    assert not Path(dataset.raw_dir, "modelnet40_normal_resampled").exists()


def test_modelnet_normal_resampled_stale_pickle_cache_raises(
    datasets_dir_factory: Callable[..., Path], tmp_path: Path
) -> None:
    """An old pickle-format cache is rejected with a force_process hint before unpickling anything."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/processed/**/*", symlinks=False)
    cache_path = Path(datasets_dir, "ModelNetNormalResampled", "processed", "modelnet10_test.dat")
    marker = tmp_path / "marker"
    cache_path.write_bytes(pickle.dumps(_MarkerPayload(f"touch {marker}")))

    with pytest.raises(RuntimeError, match="force_process=True"):
        _ = ModelNet10NormalResampled(root=datasets_dir, train=False, show_progress=False)

    assert not marker.exists()


def test_modelnet_normal_resampled_processed_cache_roundtrip(datasets_dir_factory: Callable[..., Path]) -> None:
    """The cache written by process() reloads under weights_only with identical tensors."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/raw/**/*")
    processed = ModelNet10NormalResampled(root=datasets_dir, train=True, show_progress=False)
    reloaded = ModelNet10NormalResampled(root=datasets_dir, train=True, show_progress=False)

    assert len(reloaded) == len(processed) > 0
    for sample, resample in zip(processed.data, reloaded.data):
        assert sorted(sample) == sorted(resample)
        for key in sample:
            assert isinstance(resample[key], torch.Tensor)
            assert torch.equal(sample[key], resample[key])


@pytest.mark.parametrize(
    "dataset_cls,classes_a,classes_b",
    [
        (ModelNet10, "chair", "table"),
        (ModelNet40, "airplane", "car"),
        (ModelNet10NormalResampled, "chair", "table"),
        (ModelNet40NormalResampled, "airplane", "car"),
    ],
)
def test_modelnet_dataset_cache_meta_mismatch_raises(
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    classes_a: str,
    classes_b: str,
) -> None:
    """A processed cache written with different classes raises instead of silently loading the wrong data."""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/raw/**/*")
    _ = dataset_cls(root=datasets_dir, classes=classes_a, show_progress=False)

    with pytest.raises(RuntimeError, match="force_process=True"):
        _ = dataset_cls(root=datasets_dir, classes=classes_b, show_progress=False)

    dataset = dataset_cls(root=datasets_dir, classes=classes_b, show_progress=False, force_process=True)
    assert dataset.classes == (classes_b,)


@pytest.mark.parametrize(
    "dataset_cls",
    [
        pytest.param(ModelNet10, id="modelnet10"),
        pytest.param(ModelNet40, id="modelnet40"),
        pytest.param(ModelNet10NormalResampled, id="modelnet10-normal-resampled"),
        pytest.param(ModelNet40NormalResampled, id="modelnet40-normal-resampled"),
    ],
)
def test_modelnet_dataset_unknown_class_raises(
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
) -> None:
    """An unknown class name raises before anything is processed, instead of building an empty cache."""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/raw/**/*")

    with pytest.raises(ValueError, match="Invalid class: 'Chair'"):
        _ = dataset_cls(root=datasets_dir, classes=["chair", "Chair"], show_progress=False)
    assert not (datasets_dir / dataset_cls.__name__ / "processed").exists()


def test_modelnet10_interrupted_rebuild_is_rebuilt_under_the_requested_classes(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forced rebuild interrupted over a cache of other classes is rebuilt by the next construction, not served."""
    datasets_dir = datasets_dir_factory("ModelNet10/raw/**/*")
    subset = ModelNet10(root=datasets_dir, classes="chair", show_progress=False)

    with monkeypatch.context() as context:
        context.setattr("torch_pointcloud.datasets.modelnet.load_modelnet_data", Mock(side_effect=KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            _ = ModelNet10(root=datasets_dir, show_progress=False, force_process=True)

    dataset = ModelNet10(root=datasets_dir, show_progress=False)
    assert len(dataset) > len(subset)
    labels = {int(dataset[index][DataKeys.LABEL]) for index in range(len(dataset))}
    assert labels == set(range(len(dataset.classes)))


def test_modelnet_dataset_force_download_implies_download(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`force_download=True` triggers the download even when `download` is left False."""
    datasets_dir = datasets_dir_factory("ModelNet10/raw/**/*")
    mock = Mock()
    monkeypatch.setattr(ModelNet10, "download", mock)

    _ = ModelNet10(root=datasets_dir, force_download=True, show_progress=False)
    mock.assert_called_once_with(force=True)


def test_modelnet_normal_resampled_force_download_implies_download(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`force_download=True` triggers the download even when `download` is left False."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/raw/**/*")
    mock = Mock()
    monkeypatch.setattr(ModelNetNormalResampled, "download", mock)

    _ = ModelNet10NormalResampled(root=datasets_dir, force_download=True, show_progress=False)
    mock.assert_called_once_with(force=True)


@pytest.mark.parametrize(
    "dataset_cls,resource",
    [
        (ModelNet10, "ModelNet10.zip"),
        (ModelNet10NormalResampled, "modelnet40_normal_resampled.tar.gz"),
    ],
)
def test_modelnet_dataset_leftover_archive_detected(
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    resource: str,
) -> None:
    """A leftover archive marks an interrupted extraction, so the partial raw tree is not processed."""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/raw/**/*")
    archive_path = datasets_dir / dataset_cls.__name__ / "raw" / resource
    archive_path.write_bytes(b"partial")

    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = dataset_cls(root=datasets_dir, show_progress=False)

    archive_path.unlink()
    dataset = dataset_cls(root=datasets_dir, show_progress=False)
    assert len(dataset) > 0


def test_modelnet_download_reextracts_leftover_archive(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid archive left by an interrupted extraction is re-extracted without re-downloading."""
    datasets_dir = datasets_dir_factory("ModelNet10/processed/**/*")
    dataset = ModelNet10(root=datasets_dir, show_progress=False)
    archive = _zip_bytes("ModelNet10/dummy.off")
    monkeypatch.setattr(dataset, "md5", hashlib.md5(archive).hexdigest())
    resource_path = Path(dataset.raw_dir, dataset.resource)
    resource_path.parent.mkdir(parents=True, exist_ok=True)
    resource_path.write_bytes(archive)

    with _serve_download(archive) as mock_urlopen:
        dataset.download()

    assert not mock_urlopen.called
    assert Path(dataset.raw_dir, "dummy.off").exists()
    assert not resource_path.exists()


def test_modelnet_dataset_interrupted_cache_write_reprocesses(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash during the cache write leaves no processed file, so the next construction reprocesses."""
    datasets_dir = datasets_dir_factory("ModelNet10/raw/**/*")

    def interrupted_save(obj: Any, path: Any, **kwargs: Any) -> None:
        Path(path).write_bytes(b"partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(RuntimeError, match="interrupted"):
        _ = ModelNet10(root=datasets_dir, show_progress=False)

    assert not (datasets_dir / "ModelNet10" / "processed" / "train.pt").exists()

    monkeypatch.undo()
    dataset = ModelNet10(root=datasets_dir, show_progress=False)
    assert len(dataset) > 0


def test_modelnet_dataset_getitem_returns_shallow_copy(datasets_dir_factory: Callable[..., Path]) -> None:
    """User edits on a returned sample dict never reach the in-memory cache."""
    datasets_dir = datasets_dir_factory("ModelNet10/processed/**/*")
    dataset = ModelNet10(root=datasets_dir, show_progress=False)

    sample = dataset[0]
    assert sample is not dataset.data[0]
    sample["extra"] = 1
    assert "extra" not in dataset[0]


@pytest.mark.parametrize(
    "dataset_cls,category",
    [
        (ModelNet10, "chair"),
        (ModelNet40, "airplane"),
        (ModelNet10NormalResampled, "chair"),
        (ModelNet40NormalResampled, "airplane"),
    ],
)
def test_modelnet_dataset_legacy_cache_without_meta_loads(
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    category: str,
) -> None:
    """A processed cache from before cache metadata existed is accepted as-is."""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/processed/**/*")
    dataset = dataset_cls(root=datasets_dir, classes=category, show_progress=False)
    assert not list(Path(dataset.processed_dir).glob("*.meta.json"))
    assert len(dataset) > 0


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40, ModelNet10NormalResampled, ModelNet40NormalResampled])
def test_modelnet_dataset_progress(
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that the dataset is processed correctly with a progress bar"""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/raw/**/*")

    dataset = dataset_cls(root=datasets_dir, show_progress=True)
    assert len(dataset) > 0
    captured = capsys.readouterr()
    assert "Processing" in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40, ModelNet10NormalResampled, ModelNet40NormalResampled])
def test_modelnet_dataset_without_progress(
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that the dataset is processed correctly without a progress bar"""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/raw/**/*")

    dataset = dataset_cls(root=datasets_dir, show_progress=False)
    assert len(dataset) > 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40, ModelNet10NormalResampled, ModelNet40NormalResampled])
def test_modelnet_dataset_progress_with_cached_processed(
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that no progress bar is shown if the processed dataset already exists"""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/processed/**/*")

    dataset = dataset_cls(root=datasets_dir, show_progress=True)
    assert len(dataset) > 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


@pytest.mark.parametrize(
    "dataset_cls,category",
    [
        (ModelNet10, "chair"),
        (ModelNet40, "airplane"),
        (ModelNet10NormalResampled, "chair"),
        (ModelNet40NormalResampled, "airplane"),
    ],
)
def test_modelnet_dataset_category(
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    category: str,
) -> None:
    """Test that the dataset is loaded correctly for a specific category"""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/raw/**/*")

    dataset = dataset_cls(root=datasets_dir, classes=category, show_progress=False)
    assert len(dataset) > 0
    assert dataset.classes == (category,)


@pytest.mark.parametrize(
    "dataset_cls,categories",
    [
        (ModelNet10, ["chair", "table"]),
        (ModelNet40, ["airplane", "car"]),
        (ModelNet10NormalResampled, ["chair", "table"]),
        (ModelNet40NormalResampled, ["airplane", "car"]),
    ],
)
def test_modelnet_dataset_categories(
    datasets_dir_factory: Callable[..., Path],
    dataset_cls: Type[ModelNetDataset],
    categories: list[str],
) -> None:
    """Test that the dataset is loaded correctly for multiple categories"""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/raw/**/*")

    dataset = dataset_cls(root=datasets_dir, classes=categories, show_progress=False)
    assert len(dataset) > 0
    assert len(dataset.classes) == len(categories)
    assert all(category in dataset.classes for category in categories)


@pytest.mark.parametrize("dataset_cls", [ModelNet10, ModelNet40, ModelNet10NormalResampled, ModelNet40NormalResampled])
def test_modelnet_dataset_transform(
    datasets_dir_factory: Callable[..., Path], dataset_cls: Type[ModelNetDataset]
) -> None:
    """Test that the dataset is transformed correctly after being processed"""
    datasets_dir = datasets_dir_factory(f"{dataset_cls.__name__}/processed/**/*")

    transform = Mock(side_effect=lambda data: data)
    dataset = dataset_cls(root=datasets_dir, transform=transform, show_progress=False)
    _ = list(dataset)
    assert transform.call_count == len(dataset)


def _write_modelnet40_hdf5_shard(path: Path, labels: list[int], num_points: int = 32, seed: int = 0) -> None:
    """Write a tiny synthetic `ply_data_*.h5` shard with the release's keys, shapes and dtypes."""
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((len(labels), num_points, 3)).astype(np.float32)
    normal = rng.standard_normal((len(labels), num_points, 3)).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=pos)
        f.create_dataset("normal", data=normal)
        f.create_dataset("label", data=np.asarray(labels, dtype=np.uint8).reshape(-1, 1))


def _write_modelnet40_hdf5_raw(raw_dir: Path) -> None:
    """Fabricate a tiny raw tree: two train shards, one test shard, and the release-style file lists."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    _write_modelnet40_hdf5_shard(raw_dir / "ply_data_train0.h5", labels=[0, 1], seed=0)
    _write_modelnet40_hdf5_shard(raw_dir / "ply_data_train1.h5", labels=[2], seed=1)
    _write_modelnet40_hdf5_shard(raw_dir / "ply_data_test0.h5", labels=[3, 4], seed=2)
    (raw_dir / "train_files.txt").write_text(
        "data/modelnet40_ply_hdf5_2048/ply_data_train0.h5\ndata/modelnet40_ply_hdf5_2048/ply_data_train1.h5\n"
    )
    (raw_dir / "test_files.txt").write_text("data/modelnet40_ply_hdf5_2048/ply_data_test0.h5\n")


def _modelnet40_hdf5_zip_bytes(tmp_path: Path) -> bytes:
    """Zip the tiny raw tree under the release's `modelnet40_ply_hdf5_2048/` root directory."""
    stage = tmp_path / "modelnet40_ply_hdf5_2048_stage"
    _write_modelnet40_hdf5_raw(stage)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zip_file:
        for file_path in sorted(stage.rglob("*")):
            if file_path.is_file():
                zip_file.write(file_path, Path("modelnet40_ply_hdf5_2048") / file_path.relative_to(stage))
    return buffer.getvalue()


def test_modelnet40_hdf5_dataset_not_found() -> None:
    """Raises an error if the dataset is not found"""
    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = ModelNet40Hdf5(root="not-found", show_progress=False)


@pytest.mark.parametrize("train,expected_labels", [(True, [0, 1, 2]), (False, [3, 4])])
def test_modelnet40_hdf5_dataset_loads_shards_in_list_order(
    datasets_dir_factory: Callable[..., Path], train: bool, expected_labels: list[int]
) -> None:
    """Shards are concatenated in the split file-list order, with the release's `(N, 1)` labels squeezed."""
    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/scripts/*")
    _write_modelnet40_hdf5_raw(datasets_dir / "ModelNet40Hdf5" / "raw")

    dataset = ModelNet40Hdf5(root=datasets_dir, train=train, show_progress=False)
    assert len(dataset) == len(expected_labels)
    assert [dataset[i]["label"].item() for i in range(len(dataset))] == expected_labels

    sample = dataset[0]
    assert sample["pos"].shape == (32, 3) and sample["pos"].dtype == torch.float32
    assert sample["normal"].shape == (32, 3) and sample["normal"].dtype == torch.float32
    assert sample["label"].shape == () and sample["label"].dtype == torch.int64


def test_modelnet40_hdf5_dataset_transform_called(datasets_dir_factory: Callable[..., Path]) -> None:
    """The transform is applied to every sample at `__getitem__` time."""
    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/scripts/*")
    _write_modelnet40_hdf5_raw(datasets_dir / "ModelNet40Hdf5" / "raw")

    transform = Mock(side_effect=lambda data: data)
    dataset = ModelNet40Hdf5(root=datasets_dir, train=False, transform=transform, show_progress=False)
    _ = list(dataset)
    assert transform.call_count == len(dataset)


def test_modelnet40_hdf5_getitem_returns_detached_copy(datasets_dir_factory: Callable[..., Path]) -> None:
    """In-place user edits on a returned sample never reach the in-memory cache."""
    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/scripts/*")
    _write_modelnet40_hdf5_raw(datasets_dir / "ModelNet40Hdf5" / "raw")

    dataset = ModelNet40Hdf5(root=datasets_dir, train=False, show_progress=False)
    sample = dataset[0]
    original = sample["pos"].clone()
    sample["pos"] += 1.0
    assert torch.equal(dataset[0]["pos"], original)


def test_modelnet40_hdf5_download_extracts_archive(
    tmp_path: Path, datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`download=True` fetches the archive, strips its root directory into `raw/`, and removes the archive."""
    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/scripts/*")
    archive = _modelnet40_hdf5_zip_bytes(tmp_path)
    monkeypatch.setattr(ModelNet40Hdf5, "md5", hashlib.md5(archive).hexdigest())

    with _serve_download(archive) as mock_urlopen:
        dataset = ModelNet40Hdf5(root=datasets_dir, train=True, download=True, show_progress=False)

    assert mock_urlopen.called
    assert len(dataset) == 3
    assert Path(dataset.raw_dir, "ply_data_train0.h5").exists()
    assert not Path(dataset.raw_dir, "modelnet40_ply_hdf5_2048").exists()
    assert not Path(dataset.raw_dir, dataset.resource).exists()


def test_modelnet40_hdf5_download_raises_when_redownload_still_corrupt(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """If the re-downloaded archive still fails the checksum, download() raises with both hashes."""
    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/scripts/*")
    _write_modelnet40_hdf5_raw(datasets_dir / "ModelNet40Hdf5" / "raw")
    dataset = ModelNet40Hdf5(root=datasets_dir, train=True, show_progress=False)
    resource_path = Path(dataset.raw_dir, dataset.resource)
    resource_path.write_bytes(b"corrupt")

    with _serve_download(b"still corrupt") as mock_urlopen:
        with pytest.raises(RuntimeError, match="MD5 hash mismatch") as excinfo:
            dataset.download()

    assert mock_urlopen.called
    assert dataset.md5 in str(excinfo.value)
    assert hashlib.md5(b"still corrupt").hexdigest() in str(excinfo.value)


def test_modelnet40_hdf5_leftover_archive_detected(datasets_dir_factory: Callable[..., Path]) -> None:
    """A leftover archive marks an interrupted extraction, so the partial raw tree is not loaded."""
    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/scripts/*")
    raw_dir = datasets_dir / "ModelNet40Hdf5" / "raw"
    _write_modelnet40_hdf5_raw(raw_dir)
    archive_path = raw_dir / ModelNet40Hdf5.resource
    archive_path.write_bytes(b"partial")

    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = ModelNet40Hdf5(root=datasets_dir, show_progress=False)

    archive_path.unlink()
    dataset = ModelNet40Hdf5(root=datasets_dir, show_progress=False)
    assert len(dataset) > 0


def test_modelnet40_hdf5_force_download_implies_download(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`force_download=True` triggers the download even when `download` is left False."""
    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/scripts/*")
    _write_modelnet40_hdf5_raw(datasets_dir / "ModelNet40Hdf5" / "raw")
    mock = Mock()
    monkeypatch.setattr(ModelNet40Hdf5, "download", mock)

    _ = ModelNet40Hdf5(root=datasets_dir, force_download=True, show_progress=False)
    mock.assert_called_once_with(force=True)


def test_modelnet10_process_stamps_cache_meta(datasets_dir_factory: Callable[..., Path]) -> None:
    """Processing writes `cache_meta` next to the cache, with the class's `format_version`."""
    datasets_dir = datasets_dir_factory("ModelNet10/**/*")
    dataset = ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=True)
    meta = json.loads(Path(dataset.processed_dir, "train.meta.json").read_text())
    assert meta == dataset.cache_meta
    assert meta["format_version"] == ModelNet10.format_version


def test_modelnet10_stale_format_version_raises(datasets_dir_factory: Callable[..., Path]) -> None:
    """A cache stamped with another `format_version` raises instead of being served, until it is regenerated."""
    datasets_dir = datasets_dir_factory("ModelNet10/**/*")
    dataset = ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=True)
    meta_path = Path(dataset.processed_dir, "train.meta.json")
    meta = json.loads(meta_path.read_text())
    meta["format_version"] += 1
    meta_path.write_text(json.dumps(meta))

    with pytest.raises(RuntimeError, match="force_process=True"):
        ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=False)

    rebuilt = ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=True)
    assert json.loads(meta_path.read_text()) == rebuilt.cache_meta


def test_modelnet10_cache_without_meta_is_served(datasets_dir_factory: Callable[..., Path]) -> None:
    """A cache from before the stamp existed is served as is and left unstamped."""
    datasets_dir = datasets_dir_factory("ModelNet10/**/*")
    dataset = ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=True)
    meta_path = Path(dataset.processed_dir, "train.meta.json")
    meta_path.unlink()

    legacy = ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=False)
    assert len(legacy) == len(dataset)
    assert not meta_path.exists()


def test_modelnet10_stamp_without_format_version_is_version_one(datasets_dir_factory: Callable[..., Path]) -> None:
    """A stamp written before `format_version` existed counts as version 1 and is served."""
    datasets_dir = datasets_dir_factory("ModelNet10/**/*")
    dataset = ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=True)
    meta_path = Path(dataset.processed_dir, "train.meta.json")
    meta = json.loads(meta_path.read_text())
    del meta["format_version"]
    meta_path.write_text(json.dumps(meta))

    legacy = ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=False)
    assert len(legacy) == len(dataset)


def test_modelnet10_interrupted_rebuild_leaves_incomplete_stamp(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stamp is marked incomplete before the cache is rewritten, so a failed forced rebuild is never served."""
    datasets_dir = datasets_dir_factory("ModelNet10/**/*")
    dataset = ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=True)
    meta_path = Path(dataset.processed_dir, "train.meta.json")

    def interrupted(self: ModelNet10, num_workers: Optional[int] = None, show_progress: bool = True) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(ModelNet10, "write_processed_files", interrupted)
    with pytest.raises(KeyboardInterrupt):
        ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=True)
    assert json.loads(meta_path.read_text()) == {**dataset.cache_meta, "complete": False}


def test_modelnet10_incomplete_cache_is_stamped_incomplete(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`write_processed_files` returning False leaves the stamp marked incomplete."""
    datasets_dir = datasets_dir_factory("ModelNet10/**/*")
    dataset = ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=True)
    meta_path = Path(dataset.processed_dir, "train.meta.json")

    def incomplete(self: ModelNet10, num_workers: Optional[int] = None, show_progress: bool = True) -> bool:
        return False

    monkeypatch.setattr(ModelNet10, "write_processed_files", incomplete)
    ModelNet10(root=datasets_dir, train=True, show_progress=False, force_process=True)
    assert json.loads(meta_path.read_text()) == {**dataset.cache_meta, "complete": False}


def test_modelnet_normal_resampled_process_stamps_cache_meta(datasets_dir_factory: Callable[..., Path]) -> None:
    """Processing writes `cache_meta` next to the cache, with the class's `format_version`."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/**/*")
    dataset = ModelNetNormalResampled(
        root=datasets_dir, variant="10", train=True, show_progress=False, force_process=True
    )
    meta = json.loads(Path(dataset.processed_dir, "modelnet10_train.meta.json").read_text())
    assert meta == dataset.cache_meta
    assert meta["format_version"] == ModelNetNormalResampled.format_version


def test_modelnet_normal_resampled_stale_format_version_raises(datasets_dir_factory: Callable[..., Path]) -> None:
    """A cache stamped with another `format_version` raises instead of being served, until it is regenerated."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/**/*")
    dataset = ModelNetNormalResampled(
        root=datasets_dir, variant="10", train=True, show_progress=False, force_process=True
    )
    meta_path = Path(dataset.processed_dir, "modelnet10_train.meta.json")
    meta = json.loads(meta_path.read_text())
    meta["format_version"] += 1
    meta_path.write_text(json.dumps(meta))

    with pytest.raises(RuntimeError, match="force_process=True"):
        ModelNetNormalResampled(root=datasets_dir, variant="10", train=True, show_progress=False, force_process=False)

    rebuilt = ModelNetNormalResampled(
        root=datasets_dir, variant="10", train=True, show_progress=False, force_process=True
    )
    assert json.loads(meta_path.read_text()) == rebuilt.cache_meta


def test_modelnet_normal_resampled_cache_without_meta_is_served(datasets_dir_factory: Callable[..., Path]) -> None:
    """A cache from before the stamp existed is served as is and left unstamped."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/**/*")
    dataset = ModelNetNormalResampled(
        root=datasets_dir, variant="10", train=True, show_progress=False, force_process=True
    )
    meta_path = Path(dataset.processed_dir, "modelnet10_train.meta.json")
    meta_path.unlink()

    legacy = ModelNetNormalResampled(
        root=datasets_dir, variant="10", train=True, show_progress=False, force_process=False
    )
    assert len(legacy) == len(dataset)
    assert not meta_path.exists()


def test_modelnet_normal_resampled_stamp_without_format_version_is_version_one(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """A stamp written before `format_version` existed counts as version 1 and is served."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/**/*")
    dataset = ModelNetNormalResampled(
        root=datasets_dir, variant="10", train=True, show_progress=False, force_process=True
    )
    meta_path = Path(dataset.processed_dir, "modelnet10_train.meta.json")
    meta = json.loads(meta_path.read_text())
    del meta["format_version"]
    meta_path.write_text(json.dumps(meta))

    legacy = ModelNetNormalResampled(
        root=datasets_dir, variant="10", train=True, show_progress=False, force_process=False
    )
    assert len(legacy) == len(dataset)


def test_modelnet_normal_resampled_interrupted_rebuild_leaves_incomplete_stamp(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stamp is marked incomplete before the cache is rewritten, so a failed forced rebuild is never served."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/**/*")
    dataset = ModelNetNormalResampled(
        root=datasets_dir, variant="10", train=True, show_progress=False, force_process=True
    )
    meta_path = Path(dataset.processed_dir, "modelnet10_train.meta.json")

    def interrupted(
        self: ModelNetNormalResampled, num_workers: Optional[int] = None, show_progress: bool = True
    ) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(ModelNetNormalResampled, "write_processed_files", interrupted)
    with pytest.raises(KeyboardInterrupt):
        ModelNetNormalResampled(root=datasets_dir, variant="10", train=True, show_progress=False, force_process=True)
    assert json.loads(meta_path.read_text()) == {**dataset.cache_meta, "complete": False}


def test_modelnet_normal_resampled_incomplete_cache_is_stamped_incomplete(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`write_processed_files` returning False leaves the stamp marked incomplete."""
    datasets_dir = datasets_dir_factory("ModelNetNormalResampled/**/*")
    dataset = ModelNetNormalResampled(
        root=datasets_dir, variant="10", train=True, show_progress=False, force_process=True
    )
    meta_path = Path(dataset.processed_dir, "modelnet10_train.meta.json")

    def incomplete(
        self: ModelNetNormalResampled, num_workers: Optional[int] = None, show_progress: bool = True
    ) -> bool:
        return False

    monkeypatch.setattr(ModelNetNormalResampled, "write_processed_files", incomplete)
    ModelNetNormalResampled(root=datasets_dir, variant="10", train=True, show_progress=False, force_process=True)
    assert json.loads(meta_path.read_text()) == {**dataset.cache_meta, "complete": False}


def test_modelnet_dataset_process_ignores_archive_metadata(datasets_dir_factory: Callable[..., Path]) -> None:
    datasets_dir = datasets_dir_factory("ModelNet10/raw/**/*")
    raw_dir = datasets_dir / "ModelNet10" / "raw"
    mesh_paths = sorted(raw_dir.rglob("test/*.off"))
    mesh_path = mesh_paths[0]
    resource_fork = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        "
    macosx_path = raw_dir / "__MACOSX" / mesh_path.relative_to(raw_dir).parent / f"._{mesh_path.name}"
    macosx_path.parent.mkdir(parents=True)
    macosx_path.write_bytes(resource_fork)
    mesh_path.with_name(f"._{mesh_path.name}").write_bytes(resource_fork)

    dataset = ModelNet10(root=datasets_dir, train=False, show_progress=False)
    assert len(dataset) == len(mesh_paths)


def test_modelnet40_registration_pairs(datasets_dir_factory: Callable[..., Path]) -> None:
    from torch_pointcloud.datasets import ModelNet40Registration
    from torch_pointcloud.ops.geometry import transform_points

    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/**/*")
    dataset = ModelNet40Registration(root=datasets_dir, train=False, num_points=300, show_progress=False)
    assert dataset.data_dir.endswith("ModelNet40Hdf5")
    assert len(dataset) == 4

    sample = dataset[0]
    assert sample["pos"].shape == (300, 3) and sample["normal"].shape == (300, 3)
    assert sample["ref_pos"].shape == (300, 3) and sample["ref_normal"].shape == (300, 3)
    assert sample["transform"].shape == (4, 4)
    assert sample["label"].dtype == torch.long
    # The two views are crops of one unit-sphere shape: moved by the transform, the source lies on the reference,
    # and the normal of a source point, rotated, is the normal of its nearest reference point.
    aligned = transform_points(sample["pos"], sample["transform"])
    nearest = torch.cdist(aligned, sample["ref_pos"]).min(dim=1)
    assert nearest.values.median().item() < 0.1
    rotated = sample["normal"] @ sample["transform"][:3, :3].T
    agreement = (rotated * sample["ref_normal"][nearest.indices]).sum(dim=1)
    assert agreement.median().item() > 0.9
    # Deterministic pairs are the same at every read; a training set draws new ones.
    again = dataset[0]
    assert torch.equal(again["pos"], sample["pos"]) and torch.equal(again["transform"], sample["transform"])
    random_pairs = ModelNet40Registration(root=datasets_dir, train=False, deterministic=False, show_progress=False)
    assert not torch.equal(random_pairs[0]["transform"], random_pairs[0]["transform"])


def test_modelnet40_registration_deterministic_pair_is_the_benchmark_pair(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    """Pair $i$ of the test set is drawn from a NumPy generator seeded with $i$, in the order of the protocol."""
    from torch_pointcloud.datasets import ModelNet40Registration

    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/**/*")
    sample = ModelNet40Registration(root=datasets_dir, train=False, show_progress=False)[0]
    expected = torch.tensor(
        [
            [0.768934, -0.353615, 0.532633, 0.044883],
            [0.592490, 0.707150, -0.385869, -0.076345],
            [-0.240202, 0.612287, 0.753264, 0.145894],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert sample["pos"].shape == (717, 3) and sample["ref_pos"].shape == (717, 3)
    assert torch.allclose(sample["transform"], expected, atol=1e-6)
    assert torch.allclose(sample["pos"][0], torch.tensor([0.732140, -0.032235, 0.451560]), atol=1e-6)
    assert torch.allclose(sample["ref_pos"][0], torch.tensor([-0.741356, -0.601711, -0.030739]), atol=1e-6)


def test_modelnet40_registration_views_and_arguments(datasets_dir_factory: Callable[..., Path]) -> None:
    from torch_pointcloud.datasets import ModelNet40Registration

    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/**/*")
    whole = ModelNet40Registration(root=datasets_dir, train=False, num_points=2048, show_progress=False)[0]
    assert whole["pos"].shape == (1434, 3) and whole["ref_pos"].shape == (1434, 3)
    with pytest.raises(ValueError, match="keep_ratio"):
        ModelNet40Registration(root=datasets_dir, train=False, keep_ratio=0.0, show_progress=False)
    with pytest.raises(ValueError, match="num_points"):
        ModelNet40Registration(root=datasets_dir, train=False, num_points=0, show_progress=False)


def test_modelnet40_registration_class_subsets(datasets_dir_factory: Callable[..., Path]) -> None:
    from torch_pointcloud.datasets import ModelNet40Registration
    from torch_pointcloud.datasets.modelnet import (
        MODELNET40_ASYMMETRIC_LABELS,
        MODELNET40_CLASSES,
        MODELNET40_SEEN_CLASSES,
        MODELNET40_UNSEEN_CLASSES,
    )

    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/**/*")
    # The fixture test shapes are labels 21, 3, 29 and 25, all asymmetric.
    seen = ModelNet40Registration(root=datasets_dir, train=False, classes=MODELNET40_SEEN_CLASSES, show_progress=False)
    unseen = ModelNet40Registration(
        root=datasets_dir, train=False, classes=MODELNET40_UNSEEN_CLASSES, show_progress=False
    )
    assert len(seen) == 1 and len(unseen) == 3
    assert all(label in MODELNET40_ASYMMETRIC_LABELS for label in (21, 3, 29, 25))
    assert seen.classes == tuple(MODELNET40_SEEN_CLASSES) and len(unseen.classes) == 20
    assert seen.classes[int(seen[0]["label"])] == MODELNET40_CLASSES[3]
    with pytest.raises(ValueError, match="Invalid class: 'unicorn'"):
        ModelNet40Registration(root=datasets_dir, train=False, classes=["unicorn"], show_progress=False)


def test_modelnet40_registration_rpm_net_protocol(datasets_dir_factory: Callable[..., Path]) -> None:
    from torch_pointcloud.datasets import ModelNet40Registration
    from torch_pointcloud.ops.geometry import transform_points

    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/**/*")
    dataset = ModelNet40Registration(
        root=datasets_dir, train=False, asymmetric=False, num_points=300, protocol="rpm-net", show_progress=False
    )
    sample = dataset[0]
    assert sample["pos"].shape == (300, 3) and sample["normal"].shape == (300, 3)
    assert sample["ref_pos"].shape == (300, 3) and sample["transform"].shape == (4, 4)
    # The reference view is a crop of the stored shape, not rescaled; the source moves onto it by the transform.
    shape = torch.from_numpy(dataset.pos[int(dataset.indices[0])])
    assert torch.cdist(sample["ref_pos"], shape).min(dim=1).values.max().item() < 0.06
    aligned = transform_points(sample["pos"], sample["transform"])
    assert torch.cdist(aligned, sample["ref_pos"]).min(dim=1).values.median().item() < 0.1
    rotated = sample["normal"] @ sample["transform"][:3, :3].T
    nearest = torch.cdist(transform_points(sample["pos"], sample["transform"]), shape).min(dim=1).indices
    agreement = (rotated * torch.from_numpy(dataset.normal[int(dataset.indices[0])])[nearest]).sum(dim=1)
    assert agreement.median().item() > 0.9
    again = dataset[0]
    assert torch.equal(again["pos"], sample["pos"]) and torch.equal(again["transform"], sample["transform"])


def test_modelnet40_registration_rpm_net_half_views(datasets_dir_factory: Callable[..., Path]) -> None:
    from torch_pointcloud.datasets import ModelNet40Registration

    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/**/*")
    dataset = ModelNet40Registration(
        root=datasets_dir, train=False, num_points=300, keep_ratio=0.5, protocol="rpm-net", show_progress=False
    )
    sample = dataset[1]
    assert sample["pos"].shape == (300, 3) and sample["ref_pos"].shape == (300, 3)
    random_pairs = ModelNet40Registration(
        root=datasets_dir, train=False, deterministic=False, protocol="rpm-net", num_points=300, show_progress=False
    )
    assert not torch.equal(random_pairs[0]["transform"], random_pairs[0]["transform"])


def test_modelnet40_registration_rejects_unknown_protocol(datasets_dir_factory: Callable[..., Path]) -> None:
    from torch_pointcloud.datasets import ModelNet40Registration

    datasets_dir = datasets_dir_factory("ModelNet40Hdf5/**/*")
    with pytest.raises(ValueError, match="protocol"):
        ModelNet40Registration(root=datasets_dir, train=False, protocol="dcp", show_progress=False)
