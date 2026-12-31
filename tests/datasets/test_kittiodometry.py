from pathlib import Path
from typing import Any, Callable
from unittest.mock import Mock

import pytest
import torch

import torch_pointcloud.transforms as T
from torch_pointcloud.datasets import KITTIOdometry
from torch_pointcloud.ops.geometry import transform_points
from torch_pointcloud.utils.data import DataKeys, PointCloudDataLoader
from torch_pointcloud.utils.imports import _PYG_LIB_AVAILABLE


def test_kittiodometry_dataset_not_found() -> None:
    with pytest.raises(RuntimeError, match="not found"):
        KITTIOdometry(root="not-found", split="test")


def test_kittiodometry_unknown_split(datasets_dir_factory: Callable[..., Path]) -> None:
    datasets_dir = datasets_dir_factory("KITTIOdometry/**/*")
    with pytest.raises(ValueError, match="split"):
        KITTIOdometry(root=datasets_dir, split="trainval", show_progress=False)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "split, sequence, expected",
    [
        pytest.param("train", "00", 3, id="train"),
        pytest.param("val", "06", 1, id="val"),
        pytest.param("test", "08", 3, id="test"),
    ],
)
def test_kittiodometry_splits(
    datasets_dir_factory: Callable[..., Path], split: str, sequence: str, expected: int
) -> None:
    datasets_dir = datasets_dir_factory("KITTIOdometry/**/*")
    dataset = KITTIOdometry(root=datasets_dir, split=split, show_progress=False)  # type: ignore[arg-type]
    assert len(dataset) == expected

    sample = dataset[0]
    assert sample[DataKeys.POS].ndim == 2 and sample[DataKeys.POS].shape[1] == 3
    assert sample[DataKeys.REF_POS].ndim == 2 and sample[DataKeys.REF_POS].shape[1] == 3
    assert sample[DataKeys.POS].dtype == torch.float32
    assert sample[DataKeys.TRANSFORM].shape == (4, 4)
    assert (sample[DataKeys.FRAME], sample[DataKeys.REF_FRAME]) == ("000001", "000000")
    assert sample[DataKeys.SEQUENCE] == sequence


def test_kittiodometry_transform_aligns_the_pair(datasets_dir_factory: Callable[..., Path]) -> None:
    datasets_dir = datasets_dir_factory("KITTIOdometry/**/*")
    dataset = KITTIOdometry(root=datasets_dir, split="test", show_progress=False)
    sample = dataset[2]
    aligned = transform_points(sample[DataKeys.POS], sample[DataKeys.TRANSFORM])
    nearest = torch.cdist(aligned, sample[DataKeys.REF_POS]).min(dim=1).values
    # The scans are crops of one sampling of the road, so the overlap coincides once aligned.
    assert nearest.median().item() < 1e-3


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_kittiodometry_voxelize_transform(datasets_dir_factory: Callable[..., Path]) -> None:
    datasets_dir = datasets_dir_factory("KITTIOdometry/**/*")
    transform = T.Compose(
        [
            T.Voxelize(pos_key=DataKeys.POS, pos_reduce="mean", size=0.3, origin="min"),
            T.Voxelize(pos_key=DataKeys.REF_POS, pos_reduce="mean", size=0.3, origin="min"),
        ]
    )
    raw = KITTIOdometry(root=datasets_dir, split="test", show_progress=False)
    voxelized = KITTIOdometry(root=datasets_dir, split="test", transform=transform, show_progress=False)
    assert voxelized[0][DataKeys.POS].size(0) < raw[0][DataKeys.POS].size(0)
    assert voxelized[0][DataKeys.REF_POS].size(0) < raw[0][DataKeys.REF_POS].size(0)
    assert torch.equal(voxelized[0][DataKeys.TRANSFORM], raw[0][DataKeys.TRANSFORM])


def test_kittiodometry_writes_no_cache(datasets_dir_factory: Callable[..., Path]) -> None:
    datasets_dir = datasets_dir_factory("KITTIOdometry/**/*")
    dataset = KITTIOdometry(root=datasets_dir, split="test", show_progress=False, force_process=True)
    assert len(dataset) == 3
    assert not Path(dataset.processed_dir).exists()


def test_kittiodometry_missing_scan(datasets_dir_factory: Callable[..., Path]) -> None:
    datasets_dir = datasets_dir_factory("KITTIOdometry/**/*")
    Path(datasets_dir, "KITTIOdometry", "raw", "sequences", "08", "velodyne", "000001.bin").unlink()
    with pytest.raises(RuntimeError, match="Missing scans of sequence\\(s\\) 08"):
        KITTIOdometry(root=datasets_dir, split="test", show_progress=False)


def test_kittiodometry_download_fetches_the_missing_pair_list(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from torch_pointcloud.datasets import kittiodometry

    datasets_dir = datasets_dir_factory("KITTIOdometry/**/*")
    metadata_dir = Path(datasets_dir, "KITTIOdometry", "raw", "metadata")
    released = {path.name: path.read_bytes() for path in metadata_dir.glob("*.pkl")}
    Path(metadata_dir, "val.pkl").unlink()

    def fake_download(url: str, path: Path, **kwargs: Any) -> None:
        Path(path).write_bytes(b"")

    def fake_extract(archive: Path, out_dir: Path, **kwargs: Any) -> None:
        Path(out_dir).mkdir()
        for name, content in released.items():
            Path(out_dir, name).write_bytes(content)

    download, extract = Mock(side_effect=fake_download), Mock(side_effect=fake_extract)
    monkeypatch.setattr(kittiodometry, "download_url", download)
    monkeypatch.setattr(kittiodometry, "extract_zip", extract)

    dataset = KITTIOdometry(root=datasets_dir, split="val", download=True, show_progress=False)
    assert len(dataset) == 1
    assert [call.args[0] for call in download.call_args_list] == [KITTIOdometry.metadata_url]
    assert extract.call_args.kwargs["prefix"] == KITTIOdometry.metadata_prefix
    assert not any(Path(dataset.raw_dir).glob("*.zip"))

    KITTIOdometry(root=datasets_dir, split="test", download=True, show_progress=False)
    download.assert_called_once()


def test_kittiodometry_download_without_scans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from torch_pointcloud.datasets import kittiodometry

    def fake_extract(archive: Path, out_dir: Path, **kwargs: Any) -> None:
        Path(out_dir).mkdir()
        Path(out_dir, "test.pkl").write_bytes(b"")

    monkeypatch.setattr(
        kittiodometry, "download_url", Mock(side_effect=lambda url, path, **kwargs: path.write_bytes(b""))
    )
    monkeypatch.setattr(kittiodometry, "extract_zip", Mock(side_effect=fake_extract))
    with pytest.raises(RuntimeError, match="Velodyne scans of sequences 08, 09, 10 not found"):
        KITTIOdometry(root=tmp_path, split="test", download=True, show_progress=False)


def test_kittiodometry_collate(datasets_dir_factory: Callable[..., Path]) -> None:
    datasets_dir = datasets_dir_factory("KITTIOdometry/**/*")
    dataset = KITTIOdometry(root=datasets_dir, split="test", show_progress=False)
    loader = PointCloudDataLoader(
        dataset,
        batch_size=2,
        cat_keys=[DataKeys.REF_POS],
        stack_keys=[DataKeys.TRANSFORM],
    )
    batch = next(iter(loader))
    assert batch[DataKeys.TRANSFORM].shape == (2, 4, 4)
    assert all(isinstance(frame, str) for frame in batch[DataKeys.FRAME] + batch[DataKeys.REF_FRAME])
    assert batch[DataKeys.BATCH].max().item() == 1
    assert batch[DataKeys.BATCH_REF_POS].size(0) == batch[DataKeys.REF_POS].size(0)
    assert batch[DataKeys.SEQUENCE] == ["08", "08"]
