# mypy: disable-error-code="arg-type,call-overload"
import hashlib
import json
import math
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch

from torch_pointcloud.datasets import SunRGBD
from torch_pointcloud.datasets.sunrgbd import (
    SUNRGBD_CLASS_TO_IDX,
    SUNRGBD_CLASSES,
    SUNRGBD_MEAN_SIZES,
    decode_depth,
    parse_boxes,
    rebase_sequence,
    unproject,
)
from torch_pointcloud.utils.data import DataKeys


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/n/fs/sun3d/data/SUNRGBD/kv1/NYUdata/NYU0001", "kv1/NYUdata/NYU0001"),
        ("//n/fs/sun3d/data/SUNRGBD/kv1/b3do/img_0063", "kv1/b3do/img_0063"),
        ("SUNRGBD/kv1/NYUdata/NYU0001", "kv1/NYUdata/NYU0001"),
        (
            "/n/fs/sun3d/data/SUNRGBD/kv2/kinect2data/000385-resize//depth/0000087.png",
            "kv2/kinect2data/000385-resize/depth/0000087.png",
        ),
    ],
)
def test_rebase_sequence(path: str, expected: str) -> None:
    """Absolute scene paths rebase to a sequence id; internal double slashes collapse to match zip members."""
    assert rebase_sequence(path) == expected


def test_decode_depth_shape_and_dtype() -> None:
    """The bit-shifted 16-bit depth decodes to metric float32 meters."""
    raw = np.array([[8 << 3, 0], [16 << 3, 32 << 3]], dtype=np.uint16)
    depth = decode_depth(raw)
    assert depth.shape == (2, 2)
    assert depth.dtype == np.float32
    assert depth[0, 0] == pytest.approx(8 / 1000.0)
    assert depth[0, 1] == 0.0
    assert depth[1, 0] == pytest.approx(16 / 1000.0)


def test_decode_depth_truncates_at_8m() -> None:
    """Depths beyond 8 m are clamped to the truncation distance."""
    raw = np.array([[1]], dtype=np.uint16)
    depth = decode_depth(raw)
    assert depth[0, 0] == 8.0


def test_unproject_identity_intrinsics() -> None:
    """Pixels unproject into the reordered depth frame [x, z, -y] under identity rtilt."""
    depth = np.array([[1.0, 2.0]], dtype=np.float32)
    k = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rtilt = np.eye(3, dtype=np.float32)
    pts = unproject(depth, k, rtilt)
    assert pts.shape == (2, 3)
    assert pts.dtype == np.float32
    np.testing.assert_allclose(pts[0], [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pts[1], [2.0, 2.0, 0.0], atol=1e-6)


def _box(classname: str, orientation: tuple[float, float]) -> SimpleNamespace:
    return SimpleNamespace(
        classname=classname,
        centroid=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        coeffs=np.array([0.5, 0.6, 0.7], dtype=np.float32),
        basis=np.eye(3, dtype=np.float32),
        orientation=np.array(orientation, dtype=np.float32),
        _fieldnames=["classname", "centroid", "coeffs", "basis", "orientation"],
    )


def test_parse_boxes_heading_sign_and_reordered_halfextents() -> None:
    box = _box("chair", (0.9302, -0.3650))
    out = parse_boxes(box, SUNRGBD_CLASS_TO_IDX)
    assert out.shape == (1, 8)
    np.testing.assert_allclose(out[0, :3], [1.0, 2.0, 3.0], atol=1e-6)
    # coeffs [0.5, 0.6, 0.7] -> [c1, c0, c2] = [0.6, 0.5, 0.7], matching votenet's [l, w, h].
    np.testing.assert_allclose(out[0, 3:6], [0.6, 0.5, 0.7], atol=1e-6)
    assert out[0, 6] == pytest.approx(-math.atan2(-0.3650, 0.9302), abs=1e-5)
    assert int(out[0, 7]) == SUNRGBD_CLASS_TO_IDX["chair"]


def test_parse_boxes_filters_unknown_classes() -> None:
    boxes = np.array([_box("chair", (1.0, 0.0)), _box("swivelchair", (1.0, 0.0)), _box("wall", (1.0, 0.0))])
    out = parse_boxes(boxes, SUNRGBD_CLASS_TO_IDX)
    assert out.shape == (1, 8)
    assert int(out[0, 7]) == SUNRGBD_CLASS_TO_IDX["chair"]


def test_parse_boxes_empty_returns_zero_rows() -> None:
    assert parse_boxes(None, SUNRGBD_CLASS_TO_IDX).shape == (0, 8)
    assert parse_boxes(np.array([_box("wall", (1.0, 0.0))]), SUNRGBD_CLASS_TO_IDX).shape == (0, 8)


def test_sunrgbd_class_to_idx_covers_all_classes() -> None:
    """The class-to-index map covers all 10 detection classes in declaration order."""
    expected = {
        "bed": 0,
        "table": 1,
        "sofa": 2,
        "chair": 3,
        "toilet": 4,
        "desk": 5,
        "dresser": 6,
        "night_stand": 7,
        "bookshelf": 8,
        "bathtub": 9,
    }
    assert len(SUNRGBD_CLASSES) == 10
    assert SUNRGBD_CLASS_TO_IDX == expected


def test_sunrgbd_dataset_not_found() -> None:
    """Raises an error if the dataset is not found"""
    with pytest.raises(RuntimeError, match="Dataset not found"):
        _ = SunRGBD(root="not-found", show_progress=False)


@pytest.mark.parametrize("train", [True, False])
def test_sunrgbd_dataset_raw_files_exist(datasets_dir_factory: Callable[..., Path], train: bool) -> None:
    """Test that the raw files exist"""
    datasets_dir = datasets_dir_factory("SunRGBD/raw/**/*")
    dataset = SunRGBD(root=datasets_dir, train=train, show_progress=False)
    assert dataset.raw_files_exist()


@pytest.mark.parametrize("train", [True, False])
def test_sunrgbd_dataset_processed_files_exist(datasets_dir_factory: Callable[..., Path], train: bool) -> None:
    """Test that the processed files exist"""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")
    dataset = SunRGBD(root=datasets_dir, train=train, show_progress=False)
    assert dataset.processed_files_exist()


@pytest.mark.parametrize("train", [True, False])
@patch.object(SunRGBD, "process_scene", autospec=True, side_effect=SunRGBD.process_scene)
def test_sunrgbd_dataset_already_processed(
    mock_process: Mock, datasets_dir_factory: Callable[..., Path], train: bool
) -> None:
    """Test that no scene is re-processed when the processed cache already exists"""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")

    dataset = SunRGBD(root=datasets_dir, train=train, show_progress=False)
    assert len(dataset) > 0
    _ = list(dataset)

    assert mock_process.call_count == 0


@pytest.mark.parametrize("train", [True, False])
@patch.object(SunRGBD, "process_scene", autospec=True, side_effect=SunRGBD.process_scene)
def test_sunrgbd_dataset_process_split(
    mock_process: Mock, datasets_dir_factory: Callable[..., Path], train: bool
) -> None:
    """Test that every scene is processed exactly once when no cache exists"""
    datasets_dir = datasets_dir_factory("SunRGBD/raw/**/*")

    dataset = SunRGBD(root=datasets_dir, train=train, show_progress=False)
    assert len(dataset) > 0

    assert mock_process.call_count == len(dataset)


@pytest.mark.parametrize("train", [True, False])
@patch.object(SunRGBD, "process_scene", autospec=True, side_effect=SunRGBD.process_scene)
def test_sunrgbd_dataset_process_split_forced(
    mock_process: Mock, datasets_dir_factory: Callable[..., Path], train: bool
) -> None:
    """Test that `force_process` re-processes every scene even when the cache exists"""
    datasets_dir = datasets_dir_factory("SunRGBD/**/*", symlinks=False)

    dataset = SunRGBD(root=datasets_dir, train=train, show_progress=False, force_process=True)
    assert len(dataset) > 0

    assert mock_process.call_count == len(dataset)


def test_sunrgbd_dataset_progress(
    datasets_dir_factory: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that the dataset displays a progress bar during processing"""
    datasets_dir = datasets_dir_factory("SunRGBD/raw/**/*")

    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=True)
    assert len(dataset) > 0
    captured = capsys.readouterr()
    assert "Processing" in captured.err
    assert captured.out == ""


def test_sunrgbd_dataset_without_progress(
    datasets_dir_factory: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that the dataset does not display a progress bar during processing"""
    datasets_dir = datasets_dir_factory("SunRGBD/raw/**/*")

    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    assert len(dataset) > 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


def test_sunrgbd_dataset_progress_with_cached_processed(
    datasets_dir_factory: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Test that no progress bar is shown if the processed dataset already exists"""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")

    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=True)
    assert len(dataset) > 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


def test_sunrgbd_dataset_transform(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that the dataset is transformed correctly after being processed"""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")

    transform = Mock(side_effect=lambda data: data)
    dataset = SunRGBD(root=datasets_dir, train=False, transform=transform, show_progress=False)
    _ = list(dataset)
    assert transform.call_count == len(dataset)


def test_sunrgbd_dataset_classes(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that the dataset exposes the canonical class names and class-to-index map"""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")

    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    assert tuple(dataset.classes) == SUNRGBD_CLASSES
    assert dataset.class_to_idx == SUNRGBD_CLASS_TO_IDX


@pytest.mark.parametrize("train", [True, False])
def test_sunrgbd_dataset_loads_processed(datasets_dir_factory: Callable[..., Path], train: bool) -> None:
    """Test that processed scenes load with the expected keys, shapes and dtypes"""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")

    dataset = SunRGBD(root=datasets_dir, train=train, show_progress=False)
    assert len(dataset) == 3

    sample = dataset[0]
    assert sample[DataKeys.POS].shape[1] == 3
    assert sample[DataKeys.POS].dtype == torch.float32
    assert sample[DataKeys.BOX].shape[1] == 7
    assert sample[DataKeys.LABEL].shape[0] == sample[DataKeys.BOX].shape[0]
    assert sample[DataKeys.LABEL].dtype == torch.long
    assert sample[DataKeys.COLOR].shape == sample[DataKeys.POS].shape


def test_sunrgbd_dataset_processes_from_raw(datasets_dir_factory: Callable[..., Path]) -> None:
    """Test that scenes are reconstructed from the raw archives when no cache exists"""
    datasets_dir = datasets_dir_factory("SunRGBD/raw/**/*")

    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    assert len(dataset) == 3

    sample = dataset[0]
    assert sample[DataKeys.POS].shape[1] == 3
    assert sample[DataKeys.POS].shape[0] > 2048
    assert sample[DataKeys.BOX].shape[1] == 7
    assert sample[DataKeys.BOX].shape[0] == sample[DataKeys.LABEL].shape[0]
    assert sample[DataKeys.BOX].shape[0] >= 1


def test_sunrgbd_dataset_box_contract(datasets_dir_factory: Callable[..., Path]) -> None:
    """Emitted boxes are $(K, 7)$: cached half extents doubled and the clockwise heading negated"""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")

    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    checked = 0
    for scene_dir, sample in zip(dataset.processed_files, dataset):
        cached = np.load(scene_dir / "box.npy")
        box = sample[DataKeys.BOX]
        assert box.shape == (cached.shape[0], 7)
        np.testing.assert_allclose(box[:, :3].numpy(), cached[:, :3])
        np.testing.assert_allclose(box[:, 3:6].numpy(), cached[:, 3:6] * 2)
        np.testing.assert_allclose(box[:, 6].numpy(), -cached[:, 6])
        checked += cached.shape[0]
    assert checked > 0


def test_sunrgbd_dataset_process_writes_completion_marker(datasets_dir_factory: Callable[..., Path]) -> None:
    """Processing a split ends with an atomic `meta.json` completion marker"""
    datasets_dir = datasets_dir_factory("SunRGBD/raw/**/*")

    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    meta_path = Path(dataset.processed_dir) / "val" / "meta.json"
    assert json.loads(meta_path.read_text())["format_version"] == 1


def test_sunrgbd_dataset_legacy_cache_without_marker_loads(datasets_dir_factory: Callable[..., Path]) -> None:
    """A complete cache without a completion marker (legacy layout) still loads"""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")

    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    assert not (Path(dataset.processed_dir) / "val" / "meta.json").exists()
    assert len(dataset) == 3


def test_sunrgbd_dataset_interrupted_cache_detected(datasets_dir_factory: Callable[..., Path]) -> None:
    """An unmarked cache with a torn scene raises instead of silently loading"""
    datasets_dir = datasets_dir_factory("SunRGBD/raw/**/*")

    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    (Path(dataset.processed_dir) / "val" / "meta.json").unlink()
    (dataset.processed_files[0] / "class.npy").unlink()

    with pytest.raises(RuntimeError, match="force_process"):
        _ = SunRGBD(root=datasets_dir, train=False, show_progress=False)


def test_sunrgbd_dataset_missing_scene_detected(datasets_dir_factory: Callable[..., Path]) -> None:
    """An unmarked cache missing a scene from the split raises"""
    datasets_dir = datasets_dir_factory("SunRGBD/raw/**/*")

    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    (Path(dataset.processed_dir) / "val" / "meta.json").unlink()
    shutil.rmtree(dataset.processed_files[0])

    with pytest.raises(RuntimeError, match="force_process"):
        _ = SunRGBD(root=datasets_dir, train=False, show_progress=False)


def test_sunrgbd_getitem_returns_fresh_dict(datasets_dir_factory: Callable[..., Path]) -> None:
    """Each access builds a fresh sample dict, so user edits never reach later accesses"""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")
    dataset = SunRGBD(root=datasets_dir, show_progress=False)

    sample = dataset[0]
    sample["extra"] = 1
    assert "extra" not in dataset[0]


def test_sunrgbd_dataset_construction_does_not_load_scenes(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Construction enumerates the scene directories without reading any per-scene payload"""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")

    calls: list[str] = []
    real_load = np.load

    def counting_load(*args: Any, **kwargs: Any) -> Any:
        calls.append(str(args[0]))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(np, "load", counting_load)
    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    assert calls == []

    _ = dataset[0]
    assert len(calls) == 4


def test_sunrgbd_process_stamps_cache_meta(datasets_dir_factory: Callable[..., Path]) -> None:
    """Processing writes `cache_meta` next to the cache, with the class's `format_version`."""
    datasets_dir = datasets_dir_factory("SunRGBD/**/*")
    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=True)
    meta = json.loads(Path(dataset.processed_dir, "val/meta.json").read_text())
    assert meta == dataset.cache_meta
    assert meta["format_version"] == SunRGBD.format_version


def test_sunrgbd_stale_format_version_raises(datasets_dir_factory: Callable[..., Path]) -> None:
    """A cache stamped with another `format_version` raises instead of being served, until it is regenerated."""
    datasets_dir = datasets_dir_factory("SunRGBD/**/*")
    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=True)
    meta_path = Path(dataset.processed_dir, "val/meta.json")
    meta = json.loads(meta_path.read_text())
    meta["format_version"] += 1
    meta_path.write_text(json.dumps(meta))

    with pytest.raises(RuntimeError, match="force_process=True"):
        SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=False)

    rebuilt = SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=True)
    assert json.loads(meta_path.read_text()) == rebuilt.cache_meta


def test_sunrgbd_cache_without_meta_is_served(datasets_dir_factory: Callable[..., Path]) -> None:
    """A cache from before the stamp existed is served as is and left unstamped."""
    datasets_dir = datasets_dir_factory("SunRGBD/**/*")
    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=True)
    meta_path = Path(dataset.processed_dir, "val/meta.json")
    meta_path.unlink()

    legacy = SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=False)
    assert len(legacy) == len(dataset)
    assert not meta_path.exists()


def test_sunrgbd_stamp_without_format_version_is_version_one(datasets_dir_factory: Callable[..., Path]) -> None:
    """A stamp written before `format_version` existed counts as version 1 and is served."""
    datasets_dir = datasets_dir_factory("SunRGBD/**/*")
    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=True)
    meta_path = Path(dataset.processed_dir, "val/meta.json")
    meta = json.loads(meta_path.read_text())
    del meta["format_version"]
    meta_path.write_text(json.dumps(meta))

    legacy = SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=False)
    assert len(legacy) == len(dataset)


def test_sunrgbd_interrupted_rebuild_leaves_incomplete_stamp(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stamp is marked incomplete before the cache is rewritten, so a failed forced rebuild is never served."""
    datasets_dir = datasets_dir_factory("SunRGBD/**/*")
    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=True)
    meta_path = Path(dataset.processed_dir, "val/meta.json")

    def interrupted(self: SunRGBD, num_workers: Optional[int] = None, show_progress: bool = True) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(SunRGBD, "write_processed_files", interrupted)
    with pytest.raises(KeyboardInterrupt):
        SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=True)
    assert json.loads(meta_path.read_text()) == {**dataset.cache_meta, "complete": False}


def test_sunrgbd_incomplete_cache_is_stamped_incomplete(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`write_processed_files` returning False leaves the stamp marked incomplete."""
    datasets_dir = datasets_dir_factory("SunRGBD/**/*")
    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=True)
    meta_path = Path(dataset.processed_dir, "val/meta.json")

    def incomplete(self: SunRGBD, num_workers: Optional[int] = None, show_progress: bool = True) -> bool:
        return False

    monkeypatch.setattr(SunRGBD, "write_processed_files", incomplete)
    SunRGBD(root=datasets_dir, train=False, show_progress=False, force_process=True)
    assert json.loads(meta_path.read_text()) == {**dataset.cache_meta, "complete": False}


def test_sunrgbd_dataset_process_opens_release_archive_once_and_closes_it(
    datasets_dir_factory: Callable[..., Path],
) -> None:
    datasets_dir = datasets_dir_factory("SunRGBD/raw/**/*")

    opened = []
    zip_file_cls = zipfile.ZipFile

    def recording_zip_file(path: Any, *args: Any, **kwargs: Any) -> zipfile.ZipFile:
        archive = zip_file_cls(path, *args, **kwargs)
        opened.append(archive)
        return archive

    with patch("torch_pointcloud.datasets.sunrgbd.zipfile.ZipFile", recording_zip_file):
        dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)

    assert len(dataset) == 3
    release_archives = [archive for archive in opened if Path(str(archive.filename)).name == "SUNRGBD.zip"]
    assert len(release_archives) == 1
    assert release_archives[0].fp is None


def test_sunrgbd_dataset_parallel_process_matches_sequential(datasets_dir_factory: Callable[..., Path]) -> None:
    datasets_dir = datasets_dir_factory("SunRGBD/raw/**/*")
    file_names = ("pos.npy", "color.npy", "box.npy", "class.npy")

    sequential = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    expected = {
        (scene.name, name): Path(scene, name).read_bytes() for scene in sequential.scenes for name in file_names
    }
    shutil.rmtree(sequential.processed_dir)

    parallel = SunRGBD(root=datasets_dir, train=False, show_progress=False, num_workers=2)
    written = {(scene.name, name): Path(scene, name).read_bytes() for scene in parallel.scenes for name in file_names}

    assert len(parallel) == 3
    assert written == expected


def test_sunrgbd_mean_sizes_have_one_template_per_class() -> None:
    mean_sizes = torch.tensor(SUNRGBD_MEAN_SIZES)
    assert mean_sizes.shape == (len(SUNRGBD_CLASSES), 3)
    assert (mean_sizes > 0).all()


def test_sunrgbd_download_replaces_a_corrupt_archive_of_the_same_size(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A damaged archive is fetched again, and only the two archives the dataset reads are downloaded."""
    datasets_dir = datasets_dir_factory("SunRGBD/processed/**/*")
    dataset = SunRGBD(root=datasets_dir, train=False, show_progress=False)
    monkeypatch.setattr(dataset, "md5", dict.fromkeys(dataset.md5, hashlib.md5(b"archive").hexdigest()))
    toolbox_path = Path(dataset.toolbox_zip_path)
    toolbox_path.parent.mkdir(parents=True, exist_ok=True)
    toolbox_path.write_bytes(b"corrupt")

    def serve(*args: Any, **kwargs: Any) -> MagicMock:
        response = MagicMock(length=7, headers={"Content-Length": "7"})
        response.read.side_effect = [b"archive", b""]
        response.__enter__.return_value = response
        return response

    monkeypatch.setattr("torch_pointcloud.datasets.utils.urlopen", serve)
    dataset.download()

    assert toolbox_path.read_bytes() == b"archive"
    assert sorted(path.name for path in toolbox_path.parent.iterdir()) == ["SUNRGBD.zip", "SUNRGBDtoolbox.zip"]
