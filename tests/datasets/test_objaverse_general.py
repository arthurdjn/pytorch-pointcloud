import io
import json
from pathlib import Path
from typing import Any, Callable
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from torch_pointcloud.datasets import ObjaverseGeneral
from torch_pointcloud.datasets.objaverse_general import load_objaverse_general_data
from torch_pointcloud.utils.data import DataKeys

# Must match generate.py's `OBJECTS` and `--num-points` default.
OBJECTS = {
    "general": {
        "basketball_backboard_00000000000000000000000000000001": ["pole", "backboard", "hoop"],
        "lamp_00000000000000000000000000000002": ["base", "lampshade"],
    },
    "shapenetpart": {
        "mug_00000000000000000000000000000003": ["handle", "cup"],
    },
}
NUM_POINTS = 512


def test_load_objaverse_general_data_shapes(datasets_dir: Path) -> None:
    """The loader returns the documented keys, dtypes and shapes."""
    name = "lamp_00000000000000000000000000000002"
    data = load_objaverse_general_data(datasets_dir / "ObjaverseGeneral" / "raw" / "objaverse-general" / name)

    expected = {
        DataKeys.POS: ((NUM_POINTS, 3), torch.float32),
        DataKeys.NORMAL: ((NUM_POINTS, 3), torch.float32),
        DataKeys.COLOR: ((NUM_POINTS, 3), torch.uint8),
        DataKeys.SEGMENT: ((NUM_POINTS,), torch.int64),
    }
    assert set(data) == {*expected, DataKeys.CATEGORY_NAME, DataKeys.PART_NAME}
    for key, (shape, dtype) in expected.items():
        assert data[key].shape == shape, key
        assert data[key].dtype == dtype, key
    assert data[DataKeys.CATEGORY_NAME] == "lamp"
    assert data[DataKeys.PART_NAME] == ["base", "lampshade"]


def test_load_objaverse_general_data_unpacks_the_rgb_field(datasets_dir: Path) -> None:
    """The packed `0x00RRGGBB` field of the PCD file becomes three 8-bit channels."""
    path = datasets_dir / "ObjaverseGeneral" / "raw" / "objaverse-shapenetpart" / "mug_00000000000000000000000000000003"
    raw = np.frombuffer((path / "points5000.pcd").read_bytes()[-NUM_POINTS * 28 :], dtype="<f4").reshape(-1, 7)
    packed = torch.from_numpy(raw[:, 6].copy().view(np.uint32).astype(np.int64))
    color = load_objaverse_general_data(path)[DataKeys.COLOR].long()

    assert torch.equal(color[:, 0] * 65536 + color[:, 1] * 256 + color[:, 2], packed)
    assert torch.equal(load_objaverse_general_data(path)[DataKeys.POS], torch.from_numpy(raw[:, :3].copy()))


def test_load_objaverse_general_data_labels_index_the_part_names(datasets_dir: Path) -> None:
    """Label 0 marks an unlabelled point and label k the part `part_name[k - 1]`."""
    name = "basketball_backboard_00000000000000000000000000000001"
    data = load_objaverse_general_data(datasets_dir / "ObjaverseGeneral" / "raw" / "objaverse-general" / name)

    assert data[DataKeys.CATEGORY_NAME] == "basketball backboard"
    assert sorted(set(data[DataKeys.SEGMENT].tolist())) == [0, 1, 2, 3]
    assert len(data[DataKeys.PART_NAME]) == 3


@pytest.mark.parametrize(
    "subset", [pytest.param("general", id="general"), pytest.param("shapenetpart", id="shapenetpart")]
)
def test_objaverse_general_dataset_reads_the_objects_of_the_subset(datasets_dir: Path, subset: str) -> None:
    """Each subset lists its object directories in sorted order, each sample named after its directory."""
    dataset = ObjaverseGeneral(root=datasets_dir, subset=subset)  # type: ignore[arg-type]

    assert dataset.raw_files_exist()
    assert len(dataset) == len(OBJECTS[subset])
    assert [dataset[i][DataKeys.NAME] for i in range(len(dataset))] == sorted(OBJECTS[subset])
    assert [dataset[i][DataKeys.PART_NAME] for i in range(len(dataset))] == [
        OBJECTS[subset][name] for name in sorted(OBJECTS[subset])
    ]


def test_objaverse_general_dataset_invalid_subset(datasets_dir: Path) -> None:
    with pytest.raises(ValueError, match="Invalid subset"):
        _ = ObjaverseGeneral(root=datasets_dir, subset="seen")  # type: ignore[arg-type]


def test_objaverse_general_dataset_transform_called(datasets_dir: Path) -> None:
    """The transform runs once per `__getitem__`, not at construction."""
    transform = Mock(side_effect=lambda data: data)
    dataset = ObjaverseGeneral(root=datasets_dir, transform=transform)
    assert transform.call_count == 0

    _ = dataset[0]
    assert transform.call_count == 1


def test_objaverse_general_dataset_not_found(datasets_dir_factory: Callable[..., Path]) -> None:
    """A subset whose objects miss a file raises a clear error."""
    datasets_dir = datasets_dir_factory("ObjaverseGeneral/raw/objaverse-general/lamp_*/*.npy")
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        _ = ObjaverseGeneral(root=datasets_dir)


def test_objaverse_general_dataset_download_fetches_every_object_file(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`download=True` lists the subset directory on the Hub, then fetches the three files of every object."""
    datasets_dir = datasets_dir_factory("ObjaverseGeneral/README.md")
    source_root = Path(__file__).resolve().parents[1] / "data" / "datasets" / "ObjaverseGeneral" / "raw"
    listing = [{"type": "directory", "path": f"objaverse-shapenetpart/{name}"} for name in OBJECTS["shapenetpart"]] + [
        {"type": "file", "path": "objaverse-shapenetpart/.gitattributes"}
    ]

    def fake_urlopen(request: Any, timeout: float) -> io.BytesIO:
        return io.BytesIO(json.dumps(listing).encode())

    def fake_download(url: str, file_path: Path, **kwargs: object) -> str:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(file_path).write_bytes((source_root / url.split(f"/{ObjaverseGeneral.revision}/", 1)[1]).read_bytes())
        return Path(file_path).as_posix()

    urlopen = Mock(side_effect=fake_urlopen)
    download = Mock(side_effect=fake_download)
    monkeypatch.setattr("torch_pointcloud.datasets.objaverse_general.urlopen", urlopen)
    monkeypatch.setattr("torch_pointcloud.datasets.objaverse_general.download_url", download)

    dataset = ObjaverseGeneral(root=datasets_dir, subset="shapenetpart", download=True, show_progress=False)

    assert urlopen.call_args.args[0].full_url.endswith(f"/tree/{ObjaverseGeneral.revision}/objaverse-shapenetpart")
    base_url = f"{ObjaverseGeneral.data_url}/resolve/{ObjaverseGeneral.revision}/objaverse-shapenetpart"
    name = "mug_00000000000000000000000000000003"
    assert [call.args[0] for call in download.call_args_list] == [
        f"{base_url}/{name}/{file}" for file in ("points5000.pcd", "labels.npy", "label_map.json")
    ]
    assert all(call.kwargs["show_progress"] is False for call in download.call_args_list)
    assert len(dataset) == 1
    assert dataset[0][DataKeys.PART_NAME] == ["handle", "cup"]


def test_objaverse_general_dataset_rejects_an_interrupted_download(
    datasets_dir_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A download that stops after the first object does not leave a smaller benchmark behind."""
    datasets_dir = datasets_dir_factory("ObjaverseGeneral/README.md")
    source_root = Path(__file__).resolve().parents[1] / "data" / "datasets" / "ObjaverseGeneral" / "raw"
    listing = [{"type": "directory", "path": f"objaverse-general/{name}"} for name in OBJECTS["general"]]

    def fake_urlopen(request: Any, timeout: float) -> io.BytesIO:
        return io.BytesIO(json.dumps(listing).encode())

    def fake_download(url: str, file_path: Path, **kwargs: object) -> str:
        if download.call_count > 3:
            raise ConnectionError("connection lost")
        Path(file_path).write_bytes((source_root / url.split(f"/{ObjaverseGeneral.revision}/", 1)[1]).read_bytes())
        return Path(file_path).as_posix()

    download = Mock(side_effect=fake_download)
    monkeypatch.setattr("torch_pointcloud.datasets.objaverse_general.urlopen", Mock(side_effect=fake_urlopen))
    monkeypatch.setattr("torch_pointcloud.datasets.objaverse_general.download_url", download)

    with pytest.raises(ConnectionError):
        _ = ObjaverseGeneral(root=datasets_dir, download=True, show_progress=False)
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        _ = ObjaverseGeneral(root=datasets_dir)
